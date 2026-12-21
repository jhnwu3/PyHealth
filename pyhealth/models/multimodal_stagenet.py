"""A small StageNet-attention model for time series with static features."""

from collections.abc import Iterator
from contextlib import contextmanager

import torch
import torch.nn as nn

from ..datasets import SampleDataset
from ..processors import (
    DenseSeriesProcessor,
    DenseStaticProcessor,
    MultiHotProcessor,
    SequenceProcessor,
)
from .base_model import BaseModel
from .embedding import EmbeddingModel
from .stagenet_mha import StageNetAttentionLayer

_STATIC = (DenseStaticProcessor, MultiHotProcessor, SequenceProcessor)


class MultimodalStageAttentionNet(BaseModel):
    """StageNet with attention over time series, joined with static features.

    Every input is embedded into the same space:

    - Time series (``dense_series``) share one
      :class:`~pyhealth.models.StageNetAttentionLayer`: their step embeddings
      are added, encoded together, and averaged over the measured steps. They
      must have the same number of steps.
    - Numeric records (``dense_static``), category sets (``multi_hot``) and
      code sequences (``sequence``) each get one embedding.

    The embeddings are normalized, concatenated and passed to a linear layer.
    Unlike :class:`~pyhealth.models.StageAttentionNet`, static inputs don't
    get a recurrent layer each.

    **Missing time steps.** A step at which no series was measured (all its
    missing-value flags are set) is left out of the attention and the average,
    and each measured step is given the time since the one before. The
    recurrent layer still passes over the filled-in values, whose flags tell
    it they were not measured.

    **Missing inputs.** An input with nothing measured in a sample is replaced
    by a learned vector. In training, each input is also hidden this way at
    random, per sample, with probability ``modality_dropout``, never leaving a
    sample without any. The model so learns to predict from what is there,
    and not to lean on one input. Nothing is hidden at random in evaluation;
    :meth:`hide` tests the model without chosen inputs.

    Args:
        dataset: The dataset to train on; it fixes the inputs and the label.
        embedding_dim: Size of each input's embedding. Default is 64.
        chunk_size: Size of each StageNet level. Default is 32.
        levels: Number of StageNet levels. Default is 3.
        num_heads: Attention heads; must divide ``chunk_size * levels``.
            Default is 8.
        dropout: Dropout in the encoder and before the output. Default is 0.3.
        modality_dropout: Chance of hiding each input in training. Default
            is 0.3.

    Examples:
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> from pyhealth.models import MultimodalStageAttentionNet
        >>> nan = float("nan")
        >>> def series(*x):
        ...     return {"time": list(range(len(x))), "values": [[v] for v in x]}
        >>> samples = [
        ...     {"patient_id": "p0", "glucose": series(100.0, nan, 180.0, 150.0),
        ...      "labs": {"values": [[8.1, 24.0]]}, "conditions": ["hypertension"],
        ...      "label": 1},
        ...     {"patient_id": "p1", "glucose": series(90.0, 95.0, nan, nan),
        ...      "labs": {"values": [[nan, 27.0]]}, "conditions": [], "label": 0},
        ... ]
        >>> dataset = create_sample_dataset(
        ...     samples,
        ...     {"glucose": "dense_series", "labs": "dense_static",
        ...      "conditions": "multi_hot"},
        ...     {"label": "binary"},
        ... )
        >>> model = MultimodalStageAttentionNet(dataset)
        >>> batch = next(iter(get_dataloader(dataset, batch_size=2)))
        >>> model(**batch)["y_prob"].shape
        torch.Size([2, 1])
        >>> with model.hide("labs", "conditions"):  # glucose only
        ...     out = model(**batch)
    """

    accepted_views = ("dense",)

    def __init__(
        self,
        dataset: SampleDataset,
        embedding_dim: int = 64,
        chunk_size: int = 32,
        levels: int = 3,
        num_heads: int = 8,
        dropout: float = 0.3,
        modality_dropout: float = 0.3,
    ):
        super().__init__(dataset)
        if len(self.label_keys) != 1:
            raise ValueError("MultimodalStageAttentionNet supports exactly one label.")
        if not 0 <= modality_dropout < 1:
            raise ValueError("modality_dropout must be in [0, 1).")
        self.label_key = self.label_keys[0]
        self.modality_dropout = modality_dropout
        self.hidden: frozenset[str] = frozenset()

        processors = dataset.input_processors
        self.series_keys = [
            k for k in self.feature_keys if isinstance(processors[k], DenseSeriesProcessor)
        ]
        self.static_keys = [k for k in self.feature_keys if isinstance(processors[k], _STATIC)]
        other = set(self.feature_keys) - set(self.series_keys) - set(self.static_keys)
        if other:
            raise ValueError(
                f"Inputs {sorted(other)} use processors this model can't read; use "
                "dense_series, dense_static, multi_hot or sequence."
            )
        self.embedding_model = EmbeddingModel(dataset, embedding_dim)
        # What a hidden or unmeasured input is replaced by.
        self.missing = nn.ParameterDict(
            {k: nn.Parameter(torch.randn(embedding_dim) * 0.02) for k in self.feature_keys}
        )
        if self.series_keys:
            hidden_dim = chunk_size * levels
            self.encoder = StageNetAttentionLayer(
                input_dim=embedding_dim, chunk_size=chunk_size, levels=levels,
                dropconnect=dropout, dropout=dropout, dropres=dropout, num_heads=num_heads,
            )
            self.series_out = nn.Linear(hidden_dim, embedding_dim)
            self.no_series = nn.Parameter(torch.randn(embedding_dim) * 0.02)
        n_branches = bool(self.series_keys) + len(self.static_keys)
        self.norms = nn.ModuleList(nn.LayerNorm(embedding_dim) for _ in range(n_branches))
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(n_branches * embedding_dim, self.label_processor.output_size())

    @contextmanager
    def hide(self, *keys: str) -> Iterator["MultimodalStageAttentionNet"]:
        """Treats the named inputs as missing for every sample, in this block."""
        unknown = set(keys) - set(self.feature_keys)
        if unknown:
            raise ValueError(f"{sorted(unknown)} are not inputs of this model.")
        before, self.hidden = self.hidden, frozenset(keys)
        try:
            yield self
        finally:
            self.hidden = before

    def _measured(self, key: str, value: torch.Tensor) -> torch.Tensor:
        """Where an input was measured: ``[B, T]`` for a series, else ``[B]``."""
        processor = self.dataset.input_processors[key]
        if isinstance(processor, (DenseSeriesProcessor, DenseStaticProcessor)):
            if not processor.missing_indicator:
                return torch.ones(value.shape[:-1], dtype=torch.bool, device=value.device)
            return (value[..., processor.n_features:] < 0.5).any(dim=-1)
        return (value != 0).any(dim=-1)  # a category set or a code sequence

    def _choose_kept(self, present: torch.Tensor) -> torch.Tensor:
        """Hides inputs at random in training, keeping one that is present."""
        if not self.training or self.modality_dropout == 0:
            return present
        draw = torch.rand(present.shape, device=present.device)
        kept = present & (draw >= self.modality_dropout)
        # Where everything was hidden, keep the present input with the top draw.
        best = draw.masked_fill(~present, -1.0).argmax(dim=1, keepdim=True)
        rescue = torch.zeros_like(present).scatter(1, best, True) & present
        return torch.where(kept.any(dim=1, keepdim=True), kept, rescue)

    @staticmethod
    def _intervals(valid: torch.Tensor) -> torch.Tensor:
        """``1 + log`` of the steps since the previous measured step."""
        step = torch.arange(valid.shape[1], device=valid.device).expand(valid.shape)
        seen = torch.where(valid, step, torch.full_like(step, -1)).cummax(dim=1).values
        previous = torch.cat([torch.full_like(seen[:, :1], -1), seen[:, :-1]], dim=1)
        return 1 + torch.log((step - previous).float())

    def _encode_series(
        self,
        embedded: dict[str, torch.Tensor],
        measured: dict[str, torch.Tensor],
        kept: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        lengths = {embedded[k].shape[1] for k in self.series_keys}
        if len(lengths) > 1:
            raise ValueError("All time series must have the same number of steps.")
        x, valid = 0, False
        for key in self.series_keys:
            keep = kept[key]
            x = x + torch.where(keep[:, None, None], embedded[key], self.missing[key])
            valid = valid | (measured[key] & keep[:, None])
        any_step = valid.any(dim=1)
        weight = valid.float()
        _, steps, _ = self.encoder(x, time=self._intervals(valid), mask=valid.int())
        pooled = (steps * weight.unsqueeze(-1)).sum(1) / weight.sum(1, keepdim=True).clamp(min=1)
        return torch.where(any_step[:, None], self.series_out(pooled), self.no_series)

    def forward(self, **kwargs) -> dict[str, torch.Tensor]:
        """Forward propagation.

        Args:
            **kwargs: A batch: every input, and optionally the label. Pass
                ``embed=True`` to also get the joined embedding.

        Returns:
            ``logit`` and ``y_prob``; with a label also ``loss`` and
            ``y_true``; with ``embed=True`` also ``embed``.
        """
        values, measured, present = {}, {}, []
        for key in self.feature_keys:
            feature = kwargs[key]
            if isinstance(feature, torch.Tensor):
                feature = (feature,)
            schema = self.dataset.input_processors[key].schema()
            values[key] = value = feature[schema.index("value")].to(self.device)
            where = self._measured(key, value)
            if key in self.series_keys:
                # The processor's mask is 0 where the batch padded the series.
                where = where & (feature[schema.index("mask")].to(self.device) > 0)
            measured[key] = where
            seen = where.any(dim=1) if where.dim() > 1 else where
            present.append(seen & (key not in self.hidden))
        chosen = self._choose_kept(torch.stack(present, dim=1))
        kept = dict(zip(self.feature_keys, chosen.unbind(dim=1)))

        embedded = self.embedding_model(values)
        branches = []
        if self.series_keys:
            branches.append(self._encode_series(embedded, measured, kept))
        for key in self.static_keys:
            x = embedded[key]
            if x.dim() == 3:  # a code sequence: average its codes
                codes = (values[key] != 0).float().unsqueeze(-1)
                x = (x * codes).sum(1) / codes.sum(1).clamp(min=1)
            branches.append(torch.where(kept[key][:, None], x, self.missing[key]))
        joined = torch.cat([self.relu(n(b)) for n, b in zip(self.norms, branches)], dim=1)
        logits = self.fc(self.dropout(joined))

        results = {"logit": logits, "y_prob": self.label_processor.activation(logits)}
        if self.label_key in kwargs:
            y_true = kwargs[self.label_key].to(self.device)
            results["loss"] = self.label_processor.loss(logits, y_true)
            results["y_true"] = y_true
        if kwargs.get("embed", False):
            results["embed"] = joined
        return results
