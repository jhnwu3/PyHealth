"""Tests for MultimodalStageAttentionNet: masking and missing inputs."""

import pytest
import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import MultimodalStageAttentionNet

NAN = float("nan")
STEPS = 12


def _series(values):
    return {"time": list(range(len(values))), "values": [[v] for v in values]}


@pytest.fixture(scope="module")
def dataset():
    gappy = [100.0, NAN, NAN, 180.0, 170.0, NAN, 150.0, 140.0, NAN, NAN, 120.0, NAN]
    samples = [
        {"patient_id": "full", "glucose": _series([100.0 + i for i in range(STEPS)]),
         "insulin": _series([float(i % 3) for i in range(STEPS)]),
         "labs": {"values": [[8.0, 24.0]]}, "conditions": ["a", "b"], "label": 1},
        {"patient_id": "gaps", "glucose": _series(gappy), "insulin": _series([NAN] * STEPS),
         "labs": {"values": [[NAN, 27.0]]}, "conditions": ["a"], "label": 0},
        {"patient_id": "labs", "glucose": _series([NAN] * STEPS),
         "insulin": _series([NAN] * STEPS),
         "labs": {"values": [[7.0, NAN]]}, "conditions": [], "label": 0},
        {"patient_id": "none", "glucose": _series([NAN] * STEPS),
         "insulin": _series([NAN] * STEPS),
         "labs": {"values": [[NAN, NAN]]}, "conditions": [], "label": 1},
    ]
    return create_sample_dataset(
        samples,
        {"glucose": "dense_series", "insulin": ("dense_series", {"forward_fill": False}),
         "labs": "dense_static", "conditions": "multi_hot"},
        {"label": ("binary", {"pos_weight": "balanced"})})


@pytest.fixture
def batch(dataset):
    return next(iter(get_dataloader(dataset, batch_size=4, shuffle=False)))


@pytest.fixture
def model(dataset):
    torch.manual_seed(0)
    return MultimodalStageAttentionNet(
        dataset, embedding_dim=16, chunk_size=8, levels=2, num_heads=4).eval()


def test_forward_and_backward_with_missing_inputs(model, batch):
    model.train()
    out = model(**batch)
    assert out["y_prob"].shape == (4, 1) and torch.isfinite(out["loss"])
    out["loss"].backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert all(torch.isfinite(g).all() for g in grads)


def test_evaluation_is_deterministic(model, batch):
    assert torch.equal(model(**batch)["logit"], model(**batch)["logit"])


def test_missing_steps_get_no_attention(model, batch):
    maps = []
    hook = model.encoder.mha.attention.register_forward_hook(
        lambda module, inputs, output: maps.append(output[1]))
    model(**batch)
    hook.remove()
    attention = maps[0]  # [batch, heads, query, key]
    valid = batch["glucose"][0][1, :, 1] < 0.5
    assert 0 < valid.sum() < STEPS
    assert attention[1][:, valid][:, :, ~valid].abs().max() == 0


def test_intervals_count_steps_since_a_reading():
    valid = torch.tensor([[True, False, False, True, True]])
    gaps = MultimodalStageAttentionNet._intervals(valid)
    expected = 1 + torch.log(torch.tensor([[1.0, 1, 2, 3, 1]]))
    torch.testing.assert_close(gaps, expected)


def test_hidden_inputs_do_not_affect_the_output(model, batch):
    changed = dict(batch)
    changed["labs"] = batch["labs"] + 5 * (batch["labs"] == batch["labs"])
    changed["labs"][:, 2:] = batch["labs"][:, 2:]  # keep the missing flags
    assert not torch.allclose(model(**batch)["logit"], model(**changed)["logit"])
    with model.hide("labs"):
        torch.testing.assert_close(model(**batch)["logit"], model(**changed)["logit"])
    assert model.hidden == frozenset()
    with pytest.raises(ValueError, match="not inputs"), model.hide("zip"):
        pass


def test_random_hiding_keeps_at_least_one_input(dataset):
    model = MultimodalStageAttentionNet(dataset, modality_dropout=0.9).train()
    present = torch.tensor([[1, 1, 1, 1], [1, 0, 0, 1], [0, 0, 1, 0], [0, 0, 0, 0]]).bool()
    present = present.repeat(500, 1)
    kept = model._choose_kept(present)
    assert not (kept & ~present).any()  # never brings back a missing input
    assert torch.equal(kept.any(dim=1), present.any(dim=1))
    assert (kept.sum(dim=1) < present.sum(dim=1)).any()
    model.eval()
    assert torch.equal(model._choose_kept(present), present)


def test_modality_dropout_rate(dataset):
    torch.manual_seed(0)
    model = MultimodalStageAttentionNet(dataset, modality_dropout=0.3).train()
    kept = model._choose_kept(torch.ones(20000, 4, dtype=torch.bool))
    # Hidden 30% of the time, less the rare rows (0.8%) where one is restored.
    assert abs((~kept).float().mean().item() - 0.3) < 0.01


def test_rejects_other_inputs():
    data = create_sample_dataset(
        [{"patient_id": str(i), "x": [1.0, 2.0], "label": i} for i in range(2)],
        {"x": "tensor"}, {"label": "binary"})
    with pytest.raises(ValueError, match="can't read"):
        MultimodalStageAttentionNet(data)
