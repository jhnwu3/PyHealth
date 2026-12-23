"""Landmark forecasting of any DKA from daily event series (OSF DKA).

At landmarks every ``--step-days`` along each record, the models see the
last ``--lookback-days`` of daily CGM, fingerstick, insulin, carb, alarm,
lab, visit, medication, diagnosis and past-DKA series, and predict any DKA
in the ``--horizon-days`` that start ``--gap-days`` after the landmark. The
default asks: will a DKA happen in the week after next (days 8-14)? Landmarks
with a DKA in the gap are dropped, so a model can't score by spotting an
episode already under way. No static fields. Only data before the landmark
is used.

Samples come from ``dataset.set_task(DKAForecastOSF(...), num_workers=...,
split=PatientSplit(ratios=(0.8, 0.1, 0.1), seed=--seed))``: one split by
patient (not stratified by outcome). The task runs once, in
``--num-workers`` processes, and its output is cached in ``--cache-dir``
(keyed by the task settings), so a later run only redoes the split and the
z-scoring, which is fitted on the training patients only.

Models, all on every channel: L1 logistic regression and XGBoost on window
summaries of each channel (the task's ``summary`` field), and four small
PyHealth models on the processed daily series: RNN (16 units), StageNet and
StageAttentionNet (16-dim, 2 levels), and a Transformer (16-dim, 2 heads, 1
layer, with a sinusoidal position code: without it attention can't tell the
days apart). Test ROC-AUC has a 95% interval from a bootstrap over test
patients (landmarks of one patient move together), next to coin flips on
the same landmarks. Subgroups: landmarks with CGM in the last 14 days, and
landmarks before any DKA (first-episode forecasting).

Feature attribution:

- StageNet, StageAttentionNet and Transformer: PyHealth's integrated
  gradients on the daily series of ``--ig-samples`` test landmarks (30;
  half with a DKA ahead when there are enough, the same ones for every
  model), from a baseline of an empty look-back
  (nothing recorded, put through the same processor). Every day and column
  (value or missing flag) gets its own score, in log-odds. PyHealth's RNN
  doesn't support it.
- XGBoost: its built-in TreeSHAP over the window summaries.

Outputs:

- ``summary.csv``: scores per model;
- ``training_history.csv``: per-epoch training loss and validation loss and
  AUCs of the sequence models;
- ``attribution_matrix.csv``: the days x columns map, each test landmark's
  share of attribution averaged (all landmarks and those with a DKA
  ahead), plus the signed mean over the latter;
- ``attribution_channels.csv`` (columns ranked) and ``attribution_days.csv``
  (by day before the landmark): its totals;
- ``shap_xgboost.csv``: TreeSHAP per channel and window summary, ranked.

Everything written is aggregate: counts under 11 are hidden, means need 11
or more samples, and nothing names a patient or a date. Run it on the protected machine::

    python examples/osf_dka_forecast.py --root $PHI/raw/osf_csv \\
        --cache-dir $PHI/cache --derived-dir $PHI/derived \\
        --log-dir $PHI/logs --num-workers 6 --count-only

Drop ``--count-only`` to train and score. ``--rebuild`` redoes the dataset
preparation. Cached task samples are keyed by the task's settings and
its ``version``, which is raised whenever the task's output changes.
"""

import argparse
import csv
import logging
import sys
import warnings
from pathlib import Path

import numpy as np

# xgboost and torch each bring an OpenMP runtime; on macOS loading xgboost
# first and keeping torch on one CPU thread avoids the crash.
if "--count-only" not in sys.argv:
    try:
        import xgboost  # noqa: F401
    except Exception:
        pass

sys.path.insert(0, str(Path(__file__).resolve().parent))
from osf_dka_debug import RunDiagnostics  # noqa: E402

MIN_PATIENTS = 11
DEFAULT_OUT = Path(__file__).resolve().parents[2] / "dka_results" / "forecast"
MODELS = ("logreg", "xgboost", "rnn", "stagenet", "stageattn", "transformer")
#: Models trained on the daily series with PyHealth's Trainer.
DEEP = ("rnn", "stagenet", "stageattn", "transformer")
#: Models attributed with integrated gradients (PyHealth's RNN doesn't support it).
ATTRIBUTED = ("stagenet", "stageattn", "transformer")


def small(count: int, total: int) -> str:
    """A count, hidden when it or its complement is under 11."""
    if 0 < count < MIN_PATIENTS:
        return "<11"
    return "all but <11" if 0 < total - count < MIN_PATIENTS else str(count)


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--root", required=True, help="Directory of the OSF DKA CSV files.")
    p.add_argument("--cache-dir", required=True, help="Cache inside protected storage.")
    p.add_argument("--derived-dir", help="Patient map, glucose tables and config.")
    p.add_argument("--config-path", default=None)
    p.add_argument("--dexcom-dir")
    p.add_argument("--glooko-root")
    p.add_argument("--log-dir", help="Protected folder for the log and checkpoints.")
    p.add_argument("--out-dir", default=str(DEFAULT_OUT),
                   help="Aggregated results (outside the protected folder).")
    p.add_argument("--lookback-days", type=int, default=90)
    p.add_argument("--horizon-days", type=int, default=7)
    p.add_argument("--gap-days", type=int, default=7,
                   help="Days between the landmark and the forecast window.")
    p.add_argument("--step-days", type=int, default=7)
    p.add_argument("--recovery-days", type=int, default=30)
    p.add_argument("--max-negatives", type=int, default=8,
                   help="Negative landmarks kept per patient (0 keeps all).")
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    p.add_argument("--seed", type=int, default=42, help="Seed of the patient split.")
    p.add_argument("--ig-steps", type=int, default=50,
                   help="Integrated-gradients steps from the baseline to the input.")
    p.add_argument("--ig-samples", type=int, default=30,
                   help="Test landmarks interpreted (half with a DKA ahead, if there are "
                        "enough); means need 11+, so keep this at 22 or more.")
    p.add_argument("--count-only", action="store_true", help="Data check only, no training.")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--device", default="auto")
    p.add_argument("--dev", action="store_true", help="PyHealth dev mode (few patients).")
    p.add_argument("--rebuild", action="store_true")
    p.add_argument("--num-workers", type=int, default=6,
                   help="Processes for loading the tables and running the task.")
    return p.parse_args(argv)


# -- data ---------------------------------------------------------------------

def make_splits(dataset, task, num_workers: int):
    """``seed -> (train, val, test)`` SampleDatasets, split 80/10/10 by patient.

    ``set_task`` runs the task once (``num_workers`` processes, 128 patients
    per scan of the event table) and caches its output; a later run reuses
    that cache and only redoes the split and processing. The z-score of
    ``series`` is fitted on the training patients only.
    """
    from pyhealth.datasets import PatientSplit

    def splits(seed: int) -> tuple:
        return dataset.set_task(task, num_workers=num_workers,
                                split=PatientSplit(ratios=(0.8, 0.1, 0.1), seed=seed))
    return splits


def meta(ds) -> list:
    """The non-series fields of each sample, in dataset order."""
    return [{"patient_id": s["patient_id"], "label": int(np.asarray(s["label"]).reshape(-1)[0]),
             "summary": s["summary"], "cgm_recent": int(s["cgm_recent"]),
             "prior_dka": int(s["prior_dka"])} for s in ds]


def data_check(samples: list) -> tuple:
    """Landmark counts and channel coverage by label (aggregates only).

    ``samples`` are :func:`meta` rows (or raw task samples with ``summary``).
    """
    from pyhealth.tasks.dka_osf_forecast import CHANNELS, SUMMARY_NAMES

    y = np.array([s["label"] for s in samples])
    pats = {s["patient_id"] for s in samples}
    pos_pats = {s["patient_id"] for s in samples if s["label"]}
    counts = [
        ("patients with a landmark", len(pats)),
        ("patients with a positive landmark", len(pos_pats)),
        ("landmarks", len(samples)),
        ("positive landmarks", int(y.sum())),
        ("positive landmarks with CGM in last 14 days",
         sum(s["label"] and s["cgm_recent"] for s in samples)),
        ("positive landmarks before any DKA (first episode)",
         sum(s["label"] and not s["prior_dka"] for s in samples)),
        ("patients with a positive landmark with CGM in last 14 days",
         len({s["patient_id"] for s in samples if s["label"] and s["cgm_recent"]})),
        ("patients with a first-episode positive landmark",
         len({s["patient_id"] for s in samples if s["label"] and not s["prior_dka"]})),
    ]
    print("Data check")
    rows = []
    for name, n in counts:
        shown = small(n, 10**9)
        print(f"  {name:<62}{shown:>8}")
        rows.append({"item": name, "count": shown})
    cover = []
    if samples:
        share = np.array([s["summary"] for s in samples], dtype=np.float64)[
            :, :, SUMMARY_NAMES.index("share_observed")]
        for j, (name, group, _) in enumerate(CHANNELS):
            any_seen = share[:, j] > 0
            p1 = any_seen[y == 1].mean() * 100 if y.any() else 0.0
            p0 = any_seen[y == 0].mean() * 100 if (y == 0).any() else 0.0
            cover.append({"channel": name, "group": group, "pos_pct": round(p1),
                          "neg_pct": round(p0), "gap": round(p1 - p0),
                          "flag": "CHECK" if abs(p1 - p0) >= 30 else ""})
    print("  Channel coverage (share of landmarks with any value in the look-back):")
    for r in cover:
        print(f"    {r['channel']:<20}{r['pos_pct']:>4}% DKA ahead  {r['neg_pct']:>4}% none"
              f"  {r['flag']}")
    return rows, cover


def summaries(rows: list) -> np.ndarray:
    """Per channel: window mean, last-14-day mean, last value, share of days seen.

    Reads each sample's ``summary`` (see ``window_summary`` in the task);
    columns are grouped by channel, in :data:`CHANNELS` order.
    """
    x = np.array([s["summary"] for s in rows], dtype=np.float64)
    return x.reshape(len(rows), -1)


# -- scoring --------------------------------------------------------------------

def cluster_scores(y, p, pid, rounds: int = 1000, seed: int = 0) -> dict:
    """ROC-AUC and PR-AUC with a 95% interval from resampling test patients."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    y, p, pid = np.asarray(y), np.asarray(p), np.asarray(pid)
    out = {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p)}
    groups = {g: np.where(pid == g)[0] for g in np.unique(pid)}
    keys = list(groups)
    rng = np.random.default_rng(seed)
    boots = {k: [] for k in out}
    for _ in range(rounds):
        i = np.concatenate([groups[keys[j]] for j in rng.integers(0, len(keys), len(keys))])
        if 0 < y[i].sum() < len(i):
            boots["roc_auc"].append(roc_auc_score(y[i], p[i]))
            boots["pr_auc"].append(average_precision_score(y[i], p[i]))
    for k in list(out):
        out[k + "_low"], out[k + "_high"] = (np.percentile(boots[k], [2.5, 97.5])
                                             if boots[k] else (np.nan, np.nan))
    return out


def coin_flips(y, rounds: int = 2000, seed: int = 0) -> dict:
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    roc = [roc_auc_score(y, rng.random(len(y))) for _ in range(rounds)]
    return {"roc_auc": float(np.mean(roc)), "roc_auc_low": np.percentile(roc, 2.5),
            "roc_auc_high": np.percentile(roc, 97.5)}


def subgroup_auc(y, p, mask) -> str:
    from sklearn.metrics import roc_auc_score

    y, p, mask = np.asarray(y), np.asarray(p), np.asarray(mask, dtype=bool)
    n_pos, n_neg = int(y[mask].sum()), int((1 - y[mask]).sum())
    if n_pos < MIN_PATIENTS or n_neg < MIN_PATIENTS:
        return ""
    return round(float(roc_auc_score(y[mask], p[mask])), 4)


# -- models ---------------------------------------------------------------------

def tabular(name, train, val, test, seed):
    """Test probabilities of ``logreg`` or ``xgboost``, and XGBoost's SHAP rows.

    Returns ``(prob, shap_rows)``; ``shap_rows`` is None for logistic
    regression (see :func:`shap_rows`).
    """
    from sklearn.metrics import roc_auc_score

    xtr, xva, xte = (summaries(r) for r in (train, val, test))
    ytr = np.array([s["label"] for s in train])
    yva = np.array([s["label"] for s in val])
    if name == "logreg":
        from sklearn.linear_model import LogisticRegression

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(xtr, axis=0)
        med = np.where(np.isnan(med), 0, med)

        def fill(x):
            return np.where(np.isnan(x), med, x)
        xtr, xva, xte = fill(xtr), fill(xva), fill(xte)
        mu, sd = xtr.mean(0), xtr.std(0) + 1e-9
        xtr, xva, xte = (xtr - mu) / sd, (xva - mu) / sd, (xte - mu) / sd

        def l1(c):
            try:  # scikit-learn >= 1.10: alpha = 1 / C, l1_ratio = 1 for L1
                return LogisticRegression(alpha=1.0 / c, l1_ratio=1.0, solver="saga",
                                          class_weight="balanced", max_iter=5000)
            except TypeError:
                return LogisticRegression(penalty="l1", C=c, solver="liblinear",
                                          class_weight="balanced", max_iter=2000)

        best = None
        for c in (0.01, 0.03, 0.1, 0.3, 1.0):
            m = l1(c)
            m.fit(xtr, ytr)
            auc = roc_auc_score(yva, m.predict_proba(xva)[:, 1]) if 0 < yva.sum() < len(yva) else 0
            if best is None or auc > best[0]:
                best = (auc, m)
        return best[1].predict_proba(xte)[:, 1], None
    from xgboost import DMatrix, XGBClassifier

    model = XGBClassifier(n_estimators=600, max_depth=3, learning_rate=0.03, subsample=0.8,
                          colsample_bytree=0.6, eval_metric="auc", early_stopping_rounds=50,
                          n_jobs=4, random_state=seed,
                          scale_pos_weight=float((ytr == 0).sum() / max(ytr.sum(), 1)))
    model.fit(xtr, ytr, eval_set=[(xva, yva)], verbose=False)
    # TreeSHAP, built into XGBoost: one column per input plus the bias, in
    # log-odds; rows sum to the logit. Only the early-stopped trees count.
    best = getattr(model, "best_iteration", None)
    contribs = model.get_booster().predict(
        DMatrix(xte), pred_contribs=True,
        iteration_range=(0, best + 1) if best is not None else (0, 0))
    yte = np.array([s["label"] for s in test])
    return model.predict_proba(xte)[:, 1], shap_rows(contribs[:, :-1], yte)


def shap_rows(contribs: np.ndarray, labels) -> list:
    """Mean TreeSHAP per channel and window summary (see :func:`summaries`).

    ``mean_abs`` is the mean |SHAP| over test landmarks, ``share`` its
    fraction of the total and ``rank`` its place (1 = largest);
    ``mean_positive`` / ``mean_negative`` are the signed means over
    landmarks with and without a DKA ahead (log-odds; positive pushes toward
    DKA). Means over fewer than ``MIN_PATIENTS`` landmarks are left blank.
    """
    from pyhealth.tasks.dka_osf_forecast import CHANNELS, SUMMARY_NAMES

    y = np.asarray(labels).astype(bool)
    absolute = np.abs(contribs).mean(axis=0)
    total = absolute.sum() or 1.0
    rank = {k: r + 1 for r, k in enumerate(np.argsort(-absolute, kind="stable"))}

    def mean(k, mask):
        return round(float(contribs[mask, k].mean()), 5) if mask.sum() >= MIN_PATIENTS else ""

    rows, k = [], 0
    for name, group, _ in CHANNELS:
        for stat in SUMMARY_NAMES:
            rows.append({"rank": rank[k], "channel": name, "group": group, "summary": stat,
                         "mean_abs": round(float(absolute[k]), 5),
                         "share": round(float(absolute[k] / total), 5),
                         "mean_positive": mean(k, y), "mean_negative": mean(k, ~y)})
            k += 1
    return sorted(rows, key=lambda r: r["rank"])


class EpochLog(logging.Handler):
    """Collects the Trainer's per-epoch training loss and validation scores.

    Only aggregate numbers (mean loss, AUCs) are kept; they are written to
    ``training_history.csv`` so a run shows whether the loss went down.
    """

    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.rows: list = []
        self._phase = None

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        if msg.startswith("--- Train epoch-"):
            self.rows.append({"epoch": int(msg.split("epoch-")[1].split(",")[0])})
            self._phase = "train"
        elif msg.startswith("--- Eval epoch-"):
            self._phase = "val"
        elif self.rows and ": " in msg and self._phase:
            key, _, value = msg.partition(": ")
            if key in ("loss", "roc_auc", "pr_auc"):
                try:
                    self.rows[-1][f"{self._phase}_{key}"] = round(float(value), 4)
                except ValueError:
                    pass


def build_deep(name: str, train):
    """A small PyHealth model of kind ``name`` for the daily series."""
    from pyhealth.models import RNN, StageAttentionNet, StageNet, Transformer

    if name == "rnn":
        return RNN(dataset=train, embedding_dim=16, hidden_dim=16, dropout=0.3)
    if name == "stagenet":
        return StageNet(dataset=train, embedding_dim=16, chunk_size=16, levels=2, dropout=0.3)
    if name == "stageattn":
        return StageAttentionNet(dataset=train, embedding_dim=16, chunk_size=16, levels=2,
                                 dropout=0.3)
    if name == "transformer":
        # One attention layer over the 90 days, each day one token; the
        # position code tells it which day is which.
        return Transformer(dataset=train, embedding_dim=16, heads=2, num_layers=1,
                           dropout=0.3, positional_encoding="sinusoidal")
    raise ValueError(f"unknown model {name}")


def empty_record(train):
    """The processed ``series`` of a look-back in which nothing was recorded.

    Every channel at its no-event value (NaN = not measured, 0 = no events),
    put through the training set's fitted processor: z-scored values and
    missing flags exactly as a real sample would get them. It is the
    baseline for integrated gradients, so an attribution says how much a
    recorded value moved the prediction away from "nothing on record".
    """
    from pyhealth.tasks.dka_osf_forecast import _DEFAULTS

    processor = train.input_processors["series"]
    days = int(np.asarray(train[0]["series"]).shape[0])
    return processor.process(np.tile(_DEFAULTS, (days, 1)).tolist()).float()


def pick_for_attribution(labels, n: int, seed: int) -> list:
    """Indices of at most ``n`` test landmarks to interpret, sorted.

    Up to half are positives (a DKA ahead), the rest negatives, drawn at
    random but the same on every run, so the positive means have enough
    landmarks.
    """
    y = np.asarray(labels).astype(bool)
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
    k_pos = min(len(pos), n // 2)
    k_neg = min(len(neg), n - k_pos)
    k_pos = min(len(pos), n - k_neg)
    pick = np.concatenate([rng.choice(pos, k_pos, replace=False),
                           rng.choice(neg, k_neg, replace=False)])
    return sorted(int(i) for i in pick)


def _rows(batch: dict, rows: list) -> dict:
    """The given rows of a collated batch (tensors and lists)."""
    import torch

    out = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor) and v.dim() > 0:
            out[k] = v[rows]
        elif isinstance(v, (list, tuple)):
            out[k] = [v[i] for i in rows]
        else:
            out[k] = v
    return out


def integrated_gradients(model, loader, baseline, steps: int, keep=None) -> np.ndarray:
    """Integrated gradients of the logit, ``samples x days x columns``.

    PyHealth's ``IntegratedGradients`` on the processed daily series: the
    input is blended from ``baseline`` (:func:`empty_record`) to the real
    values in ``steps`` steps, so every day and column (value or missing
    flag) gets its own attribution in log-odds; per sample they add up to
    the logit minus the baseline's logit. Only the samples at positions
    ``keep`` (sorted, in loader order) are attributed; None attributes all.
    Loader order.
    """
    from pyhealth.interpret.methods import IntegratedGradients

    model.eval()
    ig = IntegratedGradients(model, steps=steps)
    wanted = None if keep is None else set(keep)
    out, start = [], 0
    for batch in loader:
        size = len(batch["series"])
        if wanted is not None:
            rows = [i - start for i in range(start, start + size) if i in wanted]
            start += size
            if not rows:
                continue
            batch = _rows(batch, rows)
        x = batch["series"]
        base = baseline.to(x.device).expand_as(x).contiguous()
        attr = ig.attribute(**batch, baseline={"series": base})["series"]
        out.append(attr.detach().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 0, 0))


def attribution_rows(attr: np.ndarray, labels) -> tuple:
    """Where the attribution of each test landmark sits, by column, day and both.

    Each sample's |attribution| is scaled to sum to 1 (its *share*), so
    every landmark counts the same. Per cell: ``mean_share`` (all test
    landmarks), ``mean_share_positive`` (those with a DKA ahead) and
    ``mean_signed_positive`` (signed log-odds over those: positive pushes
    toward DKA). Means over fewer than ``MIN_PATIENTS`` landmarks are blank.

    Returns ``(channels, days, matrix)``: channels ranked by share (value
    and missing flag separately), the share per day before the landmark, and
    the days x columns map.
    """
    from pyhealth.tasks.dka_osf_forecast import CHANNELS

    y = np.asarray(labels).astype(bool)
    every = np.ones_like(y)
    n = len(CHANNELS)
    absolute = np.abs(attr)
    total = absolute.sum(axis=(1, 2), keepdims=True)
    share = absolute / np.where(total > 0, total, 1.0)

    def mean(values, mask, digits=4):
        if mask.sum() < MIN_PATIENTS:
            return ""
        return round(float(values[mask].mean()), digits)

    columns = [(name, group, part, j + (n if part == "missing_flag" else 0))
               for j, (name, group, _) in enumerate(CHANNELS)
               for part in ("value", "missing_flag")]
    by_col, signed_col = share.sum(axis=1), attr.sum(axis=1)
    channels = [{"channel": name, "group": group, "part": part,
                 "mean_share": mean(by_col[:, k], every),
                 "mean_share_positive": mean(by_col[:, k], y),
                 "mean_signed_positive": mean(signed_col[:, k], y)}
                for name, group, part, k in columns]
    order = np.argsort([-by_col[:, k].mean() for *_, k in columns], kind="stable")
    channels = [{"rank": r + 1, **channels[i]} for r, i in enumerate(order)]
    by_day = share.sum(axis=2)  # samples x days, oldest first
    days = by_day.shape[1]
    timeline = [{"days_before_landmark": days - t,
                 "mean_share": mean(by_day[:, t], every),
                 "mean_share_positive": mean(by_day[:, t], y)} for t in range(days)]
    matrix = [{"days_before_landmark": days - t, "channel": name, "group": group,
               "part": part, "mean_share": mean(share[:, t, k], every, 6),
               "mean_share_positive": mean(share[:, t, k], y, 6),
               "mean_signed_positive": mean(attr[:, t, k], y, 6)}
              for t in range(days) for name, group, part, k in columns]
    return channels, timeline, matrix


def deep(name, train, val, test, test_rows, args, device, out_dir, run_id):
    """Train model ``name`` on the split SampleDatasets.

    Returns the test probabilities (in ``test_rows`` order), the per-epoch
    history (training loss, validation loss and AUCs) and, for
    :data:`ATTRIBUTED` models, :func:`attribution_rows` (else None).
    """
    from pyhealth.datasets import get_dataloader
    from pyhealth.tasks.dka_osf_forecast import CHANNELS
    from pyhealth.trainer import Trainer

    n = len(CHANNELS)
    width = train.input_processors["series"].size()
    if width != 2 * n:
        raise RuntimeError(f"processed series has {width} columns, expected {2 * n}")

    def loader(ds, shuffle):
        return get_dataloader(ds, batch_size=args.batch_size, shuffle=shuffle)

    model = build_deep(name, train)
    trainer = Trainer(model=model, device=device, output_path=out_dir, exp_name=run_id,
                      metrics=["roc_auc", "pr_auc"])
    history = EpochLog()
    log = logging.getLogger("pyhealth.trainer")
    log.addHandler(history)
    try:
        trainer.train(train_dataloader=loader(train, True), val_dataloader=loader(val, False),
                      epochs=args.epochs, monitor="roc_auc",
                      optimizer_params={"lr": args.lr}, patience=args.patience)
    finally:
        log.removeHandler(history)
    # Score in test order: the loader keeps sample order when not shuffled.
    y_true, prob, _, pids = trainer.inference(loader(test, False), return_patient_ids=True)
    if (not np.array_equal(np.asarray(y_true).reshape(-1), [s["label"] for s in test_rows])
            or list(pids) != [s["patient_id"] for s in test_rows]):
        raise RuntimeError(f"{name} test predictions came back in a different order")
    attribution = None
    if name in ATTRIBUTED:
        labels = [s["label"] for s in test_rows]
        keep = pick_for_attribution(labels, args.ig_samples, args.seed)
        attr = integrated_gradients(model, loader(test, False), empty_record(train),
                                    args.ig_steps, keep)
        attribution = attribution_rows(attr, [labels[i] for i in keep])
    return np.asarray(prob).reshape(-1), history.rows, attribution


def write(path: Path, rows: list) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    # Every key of every row, in first-seen order: rows may differ (the
    # coin-flip row has no subgroup columns).
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def run(splits, args, out_root, ckpt_dir, run_id, diag) -> list:
    """Every model on one patient split, scored against coin flips.

    ``splits(seed)`` returns the ``(train, val, test)`` SampleDatasets (see
    :func:`make_splits`). Every model sees every channel. Writes the
    training history and attribution files to ``out_root`` as it goes.
    """
    results, history, shap = [], [], []
    channels, timeline, matrix = [], [], []
    device = args.device
    if any(m in DEEP for m in args.models) and device == "auto":
        import torch

        device = "cuda:0" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu")
    seed = args.seed
    with diag.stage("split"):
        train, val, test = splits(seed)
        rows = {"train": meta(train), "val": meta(val), "test": meta(test)}
    y = np.array([s["label"] for s in rows["test"]])
    pid = [s["patient_id"] for s in rows["test"]]
    n_pos_pat = len({s["patient_id"] for s in rows["test"] if s["label"]})
    print("-" * 70)
    print(f"Split (seed {seed}): {len({s['patient_id'] for s in rows['train']})} / "
          f"{len({s['patient_id'] for s in rows['val']})} / {len(set(pid))} patients; test "
          f"landmarks {len(y)}, positive {small(int(y.sum()), len(y))} from "
          f"{small(n_pos_pat, len(set(pid)))} patients")
    coin = coin_flips(y, seed=seed)
    print(f"  {'coin flips':<14}ROC-AUC {coin['roc_auc']:.3f} "
          f"({coin['roc_auc_low']:.2f}-{coin['roc_auc_high']:.2f})")
    base = {"run": run_id, "seed": seed, "test_landmarks": len(y),
            "test_positive_landmarks": small(int(y.sum()), len(y)),
            "test_positive_patients": small(n_pos_pat, len(set(pid)))}
    results.append({**base, "model": "coin_flips",
                    **{k: round(float(v), 4) for k, v in coin.items()}})
    cgm = [s["cgm_recent"] for s in rows["test"]]
    first = [not s["prior_dka"] for s in rows["test"]]

    def save(name, items):
        if out_root is not None:
            write(out_root / name, items)

    for name in args.models:
        with diag.stage(name):
            if name in DEEP:
                prob, epochs, attribution = deep(
                    name, train, val, test, rows["test"], args, device, ckpt_dir,
                    f"{run_id}_{name}")
                history.extend({"model": name, **e} for e in epochs)
                save("training_history.csv", history)
                if attribution is not None:
                    channels.extend({"model": name, **r} for r in attribution[0])
                    timeline.extend({"model": name, **r} for r in attribution[1])
                    matrix.extend({"model": name, **r} for r in attribution[2])
                    save("attribution_channels.csv", channels)
                    save("attribution_days.csv", timeline)
                    save("attribution_matrix.csv", matrix)
            else:
                prob, contribs = tabular(name, rows["train"], rows["val"], rows["test"], seed)
                if contribs is not None:
                    shap.extend({"model": name, **r} for r in contribs)
                    save("shap_xgboost.csv", shap)
        r = cluster_scores(y, prob, pid, seed=seed)
        beats = "beats coin flips" if r["roc_auc_low"] > coin["roc_auc_high"] else "within coin range"
        sub_cgm, sub_first = subgroup_auc(y, prob, cgm), subgroup_auc(y, prob, first)
        print(f"  {name:<14}ROC-AUC {r['roc_auc']:.3f} ({r['roc_auc_low']:.2f}-"
              f"{r['roc_auc_high']:.2f})  PR-AUC {r['pr_auc']:.3f}  -> {beats}"
              f"  | CGM-recent {sub_cgm or 'n/a'}  first-episode {sub_first or 'n/a'}")
        results.append({**base, "model": name,
                        **{k: round(float(v), 4) for k, v in r.items()},
                        "auc_cgm_recent": sub_cgm, "auc_first_episode": sub_first})
    if channels:
        print("  Top columns by integrated gradients (share of attribution):")
        for name in dict.fromkeys(c["model"] for c in channels):
            top = [c for c in channels if c["model"] == name][:5]
            print(f"    {name:<12}" + ", ".join(
                f"{c['channel']}{' (missing)' if c['part'] == 'missing_flag' else ''} "
                f"{c['mean_share']}" for c in top))
    return results


def main() -> None:
    args = parse_args()
    diag = RunDiagnostics(args.log_dir)
    out_root = Path(args.out_dir).expanduser() / diag.run_id
    ckpt_dir = str(Path(args.log_dir).expanduser() / "runs") if args.log_dir else "output"

    with diag.stage("setup"):
        import torch

        if "xgboost" in args.models and not args.count_only:
            torch.set_num_threads(1)
        from pyhealth.datasets import OSFDKADataset
        from pyhealth.tasks import DKAForecastOSF

        task = DKAForecastOSF(
            lookback_days=args.lookback_days, horizon_days=args.horizon_days,
            gap_days=args.gap_days, step_days=args.step_days, recovery_days=args.recovery_days,
            max_negatives=args.max_negatives or None)
        print(f"  settings: lookback={args.lookback_days}d gap={args.gap_days}d "
              f"horizon={args.horizon_days}d step={args.step_days}d "
              f"recovery={args.recovery_days}d max_negatives={args.max_negatives} "
              f"seed={args.seed} models={args.models}")

    with diag.stage("dataset"):
        dataset = OSFDKADataset(
            root=args.root, tables=DKAForecastOSF.tables(), config_path=args.config_path,
            dexcom_dir=args.dexcom_dir, glooko_root=args.glooko_root,
            derived_dir=args.derived_dir, rebuild=args.rebuild, cache_dir=args.cache_dir,
            num_workers=args.num_workers, dev=args.dev)

    splits = make_splits(dataset, task, args.num_workers)
    with diag.stage("set_task"):
        # Runs the task (cached after the first run) and splits by patient.
        samples = [r for part in splits(args.seed) for r in meta(part)]

    with diag.stage("data check"):
        counts, coverage = data_check(samples)
        write(out_root / "counts.csv", counts)
        write(out_root / "coverage.csv", coverage)
    if args.count_only or not samples:
        print(f"Saved aggregates to {out_root}")
        return

    results = run(splits, args, out_root, ckpt_dir, diag.run_id, diag)
    write(out_root / "summary.csv", results)
    print(f"Saved aggregates to {out_root}")
    print("Done.")


if __name__ == "__main__":
    main()
