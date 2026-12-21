"""DKA prediction on the OSF HealthCare extract.

Runs on NCSA Nightingale, where the data is. Loads the extract, builds
patient-level samples, prints the label distribution and, with ``--train``,
trains an MLP and reports test metrics.

The script prints only counts and metrics, never patient-level values. Small
counts can still identify people, so check output before sharing it off
Nightingale.

Examples:
    Label distribution only::

        python examples/osf_dka_prediction.py \\
            --root /projects/<group>/RITM0187468_DKA_CSV \\
            --cache-dir /projects/<group>/pyhealth_cache \\
            --task sanity

    Cohort counts, one row per patient: how many have CGM, their DKA rate,
    whether the first DKA falls before, during or after their CGM data, and
    how many DKAs have enough glucose before them to make positive windows::

        python examples/osf_dka_prediction.py --root ... --cache-dir ... \\
            --task cohort --window-days 14 --horizon-days 30

    Check EHR and insulin features before training on them: how many CGM
    segments have each one, for patients with and without DKA::

        python examples/osf_dka_prediction.py --root ... --cache-dir ... \\
            --task feature-audit --window-days 14 --exclude-days 14 --max-segments 8

    Prepare (link and flatten the glucose exports, write the config) and run
    in one call; later calls skip what is up to date::

        python examples/osf_dka_prediction.py --root ... --cache-dir ... \\
            --dexcom-dir /projects/<group>/unscrubbed_dexom \\
            --glooko-root /projects/<group>/Glooko --rebuild --task glucose-windows

    Train and evaluate::

        python examples/osf_dka_prediction.py \\
            --root /projects/<group>/RITM0187468_DKA_CSV \\
            --cache-dir /projects/<group>/pyhealth_cache \\
            --train --epochs 20

    Add daily CGM summaries (only patients with CGM data)::

        python examples/osf_dka_prediction.py ... --train --glucose

    Forecast a first DKA from the last 14 days of hourly CGM glucose, one
    window per day. ``--model`` picks the model, and with it the task's view
    (dense for RNN, StageNet and Transformer; jagged for RNN_V2; tabular for
    LogisticRegression)::

        python examples/osf_dka_prediction.py ... --task glucose-windows --train \\
            --model StageNet --window-days 14 --horizon-days 30

    Classify 14-day CGM segments (hourly steps) by whether the patient has
    DKA, leaving out 14 days either side of each DKA, with positive segments
    up-weighted in the loss (``--no-pos-weight`` turns that off). Test
    results are printed per segment and per patient (mean segment score)::

        python examples/osf_dka_prediction.py ... --task glucose-classification \\
            --train --model RNN --window-days 14 --exclude-days 14

    Add insulin, carbs, A1C, BMI, conditions, age and sex to each segment, and
    train the small multimodal model. It hides inputs at random in training
    (``--modality-dropout``) and is tested again with inputs hidden. A data
    check (class balance, patient overlap, missingness per label) comes
    before training; ``--count-only`` stops after it::

        python examples/osf_dka_prediction.py ... --task multimodal --train \\
            --batch-size 256 --lr 1e-3 --patience 5

    Compare models on the same patient split: ``--model all`` (XGBoost,
    LogisticRegression, RNN, Transformer, StageNet, StageAttentionNet) or a
    list such as ``--model XGBoost RNN``. XGBoost and LogisticRegression read
    window summaries (last, mean, min, max, share measured); the rest read
    the hourly series. One model failing doesn't stop the others. A table of
    test metrics ends the log and is saved as ``comparison_<run>.csv`` with
    the checkpoints::

        python examples/osf_dka_prediction.py ... --task glucose-classification \\
            --train --model all --epochs 20

    Check in minutes that a model can learn from these inputs, then stop (add
    ``--train`` to go on to training)::

        python examples/osf_dka_prediction.py ... --task multimodal --quick-check

    Compile the metrics of several runs, without copying anything else from
    their logs::

        python examples/osf_dka_results.py <log-dir>/*.log

Diagnostics: every stage (setup, dataset, task, model, train, evaluate) is
timed with its peak memory. A failure prints the stage, error type, code
location and a hint, and exits with the stage's code (see
``osf_dka_debug.STAGE_EXIT_CODES``); the full traceback, which can quote
data, goes only to ``--log-dir``.
"""

import argparse
import csv
import os
import sys
import time
from collections import Counter
from datetime import timedelta
from pathlib import Path

import numpy as np

# On macOS, xgboost and torch each bring an OpenMP runtime, and having both can
# crash either. So load xgboost only for runs that use it, before torch, and
# keep torch to one CPU thread in those runs (see main).
if {"XGBoost", "all"} & {arg.split("=")[-1] for arg in sys.argv}:
    try:
        import xgboost  # noqa: F401
    except Exception:  # noqa: BLE001 - optional; --model XGBoost reports it
        pass

sys.path.insert(0, str(Path(__file__).parent))
from osf_dka_debug import RunDiagnostics  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", required=True, help="Directory of the OSF DKA CSV files.")
    parser.add_argument(
        "--cache-dir",
        required=True,
        help="Cache directory inside protected project storage.",
    )
    parser.add_argument("--config-path", default=None, help="Optional YAML config override.")
    parser.add_argument("--dexcom-dir", help="Dexcom exports: link and flatten them if needed.")
    parser.add_argument("--glooko-root", help="Glooko folders: link and flatten them if needed.")
    parser.add_argument(
        "--derived-dir",
        help="Where the patient map, glucose tables and config go (default: <root>/glucose).",
    )
    parser.add_argument(
        "--output-dir",
        help="Model checkpoints and the training log (default: <log-dir>/runs, "
        "or ./output without a log dir).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="auto (CUDA, then Apple MPS, then CPU), cuda, cuda:N, mps or cpu.",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Redo linking, flattening and the config before loading.",
    )
    parser.add_argument(
        "--task",
        choices=["prediction", "sanity", "glucose-windows", "glucose-classification", "cohort",
                 "multimodal", "feature-audit"],
        default="prediction",
        help="cohort: one row per patient, prints CGM and DKA-timing counts "
             "(same --window-days and --horizon-days as glucose-windows). "
             "multimodal: glucose-classification plus insulin, carbs, A1C, BMI, "
             "conditions, age and sex. "
             "feature-audit: how often CGM segments have insulin, A1C, BMI and "
             "other EHR features, with and without DKA.",
    )
    parser.add_argument("--window-days", type=int, default=14,
                        help="glucose-windows and glucose-classification: days of CGM input.")
    parser.add_argument("--exclude-days", type=int, default=14,
                        help="glucose-classification: days either side of each DKA to leave out.")
    parser.add_argument("--max-segments", type=int, default=None,
                        help="glucose-classification: most segments per patient (default all).")
    parser.add_argument("--no-pos-weight", action="store_true",
                        help="glucose-classification: don't up-weight positive segments in the loss.")
    parser.add_argument("--horizon-days", type=int, default=30,
                        help="glucose-windows: days ahead to look for a first DKA.")
    parser.add_argument("--stride-days", type=int, default=1,
                        help="glucose-windows: days between prediction times.")
    parser.add_argument(
        "--model",
        nargs="+",
        choices=MODEL_CHOICES + ["all"],
        default=None,
        help="glucose tasks: one or more models, trained and tested in turn on the "
             "same patient split, then compared. 'all' is "
             f"{' '.join(ALL_MODELS)}. XGBoost and LogisticRegression read "
             "window summaries (tabular view), the others the hourly series. "
             "Default: RNN, or MultimodalStageAttentionNet for --task multimodal.",
    )
    parser.add_argument("--fields", nargs="+", default=["treatment", "labs", "conditions", "basics"],
                        choices=["treatment", "labs", "conditions", "basics"],
                        help="multimodal: inputs to add to glucose (treatment: insulin and carbs; "
                             "labs: A1C and BMI; basics: age and sex).")
    parser.add_argument("--modality-dropout", type=float, default=0.3,
                        help="MultimodalStageAttentionNet: chance of hiding each input in training.")
    parser.add_argument("--patience", type=int, default=None,
                        help="Stop after this many epochs without a better validation ROC-AUC.")
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--xgb-trees", type=int, default=1000,
                        help="XGBoost: most trees (early stopping on validation PR-AUC).")
    parser.add_argument("--train", action="store_true", help="Train and evaluate (an MLP, or --model for the glucose tasks).")
    parser.add_argument("--quick-check", action="store_true",
                        help="glucose-classification and multimodal: before training (or alone, "
                             "without --train), check in minutes that the inputs look right and "
                             "each neural model can learn from them.")
    parser.add_argument(
        "--count-only",
        action="store_true",
        help="Build every cache and print counts, but don't train, even with --train. "
             "Use it on a CPU node before a GPU training job with the same options.",
    )
    parser.add_argument(
        "--log-dir",
        default=os.environ.get("OSF_LOGS"),
        help="Protected folder for full tracebacks (default $OSF_LOGS).",
    )
    parser.add_argument(
        "--prepare-workers",
        type=int,
        default=None,
        help="Processes reading glucose files during preparation (default --num-workers).",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dev", action="store_true", help="Use the first 1000 patients only.")
    parser.add_argument(
        "--glucose",
        action="store_true",
        help="Add daily CGM summaries from Dexcom and Glooko; keeps only patients with CGM.",
    )
    return parser.parse_args()


MODEL_CHOICES = ["XGBoost", "LogisticRegression", "RNN", "Transformer", "StageNet",
                 "StageAttentionNet", "RNN_V2", "MultimodalStageAttentionNet"]
ALL_MODELS = MODEL_CHOICES[:6]
SEGMENT_TASKS = ("glucose-classification", "multimodal")
# The task view each model reads, where it isn't the model's first accepted view.
MODEL_VIEWS = {"XGBoost": "tabular", "LogisticRegression": "tabular"}


def model_class(name: str, models):
    return models.XGBoostModel if name == "XGBoost" else getattr(models, name)


def pick_device(choice: str, torch) -> str:
    """``auto`` picks CUDA, then Apple's Metal (MPS), then CPU."""
    if choice != "auto":
        return choice
    if torch.cuda.is_available():
        return "cuda:0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def print_labels(name: str, dataset) -> None:
    counts = Counter(int(sample["label"].item()) for sample in dataset)
    total = sum(counts.values())
    print(f"{name}: {total} samples")
    for label in (0, 1):
        share = 100 * counts[label] / total if total else 0.0
        print(f"  label {label}: {counts[label]} ({share:.1f}%)")


def print_cohort(stats: dict) -> None:
    """Prints :func:`summarize_cohort` counts (under 11 hidden), with shares."""
    def c(n):
        # Counts under 11 stay hidden so the printout can be shared.
        return "<11" if 0 < n < 11 else str(n)

    def share(n, d):
        if 0 < n < 11:
            return f"<11 / {c(d)}"
        return f"{n} / {c(d)} ({100 * n / d:.1f}%)" if d else f"{c(n)} / 0"

    def days(value):
        return "n/a" if value is None else f"{value:.0f} days"

    s = stats
    cgm, dka_cgm = s["patients_with_cgm"], s["dka_patients_with_cgm"]
    print("Cohort:")
    print(f"  patients: {c(s['patients'])}")
    print(f"  with CGM readings: {share(cgm, s['patients'])}")
    print(f"    Dexcom only {c(s['cgm_dexcom_only'])}, Glooko only {c(s['cgm_glooko_only'])}, "
          f"both {c(s['cgm_both_sources'])}")
    print(f"    Dexcom rows but no CGM readings: {c(s['dexcom_rows_but_no_readings'])}")
    print(f"    CGM but no diagnosis/encounter rows: {c(s['cgm_patients_without_ehr_rows'])}")
    print(f"    CGM per patient: median {days(s['median_cgm_days'])} with readings, "
          f"{days(s['median_cgm_span_days'])} first to last")
    print("DKA (any code):")
    print(f"  all patients: {share(s['dka_patients'], s['patients'])}")
    print(f"  with CGM: {share(dka_cgm, cgm)}")
    print(f"  without CGM: {share(s['dka_patients_without_cgm'], s['patients_without_cgm'])}")
    print("First DKA of CGM patients with DKA:")
    print(f"  before CGM starts: {share(s['cgm_dka_first_before_cgm'], dka_cgm)}, "
          f"median {days(s['median_days_first_dka_before_cgm'])} before")
    print(f"  during CGM: {share(s['cgm_dka_first_during_cgm'], dka_cgm)}")
    print(f"  after CGM ends: {share(s['cgm_dka_first_after_cgm'], dka_cgm)}")
    print(f"  no time on any DKA row: {share(s['cgm_dka_untimed_only'], dka_cgm)}")
    print(f"  DKA rows from diagnosis table {c(s['cgm_dka_rows_from_dx'])}, "
          f"from encounters {c(s['cgm_dka_rows_from_encounters'])}")
    print("Usable for window prediction (glucose coverage before the DKA):")
    print(f"  patients with any DKA during CGM: {c(s['cgm_patients_with_dka_during_cgm'])} "
          f"({c(s['dka_times_during_cgm'])} DKA times)")
    print(f"  patients whose first DKA is usable: {c(s['patients_first_dka_usable'])}")
    print(f"  patients with any usable DKA: {c(s['patients_any_dka_usable'])} "
          f"({c(s['dka_times_usable'])} DKA times)")
    print(f"  positive windows, first DKA only (glucose-windows task): "
          f"{c(s['positive_windows_first_dka'])}")
    print(f"  positive windows, any DKA (upper bound): {c(s['positive_windows_any_dka'])}")


def print_feature_audit(stats: dict) -> None:
    """Prints :func:`summarize_feature_audit` with small counts hidden."""
    from pyhealth.tasks.dka_osf_features import SEGMENT_FEATURES

    n = stats["patients"]

    def cell(count, total):
        if count == 0:
            return "0"
        if 0 < count < 11:
            return "<11"
        if 0 < total - count < 11:
            return "all but <11"
        return f"{count} ({100 * count / total:.0f}%)"

    print("Feature audit (CGM segments; label = any DKA code):")
    print(f"  patients: DKA {n[1]}, no DKA {n[0]}")
    print(f"  segments: DKA {stats['segments'][1]}, no DKA {stats['segments'][0]}")
    print("  Patients with it in any segment, and the average share of a patient's segments:")
    print(f"  {'feature':<42}{'DKA pts':>13}{'no DKA pts':>13}"
          f"{'DKA segs':>10}{'no DKA':>8}{'gap':>6}")
    for name, text in SEGMENT_FEATURES.items():
        (k1, s1), (k0, s0) = stats["features"][name][1], stats["features"][name][0]
        gap = 100 * (s1 - s0)
        note = "  LEAK RISK" if abs(gap) >= 15 else ""
        note += "  RARE" if max(s1, s0) < 0.3 else ""
        print(f"  {text:<42}{cell(k1, n[1]):>13}{cell(k0, n[0]):>13}"
              f"{100 * s1:>9.0f}%{100 * s0:>7.0f}%{gap:>+6.0f}{note}")
    print("  Conditions known by the last segment (a difference here is signal, not a fault):")
    for name, by_label in stats["conditions"].items():
        print(f"  {name:<42}{cell(by_label[1], n[1]):>13}{cell(by_label[0], n[0]):>13}")


def print_patient_results(trainer, test, batch_size, get_dataloader) -> dict:
    """Patient-level test metrics: each patient's score is their mean segment score."""
    from pyhealth.metrics.binary import binary_metrics_fn

    y_true, y_prob, _, patient_ids = trainer.inference(
        get_dataloader(test, batch_size=batch_size, shuffle=False), return_patient_ids=True
    )
    scores, labels = {}, {}
    for pid, truth, prob in zip(patient_ids, y_true.reshape(-1), y_prob.reshape(-1)):
        scores.setdefault(pid, []).append(float(prob))
        labels[pid] = int(truth)
    pids = sorted(scores)
    truth = np.array([labels[p] for p in pids])
    mean = np.array([np.mean(scores[p]) for p in pids])
    print(f"Test results per patient ({len(pids)} patients, {int(truth.sum())} with DKA):")
    if len(set(truth.tolist())) < 2:
        print("  skipped: the test patients don't have both labels")
        return {}
    results = binary_metrics_fn(truth, mean, metrics=["roc_auc", "pr_auc"])
    for metric, value in results.items():
        low, high = bootstrap_interval(truth, mean, metric)
        print(f"  {metric}: {value:.4f} (95% interval {low:.2f} to {high:.2f})")
    return results


def print_splits(train, val, test) -> None:
    """Label counts, samples per patient and positive patients per split."""
    for name, part in (("Train", train), ("Validation", val), ("Test", test)):
        print_labels(name, part)
        per_patient = Counter(s["patient_id"] for s in part)
        if per_patient:
            sizes = sorted(per_patient.values())
            print(f"  patients: {len(per_patient)}, samples per patient: "
                  f"median {sizes[len(sizes) // 2]}, max {sizes[-1]}")
            positives = Counter(
                s["patient_id"] for s in part if int(s["label"].item()) == 1
            )
            if positives:
                counts = sorted(positives.values())
                print(f"  patients with positive windows: {len(positives)}, "
                      f"positives per such patient: median {counts[len(counts) // 2]}, "
                      f"min {counts[0]}, max {counts[-1]}")
    if not train or len({int(s["label"].item()) for s in train}) < 2:
        print("  warning: the training split doesn't have both labels")
    weight = getattr(train.output_processors.get("label"), "weight", None)
    if weight is not None:
        print(f"  positive weight in the loss (training negatives / positives): "
              f"{float(weight.reshape(-1)[0]):.2f}")


# Column names of the numeric inputs, for the data check.
FIELD_COLUMNS = {"glucose": ["glucose"], "treatment": ["insulin", "carbs"],
                 "labs": ["A1C", "BMI"], "basics": ["age", "sex"]}


def check_splits(train, val, test) -> None:
    """Checks the prepared samples before training; stops if patients overlap.

    Prints the class balance by segment and by patient, how much a few
    patients dominate, and how often each input is measured per label (in the
    training split). Counts and shares only.
    """
    print("Data check:")
    parts = {"train": train, "validation": val, "test": test}
    labels = {name: {} for name in parts}  # patient -> segment labels
    for name, part in parts.items():
        for s in part:
            labels[name].setdefault(s["patient_id"], []).append(int(s["label"].item()))
    ids = [set(by) for by in labels.values()]
    if ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]:
        raise ValueError("The same patient is in more than one split.")
    print("  no patient is in two splits: ok")
    share = {}
    for name, by_patient in labels.items():
        n = sum(map(len, by_patient.values()))
        positive = sum(map(sum, by_patient.values()))
        patients = sum(1 for v in by_patient.values() if any(v))
        share[name] = 100 * positive / n if n else 0.0
        largest = sorted(map(len, by_patient.values()), reverse=True)
        top = largest[:max(1, len(largest) // 10)]
        print(f"  {name}: DKA {share[name]:.0f}% of segments, "
              f"{100 * patients / max(len(by_patient), 1):.0f}% of patients; "
              f"largest 10% of patients hold {100 * sum(top) / max(n, 1):.0f}% of segments")
        if not 0 < positive < n:
            print(f"    WARNING: {name} has only one label, so its ROC-AUC is undefined")
        if n and sum(top) > 0.25 * n:
            print("    note: a few patients hold many of the segments; "
                  "read the per-patient results too")
    if max(share.values()) - min(share.values()) > 10:
        print("  WARNING: the DKA share differs by more than 10 points between splits")

    measured = {0: Counter(), 1: Counter()}
    hourly = {0: {}, 1: {}}  # column -> per-segment share of hours measured
    total = Counter()
    for s in train:
        label = int(s["label"].item())
        total[label] += 1
        for key, processor in train.input_processors.items():
            value = s[key][0] if isinstance(s[key], tuple) else s[key]
            if key == "conditions":
                measured[label]["any diagnosis"] += float((value != 0).any())
            elif key in FIELD_COLUMNS and getattr(processor, "missing_indicator", False):
                # Flags follow the values; tabular series hold the measured share last.
                k = processor.n_features
                tabular = hasattr(processor, "summaries")
                seen = value[-k:] if tabular else 1 - value[..., k:]
                series = seen.dim() > 1
                if series:
                    seen = seen.mean(dim=0)
                for column, x in zip(FIELD_COLUMNS[key], seen.tolist()):
                    measured[label][column] += x
                    if series:
                        hourly[label].setdefault(column, []).append(x)
    if total[0] and total[1]:
        print("  Measured in training (hours of a segment, or segments with a value):")
        print(f"  {'':<16}{'DKA':>8}{'no DKA':>8}{'gap':>6}")
        for column in measured[0] | measured[1]:
            a, b = (100 * measured[k][column] / total[k] for k in (1, 0))
            flag = "  LEAK RISK" if abs(a - b) >= 15 else ""
            print(f"  {column:<16}{a:>7.0f}%{b:>7.0f}%{a - b:>+6.0f}{flag}")
        print_coverage(hourly)


# Bins of a segment's share of hours measured: (label, lowest share).
COVERAGE_BINS = [("0%", 0.0), ("1-24%", 1e-9), ("25-49%", 0.25), ("50-74%", 0.5),
                 ("75-99%", 0.75), ("100%", 1.0)]


def print_coverage(hourly: dict) -> None:
    """Prints how hourly coverage is spread over segments, per input and label.

    ``hourly[label][column]`` lists each training segment's share of hours
    with a value. An average of 50% can mean every segment is half full or
    half the segments are empty; this table tells the two apart.
    """
    columns = [c for c in hourly[1] if c in hourly[0]]
    if not columns:
        return
    print("  Coverage per segment (share of training segments by hours measured):")
    head = "".join(f"{name:>8}" for name, _ in COVERAGE_BINS)
    print(f"  {'':<16}{'':<7}{head}{'median':>8}")
    for column in columns:
        for label, text in ((1, "DKA"), (0, "no DKA")):
            values = np.asarray(hourly[label][column], dtype=float)
            edges = [low for _, low in COVERAGE_BINS[1:]]
            counts = np.bincount(np.searchsorted(edges, values, side="right"),
                                 minlength=len(COVERAGE_BINS))
            cells = "".join(f"{100 * c / len(values):>7.0f}%" for c in counts)
            print(f"  {column if label == 1 else '':<16}{text:<7}{cells}"
                  f"{100 * np.median(values):>7.0f}%")


def print_random_baseline(train, val, test, rounds: int = 1000, seed: int = 0) -> None:
    """What coin flips score on the test split, and the loss of a 50/50 guess.

    Printed in the same form as a model's test results (as models ``Random``
    and ``RandomPerPatient``), so ``osf_dka_results.py`` collects it; the
    ranges are the middle 95% of ``rounds`` draws, not a bootstrap.
    """
    import torch
    from pyhealth.metrics.binary import binary_metrics_fn

    label_processor = train.output_processors["label"]
    losses = []
    for part in (train, val, test):
        y = torch.tensor([[float(s["label"].item())] for s in part])
        losses.append(float(label_processor.loss(torch.zeros_like(y), y)) if len(y) else float("nan"))
    print("Loss of always predicting 50%, with the training loss weighting: "
          f"train {losses[0]:.4f}, validation {losses[1]:.4f}, test {losses[2]:.4f}")

    y = np.array([int(s["label"].item()) for s in test])
    ids, where = np.unique([s["patient_id"] for s in test], return_inverse=True)
    patient_y = np.zeros(len(ids), dtype=int)
    patient_y[where] = y
    if len(set(y)) < 2 or len(set(patient_y)) < 2:
        return
    counts = np.bincount(where)
    rng = np.random.default_rng(seed)

    def scores(segment):
        patient = np.bincount(where, weights=segment) / counts
        out = [binary_metrics_fn(t, p, metrics=["roc_auc", "pr_auc"])
               for t, p in ((y, segment), (patient_y, patient))]
        return [out[0]["roc_auc"], out[0]["pr_auc"], out[1]["roc_auc"], out[1]["pr_auc"]]

    for name, title, draw in (
        ("Random", "a coin flip per segment", lambda: rng.random(len(y))),
        ("RandomPerPatient", "one coin flip per patient, for all their segments",
         lambda: rng.random(len(ids))[where]),
    ):
        runs = np.array([scores(draw()) for _ in range(rounds)])
        mean, low, high = runs.mean(0), *np.percentile(runs, [2.5, 97.5], axis=0)
        print("-" * 70)
        print(f"Model {name}")
        print(f"  {title}; mean of {rounds} draws, (95% interval) = middle 95% of draws")
        print(f"Test results ({name}):")
        for i, metric in enumerate(("roc_auc", "pr_auc")):
            print(f"  {metric}: {mean[i]:.4f} (95% interval {low[i]:.2f} to {high[i]:.2f})")
        print(f"Test results per patient ({len(ids)} patients, {patient_y.sum()} with DKA):")
        for i, metric in enumerate(("roc_auc", "pr_auc"), start=2):
            print(f"  {metric}: {mean[i]:.4f} (95% interval {low[i]:.2f} to {high[i]:.2f})")
    print("-" * 70)


def bootstrap_interval(truth, scores, metric, rounds: int = 1000):
    """95% interval of a metric over resampled test patients; no retraining."""
    from pyhealth.metrics.binary import binary_metrics_fn

    rng = np.random.default_rng(0)
    values = []
    for _ in range(rounds):
        pick = rng.integers(0, len(truth), len(truth))
        if 0 < truth[pick].sum() < len(pick):
            values.append(binary_metrics_fn(truth[pick], scores[pick], metrics=[metric])[metric])
    return np.percentile(values, [2.5, 97.5])


def print_comparison(rows: list, test, path) -> None:
    """One line per model: test metrics per segment and per patient."""
    positives = sum(int(s["label"].item()) for s in test)
    patients = {s["patient_id"]: int(s["label"].item()) for s in test}
    print("Model comparison (test split):")
    print(f"  chance PR-AUC: {positives / max(len(test), 1):.4f} per segment, "
          f"{sum(patients.values()) / max(len(patients), 1):.4f} per patient")
    cols = ["segment roc_auc", "segment pr_auc", "patient roc_auc", "patient pr_auc"]
    print(f"  {'model':<30}" + "".join(f"{c:>17}" for c in cols) + f"{'minutes':>9}")
    for row in rows:
        cells = "".join(
            f"{row[c]:>17.4f}" if isinstance(row.get(c), float) else f"{'-':>17}" for c in cols
        )
        status = "" if row["status"] == "ok" else f"  ({row['status']})"
        print(f"  {row['model']:<30}{cells}{row['minutes']:>9.1f}{status}")
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["model", "status", "minutes"] + cols)
            writer.writeheader()
            writer.writerows(rows)
        print(f"  saved: {path}")


def main() -> None:
    args = parse_args()
    diag = RunDiagnostics(args.log_dir)

    with diag.stage("setup"):
        diag.environment({
            "root": args.root, "cache dir": args.cache_dir, "log dir": args.log_dir,
            "glucose dir": args.derived_dir or str(Path(args.root) / "glucose"),
            "dexcom dir": args.dexcom_dir, "glooko root": args.glooko_root,
        })
        import torch

        import pyhealth.models as models
        from pyhealth.datasets import OSFDKADataset, PatientSplit
        from pyhealth.tasks import (
            DKACohortOSF,
            DKAFeatureAuditOSF,
            DKAGlucoseClassificationOSF,
            DKAGlucoseWindowsOSF,
            DKAMultimodalClassificationOSF,
            DKAPredictionOSF,
            DKASanityCheckOSF,
        )
        from pyhealth.tasks.dka_osf import summarize_cohort
        from pyhealth.tasks.dka_osf_features import summarize_feature_audit

        device = pick_device(args.device, torch)
        print(f"  device: {device}")
        # Read back by osf_dka_results.py, which compiles runs.
        print(f"  settings: task={args.task} window_days={args.window_days} "
              f"exclude_days={args.exclude_days} max_segments={args.max_segments} "
              f"seed={args.seed} modality_dropout={args.modality_dropout} "
              f"fields={'+'.join(args.fields)}")
        model_names = list(dict.fromkeys(
            m for name in args.model or (
                ["MultimodalStageAttentionNet"] if args.task == "multimodal" else ["RNN"])
            for m in (ALL_MODELS if name == "all" else [name])
        ))
        glucose_task = args.task in ("glucose-windows", *SEGMENT_TASKS)
        if glucose_task and "XGBoost" in model_names:
            # xgboost's OpenMP and torch's own copy deadlock once both have run
            # parallel loops. Torch on one CPU thread never starts one; the
            # neural models train on the GPU, so this costs little.
            torch.set_num_threads(1)
            print("  torch CPU threads: 1 (XGBoost shares the process)")
        # One task per view: models that read the same view share its samples.
        tasks, view_of = {}, {}
        for name in model_names if glucose_task else []:
            if name == "XGBoost":
                import xgboost  # noqa: F401 - fail here, not after hours of task building
            pick = ({"view": MODEL_VIEWS[name]} if name in MODEL_VIEWS
                    else {"model": model_class(name, models)})
            if args.task == "glucose-windows":
                candidate = DKAGlucoseWindowsOSF(
                    window=timedelta(days=args.window_days),
                    horizon=timedelta(days=args.horizon_days),
                    stride=timedelta(days=args.stride_days),
                    **pick,
                )
            else:
                multimodal = args.task == "multimodal"
                if multimodal:
                    pick["fields"] = args.fields
                task_class = (DKAMultimodalClassificationOSF if multimodal
                              else DKAGlucoseClassificationOSF)
                candidate = task_class(
                    window=timedelta(days=args.window_days),
                    exclude=timedelta(days=args.exclude_days),
                    max_segments=args.max_segments,
                    pos_weight=None if args.no_pos_weight else "balanced",
                    **pick,
                )
            tasks.setdefault(candidate.view, candidate)
            view_of[name] = candidate.view
        if glucose_task:
            task = next(iter(tasks.values()))
            print(f"  task: {task.task_name}, positive weighting: "
                  f"{getattr(task, 'pos_weight', None) or 'off'}")
            for view in tasks:
                print(f"  view {view}: {', '.join(m for m in model_names if view_of[m] == view)}")
        elif args.task == "cohort":
            task = DKACohortOSF(
                window=timedelta(days=args.window_days),
                horizon=timedelta(days=args.horizon_days),
            )
            print(f"  task: {task.task_name}")
        elif args.task == "feature-audit":
            task = DKAFeatureAuditOSF(
                window=timedelta(days=args.window_days),
                exclude=timedelta(days=args.exclude_days),
                max_segments=args.max_segments,
            )
            print(f"  task: {task.task_name}, max segments: {args.max_segments or 'all'}")
        else:
            task = DKAPredictionOSF(glucose=args.glucose)
            print(f"  task: {task.task_name}")
        if args.train and device == "cpu" and not args.count_only:
            print("  warning: training on CPU (no CUDA or Apple GPU found)")

    with diag.stage("dataset"):
        dataset = OSFDKADataset(
            root=args.root,
            tables=task.tables(),
            config_path=args.config_path,
            dexcom_dir=args.dexcom_dir,
            glooko_root=args.glooko_root,
            derived_dir=args.derived_dir,
            rebuild=args.rebuild,
            prepare_workers=args.prepare_workers,
            cache_dir=args.cache_dir,
            num_workers=args.num_workers,
            dev=args.dev,
        )
        for step in ("map", "glucose"):
            if step in dataset.preparation:
                print(f"Prepared {step}:")
                for key, value in dataset.preparation[step].items():
                    print(f"  {key}: {value}")
        if "tables" in dataset.preparation:
            print(f"  config rewritten: {len(dataset.preparation['tables'])} tables")
        if not {"map", "glucose", "tables"} & set(dataset.preparation):
            print("  preparation: up to date, nothing rebuilt")
        print(f"  patients in the loaded tables: {len(dataset.unique_patient_ids)}")

    with diag.stage("task"):
        if args.task == "sanity":
            print_labels("All patients", dataset.set_task(DKASanityCheckOSF()))
            return
        if args.task == "cohort":
            print_cohort(summarize_cohort(dataset.set_task(task)))
            return
        if args.task == "feature-audit":
            print_feature_audit(summarize_feature_audit(dataset.set_task(task)))
            return
        # Processors are fitted on the training patients only. Splitting by
        # patient keeps one patient's overlapping windows in a single split;
        # the same seed gives every view the same patients.
        splits = {}
        for view, view_task in (tasks.items() if glucose_task else [(None, task)]):
            splits[view] = dataset.set_task(
                view_task, split=PatientSplit(ratios=(0.8, 0.1, 0.1), seed=args.seed)
            )
            if len(splits) == 1:
                print_splits(*splits[view])
                if args.task in SEGMENT_TASKS:
                    check_splits(*splits[view])
                    print_random_baseline(*splits[view])
            else:
                first = next(iter(splits.values()))
                same = all(len(a) == len(b) for a, b in zip(first, splits[view]))
                print(f"  view {view}: {' / '.join(str(len(x)) for x in splits[view])} "
                      f"train / validation / test samples"
                      f"{'' if same else ' - WARNING: differs from the first view'}")
    if args.quick_check and args.task in SEGMENT_TASKS and not args.count_only:
        from osf_dka_quick_check import quick_check

        for name in model_names:
            if view_of[name] == "dense":
                train, val, _ = splits["dense"]
                with diag.stage("quick check"):
                    quick_check(name, lambda: build_model(name, train, args, models),
                                train, val, device, seed=args.seed)
    if not args.train or args.count_only:
        print("Done (no training).")
        return

    # Checkpoints and training logs are trained on patient data: keep them
    # with it, not in ./output of the working directory.
    output_dir = args.output_dir or (str(Path(args.log_dir) / "runs") if args.log_dir else None)
    if not glucose_task:
        model_names, view_of = ["MLP"], {"MLP": None}
    rows = []
    for name in model_names:
        print("-" * 70)
        print(f"Model {name}")
        start = time.monotonic()
        try:
            row = train_and_test(name, splits[view_of[name]], args, device, output_dir,
                                 diag, glucose_task)
        except SystemExit:
            if len(model_names) == 1:
                raise
            print(f"  {name} failed; going on with the next model")
            row = {"status": "failed"}
        row.update(model=name, minutes=(time.monotonic() - start) / 60)
        rows.append(row)
    if len(rows) > 1:
        print("=" * 70)
        test = splits[view_of[model_names[0]]][2]
        path = Path(output_dir) / f"comparison_{diag.run_id}.csv" if output_dir else None
        print_comparison(rows, test, path)


def build_model(name, train, args, models):
    """A new neural model for the training split."""
    if name == "MultimodalStageAttentionNet":
        return models.MultimodalStageAttentionNet(train, modality_dropout=args.modality_dropout)
    if name == "RNN_V2":
        return models.RNN_V2(dataset=train, embedding_dim={"glucose": [{"values": 128}]})
    return model_class(name, models)(dataset=train)


def train_and_test(name, split, args, device, output_dir, diag, glucose_task) -> dict:
    """Builds, trains and tests one model; returns its test metrics."""
    import torch

    import pyhealth.models as models
    from pyhealth.datasets import get_dataloader
    from pyhealth.trainer import Trainer

    train, val, test = split
    trees = name == "XGBoost"
    torch.manual_seed(args.seed)

    with diag.stage("model"):
        if not glucose_task:
            model = models.MLP(dataset=train)
        elif trees:
            model = models.XGBoostModel(
                train,
                n_estimators=args.xgb_trees,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                early_stopping_rounds=50,
                eval_metric="aucpr",
                scale_pos_weight=None if args.no_pos_weight else "balanced",
                random_state=args.seed,
            )
        else:
            model = build_model(name, train, args, models)
        if trees:
            print(f"  model: XGBoostModel, up to {args.xgb_trees} trees, "
                  f"positive weighting: {'off' if args.no_pos_weight else 'balanced'}")
        else:
            n_params = sum(p.numel() for p in model.parameters())
            print(f"  model: {type(model).__name__}, {n_params:,} parameters")
            # One batch forward first: shape and device errors show up here, fast.
            batch = next(iter(get_dataloader(train, batch_size=min(args.batch_size, 32),
                                             shuffle=False)))
            model.to(device)
            with torch.no_grad():
                out = model(**batch)
            print(f"  smoke batch ok: loss {float(out['loss']):.4f}")

    with diag.stage("train"):
        trainer = Trainer(
            model=model,
            # The trees fit on the CPU; Trainer only runs their predictions.
            device="cpu" if trees else device,
            output_path=output_dir,
            exp_name=f"{diag.run_id}_{name}",
            metrics=["pr_auc", "roc_auc", "accuracy", "f1"],
        )
        if trees:
            model.fit(
                get_dataloader(train, batch_size=args.batch_size, shuffle=False),
                val_data=get_dataloader(val, batch_size=args.batch_size, shuffle=False),
            )
            best = getattr(model.estimators_[0], "best_iteration", None)
            print(f"  trees used (best on validation): "
                  f"{'all' if best is None else best + 1}")
            if trainer.exp_path:
                trainer.save_ckpt(str(Path(trainer.exp_path) / "best.ckpt"))
        else:
            trainer.train(
                train_dataloader=get_dataloader(train, batch_size=args.batch_size, shuffle=True),
                val_dataloader=get_dataloader(val, batch_size=args.batch_size, shuffle=False),
                epochs=args.epochs,
                monitor="roc_auc",
                optimizer_params={"lr": args.lr},
                weight_decay=args.weight_decay,
                patience=args.patience,
            )
        if trainer.exp_path:
            print(f"  checkpoints and training log: {trainer.exp_path}")
        if device.startswith("cuda"):
            print(f"  peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
        elif device == "mps" and not trees:
            print(f"  Apple GPU memory in use: {torch.mps.driver_allocated_memory() / 1e9:.1f} GB")

    with diag.stage("evaluate"):
        results = trainer.evaluate(
            get_dataloader(test, batch_size=args.batch_size, shuffle=False)
        )
        print(f"Test results ({name}):")
        for metric, value in results.items():
            print(f"  {metric}: {value:.4f}")
        row = {"status": "ok",
               "segment roc_auc": float(results.get("roc_auc", float("nan"))),
               "segment pr_auc": float(results.get("pr_auc", float("nan")))}
        if args.task in SEGMENT_TASKS:
            per_patient = print_patient_results(trainer, test, args.batch_size, get_dataloader)
            for metric, value in per_patient.items():
                row[f"patient {metric}"] = float(value)
        if name == "MultimodalStageAttentionNet" and len(model.feature_keys) > 1:
            # The same trained model with inputs hidden: what does each add?
            keys = model.feature_keys
            print("Same model with inputs hidden at test time:")
            for title, hidden in [
                ("glucose only", [k for k in keys if k != "glucose"]),
                ("without glucose", ["glucose"]),
                *[(f"without {k}", [k]) for k in keys if k != "glucose"],
            ]:
                print(f"[{title}]")
                with model.hide(*hidden):
                    print_patient_results(trainer, test, args.batch_size, get_dataloader)
    if device == "mps":
        torch.mps.empty_cache()
    return row


if __name__ == "__main__":
    main()
