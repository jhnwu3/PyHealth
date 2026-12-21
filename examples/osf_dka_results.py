"""Collects model results from ``osf_dka_prediction.py`` logs into two CSVs.

Logs can hold file paths, tracebacks and other text that must stay in
protected storage. This script copies only what it recognizes: known model,
metric and setting names, and numbers. Everything else is dropped, and patient
counts under 11 are written as ``<11``.

It writes to a folder outside the protected one (by default ``dka_results``
next to this repository, so results aren't committed by accident):

- ``results.csv``: one row per run, model and set of inputs, with test metrics
  per segment and per patient.
Also reads the ``log.txt`` the PyHealth Trainer keeps for each model (in
``--output-dir``, ``<log-dir>/runs`` or ``./output``); those hold training
curves only, under the folder's name as the run.

- ``history.csv``: training loss and validation metrics after each epoch.
- ``plots/<run>.png``: those curves, one line per model (needs matplotlib).

Run it again at any time, also while a model is training: a run that was
collected before is replaced, and other runs are kept.

Example:
    python examples/osf_dka_results.py <log-dir>/*.log
    python examples/osf_dka_results.py output/*/log.txt
"""

import argparse
import csv
import re
from pathlib import Path
from typing import Optional

MODELS = ("Random", "RandomPerPatient", "MLP", "XGBoost", "LogisticRegression", "RNN", "Transformer", "StageNet",
          "StageAttentionNet", "RNN_V2", "MultimodalStageAttentionNet")
METRICS = ("roc_auc", "pr_auc", "accuracy", "f1", "loss")
HIDDEN = ("glucose only", "without glucose", "without treatment", "without labs",
          "without conditions", "without basics")
SETTINGS = ("task", "window_days", "exclude_days", "max_segments", "seed",
            "modality_dropout", "fields")
TASKS = {"DKAGlucoseClassificationOSF": "glucose-classification",
         "DKAMultimodalClassificationOSF": "multimodal",
         "DKAGlucoseWindowsOSF": "glucose-windows"}

RUN_COLUMNS = ["run", "commit", *SETTINGS, "train_segments", "val_segments", "test_segments"]
RESULT_COLUMNS = [
    *RUN_COLUMNS, "model", "inputs", "status", "parameters", "epochs_done", "epochs",
    "batch_size", "lr", "patience", "train_minutes", "test_patients", "test_dka_patients",
    *(f"segment_{m}" for m in METRICS),
    *(f"patient_{m}{end}" for m in ("roc_auc", "pr_auc") for end in ("", "_low", "_high")),
]
HISTORY_COLUMNS = ["run", "model", "epoch", "train_loss", *(f"val_{m}" for m in METRICS)]

NUMBER = r"-?\d+(?:\.\d+)?(?:e-?\d+)?"
METRIC = re.compile(rf"({'|'.join(METRICS)}): ({NUMBER})"
                    rf"(?: \(95% interval ({NUMBER}) to ({NUMBER})\))?")
SETTING_VALUES = re.compile(r"glucose-classification|glucose-windows|multimodal|None|"
                            r"(?:treatment|labs|conditions|basics|\+)+|" + NUMBER)


def small(count: int, total: int) -> str:
    """A patient count, hidden when it or its complement is under 11."""
    if 0 < count < 11:
        return "<11"
    return "all but <11" if 0 < total - count < 11 else str(count)


def parse_log(text: str, trainer_run: Optional[str] = None) -> tuple[list, list]:
    """Result rows and per-epoch rows of every run in one log.

    ``trainer_run`` names the run of a Trainer ``log.txt``, which has no
    setup lines; its model is read from the model's printout.
    """
    results, history = [], []
    run, row, base, epoch, target = {}, None, None, None, None
    if trainer_run:
        run = {"run": trainer_run}
    # Progress bars redraw with carriage returns; treat each redraw as a line.
    for line in re.split(r"[\r\n]+", text):
        # The Trainer's own log stamps each line.
        line = re.sub(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d ", "", line.strip())
        if (trainer_run and base is None and (m := re.fullmatch(r"(\w+)\(", line))
                and m[1] in MODELS):
            row = base = {**run, "model": m[1], "inputs": "all", "status": "trainer log"}
            results.append(row)
        elif m := re.fullmatch(r"\[(\d\d:\d\d:\d\d)\] Stage setup: start", line):
            run = {"start": m[1].replace(":", "")}
            row = base = epoch = target = None
        elif m := re.fullmatch(r"code commit ([0-9a-f]{7,40})", line):
            run["commit"] = m[1][:8]
            run["run"] = f"{m[1][:8]}-{run.get('start', 'unknown')}"
        elif line.startswith("settings: "):
            for key, value in re.findall(r"(\w+)=(\S+)", line):
                if key in SETTINGS and SETTING_VALUES.fullmatch(value):
                    run[key] = value
        elif (m := re.fullmatch(r"task: (\w+), positive weighting: \w+", line)) and m[1] in TASKS:
            run["task"] = TASKS[m[1]]
        elif m := re.fullmatch(r"(Train|Validation|Test): (\d+) samples", line):
            split = {"Train": "train", "Validation": "val", "Test": "test"}[m[1]]
            run[f"{split}_segments"] = m[2]
        elif (m := re.fullmatch(r"Model (\w+)", line)) and m[1] in MODELS:
            row = base = {**run, "model": m[1], "inputs": "all", "status": "unfinished"}
            results.append(row)
            epoch = target = None
        elif base is None:
            continue
        elif m := re.fullmatch(r"model: \w+, ([\d,]+) parameters", line):
            base["parameters"] = m[1].replace(",", "")
        elif m := re.fullmatch(r"Batch size: (\d+)", line):
            base["batch_size"] = m[1]
        elif m := re.fullmatch(rf"Optimizer params: \{{'lr': ({NUMBER})\}}", line):
            base["lr"] = m[1]
        elif m := re.fullmatch(r"(Epochs|Patience): (\d+|None)", line):
            base[m[1].lower()] = m[2]
        elif m := re.fullmatch(r"--- (Train|Eval) epoch-(\d+), step-\d+ ---", line):
            if m[1] == "Train":
                epoch = {"run": run.get("run"), "model": base["model"], "epoch": int(m[2]) + 1}
                history.append(epoch)
                base["epochs_done"] = int(m[2]) + 1
            target = m[1]
        elif m := re.fullmatch(r"\[\d\d:\d\d:\d\d\] Stage train: done in (\d+)s, .*", line):
            base["train_minutes"] = f"{int(m[1]) / 60:.1f}"
            target = None
        elif (m := re.fullmatch(r"Test results \((\w+)\):", line)) and m[1] == base["model"]:
            base["status"], target = "ok", "segment"
        elif m := re.fullmatch(
            r"Test results per patient \((\d+) patients, (\d+) with DKA\):", line
        ):
            total, positive = int(m[1]), int(m[2])
            row["test_patients"] = small(total, total)
            row["test_dka_patients"] = small(positive, total)
            target = "patient"
        elif line[1:-1] in HIDDEN and line[0] + line[-1] == "[]":
            row = {k: v for k, v in base.items() if not k.startswith(("segment_", "patient_"))}
            row["inputs"] = line[1:-1]
            results.append(row)
            target = None
        elif target and (m := METRIC.fullmatch(line)):
            if target == "Train":
                if m[1] == "loss":
                    epoch["train_loss"] = m[2]
            elif target == "Eval":
                if epoch is not None:
                    epoch[f"val_{m[1]}"] = m[2]
            elif f"{target}_{m[1]}" in RESULT_COLUMNS:
                row[f"{target}_{m[1]}"] = m[2]
                if m[3] and target == "patient":
                    row[f"patient_{m[1]}_low"], row[f"patient_{m[1]}_high"] = m[3], m[4]
    return [r for r in results if r.get("run")], [h for h in history if h["run"]]


def merge(path: Path, columns: list, rows: list, runs: set) -> list:
    """Replaces ``runs`` in a CSV by the new rows; keeps the others."""
    kept = []
    if path.exists():
        with open(path, newline="") as f:
            kept = [r for r in csv.DictReader(f) if r["run"] not in runs]
    merged = kept + rows
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore", restval="")
        writer.writeheader()
        writer.writerows(merged)
    return merged


def plot_history(rows: list, path: Path) -> None:
    """Loss and validation ROC-AUC per epoch of one run, one line per model."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    panels = [("train_loss", "Training loss"), ("val_loss", "Validation loss"),
              ("val_roc_auc", "Validation ROC-AUC")]
    models = list(dict.fromkeys(r["model"] for r in rows))
    for ax, (column, title) in zip(axes, panels):
        for model in models:
            points = [(int(r["epoch"]), float(r[column])) for r in rows
                      if r["model"] == model and r.get(column)]
            if points:
                ax.plot(*zip(*points), marker="o", markersize=3, label=model)
        if column == "val_roc_auc":
            ax.axhline(0.5, color="grey", linestyle="--", linewidth=1, label="chance")
        ax.set(title=title, xlabel="epoch")
        ax.grid(alpha=0.3)
    axes[-1].legend(fontsize=8)
    fig.suptitle(f"Run {rows[0]['run']}")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("logs", nargs="+", type=Path, help="Logs of osf_dka_prediction.py.")
    parser.add_argument("--out", type=Path,
                        default=Path(__file__).resolve().parents[2] / "dka_results",
                        help="Results folder (default: dka_results next to the repository).")
    args = parser.parse_args()

    runs, history = {}, {}
    for log in args.logs:
        trainer_run = log.parent.name if log.name == "log.txt" else None
        rows, epochs = parse_log(log.read_text(errors="replace"), trainer_run)
        for run in {r["run"] for r in rows}:
            mine = [r for r in rows if r["run"] == run]
            steps = [h for h in epochs if h["run"] == run]
            # Two logs can hold the same run, one of them an older copy.
            progress = (sum(r["status"] == "ok" for r in mine), len(steps))
            if run not in runs or progress > runs[run][0]:
                runs[run], history[run] = (progress, mine), steps
    if not runs:
        print("No model results found in these logs.")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    rows = merge(args.out / "results.csv", RESULT_COLUMNS,
                 [r for _, mine in runs.values() for r in mine], set(runs))
    merge(args.out / "history.csv", HISTORY_COLUMNS,
          [h for steps in history.values() for h in steps], set(runs))

    try:
        for run, steps in history.items():
            if steps:
                plot_history(steps, args.out / "plots" / f"{run}.png")
    except ImportError:
        print("matplotlib isn't installed: no plots")

    columns = ["segment_roc_auc", "segment_pr_auc", "patient_roc_auc", "patient_pr_auc"]
    print(f"{'run':<17}{'model':<29}{'inputs':<20}{'epochs':>7}"
          + "".join(f"{c.replace('_', ' '):>17}" for c in columns) + "  status")
    for r in rows:
        print(f"{r['run']:<17}{r['model']:<29}{r['inputs']:<20}{r.get('epochs_done') or '-':>7}"
              + "".join(f"{r.get(c) or '-':>17}" for c in columns) + f"  {r['status']}")
    print(f"Updated {len(runs)} run(s) in {args.out}: results.csv, history.csv, plots/")


if __name__ == "__main__":
    main()
