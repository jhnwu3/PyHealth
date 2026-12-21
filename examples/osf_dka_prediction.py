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

Diagnostics: every stage (setup, dataset, task, model, train, evaluate) is
timed with its peak memory. A failure prints the stage, error type, code
location and a hint, and exits with the stage's code (see
``osf_dka_debug.STAGE_EXIT_CODES``); the full traceback, which can quote
data, goes only to ``--log-dir``.
"""

import argparse
import os
import sys
from collections import Counter
from datetime import timedelta
from pathlib import Path

import numpy as np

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
        choices=["prediction", "sanity", "glucose-windows", "glucose-classification", "cohort"],
        default="prediction",
        help="cohort: one row per patient, prints CGM and DKA-timing counts "
             "(same --window-days and --horizon-days as glucose-windows).",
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
        choices=["RNN", "StageNet", "Transformer", "RNN_V2", "LogisticRegression"],
        default="RNN",
        help="glucose-windows: the model; the task uses the view it reads.",
    )
    parser.add_argument("--train", action="store_true", help="Train and evaluate the model (an MLP, or --model for glucose-windows).")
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
    """Prints :func:`summarize_cohort` counts, with shares where they help."""
    def share(n, d):
        return f"{n} / {d} ({100 * n / d:.1f}%)" if d else f"{n} / 0"

    def days(value):
        return "n/a" if value is None else f"{value:.0f} days"

    s = stats
    cgm, dka_cgm = s["patients_with_cgm"], s["dka_patients_with_cgm"]
    print("Cohort:")
    print(f"  patients: {s['patients']}")
    print(f"  with CGM readings: {share(cgm, s['patients'])}")
    print(f"    Dexcom only {s['cgm_dexcom_only']}, Glooko only {s['cgm_glooko_only']}, "
          f"both {s['cgm_both_sources']}")
    print(f"    Dexcom rows but no CGM readings: {s['dexcom_rows_but_no_readings']}")
    print(f"    CGM but no diagnosis/encounter rows: {s['cgm_patients_without_ehr_rows']}")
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
    print(f"  DKA rows from diagnosis table {s['cgm_dka_rows_from_dx']}, "
          f"from encounters {s['cgm_dka_rows_from_encounters']}")
    print("Usable for window prediction (glucose coverage before the DKA):")
    print(f"  patients with any DKA during CGM: {s['cgm_patients_with_dka_during_cgm']} "
          f"({s['dka_times_during_cgm']} DKA times)")
    print(f"  patients whose first DKA is usable: {s['patients_first_dka_usable']}")
    print(f"  patients with any usable DKA: {s['patients_any_dka_usable']} "
          f"({s['dka_times_usable']} DKA times)")
    print(f"  positive windows, first DKA only (glucose-windows task): "
          f"{s['positive_windows_first_dka']}")
    print(f"  positive windows, any DKA (upper bound): {s['positive_windows_any_dka']}")


def print_patient_results(trainer, test, batch_size, get_dataloader) -> None:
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
        return
    for metric, value in binary_metrics_fn(truth, mean, metrics=["roc_auc", "pr_auc"]).items():
        print(f"  {metric}: {value:.4f}")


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
        from pyhealth.datasets import OSFDKADataset, PatientSplit, get_dataloader
        from pyhealth.models import MLP
        from pyhealth.tasks import (
            DKACohortOSF,
            DKAGlucoseClassificationOSF,
            DKAGlucoseWindowsOSF,
            DKAPredictionOSF,
            DKASanityCheckOSF,
        )
        from pyhealth.tasks.dka_osf import summarize_cohort
        from pyhealth.trainer import Trainer

        device = pick_device(args.device, torch)
        print(f"  device: {device}")
        if args.task == "glucose-windows":
            task = DKAGlucoseWindowsOSF(
                window=timedelta(days=args.window_days),
                horizon=timedelta(days=args.horizon_days),
                stride=timedelta(days=args.stride_days),
                model=getattr(models, args.model),
            )
            print(f"  task: {task.task_name}, view: {task.view}")
        elif args.task == "glucose-classification":
            task = DKAGlucoseClassificationOSF(
                window=timedelta(days=args.window_days),
                exclude=timedelta(days=args.exclude_days),
                max_segments=args.max_segments,
                pos_weight=None if args.no_pos_weight else "balanced",
                model=getattr(models, args.model),
            )
            print(f"  task: {task.task_name}, view: {task.view}, "
                  f"positive weighting: {task.pos_weight or 'off'}")
        elif args.task == "cohort":
            task = DKACohortOSF(
                window=timedelta(days=args.window_days),
                horizon=timedelta(days=args.horizon_days),
            )
            print(f"  task: {task.task_name}")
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
        # Processors are fitted on the training patients only. Splitting by
        # patient keeps one patient's overlapping windows in a single split.
        train, val, test = dataset.set_task(
            task, split=PatientSplit(ratios=(0.8, 0.1, 0.1), seed=args.seed)
        )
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
    if not args.train or args.count_only:
        print("Done (no training).")
        return

    with diag.stage("model"):
        if args.task not in ("glucose-windows", "glucose-classification"):
            model = MLP(dataset=train)
        elif args.model == "RNN_V2":
            model = models.RNN_V2(dataset=train, embedding_dim={"glucose": [{"values": 128}]})
        else:
            model = getattr(models, args.model)(dataset=train)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"  model: {type(model).__name__}, {n_params:,} parameters")
        # One batch forward first: shape and device errors show up here, fast.
        batch = next(iter(get_dataloader(train, batch_size=min(args.batch_size, 32), shuffle=False)))
        model.to(device)
        with torch.no_grad():
            out = model(**batch)
        print(f"  smoke batch ok: loss {float(out['loss']):.4f}")

    with diag.stage("train"):
        # Checkpoints and the training log are trained on patient data: keep
        # them with it, not in ./output of the working directory.
        output_dir = args.output_dir or (
            str(Path(args.log_dir) / "runs") if args.log_dir else None
        )
        trainer = Trainer(
            model=model,
            device=device,
            output_path=output_dir,
            metrics=["pr_auc", "roc_auc", "accuracy", "f1"],
        )
        trainer.train(
            train_dataloader=get_dataloader(train, batch_size=args.batch_size, shuffle=True),
            val_dataloader=get_dataloader(val, batch_size=args.batch_size, shuffle=False),
            epochs=args.epochs,
            monitor="roc_auc",
            optimizer_params={"lr": args.lr},
        )
        if trainer.exp_path:
            print(f"  checkpoints and training log: {trainer.exp_path}")
        if device.startswith("cuda"):
            print(f"  peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
        elif device == "mps":
            print(f"  Apple GPU memory in use: {torch.mps.driver_allocated_memory() / 1e9:.1f} GB")

    with diag.stage("evaluate"):
        results = trainer.evaluate(
            get_dataloader(test, batch_size=args.batch_size, shuffle=False)
        )
        print("Test results:")
        for metric, value in results.items():
            print(f"  {metric}: {value:.4f}")
        if args.task == "glucose-classification":
            print_patient_results(trainer, test, args.batch_size, get_dataloader)


if __name__ == "__main__":
    main()
