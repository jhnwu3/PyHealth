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
"""

import argparse
from collections import Counter
from datetime import timedelta

import torch

from pyhealth.datasets import OSFDKADataset, PatientSplit, get_dataloader
import pyhealth.models as models
from pyhealth.models import MLP
from pyhealth.tasks import DKAGlucoseWindowsOSF, DKAPredictionOSF, DKASanityCheckOSF
from pyhealth.trainer import Trainer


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
        "--rebuild",
        action="store_true",
        help="Redo linking, flattening and the config before loading.",
    )
    parser.add_argument(
        "--task", choices=["prediction", "sanity", "glucose-windows"], default="prediction"
    )
    parser.add_argument("--window-days", type=int, default=14,
                        help="glucose-windows: days of CGM input.")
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


def print_labels(name: str, dataset) -> None:
    counts = Counter(int(sample["label"].item()) for sample in dataset)
    total = sum(counts.values())
    print(f"{name}: {total} samples")
    for label in (0, 1):
        share = 100 * counts[label] / total if total else 0.0
        print(f"  label {label}: {counts[label]} ({share:.1f}%)")


def main() -> None:
    args = parse_args()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    if args.task == "glucose-windows":
        task = DKAGlucoseWindowsOSF(
            window=timedelta(days=args.window_days),
            horizon=timedelta(days=args.horizon_days),
            stride=timedelta(days=args.stride_days),
            model=getattr(models, args.model),
        )
        print(f"View: {task.view}")
    else:
        task = DKAPredictionOSF(glucose=args.glucose)
    dataset = OSFDKADataset(
        root=args.root,
        tables=task.tables(),
        config_path=args.config_path,
        dexcom_dir=args.dexcom_dir,
        glooko_root=args.glooko_root,
        rebuild=args.rebuild,
        cache_dir=args.cache_dir,
        num_workers=args.num_workers,
        dev=args.dev,
    )
    for step in ("map", "glucose"):
        if step in dataset.preparation:
            print(f"Prepared {step}:")
            for key, value in dataset.preparation[step].items():
                print(f"  {key}: {value}")

    if args.task == "sanity":
        print_labels("All patients", dataset.set_task(DKASanityCheckOSF()))
        return

    # Processors are fitted on the training patients only. Splitting by
    # patient keeps one patient's overlapping windows in a single split.
    train, val, test = dataset.set_task(
        task, split=PatientSplit(ratios=(0.8, 0.1, 0.1), seed=args.seed)
    )
    for name, part in (("Train", train), ("Validation", val), ("Test", test)):
        print_labels(name, part)
        print(f"  patients: {len({s['patient_id'] for s in part})}")
    if not args.train:
        return

    if args.task != "glucose-windows":
        model = MLP(dataset=train)
    elif args.model == "RNN_V2":
        model = models.RNN_V2(dataset=train, embedding_dim={"glucose": [{"values": 128}]})
    else:
        model = getattr(models, args.model)(dataset=train)
    trainer = Trainer(
        model=model,
        device=device,
        metrics=["pr_auc", "roc_auc", "accuracy", "f1"],
    )
    trainer.train(
        train_dataloader=get_dataloader(train, batch_size=args.batch_size, shuffle=True),
        val_dataloader=get_dataloader(val, batch_size=args.batch_size, shuffle=False),
        epochs=args.epochs,
        monitor="roc_auc",
        optimizer_params={"lr": args.lr},
    )
    results = trainer.evaluate(
        get_dataloader(test, batch_size=args.batch_size, shuffle=False)
    )
    print("Test results:")
    for metric, value in results.items():
        print(f"  {metric}: {value:.4f}")


if __name__ == "__main__":
    main()
