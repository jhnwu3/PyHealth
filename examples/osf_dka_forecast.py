"""Landmark forecasting of any DKA from daily event series (OSF DKA).

At landmarks every ``--step-days`` along each record, the models see the
last ``--lookback-days`` of daily CGM, fingerstick, insulin, carb, alarm,
lab, visit, medication, diagnosis and past-DKA series, and predict any DKA
in the next ``--horizon-days``. No static fields. Only data before the
landmark is used.

Models: L1 logistic regression and XGBoost on window summaries of each
channel, and a small PyHealth RNN (16 units) on the daily series. Channel
arms show where the signal is:

- ``all``: every channel.
- ``ehr``: labs, visits, medications, diagnoses and DKA history.
- ``device``: CGM, fingersticks, insulin, carbs and pump alarms.
- ``history``: past DKA and last A1C only, the baseline to beat.

Splits are by patient, repeated over ``--seeds``. Test ROC-AUC has a 95%
interval from a bootstrap over test patients (landmarks of one patient move
together), next to coin flips on the same landmarks. Subgroups: landmarks
with CGM in the last 14 days, and landmarks before any DKA (first-episode
forecasting).

Everything written is aggregate: counts under 11 are hidden, and nothing
names a patient or a date. Run it on the protected machine::

    python examples/osf_dka_forecast.py --root $PHI/raw/osf_csv \\
        --cache-dir $PHI/cache --derived-dir $PHI/derived \\
        --log-dir $PHI/logs --count-only
"""

import argparse
import csv
import sys
import time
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
MODELS = ("logreg", "xgboost", "rnn")
ARMS = ("all", "ehr", "device", "history")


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
    p.add_argument("--horizon-days", type=int, default=90)
    p.add_argument("--step-days", type=int, default=30)
    p.add_argument("--recovery-days", type=int, default=30)
    p.add_argument("--max-negatives", type=int, default=8,
                   help="Negative landmarks kept per patient (0 keeps all).")
    p.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--count-only", action="store_true", help="Data check only, no training.")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--device", default="auto")
    p.add_argument("--dev", action="store_true", help="PyHealth dev mode (few patients).")
    p.add_argument("--rebuild", action="store_true")
    p.add_argument("--num-workers", type=int, default=1)
    return p.parse_args(argv)


# -- data ---------------------------------------------------------------------

def collect(patients, task) -> list:
    samples, start = [], time.monotonic()
    for i, patient in enumerate(patients, 1):
        samples.extend(task(patient))
        if i % 250 == 0:
            print(f"  {i} patients, {len(samples)} landmarks "
                  f"({time.monotonic() - start:.0f}s)", flush=True)
    return samples


def arm_columns(arm: str) -> list:
    from pyhealth.tasks.dka_osf_forecast import CHANNELS, DEVICE_GROUPS, EHR_GROUPS

    groups = {"all": DEVICE_GROUPS + EHR_GROUPS, "ehr": EHR_GROUPS,
              "device": DEVICE_GROUPS, "history": ("history",)}[arm]
    return [i for i, c in enumerate(CHANNELS) if c[1] in groups]


def data_check(samples: list) -> tuple:
    """Landmark counts and channel coverage by label (aggregates only)."""
    from pyhealth.tasks.dka_osf_forecast import CHANNELS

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
    x = np.array([s["series"] for s in samples], dtype=np.float64)
    cover = []
    for j, (name, group, default) in enumerate(CHANNELS):
        col = x[:, :, j]
        seen = ~np.isnan(col) if np.isnan(default) else (col != 0)
        any_seen = seen.any(axis=1)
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


def split(samples: list, seed: int) -> tuple:
    """80/10/10 by patient, stratified by whether a patient has a positive."""
    rng = np.random.default_rng(seed)
    pats = sorted({s["patient_id"] for s in samples})
    pos = {s["patient_id"] for s in samples if s["label"]}
    parts = (set(), set(), set())
    for group in ([p for p in pats if p in pos], [p for p in pats if p not in pos]):
        group = list(group)
        rng.shuffle(group)
        a, b = int(0.8 * len(group)), int(0.9 * len(group))
        for part, chunk in zip(parts, (group[:a], group[a:b], group[b:])):
            part.update(chunk)
    return tuple([s for s in samples if s["patient_id"] in p] for p in parts)


def summaries(rows: list, cols: list) -> np.ndarray:
    """Per channel: window mean, last-14-day mean, last value, share of days seen."""
    from pyhealth.tasks.dka_osf_forecast import CHANNELS

    x = np.array([s["series"] for s in rows], dtype=np.float64)[:, :, cols]
    feats = []
    for k, j in enumerate(cols):
        col = x[:, :, k]
        seen = ~np.isnan(col) if np.isnan(CHANNELS[j][2]) else (col != 0)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN windows
            feats.append(np.nanmean(col, axis=1))
            feats.append(np.nanmean(col[:, -14:], axis=1))
            idx = np.where(seen.any(axis=1), col.shape[1] - 1 - np.argmax(seen[:, ::-1], axis=1), 0)
            last = col[np.arange(len(col)), idx]
            feats.append(np.where(seen.any(axis=1), last, np.nan))
            feats.append(seen.mean(axis=1))
    return np.column_stack(feats)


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

def tabular(name, train, val, test, cols, seed):
    from sklearn.metrics import roc_auc_score

    xtr, xva, xte = (summaries(r, cols) for r in (train, val, test))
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
        return best[1].predict_proba(xte)[:, 1]
    from xgboost import XGBClassifier

    model = XGBClassifier(n_estimators=600, max_depth=3, learning_rate=0.03, subsample=0.8,
                          colsample_bytree=0.6, eval_metric="auc", early_stopping_rounds=50,
                          n_jobs=4, random_state=seed,
                          scale_pos_weight=float((ytr == 0).sum() / max(ytr.sum(), 1)))
    model.fit(xtr, ytr, eval_set=[(xva, yva)], verbose=False)
    return model.predict_proba(xte)[:, 1]


def rnn(train, val, test, cols, args, device, out_dir, run_id):
    from pyhealth.datasets import create_sample_dataset, get_dataloader
    from pyhealth.models import RNN
    from pyhealth.tasks.dka_osf_forecast import DKAForecastOSF
    from pyhealth.trainer import Trainer

    def rows(rs):
        return [{"patient_id": s["patient_id"], "label": s["label"],
                 "series": np.asarray(s["series"])[:, cols].tolist()} for s in rs]

    def ds(rs, fitted=None):
        return create_sample_dataset(
            samples=rows(rs), input_schema=DKAForecastOSF.input_schema,
            output_schema={"label": "binary"}, dataset_name="osf_dka_forecast",
            input_processors=fitted.input_processors if fitted else None,
            output_processors=fitted.output_processors if fitted else None)

    tr = ds(train)
    va, te = ds(val, tr), ds(test, tr)
    model = RNN(dataset=tr, embedding_dim=16, hidden_dim=16, dropout=0.3)
    trainer = Trainer(model=model, device=device, output_path=out_dir, exp_name=run_id,
                      metrics=["roc_auc", "pr_auc"])
    trainer.train(train_dataloader=get_dataloader(tr, batch_size=args.batch_size, shuffle=True),
                  val_dataloader=get_dataloader(va, batch_size=args.batch_size, shuffle=False),
                  epochs=args.epochs, monitor="roc_auc", optimizer_params={"lr": args.lr},
                  patience=args.patience)
    # Score in test order: the loader keeps sample order when not shuffled.
    y_true, prob, _ = trainer.inference(
        get_dataloader(te, batch_size=args.batch_size, shuffle=False))
    if not np.array_equal(np.asarray(y_true).reshape(-1), [s["label"] for s in test]):
        raise RuntimeError("RNN test predictions came back in a different order")
    return np.asarray(prob).reshape(-1)


def write(path: Path, rows: list) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run(samples, args, out_root, ckpt_dir, run_id, diag) -> list:
    """Every seed x arm x model, scored against coin flips."""
    results = []
    device = args.device
    if "rnn" in args.models and device == "auto":
        import torch

        device = "cuda:0" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu")
    for seed in args.seeds:
        train, val, test = split(samples, seed)
        y = np.array([s["label"] for s in test])
        pid = [s["patient_id"] for s in test]
        n_pos_pat = len({s["patient_id"] for s in test if s["label"]})
        print("-" * 70)
        print(f"Seed {seed}: {len({s['patient_id'] for s in train})} / "
              f"{len({s['patient_id'] for s in val})} / {len(set(pid))} patients; test "
              f"landmarks {len(y)}, positive {small(int(y.sum()), len(y))} from "
              f"{small(n_pos_pat, len(set(pid)))} patients")
        coin = coin_flips(y, seed=seed)
        print(f"  {'coin flips':<22}ROC-AUC {coin['roc_auc']:.3f} "
              f"({coin['roc_auc_low']:.2f}-{coin['roc_auc_high']:.2f})")
        base = {"run": run_id, "seed": seed, "test_landmarks": len(y),
                "test_positive_landmarks": small(int(y.sum()), len(y)),
                "test_positive_patients": small(n_pos_pat, len(set(pid)))}
        results.append({**base, "arm": "-", "model": "coin_flips",
                        **{k: round(float(v), 4) for k, v in coin.items()}})
        cgm = [s["cgm_recent"] for s in test]
        first = [not s["prior_dka"] for s in test]
        for arm in args.arms:
            cols = arm_columns(arm)
            for name in args.models:
                with diag.stage(f"seed {seed} {arm} {name}"):
                    if name == "rnn":
                        prob = rnn(train, val, test, cols, args, device, ckpt_dir,
                                   f"{run_id}_s{seed}_{arm}_rnn")
                    else:
                        prob = tabular(name, train, val, test, cols, seed)
                r = cluster_scores(y, prob, pid, seed=seed)
                beats = "beats coin flips" if r["roc_auc_low"] > coin["roc_auc_high"] else "within coin range"
                sub_cgm, sub_first = subgroup_auc(y, prob, cgm), subgroup_auc(y, prob, first)
                print(f"  {arm + ' / ' + name:<22}ROC-AUC {r['roc_auc']:.3f} ({r['roc_auc_low']:.2f}-"
                      f"{r['roc_auc_high']:.2f})  PR-AUC {r['pr_auc']:.3f}  -> {beats}"
                      f"  | CGM-recent {sub_cgm or 'n/a'}  first-episode {sub_first or 'n/a'}")
                results.append({**base, "arm": arm, "model": name,
                                **{k: round(float(v), 4) for k, v in r.items()},
                                "auc_cgm_recent": sub_cgm, "auc_first_episode": sub_first})
    return results


def by_arm(results: list) -> list:
    """Mean and range of test ROC-AUC over seeds, per arm and model."""
    out = []
    keys = sorted({(r["arm"], r["model"]) for r in results})
    for arm, model in keys:
        v = [r["roc_auc"] for r in results if r["arm"] == arm and r["model"] == model]
        out.append({"arm": arm, "model": model, "seeds": len(v),
                    "roc_auc_mean": round(float(np.mean(v)), 4),
                    "roc_auc_min": round(float(np.min(v)), 4),
                    "roc_auc_max": round(float(np.max(v)), 4)})
    return out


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
            step_days=args.step_days, recovery_days=args.recovery_days,
            max_negatives=args.max_negatives or None)
        print(f"  settings: lookback={args.lookback_days}d horizon={args.horizon_days}d "
              f"step={args.step_days}d recovery={args.recovery_days}d "
              f"max_negatives={args.max_negatives} seeds={args.seeds} arms={args.arms} "
              f"models={args.models}")

    with diag.stage("dataset"):
        dataset = OSFDKADataset(
            root=args.root, tables=DKAForecastOSF.tables(), config_path=args.config_path,
            dexcom_dir=args.dexcom_dir, glooko_root=args.glooko_root,
            derived_dir=args.derived_dir, rebuild=args.rebuild, cache_dir=args.cache_dir,
            num_workers=args.num_workers, dev=args.dev)

    with diag.stage("collect"):
        samples = collect(dataset.iter_patients(), task)

    with diag.stage("data check"):
        counts, coverage = data_check(samples)
        write(out_root / "counts.csv", counts)
        write(out_root / "coverage.csv", coverage)
    if args.count_only or not samples:
        print(f"Saved aggregates to {out_root}")
        return

    results = run(samples, args, out_root, ckpt_dir, diag.run_id, diag)
    write(out_root / "summary.csv", results)
    write(out_root / "summary_by_arm.csv", by_arm(results))
    print("-" * 70)
    print("Mean test ROC-AUC over seeds (min-max):")
    for r in by_arm(results):
        print(f"  {r['arm'] + ' / ' + r['model']:<22}{r['roc_auc_mean']:.3f} "
              f"({r['roc_auc_min']:.2f}-{r['roc_auc_max']:.2f})")
    print(f"Saved aggregates to {out_root}")
    print("Done.")


if __name__ == "__main__":
    main()
