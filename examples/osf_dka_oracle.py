"""Whole-record DKA "oracle": is there any signal in the record at all?

One sample per patient (:class:`~pyhealth.tasks.DKAOracleOSF`), from the
whole record, future included, so this measures association, not
prediction. Patients are split once by patient (80/10/10, ``--seed``, not
stratified by label) and every model is compared with coin flips on the
same test patients.

Steps, per leak tier:

1. ``dataset.set_task(task, split=PatientSplit(...))`` builds each
   patient's token streams in ``--num-workers`` processes, caches them in
   ``--cache-dir`` and fits the token vocabulary on training patients only
   (a token unseen in training becomes the unknown token).
2. Data check on all three parts: how many DKA and non-DKA patients have
   each stream, and a leak screen of single tokens that separate the labels
   almost perfectly.
3. Train logistic regression (L1) and XGBoost on the bag of tokens (decoded
   from the processed samples), and a PyHealth Transformer on the samples
   themselves; test each against coin flips.
4. Attribute the Transformer with CheferRelevance: mean relevance per
   token, over the test patients who have it.

Only aggregates are printed and saved: counts under 11 as ``<11``, and no
token held by fewer than 11 patients appears in any file. The checkpoints
stay in ``--log-dir``. Run it on the protected machine, with
``$PHI`` the protected folder::

    python examples/osf_dka_oracle.py --root $PHI/raw/osf_csv \\
        --cache-dir $PHI/cache --derived-dir $PHI/derived \\
        --log-dir $PHI/logs --leak-tier 1 2 3 4 5 --num-workers 6 --count-only

Then the same with ``--count-only`` left out to train; it reuses the
samples cached by the first run (same tiers, ``--seed`` and
``--max-tokens``).
"""

import argparse
import csv
import sys
from collections import Counter, defaultdict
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
DEFAULT_OUT = Path(__file__).resolve().parents[2] / "dka_results" / "oracle"
MODELS = ("presence", "logreg", "xgboost", "transformer")


def small(count: int, total: int) -> str:
    """A patient count, hidden when it or its complement is under 11."""
    if 0 < count < MIN_PATIENTS:
        return "<11"
    return "all but <11" if 0 < total - count < MIN_PATIENTS else str(count)


def parse_args() -> argparse.Namespace:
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
    p.add_argument("--leak-tier", type=int, nargs="+", default=[1, 2, 3, 4, 5],
                   choices=[1, 2, 3, 4, 5],
                   help="4: flat tokens, leaks cut, all patients; 5: tier 4 on CGM patients.")
    p.add_argument("--episode-days", type=int, default=7)
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    p.add_argument("--count-only", action="store_true", help="Data check only, no training.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--max-tokens", type=int, default=512,
                   help="Longest stream kept, [cls] included.")
    p.add_argument("--device", default="auto")
    p.add_argument("--dev", action="store_true", help="PyHealth dev mode (few patients).")
    p.add_argument("--rebuild", action="store_true")
    p.add_argument("--num-workers", type=int, default=6,
                   help="Processes that build the samples (and load the dataset).")
    return p.parse_args()


# -- data ---------------------------------------------------------------------

#: Vocabulary entries that are not tokens of the record.
SPECIAL = ("<pad>", "<unk>")


def split_tier(dataset, task, args) -> tuple:
    """The tier's train, validation and test SampleDatasets (80/10/10 by patient).

    ``set_task`` builds the samples in ``--num-workers`` processes, caches
    them, and fits the token vocabularies on the training patients only.
    """
    from pyhealth.datasets import PatientSplit

    return dataset.set_task(task, num_workers=args.num_workers,
                            split=PatientSplit(ratios=(0.8, 0.1, 0.1), seed=args.seed))


def decode(samples, streams: tuple) -> list:
    """Processed samples back to token lists, for the bag-of-tokens models.

    Each row has ``patient_id``, ``label`` (0/1), ``has_cgm``, ``sources``
    and, per stream, its tokens without ``[cls]``, ``[none]``, padding or
    unknown (a token only seen outside training maps to the unknown index).
    """
    inverse = {st: {i: t for t, i in samples.input_processors[st].code_vocab.items()}
               for st in streams}
    label_of = {i: lab for lab, i in samples.output_processors["label"].label_vocab.items()}
    rows = []
    for s in samples:
        row = {"patient_id": s["patient_id"],
               "label": int(label_of[int(round(float(np.asarray(s["label"]).reshape(-1)[0])))]),
               "has_cgm": int(s.get("has_cgm", 0)), "sources": list(s.get("sources", ()))}
        for st in streams:
            ids = np.asarray(s[st]).reshape(-1).tolist()
            row[st] = [t for t in (inverse[st].get(int(i), "") for i in ids)
                       if t and t not in SPECIAL and not t.startswith("[")]
        rows.append(row)
    return rows


def patient_counts(rows: list, streams: tuple) -> Counter:
    """How many patients hold each token."""
    counts = Counter()
    for s in rows:
        counts.update({t for st in streams for t in s[st]})
    return counts


def real(tokens: list) -> list:
    """Tokens other than ``[cls]`` and ``[none]`` markers."""
    return [t for t in tokens if not t.startswith("[")]


def data_check(samples: list, streams: tuple) -> tuple:
    """Coverage by label and a single-token leak screen.

    Tokens held by fewer than 11 patients are left out of both.
    """
    common = {t for t, k in patient_counts(samples, streams).items() if k >= MIN_PATIENTS}
    n = Counter(s["label"] for s in samples)
    print(f"  patients: {len(samples)}; DKA {small(n[1], len(samples))}, "
          f"no DKA {small(n[0], len(samples))}")
    print(f"  {'has it':<28}{'DKA':>16}{'no DKA':>16}{'gap':>6}")
    items = [(st, lambda s, st=st: bool(real(s[st]))) for st in streams]
    if streams == ("tokens",):  # tier 4+: which sources still add tokens
        from pyhealth.tasks.dka_osf_oracle import token_stream

        items += [(f"tokens from {src}",
                   lambda s, src=src: any(token_stream(t) == src for t in real(s["tokens"])))
                  for src in sorted({token_stream(t) for s in samples for t in real(s["tokens"])})]
    items += [(f"source: {src}", lambda s, src=src: src in s.get("sources", ()))
              for src in sorted({x for s in samples for x in s.get("sources", ())})]
    items += [(t, lambda s, t=t: any(t in s[st] for st in streams))
              for t in sorted({t for s in samples for st in streams for t in s[st]
                               if (t.startswith("has:") or t == "cgm:yes") and t in common})]
    rows = []
    for name, has in items:
        k = {lab: sum(has(s) for s in samples if s["label"] == lab) for lab in (0, 1)}
        p = {lab: 100 * k[lab] / max(n[lab], 1) for lab in (0, 1)}
        flag = "  CHECK" if abs(p[1] - p[0]) >= 30 else ""
        rows.append({"item": name, "dka": small(k[1], n[1]), "dka_pct": round(p[1]),
                     "no_dka": small(k[0], n[0]), "no_dka_pct": round(p[0]),
                     "gap": round(p[1] - p[0])})
        print(f"  {name:<28}{small(k[1], n[1]):>9} ({p[1]:>3.0f}%){small(k[0], n[0]):>9}"
              f" ({p[0]:>3.0f}%){p[1] - p[0]:>+6.0f}{flag}")

    have = {lab: Counter() for lab in (0, 1)}
    for s in samples:
        have[s["label"]].update({t for st in streams for t in real(s[st])})
    screen = []
    for t in (set(have[0]) | set(have[1])) & common:
        p1, p0 = have[1][t] / max(n[1], 1), have[0][t] / max(n[0], 1)
        screen.append({"token": t, "dka": small(have[1][t], n[1]),
                       "no_dka": small(have[0][t], n[0]),
                       "dka_pct": round(100 * p1, 1), "no_dka_pct": round(100 * p0, 1),
                       "auc": round(0.5 + (p1 - p0) / 2, 3)})
    screen.sort(key=lambda r: (-abs(r["auc"] - 0.5), r["token"]))
    print("  Leak screen: tokens that separate the labels most on their own "
          "(% of DKA, % of no-DKA patients, ROC-AUC of the token alone):")
    for r in screen[:15]:
        flag = "  LEAK?" if abs(r["auc"] - 0.5) >= 0.4 else ""
        print(f"    {r['token']:<40}{r['dka_pct']:>6.1f}%{r['no_dka_pct']:>7.1f}%"
              f"{r['auc']:>7.3f}{flag}")
    return rows, screen[:200]


# -- evaluation -----------------------------------------------------------------

def scores(y, p, rounds: int = 1000, seed: int = 0) -> dict:
    """ROC-AUC and PR-AUC with a bootstrap 95% interval over patients."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    out = {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p)}
    boots = {k: [] for k in out}
    for _ in range(rounds):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            boots["roc_auc"].append(roc_auc_score(y[i], p[i]))
            boots["pr_auc"].append(average_precision_score(y[i], p[i]))
    for k in list(out):
        out[k + "_low"], out[k + "_high"] = np.percentile(boots[k], [2.5, 97.5])
    return out


def coin_flips(y, rounds: int = 2000, seed: int = 0) -> dict:
    """Random scores on the same test patients: mean and middle 95%."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    roc, pr = [], []
    for _ in range(rounds):
        r = rng.random(len(y))
        roc.append(roc_auc_score(y, r))
        pr.append(average_precision_score(y, r))
    return {"roc_auc": float(np.mean(roc)), "roc_auc_low": np.percentile(roc, 2.5),
            "roc_auc_high": np.percentile(roc, 97.5), "pr_auc": float(np.mean(pr)),
            "pr_auc_low": np.percentile(pr, 2.5), "pr_auc_high": np.percentile(pr, 97.5)}


def report(name: str, r: dict, coin: dict) -> None:
    beats = ("beats coin flips" if r["roc_auc_low"] > coin["roc_auc_high"]
             else "within coin-flip range")
    print(f"  {name:<12} ROC-AUC {r['roc_auc']:.3f} ({r['roc_auc_low']:.2f}-"
          f"{r['roc_auc_high']:.2f})  PR-AUC {r['pr_auc']:.3f} ({r['pr_auc_low']:.2f}-"
          f"{r['pr_auc_high']:.2f})  -> {beats}")


def subgroup_auc(y, p, mask) -> str:
    """ROC-AUC inside a subgroup; blank unless both labels have 11+ patients."""
    from sklearn.metrics import roc_auc_score

    y, p, mask = np.asarray(y), np.asarray(p), np.asarray(mask, dtype=bool)
    if y[mask].sum() < MIN_PATIENTS or (1 - y[mask]).sum() < MIN_PATIENTS:
        return ""
    return round(float(roc_auc_score(y[mask], p[mask])), 4)


def presence(train, test):
    """Logistic regression on which data sources a patient has, nothing else."""
    from sklearn.linear_model import LogisticRegression

    names = sorted({x for s in train for x in s.get("sources", ())})

    def matrix(rows):
        return np.array([[float(n in s.get("sources", ())) for n in names] for s in rows])

    model = LogisticRegression(class_weight="balanced", max_iter=2000)
    model.fit(matrix(train), [s["label"] for s in train])
    weights = sorted(zip(names, model.coef_[0]), key=lambda kv: -abs(kv[1]))
    return (model.predict_proba(matrix(test))[:, 1],
            [{"token": f"source:{n}", "weight": round(float(w), 4)} for n, w in weights])


def bag(train, others, streams):
    """Binary bag-of-tokens matrices; the vocabulary comes from training."""
    from scipy.sparse import csr_matrix

    vocab = sorted({t for s in train for st in streams for t in real(s[st])})
    index = {t: i for i, t in enumerate(vocab)}

    def matrix(rows):
        r, c = [], []
        for i, s in enumerate(rows):
            cols = sorted({index[t] for st in streams for t in real(s[st]) if t in index})
            r += [i] * len(cols)
            c += cols
        return csr_matrix((np.ones(len(r)), (r, c)), shape=(len(rows), len(vocab)))

    return vocab, matrix(train), [matrix(o) for o in others]


def tabular(name, train, val, test, streams, seed, common=None):
    """Fits one tabular model; returns test scores and per-token weights.

    Only tokens in ``common`` (held by 11+ patients) are reported.
    """
    vocab, xtr, (xva, xte) = bag(train, (val, test), streams)
    ytr = np.array([s["label"] for s in train])
    yva = np.array([s["label"] for s in val])
    if name == "logreg":
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score

        def l1(c):
            try:  # scikit-learn >= 1.10: alpha = 1 / C, l1_ratio = 1 for L1
                return LogisticRegression(alpha=1.0 / c, l1_ratio=1.0, solver="saga",
                                          class_weight="balanced", max_iter=5000)
            except TypeError:
                return LogisticRegression(penalty="l1", C=c, solver="liblinear",
                                          class_weight="balanced", max_iter=2000)

        best = None
        for c in (0.01, 0.03, 0.1, 0.3, 1.0):  # chosen on validation
            m = l1(c)
            m.fit(xtr, ytr)
            auc = roc_auc_score(yva, m.predict_proba(xva)[:, 1])
            if best is None or auc > best[0]:
                best = (auc, c, m)
        print(f"  logreg: C={best[1]} (validation ROC-AUC {best[0]:.3f})")
        model, weight = best[2], best[2].coef_[0]
    else:
        from xgboost import XGBClassifier

        model = XGBClassifier(n_estimators=1000, max_depth=4, learning_rate=0.03,
                              subsample=0.8, colsample_bytree=0.5, eval_metric="auc",
                              early_stopping_rounds=50, n_jobs=4, random_state=seed,
                              scale_pos_weight=float((ytr == 0).sum() / max(ytr.sum(), 1)))
        model.fit(xtr, ytr, eval_set=[(xva, yva)], verbose=False)
        print(f"  xgboost: {model.best_iteration + 1} trees (best on validation)")
        weight = model.feature_importances_
    prob = model.predict_proba(xte)[:, 1]
    ranked = sorted(zip(vocab, weight), key=lambda kv: -abs(kv[1]))
    return prob, [{"token": t, "weight": round(float(w), 4)} for t, w in ranked
                  if w != 0 and (common is None or t in common)][:100]


def transformer(train, val, test, test_rows, streams, args, device, out_dir, run_id):
    """Trains a PyHealth Transformer on the split SampleDatasets.

    Returns test scores in the order of ``test_rows`` and Chefer relevance.
    """
    from pyhealth.datasets import get_dataloader
    from pyhealth.interpret.methods import CheferRelevance
    from pyhealth.models import Transformer
    from pyhealth.trainer import Trainer

    model = Transformer(dataset=train, embedding_dim=64, heads=2, num_layers=2, dropout=0.3)
    trainer = Trainer(model=model, device=device, output_path=out_dir,
                      exp_name=f"{run_id}_oracle_transformer", metrics=["roc_auc", "pr_auc"])
    trainer.train(train_dataloader=get_dataloader(train, batch_size=args.batch_size, shuffle=True),
                  val_dataloader=get_dataloader(val, batch_size=args.batch_size, shuffle=False),
                  epochs=args.epochs, monitor="roc_auc", optimizer_params={"lr": args.lr},
                  patience=args.patience)
    loader = get_dataloader(test, batch_size=args.batch_size, shuffle=False)
    _, prob, _, ids = trainer.inference(loader, return_patient_ids=True)
    by_id = dict(zip(ids, np.asarray(prob).reshape(-1)))
    prob = np.array([by_id[s["patient_id"]] for s in test_rows])

    relevance = []
    try:
        inverse = {st: {i: t for t, i in train.input_processors[st].code_vocab.items()}
                   for st in streams}
        from pyhealth.tasks.dka_osf_oracle import token_stream

        stream_of = {t: (token_stream(t) if st == "tokens" else st)
                     for st in streams for t in inverse[st].values()}
        total, dka_total = defaultdict(float), defaultdict(float)
        count, dka_count = Counter(), Counter()
        model.eval()
        chefer = CheferRelevance(model)
        for batch in loader:
            attr = chefer.attribute(target_class_idx=1, **batch)
            labels = batch["label"].reshape(-1).tolist()
            for st in streams:
                token_ids = batch[st]
                token_ids = token_ids[0] if isinstance(token_ids, (tuple, list)) else token_ids
                rel = attr[st].detach().float().cpu()
                for b in range(rel.shape[0]):
                    row = rel[b, 1:]  # position 0 is the stream's CLS
                    # Share within the stream; in tiers 4-5 (one flat stream)
                    # that is a share of all of the patient's tokens.
                    row = row / (row.abs().sum() + 1e-12)
                    for pos, idx in enumerate(token_ids[b, 1:].tolist()):
                        token = inverse[st].get(idx, "")
                        if idx == 0 or token in SPECIAL or token.startswith("[") \
                                or pos >= len(row):
                            continue
                        total[token] += float(row[pos])
                        count[token] += 1
                        if labels[b] == 1:
                            dka_total[token] += float(row[pos])
                            dka_count[token] += 1
        for t in count:
            if count[t] >= MIN_PATIENTS:
                relevance.append({
                    "token": t, "stream": stream_of.get(t, ""), "test_patients": count[t],
                    "mean_relevance": round(total[t] / count[t], 4),
                    "mean_relevance_dka": round(dka_total[t] / dka_count[t], 4)
                    if dka_count[t] >= MIN_PATIENTS else ""})
        relevance.sort(key=lambda r: -r["mean_relevance"])
    except Exception as err:  # attribution is a bonus; keep the scores
        print(f"  CheferRelevance failed: {type(err).__name__} (details in the protected log)")
        import traceback
        traceback.print_exc(file=sys.stderr)
    return prob, relevance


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


def run_tier(tier, parts, args, streams, out_root, ckpt_dir, run_id, diag) -> list:
    """Data check, then (unless --count-only) every model against coin flips.

    ``parts`` are the tier's train, validation and test SampleDatasets, as
    :func:`split_tier` returns them.
    """
    print("-" * 70)
    print(f"Leak tier {tier}")
    train_ds, val_ds, test_ds = parts
    with diag.stage(f"decode tier {tier}"):
        train, val, test = (decode(part, streams) for part in parts)
    common = {t for t, k in patient_counts(train + val + test, streams).items()
              if k >= MIN_PATIENTS}
    with diag.stage(f"data check tier {tier}"):
        coverage, screen = data_check(train + val + test, streams)
        write(out_root / f"tier{tier}" / "coverage.csv", coverage)
        write(out_root / f"tier{tier}" / "leak_screen.csv", screen)
    if args.count_only:
        return []
    y = np.array([s["label"] for s in test])
    print(f"  split: {len(train)} / {len(val)} / {len(test)} patients; "
          f"test DKA {small(int(y.sum()), len(y))}")
    coin = coin_flips(y)
    print(f"  {'coin flips':<12} ROC-AUC {coin['roc_auc']:.3f} ({coin['roc_auc_low']:.2f}-"
          f"{coin['roc_auc_high']:.2f})  PR-AUC {coin['pr_auc']:.3f} "
          f"({coin['pr_auc_low']:.2f}-{coin['pr_auc_high']:.2f})")
    rows = [{"run": run_id, "tier": tier, "model": "coin_flips",
             **{k: round(float(v), 4) for k, v in coin.items()},
             "auc_cgm_users": "", "auc_no_cgm": ""}]
    for name in args.models:
        with diag.stage(f"{name} tier {tier}"):
            if name == "presence":
                prob, weights = presence(train, test)
                write(out_root / f"tier{tier}" / "presence_sources.csv", weights)
                print("  presence top sources: " + ", ".join(
                    f"{w['token']} ({w['weight']:+.2f})" for w in weights[:8]))
            elif name == "transformer":
                import torch

                device = args.device
                if device == "auto":
                    device = "cuda:0" if torch.cuda.is_available() else (
                        "mps" if torch.backends.mps.is_available() else "cpu")
                prob, attribution = transformer(train_ds, val_ds, test_ds, test, streams, args,
                                                device, ckpt_dir, f"{run_id}_tier{tier}")
                write(out_root / f"tier{tier}" / "chefer_tokens.csv", attribution)
                if attribution:
                    print("  Chefer relevance, top tokens (share of a stream's relevance, "
                          "mean over test patients with the token):")
                    for r in attribution[:15]:
                        print(f"    {r['token']:<40}{r['mean_relevance']:>8.3f}"
                              f"  ({r['stream']}, {small(r['test_patients'], len(test))} pts)")
            else:
                prob, weights = tabular(name, train, val, test, streams, args.seed, common)
                write(out_root / f"tier{tier}" / f"{name}_tokens.csv", weights)
                print(f"  {name} top tokens: " + ", ".join(
                    f"{w['token']} ({w['weight']:+.2f})" for w in weights[:10]))
            r = scores(y, prob)
            report(name, r, coin)
            has_cgm = [s.get("has_cgm", 0) for s in test]
            sub = {"auc_cgm_users": subgroup_auc(y, prob, has_cgm),
                   "auc_no_cgm": subgroup_auc(y, prob, [not h for h in has_cgm])}
            print(f"  {'':<12} within CGM users {sub['auc_cgm_users'] or 'n/a'}, "
                  f"within non-CGM users {sub['auc_no_cgm'] or 'n/a'}")
            rows.append({"run": run_id, "tier": tier, "model": name,
                         **{k: round(float(v), 4) for k, v in r.items()}, **sub})
    return rows


def main() -> None:
    args = parse_args()
    diag = RunDiagnostics(args.log_dir)
    out_root = Path(args.out_dir).expanduser() / diag.run_id
    ckpt_dir = str(Path(args.log_dir).expanduser() / "runs") if args.log_dir else "output"

    with diag.stage("setup"):
        import torch

        if "xgboost" in args.models and not args.count_only:
            # Torch on one CPU thread never starts an OpenMP loop of its own,
            # so it can't clash with xgboost's (the Transformer uses the GPU).
            torch.set_num_threads(1)
        from pyhealth.datasets import OSFDKADataset
        from pyhealth.tasks import DKAOracleOSF

        tasks = {t: DKAOracleOSF(leak_tier=t, episode_days=args.episode_days,
                                 max_tokens=args.max_tokens)
                 for t in args.leak_tier}
        print(f"  settings: task=oracle leak_tiers={args.leak_tier} "
              f"episode_days={args.episode_days} seed={args.seed} models={args.models} "
              f"num_workers={args.num_workers}")

    with diag.stage("dataset"):
        dataset = OSFDKADataset(
            root=args.root, tables=DKAOracleOSF.tables(), config_path=args.config_path,
            dexcom_dir=args.dexcom_dir, glooko_root=args.glooko_root,
            derived_dir=args.derived_dir, rebuild=args.rebuild, cache_dir=args.cache_dir,
            num_workers=args.num_workers, dev=args.dev)

    summary = []
    for tier, task in tasks.items():
        with diag.stage(f"samples tier {tier}"):
            parts = split_tier(dataset, task, args)
        summary += run_tier(tier, parts, args, task.stream_names, out_root, ckpt_dir,
                            diag.run_id, diag)
    write(out_root / "summary.csv", summary)
    print(f"Saved aggregates to {out_root}")
    print("Done.")


if __name__ == "__main__":
    main()
