"""Tests for DKAForecastOSF and examples/osf_dka_forecast.py, on invented data."""

import csv
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from pyhealth.tasks.dka_osf_forecast import CHANNEL_NAMES

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
DX = "ritm0187468_json3a_dx_hx_revised"
BASE = "ritm0187468_json7_basepop_with_race_eth"


def _patient(pid, rows):
    """A pyhealth Patient from ``(table, time or None, attrs)`` rows."""
    import polars as pl

    from pyhealth.data import Patient

    flat = [{"timestamp": t, "event_type": table,
             **{f"{table}/{k}": v for k, v in attrs.items()}} for table, t, attrs in rows]
    columns = sorted({k for r in flat for k in r} - {"timestamp", "event_type"})
    frame = pl.DataFrame(
        [{"timestamp": r["timestamp"], "event_type": r["event_type"],
          **{c: r.get(c) for c in columns}} for r in flat],
        schema={"timestamp": pl.Datetime("ms"), "event_type": pl.String,
                **{c: pl.String for c in columns}})
    return Patient(patient_id=pid, data_source=frame)


START = datetime(2022, 1, 1, 9)


def _record(dka_day=400, days=800):
    """Monthly visits and A1Cs, a week of CGM before the DKA, one DKA."""
    rows = []
    for k in range(0, days, 30):
        t = START + timedelta(days=k)
        rows.append((BASE, t, {"pat_enc_csn_id": f"v{k}", "enctype": "Office Visit"}))
        rows.append(("ritm0187468_json6_labs_a1c", t, {"a1cvalue": "8.5"}))
    rows.append((BASE, START + timedelta(days=dka_day),
                 {"pat_enc_csn_id": "dka", "enctype": "Hospital Encounter",
                  "hosp_admsn_time": "x", "dxcd": "E10.10"}))
    rows.append(("ritm0187468_json6_labs_ph", START + timedelta(days=dka_day),
                 {"phvalue": "7.05"}))
    for h in range(0, 24 * 7):
        t = START + timedelta(days=dka_day - 20, hours=h)
        rows.append(("glooko_cgm", t, {"cgm_glucose_value_mg_dl": str(150 + h % 200)}))
    rows.append(("glooko_bolus", START + timedelta(days=dka_day - 15),
                 {"insulin_delivered_u": "5"}))
    # An order dated only by its visit, and one with no dated visit.
    rows.append(("ritm0187468_json5a_meds_revised", None,
                 {"pat_enc_csn_id": "v360", "name": "insulin glargine 100 unit/mL"}))
    rows.append(("ritm0187468_json5a_meds_revised", None,
                 {"pat_enc_csn_id": "nowhere", "name": "prednisone 10 mg"}))
    return rows


def _task(**kw):
    from pyhealth.tasks import DKAForecastOSF

    # The original 90-day question (no gap, monthly landmarks), which the
    # label tests below were written for; the gap has its own test.
    return DKAForecastOSF(**{"max_negatives": None, "horizon_days": 90, "gap_days": 0,
                             "step_days": 30, **kw})


def test_labels_follow_up_and_recovery():
    task = _task()
    samples = task(_patient("P1", _record()))
    dka = (START + timedelta(days=400)).date()
    assert samples and {s["label"] for s in samples} == {0, 1}
    for s in samples:
        assert np.asarray(s["series"]).shape == (90, len(CHANNEL_NAMES))
        if s["label"]:
            assert 0 < s["lead_days"] <= 90
    # No landmark in the 30 days after the DKA, and negatives need 90 days ahead.
    first = START.date() + timedelta(days=30)
    landmarks = [first + timedelta(days=30 * k) for k in range(30)]
    kept = sorted(s["lead_days"] for s in samples if s["label"])
    assert kept == sorted((dka - l).days for l in landmarks if 0 < (dka - l).days <= 90)
    last = (START + timedelta(days=780)).date()
    n_neg = sum(1 for l in landmarks if l <= last and not 0 < (dka - l).days <= 90
                and not 0 <= (l - dka).days < 30 and l + timedelta(days=90) <= last)
    assert sum(1 for s in samples if not s["label"]) == n_neg


def test_only_the_past_is_used():
    from pyhealth.tasks.dka_osf_forecast import CHANNEL_NAMES

    idx = {n: i for i, n in enumerate(CHANNEL_NAMES)}
    samples = _task()(_patient("P1", _record()))
    for s in samples:
        x = np.asarray(s["series"])
        if s["label"]:
            # The DKA ahead, its pH and its admission are not in the inputs.
            assert np.all(x[:, idx["past_dka"]] == 0)
            assert np.all(np.isnan(x[:, idx["ph_min"]]))
            assert np.all(x[:, idx["inpatient"]] == 0)
            assert np.all(np.isnan(x[:, idx["days_since_dka"]]))
            assert s["prior_dka"] == 0
        elif s["prior_dka"]:
            assert np.nanmax(x[:, idx["days_since_dka"]]) > 0
    pos = [np.asarray(s["series"]) for s in samples if s["label"] and s["lead_days"] <= 30]
    assert pos and np.nanmax(pos[0][:, idx["cgm_mean"]]) > 0
    assert np.nansum(pos[0][:, idx["insulin_u"]]) == 5
    # The visit-dated insulin order is a medication event; the undated one is dropped.
    assert sum(np.asarray(s["series"])[:, idx["med_insulin"]].sum() for s in samples) > 0
    assert all(np.asarray(s["series"])[:, idx["med_steroid"]].sum() == 0 for s in samples)


def test_negative_subsample_is_capped_and_repeatable():
    rows = _record(days=2000)
    a = _task(max_negatives=3)(_patient("P2", rows))
    b = _task(max_negatives=3)(_patient("P2", rows))
    assert sum(1 for s in a if not s["label"]) == 3
    assert [s["lead_days"] for s in a] == [s["lead_days"] for s in b]
    assert sum(s["label"] for s in a) == sum(s["label"] for s in _task()(_patient("P2", rows)))


def test_daily_cgm_matches_the_reading_loop():
    """The Polars per-day CGM channels equal a plain loop over cgm_readings."""
    from collections import defaultdict

    from pyhealth.tasks.dka_osf import cgm_readings
    from pyhealth.tasks.dka_osf_forecast import _Daily

    rows = _record()
    rows += [("glooko_cgm", START + timedelta(days=380, minutes=m), {"cgm_glucose_value_mg_dl": v})
             for m, v in ((3, "Low"), (7, "High"), (11, "65"), (11, "65"), (400, "260"))]
    patient = _patient("P1", rows)
    d = _Daily()
    _task()._cgm(patient, d)
    by_day, hours = defaultdict(list), defaultdict(set)
    for t, v in cgm_readings(patient):
        by_day[t.date()].append(v)
        hours[t.date()].add(t.hour)
    assert set(d.values) == set(by_day)
    for day, values in by_day.items():
        v = np.asarray(values)
        want = {"cgm_mean": v.mean(), "cgm_min": v.min(), "cgm_max": v.max(),
                "cgm_above250": (v > 250).mean(), "cgm_below70": (v < 70).mean(),
                "cgm_hours": float(len(hours[day]))}
        assert set(d.values[day]) == set(want)
        for k, w in want.items():
            assert np.isclose(d.values[day][k], w, rtol=1e-12), (day, k)


def test_window_summary():
    from pyhealth.tasks.dka_osf_forecast import CHANNEL_NAMES, window_summary

    idx = {n: i for i, n in enumerate(CHANNEL_NAMES)}
    x = np.full((20, len(CHANNEL_NAMES)), np.nan)
    x[:, idx["visits"]] = 0.0
    x[2, idx["visits"]] = 3.0
    x[[0, 10], idx["a1c"]] = [7.0, 9.0]
    got = np.asarray(window_summary(x))
    assert got.shape == (len(CHANNEL_NAMES), 4)
    assert np.allclose(got[idx["visits"]], [3 / 20, 0.0, 3.0, 1 / 20])
    assert np.allclose(got[idx["a1c"]], [8.0, 9.0, 9.0, 2 / 20])
    assert np.isnan(got[idx["cgm_mean"]][:3]).all() and got[idx["cgm_mean"]][3] == 0
    for s in _task()(_patient("P1", _record())):
        assert np.allclose(s["summary"], window_summary(s["series"]), equal_nan=True)


def _fake_samples(n_pat=160, seed=0):
    from pyhealth.tasks.dka_osf_forecast import _DEFAULTS, CHANNEL_NAMES, window_summary

    rng = np.random.default_rng(seed)
    idx = {n: i for i, n in enumerate(CHANNEL_NAMES)}
    out = []
    for p in range(n_pat):
        for k in range(4):
            label = int(p % 3 == 0 and k == 3)
            # Each channel at its no-event value (NaN or 0), as the task does.
            x = np.tile(_DEFAULTS, (30, 1))
            x[:, idx["visits"]] = rng.random(30) < 0.1
            x[:, idx["cgm_mean"]] = rng.normal(160 + 60 * label, 20, 30)
            out.append({"patient_id": f"p{p}", "series": x.tolist(),
                        "summary": window_summary(x), "label": label,
                        "cgm_recent": 1, "prior_dka": int(k > 0), "lead_days": 10})
    return out


def _fake_splits(samples):
    """``seed -> (train, val, test)`` like ``set_task(split=...)``, from samples."""
    from pyhealth.datasets import create_sample_dataset
    from pyhealth.tasks import DKAForecastOSF

    def splits(seed):
        pats = sorted({s["patient_id"] for s in samples})
        np.random.default_rng(seed).shuffle(pats)
        a, b = int(0.8 * len(pats)), int(0.9 * len(pats))
        parts = [set(pats[:a]), set(pats[a:b]), set(pats[b:])]
        rows = [[s for s in samples if s["patient_id"] in part] for part in parts]
        kw = dict(input_schema=DKAForecastOSF.input_schema,
                  output_schema=DKAForecastOSF.output_schema)
        train = create_sample_dataset(samples=rows[0], **kw)
        return (train, *(create_sample_dataset(
            samples=r, input_processors=train.input_processors,
            output_processors=train.output_processors, **kw) for r in rows[1:]))
    return splits


def _load_script():
    import importlib.util

    sys.argv = ["osf_dka_forecast.py", "--count-only"]
    spec = importlib.util.spec_from_file_location("forecast", EXAMPLES / "osf_dka_forecast.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Diag:
    import contextlib

    @contextlib.contextmanager
    def stage(self, name):
        yield


def test_data_check_and_summaries():
    f = _load_script()
    samples = _fake_samples()
    counts, cover = f.data_check(samples)
    assert {r["channel"] for r in cover if r["flag"] == "CHECK"} == set()
    assert any(r["item"] == "positive landmarks" for r in counts)
    x = f.summaries(samples[:5])
    assert x.shape == (5, 4 * len(CHANNEL_NAMES))
    assert f.parse_args(["--root", "x", "--cache-dir", "y"]).num_workers == 6


def test_run_end_to_end(tmp_path):
    f = _load_script()
    args = f.parse_args(["--root", "x", "--cache-dir", "x", "--models", "logreg", "rnn",
                         "--seed", "1", "--epochs", "3", "--device", "cpu"])
    assert not hasattr(args, "arms") and not hasattr(args, "seeds")
    rows = f.run(_fake_splits(_fake_samples()), args, tmp_path, str(tmp_path / "ckpt"), "t",
                 _Diag())
    got = {r["model"]: r for r in rows}
    assert set(got) == {"coin_flips", "logreg", "rnn"}
    assert got["logreg"]["roc_auc"] > 0.9  # the planted CGM signal
    # main() writes these rows; the coin-flip row has fewer columns than the rest.
    f.write(tmp_path / "summary.csv", rows)
    with (tmp_path / "summary.csv").open() as fh:
        written = list(csv.DictReader(fh))
    assert len(written) == len(rows)
    assert {"auc_cgm_recent", "auc_first_episode"} <= set(written[0])
    assert written[0]["model"] == "coin_flips" and written[0]["auc_cgm_recent"] == ""
    # The RNN has no integrated gradients in PyHealth, so no attribution files.
    assert not (tmp_path / "attribution_matrix.csv").exists()


def test_xgboost_in_its_own_process(tmp_path):
    """XGBoost loaded before torch, as the script does it."""
    driver = tmp_path / "driver.py"
    driver.write_text(f"""
import sys, importlib.util
sys.argv = ["osf_dka_forecast.py"]
sys.path.insert(0, {str(EXAMPLES)!r})
sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})
spec = importlib.util.spec_from_file_location("f", {str(EXAMPLES / "osf_dka_forecast.py")!r})
f = importlib.util.module_from_spec(spec); spec.loader.exec_module(f)
import torch; torch.set_num_threads(1)
from test_osf_dka_forecast import _fake_samples, _fake_splits, _Diag
args = f.parse_args(["--root", "x", "--cache-dir", "x", "--models", "xgboost", "rnn",
                     "--seed", "1", "--epochs", "2", "--device", "cpu"])
rows = f.run(_fake_splits(_fake_samples()), args, None, {str(tmp_path / "ckpt")!r}, "t",
             _Diag())
print("MODELS", sorted(r["model"] for r in rows))
train, val, test = _fake_splits(_fake_samples())(1)
prob, shap = f.tabular("xgboost", f.meta(train), f.meta(val), f.meta(test), 1)
print("SHAP", len(shap), round(sum(r["share"] for r in shap), 3), shap[0]["rank"],
      shap[0]["channel"])
""")
    out = subprocess.run([sys.executable, str(driver)], capture_output=True, text=True,
                         timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "MODELS ['coin_flips', 'rnn', 'xgboost']" in out.stdout
    # TreeSHAP: 4 window summaries x every channel, shares summing to 1,
    # ranked, and the planted CGM signal on top.
    assert f"SHAP {4 * len(CHANNEL_NAMES)} 1.0 1 cgm_mean" in out.stdout


# -- the real path: an invented OSFDKADataset through set_task -------------------

CONFIG = Path(__file__).resolve().parents[2] / "pyhealth/datasets/configs/osf_dka.yaml"
N_PATIENTS = 10


def _write_tables(root, tables):
    """Invented CSVs for every table the task reads (most of them header-only)."""
    import csv

    import yaml

    config = yaml.safe_load(CONFIG.read_text())["tables"]
    rows = {name: [] for name in tables}
    t0 = datetime(2023, 1, 1, 8)
    for p in range(N_PATIENTS):
        pid = f"F{p}"
        rows[DX][:0] = [{"pat_mrn_id": pid, "first_dx_date": "2023-01-01",
                         "current_icd10_list": "E10.9"},
                        {"pat_mrn_id": pid, "first_dx_date": "2023-08-01",
                         "current_icd10_list": "E10.9, I10"}]
        if p % 2 == 0:  # a DKA on day 100
            rows[DX].append({"pat_mrn_id": pid, "first_dx_date": "2023-04-11",
                             "current_icd10_list": "E10.10"})
        for k in range(0, 210, 30):
            t = t0 + timedelta(days=k)
            rows[BASE].append({"pat_mrn_id": pid, "pat_enc_csn_id": f"{pid}v{k}",
                               "contact_date": t.strftime("%Y-%m-%d"),
                               "enctype": "Office Visit"})
            rows["ritm0187468_json6_labs_a1c"].append(
                {"pat_mrn_id": pid, "a1cvalue": f"{7 + p % 3}.5",
                 "a1cresultdt": t.strftime("%Y-%m-%dT%H:%M:%S")})
        for h in range(24 * 10):  # ten days of hourly CGM from day 60
            t = t0 + timedelta(days=60, hours=h)
            rows["glooko_cgm"].append({"pat_mrn_id": pid,
                                       "glooko_timestamp": t.strftime("%Y-%m-%d %H:%M"),
                                       "cgm_glucose_value_mg_dl": str(120 + (h * 7) % 150)})
    files = {}
    for name in tables:
        cfg = config[name]
        spec = files.setdefault(cfg["file_path"], {"columns": [], "rows": []})
        spec["columns"] = list(dict.fromkeys(
            [*spec["columns"], cfg["patient_id"], *cfg["attributes"],
             *([cfg["timestamp"]] if cfg.get("timestamp") else [])]))
        spec["rows"] += rows[name]
    for path, spec in files.items():
        path = root / path
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=spec["columns"])
            writer.writeheader()
            for row in spec["rows"]:
                writer.writerow({c: row.get(c, "") for c in spec["columns"]})


def test_set_task_with_workers_and_patient_split(tmp_path):
    import torch

    from pyhealth.datasets import OSFDKADataset, PatientSplit
    from pyhealth.tasks import DKAForecastOSF
    from pyhealth.tasks.dka_osf_forecast import CHANNEL_NAMES

    task = DKAForecastOSF(lookback_days=30, horizon_days=30, gap_days=0, step_days=15,
                          min_history_days=30, max_negatives=None)
    root = tmp_path / "raw"
    _write_tables(root, task.tables())
    dataset = OSFDKADataset(root=str(root), tables=task.tables(), cache_dir=tmp_path / "cache")
    split = PatientSplit(ratios=(0.8, 0.1, 0.1), seed=3)
    parts = dataset.set_task(task, num_workers=2, split=split)
    assert len(parts) == 3
    samples = [s for part in parts for s in part]
    pids = [{s["patient_id"] for s in part} for part in parts]
    assert [len(p) for p in pids] == [8, 1, 1] and set.union(*pids) == {
        f"F{p}" for p in range(N_PATIENTS)}
    n = len(CHANNEL_NAMES)
    for s in samples:
        assert s["series"].shape == (30, 2 * n)
        assert torch.isfinite(s["series"]).all()
        assert np.asarray(s["summary"], dtype=float).shape == (n, 4)
        assert s["cgm_recent"] in (0, 1) and s["prior_dka"] in (0, 1)
    labels = [int(s["label"].item()) for s in samples]
    assert 0 < sum(labels) < len(labels)
    assert any(s["cgm_recent"] for s in samples)
    # Same samples as calling the task in this process.
    by_hand = [x for p in dataset.iter_patients() for x in task(p)]
    assert len(by_hand) == len(samples)
    assert sum(x["label"] for x in by_hand) == sum(labels)
    # A second seed reuses the cached task output.
    again = dataset.set_task(task, num_workers=2, split=PatientSplit((0.8, 0.1, 0.1), seed=4))
    assert sum(len(p) for p in again) == len(samples)

    f = _load_script()
    counts, cover = f.data_check([r for part in parts for r in f.meta(part)])
    assert {r["channel"] for r in cover} == set(CHANNEL_NAMES)


def test_visit_kinds_and_insulin_by_brand():
    """Urgent care, a hospital visit with no admission, a brand-name insulin."""
    t0 = START + timedelta(days=100)
    rows = _record()
    rows += [(BASE, t0, {"pat_enc_csn_id": "u1", "enctype": "Urgent Care Visit"}),
             (BASE, t0 + timedelta(days=5), {"pat_enc_csn_id": "h1",
                                             "enctype": "Hospital Encounter"}),
             ("ritm0187468_json5a_meds_revised", t0 + timedelta(days=6),
              {"pat_enc_csn_id": "u1", "name": "LANTUS SOLOSTAR 100 UNIT/ML SOPN"})]
    task = _task()
    days = task.daily(_patient("P1", rows), [START + timedelta(days=400)])
    assert days[t0.date()]["urgent_care"] == 1.0
    assert days[(t0 + timedelta(days=5)).date()]["hospital_no_admission"] == 1.0
    assert days[(t0 + timedelta(days=6)).date()]["med_insulin"] == 1.0
    dka = days[(START + timedelta(days=400)).date()]
    assert dka.get("inpatient") == 1.0 and "hospital_no_admission" not in dka


def test_task_version_is_part_of_the_cache_key():
    assert "version" in vars(_task()) and _task().version >= 2


def test_sequence_models_history_and_integrated_gradients(tmp_path):
    f = _load_script()
    args = f.parse_args(["--root", "x", "--cache-dir", "x", "--models", "stagenet",
                         "stageattn", "transformer", "--seed", "1", "--epochs", "3",
                         "--ig-steps", "8", "--device", "cpu"])
    rows = f.run(_fake_splits(_fake_samples()), args, tmp_path, str(tmp_path / "ckpt"), "t",
                 _Diag())
    models = ("stagenet", "stageattn", "transformer")
    assert {r["model"] for r in rows} == {"coin_flips", *models}
    with (tmp_path / "training_history.csv").open() as fh:
        hist = list(csv.DictReader(fh))
    assert {h["model"] for h in hist} == set(models)
    assert all(h["train_loss"] and h["val_roc_auc"] for h in hist)

    def read(name):
        with (tmp_path / name).open() as fh:
            return list(csv.DictReader(fh))

    ch, days, cells = (read(f"attribution_{x}.csv") for x in ("channels", "days", "matrix"))
    n = len(CHANNEL_NAMES)
    for model in models:
        mine = [c for c in ch if c["model"] == model]
        # Every column (value and missing flag), ranked, shares summing to 1;
        # columns now differ, and the planted CGM signal ranks first.
        assert [int(c["rank"]) for c in mine] == list(range(1, 2 * n + 1))
        assert abs(sum(float(c["mean_share"]) for c in mine) - 1.0) < 1e-3
        assert len({c["mean_share"] for c in mine}) > 2
        # (From an empty record, CGM's value and its "recorded" flag both move.)
        assert mine[0]["channel"] == "cgm_mean"
        value = next(c for c in mine if (c["channel"], c["part"]) == ("cgm_mean", "value"))
        # Under 11 positive test landmarks here, so the mean is withheld.
        assert value["mean_signed_positive"] == ""
        lead = [int(d["days_before_landmark"]) for d in days if d["model"] == model]
        assert sorted(lead) == list(range(1, 31))
        grid = [c for c in cells if c["model"] == model]
        assert len(grid) == 30 * 2 * n
        assert abs(sum(float(c["mean_share"]) for c in grid) - 1.0) < 1e-3
        day = {int(d["days_before_landmark"]): float(d["mean_share"])
               for d in days if d["model"] == model}
        for k in (1, 15, 30):
            row = sum(float(c["mean_share"]) for c in grid
                      if int(c["days_before_landmark"]) == k)
            assert abs(row - day[k]) < 1e-3


def test_integrated_gradients_add_up_to_the_logit_change():
    """Completeness: per sample, attributions sum to logit(input) - logit(baseline)."""
    import torch

    from pyhealth.datasets import get_dataloader

    f = _load_script()
    train, _, _ = _fake_splits(_fake_samples(n_pat=30))(0)
    args = f.parse_args(["--root", "x", "--cache-dir", "x"])
    model = f.build_deep("transformer", train)
    model.eval()
    loader = get_dataloader(train, batch_size=16, shuffle=False)
    base = f.empty_record(train)
    # The empty record is what the processor makes of a look-back with nothing in it.
    n = len(CHANNEL_NAMES)
    assert base.shape == (30, 2 * n)
    assert torch.all(base[:, n + CHANNEL_NAMES.index("cgm_mean")] == 1)
    attr = f.integrated_gradients(model, [next(iter(loader))], base, steps=200)
    batch = next(iter(loader))
    with torch.no_grad():
        full = model(**batch)["logit"].reshape(-1)
        empty = model(**{**batch, "series": base.expand_as(batch["series"])})["logit"]
    gap = (full - empty.reshape(-1)).numpy()
    assert np.allclose(attr.sum(axis=(1, 2)), gap, atol=0.05 * max(1.0, np.abs(gap).max()))
    assert args.ig_steps == 50


def test_gap_drops_landmarks_with_a_dka_under_way():
    """Label window (landmark + gap, landmark + gap + horizon]; a DKA in the gap drops it."""
    dka = (START + timedelta(days=400)).date()
    task = _task(horizon_days=7, gap_days=7, step_days=1)
    samples = task(_patient("P1", _record()))
    first = START.date() + timedelta(days=30)
    leads = sorted(s["lead_days"] for s in samples if s["label"])
    # Positives: the DKA 8-14 days ahead, one landmark per day.
    assert leads == list(range(8, 15))
    for s in samples:
        if not s["label"]:
            assert s["lead_days"] == 15
    # Landmarks 0-7 days before the DKA (in the gap) are gone, as are the
    # 30 days after it.
    landmarks = {first + timedelta(days=k) for k in range(800)}
    kept_pos = {dka - timedelta(days=d) for d in leads}
    gone = {dka - timedelta(days=d) for d in range(0, 8)}
    assert not gone & kept_pos
    last = (START + timedelta(days=780)).date()
    n_neg = sum(1 for l in landmarks if l <= last and not 0 <= (dka - l).days <= 14
                and not 0 <= (l - dka).days < 30 and l + timedelta(days=14) <= last)
    assert sum(1 for s in samples if not s["label"]) == n_neg


def test_transformer_position_code_sees_day_order():
    """Without the code the Transformer can't tell days 2..T apart; with it, it can."""
    import torch

    from pyhealth.datasets import get_dataloader
    from pyhealth.models import Transformer
    from pyhealth.models.transformer import sinusoidal_positions

    assert sinusoidal_positions(90, 16).shape == (90, 16)
    assert sinusoidal_positions(5, 7).shape == (5, 7)
    train, _, _ = _fake_splits(_fake_samples(n_pat=20))(0)
    batch = next(iter(get_dataloader(train, batch_size=8, shuffle=False)))
    x = batch["series"]
    order = torch.cat([torch.tensor([0]), torch.randperm(x.shape[1] - 1) + 1])
    shuffled = {**batch, "series": x[:, order]}
    for code, same in ((None, True), ("sinusoidal", False)):
        torch.manual_seed(0)
        model = Transformer(dataset=train, embedding_dim=16, heads=2, dropout=0.0,
                            positional_encoding=code)
        model.eval()
        with torch.no_grad():
            a, b = model(**batch)["logit"], model(**shuffled)["logit"]
        assert torch.allclose(a, b, atol=1e-5) == same
    try:
        Transformer(dataset=train, positional_encoding="learned")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown positional_encoding accepted")


def test_attribution_uses_at_most_ig_samples_landmarks():
    f = _load_script()
    labels = [1] * 5 + [0] * 100
    keep = f.pick_for_attribution(labels, 30, seed=1)
    assert len(keep) == 30 and keep == sorted(keep)
    assert sum(labels[i] for i in keep) == 5  # every positive, the rest negatives
    assert f.pick_for_attribution(labels, 30, seed=1) == keep
    keep = f.pick_for_attribution([1] * 50 + [0] * 50, 30, seed=1)
    assert sum(1 for i in keep if i < 50) == 15
    assert f.parse_args(["--root", "x", "--cache-dir", "x"]).ig_samples == 30


def test_integrated_gradients_with_the_model_on_the_gpu():
    """A CPU batch and a model on MPS or CUDA (the crash of the first weekly run)."""
    import pytest
    import torch

    from pyhealth.datasets import get_dataloader

    device = ("cuda:0" if torch.cuda.is_available() else
              "mps" if torch.backends.mps.is_available() else None)
    if device is None:
        pytest.skip("no GPU")
    f = _load_script()
    train, _, test = _fake_splits(_fake_samples(n_pat=40))(0)
    for name in f.ATTRIBUTED:
        model = f.build_deep(name, train).to(device)
        attr = f.integrated_gradients(model, get_dataloader(test, batch_size=8),
                                      f.empty_record(train), 10, [0, 3, 9])
        assert attr.shape == (3, 30, 2 * len(CHANNEL_NAMES))
        assert np.isfinite(attr).all()
