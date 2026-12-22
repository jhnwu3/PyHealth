"""Tests for DKAForecastOSF and examples/osf_dka_forecast.py, on invented data."""

import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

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

    return DKAForecastOSF(**{"max_negatives": None, **kw})


def test_labels_follow_up_and_recovery():
    task = _task()
    samples = task(_patient("P1", _record()))
    dka = (START + timedelta(days=400)).date()
    assert samples and {s["label"] for s in samples} == {0, 1}
    for s in samples:
        assert np.asarray(s["series"]).shape == (90, 24)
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


def _fake_samples(n_pat=160, seed=0):
    from pyhealth.tasks.dka_osf_forecast import CHANNEL_NAMES

    rng = np.random.default_rng(seed)
    idx = {n: i for i, n in enumerate(CHANNEL_NAMES)}
    out = []
    for p in range(n_pat):
        for k in range(4):
            label = int(p % 3 == 0 and k == 3)
            x = np.full((30, len(CHANNEL_NAMES)), np.nan)
            x[:, idx["visits"]] = rng.random(30) < 0.1
            x[:, idx["cgm_mean"]] = rng.normal(160 + 60 * label, 20, 30)
            out.append({"patient_id": f"p{p}", "series": x.tolist(), "label": label,
                        "cgm_recent": 1, "prior_dka": int(k > 0), "lead_days": 10})
    return out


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


def test_split_keeps_patients_together_and_data_check():
    f = _load_script()
    samples = _fake_samples()
    train, val, test = split = f.split(samples, 1)
    ids = [{s["patient_id"] for s in part} for part in split]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    counts, cover = f.data_check(samples)
    assert {r["channel"] for r in cover if r["flag"] == "CHECK"} == set()
    assert any(r["item"] == "positive landmarks" for r in counts)


def test_run_end_to_end(tmp_path):
    f = _load_script()
    args = f.parse_args(["--root", "x", "--cache-dir", "x", "--models", "logreg", "rnn",
                         "--arms", "all", "history", "--seeds", "1", "--epochs", "3",
                         "--device", "cpu"])
    rows = f.run(_fake_samples(), args, tmp_path, str(tmp_path / "ckpt"), "t", _Diag())
    got = {(r["arm"], r["model"]): r for r in rows}
    assert set(got) == {("-", "coin_flips"), ("all", "logreg"), ("all", "rnn"),
                        ("history", "logreg"), ("history", "rnn")}
    assert got[("all", "logreg")]["roc_auc"] > 0.9  # the planted CGM signal
    assert got[("history", "logreg")]["roc_auc"] < 0.8  # no CGM in this arm
    assert f.by_arm(rows)[0]["seeds"] == 1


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
from test_osf_dka_forecast import _fake_samples, _Diag
args = f.parse_args(["--root", "x", "--cache-dir", "x", "--models", "xgboost", "rnn",
                     "--arms", "all", "--seeds", "1", "--epochs", "2", "--device", "cpu"])
rows = f.run(_fake_samples(), args, None, {str(tmp_path / "ckpt")!r}, "t", _Diag())
print("MODELS", sorted(r["model"] for r in rows))
""")
    out = subprocess.run([sys.executable, str(driver)], capture_output=True, text=True,
                         timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "MODELS ['coin_flips', 'rnn', 'xgboost']" in out.stdout
