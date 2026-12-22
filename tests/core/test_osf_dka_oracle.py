"""Tests for the whole-record DKA oracle task and script, on invented data."""

import contextlib
import importlib.util
import io
import sys
from argparse import Namespace
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from pyhealth.tasks import DKAOracleOSF
from pyhealth.tasks.dka_osf import BASEPOP_TABLE, DX_TABLE, PH_TABLE
from pyhealth.tasks.dka_osf_oracle import (
    A1C_TABLE,
    CLS,
    DEPRESSION_TABLE,
    MEDS_TABLE,
    NONE,
    STREAMS,
    band,
    med_tokens,
)

EXAMPLES = Path(__file__).parents[2] / "examples"


class _Event:
    def __init__(self, timestamp=None, **attrs):
        self.timestamp = timestamp
        self.__dict__.update(attrs)


class _Patient:
    def __init__(self, patient_id, events):
        self.patient_id = patient_id
        self._events = events

    def get_events(self, event_type):
        return self._events.get(event_type, [])


T0 = datetime(2022, 3, 1)


def _patient(pid, dka=False, depression=False):
    dka_day = T0 + timedelta(days=200)
    base = [_Event(T0, pat_enc_csn_id="1", enctype="Office Visit", gender="Female",
                   ageatencounter="16", pt_race="Race A", ethnicity="Eth B",
                   payor_name="Payor C", zipcode="61701", dxcd="E10.9")]
    dx = [_Event(T0, pat_enc_csn_id="1", current_icd10_list="E10.9, I10")]
    labs = [_Event(T0 + timedelta(days=30), a1cvalue="9.4")]
    ph = []
    if dka:
        base.append(_Event(dka_day, pat_enc_csn_id="2", enctype="Hospital Encounter",
                           hosp_admsn_time="x", dxcd="E10.10"))
        dx.append(_Event(dka_day, pat_enc_csn_id="2", current_icd10_list="E10.10, E87.2, N17.9"))
        labs.append(_Event(dka_day + timedelta(days=1), a1cvalue="13.0"))
        ph.append(_Event(dka_day, phvalue="7.05"))
    events = {BASEPOP_TABLE: base, DX_TABLE: dx, A1C_TABLE: labs, PH_TABLE: ph,
              MEDS_TABLE: [_Event(None, pat_enc_csn_id="2" if dka else "1",
                                  name="INSULIN LISPRO 100 UNIT/ML")]}
    if depression:
        events[DEPRESSION_TABLE] = [_Event(None, depressionflg="Y")]
    return _Patient(pid, events)


def test_helpers():
    assert band(7.5, (6, 7, 8)) == "7-8"
    assert band(5, (6, 7)) == "<6" and band(9, (6, 7)) == ">=7"
    assert "med_class:sglt2" in med_tokens("Empagliflozin 10 MG tablet")
    assert med_tokens("INSULIN LISPRO 100")[0] == "med:insulin_lispro"


def test_label_codes_never_inputs_and_streams_start_with_cls():
    sample = DKAOracleOSF(leak_tier=1)(_patient("p1", dka=True))[0]
    assert sample["label"] == 1
    assert set(STREAMS) <= set(sample)
    for st in STREAMS:
        assert sample[st][0] == CLS
    tokens = [t for st in STREAMS for t in sample[st]]
    assert not any(t.startswith("dx:E101") for t in tokens)  # DKA codes removed
    assert not any("dxcd" in t or "e10.10" in t.lower() for t in tokens)
    assert "dx:E872" in sample["diagnoses"] and sample["labs"][-2].startswith("ph_min")
    assert "zip3:617" in sample["demographics"] and "race:race_a" in sample["demographics"]


def test_tier2_drops_episode_rows_and_tier3_drops_utilization():
    p = _patient("p1", dka=True, depression=True)
    t1, t2, t3 = (DKAOracleOSF(leak_tier=k)(p)[0] for k in (1, 2, 3))
    assert "dx:N179" in t1["diagnoses"] and "dx:N179" not in t2["diagnoses"]
    assert "dx:E872" not in t2["diagnoses"]
    assert not any(t.startswith("ph_") for t in t2["labs"])
    assert "a1c_max:>=12" in t1["labs"] and "a1c_max:9-10" in t2["labs"]
    assert "enc:hospital_encounter" in t1["encounters"]
    assert "enc:hospital_encounter" not in t2["encounters"]
    assert t2["medications"] == [CLS, NONE]  # its order belonged to the DKA encounter
    assert t3["encounters"] == [CLS, NONE]
    assert not any(t.startswith("n_") for st in STREAMS for t in t3[st])
    assert "has:depression" in t3["flags"]


def _script():
    spec = importlib.util.spec_from_file_location("osf_dka_oracle", EXAMPLES / "osf_dka_oracle.py")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(EXAMPLES))
    spec.loader.exec_module(module)
    return module


def test_data_check_flags_a_table_only_dka_patients_have(tmp_path):
    oracle = _script()
    task = DKAOracleOSF(leak_tier=1)
    raw = [task(_patient(f"d{i}", dka=True, depression=True))[0] for i in range(15)]
    raw += [task(_patient(f"n{i}"))[0] for i in range(15)]
    samples = oracle.coarsen(raw, STREAMS, 512)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        coverage, screen = oracle.data_check(samples, STREAMS)
    row = next(r for r in coverage if r["item"] == "has:depression")
    assert row["dka_pct"] == 100 and row["no_dka_pct"] == 0
    assert "CHECK" in out.getvalue() and "LEAK?" in out.getvalue()


@pytest.mark.parametrize("models", [["logreg", "transformer"]])
def test_run_tier_end_to_end(tmp_path, models):
    oracle = _script()
    rng = np.random.default_rng(0)
    raw = []
    for i in range(120):
        label = int(i % 3 == 0)
        s = {"patient_id": f"p{i}", "label": label}
        for st in STREAMS:
            pool = [f"{st}:t{k}" for k in range(6)]
            toks = list(rng.choice(pool, size=3, replace=False))
            if label and st == "labs":
                toks.append("a1c_max:9-10")  # signal
            s[st] = [CLS] + toks
        raw.append(s)

    class _Diag:
        @contextlib.contextmanager
        def stage(self, name):
            yield

    args = Namespace(count_only=False, seed=42, models=models, max_tokens=512, epochs=3,
                     patience=None, lr=1e-2, batch_size=16, device="cpu")
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rows = oracle.run_tier(2, raw, args, STREAMS, tmp_path, str(tmp_path / "ckpt"),
                               "test", _Diag())
    text = out.getvalue()
    assert [r["model"] for r in rows] == ["coin_flips", *models]
    assert "coin flips" in text and "Chefer relevance" in text
    assert (tmp_path / "tier2" / "chefer_tokens.csv").exists()
    logreg = next(r for r in rows if r["model"] == "logreg")
    assert logreg["roc_auc"] > 0.9  # the planted token is found


def test_all_models_in_script_import_order(tmp_path):
    """XGBoost next to torch, loaded as the script loads them, in a fresh process."""
    import subprocess

    driver = tmp_path / "driver.py"
    driver.write_text(f'''
import sys
sys.argv = ["osf_dka_oracle.py"]
sys.path.insert(0, {str(EXAMPLES)!r})
import importlib.util
spec = importlib.util.spec_from_file_location("o", {str(EXAMPLES / "osf_dka_oracle.py")!r})
o = importlib.util.module_from_spec(spec); spec.loader.exec_module(o)  # xgboost first
import torch; torch.set_num_threads(1)
import contextlib, numpy as np
from argparse import Namespace
from pyhealth.tasks.dka_osf_oracle import STREAMS, CLS
rng = np.random.default_rng(0)
raw = []
for i in range(120):
    s = {{"patient_id": f"p{{i}}", "label": int(i % 3 == 0)}}
    for st in STREAMS:
        s[st] = [CLS] + list(rng.choice([f"{{st}}:t{{k}}" for k in range(6)], 3, replace=False))
    if s["label"]:
        s["labs"].append("a1c_max:9-10")
    raw.append(s)
class D:
    @contextlib.contextmanager
    def stage(self, n):
        yield
args = Namespace(count_only=False, seed=42, models=["logreg", "xgboost", "transformer"],
                 max_tokens=512, epochs=2, patience=None, lr=1e-2, batch_size=16, device="cpu")
rows = o.run_tier(1, raw, args, STREAMS, __import__("pathlib").Path({str(tmp_path)!r}),
                  {str(tmp_path / "ckpt")!r}, "t", D())
print("MODELS", [r["model"] for r in rows])
''')
    out = subprocess.run([sys.executable, str(driver)], capture_output=True, text=True,
                         timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "MODELS ['coin_flips', 'logreg', 'xgboost', 'transformer']" in out.stdout
