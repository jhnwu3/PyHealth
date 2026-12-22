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


# -- tiers 4 and 5 ------------------------------------------------------------

def _rich_patient(pid, dka=False, cgm=True):
    """``_patient`` plus CGM, an IV episode drug, social history and a visit JSON."""
    from pyhealth.tasks.dka_osf import GLOOKO_CGM_TABLE, SOCIAL_TABLE
    from pyhealth.tasks.dka_osf_oracle import OFFICE_TABLE

    p = _patient(pid, dka=dka, depression=True)
    p._events[MEDS_TABLE] = p._events[MEDS_TABLE] + [
        _Event(None, pat_enc_csn_id="9", name="MANNITOL 20 % IV SOLN", order_route="Intravenous"),
        _Event(None, pat_enc_csn_id="9", name="ONDANSETRON 4 MG", order_route="IV"),
        _Event(None, pat_enc_csn_id="1", name="SERTRALINE 50 MG TABLET", order_route="Oral")]
    p._events[SOCIAL_TABLE] = [_Event(T0, smoking_frequency="Never")]
    p._events[OFFICE_TABLE] = [_Event(None, zde="[{'visittype': 'Education', 'vsa': [{'x': 1}]}]")]
    if cgm:
        p._events[GLOOKO_CGM_TABLE] = [
            _Event(T0 + timedelta(days=10, minutes=5 * k), cgm_glucose_value_mg_dl=str(150 + k))
            for k in range(300)]
    return p


def test_tier4_is_one_flat_set_without_leaks_or_missing_tokens():
    from pyhealth.tasks.dka_osf_oracle import FLAT_STREAM, token_stream

    task = DKAOracleOSF(leak_tier=4)
    assert task.stream_names == (FLAT_STREAM,) and task.input_schema == {"tokens": "sequence"}
    with_cgm = task(_rich_patient("a", dka=True))[0]
    without = task(_rich_patient("b", cgm=False))[0]
    for s in (with_cgm, without):
        toks = s["tokens"]
        assert toks[0] == CLS and toks.count(CLS) == 1 and NONE not in toks
        assert not set(STREAMS) & set(s)
        assert not any(t.startswith(("has:", "n_", "enc:", "sex:", "age:", "race:", "zip3:",
                                     "payor:", "smoking_frequency:")) for t in toks)
        assert not any("mannitol" in t or "ondansetron" in t for t in toks)
        assert "med:sertraline_mg" in toks and "officevisit:visittype=education" in toks
        assert "cgm:yes" not in toks and "cgm:none" not in toks
    assert any(t.startswith("cgm_mean:") for t in with_cgm["tokens"])
    assert not any(token_stream(t) == "cgm" for t in without["tokens"])
    assert with_cgm["has_cgm"] == 1 and without["has_cgm"] == 0
    assert "cgm" in with_cgm["sources"] and "cgm" not in without["sources"]
    assert "medications" in without["sources"]


def test_tier5_keeps_only_cgm_patients():
    task = DKAOracleOSF(leak_tier=5)
    assert task(_rich_patient("b", cgm=False)) == []
    assert task(_rich_patient("a"))[0]["has_cgm"] == 1


def test_token_stream():
    from pyhealth.tasks.dka_osf_oracle import episode_med, token_stream, visit_types

    assert token_stream("dx:E109") == "diagnoses" and token_stream("dxcat:E11") == "diagnoses"
    assert token_stream("a1c_max:9-10") == "labs" and token_stream("cgm_cv:0.3-0.36") == "cgm"
    assert token_stream("mychart:mychartpt=0") == "flags"
    assert token_stream("insulin_daily:40-60") == "pump"
    assert token_stream("smoking_frequency:never") == "social"
    assert episode_med("Sodium bicarbonate 650 mg") and episode_med("NS 3 % sodium chloride")
    assert not episode_med("insulin glargine", "Subcutaneous")
    assert visit_types('[{"visittype": "Office Visit"}, {"visittype": "Telemedicine"}]') == [
        "office_visit", "telemedicine"]


def test_tier4_run_with_presence_baseline_and_attribution(tmp_path):
    oracle = _script()
    task = DKAOracleOSF(leak_tier=4)
    raw = []
    for i in range(240):
        dka = i % 3 == 0
        raw += task(_rich_patient(f"p{i}", dka=dka, cgm=(i % 2 == 0)))
    args = Namespace(count_only=False, seed=1, models=["presence", "logreg", "transformer"],
                     max_tokens=512, epochs=2, patience=None, lr=1e-2, batch_size=16,
                     device="cpu")

    class Diag:
        @contextlib.contextmanager
        def stage(self, name):
            yield

    with contextlib.redirect_stdout(io.StringIO()):
        rows = oracle.run_tier(4, raw, args, task.stream_names, tmp_path, str(tmp_path / "c"),
                               "t", Diag())
    assert [r["model"] for r in rows] == ["coin_flips", "presence", "logreg", "transformer"]
    assert all("auc_cgm_users" in r and "auc_no_cgm" in r for r in rows)
    assert (tmp_path / "tier4" / "presence_sources.csv").exists()
    chefer = (tmp_path / "tier4" / "chefer_tokens.csv").read_text()
    assert "a1c_max" in chefer and ",labs," in chefer  # flat tokens labelled by source
    coverage = (tmp_path / "tier4" / "coverage.csv").read_text()
    assert "tokens from labs" in coverage and "source: cgm" in coverage
