"""Tests for the whole-record DKA oracle task and script, on invented data."""

import csv
import contextlib
import importlib.util
import io
import sys
from argparse import Namespace
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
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

    def get_events(self, event_type, return_df=False):
        events = self._events.get(event_type, [])
        if not return_df:
            return events
        # Like Patient.get_events(return_df=True): timestamp plus
        # "<table>/<column>" columns.
        rows = [{"timestamp": e.timestamp,
                  **{f"{event_type}/{k}": v for k, v in vars(e).items() if k != "timestamp"}}
                for e in events]
        return pl.DataFrame(rows, infer_schema_length=None, strict=False)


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
    assert "med_class:sglt2" in med_tokens("JARDIANCE 25 MG PO TABS")
    for name in ("LANTUS SOLOSTAR 100 UNIT/ML", "Basaglar KwikPen", "HUMALOG 100 UNIT/ML",
                 "insulin glargine-yfgn", "TRESIBA FLEXTOUCH"):
        assert "med_class:insulin" in med_tokens(name), name
    assert "med_class:insulin" not in med_tokens("sertraline 50 mg")
    assert "med_class:steroid" in med_tokens("triamcinolone acetonide 40 mg/mL")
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


def _parts(raw, streams):
    """Train/val/test SampleDatasets (80/10/10 in order), as ``set_task`` splits them:
    processors fitted on the training part only."""
    from pyhealth.datasets import create_sample_dataset

    n = len(raw)
    chunks = raw[:int(0.8 * n)], raw[int(0.8 * n):int(0.9 * n)], raw[int(0.9 * n):]
    kwargs = dict(input_schema={st: "sequence" for st in streams},
                  output_schema={"label": "binary"}, dataset_name="osf_dka_oracle_test")
    train = create_sample_dataset(samples=chunks[0], **kwargs)
    return (train, *(create_sample_dataset(samples=c, input_processors=train.input_processors,
                                           output_processors=train.output_processors, **kwargs)
                     for c in chunks[1:]))


class _Diag:
    @contextlib.contextmanager
    def stage(self, name):
        yield


def test_data_check_flags_a_table_only_dka_patients_have(tmp_path):
    oracle = _script()
    task = DKAOracleOSF(leak_tier=1)
    raw = [task(_patient(f"d{i}", dka=True, depression=True))[0] for i in range(15)]
    raw += [task(_patient(f"n{i}"))[0] for i in range(15)]
    raw[0]["diagnoses"].append("dx:Z999")  # one patient only: never reported
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        coverage, screen = oracle.data_check(raw, STREAMS)
    row = next(r for r in coverage if r["item"] == "has:depression")
    assert row["dka_pct"] == 100 and row["no_dka_pct"] == 0
    assert "CHECK" in out.getvalue() and "LEAK?" in out.getvalue()
    assert not any(r["token"] == "dx:Z999" for r in screen)
    assert "dx:Z999" not in out.getvalue()


def test_decode_recovers_tokens_label_and_passthrough_keys():
    oracle = _script()
    task = DKAOracleOSF(leak_tier=4)
    raw = [task(_rich_patient(f"p{i}", dka=i % 2 == 0, cgm=i % 3 == 0))[0] for i in range(20)]
    train, val, test = _parts(raw, task.stream_names)
    rows = [r for part in (train, val, test) for r in oracle.decode(part, task.stream_names)]
    by_id = {s["patient_id"]: s for s in raw}
    assert len(rows) == 20
    for r in rows:
        s = by_id[r["patient_id"]]
        assert r["label"] == s["label"] and isinstance(r["label"], int)
        assert r["has_cgm"] == s["has_cgm"] and r["sources"] == s["sources"]
        assert r["tokens"] == [t for t in s["tokens"] if t != CLS]  # all seen in training

    # A token seen only outside training is unknown, and dropped.
    raw[-1]["tokens"].append("dx:ONLY_IN_TEST")
    *_, test = _parts(raw, task.stream_names)
    assert not any("dx:ONLY_IN_TEST" in r["tokens"] for r in oracle.decode(test, ("tokens",)))


@pytest.mark.parametrize("models", [["logreg", "transformer"]])
def test_run_tier_end_to_end(tmp_path, models):
    oracle = _script()
    rng = np.random.default_rng(0)
    raw = []
    for i in range(120):
        label = int(i % 3 == 0)
        s = {"patient_id": f"p{i}", "label": label, "has_cgm": i % 2, "sources": []}
        for st in STREAMS:
            pool = [f"{st}:t{k}" for k in range(6)]
            toks = list(rng.choice(pool, size=3, replace=False))
            if label and st == "labs":
                toks.append("a1c_max:9-10")  # signal
            s[st] = [CLS] + toks
        raw.append(s)
    for s in [s for s in raw[:90] if s["label"]][:5]:
        s["labs"].append("labs:rare_signal")  # 5 training patients: never written

    args = Namespace(count_only=False, seed=42, models=models, epochs=3,
                     patience=None, lr=1e-2, batch_size=16, device="cpu")
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rows = oracle.run_tier(2, _parts(raw, STREAMS), args, STREAMS, tmp_path,
                               str(tmp_path / "ckpt"), "test", _Diag())
    text = out.getvalue()
    assert [r["model"] for r in rows] == ["coin_flips", *models]
    assert "coin flips" in text and "Chefer relevance" in text
    assert (tmp_path / "tier2" / "chefer_tokens.csv").exists()
    logreg = next(r for r in rows if r["model"] == "logreg")
    assert logreg["roc_auc"] > 0.9  # the planted token is found
    assert "a1c_max:9-10" in (tmp_path / "tier2" / "logreg_tokens.csv").read_text()
    for path in (tmp_path / "tier2").glob("*.csv"):
        assert "rare_signal" not in path.read_text(), path.name
    assert "rare_signal" not in text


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
from pyhealth.datasets import create_sample_dataset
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
kw = dict(input_schema={{st: "sequence" for st in STREAMS}}, output_schema={{"label": "binary"}})
train = create_sample_dataset(samples=raw[:96], **kw)
parts = (train, *(create_sample_dataset(samples=c, input_processors=train.input_processors,
                                        output_processors=train.output_processors, **kw)
                  for c in (raw[96:108], raw[108:])))
args = Namespace(count_only=False, seed=42, models=["logreg", "xgboost", "transformer"],
                 epochs=2, patience=None, lr=1e-2, batch_size=16, device="cpu")
rows = o.run_tier(1, parts, args, STREAMS, __import__("pathlib").Path({str(tmp_path)!r}),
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

    assert token_stream("dx:E109") == "diagnoses"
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
                     epochs=2, patience=None, lr=1e-2, batch_size=16, device="cpu")
    with contextlib.redirect_stdout(io.StringIO()):
        rows = oracle.run_tier(4, _parts(raw, task.stream_names), args, task.stream_names,
                               tmp_path, str(tmp_path / "c"), "t", _Diag())
    assert [r["model"] for r in rows] == ["coin_flips", "presence", "logreg", "transformer"]
    assert all("auc_cgm_users" in r and "auc_no_cgm" in r for r in rows)
    assert (tmp_path / "tier4" / "presence_sources.csv").exists()
    chefer = (tmp_path / "tier4" / "chefer_tokens.csv").read_text()
    assert "a1c_max" in chefer and ",labs," in chefer  # flat tokens labelled by source
    coverage = (tmp_path / "tier4" / "coverage.csv").read_text()
    assert "tokens from labs" in coverage and "source: cgm" in coverage


def test_max_tokens_cuts_each_input():
    full = DKAOracleOSF(leak_tier=4)(_rich_patient("a", dka=True))[0]["tokens"]
    cut = DKAOracleOSF(leak_tier=4, max_tokens=3)(_rich_patient("a", dka=True))[0]["tokens"]
    assert len(full) > 3 and cut == full[:3]


# -- the real path: OSFDKADataset.set_task with a patient split ----------------

CONFIG = Path(__file__).resolve().parents[2] / "pyhealth/datasets/configs/osf_dka.yaml"


@pytest.fixture(scope="module")
def oracle_root(tmp_path_factory) -> Path:
    """Invented OSF tables for 24 patients: half with DKA, a third with CGM."""
    import csv

    import yaml

    root = tmp_path_factory.mktemp("osf_oracle")
    tables = yaml.safe_load(CONFIG.read_text())["tables"]

    def write(name, rows):
        cfg = tables[name]
        columns = list(dict.fromkeys([cfg["patient_id"], *cfg["attributes"]]))
        if cfg.get("timestamp"):
            columns = list(dict.fromkeys([*columns, cfg["timestamp"]]))
        path = root / cfg["file_path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            for row in rows:
                writer.writerow({col: row.get(col, "") for col in columns})

    dx, base, meds, cgm, dexcom = [], [], [], [], []
    for i in range(24):
        pid = f"Q{i:02d}"
        dx.append({"pat_mrn_id": pid, "first_dx_date": "2023-01-01",
                   "current_icd10_list": "E10.9, I10" if i % 2 else "E11.9"})
        if i % 2 == 0:
            dx.append({"pat_mrn_id": pid, "first_dx_date": "2023-06-01",
                       "current_icd10_list": "E10.10"})
        base.append({"pat_mrn_id": pid, "pat_enc_csn_id": str(i), "contact_date": "2023-01-01",
                     "enctype": "Office Visit", "gender": "F", "zipcode": "61701"})
        meds.append({"pat_mrn_id": pid, "name": "INSULIN LISPRO 100 UNIT/ML",
                     "order_route": "Subcutaneous"})
        if i % 3 == 0:
            for k in range(60):  # two days of 5-minute readings, some repeated
                minute = 5 * (k % 50)
                day = 1 + k // 30
                cgm.append({"pat_mrn_id": pid,
                            "glooko_timestamp": f"2023-02-0{day} {minute // 60:02d}:{minute % 60:02d}",
                            "cgm_glucose_value_mg_dl": str(60 + 7 * k + 10 * i)})
            dexcom.append({"pat_mrn_id": pid, "event_time": "2023-02-01T00:00:30",
                           "event_kind": "EGV", "glucose_mg_dl": "High"})
            dexcom.append({"pat_mrn_id": pid, "event_time": "2023-02-03T08:00:00",
                           "event_kind": "Calibration", "glucose_mg_dl": "99"})
    for name in DKAOracleOSF.tables():  # every table the task reads, mostly empty
        if not name.startswith("ritm0187468_json6_labs"):
            write(name, [])
    write("ritm0187468_json6_labs",
          [{"pat_mrn_id": f"Q{i:02d}", "a1cvalue": str(7 + i % 5),
            "a1cresultdt": "2023-03-01T08:00:00"} for i in range(24)])
    write("ritm0187468_json3a_dx_hx_revised", dx)
    write("ritm0187468_json7_basepop_with_race_eth", base)
    write("ritm0187468_json5a_meds_revised", meds)
    write("glooko_cgm", cgm)
    write("dexcom_events", dexcom)
    return root


def _old_cgm_tokens(task, readings):
    """The CGM tokens as computed before ``cgm_frame``, from ``cgm_readings``."""
    from pyhealth.tasks.dka_osf_oracle import band, count_band

    if not readings:
        return ["cgm:none"]
    v = np.array([r for _, r in readings], dtype=float)
    days = len({(t.year, t.month, t.day) for t, _ in readings})
    cv = float(v.std() / v.mean()) if v.mean() > 0 else 0.0
    return task._counts([
        "cgm:yes", f"n_cgm_days:{count_band(days)}",
        f"cgm_mean:{band(float(v.mean()), (140, 155, 180, 210, 240))}",
        f"cgm_above250:{band(float((v > 250).mean()), (0.05, 0.10, 0.25, 0.50))}",
        f"cgm_below70:{band(float((v < 70).mean()), (0.01, 0.04, 0.10))}",
        f"cgm_cv:{band(cv, (0.30, 0.36, 0.45))}"])


def test_set_task_with_split_and_workers(oracle_root, tmp_path):
    from pyhealth.datasets import OSFDKADataset, PatientSplit
    from pyhealth.tasks.dka_osf import cgm_readings

    task = DKAOracleOSF(leak_tier=4)
    dataset = OSFDKADataset(root=str(oracle_root), tables=task.tables(), cache_dir=tmp_path)

    # cgm_frame on real patients gives the tokens cgm_readings gave.
    for pid in ("Q00", "Q01", "Q03", "Q09"):
        patient = dataset.get_patient(pid)
        for tier in (1, 3):
            t = DKAOracleOSF(leak_tier=tier)
            assert t._cgm_tokens(patient) == _old_cgm_tokens(t, cgm_readings(patient))

    parts = dataset.set_task(task, num_workers=2,
                             split=PatientSplit(ratios=(0.8, 0.1, 0.1), seed=0))
    assert len(parts) == 3 and sum(len(p) for p in parts) == 24
    oracle = _script()
    rows = [r for p in parts for r in oracle.decode(p, task.stream_names)]
    assert sorted(r["patient_id"] for r in rows) == [f"Q{i:02d}" for i in range(24)]
    for r in rows:
        i = int(r["patient_id"][1:])
        assert r["label"] == int(i % 2 == 0)
        assert r["has_cgm"] == int(i % 3 == 0)
        assert ("cgm" in r["sources"]) == (i % 3 == 0) and "medications" in r["sources"]
        assert "med:insulin_lispro" in r["tokens"]
        assert any(t.startswith("a1c_max:") for t in r["tokens"])
        assert any(t.startswith("cgm_mean:") for t in r["tokens"]) == (i % 3 == 0)
    raw = next(iter(parts[0]))
    assert {"tokens", "has_cgm", "sources", "label", "patient_id"} <= set(raw)

    tier5 = dataset.set_task(DKAOracleOSF(leak_tier=5), num_workers=2,
                             split=PatientSplit(ratios=(0.8, 0.1, 0.1), seed=0))
    assert sum(len(p) for p in tier5) == 8


def test_write_keeps_columns_of_every_row(tmp_path):
    o = _script()
    rows = [{"tier": 4, "model": "coin_flips"},
            {"tier": 4, "model": "logreg", "auc_cgm_users": 0.7}]
    o.write(tmp_path / "s.csv", rows)
    with (tmp_path / "s.csv").open() as fh:
        written = list(csv.DictReader(fh))
    assert [r["model"] for r in written] == ["coin_flips", "logreg"]
    assert written[0]["auc_cgm_users"] == "" and written[1]["auc_cgm_users"] == "0.7"
