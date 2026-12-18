"""Tests for the OSF DKA dataset and tasks, on invented data only."""

import csv
from datetime import datetime
from pathlib import Path

import pytest
import yaml

from pyhealth.datasets import OSFDKADataset
from pyhealth.tasks import DKAPredictionOSF, DKASanityCheckOSF
from pyhealth.tasks.dka_osf import (
    is_dka_code,
    parse_datetime,
    split_codes,
    to_float,
)

CONFIG = Path(__file__).resolve().parents[2] / "pyhealth/datasets/configs/osf_dka.yaml"

# Invented patients. Each row lists only the columns it sets; the rest are blank.
ROWS = {
    "ritm0187468_json3a_dx_hx_revised": [
        # P1: the DKA code is on the second row only.
        {"pat_mrn_id": "P1", "first_dx_date": "2020-01-01", "current_icd10_list": "E11.9, I10",
         "gender": "F", "ageatencounter": "45", "bmi_calc": ""},
        {"pat_mrn_id": "P1", "first_dx_date": "2020-02-01", "current_icd10_list": "E11.10",
         "bmi_calc": "31.5"},
        # P2: DKA only in the base population table; has pH but no A1C.
        {"pat_mrn_id": "P2", "first_dx_date": "2019-05-05", "current_icd10_list": "E10.9",
         "gender": "M", "ageatencounter": "19"},
        # P3: no DKA.
        {"pat_mrn_id": "P3", "first_dx_date": "2021-03-01", "current_icd10_list": "E11.9;I10;E11.9",
         "ageatencounter": "60", "bmi_calc": "27"},
    ],
    "ritm0187468_json4a_social_hx_revised": [
        {"pat_mrn_id": "P3", "smoking_frequency": ""},
        {"pat_mrn_id": "P3", "smoking_frequency": "Never"},
    ],
    "ritm0187468_json6_labs": [
        {"pat_mrn_id": "P1", "phvalue": "7.21", "phresultdt": "2020-02-01T10:00:00",
         "a1cvalue": "9.1", "a1cresultdt": "2020-01-15T08:00:00"},
        {"pat_mrn_id": "P1", "phvalue": "7.35", "phresultdt": "2020-01-31T09:00:00",
         "a1cvalue": "not done", "a1cresultdt": "2020-03-01T08:00:00"},
        {"pat_mrn_id": "P2", "phvalue": "7.30", "phresultdt": "2019-05-05T12:00:00"},
        {"pat_mrn_id": "P3", "phvalue": "7.40", "phresultdt": "2021-03-04 08:00:00",
         "a1cvalue": ">14.0", "a1cresultdt": "2021-03-01 07:30:00"},
        {"pat_mrn_id": "P4", "phvalue": "7.38", "phresultdt": "2022-01-01T00:00:00",
         "a1cvalue": "5.6", "a1cresultdt": "2022-01-01T00:00:00"},
    ],
    "ritm0187468_json7_basepop_with_race_eth": [
        {"pat_mrn_id": "P2", "dxcd": "E10.10"},
        {"pat_mrn_id": "P4", "dxcd": "Z00.00"},
    ],
}


@pytest.fixture(scope="module")
def root(tmp_path_factory) -> Path:
    """Writes the invented tables as CSVs with every configured column."""
    root = tmp_path_factory.mktemp("osf_dka")
    tables = yaml.safe_load(CONFIG.read_text())["tables"]
    for name, rows in ROWS.items():
        cfg = tables[name]
        columns = list(dict.fromkeys([cfg["patient_id"], *cfg["attributes"]]))
        with open(root / cfg["file_path"], "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            for row in rows:
                writer.writerow({col: row.get(col, "") for col in columns})
    return root


@pytest.fixture(scope="module")
def dataset(root, tmp_path_factory) -> OSFDKADataset:
    return OSFDKADataset(root=str(root), cache_dir=tmp_path_factory.mktemp("cache"))


class TestHelpers:
    def test_split_codes_handles_delimiters_and_lists(self):
        assert split_codes("E11.9, I10") == ["E11.9", "I10"]
        assert split_codes("E11.9;I10|Z79.4") == ["E11.9", "I10", "Z79.4"]
        assert split_codes("['E11.10', 'I10']") == ["E11.10", "I10"]
        assert split_codes(["E11.9", "I10, Z79.4"]) == ["E11.9", "I10", "Z79.4"]
        assert split_codes(None) == []
        assert split_codes("") == []

    def test_is_dka_code(self):
        assert is_dka_code("E10.10")
        assert is_dka_code("e11.11")
        assert is_dka_code("E131")
        assert not is_dka_code("E11.9")
        assert not is_dka_code("E10.65")
        assert not is_dka_code(None)

    def test_to_float_strips_limits_and_rejects_text(self):
        assert to_float(">14.0") == 14.0
        assert to_float("<= 5") == 5.0
        assert to_float("7.2") == 7.2
        assert to_float("not done") is None
        assert to_float(None) is None
        assert to_float(float("nan")) is None

    def test_parse_datetime_formats(self):
        expected = datetime(2021, 3, 4, 8, 0)
        assert parse_datetime("2021-03-04T08:00:00") == expected
        assert parse_datetime("2021-03-04 08:00:00") == expected
        assert parse_datetime("03/04/2021 08:00") == expected
        assert parse_datetime("2021-03-04") == datetime(2021, 3, 4)
        assert parse_datetime("garbage") is None
        assert parse_datetime(None) is None


class TestDataset:
    def test_loads_default_tables(self, dataset):
        assert set(dataset.unique_patient_ids) == {"P1", "P2", "P3", "P4"}
        assert dataset.tables == OSFDKADataset.DEFAULT_TABLES

    def test_generated_config(self, dataset, root):
        config = yaml.safe_load((root / "glucose" / "osf_dka_generated.yaml").read_text())
        tables = config["tables"]
        dx = tables["ritm0187468_json3a_dx_hx_revised"]
        assert dx["timestamp"] == "first_dx_date"
        assert dx["source_time_formats"] == ["%Y-%m-%d"]
        assert "pat_name" not in dx["attributes"]
        assert tables["ritm0187468_json6_labs"]["timestamp"] is None
        ph = tables["ritm0187468_json6_labs_ph"]
        assert ph["timestamp"] == "phresultdt"
        assert set(ph["source_time_formats"]) == {"%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"}
        assert ph["attributes"] == ["phcsn", "phlabnm", "phvalue", "phresultdt"]

    def test_lab_panel_tables(self, root, tmp_path):
        dataset = OSFDKADataset(
            root=str(root),
            tables=["ritm0187468_json6_labs_a1c", "ritm0187468_json6_labs_ph"],
            cache_dir=tmp_path,
        )
        p1 = dataset.get_patient("P1")
        ph = p1.get_events(event_type="ritm0187468_json6_labs_ph")
        assert [e.phvalue for e in ph] == ["7.35", "7.21"]  # sorted by result time
        assert ph[0].timestamp.isoformat() == "2020-01-31T09:00:00"
        a1c = dataset.get_patient("P3").get_events(event_type="ritm0187468_json6_labs_a1c")
        assert a1c[0].timestamp.isoformat() == "2021-03-01T07:30:00"  # space-separated source
        # P2 has no A1C value, so no A1C event.
        assert not dataset.get_patient("P2").get_events(event_type="ritm0187468_json6_labs_a1c")

    def test_config_rewritten_only_when_needed(self, dataset, root):
        from pyhealth.datasets.osf_dka_config import prepare_osf_dka

        assert "tables" not in prepare_osf_dka(str(root))  # up to date
        changed = prepare_osf_dka(
            str(root), event_times={"ritm0187468_json4a_social_hx_revised": None}
        )
        assert changed["tables"]["ritm0187468_json4a_social_hx_revised"]["event_time"] is None
        assert "tables" in prepare_osf_dka(str(root))  # back to the defaults


class TestTimeFormats:
    def test_report_and_standard_times(self):
        import pandas as pd

        from pyhealth.datasets.osf_dka_config import time_format_report, to_standard_times

        values = pd.Series(["2021-03-04 08:00:00", "3/5/2021 9:15", "", "soon", None])
        report = time_format_report(values)
        assert report["non_blank"] == 3 and report["unparsed"] == 1
        assert report["formats"] == {"%Y-%m-%d %H:%M:%S": 1, "%m/%d/%Y %H:%M": 1}
        assert report["unparsed_shapes"] == [("a", 1)]
        out = to_standard_times(values, list(report["formats"]))
        assert out.tolist()[:2] == ["2021-03-04 08:00:00", "2021-03-05 09:15:00"]
        assert out.isna().tolist() == [False, False, True, True, True]


class TestDKAPredictionOSF:
    def test_samples(self, dataset):
        task = DKAPredictionOSF()
        samples = {
            pid: task(dataset.get_patient(pid)) for pid in ("P1", "P2", "P3", "P4")
        }
        # P2 has no A1C; P4 has no diagnosis rows.
        assert samples["P2"] == [] and samples["P4"] == []

        p1 = samples["P1"][0]
        assert p1["label"] == 1  # DKA code on the second diagnosis row
        assert p1["diagnosis_codes"] == ["E11.9", "I10"]
        assert p1["ageatencounter"] == [45.0]
        assert p1["bmi_calc"] == [31.5]  # first non-blank row
        assert p1["gender"] == ["F"]
        assert p1["smoking_frequency"] == ["<missing>"]
        ph_times, ph_values = p1["phvalue"]
        assert ph_times == sorted(ph_times)
        assert ph_values[:, 0].tolist() == [7.35, 7.21]
        a1c_times, a1c_values = p1["a1cvalue"]
        assert len(a1c_times) == 1 and a1c_values.shape == (1, 1)  # "not done" dropped

        p3 = samples["P3"][0]
        assert p3["label"] == 0
        assert p3["diagnosis_codes"] == ["E11.9", "I10"]
        assert p3["gender"] == ["<missing>"]
        assert p3["smoking_frequency"] == ["Never"]
        assert p3["a1cvalue"][1][0, 0] == 14.0

    def test_set_task_and_model_forward(self, dataset):
        import torch

        from pyhealth.datasets import get_dataloader
        from pyhealth.models import MLP

        samples = dataset.set_task(DKAPredictionOSF())
        assert len(samples) == 2
        model = MLP(dataset=samples)
        batch = next(iter(get_dataloader(samples, batch_size=2, shuffle=False)))
        with torch.no_grad():
            out = model(**batch)
        assert out["y_prob"].shape[0] == 2


class TestDKASanityCheckOSF:
    def test_labels_every_patient(self, dataset):
        samples = dataset.set_task(DKASanityCheckOSF())
        labels = {s["patient_id"]: int(s["label"].item()) for s in samples}
        assert labels == {"P1": 1, "P2": 1, "P3": 0, "P4": 0}


class _Event:
    def __init__(self, timestamp=None, **attrs):
        self.timestamp = timestamp
        self.__dict__.update(attrs)


class _Patient:
    def __init__(self, patient_id, events):
        self.patient_id = patient_id
        self.events = events

    def get_events(self, event_type):
        return self.events.get(event_type, [])


class TestGlucoseFeatures:
    def _patient(self, with_cgm: bool) -> _Patient:
        t = datetime(2024, 1, 1, 8, 0)
        events = {
            "ritm0187468_json3a_dx_hx_revised": [
                _Event(t, current_icd10_list="E10.10", ageatencounter="30")],
            "ritm0187468_json6_labs_ph": [_Event(t, phvalue="7.1")],
            "ritm0187468_json6_labs_a1c": [_Event(t, a1cvalue="9.0")],
        }
        if with_cgm:
            events["dexcom_events"] = [
                _Event(datetime(2024, 1, 1, 8, 0, 30), event_kind="EGV", glucose_mg_dl="300"),
                _Event(datetime(2024, 1, 1, 9, 0), event_kind="EGV", glucose_mg_dl="Low"),
                _Event(datetime(2024, 1, 1, 9, 5), event_kind="Insulin", glucose_mg_dl=""),
            ]
            events["glooko_cgm"] = [
                _Event(datetime(2024, 1, 1, 8, 0), cgm_glucose_value_mg_dl="300"),  # same reading
                _Event(datetime(2024, 1, 3, 8, 0), cgm_glucose_value_mg_dl="100"),
            ]
        return _Patient("G1", events)

    def test_daily_cgm(self):
        from pyhealth.tasks.dka_osf import daily_cgm

        days, values = daily_cgm(self._patient(True))
        assert days == [datetime(2024, 1, 1), datetime(2024, 1, 3)]
        # Day 1: 300 (Dexcom and Glooko, counted once) and Low (40).
        assert values[0].tolist() == [170.0, 40.0, 300.0, 0.5, 0.5]
        assert values[1].tolist() == [100.0, 100.0, 100.0, 0.0, 0.0]
        assert daily_cgm(self._patient(False)) is None

    def test_task_with_glucose(self):
        task = DKAPredictionOSF(glucose=True)
        assert "cgm_daily" in task.input_schema
        assert "dexcom_events" in task.tables() and "glooko_cgm" in task.tables()
        sample = task(self._patient(True))[0]
        assert sample["label"] == 1 and sample["cgm_daily"][1].shape == (2, 5)
        assert sample["phvalue"][1][0, 0] == 7.1  # from the per-panel table
        assert task(self._patient(False)) == []  # no CGM: excluded
        plain = DKAPredictionOSF()
        assert "cgm_daily" not in plain(self._patient(False))[0]
        assert plain.tables() == OSFDKADataset.DEFAULT_TABLES
