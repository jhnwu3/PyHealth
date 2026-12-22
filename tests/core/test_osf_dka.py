"""Tests for the OSF DKA dataset and tasks, on invented data only."""

import csv
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl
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

    def get_events(self, event_type, return_df=False):
        events = self.events.get(event_type, [])
        if not return_df:
            return events
        # Like Patient.get_events(return_df=True): timestamp plus
        # "<table>/<column>" columns.
        rows = [{"timestamp": e.timestamp,
                  **{f"{event_type}/{k}": v for k, v in vars(e).items() if k != "timestamp"}}
                for e in events]
        return pl.DataFrame(rows, infer_schema_length=None, strict=False)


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


def _hourly(start: datetime, days: int, value=lambda h: 120.0):
    from datetime import timedelta

    return [(start + timedelta(hours=h), value(h)) for h in range(days * 24)]


class TestGlucoseWindows:
    """Rolling-window DKA forecasting from CGM, on invented patients."""

    def _patient(self, pid, readings, dka=None, last_dx=None):
        t0 = datetime(2024, 1, 1)
        dx = [_Event(t0, current_icd10_list="E11.9")]
        if dka:
            dx.append(_Event(dka, current_icd10_list="E10.10"))
        if last_dx:
            dx.append(_Event(last_dx, current_icd10_list="E11.9"))
        cgm = [_Event(t, cgm_glucose_value_mg_dl=str(v)) for t, v in readings]
        return _Patient(pid, {"ritm0187468_json3a_dx_hx_revised": dx, "glooko_cgm": cgm})

    def test_labels_and_censoring(self):
        from datetime import timedelta

        from pyhealth.tasks import DKAGlucoseWindowsOSF

        task = DKAGlucoseWindowsOSF(window=timedelta(days=7), horizon=timedelta(days=7))
        dka = datetime(2024, 2, 5, 10, 0)
        samples = task(self._patient("G1", _hourly(datetime(2024, 1, 1), 40), dka=dka))
        ends = [datetime.strptime(s["record_id"].split("_")[1], "%Y%m%d") for s in samples]
        # Prediction days Jan 8 .. Feb 5 (Feb 5 00:00 is still before the DKA).
        assert ends[0] == datetime(2024, 1, 8) and ends[-1] == datetime(2024, 2, 5)
        assert all(end < dka for end in ends)  # nothing at or after the first DKA
        positives = [e for e, s in zip(ends, samples) if s["label"] == 1]
        assert positives[0] == datetime(2024, 1, 30) and positives[-1] == datetime(2024, 2, 5)
        glucose = samples[0]["glucose"]
        # Hours 0..167 of Jan 1-7: the input stops before the Jan 8 prediction time.
        assert glucose["time"][0] == 0.0 and glucose["time"][-1] == 167.0
        assert glucose["values"].shape == (168, 1)
        assert not np.isnan(glucose["values"]).any()  # hourly readings fill every step
        gappy = task(self._patient("G2", _hourly(datetime(2024, 1, 1), 10)[::2],
                                   last_dx=datetime(2024, 3, 1)))[0]
        assert np.isnan(gappy["glucose"]["values"][1::2]).all()  # odd hours missing

    def test_follow_up_and_coverage(self):
        from datetime import timedelta

        from pyhealth.tasks import DKAGlucoseWindowsOSF

        task = DKAGlucoseWindowsOSF(window=timedelta(days=7), horizon=timedelta(days=7))
        # No DKA, CGM for 20 days, nothing after: the last 7 days lack follow-up.
        readings = _hourly(datetime(2024, 1, 1), 20)
        ends = [s["record_id"] for s in task(self._patient("G3", readings))]
        assert ends[0].endswith("20240108") and ends[-1].endswith("20240113")
        # A later diagnosis row extends follow-up; coverage stops windows after CGM ends.
        later = task(self._patient("G3", readings, last_dx=datetime(2024, 3, 1)))
        assert later[-1]["record_id"].endswith("20240124")  # Jan 17-23 still half covered
        assert all(s["label"] == 0 for s in later)
        assert not DKAGlucoseWindowsOSF(require_follow_up=False)(self._patient("G4", []))


class TestDKACohort:
    """Patient-level cohort counts, on invented patients."""

    def _patient(self, pid, readings, dkas=(), encounter_dka=None, untimed=False):
        dx = [_Event(datetime(2023, 6, 1), current_icd10_list="E11.9")]
        dx += [_Event(t, current_icd10_list="E10.10") for t in dkas]
        if untimed:
            dx.append(_Event(None, current_icd10_list="E10.11"))
        enc = [_Event(encounter_dka, dxcd="E10.10")] if encounter_dka else []
        cgm = [_Event(t, cgm_glucose_value_mg_dl=str(v)) for t, v in readings]
        return _Patient(pid, {"ritm0187468_json3a_dx_hx_revised": dx,
                              "ritm0187468_json7_basepop_with_race_eth": enc,
                              "glooko_cgm": cgm})

    def test_matches_window_task_and_counts_later_dkas(self):
        from datetime import timedelta

        from pyhealth.tasks import DKACohortOSF, DKAGlucoseWindowsOSF

        kw = dict(window=timedelta(days=7), horizon=timedelta(days=7))
        patient = self._patient(
            "C1", _hourly(datetime(2024, 1, 1), 80),
            dkas=[datetime(2024, 2, 5, 10)], encounter_dka=datetime(2024, 3, 10, 9))
        sample = DKACohortOSF(**kw)(patient)[0]
        windows = DKAGlucoseWindowsOSF(**kw)(patient)
        assert sample["positive_windows_first"] == sum(s["label"] for s in windows) == 7
        assert sample["positive_windows_any"] == 14  # the March DKA adds 7 more
        assert sample["first_dka"] == "during_cgm" and sample["first_dka_usable"]
        assert (sample["dka_during_cgm"], sample["dka_usable"]) == (2, 2)
        assert (sample["dka_dx"], sample["dka_encounter"]) == (1, 1)
        assert sample["cgm_days"] == 80 and sample["label"] == 1

    def test_dka_before_cgm_and_no_cgm(self):
        from datetime import timedelta

        from pyhealth.tasks import DKACohortOSF

        task = DKACohortOSF(window=timedelta(days=7), horizon=timedelta(days=7))
        early = task(self._patient("C2", _hourly(datetime(2024, 1, 1), 20),
                                   dkas=[datetime(2023, 12, 1)], untimed=True))[0]
        assert early["first_dka"] == "before_cgm" and not early["first_dka_usable"]
        assert early["days_first_dka_to_cgm"] == 31.0 and early["dka_untimed"] == 1
        assert early["positive_windows_first"] == 0
        # Too early: fewer than `window` days of CGM before the DKA.
        short = task(self._patient("C3", _hourly(datetime(2024, 1, 1), 20),
                                   dkas=[datetime(2024, 1, 5)]))[0]
        assert short["first_dka"] == "during_cgm" and short["positive_windows_first"] == 0
        none = task(self._patient("C4", [], dkas=[datetime(2024, 1, 5)]))[0]
        assert none["first_dka"] == "no_cgm" and none["cgm_readings"] == 0
        assert DKACohortOSF(cgm_only=True)(self._patient("C4", [])) == []

    def test_summary(self):
        from datetime import timedelta

        from pyhealth.tasks import DKACohortOSF
        from pyhealth.tasks.dka_osf import summarize_cohort

        task = DKACohortOSF(window=timedelta(days=7), horizon=timedelta(days=7))
        patients = [
            self._patient("C1", _hourly(datetime(2024, 1, 1), 40), dkas=[datetime(2024, 2, 5)]),
            self._patient("C2", _hourly(datetime(2024, 1, 1), 20), dkas=[datetime(2023, 12, 1)]),
            self._patient("C3", _hourly(datetime(2024, 1, 1), 20)),
            self._patient("C4", [], dkas=[datetime(2024, 1, 5)]),
            self._patient("C5", []),
        ]
        stats = summarize_cohort(s for p in patients for s in task(p))
        assert stats["patients"] == 5 and stats["patients_with_cgm"] == 3
        assert stats["dka_patients_with_cgm"] == 2 and stats["dka_patients_without_cgm"] == 1
        assert stats["cgm_dka_first_before_cgm"] == 1 and stats["cgm_dka_first_during_cgm"] == 1
        assert stats["median_days_first_dka_before_cgm"] == 31.0
        assert stats["patients_first_dka_usable"] == 1
        assert stats["positive_windows_first_dka"] == 7


@pytest.fixture(scope="module")
def glucose_root(tmp_path_factory) -> Path:
    """Invented OSF tables plus prepared glucose tables, 40 days of hourly CGM."""

    root = tmp_path_factory.mktemp("osf_glucose")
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

    dx = []
    for pid in ("G1", "G2"):  # first DKA on day 35
        dx += [{"pat_mrn_id": pid, "first_dx_date": "2024-01-01", "current_icd10_list": "E10.9"},
               {"pat_mrn_id": pid, "first_dx_date": "2024-02-05", "current_icd10_list": "E10.10"}]
    for pid in ("G3", "G4"):  # no DKA; seen again in March
        dx += [{"pat_mrn_id": pid, "first_dx_date": "2024-01-01", "current_icd10_list": "E10.9"},
               {"pat_mrn_id": pid, "first_dx_date": "2024-03-15", "current_icd10_list": "E10.9"}]
    write("ritm0187468_json3a_dx_hx_revised", dx)
    write("ritm0187468_json7_basepop_with_race_eth",
          [{"pat_mrn_id": p, "dxcd": "Z00.00"} for p in ("G1", "G2", "G3", "G4")])

    t0 = datetime(2024, 1, 1)
    rise = lambda h: 110.0 + (h / 24) * 6 + 15 * np.sin(h / 4)  # noqa: E731
    flat = lambda h: 125.0 + 20 * np.sin(h / 5)  # noqa: E731
    dexcom, glooko = [], []
    for pid, curve, rows, fmt in (("G1", rise, dexcom, "%Y-%m-%dT%H:%M:%S"),
                                  ("G3", flat, dexcom, "%Y-%m-%dT%H:%M:%S"),
                                  ("G2", rise, glooko, "%Y-%m-%d %H:%M"),
                                  ("G4", flat, glooko, "%Y-%m-%d %H:%M")):
        for time, value in _hourly(t0, 40, curve):
            stamp = time.strftime(fmt)
            if rows is dexcom:
                rows.append({"pat_mrn_id": pid, "event_time": stamp, "event_kind": "EGV",
                             "glucose_mg_dl": f"{value:.0f}"})
            else:
                rows.append({"pat_mrn_id": pid, "glooko_timestamp": stamp,
                             "cgm_glucose_value_mg_dl": f"{value:.0f}"})
    write("dexcom_events", dexcom)
    write("glooko_cgm", glooko)
    return root


# Training part holds one patient with DKA and one without, so it has both labels.
GLUCOSE_SPLIT = (["G1", "G3"], ["G2", "G4"])


class TestGlucoseWindowsWithRNN:
    def test_dataset_task_and_rnn(self, glucose_root, tmp_path):
        import torch
        from datetime import timedelta

        from pyhealth.datasets import SubjectSplit, get_dataloader
        from pyhealth.models import RNN
        from pyhealth.tasks import DKAGlucoseWindowsOSF

        task = DKAGlucoseWindowsOSF(window=timedelta(days=7), horizon=timedelta(days=7))
        dataset = OSFDKADataset(root=str(glucose_root), tables=task.tables(), cache_dir=tmp_path)
        # Processors learn the z-score from the training patients only.
        train, held_out = dataset.set_task(task, split=SubjectSplit(GLUCOSE_SPLIT))
        samples = train
        labels = [int(s["label"].item()) for s in train] + [int(s["label"].item()) for s in held_out]
        assert sum(labels) == 2 * 7  # G1 and G2: Jan 29 .. Feb 4 predict the Feb 5 DKA
        assert 0 < labels.count(0)
        value, mask = samples[0]["glucose"]  # the default "dense" view
        assert value.shape == (7 * 24, 2)  # hourly steps; value + missing indicator
        assert mask.shape == (7 * 24,)

        model = RNN(dataset=samples, embedding_dim=16, hidden_dim=16)
        batch = next(iter(get_dataloader(samples, batch_size=8, shuffle=True)))
        out = model(**batch)
        out["loss"].backward()
        assert out["y_prob"].shape == (8, 1)
        assert torch.isfinite(out["loss"])

    def test_trainer_with_patient_split(self, glucose_root, tmp_path):
        from datetime import timedelta

        from pyhealth.datasets import SubjectSplit, get_dataloader
        from pyhealth.models import RNN
        from pyhealth.tasks import DKAGlucoseWindowsOSF
        from pyhealth.trainer import Trainer

        task = DKAGlucoseWindowsOSF(window=timedelta(days=7), horizon=timedelta(days=7))
        dataset = OSFDKADataset(root=str(glucose_root), tables=task.tables(), cache_dir=tmp_path)
        train, test = dataset.set_task(task, split=SubjectSplit(GLUCOSE_SPLIT))
        patients = [{s["patient_id"] for s in part} for part in (train, test)]
        assert not (patients[0] & patients[1])
        trainer = Trainer(model=RNN(dataset=train, embedding_dim=8, hidden_dim=8),
                          metrics=["roc_auc", "pr_auc"], enable_logging=False)
        trainer.train(train_dataloader=get_dataloader(train, batch_size=16, shuffle=True),
                      epochs=1)
        scores = trainer.evaluate(get_dataloader(test, batch_size=16, shuffle=False))
        assert "loss" in scores


class TestGlucoseWindowViews:
    """Each view of the task runs with a model that reads it."""

    @pytest.fixture(scope="class")
    def dataset(self, glucose_root, tmp_path_factory):
        from pyhealth.tasks import DKAGlucoseWindowsOSF

        return OSFDKADataset(root=str(glucose_root), tables=DKAGlucoseWindowsOSF().tables(),
                             cache_dir=tmp_path_factory.mktemp("views_cache"))

    def _samples(self, dataset, **kwargs):
        """Training samples of one view; processors fitted on G1 and G3."""
        from datetime import timedelta

        from pyhealth.datasets import SubjectSplit
        from pyhealth.tasks import DKAGlucoseWindowsOSF

        task = DKAGlucoseWindowsOSF(window=timedelta(days=7), horizon=timedelta(days=7), **kwargs)
        train, _ = dataset.set_task(task, split=SubjectSplit(GLUCOSE_SPLIT))
        return task, train

    def _step(self, model, samples):
        import torch

        from pyhealth.datasets import get_dataloader

        batch = next(iter(get_dataloader(samples, batch_size=8, shuffle=False)))
        out = model(**batch)
        out["loss"].backward()
        assert out["y_prob"].shape == (8, 1) and torch.isfinite(out["loss"])

    def test_views_offered(self):
        from pyhealth.tasks import DKAGlucoseWindowsOSF

        assert set(DKAGlucoseWindowsOSF.views) == {"dense", "jagged", "tabular", "events"}
        assert DKAGlucoseWindowsOSF().view == "dense"

    @pytest.mark.parametrize("name", ["RNN", "StageNet", "Transformer"])
    def test_dense_models(self, dataset, name):
        import pyhealth.models as models

        model_cls = getattr(models, name)
        task, samples = self._samples(dataset, model=model_cls)
        assert task.view == "dense"
        self._step(model_cls(dataset=samples), samples)

    def test_jagged_with_rnn_v2(self, dataset):
        from pyhealth.models import RNN_V2

        task, samples = self._samples(dataset, model=RNN_V2)
        assert task.view == "jagged"
        model = RNN_V2(dataset=samples, embedding_dim={"glucose": [{"values": 16}]}, hidden_dim=16)
        self._step(model, samples)

    def test_tabular_with_logistic_regression(self, dataset):
        from pyhealth.models import LogisticRegression

        task, samples = self._samples(dataset, view="tabular")
        self._step(LogisticRegression(dataset=samples), samples)

    def test_events_view_processes(self, dataset):
        _, samples = self._samples(dataset, view="events")
        assert len(samples) > 0 and samples[0]["glucose"] is not None

    def test_same_samples_and_labels_in_every_view(self, dataset):
        labels = {}
        for view in ("dense", "jagged", "tabular"):
            _, samples = self._samples(dataset, view=view)
            labels[view] = sorted((s["record_id"], int(s["label"].item())) for s in samples)
        assert labels["dense"] == labels["jagged"] == labels["tabular"]


class TestDKACohortWithDataset:
    def test_set_task_and_summary(self, glucose_root, tmp_path):
        from datetime import timedelta

        from pyhealth.tasks import DKACohortOSF
        from pyhealth.tasks.dka_osf import summarize_cohort

        task = DKACohortOSF(window=timedelta(days=7), horizon=timedelta(days=7))
        dataset = OSFDKADataset(root=str(glucose_root), tables=task.tables(), cache_dir=tmp_path)
        stats = summarize_cohort(dataset.set_task(task))
        assert stats["patients"] == stats["patients_with_cgm"] == 4
        assert stats["cgm_dexcom_only"] == stats["cgm_glooko_only"] == 2
        assert stats["dka_patients_with_cgm"] == stats["cgm_dka_first_during_cgm"] == 2
        # Same count as DKAGlucoseWindowsOSF's positives on this data.
        assert stats["positive_windows_first_dka"] == 2 * 7


def _real_patient(pid, dexcom=(), glooko=(), dx=(), **tables):
    """A pyhealth Patient from (time, attrs) rows per table."""
    import polars as pl

    from pyhealth.data import Patient

    rows = []
    for table, items in (("dexcom_events", dexcom), ("glooko_cgm", glooko),
                         ("ritm0187468_json3a_dx_hx_revised", dx), *tables.items()):
        for time, attrs in items:
            rows.append({"timestamp": time, "event_type": table,
                         **{f"{table}/{k}": v for k, v in attrs.items()}})
    columns = sorted({k for r in rows for k in r} - {"timestamp", "event_type"})
    frame = pl.DataFrame(
        [{"timestamp": r["timestamp"], "event_type": r["event_type"],
          **{c: r.get(c) for c in columns}} for r in rows],
        schema={"timestamp": pl.Datetime("ms"), "event_type": pl.String,
                **{c: pl.String for c in columns}},
    )
    return Patient(patient_id=pid, data_source=frame)


class TestGlucoseClassification:
    """Segment classification by DKA history, on invented patients."""

    def test_polars_binning_matches_event_path(self):
        from datetime import timedelta

        from pyhealth.tasks.dka_osf import binned_cgm

        t0 = datetime(2024, 1, 1)
        dexcom = [(t0 + timedelta(minutes=5 * k, seconds=k % 7),
                   {"event_kind": "EGV", "glucose_mg_dl": str(100 + k % 50)}) for k in range(600)]
        dexcom += [(t0 + timedelta(hours=3), {"event_kind": "EGV", "glucose_mg_dl": "Low"}),
                   (t0 + timedelta(hours=4), {"event_kind": "EGV", "glucose_mg_dl": "High"}),
                   (t0 + timedelta(hours=5), {"event_kind": "Insulin", "glucose_mg_dl": ""})]
        glooko = [(t0 + timedelta(minutes=5 * k), {"cgm_glucose_value_mg_dl": str(100 + k % 50)})
                  for k in range(0, 900, 3)]  # overlaps Dexcom: same minute and value count once
        real = _real_patient("R1", dexcom, glooko)
        fake = _Patient("R1", {
            "dexcom_events": [_Event(t, **a) for t, a in dexcom],
            "glooko_cgm": [_Event(t, **a) for t, a in glooko],
        })
        starts, means = binned_cgm(real)
        fake_starts, fake_means = binned_cgm(fake)  # no DataFrame access: event path
        assert starts == fake_starts and len(starts) == 75
        np.testing.assert_allclose(means, fake_means)
        assert binned_cgm(_real_patient("R2", dx=[(t0, {"current_icd10_list": "E11.9"})]))[0] == []

    def test_segments_labels_and_exclusion(self):
        from datetime import timedelta

        from pyhealth.tasks import DKAGlucoseClassificationOSF

        task = DKAGlucoseClassificationOSF(window=timedelta(days=7), exclude=timedelta(days=7))
        glooko = [(t, {"cgm_glucose_value_mg_dl": str(v)}) for t, v in _hourly(datetime(2024, 1, 1), 40)]
        dka = _real_patient("D1", glooko=glooko, dx=[
            (datetime(2024, 1, 1), {"current_icd10_list": "E11.9"}),
            (datetime(2024, 2, 5), {"current_icd10_list": "E10.10"})])
        samples = task(dka)
        starts = [s["record_id"].split("_")[1] for s in samples]
        # Weekly segments from Jan 1; Jan 29 and Feb 5 fall within 7 days of the DKA.
        assert starts == ["20240101", "20240108", "20240115", "20240122"]
        assert all(s["label"] == 1 for s in samples)
        assert samples[0]["glucose"]["values"].shape == (168, 1)
        plain = _real_patient("N1", glooko=glooko, dx=[
            (datetime(2024, 1, 1), {"current_icd10_list": "E11.9"})])
        negatives = task(plain)
        # Six segments: the last (Feb 5-11) has 5 of 7 days of readings.
        assert len(negatives) == 6 and all(s["label"] == 0 for s in negatives)
        capped = DKAGlucoseClassificationOSF(window=timedelta(days=7), max_segments=3)(plain)
        assert [s["record_id"][-8:] for s in capped] == ["20240101", "20240115", "20240205"]
        assert task.output_schema == {"label": ("binary", {"pos_weight": "balanced"})}
        assert DKAGlucoseClassificationOSF(pos_weight=None).output_schema == {"label": "binary"}


class TestGlucoseClassificationWithDataset:
    def test_balanced_weight_and_rnn(self, glucose_root, tmp_path):
        from datetime import timedelta

        import torch

        from pyhealth.datasets import SubjectSplit, get_dataloader
        from pyhealth.models import RNN
        from pyhealth.tasks import DKAGlucoseClassificationOSF

        task = DKAGlucoseClassificationOSF(
            window=timedelta(days=7), exclude=timedelta(days=7), model=RNN)
        dataset = OSFDKADataset(root=str(glucose_root), tables=task.tables(), cache_dir=tmp_path)
        train, test = dataset.set_task(task, split=SubjectSplit(GLUCOSE_SPLIT))
        labels = [int(s["label"].item()) for s in train]
        # G1: 4 positive segments; G3: 6 negative ones. Weight = 6 / 4.
        assert labels.count(1) == 4 and labels.count(0) == 6
        weight = train.output_processors["label"].weight
        assert torch.allclose(weight, torch.tensor([1.5]))
        model = RNN(dataset=train, embedding_dim=16, hidden_dim=16)
        out = model(**next(iter(get_dataloader(train, batch_size=10, shuffle=False))))
        out["loss"].backward()
        assert torch.isfinite(out["loss"])


A1C, SOCIAL, BASE = ("ritm0187468_json6_labs_a1c", "ritm0187468_json4a_social_hx_revised",
                     "ritm0187468_json7_basepop_with_race_eth")


class TestFeatureAudit:
    """Coverage of EHR and insulin features per CGM segment, on invented patients."""

    def _audit(self, patient, **kw):
        from datetime import timedelta

        from pyhealth.tasks import DKAFeatureAuditOSF

        week = timedelta(days=7)
        return DKAFeatureAuditOSF(**{"window": week, "exclude": week, **kw})(patient)

    def _glooko(self, days=28):
        return [(t, {"cgm_glucose_value_mg_dl": str(v)})
                for t, v in _hourly(datetime(2024, 1, 1), days)]

    def test_values_are_looked_up_backward_in_time(self):
        # Four weekly segments from Jan 1; A1C and BMI are recorded on Jan 10.
        patient = _real_patient(
            "A1", glooko=self._glooko(),
            dx=[(datetime(2024, 1, 10), {"current_icd10_list": "E10.9, I10", "bmi_calc": "24",
                                         "gender": "F", "birth_date": "1990-01-01"})],
            **{A1C: [(datetime(2024, 1, 10), {"a1cvalue": "8.1"})],
               SOCIAL: [(datetime(2023, 1, 1), {"smoking_frequency": "Never"})],
               "glooko_bolus": [(datetime(2024, 1, d), {"insulin_delivered_u": "4",
                                                        "carbs_input_g": "0"})
                                for d in (1, 2, 3, 4, 15)]})
        (sample,) = self._audit(patient)
        assert sample["segments"] == 4 and sample["label"] == 0
        present = sample["present"]
        assert present["a1c"] == present["bmi"] == present["diabetes_type"] == 3
        assert present["insulin_any"] == 2 and present["insulin_half_days"] == 1
        assert present["carbs_any"] == 0  # a bolus with 0 g of carbs is not a carb entry
        assert present["smoking"] == present["age"] == present["sex"] == 4
        assert present["alcohol"] == present["race"] == 0
        assert sample["conditions"] == ["hypertension", "type 1 diabetes"]

    def test_rows_near_a_dka_are_left_out(self):
        dka = datetime(2023, 12, 1)
        patient = _real_patient(
            "A2", glooko=self._glooko(),
            dx=[(dka, {"current_icd10_list": "E10.10", "pat_enc_csn_id": "7"}),
                (dka, {"current_icd10_list": "E10.9"}),  # same day as the DKA
                # Coded in the DKA encounter, but dated three weeks later.
                (datetime(2023, 12, 22), {"current_icd10_list": "I10", "pat_enc_csn_id": "7"})],
            **{A1C: [(datetime(2023, 12, 3), {"a1cvalue": "12.0"})]})
        (sample,) = self._audit(patient)
        assert sample["label"] == 1 and sample["segments"] == 4
        assert sample["present"]["a1c"] == 0
        assert sample["present"]["a1c_no_dka_rule"] == 4
        assert sample["present"]["any_diagnosis"] == 0 and sample["conditions"] == []

    def test_lookback_and_no_segments(self):
        from datetime import timedelta

        old = {A1C: [(datetime(2023, 7, 10), {"a1cvalue": "7.0"})]}
        patient = _real_patient("A3", glooko=self._glooko(), **old)
        # 180 days from Jul 10 is Jan 6: too old for every segment end (from Jan 8).
        assert self._audit(patient)[0]["present"]["a1c"] == 0
        longer = self._audit(patient, a1c_lookback=timedelta(days=183))
        assert longer[0]["present"]["a1c"] == 1  # Jan 8 only
        assert self._audit(_real_patient("A4", **old)) == []

    def test_summary(self):
        from pyhealth.tasks.dka_osf_features import SEGMENT_FEATURES, summarize_feature_audit

        def sample(label, segments, a1c, conditions=()):
            return {"label": label, "segments": segments, "conditions": list(conditions),
                    "present": {**dict.fromkeys(SEGMENT_FEATURES, 0), "a1c": a1c}}

        stats = summarize_feature_audit([
            sample(1, 4, 2, ["hypertension"]), sample(1, 8, 0), sample(0, 2, 2)])
        assert stats["patients"] == {0: 1, 1: 2} and stats["segments"] == {0: 2, 1: 12}
        assert stats["features"]["a1c"] == {0: (1, 1.0), 1: (1, 0.25)}  # patients weigh equally
        assert stats["conditions"]["hypertension"] == {0: 0, 1: 1}


class TestMultimodalTask:
    """Glucose, insulin and EHR inputs per segment, on invented patients."""

    def _task(self, **kw):
        from datetime import timedelta

        from pyhealth.tasks import DKAMultimodalClassificationOSF

        week = timedelta(days=7)
        return DKAMultimodalClassificationOSF(**{"window": week, "exclude": week, **kw})

    def test_amounts_take_the_largest_source_and_spread_basal(self):
        from pyhealth.tasks.dka_osf_features import hourly_amounts

        t = datetime(2024, 1, 1, 8)
        patient = _real_patient(
            "M1",
            dexcom=[(t, {"event_kind": "Insulin", "insulin_u": "4"}),
                    (t, {"event_kind": "EGV", "glucose_mg_dl": "100"})],
            glooko_bolus=[(t, {"insulin_delivered_u": "4", "carbs_input_g": "30"})],
            glooko_basal=[(t, {"insulin_delivered_u": "", "rate": "1.5",
                               "duration_minutes": "120"})],
            glooko_carbs=[(t, {"carbs_g": "30"})])
        # Dexcom repeats the 4 u bolus; Glooko's hour is 4 + half of the 3 u basal.
        assert hourly_amounts(patient, "insulin") == {
            t: 5.5, datetime(2024, 1, 1, 9): 1.5}
        assert hourly_amounts(patient, "carbs") == {t: 30.0}

    def test_values_as_of_each_segment(self):
        glooko = [(t, {"cgm_glucose_value_mg_dl": str(v)})
                  for t, v in _hourly(datetime(2024, 1, 1), 14)]
        patient = _real_patient(
            "M2", glooko=glooko,
            dx=[(datetime(2024, 1, 10), {"current_icd10_list": "E10.9", "bmi_calc": "24",
                                         "gender": "Female", "birth_date": "1994-01-01"})],
            **{A1C: [(datetime(2024, 1, 2), {"a1cvalue": "9.0"}),
                     (datetime(2024, 1, 9), {"a1cvalue": "7.5"})],
               "glooko_bolus": [(datetime(2024, 1, 1, 12), {"insulin_delivered_u": "5"})]})
        first, second = self._task()(patient)
        assert first["labs"]["values"][0][0] == 9.0 and np.isnan(first["labs"]["values"][0][1])
        assert second["labs"]["values"] == [[7.5, 24.0]]
        assert first["conditions"] == []
        assert second["conditions"] == ["type 1 diabetes", "any diagnosis"]
        age, female = second["basics"]["values"][0]
        assert 30 < age < 30.1 and female == 1.0
        insulin, carbs = first["treatment"]["values"].T
        assert insulin[12] == pytest.approx(np.log(6)) and insulin[:12].sum() == 0
        assert np.isnan(insulin[24:]).all()  # nothing logged after day 1: unknown, not 0
        assert np.isnan(carbs).all()

    def test_fields_and_weight(self):
        task = self._task(fields=["labs"], view="tabular")
        assert list(task.input_schema) == ["glucose", "labs"]
        assert task.output_schema == {"label": ("binary", {"pos_weight": "balanced"})}
        with pytest.raises(ValueError, match="Unknown fields"):
            self._task(fields=["zip"])


def test_cgm_frame_matches_cgm_readings():
    from datetime import timedelta

    from pyhealth.tasks.dka_osf import cgm_frame, cgm_readings

    t = datetime(2024, 1, 1, 8, 0, 30)
    patient = _real_patient(
        "C1",
        dexcom=[(t, {"event_kind": "EGV", "glucose_mg_dl": "High"}),
                (t, {"event_kind": "Insulin", "glucose_mg_dl": "90"}),
                (t + timedelta(minutes=5), {"event_kind": "EGV", "glucose_mg_dl": "120"})],
        glooko=[(t.replace(second=0), {"cgm_glucose_value_mg_dl": "400"}),
                (t + timedelta(minutes=10), {"cgm_glucose_value_mg_dl": "Low"})])
    frame = cgm_frame(patient)
    assert list(zip(frame["timestamp"].to_list(), frame["value"].to_list())) == cgm_readings(patient)
    assert cgm_frame(_real_patient("C2")).height == 0
