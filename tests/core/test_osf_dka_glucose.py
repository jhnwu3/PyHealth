"""Tests for linking and flattening OSF glucose exports, on invented data only."""

import csv
from pathlib import Path

import pandas as pd
import pytest

from pyhealth.datasets import OSFDKADataset
from pyhealth.datasets.osf_dka_glucose import (
    build_patient_map,
    dexcom_name_keys,
    glooko_columns,
    glooko_name_keys,
    osf_name_keys,
    prepare_osf_glucose,
)

DEXCOM_HEADER = [
    "Index", "Timestamp (YYYY-MM-DDThh:mm:ss)", "Event Type", "Event Subtype",
    "Patient Info", "Device Info", "Source Device ID", "Glucose Value (mg/dL)",
    "Insulin Value (u)", "Carb Value (grams)", "Duration (hh:mm:ss)",
    "Glucose Rate of Change (mg/dL/min)", "Transmitter Time (Long Integer)",
    "Transmitter ID",
]

# Invented people. LEE,SAM is two patients; birth date tells them apart.
OSF_PEOPLE = [
    ("DOE,JANE A", "M1", "1990-01-31 00:00:00"),
    ("SMITH JR,JOHN", "M2", "1985-05-05 00:00:00"),
    ("GARCIA LOPEZ,MARIA", "M3", "1970-07-07 00:00:00"),
    ("LEE,SAM", "M4", "2000-01-01 00:00:00"),
    ("LEE,SAM B", "M5", "2001-02-02 00:00:00"),
]


def _write_csv(path: Path, header: list, rows: list, title: str = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_ALL)
        if title is not None:
            writer.writerow([title])
        writer.writerow(header)
        writer.writerows(rows)


def _dexcom_row(index, time, kind, info="", glucose="", device="", transmitter=""):
    return [index, time, kind, "", info, "", device, glucose, "", "", "", "", "", transmitter]


@pytest.fixture(scope="module")
def layout(tmp_path_factory):
    base = tmp_path_factory.mktemp("cluster")
    osf = base / "osf"
    _write_csv(
        osf / "RITM0187468_json7_BasePop_With_Race_Eth.csv",
        ["PAT_MRN_ID", "PAT_NAME", "BIRTH_DATE", "DXCD"],
        [[mrn, name, dob, "Z00.00"] for name, mrn, dob in OSF_PEOPLE],
    )

    dexcom = base / "unscrubbed_dexom"
    jane_rows = [
        _dexcom_row(1, "", "FirstName", info="Jane"),
        _dexcom_row(2, "", "LastName", info="Doe"),
        _dexcom_row(3, "", "Device", device="DEV-1", transmitter="TX-1"),
        _dexcom_row(4, "2024-01-02T08:00:00", "EGV", glucose="120", device="DEV-1", transmitter="TX-1"),
        _dexcom_row(5, "2024-01-02T08:05:00", "EGV", glucose="Low", device="DEV-1"),
        _dexcom_row(6, "01/02/2024 08:10", "EGV", glucose="130"),  # bad format
    ]
    _write_csv(dexcom / "Clarity_Export_00001_Doe_Jane_2024_01_03_142204.csv", DEXCOM_HEADER,
               [*jane_rows[:2], _dexcom_row(9, "", "DateOfBirth", info="1/31/1990"), *jane_rows[2:]])
    # A later export for the same patient repeats one event and adds one.
    _write_csv(
        dexcom / "Clarity_Export_00002_Doe_Jane_2024_02_01_142204.csv",
        DEXCOM_HEADER,
        [jane_rows[3], _dexcom_row(2, "2024-01-30T09:00:00", "EGV", glucose="150")],
    )
    _write_csv(dexcom / "Clarity_Export_00003_Lee_Sam_2024_01_03_142204.csv", DEXCOM_HEADER,
               [_dexcom_row(1, "", "DateOfBirth", info="2001-02-02"),
                _dexcom_row(2, "2024-01-02T08:00:00", "EGV", glucose="99")])
    # Nickname: first name doesn't match, but last name and birth date do (M1).
    _write_csv(dexcom / "Clarity_Export_00005_Doe_Janie_2024-03-01_142204.csv", DEXCOM_HEADER,
               [_dexcom_row(1, "", "DateOfBirth", info="1990-01-31"),
                _dexcom_row(2, "2024-03-01T08:00:00", "EGV", glucose="160")])
    # Same name as M2, different birth date: a different person.
    _write_csv(dexcom / "Clarity_Export_00006_Smith_John_2024-03-01_142204.csv", DEXCOM_HEADER,
               [_dexcom_row(1, "", "DateOfBirth", info="1999-09-09"),
                _dexcom_row(2, "2024-03-01T08:00:00", "EGV", glucose="170")])
    _write_csv(dexcom / "Clarity_Export_00004_Nobody_Known_2024_01_03_142204.csv", DEXCOM_HEADER,
               [_dexcom_row(1, "2024-01-02T08:00:00", "EGV", glucose="99")])

    glooko = base
    smith = glooko / "'John Smith'" / "01.01.2024-03.31.2024"
    _write_csv(smith / "cgm_data.csv", ["Timestamp", "CGM Glucose Value (mg/dl)"],
               [["2024-01-01 00:00", "110"], ["2024-01-01 00:05", "115"],
                ["1/2/24 0:10", "120"], ["", "121"], ["garbage 12", "122"]],
               title="John Smith")
    _write_csv(smith / "Insulin data" / "bolus_data.csv", ["Timestamp", "Insulin Delivered (U)"],
               [["2024-01-01 07:00", "4"]], title="John Smith")
    (smith / "carbs_data.csv").write_text("John Smith\n")  # title only, no header

    maria = glooko / "'Maria Garcia Lopez'"
    _write_csv(maria / "01.01.2024-03.31.2024" / "cgm_data.csv",
               ["Timestamp", "CGM Glucose Value (mg/dl)", "Serial Number"],
               [["2024-03-30 00:00", "140", "SN1"]], title="Maria Garcia Lopez")
    # Overlapping interval repeats the same reading once.
    _write_csv(maria / "03.30.2024-06.30.2024" / "cgm_data.csv",
               ["Timestamp", "CGM Glucose Value (mg/dl)", "Serial Number"],
               [["2024-03-30 00:00", "140", "SN1"], ["2024-04-01 00:00", "150", "SN1"]],
               title="Maria Garcia Lopez")

    (glooko / "pyhealth_cache").mkdir()  # not a Glooko folder: no interval subfolder

    reference = base / "old_map.csv"
    _write_csv(reference, ["pat_name", "pat_mrn_id", "dexcom folder", "glooko folder"], [
        ["DOE,JANE A", "M1", "Clarity_Export_00001_Doe_Jane_2024_01_03_142204.csv", ""],
        ["SMITH JR,JOHN", "M2", "", "'John Smith'"],
        ["GARCIA LOPEZ,MARIA", "M3", "", "Maria Lopez"],  # differs
    ])
    return {"osf": osf, "dexcom": dexcom, "glooko": glooko, "reference": reference}


class TestNameKeys:
    def test_osf_name(self):
        assert osf_name_keys("DOE,JANE A") == {("DOE", "JANE")}
        assert osf_name_keys("SMITH JR,JOHN") == {("SMITHJR", "JOHN"), ("SMITH", "JOHN")}
        assert osf_name_keys("O'BRIEN-KELLY,ANN") == {("OBRIENKELLY", "ANN")}
        assert osf_name_keys("SMITH,MARY-ANN") == {("SMITH", "MARYANN"), ("SMITH", "MARY")}
        assert osf_name_keys("NO COMMA") == set()
        assert osf_name_keys(None) == set()

    def test_dexcom_file(self):
        keys = dexcom_name_keys("Clarity_Export_00001_Garcia_Lopez_Maria_2024_01_03_142204.csv")
        assert ("GARCIALOPEZ", "MARIA") in keys
        assert dexcom_name_keys("other.csv") == set()
        # Dashed dates, and a number between the name and the date.
        assert ("DOE", "JANE") in dexcom_name_keys(
            "Clarity_Export_00001_Doe_Jane_2024-01-03_142204.csv"
        )
        assert ("DOE", "JANE") in dexcom_name_keys(
            "Clarity_Export_00001_Doe_Jane_19900101_2024-01-03_142204.csv"
        )
        assert ("OBRIEN", "MARY") in dexcom_name_keys(
            "Clarity_Export_00001_O'Brien_Mary-Ann_2024-01-03_142204.csv"
        )

    def test_glooko_folder(self):
        assert ("SMITH", "JOHN") in glooko_name_keys("'John Smith'")
        assert ("GARCIALOPEZ", "MARIA") in glooko_name_keys("'Maria Garcia Lopez'")
        assert ("SMITH", "JOHN") in glooko_name_keys("\"John Q Smith Jr\"")
        assert ("SMITH", "MARY") in glooko_name_keys("Mary-Ann Smith")
        assert ("SMITH", "MARYANN") in glooko_name_keys("Mary-Ann Smith")

    def test_interval_folder_names(self):
        from pyhealth.datasets.osf_dka_glucose import _INTERVAL, _iso

        for name, start, end in [
            ("01.02.2024-03.04.2024", "2024-01-02", "2024-03-04"),
            ("1.02.2024-03.04.2024", "2024-01-02", "2024-03-04"),
            ("01.2.2024-03.04.2024", "2024-01-02", "2024-03-04"),
            ("01.02.2024.03.04.2024", "2024-01-02", "2024-03-04"),
        ]:
            m = _INTERVAL.match(name)
            assert m, name
            assert (_iso(*m.groups()[:3]), _iso(*m.groups()[3:])) == (start, end)

    def test_glooko_columns(self):
        assert glooko_columns(["Timestamp", "CGM Glucose Value (mg/dl)", "Value", "value"]) == [
            "glooko_timestamp", "cgm_glucose_value_mg_dl", "value", "value_2"
        ]


@pytest.fixture(scope="module")
def prepared(layout):
    out = layout["osf"] / "glucose"
    map_counts = build_patient_map(
        str(layout["osf"]), str(layout["dexcom"]), str(layout["glooko"]),
        reference_map=str(layout["reference"]),
    )
    prep_counts = prepare_osf_glucose(str(out))
    return out, map_counts, prep_counts


class TestPatientMap:
    def test_counts(self, prepared):
        _, counts, _ = prepared
        assert counts["osf_patients_with_names"] == 5
        assert counts["dexcom_files"] == 6
        assert counts["dexcom_files_with_dob"] == 4
        assert counts["dexcom_matched"] == 4
        assert counts["dexcom_matched_dob_agrees"] == 1
        assert counts["dexcom_matched_dob_unchecked"] == 1
        assert counts["dexcom_matched_by_dob"] == 1
        assert counts["dexcom_matched_by_last_name_and_dob"] == 1
        assert counts["dexcom_dob_mismatch"] == 1
        assert counts["dexcom_unmatched"] == 1
        assert "dexcom_ambiguous" not in counts
        assert counts["glooko_folders"] == 2
        assert counts["glooko_matched"] == 2
        assert counts["patients_with_dexcom"] == 2
        assert counts["patients_with_glooko"] == 2
        assert counts["patients_with_both"] == 0

    def test_reference_comparison(self, prepared):
        _, counts, _ = prepared
        assert counts["reference_dexcom_agree"] == 1
        assert counts["reference_glooko_agree"] == 1
        assert counts["reference_glooko_differ"] == 1
        assert counts["reference_glooko_new_only"] == 0

    def test_map_and_review_files(self, prepared):
        out, _, _ = prepared
        patient_map = pd.read_csv(out / "patient_map.csv", dtype=str, keep_default_na=False)
        assert list(patient_map.columns) == [
            "pat_mrn_id", "source", "path", "interval_start", "interval_end"
        ]
        maria = patient_map[patient_map["pat_mrn_id"] == "M3"]
        assert sorted(maria["interval_start"]) == ["2024-01-01", "2024-03-30"]
        review = pd.read_csv(out / "patient_map_review.csv")
        assert sorted(review["status"]) == ["dob_mismatch", "unmatched"]


class TestPrepare:
    def test_dexcom_events(self, prepared):
        out, _, counts = prepared
        events = pd.read_csv(out / "dexcom_events.csv", dtype=str, keep_default_na=False)
        assert list(events.columns) == [
            "pat_mrn_id", "event_time", "event_kind", "event_subtype", "glucose_mg_dl",
            "insulin_u", "carbs_g", "duration", "glucose_rate_mg_dl_min", "transmitter_time",
        ]
        assert set(events["pat_mrn_id"]) == {"M1", "M5"}
        assert sorted(events.loc[events["pat_mrn_id"] == "M1", "event_time"]) == [
            "2024-01-02T08:00:00", "2024-01-02T08:05:00", "2024-01-30T09:00:00",
            "2024-03-01T08:00:00",
        ]
        assert counts["dexcom_bad_timestamps"] == 1
        assert counts["dexcom_duplicate_rows"] == 1

    def test_glooko_tables(self, prepared):
        out, _, counts = prepared
        cgm = pd.read_csv(out / "glooko_cgm.csv", dtype=str, keep_default_na=False)
        assert list(cgm.columns) == [
            "pat_mrn_id", "glooko_timestamp", "cgm_glucose_value_mg_dl", "serial_number",
            "interval_start", "interval_end",
        ]
        assert counts["glooko_cgm_rows"] == 5  # 3 for M2, 2 for M3 after de-duplication
        assert counts["glooko_cgm_fallback_time"] == 1
        m2_times = sorted(cgm.loc[cgm["pat_mrn_id"] == "M2", "glooko_timestamp"])
        assert m2_times == ["2024-01-01 00:00", "2024-01-01 00:05", "2024-01-02 00:10"]
        assert counts["glooko_cgm_time_column"] == "glooko_timestamp"
        assert counts["glooko_cgm_bad_time"] == 1
        assert counts["glooko_cgm_missing_time"] == 1
        assert counts["glooko_duplicate_rows"] == 1
        assert counts["glooko_bolus_rows"] == 1
        assert counts["glooko_files_empty"] == 1
        assert set(cgm.loc[cgm["pat_mrn_id"] == "M2", "serial_number"]) == {""}

    def test_no_names_or_device_ids_in_outputs(self, prepared):
        out, _, _ = prepared
        for name in ("dexcom_events.csv", "glooko_cgm.csv", "glooko_bolus.csv"):
            text = (out / name).read_text()
            for word in ("Jane", "Doe", "John", "Smith", "Maria", "DEV-1", "TX-1", "1990"):
                assert word not in text, (name, word)

    def test_dataset_loads_dexcom_events(self, prepared, layout, tmp_path):
        dataset = OSFDKADataset(
            root=str(layout["osf"]),
            tables=["dexcom_events"],
            cache_dir=tmp_path,
        )
        events = dataset.get_patient("M1").get_events(event_type="dexcom_events")
        assert [e.glucose_mg_dl for e in events] == ["120", "Low", "150", "160"]

    def test_generated_config_loads_glooko(self, prepared, layout, tmp_path):
        import yaml

        out, _, counts = prepared
        dataset = OSFDKADataset(
            root=str(layout["osf"]), tables=["glooko_cgm", "glooko_bolus"], cache_dir=tmp_path
        )
        config = yaml.safe_load((out / "osf_dka_generated.yaml").read_text())
        cgm = config["tables"]["glooko_cgm"]
        assert cgm["file_path"] == "glucose/glooko_cgm.csv"
        assert cgm["timestamp"] == "glooko_timestamp"
        assert cgm["timestamp_format"] == "%Y-%m-%d %H:%M"
        assert cgm["attributes"] == [
            "cgm_glucose_value_mg_dl", "serial_number", "interval_start", "interval_end"
        ]
        assert "glooko_bolus" in config["tables"]
        events = dataset.get_patient("M3").get_events(event_type="glooko_cgm")
        assert [e.cgm_glucose_value_mg_dl for e in events] == ["140", "150"]
        assert events[0].timestamp.isoformat() == "2024-03-30T00:00:00"

    def test_dataset_builds_everything(self, layout, tmp_path):
        """One constructor call links, flattens, configures and loads."""
        derived = tmp_path / "derived"
        dataset = OSFDKADataset(
            root=str(layout["osf"]),
            dexcom_dir=str(layout["dexcom"]),
            glooko_root=str(layout["glooko"]),
            derived_dir=str(derived),
            tables=["ritm0187468_json7_basepop_with_race_eth", "dexcom_events", "glooko_cgm"],
            cache_dir=tmp_path / "cache",
        )
        for name in ("patient_map.csv", "dexcom_events.csv", "glooko_cgm.csv",
                     "osf_dka_generated.yaml"):
            assert (derived / name).exists(), name
        assert dataset.preparation["map"]["dexcom_matched"] == 4
        assert dataset.preparation["glucose"]["glooko_cgm_rows"] > 0
        # A second call finds everything up to date and prepares nothing.
        again = OSFDKADataset(
            root=str(layout["osf"]), dexcom_dir=str(layout["dexcom"]),
            glooko_root=str(layout["glooko"]), derived_dir=str(derived),
            tables=["dexcom_events"], cache_dir=tmp_path / "cache",
        )
        assert set(again.preparation) == {"config"}
        patient = dataset.get_patient("M1")
        assert len(patient.get_events(event_type="dexcom_events")) == 4
        assert patient.get_events(event_type="ritm0187468_json7_basepop_with_race_eth")
        assert len(dataset.get_patient("M3").get_events(event_type="glooko_cgm")) == 2


class TestDiagnose:
    def test_shapes_and_counts_without_names(self, layout):
        from pyhealth.datasets.osf_dka_glucose import diagnose_sources, name_shape

        assert name_shape("Clarity_Export_00001_Doe_Jane_2024_01_03_142204.csv") == (
            "a_a_99999_a_a_9999_99_99_999999.a"
        )
        assert name_shape("'John Smith'") == "'a a'"
        report = diagnose_sources(str(layout["osf"]), str(layout["dexcom"]), str(layout["glooko"]))
        assert report["dexcom_csv_files"] == 6
        assert report["dexcom_names_parsed"] == 6
        assert report["dexcom_one_mrn"] == 3
        assert report["dexcom_several_mrns"] == 1
        assert report["dexcom_last_name_found"] == 5
        assert report["glooko_folders_with_interval_subfolder"] == 2
        assert ("99.99.9999-99.99.9999", 3) in report["glooko_subfolder_shapes"]
        text = repr(report)
        for word in ("Jane", "Doe", "John", "Smith", "Maria", "Lee"):
            assert word not in text


class TestCheckGlookoTimes:
    def test_counts_and_shapes_without_values(self, layout):
        from pyhealth.datasets.osf_dka_glucose import check_glooko_times

        report = check_glooko_times(str(layout["glooko"]))
        assert sorted(report) == ["bolus", "carbs", "cgm"]
        cgm = report["cgm"]
        assert cgm["files"] == 3
        assert cgm["chosen_column"] == "glooko_timestamp"
        stats = cgm["columns"]["glooko_timestamp"]
        assert (stats["parsed"], stats["blank"], stats["bad"]) == (6, 1, 1)
        assert stats["parsed_fallback"] == 1
        assert stats["files_with_bad"] == 1
        assert stats["bad_shapes"] == [("a 99", 1)]
        assert report["carbs"]["files_empty"] == 1
        assert "garbage" not in repr(report)


@pytest.fixture(scope="module")
def middle_linked(tmp_path_factory):
    base = tmp_path_factory.mktemp("middle")
    osf = base / "osf"
    _write_csv(osf / "RITM0187468_json7_BasePop_With_Race_Eth.csv",
               ["PAT_MRN_ID", "PAT_NAME", "BIRTH_DATE"], [
                   ["A1", "DOE,JANE MARIE", "1990-01-01"],
                   ["A2", "DOE,JANE ANN", "1991-01-01"],  # same first and last name
                   ["A3", "PARK,LEE", "1980-01-01"],
                   ["A4", "GARCIA LOPEZ,MARIA", "1970-01-01"],
                   ["A5", "ROE,ANN BETH", "1960-01-01"],
               ])
    dexcom = base / "dexcom"

    def export(name, dob=None):
        rows = [_dexcom_row(1, "2024-01-01T00:00:00", "EGV", glucose="100")]
        if dob:
            rows.insert(0, _dexcom_row(0, "", "DateOfBirth", info=dob))
        _write_csv(dexcom / f"Clarity_Export_1_{name}_2024-01-01_1.csv", DEXCOM_HEADER, rows)

    export("Doe_Jane_Marie")  # no birth date: middle name picks A1
    export("Jane_Ann_Doe", "1991-01-01")  # first-middle-last order: A2
    export("Doe_Jane_Beth")  # middle name fits neither
    export("Park_Lee_Q", "1980-01-01")  # middle name on one side only

    glooko = base / "glooko"
    for folder in ["'Jane Doe Marie'", "'Jane M Doe'", "'Maria Garcia'",
                   "'Ann Zoe Roe'", "'Jane Q Doe'"]:
        (glooko / folder / "01.01.2024-03.31.2024").mkdir(parents=True)
    counts = build_patient_map(str(osf), str(dexcom), str(glooko))
    out = osf / "glucose"
    return (counts, pd.read_csv(out / "patient_map.csv", dtype=str),
            pd.read_csv(out / "patient_map_review.csv", dtype=str, keep_default_na=False))


class TestMiddleNames:
    """Middle names as a second check, on invented names."""

    def test_middle_name_check(self):
        from pyhealth.datasets.osf_dka_glucose import OSFName, middle_name_check

        jane = OSFName("DOE,JANE MARIE")
        assert middle_name_check(["DOE", "JANE", "MARIE"], jane) == "agrees"
        assert middle_name_check(["JANE", "M", "DOE"], jane) == "agrees"
        assert middle_name_check(["JANE", "DOE"], jane) == "not_given"
        assert middle_name_check(["JANE", "ANN", "DOE"], jane) == "differs"
        assert middle_name_check(["JANE", "ROE"], jane) == "not_compared"
        assert middle_name_check(["LEE", "Q", "PARK"], OSFName("PARK,LEE")) == "one_sided"
        assert middle_name_check(["MARIA", "GARCIA"], OSFName("GARCIA LOPEZ,MARIA")) == "not_given"
        assert middle_name_check(["MARYJANE", "DOE"], OSFName("DOE,MARY JANE")) == "not_given"

    def test_dexcom(self, middle_linked):
        counts, pmap, review = middle_linked
        assert counts["dexcom_matched_by_middle_name"] == 1
        assert counts["dexcom_matched_by_name_words"] == 1
        assert counts["dexcom_matched_dob_agrees"] == 1
        assert counts["dexcom_ambiguous"] == 1
        assert counts["dexcom_matched"] == 3
        assert sorted(pmap.loc[pmap["source"] == "dexcom", "pat_mrn_id"]) == ["A1", "A2", "A3"]
        assert counts["dexcom_middle_name_one_sided"] == 1

    def test_glooko(self, middle_linked):
        counts, pmap, review = middle_linked
        glooko = dict(zip(pmap.loc[pmap["source"] == "glooko", "path"].map(
            lambda p: Path(p).parent.name), pmap.loc[pmap["source"] == "glooko", "pat_mrn_id"]))
        assert glooko == {"'Jane Doe Marie'": "A1", "'Jane M Doe'": "A1",
                          "'Maria Garcia'": "A4", "'Ann Zoe Roe'": "A5"}
        assert counts["glooko_matched_by_name_words"] == 2
        assert counts["glooko_matched_by_middle_name"] == 1
        assert counts["glooko_matched"] == 4
        assert counts["glooko_ambiguous"] == 1
        assert counts["glooko_middle_name_differs"] == 1

    def test_review_flags_differing_middle_names(self, middle_linked):
        _, _, review = middle_linked
        flagged = review[review["status"] == "linked_middle_name_differs"]
        assert list(flagged["pat_mrn_id"]) == ["A5"]
        assert set(review.loc[review["status"] == "ambiguous", "pat_mrn_id"]) == {""}


def test_parallel_prepare_matches_serial(layout, tmp_path):
    """Several worker processes write exactly what one process writes."""
    outputs = {}
    for workers in (1, 3):
        out = tmp_path / f"w{workers}"
        map_counts = build_patient_map(
            str(layout["osf"]), str(layout["dexcom"]), str(layout["glooko"]), str(out),
            workers=workers,
        )
        prep_counts = prepare_osf_glucose(str(out), workers=workers)
        files = {p.name: p.read_bytes() for p in sorted(out.glob("*.csv"))
                 if p.name not in ("patient_map.csv", "patient_map_review.csv", "prepare_review.csv")}
        outputs[workers] = (map_counts, prep_counts, files)
    assert outputs[1] == outputs[3]
    assert "glooko_cgm.csv" in outputs[1][2] and "dexcom_events.csv" in outputs[1][2]
