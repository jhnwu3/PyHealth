"""Tests for the OSF name search, on invented data only."""

import csv
from pathlib import Path

import pytest

from pyhealth.datasets.osf_dka_glucose import build_patient_map
from pyhealth.datasets.osf_dka_name_search import NameSearch, audit_review, query_tokens


def _write_csv(path: Path, header: list, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def _dexcom(path: Path, dob: str) -> None:
    _write_csv(path, ["Index", "Timestamp (YYYY-MM-DDThh:mm:ss)", "Event Type", "Patient Info"],
               [[1, "", "DateOfBirth", dob], [2, "2024-01-01T00:00:00", "EGV", ""]])


@pytest.fixture(scope="module")
def cluster(tmp_path_factory):
    base = tmp_path_factory.mktemp("cluster")
    osf = base / "osf"
    _write_csv(osf / "RITM0187468_json7_BasePop_With_Race_Eth.csv",
               ["PAT_MRN_ID", "PAT_NAME", "BIRTH_DATE", "DXCD"],
               [["M1", "DOE,JANE A", "1990-01-31", "E10.10"],
                ["M2", "ROE,ANN", "1980-02-02", "E10.9"]])
    # A nested file the configured tables don't include, with an extra person.
    _write_csv(osf / "extra" / "chart.csv", ["PAT_MRN_ID", "PATIENT_NAME", "NOTE"],
               [["M9", "NOBODY,KNOWN", "seen by provider"]])
    _write_csv(osf / "labs.csv", ["PAT_MRN_ID", "RESULT"], [["M1", "Ann Roe called"]])
    _write_csv(osf / "glucose" / "dexcom_events.csv", ["PAT_NAME"], [["SHOULD,SKIP"]])

    dexcom = base / "dexcom"
    _dexcom(dexcom / "Clarity_Export_1_Doe_Jane_2024-01-01_1.csv", "1990-01-31")
    _dexcom(dexcom / "Clarity_Export_2_Nobody_Known_2024-01-01_1.csv", "1970-01-01")
    _dexcom(dexcom / "Clarity_Export_3_Ghost_Person_2024-01-01_1.csv", "1960-01-01")
    _dexcom(dexcom / "Clarity_Export_4_Smith_Ann_2024-01-01_1.csv", "1980-02-02")  # married name

    glooko = base / "glooko"
    (glooko / "'Jane Doe'" / "01.01.2024-03.31.2024").mkdir(parents=True)
    (glooko / "'Zed Unknown'" / "01.01.2024-03.31.2024").mkdir(parents=True)

    build_patient_map(str(osf), str(dexcom), str(glooko))
    return NameSearch(str(osf), str(dexcom), str(glooko))


def test_query_tokens():
    assert query_tokens("doe, Jane") == ["DOE", "JANE"]
    assert query_tokens("  ") == []


def test_index_skips_outputs(cluster):
    names = {name for name, _, _ in cluster.people}
    assert names == {"DOE,JANE A", "ROE,ANN", "NOBODY,KNOWN"}
    assert len(cluster.osf_files) == 3


def test_search_any_order(cluster):
    found = cluster.search("jane doe")
    assert [r[:3] for r in found["osf"]] == [("DOE,JANE A", "M1", "1990-01-31")]
    assert found["dexcom"][0][1:] == ("1990-01-31", "linked to M1")
    assert found["glooko"][0][0] == "'Jane Doe'"
    assert found["glooko"][0][-1] == "linked to M1"
    assert cluster.search("")["osf"] == []


def test_search_shows_unlinked(cluster):
    found = cluster.search("nobody")
    assert found["osf"][0][3] == ["extra/chart.csv:PATIENT_NAME"]
    assert found["dexcom"][0][2] == "not linked: unmatched"


def test_raw_search(cluster):
    total, lines = cluster.raw_search("ann roe")
    assert total == 2  # the basepop row and the lab note
    assert {where for where, _, _ in lines} == {
        "RITM0187468_json7_BasePop_With_Race_Eth.csv", "labs.csv"
    }


def test_audit(cluster):
    report = audit_review(cluster)
    assert report["osf_files"] == 3
    assert report["osf_files_with_name_columns"] == 2
    assert report["dexcom_unmatched__full_name_in_osf"] == 1  # Nobody Known, other file
    assert report["dexcom_unmatched__not_in_osf"] == 1  # Ghost Person
    assert report["dexcom_unmatched__first_name_and_birth_date_in_osf"] == 1  # Ann Smith
    assert report["glooko_unmatched__not_in_osf"] == 1
    assert not any(isinstance(v, str) for v in report.values())
