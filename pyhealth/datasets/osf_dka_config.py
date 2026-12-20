"""Builds everything :class:`~pyhealth.datasets.OSFDKADataset` loads, on the cluster.

:func:`prepare_osf_dka` runs three steps, each only when its inputs changed:

1. :func:`~pyhealth.datasets.osf_dka_glucose.build_patient_map` links the
   Dexcom and Glooko exports to MRNs by name.
2. :func:`~pyhealth.datasets.osf_dka_glucose.prepare_osf_glucose` flattens
   them into MRN-keyed CSVs.
3. :func:`write_osf_config` writes the dataset's YAML config from the real
   CSV headers. It picks each table's event time, works out which date
   formats that column uses, adds per-panel views of the wide labs table,
   and adds the glucose tables.

The config holds column names and date formats only. :class:`OSFDKADataset`
then loads every table through :class:`~pyhealth.datasets.BaseDataset`,
joined on ``pat_mrn_id`` into one timeline per patient.
"""

import hashlib
import json
import logging
import os
import re
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd
import yaml

from .osf_dka_glucose import (
    DEXCOM_COLUMNS,
    DEXCOM_EVENTS,
    DEXCOM_TIME_FORMAT,
    GLOOKO_TIME_FORMAT,
    GLUCOSE_DIR,
    PATIENT_MAP,
    _time_column,
    build_patient_map,
    name_shape,
    prepare_osf_glucose,
)

logger = logging.getLogger(__name__)

GENERATED_CONFIG = "osf_dka_generated.yaml"
PATIENT_ID = "pat_mrn_id"
# Every OSF event time is rewritten in this format before BaseDataset parses it.
STANDARD_TIME_FORMAT = "%Y-%m-%d %H:%M:%S"

# Event time of each OSF table. Tables not listed have no event time; their
# rows are still loaded, as untimed events.
EVENT_TIMES: Dict[str, str] = {
    "ritm0187468_json3a_dx_hx_revised": "first_dx_date",
    "ritm0187468_json4a_social_hx_revised": "contact_date",
    "ritm0187468_json7_basepop_with_race_eth": "contact_date",
}

# The labs table holds pH, A1C and C-peptide side by side, each with its own
# result time. Each panel also gets its own table, timed by that result, with
# repeated rows removed. ``ritm0187468_json6_labs`` itself stays as it is.
LABS_TABLE = "ritm0187468_json6_labs"
LAB_PANELS: Dict[str, str] = {"ph": "phresultdt", "a1c": "a1cresultdt", "cpep": "cpepresultdt"}

# Not loaded by default: identifies people and isn't needed for modeling.
IDENTIFIER_COLUMNS: Tuple[str, ...] = ("pat_name",)

# Formats tried for OSF dates, in order. Month-first, as in US exports.
TIME_FORMATS: Tuple[str, ...] = (
    "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M",
    "%Y-%m-%d", "%m/%d/%Y %H:%M:%S", "%m/%d/%Y %I:%M:%S %p", "%m/%d/%Y %I:%M %p",
    "%m/%d/%Y %H:%M", "%m/%d/%Y", "%m/%d/%y %H:%M", "%m/%d/%y", "%d-%b-%Y %H:%M:%S",
    "%d-%b-%Y", "%d-%b-%y", "%Y%m%d",
)

# Bump when the config layout changes, so existing configs are rewritten.
_GENERATOR_VERSION = "1"


def is_date_column(name: str) -> bool:
    """Whether a column name looks like a date or time."""
    name = name.lower()
    return "date" in name or bool(re.search(r"(dt|dtts|time)$", name))


def parse_times(values: pd.Series, formats: Sequence[str]) -> Tuple[pd.Series, pd.Series]:
    """Parses each value with the first of ``formats`` that fits.

    Returns:
        The parsed times (NaT where none fits) and the index into
        ``formats`` used for each value (-1 where none fits).
    """
    text = values.astype("string").str.strip()
    unique = pd.Series(text.dropna().unique(), dtype="string")
    unique = unique[unique != ""]
    parsed = pd.Series(pd.NaT, index=unique.index, dtype="datetime64[ns]")
    used = pd.Series(-1, index=unique.index)
    for i, fmt in enumerate(formats):
        todo = parsed.isna()
        if not todo.any():
            break
        attempt = pd.to_datetime(unique[todo], format=fmt, errors="coerce")
        hit = attempt.notna()
        parsed[attempt.index[hit]] = attempt[hit]
        used[attempt.index[hit]] = i
    lookup_time = dict(zip(unique, parsed))
    lookup_used = dict(zip(unique, used))
    return (
        pd.to_datetime(text.map(lookup_time)),
        text.map(lookup_used).fillna(-1).astype(int),
    )


def to_standard_times(values: pd.Series, formats: Sequence[str]) -> pd.Series:
    """Rewrites times as ``STANDARD_TIME_FORMAT``; unparseable ones become NA."""
    parsed, _ = parse_times(values, formats)
    out = parsed.dt.strftime(STANDARD_TIME_FORMAT).astype("string")
    return out.where(parsed.notna(), pd.NA)


def time_format_report(values: pd.Series) -> Dict[str, object]:
    """Which of :data:`TIME_FORMATS` a column uses, as counts only.

    Returns:
        ``non_blank``, ``unparsed``, ``formats`` (format -> rows, most used
        first) and ``unparsed_shapes`` (the commonest shapes of values no
        format fits, digits shown as 9 and letters as a).
    """
    text = values.astype("string").str.strip()
    text = text[text.notna() & (text != "")]
    _, used = parse_times(text, TIME_FORMATS)
    counts = Counter(used)
    return {
        "non_blank": int(len(text)),
        "unparsed": int(counts.pop(-1, 0)),
        "formats": {TIME_FORMATS[i]: int(n) for i, n in counts.most_common()},
        "unparsed_shapes": Counter(name_shape(v) for v in text[used == -1]).most_common(3),
    }


def _header(path: Path) -> List[str]:
    return [c.strip().lower() for c in pd.read_csv(path, nrows=0, encoding_errors="replace").columns]


def _date_columns(path: Path, header: List[str]) -> pd.DataFrame:
    """The table's date-like columns, read as text, with lower-case names."""
    raw = pd.read_csv(path, nrows=0, encoding_errors="replace").columns
    wanted = [c for c in raw if is_date_column(c.strip().lower())]
    if not wanted:
        return pd.DataFrame()
    frame = pd.read_csv(path, usecols=wanted, dtype=str, keep_default_na=False,
                        encoding_errors="replace")
    return frame.rename(columns=lambda c: c.strip().lower())


def _relative(path: Path, root: Path) -> str:
    return Path(os.path.relpath(path, root)).as_posix()


def _signature(event_times: Dict[str, str], keep_columns: Sequence[str]) -> str:
    payload = json.dumps([_GENERATOR_VERSION, sorted(event_times.items()), sorted(keep_columns)])
    return hashlib.sha1(payload.encode()).hexdigest()[:12]


def write_osf_config(
    root: str,
    derived_dir: Optional[str] = None,
    event_times: Optional[Dict[str, str]] = None,
    keep_columns: Sequence[str] = (),
) -> Dict[str, object]:
    """Writes the OSF DKA YAML config from the CSV files as they are.

    One table per ``*.csv`` directly in ``root``, named after the file in
    lower case, keyed by ``pat_mrn_id``, with every column as an attribute
    except :data:`IDENTIFIER_COLUMNS`. Each table's event time comes from
    :data:`EVENT_TIMES` (or ``event_times``); its date formats are found
    from the data and stored under ``source_time_formats``, which
    :class:`OSFDKADataset` uses to rewrite the times in one format before
    loading. Also adds a table per lab panel (:data:`LAB_PANELS`) and, if
    :func:`prepare_osf_glucose` has run, ``dexcom_events`` and each
    ``glooko_<kind>``.

    Args:
        root: Directory of the OSF CSV tables.
        derived_dir: Directory of the prepared glucose files; the config is
            written here too. Defaults to ``<root>/glucose``.
        event_times: Event time column per table, overriding
            :data:`EVENT_TIMES`. Use ``None`` as the column for no event time.
        keep_columns: Identifier columns to load anyway, e.g. ``["pat_name"]``.

    Returns:
        ``config`` (the path), and per table its event time and a
        :func:`time_format_report` for every date-like column. Counts and
        formats only.
    """
    root_path = Path(root)
    if not root_path.is_dir():  # don't create folders under a mistyped root
        raise FileNotFoundError(f"OSF root is not a directory: {root}")
    derived = Path(derived_dir) if derived_dir else root_path / GLUCOSE_DIR
    derived.mkdir(parents=True, exist_ok=True)
    times = {**EVENT_TIMES, **(event_times or {})}
    drop = set(IDENTIFIER_COLUMNS) - {c.lower() for c in keep_columns}
    tables: Dict[str, dict] = {}
    report: Dict[str, object] = {"tables": {}}

    def add(name: str, file_path: str, columns: List[str], time_col: Optional[str],
            formats: Optional[List[str]] = None, fixed_format: Optional[str] = None) -> None:
        entry = {
            "file_path": file_path,
            "patient_id": PATIENT_ID,
            "timestamp": time_col,
            "timestamp_format": fixed_format or (STANDARD_TIME_FORMAT if time_col else None),
            # Glucose times are already standard and needn't be repeated.
            "attributes": [c for c in columns if c != PATIENT_ID and c not in drop
                           and not (fixed_format and c == time_col)],
        }
        if formats is not None:
            entry["source_time_formats"] = formats
        tables[name] = entry

    for path in sorted(p for p in root_path.glob("*.csv") if p.is_file()):
        name = path.stem.lower()
        header = _header(path)
        if PATIENT_ID not in header:
            report["tables"][name] = {"skipped": f"no {PATIENT_ID} column"}
            continue
        dates = _date_columns(path, header)
        columns_report = {c: time_format_report(dates[c]) for c in dates.columns}
        time_col = times.get(name)
        if time_col not in header:
            time_col = None
        formats = list(columns_report[time_col]["formats"]) if time_col else None
        add(name, path.name, header, time_col, formats)
        report["tables"][name] = {"event_time": time_col, "date_columns": columns_report}

        if name == LABS_TABLE:
            for panel, panel_time in LAB_PANELS.items():
                panel_cols = [c for c in header if c.startswith(panel)]
                if panel_time not in panel_cols or f"{panel}value" not in panel_cols:
                    continue
                add(f"{name}_{panel}", path.name, [PATIENT_ID, *panel_cols], panel_time,
                    list(columns_report[panel_time]["formats"]))
                tables[f"{name}_{panel}"]["value_column"] = f"{panel}value"
                report["tables"][f"{name}_{panel}"] = {"event_time": panel_time}

    if (derived / DEXCOM_EVENTS).exists():
        add("dexcom_events", _relative(derived / DEXCOM_EVENTS, root_path),
            list(DEXCOM_COLUMNS.values()), "event_time", fixed_format=DEXCOM_TIME_FORMAT)
        report["tables"]["dexcom_events"] = {"event_time": "event_time"}
    for path in sorted(derived.glob("glooko_*.csv")):
        header = _header(path)
        data = [c for c in header if c not in (PATIENT_ID, "interval_start", "interval_end")]
        time_col = _time_column(data)
        add(path.stem, _relative(path, root_path), header, time_col,
            fixed_format=GLOOKO_TIME_FORMAT if time_col else None)
        report["tables"][path.stem] = {"event_time": time_col}

    config = {
        "version": "1.0.0",
        "generator": _signature(times, keep_columns),
        "tables": tables,
    }
    out = derived / GENERATED_CONFIG
    out.write_text(
        "# Written by pyhealth.datasets.osf_dka_config.write_osf_config from the CSV\n"
        "# headers on the cluster. Column names and date formats only.\n"
        + yaml.safe_dump(config, sort_keys=False)
    )
    report["config"] = str(out)
    return report


def _mtime(paths: Iterable[Path]) -> float:
    return max((p.stat().st_mtime for p in paths if p.exists()), default=0.0)


def prepare_osf_dka(
    root: str,
    dexcom_dir: Optional[str] = None,
    glooko_root: Optional[str] = None,
    derived_dir: Optional[str] = None,
    rebuild: bool = False,
    event_times: Optional[Dict[str, str]] = None,
    keep_columns: Sequence[str] = (),
    workers: int = 1,
) -> Dict[str, object]:
    """Links, flattens and configures the OSF DKA data, redoing only stale steps.

    - The patient map is built when ``dexcom_dir`` or ``glooko_root`` is
      given and the map is missing, or ``rebuild`` is set.
    - The glucose tables are rebuilt when the map is newer than them.
    - The config is rewritten when it is missing, older than any OSF table or
      glucose table, or was written with other ``event_times`` or
      ``keep_columns``.

    Args:
        root: Directory of the OSF CSV tables.
        dexcom_dir: Directory of Dexcom exports.
        glooko_root: Directory holding the Glooko patient folders.
        derived_dir: Directory for the map, glucose tables and config.
            Defaults to ``<root>/glucose``. Keep it in protected storage.
        rebuild: Redo every step.
        event_times: See :func:`write_osf_config`.
        keep_columns: See :func:`write_osf_config`.
        workers: Processes reading the glucose files in parallel.

    Returns:
        ``config`` (the path) and, for each step that ran, its counts under
        ``map``, ``glucose`` and ``tables``. Counts, formats and column names
        only.
    """
    root_path = Path(root)
    if not root_path.is_dir():  # don't create folders under a mistyped root
        raise FileNotFoundError(f"OSF root is not a directory: {root}")
    derived = Path(derived_dir) if derived_dir else root_path / GLUCOSE_DIR
    derived.mkdir(parents=True, exist_ok=True)
    result: Dict[str, object] = {}

    map_path = derived / PATIENT_MAP
    if (dexcom_dir or glooko_root) and (rebuild or not map_path.exists()):
        logger.info("Linking glucose exports to MRNs")
        result["map"] = build_patient_map(
            str(root_path), dexcom_dir, glooko_root, str(derived), workers=workers
        )

    glucose = [derived / DEXCOM_EVENTS, *derived.glob("glooko_*.csv")]
    if map_path.exists() and (
        rebuild or "map" in result or not (derived / DEXCOM_EVENTS).exists()
        or map_path.stat().st_mtime > _mtime(glucose)
    ):
        logger.info("Flattening glucose exports")
        result["glucose"] = prepare_osf_glucose(str(derived), workers=workers)
        glucose = [derived / DEXCOM_EVENTS, *derived.glob("glooko_*.csv")]

    config_path = derived / GENERATED_CONFIG
    times = {**EVENT_TIMES, **(event_times or {})}
    current = None
    if config_path.exists():
        current = (yaml.safe_load(config_path.read_text()) or {}).get("generator")
    inputs = [*root_path.glob("*.csv"), *glucose]
    if (rebuild or "glucose" in result or current != _signature(times, keep_columns)
            or config_path.stat().st_mtime < _mtime(inputs)):
        logger.info("Writing the OSF DKA config")
        report = write_osf_config(str(root_path), str(derived), event_times, keep_columns)
        result["tables"] = report["tables"]
    result["config"] = str(config_path)
    return result
