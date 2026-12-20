"""Links OSF Dexcom and Glooko glucose exports to patients and flattens them.

The glucose exports have no MRN; they are identified only by patient name, in
file and folder names. Two steps, both run on NCSA Nightingale:

1. :func:`build_patient_map` matches those names against ``pat_name`` in the
   OSF tables and writes ``patient_map.csv``: one row per Dexcom file or Glooko
   interval folder, keyed by ``pat_mrn_id``.
2. :func:`prepare_osf_glucose` reads every mapped file and writes one long,
   MRN-keyed CSV per kind of data, which :class:`OSFDKADataset` loads.

Both functions return only counts, and never log names or paths, because
names appear in the paths. Unmatched names and unreadable files are listed in
review CSVs next to the outputs, for checking on the cluster.
"""

import csv
import os
import re
from datetime import date, datetime
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

import pandas as pd
import yaml

DEFAULT_CONFIG = Path(__file__).parent / "configs" / "osf_dka.yaml"
GLUCOSE_DIR = "glucose"
PATIENT_MAP = "patient_map.csv"
MAP_REVIEW = "patient_map_review.csv"
PREPARE_REVIEW = "prepare_review.csv"
DEXCOM_EVENTS = "dexcom_events.csv"

DEXCOM_TIME_FORMAT = "%Y-%m-%dT%H:%M:%S"
GLOOKO_TIME_FORMAT = "%Y-%m-%d %H:%M"
# Also accepted, then rewritten as GLOOKO_TIME_FORMAT. One bg export on the
# cluster used US month/day/two-digit-year times.
GLOOKO_FALLBACK_FORMATS = ("%m/%d/%y %H:%M", "%m/%d/%Y %H:%M")

# Formats tried for birth dates, in OSF tables and Dexcom info rows.
_DATE_FORMATS = (
    "%Y-%m-%d", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S.%f",
    "%m/%d/%Y", "%m/%d/%Y %H:%M", "%m/%d/%Y %H:%M:%S", "%m/%d/%Y %I:%M:%S %p",
    "%Y%m%d",
)

# Dexcom Clarity header (text before any "(") -> output column. Columns not
# listed are dropped: Index, Patient Info (names, birth date), Device Info,
# and the device identifiers Source Device ID and Transmitter ID.
DEXCOM_COLUMNS = {
    "timestamp": "event_time",
    "event type": "event_kind",
    "event subtype": "event_subtype",
    "glucose value": "glucose_mg_dl",
    "insulin value": "insulin_u",
    "carb value": "carbs_g",
    "duration": "duration",
    "glucose rate of change": "glucose_rate_mg_dl_min",
    "transmitter time": "transmitter_time",
}
DEXCOM_OUTPUT = ["pat_mrn_id", *DEXCOM_COLUMNS.values()]

_NAME_SUFFIXES = {"JR", "SR", "II", "III", "IV"}
_DEXCOM_FILE = re.compile(
    r"^Clarity_Export_[^_]*_(?P<name>.+?)_\d{4}[-_]\d{2}[-_]\d{2}_\d+$", re.IGNORECASE
)
# MM.DD.YYYY-MM.DD.YYYY, also with one-digit months or days, or "." for "-".
_INTERVAL = re.compile(
    r"^(\d{1,2})\.(\d{1,2})\.(\d{4})\s*[-.]\s*(\d{1,2})\.(\d{1,2})\.(\d{4})$"
)
# Column names BaseDataset sets itself; a source column with one of these
# names would be overwritten.
_RESERVED = {"timestamp", "event_type", "patient_id"}
_MAP_COLUMNS = ["pat_mrn_id", "source", "path", "interval_start", "interval_end"]

NameKey = Tuple[str, str]


def _norm(text: str) -> str:
    """Upper-case letters only, so punctuation and spacing don't matter."""
    return re.sub(r"[^A-Z]", "", str(text).upper())


def _first_names(token: str) -> Set[str]:
    """A first name, plus its part before any hyphen (MARY-ANN -> MARY)."""
    return {name for name in (_norm(token), _norm(token.split("-")[0])) if name}


def osf_name_keys(pat_name: Optional[str]) -> Set[NameKey]:
    """(last, first) keys for an OSF ``pat_name`` in ``LAST,FIRST MIDDLE`` form.

    The middle name is ignored. A last name ending in a suffix such as JR also
    gets a key without the suffix.
    """
    if not pat_name or "," not in pat_name:
        return set()
    last, rest = pat_name.split(",", 1)
    firsts = rest.split()
    if not firsts:
        return set()
    lasts = {_norm(last)}
    trimmed = [t for t in last.split() if _norm(t) not in _NAME_SUFFIXES]
    if trimmed:
        lasts.add(_norm("".join(trimmed)))
    keys = {(surname, first) for surname in lasts for first in _first_names(firsts[0])}
    return {key for key in keys if key[0] and key[1]}


def _strip_suffixes(tokens: List[str]) -> List[str]:
    while tokens and _norm(tokens[-1]) in _NAME_SUFFIXES:
        tokens = tokens[:-1]
    return tokens


def dexcom_name_keys(path: str) -> Set[NameKey]:
    """Candidate (last, first) keys from a ``Clarity_Export_<id>_<Last>_<First>_<date>_<time>.csv`` name.

    Multi-part names are split every possible way into last and first.
    """
    match = _DEXCOM_FILE.match(Path(path).stem)
    if not match:
        return set()
    keys = set()
    # Some names are followed by a number (an ID or date); it isn't a name.
    tokens = [t for t in re.split(r"[_\s]+", match["name"]) if t and not t.isdigit()]
    for variant in (tokens, _strip_suffixes(tokens)):
        for i in range(1, len(variant)):
            keys.update((_norm("".join(variant[:i])), first) for first in _first_names(variant[i]))
    return {key for key in keys if key[0] and key[1]}


def glooko_name_keys(folder_name: str) -> Set[NameKey]:
    """Candidate (last, first) keys from a ``'First Last'`` folder name.

    The first word is the first name. Every later word may start the last
    name, so middle names are skipped.
    """
    tokens = folder_name.strip().strip("'\"").split()
    keys = set()
    for variant in (tokens, _strip_suffixes(tokens)):
        for i in range(1, len(variant)):
            keys.update((_norm("".join(variant[i:])), first) for first in _first_names(variant[0]))
    return {key for key in keys if key[0] and key[1]}


def _name_words(words: Iterable[str]) -> List[str]:
    """Upper-case, letters-only name words, without numbers or a final JR/SR."""
    return _strip_suffixes([w for w in (_norm(w) for w in words if not w.isdigit()) if w])


def dexcom_name_words(path: str) -> List[str]:
    """The words of the name in a Dexcom export's file name, in order."""
    match = _DEXCOM_FILE.match(Path(path).stem)
    return _name_words(re.split(r"[_\s]+", match["name"])) if match else []


def glooko_name_words(folder_name: str) -> List[str]:
    """The words of a Glooko ``'First Middle Last'`` folder name, in order."""
    return _name_words(folder_name.strip().strip("'\"").split())


class OSFName:
    """An OSF ``LAST,FIRST MIDDLE`` name, split for word-by-word matching.

    ``lasts`` holds the whole last name and each of its words (so GARCIA
    LOPEZ also matches GARCIA); ``firsts`` the first name, its part before a
    hyphen, and first and middle names run together (MARY JANE as MARYJANE).
    """

    def __init__(self, pat_name: str):
        last, _, rest = pat_name.partition(",")
        words = [w for w in rest.split() if _norm(w)]
        last_words = [w for w in (_norm(w) for w in last.split()) if w and w not in _NAME_SUFFIXES]
        self.lasts = {w for w in (_norm(last), "".join(last_words), *last_words) if w}
        self.firsts = _first_names(words[0]) | {"".join(_norm(w) for w in words)} if words else set()
        self.middles = [_norm(w) for w in words[1:]]


def _middle_agrees(word: str, middles: List[str]) -> bool:
    """A word matches a middle name in full, or as its initial either way."""
    return any(
        word == m or (len(word) == 1 and m.startswith(word)) or (len(m) == 1 and word.startswith(m))
        for m in middles
    )


def middle_name_check(words: List[str], name: OSFName) -> str:
    """Compares the name words of an export with one OSF name.

    Tries every way of finding the OSF last name (one or more adjacent words)
    and first name (another word) among ``words``, in any order; the words
    left over are the export's middle names. Returns the best outcome:

    - ``agrees``: there are leftover words and each matches an OSF middle
      name or its initial.
    - ``not_given``: no words are left over.
    - ``one_sided``: leftover words, but the OSF name has no middle name.
    - ``differs``: leftover words that don't match the OSF middle names.
    - ``not_compared``: first and last name aren't both among the words.
    """
    found = set()
    n = len(words)
    for i in range(n):
        for j in range(i + 1, n + 1):
            if "".join(words[i:j]) not in name.lasts:
                continue
            for k in range(n):
                if i <= k < j or words[k] not in name.firsts:
                    continue
                left = [w for m, w in enumerate(words) if not (i <= m < j) and m != k]
                if not left:
                    found.add("not_given")
                elif not name.middles:
                    found.add("one_sided")
                elif all(_middle_agrees(w, name.middles) for w in left):
                    found.add("agrees")
                else:
                    found.add("differs")
    for outcome in ("agrees", "not_given", "one_sided", "differs"):
        if outcome in found:
            return outcome
    return "not_compared"


def _middle_status(words: List[str], mrn: str, people: Dict[str, List[OSFName]]) -> str:
    """The best :func:`middle_name_check` outcome over an MRN's OSF names."""
    outcomes = {middle_name_check(words, name) for name in people.get(mrn, [])}
    for outcome in ("agrees", "not_given", "one_sided", "differs"):
        if outcome in outcomes:
            return outcome
    return "not_compared"


def _match_by_words(
    words: List[str], people: Dict[str, List[OSFName]], by_first: Dict[str, Set[str]]
) -> Set[str]:
    """MRNs whose first and last names are among ``words`` in any order, with
    every other word a matching middle name (or no other words)."""
    candidates = set().union(*(by_first.get(w, set()) for w in words)) if words else set()
    return {m for m in candidates if _middle_status(words, m, people) in ("agrees", "not_given")}


def _people(names: Dict[str, Set[str]]) -> Tuple[Dict[str, List[OSFName]], Dict[str, Set[str]]]:
    """MRN -> parsed OSF names, and first name -> MRNs."""
    people = {mrn: [OSFName(n) for n in ns if "," in n] for mrn, ns in names.items()}
    by_first: Dict[str, Set[str]] = defaultdict(set)
    for mrn, parsed in people.items():
        for name in parsed:
            for first in name.firsts:
                by_first[first].add(mrn)
    return people, by_first


def _find_column(columns: Iterable[str], name: str) -> Optional[str]:
    for column in columns:
        if column.strip().lower() == name:
            return column
    return None


def _osf_name_index(osf_root: Path, config_path: Path) -> Dict[NameKey, Set[str]]:
    """Maps (last, first) to MRNs, from every OSF table that has ``pat_name``."""
    return _index_names(_osf_names(osf_root, config_path))


def _index_names(names: Dict[str, Set[str]]) -> Dict[NameKey, Set[str]]:
    index: Dict[NameKey, Set[str]] = defaultdict(set)
    for mrn, pat_names in names.items():
        for name in pat_names:
            for key in osf_name_keys(name):
                index[key].add(mrn)
    return index


def _osf_table_files(osf_root: Path, config_path: Path) -> List[Tuple[Path, str]]:
    """Each existing OSF table file in the config, once, with its MRN column.

    Glucose tables (under ``glucose/``) are skipped: they have no names.
    """
    tables = yaml.safe_load(config_path.read_text())["tables"]
    files: Dict[Path, str] = {}
    for cfg in tables.values():
        path = osf_root / cfg["file_path"]
        if cfg.get("patient_id") and GLUCOSE_DIR not in Path(cfg["file_path"]).parts[:-1] \
                and path.exists():
            files.setdefault(path, cfg["patient_id"])
    return sorted(files.items())


def _osf_names(osf_root: Path, config_path: Path) -> Dict[str, Set[str]]:
    """Maps MRN to its ``pat_name`` values, from every OSF table that has one.

    Looks at each table file's header, not the config's attributes, which
    leave ``pat_name`` out.
    """
    names: Dict[str, Set[str]] = defaultdict(set)
    for path, patient_id in _osf_table_files(osf_root, config_path):
        header = pd.read_csv(path, nrows=0).columns
        name_col = _find_column(header, "pat_name")
        mrn_col = _find_column(header, patient_id)
        if name_col is None or mrn_col is None:
            continue
        pairs = pd.read_csv(
            path, usecols=[name_col, mrn_col], dtype=str, keep_default_na=False
        ).drop_duplicates()
        for name, mrn in zip(pairs[name_col], pairs[mrn_col]):
            if mrn.strip() and name.strip():
                names[mrn.strip()].add(name.strip())
    return names


def parse_date(value: Optional[str]) -> Optional[date]:
    """Parses a date in one of the common formats, or returns None."""
    text = str(value or "").strip()
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def _osf_birth_dates(osf_root: Path, config_path: Path) -> Dict[str, Set[date]]:
    """Maps MRN to the birth dates recorded for it in any OSF table."""
    births: Dict[str, Set[date]] = defaultdict(set)
    for path, patient_id in _osf_table_files(osf_root, config_path):
        header = pd.read_csv(path, nrows=0).columns
        dob_col = _find_column(header, "birth_date")
        mrn_col = _find_column(header, patient_id)
        if dob_col is None or mrn_col is None:
            continue
        pairs = pd.read_csv(
            path, usecols=[dob_col, mrn_col], dtype=str, keep_default_na=False
        ).drop_duplicates()
        for dob, mrn in zip(pairs[dob_col], pairs[mrn_col]):
            parsed = parse_date(dob)
            if mrn.strip() and parsed:
                births[mrn.strip()].add(parsed)
    return births


def dexcom_birth_date(path: str) -> Optional[date]:
    """The birth date in a Clarity export's ``DateOfBirth`` info row, if any."""
    head = pd.read_csv(path, nrows=50, dtype=str, keep_default_na=False,
                       encoding="utf-8-sig", encoding_errors="replace")
    kind_col = next((c for c in head.columns if c.split("(")[0].strip().lower() == "event type"), None)
    info_col = next((c for c in head.columns if c.split("(")[0].strip().lower() == "patient info"), None)
    if kind_col is None or info_col is None:
        return None
    for kind, info in zip(head[kind_col], head[info_col]):
        if re.sub(r"[^a-z]", "", kind.lower()) == "dateofbirth":
            return parse_date(info)
    return None


def _safe_birth_date(path: str) -> Optional[date]:
    """:func:`dexcom_birth_date`, or None if the file can't be read."""
    try:
        return dexcom_birth_date(path)
    except Exception:  # noqa: BLE001 - an unreadable file just has no DOB
        return None


def _match(keys: Set[NameKey], index: Dict[NameKey, Set[str]]) -> Set[str]:
    return set().union(*(index.get(key, set()) for key in keys))


def _iso(month: str, day: str, year: str) -> str:
    return f"{year}-{int(month):02d}-{int(day):02d}"


def _resolve_dexcom(
    mrns: Set[str],
    keys: Set[NameKey],
    dob: Optional[date],
    births: Dict[str, Set[date]],
    by_last: Dict[str, Set[str]],
    words: Optional[List[str]] = None,
    people: Optional[Dict[str, List[OSFName]]] = None,
    by_first: Optional[Dict[str, Set[str]]] = None,
) -> Tuple[Optional[str], str]:
    """Picks the MRN for a Dexcom file from its name matches and birth date.

    Returns the MRN (or None) and a status: ``matched_dob_agrees``,
    ``matched_dob_unchecked`` (no birth date on one side),
    ``matched_by_dob`` (birth date picked one of several name matches),
    ``matched_by_middle_name`` (middle name picked one of several),
    ``matched_by_name_words`` (first and last name found in another order or
    around middle names), ``matched_by_last_name_and_dob`` (first name
    differs), or, with no MRN, ``dob_mismatch``, ``ambiguous`` or
    ``unmatched``.
    """
    words, people, by_first = words or [], people or {}, by_first or {}

    def dob_agrees(mrn: str) -> bool:
        return dob is not None and dob in births.get(mrn, set())

    def dob_known(mrn: str) -> bool:
        return dob is not None and bool(births.get(mrn))

    if len(mrns) == 1:
        mrn = next(iter(mrns))
        if not dob_known(mrn):
            return mrn, "matched_dob_unchecked"
        return (mrn, "matched_dob_agrees") if dob_agrees(mrn) else (None, "dob_mismatch")
    if mrns:
        same = {m for m in mrns if dob_agrees(m)}
        if len(same) == 1:
            return next(iter(same)), "matched_by_dob"
        # Birth date didn't decide: let the middle name choose among the rest.
        pool = same or {m for m in mrns if not dob_known(m)}
        agree = {m for m in pool if _middle_status(words, m, people) == "agrees"}
        if len(agree) == 1:
            return next(iter(agree)), "matched_by_middle_name"
        return None, "ambiguous"
    by_words = {m for m in _match_by_words(words, people, by_first) if not dob_known(m) or dob_agrees(m)}
    if len(by_words) == 1:
        return next(iter(by_words)), "matched_by_name_words"
    if dob is not None:
        same = {
            m for last, _ in keys for m in by_last.get(last, set())
            if dob in births.get(m, set())
        }
        if len(same) == 1:
            return next(iter(same)), "matched_by_last_name_and_dob"
    return None, "ambiguous" if by_words else "unmatched"


def build_patient_map(
    osf_root: str,
    dexcom_dir: Optional[str] = None,
    glooko_root: Optional[str] = None,
    out_dir: Optional[str] = None,
    reference_map: Optional[str] = None,
    config_path: Optional[str] = None,
    workers: int = 1,
) -> Dict[str, int]:
    """Matches Dexcom files and Glooko folders to OSF patients by name.

    Writes to ``out_dir``:

    - ``patient_map.csv``: ``pat_mrn_id, source, path, interval_start,
      interval_end``, one row per Dexcom file or Glooko interval folder
      matched to exactly one MRN.
    - ``patient_map_review.csv``: ``source, path, status, n_mrns,
      pat_mrn_id``, for checking by hand: files and folders whose name
      matched no MRN or several, or whose Dexcom birth date contradicts the
      OSF one (these have no ``pat_mrn_id``), and links whose middle names
      disagree (status ``linked_middle_name_differs``; these are in the map).

    Names are matched on last and first name, ignoring middle names. Dexcom
    exports carry a birth date, which is checked against ``birth_date`` in
    the OSF tables. A contradiction keeps the file out of the map; a birth
    date also picks between several name matches, and rescues a file whose
    first name doesn't match when last name and birth date identify exactly
    one patient.

    Middle names then serve as a second check (see :func:`middle_name_check`):
    they pick between several name matches the birth date couldn't separate,
    and allow a match when the first and last names appear in another order
    or around middle names (``Jane_Marie_Doe``, ``'Jane Doe Marie'``), as
    long as every other word is a matching middle name or initial. Each
    outcome is counted separately, and every link's middle-name agreement is
    counted as ``<source>_middle_name_<outcome>``.

    Both files hold paths, and paths contain names: keep ``out_dir`` in
    protected project storage.

    Args:
        osf_root: Directory of the OSF CSV tables.
        dexcom_dir: Directory of ``Clarity_Export_*.csv`` files.
        glooko_root: Directory holding the ``'First Last'`` folders. Folders
            without an ``MM.DD.YYYY-MM.DD.YYYY`` subfolder are ignored.
        out_dir: Output directory. Defaults to ``<osf_root>/glucose``.
        reference_map: Optional earlier mapping CSV with ``pat_mrn_id``,
            ``dexcom folder`` and ``glooko folder`` columns, to compare with.
        config_path: OSF YAML config. Defaults to the bundled one.
        workers: Processes reading Dexcom birth dates in parallel.

    Returns:
        Counts only: patients, files and folders matched, unmatched and
        ambiguous, and, with ``reference_map``, agreement with it.
    """
    osf = Path(osf_root)
    out = Path(out_dir) if out_dir else osf / GLUCOSE_DIR
    out.mkdir(parents=True, exist_ok=True)
    config = Path(config_path) if config_path else DEFAULT_CONFIG
    names = _osf_names(osf, config)
    index = _index_names(names)
    people, by_first = _people(names)
    counts: Dict[str, int] = {
        "osf_name_keys": len(index),
        "osf_patients_with_names": len(set().union(*index.values())) if index else 0,
    }
    rows: List[Dict[str, str]] = []
    review: List[Dict[str, object]] = []

    def count(key: str) -> None:
        counts[key] = counts.get(key, 0) + 1

    def check_middle(source: str, path: Path, words: List[str], mrn: str) -> None:
        outcome = _middle_status(words, mrn, people)
        count(f"{source}_middle_name_{outcome}")
        if outcome == "differs":
            review.append({"source": source, "path": str(path),
                           "status": "linked_middle_name_differs", "n_mrns": 1,
                           "pat_mrn_id": mrn})

    def resolve_glooko(path: Path, keys: Set[NameKey], words: List[str]) -> Optional[str]:
        mrns = _match(keys, index)
        mrn, status = None, "ambiguous" if mrns else "unmatched"
        if len(mrns) == 1:
            mrn, status = next(iter(mrns)), "matched"
        elif mrns:
            agree = {m for m in mrns if _middle_status(words, m, people) == "agrees"}
            if len(agree) == 1:
                mrn, status = next(iter(agree)), "matched_by_middle_name"
        else:
            by_words = _match_by_words(words, people, by_first)
            if len(by_words) == 1:
                mrn, status = next(iter(by_words)), "matched_by_name_words"
            elif by_words:
                mrns = by_words
        count(f"glooko_{status}")
        if mrn is None:
            review.append({"source": "glooko", "path": str(path), "status": status,
                           "n_mrns": len(mrns), "pat_mrn_id": ""})
            return None
        if status != "matched":
            count("glooko_matched")
        check_middle("glooko", path, words, mrn)
        return mrn

    if dexcom_dir:
        births = _osf_birth_dates(osf, config)
        by_last: Dict[str, Set[str]] = defaultdict(set)
        for (last, _), mrns in index.items():
            by_last[last] |= mrns
        files = sorted(p for p in Path(dexcom_dir).glob("*.csv") if p.is_file())
        counts["dexcom_files"] = len(files)
        dobs = _ordered_map(_safe_birth_date, [str(p) for p in files], workers)
        for path, dob in zip(files, dobs):
            keys = dexcom_name_keys(str(path))
            counts["dexcom_files_with_dob"] = counts.get("dexcom_files_with_dob", 0) + (dob is not None)
            words = dexcom_name_words(str(path))
            name_mrns = _match(keys, index)
            mrn, status = _resolve_dexcom(
                name_mrns, keys, dob, births, by_last, words, people, by_first
            )
            count(f"dexcom_{status}")
            if mrn:
                count("dexcom_matched")
                check_middle("dexcom", path, words, mrn)
                rows.append({"pat_mrn_id": mrn, "source": "dexcom", "path": str(path),
                             "interval_start": "", "interval_end": ""})
            else:
                review.append({"source": "dexcom", "path": str(path), "status": status,
                               "n_mrns": len(name_mrns), "pat_mrn_id": ""})

    if glooko_root:
        folders = 0
        for folder in sorted(p for p in Path(glooko_root).iterdir() if p.is_dir()):
            intervals = [
                (d, m) for d in sorted(folder.iterdir())
                if d.is_dir() and (m := _INTERVAL.match(d.name))
            ]
            if not intervals:
                continue
            folders += 1
            mrn = resolve_glooko(
                folder, glooko_name_keys(folder.name), glooko_name_words(folder.name)
            )
            if mrn:
                for path, m in intervals:
                    rows.append({"pat_mrn_id": mrn, "source": "glooko", "path": str(path),
                                 "interval_start": _iso(*m.groups()[:3]),
                                 "interval_end": _iso(*m.groups()[3:])})
        counts["glooko_folders"] = folders

    patient_map = pd.DataFrame(rows, columns=_MAP_COLUMNS)
    patient_map.to_csv(out / PATIENT_MAP, index=False)
    pd.DataFrame(review, columns=["source", "path", "status", "n_mrns", "pat_mrn_id"]).to_csv(
        out / MAP_REVIEW, index=False
    )
    counts["map_rows"] = len(patient_map)
    for source in ("dexcom", "glooko"):
        counts[f"patients_with_{source}"] = patient_map.loc[
            patient_map["source"] == source, "pat_mrn_id"
        ].nunique()
    counts["patients_with_both"] = len(
        set(patient_map.loc[patient_map["source"] == "dexcom", "pat_mrn_id"])
        & set(patient_map.loc[patient_map["source"] == "glooko", "pat_mrn_id"])
    )
    if reference_map:
        counts.update(compare_with_reference(patient_map, reference_map))
    return counts


def name_shape(name: str) -> str:
    """A file or folder name with every run of letters replaced by ``a``.

    Digits become ``9`` and punctuation is kept, so the shape shows the
    naming pattern without the name, e.g. ``a_a_99999_a_a_9999_99_99_999999.a``.
    """
    return re.sub(r"[A-Za-z]+", "a", re.sub(r"[0-9]", "9", name))


def _top_shapes(names: Iterable[str], n: int = 8) -> List[Tuple[str, int]]:
    shapes: Dict[str, int] = defaultdict(int)
    for name in names:
        shapes[name_shape(name)] += 1
    return sorted(shapes.items(), key=lambda item: -item[1])[:n]


def _partial_match_counts(
    prefix: str, keys_per_item: List[Set[NameKey]], index: Dict[NameKey, Set[str]]
) -> Dict[str, int]:
    """How many items match one MRN or several, match by last or first name alone, or match with first and last swapped."""
    lasts = {last for last, _ in index}
    firsts = {first for _, first in index}
    counts = {f"{prefix}_{k}": 0 for k in
              ("one_mrn", "several_mrns", "last_name_found", "first_name_found",
               "match_if_swapped")}
    for keys in keys_per_item:
        n_mrns = len(_match(keys, index))
        counts[f"{prefix}_one_mrn"] += n_mrns == 1
        counts[f"{prefix}_several_mrns"] += n_mrns > 1
        counts[f"{prefix}_last_name_found"] += any(last in lasts for last, _ in keys)
        counts[f"{prefix}_first_name_found"] += any(first in firsts for _, first in keys)
        counts[f"{prefix}_match_if_swapped"] += bool(
            _match({(first, last) for last, first in keys}, index)
        )
    return counts


def diagnose_sources(
    osf_root: str,
    dexcom_dir: Optional[str] = None,
    glooko_root: Optional[str] = None,
    config_path: Optional[str] = None,
) -> Dict[str, object]:
    """Explains why files or folders don't match, without showing names.

    Reports counts, and the most common name *shapes* (see :func:`name_shape`)
    of Dexcom files, Glooko folders and their subfolders.

    Args:
        osf_root: Directory of the OSF CSV tables.
        dexcom_dir: Directory of Dexcom exports.
        glooko_root: Directory holding the Glooko patient folders.
        config_path: OSF YAML config. Defaults to the bundled one.

    Returns:
        Counts and shape lists. No names or paths.
    """
    index = _osf_name_index(Path(osf_root), Path(config_path) if config_path else DEFAULT_CONFIG)
    report: Dict[str, object] = {"osf_name_keys": len(index)}
    if dexcom_dir:
        files = sorted(p for p in Path(dexcom_dir).iterdir() if p.is_file())
        csvs = [p for p in files if p.suffix.lower() == ".csv"]
        keys = [dexcom_name_keys(str(p)) for p in csvs]
        report["dexcom_files_any_type"] = len(files)
        report["dexcom_csv_files"] = len(csvs)
        report["dexcom_names_parsed"] = sum(1 for k in keys if k)
        report["dexcom_file_shapes"] = _top_shapes(p.name for p in files)
        report.update(_partial_match_counts("dexcom", [k for k in keys if k], index))
    if glooko_root:
        folders = sorted(p for p in Path(glooko_root).iterdir() if p.is_dir())
        children = [c for f in folders for c in f.iterdir() if c.is_dir()]
        with_interval = [
            f for f in folders if any(c.is_dir() and _INTERVAL.match(c.name) for c in f.iterdir())
        ]
        report["glooko_folders"] = len(folders)
        report["glooko_folders_with_interval_subfolder"] = len(with_interval)
        report["glooko_subfolders"] = len(children)
        report["glooko_folder_shapes"] = _top_shapes(f.name for f in folders)
        report["glooko_subfolder_shapes"] = _top_shapes(c.name for c in children)
        report["glooko_csv_files_per_depth"] = sorted(
            Counter(len(p.relative_to(glooko_root).parts) for p in Path(glooko_root).rglob("*.csv")).items()
        )
        report.update(
            _partial_match_counts("glooko", [glooko_name_keys(f.name) for f in folders], index)
        )
    return report


def _source_name(source: str, path: str, interval_start: str) -> str:
    """Dexcom file stem, or Glooko patient folder name without quotes."""
    p = Path(path)
    if source == "dexcom":
        return p.stem
    return (p.parent if interval_start else p).name.strip().strip("'\"")


def _reference_name(source: str, value: str) -> str:
    name = Path(value.strip().rstrip("/")).name.strip().strip("'\"")
    return Path(name).stem if source == "dexcom" else name


def compare_with_reference(patient_map: pd.DataFrame, reference_map: str) -> Dict[str, int]:
    """Counts how far a new patient map agrees with an earlier one.

    Args:
        patient_map: Output of :func:`build_patient_map`.
        reference_map: CSV with ``pat_mrn_id``, ``dexcom folder`` and
            ``glooko folder`` columns (spacing, case and underscores ignored).

    Returns:
        Per source: ``agree`` (same file or folder for the MRN), ``differ``,
        ``reference_only`` and ``new_only`` patient counts.
    """
    ref = pd.read_csv(reference_map, dtype=str, keep_default_na=False)
    columns = {re.sub(r"[^a-z]", "", c.lower()): c for c in ref.columns}
    mrn_col = columns.get("patmrnid")
    counts: Dict[str, int] = {}
    for source in ("dexcom", "glooko"):
        col = columns.get(f"{source}folder")
        new: Dict[str, Set[str]] = defaultdict(set)
        for row in patient_map[patient_map["source"] == source].itertuples():
            new[row.pat_mrn_id].add(_source_name(source, row.path, row.interval_start))
        old: Dict[str, str] = {}
        if mrn_col and col:
            for mrn, value in zip(ref[mrn_col], ref[col]):
                if mrn.strip() and value.strip():
                    old[mrn.strip()] = _reference_name(source, value)
        agree = sum(1 for mrn, name in old.items() if name in new.get(mrn, set()))
        both = sum(1 for mrn in old if mrn in new)
        counts[f"reference_{source}_agree"] = agree
        counts[f"reference_{source}_differ"] = both - agree
        counts[f"reference_{source}_reference_only"] = len(old) - both
        counts[f"reference_{source}_new_only"] = sum(1 for mrn in new if mrn not in old)
    return counts


def _snake(name: str) -> str:
    return re.sub(r"[^0-9a-z]+", "_", str(name).strip().lower()).strip("_")


def glooko_columns(header: List[str]) -> List[str]:
    """Snake-case column names for a Glooko header, unique and not reserved."""
    columns: List[str] = []
    for raw in header:
        name = _snake(raw) or "column"
        if name in _RESERVED or name in {"pat_mrn_id", "interval_start", "interval_end"}:
            name = f"glooko_{name}"
        candidate, n = name, 2
        while candidate in columns:
            candidate, n = f"{name}_{n}", n + 1
        columns.append(candidate)
    return columns


def _glooko_kind(path: Path) -> str:
    stem = _snake(path.stem)
    return stem[: -len("_data")] if stem.endswith("_data") else stem


def _glooko_header(path: Path) -> Optional[List[str]]:
    """Line 2 of a Glooko CSV; line 1 is the patient's name."""
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as f:
        reader = csv.reader(f)
        next(reader, None)
        return next(reader, None)


class _CsvOutput:
    """Appends frames to a CSV, written under a temporary name until done."""

    def __init__(self, path: Path, columns: List[str]) -> None:
        self.path, self.columns, self.rows = path, columns, 0
        self.tmp = path.with_name(f".{path.name}.tmp")
        pd.DataFrame(columns=columns).to_csv(self.tmp, index=False)

    def append(self, frame: pd.DataFrame) -> None:
        frame.reindex(columns=self.columns).to_csv(self.tmp, mode="a", header=False, index=False)
        self.rows += len(frame)

    def finish(self) -> None:
        os.replace(self.tmp, self.path)


def _read_dexcom(path: str) -> Tuple[pd.DataFrame, int]:
    """Event rows of one Clarity export, and how many had a bad timestamp."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False,
                     encoding="utf-8-sig", encoding_errors="replace")
    rename = {}
    for column in df.columns:
        key = column.split("(")[0].strip().lower()
        if key in DEXCOM_COLUMNS:
            rename[column] = DEXCOM_COLUMNS[key]
    df = df[list(rename)].rename(columns=rename)
    if "event_time" not in df:
        raise KeyError("no Timestamp column")
    raw = df["event_time"].str.strip()
    parsed = pd.to_datetime(raw, format=DEXCOM_TIME_FORMAT, errors="coerce")
    # Patient and device info rows have no timestamp; drop them silently.
    bad = int(((raw != "") & parsed.isna()).sum())
    keep = parsed.notna()
    df = df[keep].copy()
    df["event_time"] = parsed[keep].dt.strftime(DEXCOM_TIME_FORMAT)
    return df, bad


def parse_glooko_times(raw: pd.Series) -> Tuple[pd.Series, pd.Series]:
    """Parses Glooko times as ``YYYY-MM-DD HH:MM``, then the fallback formats.

    Args:
        raw: Stripped time strings.

    Returns:
        The parsed times (NaT where nothing matched), and a mask of the
        values that only a fallback format parsed.
    """
    parsed = pd.to_datetime(raw, format=GLOOKO_TIME_FORMAT, errors="coerce")
    fallback = pd.Series(False, index=raw.index)
    for fmt in GLOOKO_FALLBACK_FORMATS:
        missing = parsed.isna() & (raw != "")
        if not missing.any():
            break
        again = pd.to_datetime(raw[missing], format=fmt, errors="coerce")
        parsed = parsed.where(~missing, again.reindex(raw.index))
        fallback |= missing & parsed.notna()
    return parsed, fallback


def _time_column(columns: List[str]) -> Optional[str]:
    """The first column named like a timestamp, then a time, then a date."""
    for word in ("timestamp", "time", "date"):
        for column in columns:
            if word in column:
                return column
    return None


def _ordered_map(fn, items: List, workers: int) -> Iterable:
    """``map(fn, items)``, in order, over ``workers`` processes when above 1.

    Uses fresh ("spawn") worker processes, so nothing the parent has set up
    (Polars or torch threads) is copied into them.
    """
    if workers <= 1 or len(items) <= 1:
        yield from map(fn, items)
        return
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=min(workers, len(items)), mp_context=context) as pool:
        yield from pool.map(fn, items, chunksize=1)


def _dexcom_patient(job: Tuple[str, List[str]]):
    """Reads one patient's Dexcom files: (merged frame or None, counts, failures)."""
    mrn, paths = job
    counts: Counter = Counter()
    failures, frames = [], []
    for path in paths:
        try:
            frame, bad = _read_dexcom(path)
        except Exception as error:  # noqa: BLE001 - record and continue
            failures.append({"path": path, "error": type(error).__name__})
            counts["dexcom_files_failed"] += 1
            continue
        counts["dexcom_files_read"] += 1
        counts["dexcom_bad_timestamps"] += bad
        frames.append(frame)
    if not frames:
        return None, counts, failures
    merged = pd.concat(frames, ignore_index=True).assign(pat_mrn_id=mrn)
    before = len(merged)
    merged = merged.reindex(columns=DEXCOM_OUTPUT).drop_duplicates()
    counts["dexcom_duplicate_rows"] += before - len(merged)
    return merged, counts, failures


def _glooko_folder(job: Tuple[str, str, str, str]):
    """Headers of every CSV in one Glooko interval folder.

    Returns (entries, counts, failures); each entry is ``(kind, mrn, start,
    end, path, columns)``.
    """
    mrn, start, end, folder = job
    counts: Counter = Counter()
    failures, entries = [], []
    for path in sorted(Path(folder).rglob("*.csv")):
        try:
            header = _glooko_header(path)
        except Exception as error:  # noqa: BLE001
            failures.append({"path": str(path), "error": type(error).__name__})
            counts["glooko_files_failed"] += 1
            continue
        if not header:
            counts["glooko_files_empty"] += 1
            continue
        entries.append((_glooko_kind(path), mrn, start, end, str(path), glooko_columns(header)))
    return entries, counts, failures


def _glooko_patient(job):
    """Reads one patient's files of one Glooko kind: (frame or None, counts, failures)."""
    kind, mrn, entries, data_columns, time_col = job
    counts: Counter = Counter()
    failures, frames = [], []
    for start, end, path, columns in entries:
        try:
            frame = pd.read_csv(
                path, skiprows=2, header=None, names=columns, index_col=False,
                dtype=str, keep_default_na=False, encoding="utf-8-sig",
                encoding_errors="replace", on_bad_lines="skip",
            )
        except pd.errors.EmptyDataError:
            counts["glooko_files_empty"] += 1
            continue
        except Exception as error:  # noqa: BLE001
            failures.append({"path": path, "error": type(error).__name__})
            counts["glooko_files_failed"] += 1
            continue
        counts["glooko_files_read"] += 1
        frames.append(frame.assign(interval_start=start, interval_end=end))
    if not frames:
        return None, counts, failures
    merged = pd.concat(frames, ignore_index=True).assign(pat_mrn_id=mrn)
    if time_col and time_col in merged:
        raw = merged[time_col].fillna("").astype(str).str.strip()
        parsed, fallback = parse_glooko_times(raw)
        counts[f"glooko_{kind}_fallback_time"] += int(fallback.sum())
        counts[f"glooko_{kind}_missing_time"] += int((raw == "").sum())
        counts[f"glooko_{kind}_bad_time"] += int(((raw != "") & parsed.isna()).sum())
        keep = parsed.notna()
        merged = merged[keep].copy()
        merged[time_col] = parsed[keep].dt.strftime(GLOOKO_TIME_FORMAT)
    before = len(merged)
    merged = merged.drop_duplicates(subset=["pat_mrn_id", *[c for c in data_columns if c in merged]])
    counts["glooko_duplicate_rows"] += before - len(merged)
    return merged, counts, failures


def prepare_osf_glucose(
    out_dir: str, map_csv: Optional[str] = None, workers: int = 1
) -> Dict[str, object]:
    """Flattens the mapped Dexcom and Glooko files into MRN-keyed CSVs.

    Writes to ``out_dir``:

    - ``dexcom_events.csv``: every timestamped Dexcom event, with names,
      device identifiers and info rows removed.
    - ``glooko_<kind>.csv`` for each kind of Glooko file (``cgm``, ``bg``,
      ``bolus``, ...): rows of every file of that kind, with the union of
      their columns, plus ``interval_start`` and ``interval_end``.
    - ``prepare_review.csv``: files that could not be read, with the error
      type only.

    :func:`~pyhealth.datasets.osf_dka_config.write_osf_config` then adds
    these files to the dataset config.

    Rows repeated across a patient's files (overlapping exports or
    intervals) are kept once. In each Glooko kind, the first column whose
    name contains ``timestamp`` (else ``time``, else ``date``) is the event
    time. It is read as ``YYYY-MM-DD HH:MM``, else ``M/D/YY H:MM`` or
    ``M/D/YYYY H:MM``, and written as ``YYYY-MM-DD HH:MM``; rows where it is
    blank or matches none of these are dropped and counted.

    Args:
        out_dir: Directory holding ``patient_map.csv``; outputs go here too.
        map_csv: Patient map. Defaults to ``<out_dir>/patient_map.csv``.
        workers: Processes reading files in parallel, one patient at a time.
            Outputs are the same for any number of workers.

    Returns:
        Counts only (files read and failed, rows written and dropped per
        output), and the time column chosen per Glooko kind.
    """
    out = Path(out_dir)
    patient_map = pd.read_csv(map_csv or out / PATIENT_MAP, dtype=str, keep_default_na=False)
    counts: Dict[str, int] = defaultdict(int)
    failures: List[Dict[str, str]] = []

    def collect(result_counts: Counter, result_failures: List[Dict[str, str]]) -> None:
        for key, value in result_counts.items():
            counts[key] += value
        failures.extend(result_failures)

    # Dexcom: one output, fixed columns.
    dexcom = patient_map[patient_map["source"] == "dexcom"]
    output = _CsvOutput(out / DEXCOM_EVENTS, DEXCOM_OUTPUT)
    jobs = [(mrn, list(group["path"])) for mrn, group in dexcom.groupby("pat_mrn_id", sort=True)]
    for frame, result_counts, result_failures in _ordered_map(_dexcom_patient, jobs, workers):
        collect(result_counts, result_failures)
        if frame is not None:
            output.append(frame)
    output.finish()
    counts["dexcom_events_rows"] = output.rows

    # Glooko pass 1: find every file and the union of columns per kind.
    glooko = patient_map[patient_map["source"] == "glooko"]
    files: Dict[str, Dict[str, list]] = defaultdict(lambda: defaultdict(list))
    kind_columns: Dict[str, List[str]] = defaultdict(list)
    jobs = [(r.pat_mrn_id, r.interval_start, r.interval_end, r.path) for r in glooko.itertuples()]
    for entries, result_counts, result_failures in _ordered_map(_glooko_folder, jobs, workers):
        collect(result_counts, result_failures)
        for kind, mrn, start, end, path, columns in entries:
            files[kind][mrn].append((start, end, path, columns))
            kind_columns[kind].extend(c for c in columns if c not in kind_columns[kind])

    # Glooko pass 2: write each kind, one patient at a time.
    for kind in sorted(files):
        data_columns = kind_columns[kind]
        time_col = _time_column(data_columns)
        counts[f"glooko_{kind}_time_column"] = time_col or "none found"
        counts[f"glooko_{kind}_missing_time"] += 0
        counts[f"glooko_{kind}_fallback_time"] += 0
        counts[f"glooko_{kind}_bad_time"] += 0
        output = _CsvOutput(
            out / f"glooko_{kind}.csv",
            ["pat_mrn_id", *data_columns, "interval_start", "interval_end"],
        )
        jobs = [(kind, mrn, files[kind][mrn], data_columns, time_col) for mrn in sorted(files[kind])]
        for frame, result_counts, result_failures in _ordered_map(_glooko_patient, jobs, workers):
            collect(result_counts, result_failures)
            if frame is not None:
                output.append(frame)
        output.finish()
        counts[f"glooko_{kind}_rows"] = output.rows

    pd.DataFrame(failures, columns=["path", "error"]).to_csv(out / PREPARE_REVIEW, index=False)
    return dict(counts)


def _glooko_files(glooko_root: str) -> Iterable[Path]:
    """Every CSV under the Glooko patient folders that have an interval subfolder."""
    for folder in sorted(p for p in Path(glooko_root).iterdir() if p.is_dir()):
        for interval in sorted(folder.iterdir()):
            if interval.is_dir() and _INTERVAL.match(interval.name):
                yield from sorted(interval.rglob("*.csv"))


def check_glooko_times(
    glooko_root: str, n_shapes: int = 5
) -> Dict[str, Dict[str, object]]:
    """Checks whether Glooko time columns parse, without showing any values.

    Reads every CSV in every Glooko patient folder. For each file kind and
    each column whose name contains ``time`` or ``date``, counts blank,
    parsed values (and how many only a fallback format parsed, see
    :func:`parse_glooko_times`), unparsed values, and the files with any.
    Unparsed values are summarised by :func:`name_shape` only (digits as 9,
    letters as ``a``), never shown.

    Args:
        glooko_root: Directory holding the Glooko patient folders.
        n_shapes: How many of the most common unparsed shapes to report.

    Returns:
        ``{kind: {...}}`` with ``files``, ``files_empty``, ``files_failed``,
        ``rows``, ``chosen_column`` (what :func:`prepare_osf_glucose` will
        use), and per time-like column its ``blank``, ``parsed``,
        ``parsed_fallback``, ``bad``, ``files_with_bad`` and ``bad_shapes``.
    """
    report: Dict[str, Dict[str, object]] = {}
    shapes: Dict[Tuple[str, str], Counter] = defaultdict(Counter)
    for path in _glooko_files(glooko_root):
        kind = _glooko_kind(path)
        entry = report.setdefault(kind, {"files": 0, "files_empty": 0, "files_failed": 0,
                                         "rows": 0, "columns": {}})
        entry["files"] += 1
        try:
            header = _glooko_header(path)
            if not header:
                entry["files_empty"] += 1
                continue
            columns = glooko_columns(header)
            frame = pd.read_csv(
                path, skiprows=2, header=None, names=columns, index_col=False,
                dtype=str, keep_default_na=False, encoding="utf-8-sig",
                encoding_errors="replace", on_bad_lines="skip",
            )
        except pd.errors.EmptyDataError:
            entry["files_empty"] += 1
            continue
        except Exception:  # noqa: BLE001
            entry["files_failed"] += 1
            continue
        entry["rows"] += len(frame)
        for column in columns:
            if "time" not in column and "date" not in column:
                continue
            stats = entry["columns"].setdefault(
                column, {"files_with_column": 0, "blank": 0, "parsed": 0,
                         "parsed_fallback": 0, "bad": 0, "files_with_bad": 0}
            )
            stats["files_with_column"] += 1
            raw = frame[column].fillna("").astype(str).str.strip()
            parsed, fallback = parse_glooko_times(raw)
            bad = (raw != "") & parsed.isna()
            stats["parsed_fallback"] += int(fallback.sum())
            stats["blank"] += int((raw == "").sum())
            stats["parsed"] += int(parsed.notna().sum())
            stats["bad"] += int(bad.sum())
            stats["files_with_bad"] += int(bad.any())
            shapes[(kind, column)].update(name_shape(v) for v in raw[bad])
    for kind, entry in report.items():
        entry["chosen_column"] = _time_column(list(entry["columns"])) or "none found"
        for column, stats in entry["columns"].items():
            stats["bad_shapes"] = shapes[(kind, column)].most_common(n_shapes)
    return dict(sorted(report.items()))
