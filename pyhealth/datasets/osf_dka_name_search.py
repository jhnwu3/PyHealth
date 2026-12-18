"""Looks up patient names across the OSF tables and the glucose exports.

For use on NCSA Nightingale only. :class:`NameSearch` answers "does this
person exist in the EHR tables, and which Dexcom files and Glooko folders
carry their name?". Its results contain names, MRNs and birth dates, so they
are printed on the cluster and never copied off it.

:func:`audit_review` asks the same question for every entry in
``patient_map_review.csv`` and returns counts only, which are safe to share.
"""

import re
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

import pandas as pd

from .osf_dka_glucose import (
    GLUCOSE_DIR,
    MAP_REVIEW,
    PATIENT_MAP,
    _INTERVAL,
    _norm,
    dexcom_birth_date,
    dexcom_name_keys,
    glooko_name_keys,
    osf_name_keys,
    parse_date,
)

# Directories under the OSF root that hold outputs, not source tables.
_SKIP_DIRS = {GLUCOSE_DIR, "pyhealth_cache", "cache", ".cache"}


def query_tokens(query: str) -> List[str]:
    """Upper-case, letters-only words of a query; every one must match."""
    return [t for t in (_norm(w) for w in re.split(r"[\s,_]+", query)) if t]


def _hit(tokens: List[str], text: str) -> bool:
    flat = _norm(text)
    return bool(tokens) and all(t in flat for t in tokens)


def _pick(columns: Iterable[str], exact: str, contains: str) -> Optional[str]:
    columns = list(columns)
    for column in columns:
        if column.strip().lower() == exact:
            return column
    return next((c for c in columns if contains in c.strip().lower()), None)


def _is_patient_name(column: str) -> bool:
    lower = column.strip().lower()
    return "name" in lower and ("pat" in lower or lower == "name")


class NameSearch:
    """An in-memory index of names in the OSF tables and glucose exports.

    OSF: every CSV under ``osf_root``, at any depth (output folders such as
    ``glucose`` are skipped). From each file, the columns whose header
    contains ``name`` are kept, along with the MRN and birth-date columns if
    the file has them.

    Glucose: Dexcom file names in ``dexcom_dir``, and Glooko patient folders
    (those with an interval subfolder) in ``glooko_root``. If the patient map
    and review files exist in ``out_dir``, each file or folder also shows the
    MRN it was linked to, or why it wasn't.

    Args:
        osf_root: Directory of the OSF tables.
        dexcom_dir: Directory of Dexcom exports.
        glooko_root: Directory holding the Glooko patient folders.
        out_dir: Directory of ``patient_map.csv``. Defaults to
            ``<osf_root>/glucose``.
    """

    def __init__(
        self,
        osf_root: str,
        dexcom_dir: Optional[str] = None,
        glooko_root: Optional[str] = None,
        out_dir: Optional[str] = None,
    ):
        self.osf_root = Path(osf_root)
        self.osf_files: List[Path] = sorted(
            p for p in self.osf_root.rglob("*.csv")
            if not _SKIP_DIRS & set(p.relative_to(self.osf_root).parts[:-1])
        )
        # (name, mrn, birth date) -> {"file:column", ...}
        self.people: Dict[Tuple[str, str, str], Set[str]] = defaultdict(set)
        self.patient_name_values: Set[str] = set()
        self.files_without_names: List[str] = []
        for path in self.osf_files:
            self._index_osf(path)

        self.dexcom_files = (
            sorted(p for p in Path(dexcom_dir).glob("*.csv") if p.is_file()) if dexcom_dir else []
        )
        self.glooko_folders: List[Tuple[Path, List[str]]] = []
        if glooko_root:
            for folder in sorted(p for p in Path(glooko_root).iterdir() if p.is_dir()):
                intervals = sorted(
                    d.name for d in folder.iterdir() if d.is_dir() and _INTERVAL.match(d.name)
                )
                if intervals:
                    self.glooko_folders.append((folder, intervals))

        out = Path(out_dir) if out_dir else self.osf_root / GLUCOSE_DIR
        self.linked: Dict[str, str] = {}
        if (out / PATIENT_MAP).exists():
            pmap = pd.read_csv(out / PATIENT_MAP, dtype=str, keep_default_na=False)
            for source, path, mrn in zip(pmap["source"], pmap["path"], pmap["pat_mrn_id"]):
                key = path if source == "dexcom" else str(Path(path).parent)
                self.linked[key] = f"linked to {mrn}"
        if (out / MAP_REVIEW).exists():
            review = pd.read_csv(out / MAP_REVIEW, dtype=str, keep_default_na=False)
            for path, status in zip(review["path"], review["status"]):
                if status.startswith("linked"):
                    self.linked[path] = f"{self.linked.get(path, 'linked')}; check: {status}"
                else:
                    self.linked[path] = f"not linked: {status}"

    def _index_osf(self, path: Path) -> None:
        try:
            header = list(pd.read_csv(path, nrows=0, encoding_errors="replace").columns)
        except Exception:  # noqa: BLE001 - unreadable files are just skipped
            self.files_without_names.append(str(path))
            return
        names = [c for c in header if "name" in c.strip().lower()]
        if not names:
            self.files_without_names.append(str(path))
            return
        mrn = _pick(header, "pat_mrn_id", "mrn")
        dob = _pick(header, "birth_date", "birth")
        usecols = list(dict.fromkeys([*names, *(c for c in (mrn, dob) if c)]))
        table = pd.read_csv(
            path, usecols=usecols, dtype=str, keep_default_na=False, encoding_errors="replace"
        ).drop_duplicates()
        where = str(path.relative_to(self.osf_root))
        for column in names:
            values = table[column]
            mrns = table[mrn] if mrn else [""] * len(table)
            dobs = table[dob] if dob else [""] * len(table)
            for name, m, d in zip(values, mrns, dobs):
                if name.strip():
                    self.people[(name.strip(), m.strip(), d.strip())].add(f"{where}:{column}")
                    if _is_patient_name(column):
                        self.patient_name_values.add(name.strip())

    def search(self, query: str) -> Dict[str, List[Tuple]]:
        """Records whose name contains every word of ``query``, in any order.

        Case, spaces and punctuation are ignored, so ``"doe jan"`` finds
        ``DOE,JANE A``, ``Clarity_Export_..._Doe_Jane_...`` and
        ``'Jane Doe'``.

        Returns:
            ``osf``: (name, MRN, birth date, sorted "file:column" list);
            ``dexcom``: (file name, birth date in the file, link status);
            ``glooko``: (folder name, number of intervals, first interval,
            last interval, link status).
        """
        tokens = query_tokens(query)
        osf = [
            (name, mrn, dob, sorted(where))
            for (name, mrn, dob), where in self.people.items() if _hit(tokens, name)
        ]
        dexcom = []
        for path in self.dexcom_files:
            if _hit(tokens, path.stem.replace("Clarity_Export", "")):
                try:
                    dob = dexcom_birth_date(str(path))
                except Exception:  # noqa: BLE001
                    dob = None
                dexcom.append((path.name, str(dob or ""), self.linked.get(str(path), "")))
        glooko = [
            (folder.name, len(intervals), intervals[0], intervals[-1],
             self.linked.get(str(folder), ""))
            for folder, intervals in self.glooko_folders if _hit(tokens, folder.name)
        ]
        return {"osf": sorted(osf), "dexcom": dexcom, "glooko": glooko}

    def raw_search(self, query: str, limit: int = 20) -> Tuple[int, List[Tuple[str, int, str]]]:
        """Every line of every OSF CSV that contains each word of ``query``.

        Slower than :meth:`search`: it reads all files in full. Use it to find
        a name in a column that isn't called ``name``, such as a note.

        Returns:
            The number of matching lines, and up to ``limit`` of them as
            (file, line number, line text cut to 200 characters).
        """
        tokens = query_tokens(query)
        total, shown = 0, []
        if not tokens:
            return 0, []
        for path in self.osf_files:
            where = str(path.relative_to(self.osf_root))
            with open(path, encoding="utf-8", errors="replace") as f:
                for number, line in enumerate(f, 1):
                    flat = _norm(line)
                    if all(t in flat for t in tokens):
                        total += 1
                        if len(shown) < limit:
                            shown.append((where, number, line.rstrip("\n")[:200]))
        return total, shown

    def name_sets(self) -> Tuple[Dict[Tuple[str, str], Set[str]], Set[str], Set[str], Dict[str, Set[str]]]:
        """(last, first) -> MRNs, all last names, all first names, and
        first name -> birth dates, over patient-name columns in every OSF file."""
        keys: Dict[Tuple[str, str], Set[str]] = defaultdict(set)
        first_dobs: Dict[str, Set[date]] = defaultdict(set)
        for (name, mrn, dob) in self.people:
            if name not in self.patient_name_values:
                continue
            parsed = parse_date(dob)
            for last, first in osf_name_keys(name):
                keys[(last, first)].add(mrn)
                if parsed:
                    first_dobs[first].add(parsed)
        lasts = {last for last, _ in keys}
        firsts = {first for _, first in keys}
        return keys, lasts, firsts, first_dobs


def audit_review(search: NameSearch, out_dir: Optional[str] = None) -> Dict[str, object]:
    """Explains each entry of ``patient_map_review.csv``, as counts only.

    Each Dexcom file or Glooko folder that wasn't linked gets the first
    outcome that fits, searching patient-name columns in *every* OSF file,
    not only the configured tables:

    - ``full_name_in_osf``: last and first name both found. If the entry was
      ``unmatched``, the name is in an OSF file the linkage doesn't read.
    - ``first_name_and_birth_date_in_osf`` (Dexcom only): someone with this
      first name and birth date exists; the last name may have changed.
    - ``last_name_only_in_osf`` / ``first_name_only_in_osf``.
    - ``not_in_osf``: neither name is in any OSF file. Most likely a person
      outside the cohort.

    Returns:
        ``osf_files``, ``osf_files_with_name_columns``, and
        ``<source>_<status>__<outcome>`` counts.
    """
    out = Path(out_dir) if out_dir else search.osf_root / GLUCOSE_DIR
    review = pd.read_csv(out / MAP_REVIEW, dtype=str, keep_default_na=False)
    # Linked entries flagged for a second look aren't missing from OSF.
    review = review[~review["status"].str.startswith("linked")]
    keys, lasts, firsts, first_dobs = search.name_sets()
    counts: Counter = Counter()
    for source, path, status in zip(review["source"], review["path"], review["status"]):
        if source == "dexcom":
            entry_keys = dexcom_name_keys(path)
            try:
                dob = dexcom_birth_date(path)
            except Exception:  # noqa: BLE001
                dob = None
        else:
            entry_keys = glooko_name_keys(Path(path).name)
            dob = None
        if any(k in keys for k in entry_keys):
            outcome = "full_name_in_osf"
        elif dob and any(dob in first_dobs.get(first, set()) for _, first in entry_keys):
            outcome = "first_name_and_birth_date_in_osf"
        elif any(last in lasts for last, _ in entry_keys):
            outcome = "last_name_only_in_osf"
        elif any(first in firsts for _, first in entry_keys):
            outcome = "first_name_only_in_osf"
        elif not entry_keys:
            outcome = "name_not_parsed"
        else:
            outcome = "not_in_osf"
        counts[f"{source}_{status}__{outcome}"] += 1
    report: Dict[str, object] = {
        "osf_files": len(search.osf_files),
        "osf_files_with_name_columns": len(search.osf_files) - len(search.files_without_names),
        "osf_patient_names": len(search.patient_name_values),
    }
    report.update(sorted(counts.items()))
    return report
