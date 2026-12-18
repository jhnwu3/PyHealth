"""Diabetic ketoacidosis (DKA) tasks for the OSF HealthCare extract."""

import re
from datetime import datetime, timedelta
from typing import Any, ClassVar, Dict, Iterable, List, Optional, Tuple

import numpy as np

from .base_task import BaseTask

DX_TABLE = "ritm0187468_json3a_dx_hx_revised"
SOCIAL_TABLE = "ritm0187468_json4a_social_hx_revised"
LABS_TABLE = "ritm0187468_json6_labs"
# Per-panel views of the labs table, timed by result time and without the
# wide table's repeated rows. Written by OSFDKADataset's generated config.
PH_TABLE = "ritm0187468_json6_labs_ph"
A1C_TABLE = "ritm0187468_json6_labs_a1c"
BASEPOP_TABLE = "ritm0187468_json7_basepop_with_race_eth"
DEXCOM_TABLE = "dexcom_events"
GLOOKO_CGM_TABLE = "glooko_cgm"

# Dexcom reports readings outside its range as "Low" (< 40 mg/dL) and
# "High" (> 400 mg/dL); they count as the range limits.
_CGM_WORDS = {"low": 40.0, "high": 400.0}
# Daily CGM summary features, in order.
CGM_FEATURES = ("mean", "min", "max", "frac_above_250", "frac_below_70")

# ICD-10-CM diabetes with ketoacidosis: E10.1x (type 1), E11.1x (type 2) and
# E13.1x (other specified). Matches the MIMIC-IV DKA tasks in tasks/dka.py.
DKA_ICD10_PREFIXES = ("E101", "E111", "E131")

MISSING = "<missing>"

# Formats tried, in order, for lab result times. The first that parses wins.
_DATETIME_FORMATS = (
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%dT%H:%M:%S.%f",
    "%Y-%m-%d %H:%M:%S.%f",
    "%Y-%m-%d",
    "%m/%d/%Y %H:%M:%S",
    "%m/%d/%Y %H:%M",
    "%m/%d/%Y %I:%M:%S %p",
    "%m/%d/%Y %I:%M %p",
    "%m/%d/%Y",
)

_CODE_SEPARATORS = re.compile(r"[,;|\s\[\]'\"]+")


def split_codes(value: Any) -> List[str]:
    """Splits a cell holding one or more ICD codes into a list of codes.

    The CSV loader returns every cell as a string, so a list column such as
    ``current_icd10_list`` arrives as one string, e.g. ``"E11.9, I10"``.
    Commas, semicolons, pipes, whitespace, brackets and quotes all separate
    codes.

    Args:
        value: A string, a list or tuple of strings, or None.

    Returns:
        The non-empty codes, in their original order.
    """
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [code for item in value for code in split_codes(item)]
    return [code for code in _CODE_SEPARATORS.split(str(value)) if code]


def is_dka_code(code: Optional[str]) -> bool:
    """Returns whether an ICD-10 code is diabetes with ketoacidosis.

    Args:
        code: An ICD-10 code, with or without the dot.

    Returns:
        True for codes starting with E10.1, E11.1 or E13.1.
    """
    if not code:
        return False
    normalized = str(code).replace(".", "").strip().upper()
    return normalized.startswith(DKA_ICD10_PREFIXES)


def to_float(value: Any) -> Optional[float]:
    """Converts a cell to a float, or None if it isn't a number.

    Lab results beyond a measurement limit are reported as e.g. ``">13.0"``
    or ``"<5.0"``; the comparison is dropped and the limit is returned.

    Args:
        value: A number, a string, or None.

    Returns:
        The value as a float, or None if it is missing or not numeric.
    """
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return None if np.isnan(value) else float(value)
    text = str(value).strip().lstrip("<>=").strip()
    try:
        number = float(text)
    except ValueError:
        return None
    return None if np.isnan(number) else number


def parse_datetime(value: Any) -> Optional[datetime]:
    """Parses a date or date-time cell.

    Args:
        value: A datetime, a string in one of the supported formats, or None.

    Returns:
        The parsed datetime, or None if it is missing or no format matches.
    """
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    text = str(value).strip()
    for fmt in _DATETIME_FORMATS:
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


def event_time(event: Any, attr: Optional[str] = None) -> Optional[datetime]:
    """An event's own timestamp, else its ``attr`` cell parsed as a date."""
    stamp = getattr(event, "timestamp", None)
    if stamp is not None and stamp == stamp:  # NaT != NaT
        return stamp
    return parse_datetime(getattr(event, attr, None)) if attr else None


def cgm_value(value: Any) -> Optional[float]:
    """A CGM reading in mg/dL; ``Low`` and ``High`` become 40 and 400."""
    if isinstance(value, str) and value.strip().lower() in _CGM_WORDS:
        return _CGM_WORDS[value.strip().lower()]
    return to_float(value)


def daily_cgm(patient: Any) -> Optional[Tuple[List[datetime], np.ndarray]]:
    """Summarizes a patient's CGM readings per calendar day.

    Readings come from Dexcom (``EGV`` events) and Glooko CGM files; a
    reading in both at the same minute counts once.

    Returns:
        ``(days, values)`` with one row per day that has readings and the
        columns of :data:`CGM_FEATURES`, or None if there are no readings.
    """
    readings = set()
    for event in patient.get_events(event_type=DEXCOM_TABLE):
        if str(getattr(event, "event_kind", "") or "").strip().upper() != "EGV":
            continue
        time, value = event_time(event), cgm_value(getattr(event, "glucose_mg_dl", None))
        if time is not None and value is not None:
            readings.add((time.replace(second=0, microsecond=0), value))
    for event in patient.get_events(event_type=GLOOKO_CGM_TABLE):
        time = event_time(event)
        value = cgm_value(getattr(event, "cgm_glucose_value_mg_dl", None))
        if time is not None and value is not None:
            readings.add((time.replace(second=0, microsecond=0), value))
    if not readings:
        return None
    by_day: Dict[datetime, List[float]] = {}
    for time, value in readings:
        by_day.setdefault(datetime(time.year, time.month, time.day), []).append(value)
    days = sorted(by_day)
    rows = []
    for day in days:
        v = np.array(by_day[day])
        rows.append([v.mean(), v.min(), v.max(), (v > 250).mean(), (v < 70).mean()])
    return days, np.array(rows, dtype=np.float64)


def first_present(events: Iterable[Any], attr: str) -> Any:
    """Returns the first non-missing value of an attribute across events.

    Args:
        events: Events to search, in order.
        attr: Attribute name.

    Returns:
        The first value that is not None or blank, or None.
    """
    for event in events:
        value = getattr(event, attr, None)
        if value is not None and str(value).strip() != "":
            return value
    return None


def dka_label(patient: Any) -> int:
    """Returns 1 if a patient has any DKA diagnosis code, else 0.

    Looks in ``current_icd10_list`` on every row of the diagnosis table and
    in ``dxcd`` on every row of the base population table.

    Args:
        patient: A :class:`~pyhealth.data.Patient`.

    Returns:
        1 or 0.
    """
    for event in patient.get_events(event_type=DX_TABLE):
        if any(map(is_dka_code, split_codes(getattr(event, "current_icd10_list", None)))):
            return 1
    for event in patient.get_events(event_type=BASEPOP_TABLE):
        if any(map(is_dka_code, split_codes(getattr(event, "dxcd", None)))):
            return 1
    return 0


class DKAPredictionOSF(BaseTask):
    """Patient-level DKA prediction on the OSF HealthCare extract.

    Produces one sample per patient.

    Label:
        1 if any DKA code (E10.1x, E11.1x, E13.1x) appears in
        ``current_icd10_list`` of the diagnosis table or in ``dxcd`` of the
        base population table, otherwise 0.

    Features:
        - ``diagnosis_codes``: ICD-10 codes from every diagnosis-table row,
          each once, in first-seen order, with DKA codes removed.
        - ``ageatencounter``, ``bmi_calc``: from the diagnosis table, 0.0 if
          missing.
        - ``gender``: from the diagnosis table; ``smoking_frequency``: from
          the social history table. ``"<missing>"`` if missing.
        - ``phvalue``, ``a1cvalue``: lab time series ``(timestamps, values)``
          resampled every ``sampling_rate``. Read from the per-panel tables
          ``ritm0187468_json6_labs_ph`` and ``..._a1c`` when loaded, else
          from the wide labs table.
        - ``cgm_daily`` (with ``glucose=True``): one row per day of CGM
          readings from ``dexcom_events`` and ``glooko_cgm``, with the
          columns of :data:`CGM_FEATURES` (mean, min and max in mg/dL, and
          the fractions of readings above 250 and below 70).

    Scalars use the first non-missing value across the patient's rows.

    Exclusions:
        Patients with no diagnosis-table rows, or without at least one valid
        pH **and** one valid A1C result (value and time both parse). With
        ``glucose=True``, also patients with no CGM readings.

    Note:
        Features span the patient's whole record, including results from the
        DKA episode itself (pH is part of the DKA definition), so this task
        measures association, not prediction ahead of time.

    Args:
        sampling_rate: Time step for the pH and A1C series. Defaults to one
            day; hourly steps over years of A1C results make very large
            tensors.
        glucose: Add the ``cgm_daily`` feature, and keep only patients with
            CGM readings.

    Examples:
        >>> from pyhealth.datasets import OSFDKADataset
        >>> from pyhealth.tasks import DKAPredictionOSF
        >>> task = DKAPredictionOSF(glucose=True)
        >>> dataset = OSFDKADataset(root="/path/to/osf_dka_csv",
        ...                         tables=task.tables(),
        ...                         cache_dir="/path/to/protected/cache")
        >>> samples = dataset.set_task(task)
    """

    task_name: str = "DKAPredictionOSF"

    _DX_TABLE: ClassVar[str] = DX_TABLE
    _SOCIAL_TABLE: ClassVar[str] = SOCIAL_TABLE
    _LABS_TABLE: ClassVar[str] = LABS_TABLE
    _BASEPOP_TABLE: ClassVar[str] = BASEPOP_TABLE
    DKA_ICD10_PREFIXES: ClassVar[Tuple[str, ...]] = DKA_ICD10_PREFIXES

    def __init__(
        self, sampling_rate: timedelta = timedelta(days=1), glucose: bool = False
    ) -> None:
        self.sampling_rate = sampling_rate
        self.glucose = glucose
        series = ("timeseries", {"sampling_rate": sampling_rate})
        self.input_schema: Dict[str, Tuple[str, Dict[str, Any]]] = {
            "diagnosis_codes": ("sequence", {}),
            "ageatencounter": ("tensor", {}),
            "bmi_calc": ("tensor", {}),
            "gender": ("sequence", {}),
            "smoking_frequency": ("sequence", {}),
            "phvalue": series,
            "a1cvalue": series,
        }
        if glucose:
            self.input_schema["cgm_daily"] = ("timeseries", {"sampling_rate": timedelta(days=1)})
        self.output_schema: Dict[str, str] = {"label": "binary"}

    def tables(self) -> List[str]:
        """The OSFDKADataset tables this task reads."""
        tables = [DX_TABLE, SOCIAL_TABLE, PH_TABLE, A1C_TABLE, BASEPOP_TABLE]
        return tables + [DEXCOM_TABLE, GLOOKO_CGM_TABLE] if self.glucose else tables

    @staticmethod
    def _lab_series(
        events: List[Any], value_attr: str, time_attr: str
    ) -> Optional[Tuple[List[datetime], np.ndarray]]:
        """Collects one lab's results as a time-sorted ``(times, values)`` pair."""
        points = []
        for event in events:
            value = to_float(getattr(event, value_attr, None))
            time = event_time(event, time_attr)
            if value is not None and time is not None:
                points.append((time, value))
        if not points:
            return None
        points.sort(key=lambda point: point[0])
        times = [time for time, _ in points]
        values = np.array([value for _, value in points], dtype=np.float64)[:, None]
        return times, values

    def __call__(self, patient: Any) -> List[Dict[str, Any]]:
        """Builds the patient's sample.

        Args:
            patient: A :class:`~pyhealth.data.Patient`.

        Returns:
            A list with one sample, or an empty list if the patient is
            excluded.
        """
        dx_events = patient.get_events(event_type=self._DX_TABLE)
        if not dx_events:
            return []

        # Per-panel tables if loaded; the wide labs table has no event time.
        ph_events = patient.get_events(event_type=PH_TABLE)
        a1c_events = patient.get_events(event_type=A1C_TABLE)
        if not ph_events and not a1c_events:
            ph_events = a1c_events = patient.get_events(event_type=self._LABS_TABLE)
        ph = self._lab_series(ph_events, "phvalue", "phresultdt")
        a1c = self._lab_series(a1c_events, "a1cvalue", "a1cresultdt")
        if ph is None or a1c is None:
            return []
        cgm = daily_cgm(patient) if self.glucose else None
        if self.glucose and cgm is None:
            return []

        codes = []
        for event in dx_events:
            codes.extend(split_codes(getattr(event, "current_icd10_list", None)))
        diagnosis_codes = [
            code for code in dict.fromkeys(codes) if not is_dka_code(code)
        ]

        social_events = patient.get_events(event_type=self._SOCIAL_TABLE)
        age = to_float(first_present(dx_events, "ageatencounter"))
        bmi = to_float(first_present(dx_events, "bmi_calc"))
        gender = first_present(dx_events, "gender")
        smoking = first_present(social_events, "smoking_frequency")

        sample = {
            "patient_id": patient.patient_id,
            "record_id": patient.patient_id,
            "diagnosis_codes": diagnosis_codes,
            "ageatencounter": [age if age is not None else 0.0],
            "bmi_calc": [bmi if bmi is not None else 0.0],
            "gender": [str(gender) if gender is not None else MISSING],
            "smoking_frequency": [str(smoking) if smoking is not None else MISSING],
            "phvalue": ph,
            "a1cvalue": a1c,
            "label": dka_label(patient),
            }
        if cgm is not None:
            sample["cgm_daily"] = cgm
        return [sample]


class DKASanityCheckOSF(BaseTask):
    """DKA labels only, for checking the label distribution.

    Uses the same label as :class:`DKAPredictionOSF`, with no exclusions and
    no features: every patient in the loaded tables gets a sample.

    Examples:
        >>> from pyhealth.tasks import DKASanityCheckOSF
        >>> samples = dataset.set_task(DKASanityCheckOSF())
    """

    task_name: str = "DKASanityCheckOSF"

    def __init__(self) -> None:
        self.input_schema: Dict[str, Tuple[str, Dict[str, Any]]] = {}
        self.output_schema: Dict[str, str] = {"label": "binary"}

    def __call__(self, patient: Any) -> List[Dict[str, Any]]:
        """Builds the patient's label-only sample.

        Args:
            patient: A :class:`~pyhealth.data.Patient`.

        Returns:
            A list with one sample.
        """
        return [
            {
                "patient_id": patient.patient_id,
                "record_id": patient.patient_id,
                "label": dka_label(patient),
            }
        ]
