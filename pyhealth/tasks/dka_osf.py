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


def cgm_readings(patient: Any) -> List[Tuple[datetime, float]]:
    """A patient's CGM readings in mg/dL, sorted by time.

    Readings come from Dexcom (``EGV`` events) and Glooko CGM files; a
    reading in both at the same minute counts once.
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
    return sorted(readings)


def dka_rows(patient: Any) -> Tuple[List[Tuple[datetime, str]], int]:
    """The patient's DKA-coded rows, as ``(time, source)`` and an untimed count.

    A diagnosis-table row (source ``"dx"``) counts at its ``first_dx_date``;
    a base-population row (an encounter, source ``"encounter"``) at its
    ``contact_date``.

    Returns:
        The distinct ``(time, source)`` pairs, sorted, and the number of DKA
        rows with no usable time.
    """
    timed, untimed = set(), 0
    for table, attr, source in (
        (DX_TABLE, "current_icd10_list", "dx"),
        (BASEPOP_TABLE, "dxcd", "encounter"),
    ):
        for event in patient.get_events(event_type=table):
            if any(map(is_dka_code, split_codes(getattr(event, attr, None)))):
                time = event_time(event)
                if time is None:
                    untimed += 1
                else:
                    timed.add((time, source))
    return sorted(timed), untimed


def dka_times(patient: Any) -> List[datetime]:
    """Times of the patient's DKA-coded rows, sorted and distinct.

    See :func:`dka_rows`; rows without a time are skipped.
    """
    return sorted({time for time, _ in dka_rows(patient)[0]})


def daily_cgm(patient: Any) -> Optional[Tuple[List[datetime], np.ndarray]]:
    """Summarizes a patient's CGM readings per calendar day.

    Returns:
        ``(days, values)`` with one row per day that has readings and the
        columns of :data:`CGM_FEATURES`, or None if there are no readings.
    """
    readings = cgm_readings(patient)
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


class DKAGlucoseWindowsOSF(BaseTask):
    """Forecasts DKA from recent CGM glucose, in rolling windows.

    For each patient with CGM data, a prediction time is placed at midnight
    every ``stride``. Each prediction time ``t`` gives one sample:

    - Input ``glucose``: hourly (``resolution``) mean CGM glucose over
      ``[t - window, t)``, from Dexcom and Glooko combined, as
      ``{"time": hours since the window start, "values": [steps, 1]}`` with
      NaN for steps without a reading. Nothing at or after ``t`` is used.
    - Label: 1 if the patient's first DKA (see :func:`dka_times`) falls in
      ``(t, t + horizon]``, else 0.

    Censoring:
        - Only prediction times before the patient's first DKA are used, so
          the task predicts a first DKA and no window holds DKA data.
        - Windows with readings in fewer than ``min_coverage`` of their steps
          are skipped.
        - With ``require_follow_up``, a window labelled 0 is kept only if
          the patient has data (a CGM reading or a timed diagnosis or
          encounter) at or after ``t + horizon``, so "no DKA" means "no DKA
          seen during a horizon we observed".

    Views:
        The samples are fixed; a view only decides how ``glucose`` becomes
        model input. Each applies forward fill, then the training mean,
        z-scoring and a missing-value indicator where it imputes or scales.

        - ``"dense"`` (default): a ``[steps, 2]`` tensor with a step mask,
          for the sequence models (RNN, StageNet, Transformer, RETAIN, ...).
        - ``"jagged"``: the same values as a record structure, for RNN_V2.
        - ``"tabular"``: last, mean, minimum and maximum over the window and
          the fraction of steps measured, for tree and linear models.
        - ``"events"``: one coded event per reading, nothing imputed or
          scaled, for the EHR foundation models.

        Choose one with ``view=`` or ``model=``; see :class:`BaseTask`.

    Args:
        window: Length of the glucose input. Defaults to 14 days.
        horizon: How far ahead to look for DKA. Defaults to 30 days.
        stride: Time between prediction times. Defaults to 1 day.
        resolution: Step of the glucose series. Defaults to 1 hour.
        min_coverage: Least fraction of steps with a reading. Defaults to 0.5.
        require_follow_up: See Censoring. Defaults to True.
        **kwargs: ``view``, ``model`` or ``view_overrides``, passed to
            :class:`BaseTask`.

    Examples:
        >>> from pyhealth.datasets import OSFDKADataset
        >>> from pyhealth.models import RNN
        >>> from pyhealth.tasks import DKAGlucoseWindowsOSF
        >>> task = DKAGlucoseWindowsOSF()
        >>> dataset = OSFDKADataset(root="/path/to/osf_dka_csv", tables=task.tables(),
        ...                         cache_dir="/path/to/protected/cache")
        >>> samples = dataset.set_task(task)
        >>> model = RNN(dataset=samples)
        >>> from pyhealth.models import StageNet
        >>> samples = dataset.set_task(DKAGlucoseWindowsOSF(model=StageNet))
    """

    task_name: str = "DKAGlucoseWindowsOSF"

    views: ClassVar[Dict[str, Dict[str, Any]]] = {
        "dense": {
            "glucose": (
                "dense_series",
                {"forward_fill": True, "normalize": True, "missing_indicator": True},
            ),
        },
        "jagged": {
            "glucose": (
                "jagged",
                {
                    "levels": [
                        {
                            "ordering": "series",
                            "values": [1],
                            "impute": [
                                {"method": "forward_fill"},
                                {"method": "mean", "by_dims": ()},
                                {"method": "zero"},
                            ],
                            "normalize": {"method": "zscore"},
                            "missing_indicator": True,
                        }
                    ]
                },
            ),
        },
        "tabular": {
            "glucose": ("tabular_series", {"forward_fill": True, "normalize": True}),
        },
        "events": {
            "glucose": (
                "event_stream",
                {"names": ["glucose"], "codes": {}, "units": {"glucose": "mg/dL"}},
            ),
        },
    }
    default_view: ClassVar[str] = "dense"
    output_schema: Dict[str, str] = {"label": "binary"}

    def __init__(
        self,
        window: timedelta = timedelta(days=14),
        horizon: timedelta = timedelta(days=30),
        stride: timedelta = timedelta(days=1),
        resolution: timedelta = timedelta(hours=1),
        min_coverage: float = 0.5,
        require_follow_up: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if window % resolution or window <= timedelta(0):
            raise ValueError("window must be a positive multiple of resolution")
        self.window = window
        self.horizon = horizon
        self.stride = stride
        self.resolution = resolution
        self.min_coverage = min_coverage
        self.require_follow_up = require_follow_up
        self.steps = window // resolution
        step_hours = resolution / timedelta(hours=1)
        self._times = [float(k * step_hours) for k in range(self.steps)]

    def tables(self) -> List[str]:
        """The OSFDKADataset tables this task reads."""
        return [DX_TABLE, BASEPOP_TABLE, DEXCOM_TABLE, GLOOKO_CGM_TABLE]

    def _binned(self, readings: List[Tuple[datetime, float]]) -> Tuple[np.ndarray, np.ndarray]:
        """Mean reading per ``resolution`` step, as (step starts, means)."""
        origin = readings[0][0].replace(hour=0, minute=0)
        index = np.array([(time - origin) // self.resolution for time, _ in readings])
        values = np.array([value for _, value in readings])
        steps, inverse = np.unique(index, return_inverse=True)
        means = np.bincount(inverse, weights=values) / np.bincount(inverse)
        starts = np.array([origin + int(k) * self.resolution for k in steps], dtype=object)
        return starts, means

    def __call__(self, patient: Any) -> List[Dict[str, Any]]:
        """Builds one sample per usable prediction time.

        Args:
            patient: A :class:`~pyhealth.data.Patient`.

        Returns:
            Samples with ``patient_id``, ``record_id`` (patient and
            prediction date), ``glucose`` and ``label``.
        """
        readings = cgm_readings(patient)
        if not readings:
            return []
        dkas = dka_times(patient)
        first_dka = dkas[0] if dkas else None
        starts, means = self._binned(readings)

        last_seen = readings[-1][0]
        for table in (DX_TABLE, BASEPOP_TABLE):
            for event in patient.get_events(event_type=table):
                time = event_time(event)
                if time is not None and time > last_seen:
                    last_seen = time

        day = datetime(readings[0][0].year, readings[0][0].month, readings[0][0].day)
        t = day + self.window
        stop = min(last_seen, first_dka) if first_dka else last_seen
        samples = []
        while t <= stop:
            if first_dka is not None and t >= first_dka:
                break
            lo = np.searchsorted(starts, t - self.window)
            hi = np.searchsorted(starts, t)
            if hi - lo >= self.min_coverage * self.steps:
                label = int(first_dka is not None and t < first_dka <= t + self.horizon)
                if label or not self.require_follow_up or last_seen >= t + self.horizon:
                    values = np.full((self.steps, 1), np.nan)
                    step = [(start - (t - self.window)) // self.resolution for start in starts[lo:hi]]
                    values[step, 0] = means[lo:hi]
                    samples.append({
                        "patient_id": patient.patient_id,
                        "record_id": f"{patient.patient_id}_{t:%Y%m%d}",
                        "glucose": {"time": list(self._times), "values": values},
                        "label": label,
                    })
            t += self.stride
        return samples


class DKACohortOSF(BaseTask):
    """One sample per patient describing their CGM data and DKA timing.

    For cohort statistics, not for training: it explains how many patients
    and DKA episodes :class:`DKAGlucoseWindowsOSF` can use, and where the
    rest are lost. :func:`summarize_cohort` turns the samples into counts.

    Each sample holds ``label`` (any DKA code, as in :class:`DKASanityCheckOSF`)
    and these plain fields, all counts or durations, no dates:

    - ``dexcom_rows``: Dexcom rows of any kind; ``dexcom_readings`` and
      ``glooko_readings``: CGM readings per source; ``cgm_readings``: both
      combined, one per minute; ``cgm_days``: days with a reading;
      ``cgm_span_days``: first to last reading.
    - ``ehr_rows``: diagnosis and encounter rows.
    - ``dka_dx``, ``dka_encounter``: timed DKA rows per source;
      ``dka_untimed``: DKA rows with no time.
    - ``dka_before_cgm``, ``dka_during_cgm``, ``dka_after_cgm``: distinct DKA
      times relative to the span of CGM readings.
    - ``first_dka``: where the first DKA falls: ``"none"``, ``"untimed"``,
      ``"no_cgm"``, ``"before_cgm"``, ``"during_cgm"`` or ``"after_cgm"``.
    - ``days_first_dka_to_cgm``: CGM start minus first DKA, in days.
    - ``dka_usable``: DKA times with at least one prediction time in the
      ``horizon`` before them whose ``window`` has ``min_coverage``;
      ``first_dka_usable``: whether the first DKA is one.
    - ``positive_windows_first``: the positive windows
      :class:`DKAGlucoseWindowsOSF` makes with the same settings (first DKA
      only); ``positive_windows_any``: prediction times with any DKA in
      their horizon, an upper bound if later DKAs were used too.

    Args:
        window: Length of the glucose input. Defaults to 14 days.
        horizon: How far ahead to look for DKA. Defaults to 30 days.
        resolution: Step of the glucose series. Defaults to 1 hour.
        min_coverage: Least fraction of steps with a reading. Defaults to 0.5.
        cgm_only: Keep only patients with CGM readings. Defaults to False,
            so DKA rates with and without CGM can be compared.

    Examples:
        >>> from pyhealth.tasks import DKACohortOSF
        >>> from pyhealth.tasks.dka_osf import summarize_cohort
        >>> task = DKACohortOSF()
        >>> samples = dataset.set_task(task)
        >>> summarize_cohort(samples)
    """

    task_name: str = "DKACohortOSF"

    def __init__(
        self,
        window: timedelta = timedelta(days=14),
        horizon: timedelta = timedelta(days=30),
        resolution: timedelta = timedelta(hours=1),
        min_coverage: float = 0.5,
        cgm_only: bool = False,
    ) -> None:
        self.window = window
        self.horizon = horizon
        self.resolution = resolution
        self.min_coverage = min_coverage
        self.cgm_only = cgm_only
        self.input_schema: Dict[str, Tuple[str, Dict[str, Any]]] = {}
        self.output_schema: Dict[str, str] = {"label": "binary"}

    def tables(self) -> List[str]:
        """The same tables as :class:`DKAGlucoseWindowsOSF`, so caches are shared."""
        return [DX_TABLE, BASEPOP_TABLE, DEXCOM_TABLE, GLOOKO_CGM_TABLE]

    def _usable_times(
        self, starts: np.ndarray, earliest: datetime, dka: datetime
    ) -> List[datetime]:
        """Prediction times (midnights from ``earliest``) in ``[dka - horizon, dka)``
        whose window has coverage, as :class:`DKAGlucoseWindowsOSF` places them."""
        need = self.min_coverage * (self.window // self.resolution)
        first = max(dka - self.horizon, earliest)
        t = datetime(first.year, first.month, first.day)
        if t < first:
            t += timedelta(days=1)
        times = []
        while t < dka:
            lo = np.searchsorted(starts, t - self.window)
            hi = np.searchsorted(starts, t)
            if hi - lo >= need:
                times.append(t)
            t += timedelta(days=1)
        return times

    def __call__(self, patient: Any) -> List[Dict[str, Any]]:
        """Builds the patient's cohort sample.

        Args:
            patient: A :class:`~pyhealth.data.Patient`.

        Returns:
            A list with one sample, or none with ``cgm_only`` and no CGM.
        """
        dexcom = patient.get_events(event_type=DEXCOM_TABLE)
        dexcom_readings = sum(
            1 for e in dexcom
            if str(getattr(e, "event_kind", "") or "").strip().upper() == "EGV"
            and cgm_value(getattr(e, "glucose_mg_dl", None)) is not None
        )
        glooko_readings = sum(
            1 for e in patient.get_events(event_type=GLOOKO_CGM_TABLE)
            if cgm_value(getattr(e, "cgm_glucose_value_mg_dl", None)) is not None
        )
        readings = cgm_readings(patient)
        if self.cgm_only and not readings:
            return []
        rows, untimed = dka_rows(patient)
        times = sorted({time for time, _ in rows})
        sample: Dict[str, Any] = {
            "patient_id": patient.patient_id,
            "record_id": patient.patient_id,
            "label": dka_label(patient),
            "dexcom_rows": len(dexcom),
            "dexcom_readings": dexcom_readings,
            "glooko_readings": glooko_readings,
            "cgm_readings": len(readings),
            "cgm_days": len({(t.year, t.month, t.day) for t, _ in readings}),
            "cgm_span_days": 0.0,
            "ehr_rows": sum(
                len(patient.get_events(event_type=table)) for table in (DX_TABLE, BASEPOP_TABLE)
            ),
            "dka_dx": sum(1 for _, source in rows if source == "dx"),
            "dka_encounter": sum(1 for _, source in rows if source == "encounter"),
            "dka_untimed": untimed,
            "dka_before_cgm": 0,
            "dka_during_cgm": 0,
            "dka_after_cgm": 0,
            "first_dka": "none" if not times and not untimed else "untimed",
            "days_first_dka_to_cgm": None,
            "dka_usable": 0,
            "first_dka_usable": False,
            "positive_windows_first": 0,
            "positive_windows_any": 0,
        }
        if not readings:
            if times:
                sample["first_dka"] = "no_cgm"
            return [sample]

        start, end = readings[0][0], readings[-1][0]
        day = timedelta(days=1)
        sample["cgm_span_days"] = (end - start) / day
        sample["dka_before_cgm"] = sum(1 for t in times if t < start)
        sample["dka_during_cgm"] = sum(1 for t in times if start <= t <= end)
        sample["dka_after_cgm"] = sum(1 for t in times if t > end)
        if times:
            first = times[0]
            sample["first_dka"] = (
                "before_cgm" if first < start else "during_cgm" if first <= end else "after_cgm"
            )
            sample["days_first_dka_to_cgm"] = (start - first) / day
            # Hourly step starts, as DKAGlucoseWindowsOSF bins them.
            origin = start.replace(hour=0, minute=0)
            steps = sorted({(t - origin) // self.resolution for t, _ in readings})
            starts = np.array([origin + k * self.resolution for k in steps], dtype=object)
            earliest = origin + self.window
            usable = [self._usable_times(starts, earliest, t) for t in times]
            sample["dka_usable"] = sum(1 for u in usable if u)
            sample["first_dka_usable"] = bool(usable[0])
            sample["positive_windows_first"] = len(usable[0])
            sample["positive_windows_any"] = len({t for u in usable for t in u})
        return [sample]


def _median(values: List[float]) -> Optional[float]:
    return float(np.median(values)) if values else None


def summarize_cohort(samples: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Counts across :class:`DKACohortOSF` samples, for reports.

    Every value is a count, a median or ``None``: nothing identifies a
    patient. Keys go from the whole cohort, to CGM patients, to their DKA
    episodes, to the windows a model can learn from.

    Args:
        samples: :class:`DKACohortOSF` samples, raw or from ``set_task``.

    Returns:
        An ordered mapping of statistic name to value.
    """
    rows = list(samples)

    def label(s: Dict[str, Any]) -> int:
        value = s["label"]
        return int(value.item() if hasattr(value, "item") else value)

    cgm = [s for s in rows if s["cgm_readings"]]
    no_cgm = [s for s in rows if not s["cgm_readings"]]
    cgm_dka = [s for s in cgm if label(s)]
    timing = {key: 0 for key in ("before_cgm", "during_cgm", "after_cgm", "untimed")}
    for s in cgm_dka:
        if s["first_dka"] in timing:
            timing[s["first_dka"]] += 1
    before = [s["days_first_dka_to_cgm"] for s in cgm_dka if s["first_dka"] == "before_cgm"]
    return {
        "patients": len(rows),
        "patients_with_cgm": len(cgm),
        "cgm_dexcom_only": sum(1 for s in cgm if s["dexcom_readings"] and not s["glooko_readings"]),
        "cgm_glooko_only": sum(1 for s in cgm if s["glooko_readings"] and not s["dexcom_readings"]),
        "cgm_both_sources": sum(1 for s in cgm if s["dexcom_readings"] and s["glooko_readings"]),
        "dexcom_rows_but_no_readings": sum(
            1 for s in rows if s["dexcom_rows"] and not s["dexcom_readings"]
        ),
        "cgm_patients_without_ehr_rows": sum(1 for s in cgm if not s["ehr_rows"]),
        "median_cgm_days": _median([s["cgm_days"] for s in cgm]),
        "median_cgm_span_days": _median([s["cgm_span_days"] for s in cgm]),
        "dka_patients": sum(map(label, rows)),
        "dka_patients_with_cgm": len(cgm_dka),
        "dka_patients_without_cgm": sum(map(label, no_cgm)),
        "patients_without_cgm": len(no_cgm),
        "cgm_dka_first_before_cgm": timing["before_cgm"],
        "cgm_dka_first_during_cgm": timing["during_cgm"],
        "cgm_dka_first_after_cgm": timing["after_cgm"],
        "cgm_dka_untimed_only": timing["untimed"],
        "median_days_first_dka_before_cgm": _median(before),
        "cgm_dka_rows_from_dx": sum(s["dka_dx"] for s in cgm_dka),
        "cgm_dka_rows_from_encounters": sum(s["dka_encounter"] for s in cgm_dka),
        "cgm_patients_with_dka_during_cgm": sum(1 for s in cgm if s["dka_during_cgm"]),
        "dka_times_during_cgm": sum(s["dka_during_cgm"] for s in cgm),
        "patients_first_dka_usable": sum(1 for s in cgm if s["first_dka_usable"]),
        "patients_any_dka_usable": sum(1 for s in cgm if s["dka_usable"]),
        "dka_times_usable": sum(s["dka_usable"] for s in cgm),
        "positive_windows_first_dka": sum(s["positive_windows_first"] for s in cgm),
        "positive_windows_any_dka": sum(s["positive_windows_any"] for s in cgm),
    }


def _cgm_expr(column: str) -> "pl.Expr":
    """A CGM cell as mg/dL in Polars, as :func:`cgm_value` reads it."""
    import polars as pl

    text = pl.col(column).cast(pl.String).str.strip_chars()
    lower = text.str.to_lowercase()
    number = text.str.strip_chars_start("<>=").str.strip_chars().cast(pl.Float64, strict=False)
    value = (
        pl.when(lower == "low").then(pl.lit(_CGM_WORDS["low"]))
        .when(lower == "high").then(pl.lit(_CGM_WORDS["high"]))
        .otherwise(number)
    )
    return pl.when(value.is_nan()).then(None).otherwise(value)


def cgm_frame(patient: Any) -> "pl.DataFrame":
    """A patient's CGM readings as a Polars frame: ``timestamp``, ``value``.

    The same readings as :func:`cgm_readings` (Dexcom ``EGV`` events and
    Glooko CGM rows, one per minute and value, ``Low``/``High`` as 40/400),
    sorted by time, but computed on the patient's tables in Polars instead
    of building an event object per reading, which matters with years of
    5-minute readings. Patient objects without DataFrame access fall back to
    :func:`cgm_readings`.
    """
    import polars as pl

    empty = pl.DataFrame(schema={"timestamp": pl.Datetime("ms"), "value": pl.Float64})
    try:
        dexcom = patient.get_events(event_type=DEXCOM_TABLE, return_df=True)
        glooko = patient.get_events(event_type=GLOOKO_CGM_TABLE, return_df=True)
    except TypeError:  # a patient object without DataFrame access
        readings = cgm_readings(patient)
        if not readings:
            return empty
        return pl.DataFrame({"timestamp": [t for t, _ in readings],
                             "value": [float(v) for _, v in readings]},
                            schema={"timestamp": pl.Datetime("ms"), "value": pl.Float64})
    frames = []
    kind, glucose = f"{DEXCOM_TABLE}/event_kind", f"{DEXCOM_TABLE}/glucose_mg_dl"
    if dexcom.height and kind in dexcom.columns and glucose in dexcom.columns:
        frames.append(
            dexcom.filter(pl.col(kind).cast(pl.String).str.strip_chars().str.to_uppercase() == "EGV")
            .select(pl.col("timestamp").cast(pl.Datetime("ms")), _cgm_expr(glucose).alias("value"))
        )
    glucose = f"{GLOOKO_CGM_TABLE}/cgm_glucose_value_mg_dl"
    if glooko.height and glucose in glooko.columns:
        frames.append(glooko.select(pl.col("timestamp").cast(pl.Datetime("ms")),
                                    _cgm_expr(glucose).alias("value")))
    if not frames:
        return empty
    return (
        pl.concat(frames)
        .drop_nulls()
        .with_columns(pl.col("timestamp").dt.truncate("1m"))
        .unique(["timestamp", "value"])
        .sort(["timestamp", "value"])
    )


def binned_cgm(
    patient: Any, resolution: timedelta = timedelta(hours=1)
) -> Tuple[List[datetime], np.ndarray]:
    """Mean CGM reading per ``resolution`` step, from Dexcom and Glooko.

    Uses :func:`cgm_frame`. Steps start at multiples of ``resolution`` from
    midnight, so ``resolution`` must divide a day.

    Returns:
        ``(step starts, means)``, sorted, both empty without readings.
    """
    if timedelta(days=1) % resolution:
        raise ValueError("resolution must divide a day")
    import polars as pl

    frame = cgm_frame(patient)
    if not frame.height:
        return [], np.array([])
    step = f"{int(resolution.total_seconds())}s"
    binned = (
        frame.group_by(pl.col("timestamp").dt.truncate(step).alias("start"))
        .agg(pl.col("value").mean())
        .sort("start")
    )
    return binned["start"].to_list(), binned["value"].to_numpy()


class DKAGlucoseClassificationOSF(BaseTask):
    """Classifies CGM segments by whether the patient has DKA.

    Signal classification, not forecasting: each patient's CGM record is cut
    into consecutive, non-overlapping segments of ``window``, and every
    segment takes the patient's label.

    - Input ``glucose``: mean CGM glucose per ``resolution`` step (hourly by
      default) over the segment, from Dexcom and Glooko combined, as
      ``{"time": hours since the segment start, "values": [steps, 1]}`` with
      NaN for steps without a reading. The same input as
      :class:`DKAGlucoseWindowsOSF`, so the same views and models apply.
    - Label: 1 if the patient has any DKA code (see :func:`dka_label`), else 0.

    Exclusions:
        - Segments with readings in fewer than ``min_coverage`` of their steps.
        - Segments that overlap ``exclude`` either side of any dated DKA, so
          the glucose of the episode itself can't give the label away.
        - With ``max_segments``, a patient keeps at most that many segments,
          spread evenly over their record, so heavy CGM users don't dominate.

    Class weighting:
        ``pos_weight="balanced"`` (the default) weights positive segments by
        negatives / positives in the training split, in the loss. Pass a
        number to fix it, or None for an unweighted loss. Weighting shifts the
        predicted probabilities, so check calibration before reading them as
        risks.

    This measures association between glucose patterns and DKA history: a
    segment may come before or after the patient's DKA. Split by patient
    (e.g. :class:`~pyhealth.datasets.PatientSplit`), since one patient's
    segments are alike.

    Args:
        window: Segment length. Defaults to 14 days.
        resolution: Step of the glucose series; must divide a day. Defaults
            to 1 hour.
        min_coverage: Least fraction of steps with a reading. Defaults to 0.5.
        exclude: Time either side of each DKA to leave out. Defaults to 14
            days; ``timedelta(0)`` keeps everything.
        max_segments: Most segments per patient, or None for all.
        pos_weight: Positive-class weight in the loss: ``"balanced"``, a
            number or None.
        **kwargs: ``view``, ``model`` or ``view_overrides``, passed to
            :class:`BaseTask`.

    Examples:
        >>> from pyhealth.datasets import OSFDKADataset, PatientSplit
        >>> from pyhealth.models import RNN
        >>> from pyhealth.tasks import DKAGlucoseClassificationOSF
        >>> task = DKAGlucoseClassificationOSF(model=RNN)
        >>> dataset = OSFDKADataset(root="/path/to/osf_dka_csv", tables=task.tables(),
        ...                         cache_dir="/path/to/protected/cache")
        >>> train, val, test = dataset.set_task(task, split=PatientSplit())
    """

    task_name: str = "DKAGlucoseClassificationOSF"
    views: ClassVar[Dict[str, Dict[str, Any]]] = DKAGlucoseWindowsOSF.views
    default_view: ClassVar[str] = "dense"

    def __init__(
        self,
        window: timedelta = timedelta(days=14),
        resolution: timedelta = timedelta(hours=1),
        min_coverage: float = 0.5,
        exclude: timedelta = timedelta(days=14),
        max_segments: Optional[int] = None,
        pos_weight: Any = "balanced",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if window % resolution or window <= timedelta(0):
            raise ValueError("window must be a positive multiple of resolution")
        if timedelta(days=1) % resolution:
            raise ValueError("resolution must divide a day")
        self.window = window
        self.resolution = resolution
        self.min_coverage = min_coverage
        self.exclude = exclude
        self.max_segments = max_segments
        self.pos_weight = pos_weight
        self.output_schema: Dict[str, Any] = {
            "label": "binary" if pos_weight is None else ("binary", {"pos_weight": pos_weight})
        }
        self.steps = window // resolution
        step_hours = resolution / timedelta(hours=1)
        self._times = [float(k * step_hours) for k in range(self.steps)]

    def tables(self) -> List[str]:
        """The same tables as :class:`DKAGlucoseWindowsOSF`, so caches are shared."""
        return [DX_TABLE, BASEPOP_TABLE, DEXCOM_TABLE, GLOOKO_CGM_TABLE]

    def segments(
        self, patient: Any
    ) -> Tuple[List[Tuple[datetime, int, int]], List[datetime], np.ndarray]:
        """The patient's usable segments.

        Returns:
            ``(segments, starts, means)``: each segment as ``(start, lo, hi)``,
            where ``starts[lo:hi]`` and ``means[lo:hi]`` are its steps from
            :func:`binned_cgm`.
        """
        starts, means = binned_cgm(patient, self.resolution)
        if not starts:
            return [], starts, means
        dkas = dka_times(patient)
        starts_arr = np.array(starts, dtype=object)
        first, last = starts[0], starts[-1]
        t = datetime(first.year, first.month, first.day)
        need = self.min_coverage * self.steps
        segments = []
        while t <= last:
            end = t + self.window
            near_dka = any(t - self.exclude <= d < end + self.exclude for d in dkas)
            lo = np.searchsorted(starts_arr, t)
            hi = np.searchsorted(starts_arr, end)
            if not near_dka and hi - lo >= need:
                segments.append((t, lo, hi))
            t = end
        if self.max_segments is not None and len(segments) > self.max_segments:
            keep = np.linspace(0, len(segments) - 1, self.max_segments).round().astype(int)
            segments = [segments[i] for i in sorted(set(keep))]
        return segments, starts, means

    def __call__(self, patient: Any) -> List[Dict[str, Any]]:
        """Builds one sample per usable segment.

        Args:
            patient: A :class:`~pyhealth.data.Patient`.

        Returns:
            Samples with ``patient_id``, ``record_id`` (patient and segment
            start date), ``glucose`` and ``label``.
        """
        segments, starts, means = self.segments(patient)
        if not segments:
            return []
        label = dka_label(patient)
        samples = []
        for t, lo, hi in segments:
            values = np.full((self.steps, 1), np.nan)
            step = [(s - t) // self.resolution for s in starts[lo:hi]]
            values[step, 0] = means[lo:hi]
            samples.append({
                "patient_id": patient.patient_id,
                "record_id": f"{patient.patient_id}_{t:%Y%m%d}",
                "glucose": {"time": list(self._times), "values": values},
                "label": label,
            })
        return samples
