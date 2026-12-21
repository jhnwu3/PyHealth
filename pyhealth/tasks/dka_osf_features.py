"""EHR and insulin features for OSF CGM segments, and an audit of their coverage.

The features describe a patient *as of* one CGM segment: hourly insulin and
carbs inside it, and the latest A1C, BMI, conditions and social history before
its end. The audit counts how often each one is there, for patients with and
without DKA, before a model is trained on them.
"""

from datetime import datetime, timedelta
from typing import (
    Any,
    Callable,
    ClassVar,
    Dict,
    Iterable,
    List,
    NamedTuple,
    Optional,
    Sequence,
    Set,
    Tuple,
)

import numpy as np

from .base_task import BaseTask
from .dka_osf import (
    A1C_TABLE,
    BASEPOP_TABLE,
    DEXCOM_TABLE,
    DX_TABLE,
    GLOOKO_CGM_TABLE,
    SOCIAL_TABLE,
    DKAGlucoseClassificationOSF,
    dka_label,
    dka_times,
    event_time,
    first_present,
    is_dka_code,
    parse_datetime,
    split_codes,
    to_float,
)

# Everything the audit and the multimodal task read. The event cache is keyed
# by the table list, so sharing one list means building that cache once.
FEATURE_TABLES = (
    DX_TABLE,
    SOCIAL_TABLE,
    A1C_TABLE,
    BASEPOP_TABLE,
    DEXCOM_TABLE,
    GLOOKO_CGM_TABLE,
    "glooko_bolus",
    "glooko_basal",
    "glooko_manual_insulin",
    "glooko_carbs",
    "glooko_food",
)

# (table, column) pairs that hold an insulin dose or a carb amount.
INSULIN_COLUMNS = (
    (DEXCOM_TABLE, "insulin_u"),
    ("glooko_bolus", "insulin_delivered_u"),
    ("glooko_basal", "insulin_delivered_u"),
    ("glooko_basal", "rate"),
    ("glooko_manual_insulin", "value"),
)
CARB_COLUMNS = (
    (DEXCOM_TABLE, "carbs_g"),
    ("glooko_bolus", "carbs_input_g"),
    ("glooko_carbs", "carbs_g"),
    ("glooko_food", "carbs_g"),
)

# Chronic condition groups, by ICD-10 prefix without the dot. Acute codes seen
# with DKA (acidosis, dehydration, hyperglycemia, acute kidney injury) are in
# none of them.
CONDITION_GROUPS: Dict[str, Tuple[str, ...]] = {
    "type 1 diabetes": ("E10",),
    "type 2 diabetes": ("E11",),
    "other diabetes": ("E08", "E09", "E13"),
    "depression or anxiety": ("F32", "F33", "F40", "F41"),
    "eating disorder": ("F50",),
    "substance use": tuple(f"F{n}" for n in range(10, 20)),
    "hypertension": ("I10", "I11", "I12", "I13"),
    "high cholesterol": ("E78",),
    "chronic kidney disease": ("N18",),
    "thyroid disease": ("E03", "E05", "E06"),
    "celiac disease": ("K900",),
    "gastroparesis": ("K3184",),
    "cystic fibrosis": ("E84",),
}
DIABETES_TYPES = ("type 1 diabetes", "type 2 diabetes", "other diabetes")

#: Per-segment features the audit counts, with what "present" means.
SEGMENT_FEATURES: Dict[str, str] = {
    "insulin_any": "insulin logged at all in the segment",
    "insulin_half_days": "insulin logged on half its days",
    "carbs_any": "carbs logged at all in the segment",
    "carbs_half_days": "carbs logged on half its days",
    "a1c": "A1C in the look-back",
    "a1c_no_dka_rule": "A1C, keeping results near a DKA",
    "bmi": "BMI in the look-back",
    "any_diagnosis": "any diagnosis so far",
    "diabetes_type": "diabetes type so far",
    "smoking": "smoking status so far",
    "alcohol": "alcohol use so far",
    "age": "birth date",
    "sex": "sex",
    "race": "race (subgroup checks only)",
    "insurance": "insurance (subgroup checks only)",
}


def _filled(value: Any) -> bool:
    return value is not None and str(value).strip() != ""


def condition_groups(codes: Iterable[str]) -> Set[str]:
    """The :data:`CONDITION_GROUPS` that ICD-10 codes fall in.

    DKA codes are skipped, so ``E10.10`` alone doesn't give a diabetes type.
    """
    found = set()
    for code in codes:
        if is_dka_code(code):
            continue
        text = str(code).replace(".", "").strip().upper()
        found.update(name for name, prefixes in CONDITION_GROUPS.items()
                     if text.startswith(prefixes))
    return found


class Measurement(NamedTuple):
    """A value and when it was recorded; ``safe`` is False near a DKA."""

    time: datetime
    value: Any
    safe: bool


def latest(
    rows: Iterable[Measurement],
    end: datetime,
    lookback: Optional[timedelta] = None,
    near_dka: bool = False,
) -> Any:
    """The newest value recorded before ``end``, or None.

    Args:
        rows: Measurements in any order.
        end: Only rows before this time count.
        lookback: Ignore rows older than this; None for no limit.
        near_dka: Also use rows recorded near a DKA.
    """
    usable = [
        r for r in rows
        if r.time < end and (lookback is None or r.time >= end - lookback)
        and (r.safe or near_dka)
    ]
    return max(usable, key=lambda r: r.time).value if usable else None


class PatientFeatures:
    """One patient's EHR rows and insulin log, ready to look up by segment.

    A row is unsafe, and left out of the features, if it is within
    ``exclude`` of a dated DKA or belongs to an encounter with a DKA code.

    Args:
        patient: A :class:`~pyhealth.data.Patient`.
        exclude: Time either side of each DKA to leave out.
    """

    def __init__(self, patient: Any, exclude: timedelta) -> None:
        dx = patient.get_events(event_type=DX_TABLE)
        social = patient.get_events(event_type=SOCIAL_TABLE)
        base = patient.get_events(event_type=BASEPOP_TABLE)
        dkas = dka_times(patient)
        dka_encounters = {
            str(e.pat_enc_csn_id).strip()
            for events, column in ((dx, "current_icd10_list"), (base, "dxcd"))
            for e in events
            if _filled(getattr(e, "pat_enc_csn_id", None))
            and any(map(is_dka_code, split_codes(getattr(e, column, None))))
        }

        def collect(
            events: List[Any], column: str, read: Callable[[Any], Any],
            encounter: str = "pat_enc_csn_id",
        ) -> List[Measurement]:
            rows = []
            for event in events:
                time, value = event_time(event), read(getattr(event, column, None))
                if time is None or value is None:
                    continue
                safe = (
                    str(getattr(event, encounter, None)).strip() not in dka_encounters
                    and not any(abs(time - d) <= exclude for d in dkas)
                )
                rows.append(Measurement(time, value, safe))
            return rows

        def number(low: float, high: float) -> Callable[[Any], Optional[float]]:
            def read(value: Any) -> Optional[float]:
                x = to_float(value)
                return x if x is not None and low <= x <= high else None
            return read

        def text(value: Any) -> Optional[str]:
            return str(value).strip() if _filled(value) else None

        self.a1c = collect(
            patient.get_events(event_type=A1C_TABLE), "a1cvalue", number(3, 25), "a1ccsn")
        bmi = number(10, 100)
        self.bmi = (collect(dx, "bmi_calc", bmi) + collect(social, "bmi_calc", bmi)
                    + collect(base, "bmi_calc", bmi))
        codes = lambda value: split_codes(value) or None  # noqa: E731
        self.codes = collect(dx, "current_icd10_list", codes) + collect(base, "dxcd", codes)
        self.smoking = (collect(social, "smoking_frequency", text)
                        + collect(social, "is_tobacco_user", text))
        self.alcohol = collect(social, "alcohol_frequency", text)
        ehr = [*dx, *base, *social]

        def ever(column: str) -> bool:
            return any(_filled(getattr(e, column, None)) for e in ehr)

        self.fixed = {"age": ever("birth_date"), "sex": ever("gender"),
                      "race": ever("pt_race"), "insurance": ever("payor_name")}
        self.birth = parse_datetime(first_present(ehr, "birth_date"))
        gender = str(first_present(ehr, "gender") or "").strip().upper()
        #: 1.0 female, 0.0 male, None if missing or neither.
        self.female = {"F": 1.0, "M": 0.0}.get(gender[:1])
        self.insulin_days = _logged_days(patient, INSULIN_COLUMNS)
        self.carb_days = _logged_days(patient, CARB_COLUMNS)

    def codes_before(self, end: datetime) -> List[str]:
        """Every safe diagnosis code recorded before ``end``."""
        return [c for row in self.codes if row.safe and row.time < end for c in row.value]


def _logged_days(patient: Any, columns: Iterable[Tuple[str, str]]) -> Set[datetime]:
    """Midnights of the days with an amount above zero in any of the columns.

    Works in Polars: the Dexcom table has a row per reading.
    """
    import polars as pl

    days: Set[datetime] = set()
    for table, column in columns:
        frame = patient.get_events(event_type=table, return_df=True)
        name = f"{table}/{column}"
        if not frame.height or name not in frame.columns:
            continue
        amount = pl.col(name).cast(pl.String).str.strip_chars().cast(pl.Float64, strict=False)
        logged = frame.filter((amount > 0) & amount.is_finite() & pl.col("timestamp").is_not_null())
        days.update(logged["timestamp"].dt.truncate("1d").unique().to_list())
    return days


class DKAFeatureAuditOSF(BaseTask):
    """Counts which EHR and insulin features each CGM segment would have.

    Run it before training on those features. A feature that few segments have
    is not worth adding, and one that is present much more often for patients
    with DKA (or without) gives the label away by its absence alone.

    The segments are those of :class:`DKAGlucoseClassificationOSF` with the
    same settings. There is one sample per patient with at least one segment:
    ``label``, ``segments`` (how many), ``present`` (segments that have each
    of :data:`SEGMENT_FEATURES`) and ``conditions`` (the
    :data:`CONDITION_GROUPS` known by the last segment). No dates or values.

    Args:
        window: Segment length. Defaults to 14 days.
        exclude: Time either side of each DKA to leave out, for segments and
            for EHR rows. Defaults to 14 days.
        max_segments: Most segments per patient. Defaults to 8.
        a1c_lookback: Oldest A1C to use, before the segment's end. Defaults
            to 180 days.
        bmi_lookback: Oldest BMI to use. Defaults to 365 days.

    Examples:
        >>> from pyhealth.tasks import DKAFeatureAuditOSF
        >>> from pyhealth.tasks.dka_osf_features import summarize_feature_audit
        >>> task = DKAFeatureAuditOSF()
        >>> dataset = OSFDKADataset(root="/path/to/osf_dka_csv", tables=task.tables(),
        ...                         cache_dir="/path/to/protected/cache")
        >>> summarize_feature_audit(dataset.set_task(task))
    """

    task_name: str = "DKAFeatureAuditOSF"

    def __init__(
        self,
        window: timedelta = timedelta(days=14),
        exclude: timedelta = timedelta(days=14),
        max_segments: Optional[int] = 8,
        a1c_lookback: timedelta = timedelta(days=180),
        bmi_lookback: timedelta = timedelta(days=365),
    ) -> None:
        self.window = window
        self.exclude = exclude
        self.max_segments = max_segments
        self.a1c_lookback = a1c_lookback
        self.bmi_lookback = bmi_lookback
        self.input_schema: Dict[str, Any] = {}
        self.output_schema: Dict[str, str] = {"label": "binary"}

    def tables(self) -> List[str]:
        """:data:`FEATURE_TABLES`."""
        return list(FEATURE_TABLES)

    def __call__(self, patient: Any) -> List[Dict[str, Any]]:
        """Builds the patient's audit sample, or none without a segment."""
        segments, _, _ = DKAGlucoseClassificationOSF(
            window=self.window, exclude=self.exclude, max_segments=self.max_segments
        ).segments(patient)
        if not segments:
            return []
        features = PatientFeatures(patient, self.exclude)
        half = (self.window / timedelta(days=1)) / 2
        present = dict.fromkeys(SEGMENT_FEATURES, 0)
        for start, _, _ in segments:
            end = start + self.window
            insulin = sum(1 for d in features.insulin_days if start <= d < end)
            carbs = sum(1 for d in features.carb_days if start <= d < end)
            codes = features.codes_before(end)
            has = {
                "insulin_any": insulin > 0,
                "insulin_half_days": insulin >= half,
                "carbs_any": carbs > 0,
                "carbs_half_days": carbs >= half,
                "a1c": latest(features.a1c, end, self.a1c_lookback) is not None,
                "a1c_no_dka_rule": latest(
                    features.a1c, end, self.a1c_lookback, near_dka=True) is not None,
                "bmi": latest(features.bmi, end, self.bmi_lookback) is not None,
                "any_diagnosis": bool(codes),
                "diabetes_type": bool(condition_groups(codes) & set(DIABETES_TYPES)),
                "smoking": latest(features.smoking, end) is not None,
                "alcohol": latest(features.alcohol, end) is not None,
                **features.fixed,
            }
            for name, value in has.items():
                present[name] += int(value)
        last_end = segments[-1][0] + self.window
        return [{
            "patient_id": patient.patient_id,
            "record_id": patient.patient_id,
            "label": dka_label(patient),
            "segments": len(segments),
            "present": present,
            "conditions": sorted(condition_groups(features.codes_before(last_end))),
        }]


def summarize_feature_audit(samples: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Compares feature coverage between patients with and without DKA.

    Args:
        samples: :class:`DKAFeatureAuditOSF` samples, raw or from ``set_task``.

    Returns:
        ``patients`` and ``segments`` as ``{label: count}``; ``features`` as
        ``{name: {label: (patients with it in any segment, mean share of a
        patient's segments that have it)}}``; and ``conditions`` as
        ``{group: {label: patients}}``. Label 1 is DKA. The mean share weighs
        every patient equally, so long CGM records don't dominate.
    """
    groups: Dict[int, List[Dict[str, Any]]] = {0: [], 1: []}
    for sample in samples:
        label = sample["label"]
        groups[int(label.item() if hasattr(label, "item") else label)].append(sample)

    def coverage(rows: List[Dict[str, Any]], name: str) -> Tuple[int, float]:
        shares = [int(s["present"][name]) / int(s["segments"]) for s in rows]
        return sum(1 for x in shares if x), (sum(shares) / len(shares) if shares else 0.0)

    return {
        "patients": {k: len(rows) for k, rows in groups.items()},
        "segments": {k: sum(int(s["segments"]) for s in rows) for k, rows in groups.items()},
        "features": {
            name: {k: coverage(rows, name) for k, rows in groups.items()}
            for name in SEGMENT_FEATURES
        },
        "conditions": {
            name: {k: sum(1 for s in rows if name in s["conditions"])
                   for k, rows in groups.items()}
            for name in CONDITION_GROUPS
        },
    }


def hourly_amounts(
    patient: Any, kind: str, resolution: timedelta = timedelta(hours=1)
) -> Dict[datetime, float]:
    """Logged insulin units or carb grams per ``resolution`` step.

    The same dose can appear in several tables (a pump that reports to both
    Dexcom and Glooko, or a bolus calculator's carbs in the food log), so
    steps take the largest source, not the sum of them. For insulin the
    sources are Dexcom, and Glooko's boluses, basal and manual doses together;
    for carbs, each table. Basal insulin is spread over its duration, up to a
    day.

    Args:
        patient: A :class:`~pyhealth.data.Patient`.
        kind: ``"insulin"`` or ``"carbs"``.
        resolution: Step length; must divide a day.

    Returns:
        ``{step start: amount}`` for steps with an amount above zero.
    """
    import polars as pl

    step = f"{int(resolution.total_seconds())}s"
    sources: Dict[str, List[Any]] = {}
    for table, column in INSULIN_COLUMNS if kind == "insulin" else CARB_COLUMNS:
        if column == "rate":
            continue  # read with the basal doses below
        frame = patient.get_events(event_type=table, return_df=True)
        if not frame.height:
            continue

        def number(name: str) -> "pl.Expr":
            if f"{table}/{name}" not in frame.columns:
                return pl.lit(None, dtype=pl.Float64)
            x = pl.col(f"{table}/{name}").cast(pl.String).str.strip_chars()
            x = x.cast(pl.Float64, strict=False)
            return pl.when(x.is_finite()).then(x)

        rows = frame.select(
            pl.col("timestamp"),
            number(column).alias("amount"),
            (number("rate") if table == "glooko_basal" else pl.lit(None, dtype=pl.Float64))
            .alias("rate"),
            (number("duration_minutes") if table == "glooko_basal"
             else pl.lit(None, dtype=pl.Float64)).alias("minutes"),
        ).with_columns(
            pl.coalesce("amount", pl.col("rate") * pl.col("minutes") / 60).alias("amount")
        ).filter(pl.col("timestamp").is_not_null() & (pl.col("amount") > 0))
        if table == "glooko_basal":
            unit = resolution / timedelta(minutes=1)
            most = timedelta(days=1) // resolution
            rows = rows.with_columns(
                (pl.col("minutes").fill_null(0) / unit).ceil().clip(1, most)
                .cast(pl.Int64).alias("n")
            ).with_columns(
                pl.col("amount") / pl.col("n"), pl.int_ranges(0, pl.col("n")).alias("k")
            ).explode("k").with_columns(
                pl.col("timestamp") + pl.col("k") * pl.lit(resolution)
            )
        source = "glooko" if kind == "insulin" and table != DEXCOM_TABLE else table
        sources.setdefault(source, []).append(
            rows.select(pl.col("timestamp").dt.truncate(step), "amount"))
    amounts: Dict[datetime, float] = {}
    for frames in sources.values():
        total = pl.concat(frames).group_by("timestamp").agg(pl.col("amount").sum())
        for time, amount in total.iter_rows():
            amounts[time] = max(amount, amounts.get(time, 0.0))
    return amounts


class DKAMultimodalClassificationOSF(DKAGlucoseClassificationOSF):
    """Classifies CGM segments by DKA history, from glucose, insulin and EHR data.

    The segments, label and class weighting are those of
    :class:`DKAGlucoseClassificationOSF`. Each segment adds what was known
    about the patient by its end:

    - ``glucose``: mean glucose per step, NaN for steps without a reading.
    - ``treatment``: insulin units and carb grams per step, as
      ``log(1 + amount)``. On a day with any insulin logged, steps without a
      dose are 0; on a day with none, they are NaN, since nothing logged is
      not the same as nothing taken. Carbs likewise.
    - ``labs``: the latest A1C and BMI in their look-backs, NaN if none.
    - ``conditions``: the :data:`CONDITION_GROUPS` diagnosed so far, plus
      ``"any diagnosis"``, so no recorded diagnosis differs from none of
      these conditions.
    - ``basics``: age at the segment's end (at most 90) and 1 for female, 0
      for male, NaN if unknown.

    EHR rows within ``exclude`` of a DKA, or from an encounter with a DKA
    code, are never used. Nothing is imputed here: the processors fill gaps
    with training means and flag them, and
    :class:`~pyhealth.models.MultimodalStageAttentionNet` masks them.

    Views: ``"dense"`` for the neural models and ``"tabular"``, with window
    summaries of the two series, for tree and linear models.

    Args:
        fields: The inputs to add to ``glucose``. Defaults to all four.
        a1c_lookback: Oldest A1C to use. Defaults to 180 days.
        bmi_lookback: Oldest BMI to use. Defaults to 365 days.
        **kwargs: As for :class:`DKAGlucoseClassificationOSF`.

    Examples:
        >>> from pyhealth.models import MultimodalStageAttentionNet
        >>> from pyhealth.tasks import DKAMultimodalClassificationOSF
        >>> task = DKAMultimodalClassificationOSF(
        ...     max_segments=8, model=MultimodalStageAttentionNet)
        >>> dataset = OSFDKADataset(root="/path/to/osf_dka_csv", tables=task.tables(),
        ...                         cache_dir="/path/to/protected/cache")
        >>> train, val, test = dataset.set_task(task, split=PatientSplit())
    """

    task_name: str = "DKAMultimodalClassificationOSF"

    _STATIC: ClassVar[Dict[str, Any]] = {
        "labs": ("dense_static", {"normalize": True, "missing_indicator": True}),
        "conditions": "multi_hot",
        "basics": ("dense_static", {"normalize": True, "missing_indicator": True}),
    }
    views: ClassVar[Dict[str, Dict[str, Any]]] = {
        "dense": {
            "glucose": ("dense_series", {
                "forward_fill": True, "normalize": True, "missing_indicator": True}),
            # A dose must not be carried into the next hours.
            "treatment": ("dense_series", {
                "forward_fill": False, "normalize": True, "missing_indicator": True}),
            **_STATIC,
        },
        "tabular": {
            "glucose": ("tabular_series", {"forward_fill": True, "normalize": True}),
            "treatment": ("tabular_series", {"forward_fill": False, "normalize": True}),
            **_STATIC,
        },
    }
    default_view: ClassVar[str] = "dense"

    FIELDS: ClassVar[Tuple[str, ...]] = ("treatment", "labs", "conditions", "basics")

    def __init__(
        self,
        fields: Sequence[str] = FIELDS,
        a1c_lookback: timedelta = timedelta(days=180),
        bmi_lookback: timedelta = timedelta(days=365),
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        unknown = sorted(set(fields) - set(self.FIELDS))
        if unknown:
            raise ValueError(f"Unknown fields {unknown}; choose from {list(self.FIELDS)}.")
        self.fields = tuple(f for f in self.FIELDS if f in fields)
        self.a1c_lookback = a1c_lookback
        self.bmi_lookback = bmi_lookback
        self.input_schema = {
            key: spec for key, spec in self.input_schema.items()
            if key == "glucose" or key in self.fields
        }

    def tables(self) -> List[str]:
        """:data:`FEATURE_TABLES`, as for :class:`DKAFeatureAuditOSF`."""
        return list(FEATURE_TABLES)

    def _amounts(self, start: datetime, logged: Dict[datetime, float], days: Set[Any]) -> Any:
        """One treatment column: NaN on days with nothing logged."""
        times = [start + k * self.resolution for k in range(self.steps)]
        return np.log1p([
            logged.get(t, 0.0) if t.date() in days else np.nan for t in times
        ])

    def __call__(self, patient: Any) -> List[Dict[str, Any]]:
        """Builds one sample per usable segment, with the fields above."""
        samples = super().__call__(patient)
        if not samples:
            return []
        known = PatientFeatures(patient, self.exclude)
        logs = []
        if "treatment" in self.fields:
            for kind in ("insulin", "carbs"):
                amounts = hourly_amounts(patient, kind, self.resolution)
                logs.append((amounts, {t.date() for t in amounts}))
        nan = float("nan")
        for sample in samples:
            start = datetime.strptime(sample["record_id"].rsplit("_", 1)[1], "%Y%m%d")
            end = start + self.window
            extra: Dict[str, Any] = {}
            if logs:
                extra["treatment"] = {
                    "time": list(self._times),
                    "values": np.stack([self._amounts(start, *log) for log in logs], axis=1),
                }
            a1c = latest(known.a1c, end, self.a1c_lookback)
            bmi = latest(known.bmi, end, self.bmi_lookback)
            extra["labs"] = {"values": [[nan if a1c is None else a1c,
                                         nan if bmi is None else bmi]]}
            codes = known.codes_before(end)
            extra["conditions"] = (
                sorted(condition_groups(codes)) + ["any diagnosis"] if codes else [])
            age = (end - known.birth) / timedelta(days=365.25) if known.birth else nan
            extra["basics"] = {"values": [[
                min(age, 90.0) if 0 <= age <= 120 else nan,
                nan if known.female is None else known.female]]}
            sample.update({key: extra[key] for key in self.fields})
        return samples
