"""Landmark DKA forecasting for the OSF HealthCare extract.

Slides a landmark along each patient's record and asks: will a DKA happen in
the ``horizon_days`` that start ``gap_days`` after it? Every dated event before the landmark becomes one
daily time series: CGM, fingersticks, insulin, carbs, pump alarms, labs,
visits, medication orders, new diagnoses and past DKA episodes. Static
fields (demographics, social history) are left out on purpose.

Only data from before the landmark is used, so a DKA episode can't leak into
its own forecast. A past DKA is a legitimate input here: it is the strongest
known predictor of the next one.

Landmarks:

- every ``step_days`` from ``min_history_days`` after the first event;
- label 1 if a DKA falls in ``(landmark + gap, landmark + gap + horizon]``;
- dropped if a DKA falls in the gap ``(landmark, landmark + gap]``: the
  episode may already be under way at the landmark (a visit or lab of the
  last days can belong to it), so the landmark is neither a clean positive
  nor a clean negative. The gap keeps the forecast from scoring by spotting
  an episode that has begun;
- a negative needs ``gap_days + horizon_days`` of record after it
  (follow-up), so a record that just stops isn't read as "no DKA";
- skipped within ``recovery_days`` after a DKA, or with no data in the
  look-back;
- at most ``max_negatives`` negatives per patient, chosen at random but the
  same on every run (all positives are kept). Subsampling negatives at
  random leaves ROC-AUC unbiased; PR-AUC depends on the kept ratio.
"""

import hashlib
import warnings
from collections import defaultdict
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import polars as pl

from .base_task import BaseTask
from .dka_osf import (
    A1C_TABLE,
    BASEPOP_TABLE,
    DEXCOM_TABLE,
    DX_TABLE,
    GLOOKO_CGM_TABLE,
    PH_TABLE,
    cgm_frame,
    dka_times,
    event_time,
    is_dka_code,
    split_codes,
    to_float,
)
from .dka_osf_oracle import CPEP_TABLE, MEDS_TABLE, med_tokens, word

#: Daily channels: (name, group, value on a day with no event). NaN means
#: "not measured" (the processor adds a missing-value indicator); 0 means
#: "nothing happened" for counts.
CHANNELS: Tuple[Tuple[str, str, float], ...] = (
    ("cgm_mean", "cgm", np.nan),
    ("cgm_min", "cgm", np.nan),
    ("cgm_max", "cgm", np.nan),
    ("cgm_above250", "cgm", np.nan),
    ("cgm_below70", "cgm", np.nan),
    ("cgm_hours", "cgm", 0.0),
    ("fingerstick_mean", "device", np.nan),
    ("insulin_u", "device", np.nan),
    ("carbs_g", "device", np.nan),
    ("pump_alarms", "device", 0.0),
    ("a1c", "labs", np.nan),
    ("c_peptide", "labs", np.nan),
    ("ph_min", "labs", np.nan),
    ("visits", "visits", 0.0),
    ("inpatient", "visits", 0.0),
    ("urgent_care", "visits", 0.0),
    ("hospital_no_admission", "visits", 0.0),
    ("med_orders", "meds", 0.0),
    ("med_insulin", "meds", 0.0),
    ("med_steroid", "meds", 0.0),
    ("med_sglt2", "meds", 0.0),
    ("new_diagnoses", "diagnoses", 0.0),
    ("past_dka", "history", 0.0),
    ("days_since_dka", "history", np.nan),
    ("a1c_last", "history", np.nan),
)
CHANNEL_NAMES = tuple(c[0] for c in CHANNELS)
#: Channel groups, for ablations: device data vs the EHR.
DEVICE_GROUPS = ("cgm", "device")
EHR_GROUPS = ("labs", "visits", "meds", "diagnoses", "history")
_INDEX = {name: i for i, name in enumerate(CHANNEL_NAMES)}
_CARRIED = ("days_since_dka", "a1c_last")

GLOOKO_BG_TABLE = "glooko_bg"
GLOOKO_ALARMS_TABLE = "glooko_alarms"
GLOOKO_INSULIN_TABLE = "glooko_insulin"


def _day(time: datetime) -> date:
    return date(time.year, time.month, time.day)


#: The per-channel window summary in a sample's ``summary``, in this order.
SUMMARY_NAMES = ("mean", "mean_last14", "last", "share_observed")
_DEFAULTS = np.array([c[2] for c in CHANNELS], dtype=np.float64)


def window_summary(series: Any) -> List[List[float]]:
    """Per channel of a ``lookback x C`` window, the :data:`SUMMARY_NAMES`.

    For each channel: the mean over the window, the mean over its last 14
    days, the last observed value and the share of days observed. A day is
    observed when the value is not NaN, or, for count channels (default
    0), when it is not 0. Means and the last value are NaN when nothing was
    observed (all-NaN for NaN-default channels).

    Returns:
        A ``C x 4`` list of floats, one row per channel of :data:`CHANNELS`.

    Examples:
        >>> x = np.full((3, len(CHANNELS)), np.nan)
        >>> x[:, CHANNEL_NAMES.index("visits")] = [0.0, 2.0, 0.0]
        >>> window_summary(x)[CHANNEL_NAMES.index("visits")]
        [0.6666666666666666, 0.6666666666666666, 2.0, 0.3333333333333333]
    """
    x = np.asarray(series, dtype=np.float64)
    seen = np.where(np.isnan(_DEFAULTS), ~np.isnan(x), (x != 0) & ~np.isnan(x))
    any_seen = seen.any(axis=0)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN windows
        mean = np.nanmean(x, axis=0)
        recent = np.nanmean(x[-14:], axis=0)
    last_idx = x.shape[0] - 1 - np.argmax(seen[::-1], axis=0)
    last = np.where(any_seen, x[last_idx, np.arange(x.shape[1])], np.nan)
    share = seen.mean(axis=0)
    return np.column_stack([mean, recent, last, share]).tolist()


def _stable_seed(patient_id: str, seed: int) -> int:
    digest = hashlib.sha256(f"{seed}:{patient_id}".encode()).hexdigest()
    return int(digest[:8], 16)


class _Daily:
    """Per-day values of every channel over a patient's whole record."""

    def __init__(self) -> None:
        self.values: Dict[date, Dict[str, float]] = defaultdict(dict)

    def add(self, day: date, channel: str, amount: float = 1.0) -> None:
        row = self.values[day]
        row[channel] = row.get(channel, 0.0) + amount

    def set(self, day: date, channel: str, value: float, how: str = "last") -> None:
        row = self.values[day]
        if channel not in row or how == "last":
            row[channel] = value
        elif how == "min":
            row[channel] = min(row[channel], value)
        elif how == "max":
            row[channel] = max(row[channel], value)


class DKAForecastOSF(BaseTask):
    """Forecasts any DKA in a horizon after a gap, from daily event series.

    One sample per landmark. ``series`` is a ``lookback_days x C`` list of
    floats, oldest day first, with the channels of :data:`CHANNELS` (NaN
    where not measured). The label is 1 if a DKA (E10.1x, E11.1x, E13.1x in
    the diagnosis table or an encounter's ``dxcd``) falls in
    ``(landmark + gap, landmark + gap + horizon]``; landmarks with a DKA in
    the gap are dropped.

    Keys outside the schema pass through ``set_task`` unchanged:

    - ``summary``: :func:`window_summary` of ``series`` (``C x 4``: window
      mean, last-14-day mean, last observed value, share of days observed;
      NaN allowed), for tabular models and data checks, which then don't
      need the raw series after processing;
    - ``cgm_recent``: 1 if CGM was worn in the last 14 days of the
      look-back; ``prior_dka``: 1 if a DKA came before the landmark (both for
      subgroup checks); ``lead_days``: days from the landmark to the DKA
      ahead, or ``gap_days + horizon_days + 1``.

    The processed ``series`` (``TensorProcessor`` with z-score and missing
    indicators) is ``lookback x 2C``: the C z-scored channels with NaN as 0,
    then one missing indicator per channel, in the same order.

    Use it with ``dataset.set_task(task, num_workers=..., split=PatientSplit(
    ...))``: patients are processed in parallel batches, the task output is
    cached, and the z-score is fitted on the training patients only.

    Args:
        lookback_days: Days of history per sample.
        horizon_days: Length of the forecast window.
        gap_days: Days between the landmark and the start of the window.
        step_days: Spacing of landmarks.
        recovery_days: No landmark this soon after a DKA.
        min_history_days: First landmark this long after the first event.
        max_negatives: Negatives kept per patient; None keeps all.
        seed: Seed for the negative subsample.

    Examples:
        >>> task = DKAForecastOSF(horizon_days=7, gap_days=7, step_days=7)
        >>> task.input_schema["series"][0]
        'tensor'
    """

    task_name: str = "DKAForecastOSF"
    input_schema: Dict[str, Any] = {
        "series": ("tensor", {"normalization": "zscore", "missing_indicators": True,
                              "impute_strategy": "zero"}),
    }
    output_schema: Dict[str, str] = {"label": "binary"}

    def __init__(
        self,
        lookback_days: int = 90,
        horizon_days: int = 7,
        gap_days: int = 7,
        step_days: int = 7,
        recovery_days: int = 30,
        min_history_days: int = 30,
        max_negatives: Optional[int] = 8,
        seed: int = 0,
    ) -> None:
        self.lookback = lookback_days
        self.horizon = timedelta(days=horizon_days)
        self.gap = timedelta(days=gap_days)
        self.step = timedelta(days=step_days)
        self.recovery = timedelta(days=recovery_days)
        self.min_history = timedelta(days=min_history_days)
        self.max_negatives = max_negatives
        self.seed = seed
        # Part of the set_task cache key: raise it when the task's output
        # changes, so cached samples from older code are not reused.
        self.version = 3

    @staticmethod
    def tables() -> List[str]:
        """Tables this task reads, for ``OSFDKADataset(tables=...)``."""
        return [DX_TABLE, BASEPOP_TABLE, A1C_TABLE, CPEP_TABLE, PH_TABLE, MEDS_TABLE,
                DEXCOM_TABLE, GLOOKO_CGM_TABLE, GLOOKO_BG_TABLE, GLOOKO_ALARMS_TABLE,
                GLOOKO_INSULIN_TABLE, "glooko_bolus", "glooko_basal",
                "glooko_manual_insulin", "glooko_carbs", "glooko_food"]

    # -- building the daily record -------------------------------------------

    def daily(self, patient: Any, dkas: Sequence[datetime]) -> Dict[date, Dict[str, float]]:
        """Every channel's value per day, over the whole record."""
        d = _Daily()

        self._cgm(patient, d)

        sticks: Dict[date, List[float]] = defaultdict(list)
        for e in patient.get_events(event_type=GLOOKO_BG_TABLE):
            t, v = event_time(e), to_float(getattr(e, "glucose_value_mg_dl", None))
            if t is not None and v is not None and 10 <= v <= 1000:
                sticks[_day(t)].append(v)
        for day, values in sticks.items():
            d.set(day, "fingerstick_mean", float(np.mean(values)))

        self._amounts(patient, d)
        for e in patient.get_events(event_type=GLOOKO_ALARMS_TABLE):
            t = event_time(e)
            if t is not None:
                d.add(_day(t), "pump_alarms")

        for table, column, channel, lo, hi, how in (
            (A1C_TABLE, "a1cvalue", "a1c", 3, 25, "max"),
            (CPEP_TABLE, "cpepvalue", "c_peptide", 0, 50, "max"),
            (PH_TABLE, "phvalue", "ph_min", 6.5, 8.0, "min"),
        ):
            for e in patient.get_events(event_type=table):
                t, v = event_time(e), to_float(getattr(e, column, None))
                if t is not None and v is not None and lo <= v <= hi:
                    d.set(_day(t), channel, v, how)

        visit_day: Dict[str, date] = {}
        seen = set()
        for e in patient.get_events(event_type=BASEPOP_TABLE):
            t = event_time(e)
            csn = str(getattr(e, "pat_enc_csn_id", "") or "").strip()
            if t is None:
                continue
            if csn:
                visit_day.setdefault(csn, _day(t))
            key = csn or (t, id(e))
            if key in seen:
                continue
            seen.add(key)
            day = _day(t)
            d.add(day, "visits")
            admitted = bool(word(getattr(e, "hosp_admsn_time", None)))
            if admitted:
                d.set(day, "inpatient", 1.0)
            kind = word(getattr(e, "enctype", None)) or ""
            # The extract has no emergency encounter type: urgent care has its
            # own type, and a hospital encounter with no admission time is the
            # closest stand-in for an emergency department visit.
            if "urgent" in kind or "emerg" in kind:
                d.set(day, "urgent_care", 1.0)
            if "hospital" in kind and not admitted:
                d.set(day, "hospital_no_admission", 1.0)

        for e in patient.get_events(event_type=MEDS_TABLE):
            csn = str(getattr(e, "pat_enc_csn_id", "") or "").strip()
            t = event_time(e)
            day = _day(t) if t is not None else visit_day.get(csn)
            if day is None:
                continue  # an order with no date and no dated visit
            tokens = med_tokens(getattr(e, "name", None))
            if not tokens:
                continue
            d.add(day, "med_orders")
            for token, channel in (("med_class:insulin", "med_insulin"),
                                   ("med_class:steroid", "med_steroid"),
                                   ("med_class:sglt2", "med_sglt2")):
                if token in tokens:
                    d.add(day, channel)

        for e in patient.get_events(event_type=DX_TABLE):
            t = event_time(e)
            codes = [c for c in split_codes(getattr(e, "current_icd10_list", None))
                     if not is_dka_code(c)]
            if t is not None and codes:
                d.add(_day(t), "new_diagnoses", float(len(codes)))

        for t in dkas:
            d.set(_day(t), "past_dka", 1.0)
        return d.values

    @staticmethod
    def _cgm(patient: Any, d: _Daily) -> None:
        """Daily CGM channels, with one Polars group-by over the readings."""
        frame = cgm_frame(patient)
        if not frame.height:
            return
        v = pl.col("value")
        per_day = frame.group_by(pl.col("timestamp").dt.date().alias("day")).agg(
            v.mean().alias("cgm_mean"),
            v.min().alias("cgm_min"),
            v.max().alias("cgm_max"),
            (v > 250).mean().alias("cgm_above250"),
            (v < 70).mean().alias("cgm_below70"),
            pl.col("timestamp").dt.hour().n_unique().cast(pl.Float64).alias("cgm_hours"),
        )
        for row in per_day.iter_rows(named=True):
            day = row.pop("day")
            for channel, value in row.items():
                d.set(day, channel, float(value))

    def _amounts(self, patient: Any, d: _Daily) -> None:
        """Daily insulin units and carb grams; the largest source per day wins."""
        from .dka_osf_features import hourly_amounts

        for kind, channel in (("insulin", "insulin_u"), ("carbs", "carbs_g")):
            try:
                hourly = hourly_amounts(patient, kind)
            except Exception:  # patients without a Polars frame (plain fakes)
                hourly = {}
            per_day: Dict[date, float] = defaultdict(float)
            for time, amount in hourly.items():
                per_day[_day(time)] += amount
            if kind == "insulin":
                for e in patient.get_events(event_type=GLOOKO_INSULIN_TABLE):
                    t, v = event_time(e), to_float(getattr(e, "total_insulin_u", None))
                    if t is not None and v is not None and 0 < v < 1000:
                        per_day[_day(t)] = max(per_day[_day(t)], v)
            for day, amount in per_day.items():
                if amount > 0:
                    d.set(day, channel, amount)

    # -- landmarks -----------------------------------------------------------

    def window(self, days: Dict[date, Dict[str, float]], landmark: date,
               dkas: Sequence[date], a1cs: Sequence[Tuple[date, float]]) -> np.ndarray:
        """The ``lookback x C`` array for the days before ``landmark``."""
        default = np.array([c[2] for c in CHANNELS], dtype=np.float64)
        out = np.tile(default, (self.lookback, 1))
        start = landmark - timedelta(days=self.lookback)
        for k in range(self.lookback):
            day = start + timedelta(days=k)
            row = days.get(day)
            if row:
                for name, value in row.items():
                    if name not in _CARRIED:
                        out[k, _INDEX[name]] = value
            past = [x for x in dkas if x <= day]
            if past:
                out[k, _INDEX["days_since_dka"]] = min((day - past[-1]).days, 3650) / 365.0
            earlier = [v for x, v in a1cs if x <= day]
            if earlier:
                out[k, _INDEX["a1c_last"]] = earlier[-1]
        return out

    def __call__(self, patient: Any) -> List[Dict[str, Any]]:
        dka_list = dka_times(patient)
        days = self.daily(patient, dka_list)
        if not days:
            return []
        dkas = sorted({_day(t) for t in dka_list})
        a1cs = sorted((day, row["a1c"]) for day, row in days.items() if "a1c" in row)
        first, last = min(days), max(days)
        lookback = timedelta(days=self.lookback)
        never = (self.gap + self.horizon).days + 1

        def ahead_of(landmark):
            start, end = landmark + self.gap, landmark + self.gap + self.horizon
            return [x for x in dkas if start < x <= end]

        positives, negatives = [], []
        landmark = first + self.min_history
        while landmark <= last:
            ahead = ahead_of(landmark)
            in_gap = any(landmark < x <= landmark + self.gap for x in dkas)
            recent = [x for x in dkas if landmark - self.recovery < x <= landmark]
            followed = landmark + self.gap + self.horizon <= last
            history = any(landmark - lookback <= day < landmark for day in days)
            if not recent and not in_gap and history and (ahead or followed):
                (positives if ahead else negatives).append(landmark)
            landmark += self.step

        if self.max_negatives is not None and len(negatives) > self.max_negatives:
            rng = np.random.default_rng(_stable_seed(str(patient.patient_id), self.seed))
            keep = sorted(rng.choice(len(negatives), self.max_negatives, replace=False))
            negatives = [negatives[i] for i in keep]

        samples = []
        for landmark in sorted(positives + negatives):
            series = self.window(days, landmark, dkas, a1cs)
            ahead = ahead_of(landmark)
            cgm = series[-14:, _INDEX["cgm_hours"]]
            samples.append({
                "patient_id": patient.patient_id,
                "series": series.tolist(),
                "summary": window_summary(series),
                "label": int(bool(ahead)),
                "cgm_recent": int(bool((cgm > 0).any())),
                "prior_dka": int(any(x <= landmark for x in dkas)),
                "lead_days": (ahead[0] - landmark).days if ahead else never,
            })
        return samples
