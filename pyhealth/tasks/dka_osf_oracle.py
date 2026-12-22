"""Patient-level "oracle" DKA task for the OSF HealthCare extract.

One sample per patient, built from the patient's whole record, future
included, so it measures association, not prediction: is there any signal
anywhere in the record that separates patients with DKA from those
without? Each part of the record becomes a stream of readable tokens
(``dx:E1165``, ``a1c_max:9-10``, ``zip3:617``), so a bag-of-tokens model
and a :class:`~pyhealth.models.Transformer` read the same input, and
:class:`~pyhealth.interpret.methods.CheferRelevance` scores each token.

Leak tiers remove more of what the DKA episode itself leaves behind:

1. Everything except the label codes.
2. Also without pH, acidosis and ketonuria codes, and any timed row (or
   row of an encounter) within ``episode_days`` of a DKA.
3. Tier 2 without utilization: no encounter stream, no ``n_*`` counts and
   no record length.
4. Tier 3 without what attribution and coverage showed to leak, as one flat
   token set: no IV or episode medications (mannitol, bicarbonate,
   hypertonic saline, anything given IV), no presence tokens (``has:*``,
   ``cgm:yes``/``cgm:none``), no demographics or social history (static
   fields), office-visit JSON parsed to its visit type. All streams are
   joined into one ``tokens`` sequence with a single ``[cls]`` and no
   ``[none]``: a source a patient doesn't have adds no tokens.
5. Tier 4 on patients with CGM only, so having CGM can't separate labels.
"""

import re
from collections import Counter
from datetime import datetime, timedelta
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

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
    SOCIAL_TABLE,
    cgm_frame,
    dka_times,
    event_time,
    is_dka_code,
    split_codes,
    to_float,
)

CPEP_TABLE = "ritm0187468_json6_labs_cpep"
MEDS_TABLE = "ritm0187468_json5a_meds_revised"
DEPRESSION_TABLE = "ritm0187468_depressionsuicide_dka"
MYCHART_TABLE = "ritm0187468_mychart_dka"
WELLNESS_TABLE = "ritm0187468_wellnessvisit_dka"
OFFICE_TABLE = "ritm0187468_json2_officevisit"
GLOOKO_PUMP_TABLES = ("glooko_insulin", "glooko_basal", "glooko_bolus", "glooko_carbs",
                      "glooko_alarms", "glooko_medication")

# Streams, in model input order. Each starts with CLS: the Transformer
# summarizes a stream at its first position, so real tokens start at 1.
STREAMS = ("diagnoses", "medications", "labs", "encounters", "demographics",
           "social", "flags", "cgm", "pump")
CLS = "[cls]"
NONE = "[none]"

# Codes the DKA admission itself produces (tier 2+): acidosis, ketonuria.
EPISODE_CODE_PREFIXES = ("E872", "R824")

# Tier 4+: medications given for a DKA episode (or IV at all), whatever the
# date, since many orders have no date to filter on.
EPISODE_MED_WORDS = ("mannitol", "bicarbonate")
# Tier 4+: streams of static fields, dropped.
STATIC_STREAMS = ("demographics", "social")
#: The single input of tiers 4 and 5.
FLAT_STREAM = "tokens"
_VISITTYPE = re.compile(r"visittype'?\"?\s*:\s*'?\"?([^'\",}]+)", re.IGNORECASE)

# Flag tables: (table, columns whose values become tokens, short name).
FLAG_TABLES = (
    (DEPRESSION_TABLE, ("depressionflg", "suicideflg"), "depression"),
    (MYCHART_TABLE, ("mychartpt",), "mychart"),
    (WELLNESS_TABLE, ("well",), "wellness"),
    (OFFICE_TABLE, ("zde",), "officevisit"),
)
SOCIAL_COLUMNS = ("smoking_frequency", "is_tobacco_user", "alcohol_frequency",
                  "illicit_drug_freq", "alcohol_binge")


def band(value: Optional[float], edges: Sequence[float], fmt: str = "{:g}") -> Optional[str]:
    """The band a value falls in, e.g. ``"7-8"``, ``"<6"`` or ``">=12"``."""
    if value is None or value != value:
        return None
    if value < edges[0]:
        return f"<{fmt.format(edges[0])}"
    for lo, hi in zip(edges, edges[1:]):
        if value < hi:
            return f"{fmt.format(lo)}-{fmt.format(hi)}"
    return f">={fmt.format(edges[-1])}"


def count_band(n: int) -> str:
    """A count as a coarse band."""
    for hi, text in ((1, "0"), (2, "1"), (4, "2-3"), (10, "4-9"), (30, "10-29")):
        if n < hi:
            return text
    return "30+"


def word(value: Any, limit: int = 40) -> Optional[str]:
    """A cell as a token word: lowercased, spaces as ``_``; None if blank."""
    if value is None:
        return None
    text = str(value).strip().lower()
    if not text or text in ("nan", "none", "null"):
        return None
    return "_".join(text.split())[:limit]


def episode_med(name: Any, route: Any = None) -> bool:
    """True for an order given IV, or a drug used to treat a DKA episode."""
    text = str(name or "").lower()
    way = str(route or "").lower()
    words = "".join(c if c.isalnum() else " " for c in text).split()
    if "intraven" in way or way.strip() in ("iv", "iv push", "iv piggyback"):
        return True
    if "iv" in words or "intravenous" in text or any(w in text for w in EPISODE_MED_WORDS):
        return True
    return "sodium chloride" in text and ("3 %" in text or "3%" in text)


def visit_types(value: Any) -> List[str]:
    """Visit types inside an office-visit JSON cell, as token words."""
    return list(dict.fromkeys(w for w in (word(m) for m in _VISITTYPE.findall(str(value or "")))
                              if w))


#: Token prefixes of each stream, to label tokens of the flat tier-4 input.
_SOURCE_PREFIXES = (
    ("diagnoses", ("dx:",)),
    ("medications", ("med:", "med_class:")),
    ("labs", ("a1c_", "cpep_", "ph_", "n_a1c", "n_cpep", "n_ph")),
    ("encounters", ("enc:", "n_enc", "n_inpatient", "record_years")),
    ("demographics", ("sex:", "age:", "race:", "eth:", "lang:", "payor:", "instype:",
                      "zip3:", "bmi_max:")),
    ("cgm", ("cgm", "n_cgm_days")),
    ("flags", ("depression:", "mychart:", "wellness:", "officevisit:", "has:depression",
               "has:mychart", "has:wellness", "has:officevisit")),
)


def token_stream(token: str) -> str:
    """The stream a token comes from, e.g. ``"labs"`` for ``a1c_max:9-10``."""
    for stream, prefixes in _SOURCE_PREFIXES:
        if token.startswith(prefixes):
            return stream
    if token.split(":")[0] in SOCIAL_COLUMNS:
        return "social"
    return "pump"


#: Words that mark an insulin order: the word itself, generic and brand
#: names (orders are often written by brand, such as "LANTUS SOLOSTAR").
INSULIN_NAMES = frozenset({
    "insulin", "glargine", "detemir", "degludec", "lispro", "aspart", "glulisine",
    "lantus", "basaglar", "semglee", "toujeo", "rezvoglar", "levemir", "tresiba",
    "humalog", "admelog", "lyumjev", "novolog", "fiasp", "apidra", "humulin",
    "novolin", "afrezza", "myxredlin",
})
#: SGLT2 inhibitor brand names (generic names end in "gliflozin").
SGLT2_NAMES = frozenset({
    "jardiance", "farxiga", "invokana", "steglatro", "synjardy", "xigduo", "glyxambi",
    "trijardy", "qtern", "segluromet", "steglujan", "invokamet", "inpefa", "brenzavvy",
})
#: Name stems of systemic glucocorticoids.
STEROID_STEMS = ("prednis", "dexamethas", "hydrocortis", "methylpred", "betamethas",
                 "triamcinol")


def med_tokens(name: Any) -> List[str]:
    """Tokens for one medication order: its first two words and drug classes."""
    text = str(name or "").lower()
    words = [w for w in "".join(c if c.isalpha() else " " for c in text).split() if len(w) > 1]
    if not words:
        return []
    tokens = ["med:" + "_".join(words[:2])]
    found = set(words)
    if "gliflozin" in text or found & SGLT2_NAMES:
        tokens.append("med_class:sglt2")
    if found & INSULIN_NAMES:
        tokens.append("med_class:insulin")
    if "glutide" in text or "exenatide" in text:
        tokens.append("med_class:glp1")
    if any(s in text for s in STEROID_STEMS):
        tokens.append("med_class:steroid")
    return tokens


class DKAOracleOSF(BaseTask):
    """Whole-record, patient-level DKA classification (association, not prediction).

    One sample per patient. Label: 1 if any DKA code (E10.1x, E11.1x,
    E13.1x) appears in the diagnosis table or in the encounter table's
    ``dxcd``. ``dxcd`` and ``dx_name`` are used for the label only.

    Inputs: nine token streams (see :data:`STREAMS`), each a ``sequence``
    starting with ``[cls]``; an empty stream is ``[cls] [none]``.
    From tier 4 the streams below are joined into one ``tokens`` sequence
    with a single ``[cls]`` and no ``[none]``. Every sample also has
    ``has_cgm`` and ``sources`` (data sources present), which are not inputs.

    - ``diagnoses``: ICD-10 codes from the diagnosis table, DKA codes
      removed, first-seen order.
    - ``medications``: first two words of each order and drug-class flags
      (SGLT2, insulin, GLP-1, steroid).
    - ``labs``: A1C and C-peptide max, mean, last and count bands; pH
      minimum and count (tier 1 only).
    - ``encounters``: encounter types, counts, inpatient stays and record
      length (empty in tier 3).
    - ``demographics``: sex, age band, race, ethnicity, language, payor,
      insurance type, 3-digit zip and BMI band.
    - ``social``: smoking, tobacco, alcohol and drug answers.
    - ``flags``: presence and values of the depression/suicide, MyChart,
      wellness and office-visit tables.
    - ``cgm``: days worn, mean glucose, time above 250 and below 70 mg/dL
      and CV, as bands; ``cgm:none`` without CGM.
    - ``pump``: Glooko pump and log tables present, daily insulin, alarms,
      days logged and Glooko medication names.

    Args:
        leak_tier: 1 to 5 (see the module docstring).
        episode_days: Rows this close to a DKA are removed in tiers 2+.
        max_tokens: Longest input sequence kept, ``[cls]`` included; longer
            ones are cut at the end. None keeps every token.

    Examples:
        >>> from pyhealth.tasks import DKAOracleOSF
        >>> task = DKAOracleOSF(leak_tier=2)
        >>> sample = task(patient)[0]  # doctest: +SKIP
        >>> sample["labs"][:3]  # doctest: +SKIP
        ['[cls]', 'a1c_max:9-10', 'a1c_mean:8-9']
    """

    task_name: str = "DKAOracleOSF"

    def __init__(self, leak_tier: int = 1, episode_days: int = 7,
                 max_tokens: Optional[int] = None) -> None:
        if leak_tier not in (1, 2, 3, 4, 5):
            raise ValueError("leak_tier must be 1, 2, 3, 4 or 5")
        self.leak_tier = leak_tier
        self.episode = timedelta(days=episode_days)
        self.max_tokens = max_tokens
        # Part of the set_task cache key: raise it when the task's output
        # changes, so cached samples from older code are not reused.
        self.version = 2
        self.input_schema: Dict[str, Any] = {s: "sequence" for s in self.stream_names}
        self.output_schema: Dict[str, Any] = {"label": "binary"}
        super().__init__()

    @staticmethod
    def tables() -> List[str]:
        """The OSFDKADataset tables this task reads."""
        return [DX_TABLE, SOCIAL_TABLE, MEDS_TABLE, PH_TABLE, A1C_TABLE, CPEP_TABLE,
                BASEPOP_TABLE, DEPRESSION_TABLE, MYCHART_TABLE, WELLNESS_TABLE,
                OFFICE_TABLE, DEXCOM_TABLE, GLOOKO_CGM_TABLE, *GLOOKO_PUMP_TABLES]

    @property
    def stream_names(self) -> Tuple[str, ...]:
        """Input sequences: the nine streams, or one flat ``tokens`` (tier 4+)."""
        return (FLAT_STREAM,) if self.leak_tier >= 4 else STREAMS

    # -- helpers ------------------------------------------------------------

    def _near(self, time: Optional[datetime], dkas: List[datetime]) -> bool:
        return time is not None and any(abs(time - d) <= self.episode for d in dkas)

    def _kept(self, events: Iterable[Any], dkas: List[datetime], near_csns: Set[str]) -> List[Any]:
        """Events left after the tier's episode removal."""
        if self.leak_tier == 1:
            return list(events)
        return [e for e in events
                if not self._near(event_time(e), dkas)
                and str(getattr(e, "pat_enc_csn_id", "") or "") not in near_csns]

    def _counts(self, tokens: List[str]) -> List[str]:
        """Drops utilization counts in tier 3 and up."""
        if self.leak_tier < 3:
            return tokens
        return [t for t in tokens if not t.startswith("n_") and ":n_" not in t]

    @staticmethod
    def _values(events: Iterable[Any], column: str) -> List[Tuple[Optional[datetime], float]]:
        out = []
        for e in events:
            v = to_float(getattr(e, column, None))
            if v is not None:
                out.append((event_time(e), v))
        out.sort(key=lambda p: (p[0] is None, p[0] or datetime.min))
        return out

    @staticmethod
    def _lab_tokens(name: str, points, edges) -> List[str]:
        if not points:
            return []
        values = [v for _, v in points]
        return [f"{name}_max:{band(max(values), edges)}",
                f"{name}_mean:{band(float(np.mean(values)), edges)}",
                f"{name}_last:{band(values[-1], edges)}",
                f"n_{name}:{count_band(len(values))}"]

    # -- streams ------------------------------------------------------------

    def streams(self, patient: Any, cgm: Optional["pl.DataFrame"] = None) -> Dict[str, List[str]]:
        """The patient's token streams, without CLS or padding.

        Args:
            patient: A :class:`~pyhealth.data.Patient`.
            cgm: The patient's :func:`~pyhealth.tasks.dka_osf.cgm_frame`, if
                already computed.
        """
        dkas = dka_times(patient)
        base = patient.get_events(event_type=BASEPOP_TABLE)
        near_csns = set()
        if self.leak_tier >= 2:
            near_csns = {str(getattr(e, "pat_enc_csn_id", "") or "") for e in base
                         if self._near(event_time(e), dkas)} - {""}
        base = self._kept(base, dkas, near_csns)
        dx = self._kept(patient.get_events(event_type=DX_TABLE), dkas, near_csns)
        social = self._kept(patient.get_events(event_type=SOCIAL_TABLE), dkas, near_csns)
        meds = self._kept(patient.get_events(event_type=MEDS_TABLE), dkas, near_csns)
        s: Dict[str, List[str]] = {}

        codes = []
        for e in sorted(dx, key=lambda e: (event_time(e) is None, event_time(e) or datetime.min)):
            for code in split_codes(getattr(e, "current_icd10_list", None)):
                code = code.replace(".", "").strip().upper()
                if not code or is_dka_code(code):
                    continue
                if self.leak_tier >= 2 and code.startswith(EPISODE_CODE_PREFIXES):
                    continue
                codes.append("dx:" + code)
        s["diagnoses"] = list(dict.fromkeys(codes))

        if self.leak_tier >= 4:
            meds = [e for e in meds if not episode_med(getattr(e, "name", None),
                                                       getattr(e, "order_route", None))]
        s["medications"] = list(dict.fromkeys(
            t for e in meds for t in med_tokens(getattr(e, "name", None))))

        labs = []
        a1c = self._values(self._kept(patient.get_events(event_type=A1C_TABLE), dkas, near_csns),
                           "a1cvalue")
        labs += self._lab_tokens("a1c", [p for p in a1c if 3 <= p[1] <= 25],
                                 (6, 7, 8, 9, 10, 12))
        cpep = self._values(self._kept(patient.get_events(event_type=CPEP_TABLE), dkas, near_csns),
                            "cpepvalue")
        labs += self._lab_tokens("cpep", cpep, (0.1, 0.6, 2.0))
        if self.leak_tier == 1:
            ph = [v for _, v in self._values(patient.get_events(event_type=PH_TABLE), "phvalue")
                  if 6.5 <= v <= 8.0]
            if ph:
                labs += [f"ph_min:{band(min(ph), (7.0, 7.25, 7.3, 7.35))}",
                         f"n_ph:{count_band(len(ph))}"]
        s["labs"] = self._counts(labs)

        enc = []
        if self.leak_tier < 3:
            csns = {str(getattr(e, "pat_enc_csn_id", "") or "") for e in base} - {""}
            stays = {str(getattr(e, "pat_enc_csn_id", "") or "") for e in base
                     if word(getattr(e, "hosp_admsn_time", None))} - {""}
            enc += [f"enc:{w}" for w in dict.fromkeys(
                word(getattr(e, "enctype", None)) for e in base) if w]
            enc += [f"n_enc:{count_band(len(csns))}", f"n_inpatient:{count_band(len(stays))}"]
            times = [t for t in (event_time(e) for e in base) if t is not None]
            if times:
                years = (max(times) - min(times)).days / 365.25
                enc.append(f"record_years:{band(years, (0.5, 1, 2, 5, 10))}")
        s["encounters"] = enc

        demo = []
        rows = list(base) + list(dx)
        gender = next((w for w in (word(getattr(e, "gender", None)) for e in rows) if w), None)
        if gender:
            demo.append(f"sex:{gender}")
        ages = [a for a in (to_float(getattr(e, "ageatencounter", None)) for e in rows)
                if a is not None and 0 <= a < 120]
        if ages:
            demo.append(f"age:{band(max(ages), (13, 18, 26, 41, 65))}")
        for column, name in (("pt_race", "race"), ("ethnicity", "eth"), ("ptlanguage", "lang"),
                             ("payor_name", "payor"), ("instype", "instype")):
            demo += [f"{name}:{w}" for w in dict.fromkeys(
                word(getattr(e, column, None)) for e in base) if w]
        zips = [str(getattr(e, "zipcode", "") or "").strip()[:3] for e in base]
        zips = [z for z in zips if len(z) == 3 and z.isdigit()]
        if zips:
            demo.append(f"zip3:{Counter(zips).most_common(1)[0][0]}")
        bmis = [b for b in (to_float(getattr(e, "bmi_calc", None)) for e in rows + list(social))
                if b is not None and 10 <= b <= 100]
        if bmis:
            demo.append(f"bmi_max:{band(max(bmis), (18.5, 25, 30, 35, 40))}")
        s["demographics"] = demo

        s["social"] = [f"{c}:{w}" for c in SOCIAL_COLUMNS for w in dict.fromkeys(
            word(getattr(e, c, None)) for e in social) if w]

        flags = []
        for table, columns, short in FLAG_TABLES:
            events = patient.get_events(event_type=table)
            if events:
                flags.append(f"has:{short}")
            for c in columns:
                if c == "zde" and self.leak_tier >= 4:
                    flags += [f"{short}:visittype={w}" for w in dict.fromkeys(
                        v for e in events for v in visit_types(getattr(e, c, None)))]
                    continue
                flags += [f"{short}:{c}={w}" for w in dict.fromkeys(
                    word(getattr(e, c, None)) for e in events) if w]
        s["flags"] = flags

        s["cgm"] = self._cgm_tokens(patient, cgm)
        s["pump"] = self._counts(self._pump_tokens(patient))
        if self.leak_tier >= 4:
            for name in STATIC_STREAMS:
                s[name] = []
            for name in s:
                s[name] = [t for t in s[name]
                           if not t.startswith("has:") and t not in ("cgm:yes", "cgm:none")]
        return s

    def sources(self, patient: Any, has_cgm: bool) -> List[str]:
        """Which data sources the patient has at all, before any cuts.

        Not a model input: the presence-only baseline and the coverage check
        use it to measure how much "having the data" alone separates labels.
        """
        out = ["cgm"] if has_cgm else []
        for name, tables in (
            ("diagnoses", (DX_TABLE,)), ("medications", (MEDS_TABLE,)),
            ("a1c", (A1C_TABLE,)), ("c_peptide", (CPEP_TABLE,)), ("ph", (PH_TABLE,)),
            ("social", (SOCIAL_TABLE,)), ("pump", GLOOKO_PUMP_TABLES),
            *((short, (table,)) for table, _, short in FLAG_TABLES),
        ):
            if any(patient.get_events(event_type=t) for t in tables):
                out.append(name)
        return out

    def _cgm_tokens(self, patient: Any, cgm: Optional["pl.DataFrame"] = None) -> List[str]:
        cgm = cgm_frame(patient) if cgm is None else cgm
        if cgm.height == 0:
            return ["cgm:none"]
        v = cgm["value"].to_numpy().astype(float)
        days = cgm["timestamp"].dt.date().n_unique()
        cv = float(v.std() / v.mean()) if v.mean() > 0 else 0.0
        return self._counts([
            "cgm:yes",
            f"n_cgm_days:{count_band(days)}",
            f"cgm_mean:{band(float(v.mean()), (140, 155, 180, 210, 240))}",
            f"cgm_above250:{band(float((v > 250).mean()), (0.05, 0.10, 0.25, 0.50))}",
            f"cgm_below70:{band(float((v < 70).mean()), (0.01, 0.04, 0.10))}",
            f"cgm_cv:{band(cv, (0.30, 0.36, 0.45))}",
        ])

    def _pump_tokens(self, patient: Any) -> List[str]:
        tokens = []
        for table in GLOOKO_PUMP_TABLES:
            events = patient.get_events(event_type=table)
            if not events:
                continue
            short = table.replace("glooko_", "")
            tokens.append(f"has:{short}")
            days = {(t.year, t.month, t.day) for t in (event_time(e) for e in events) if t}
            tokens.append(f"n_{short}_days:{count_band(len(days))}")
            if table == "glooko_insulin":
                totals = [x for x in (to_float(getattr(e, "total_insulin_u", None))
                                      for e in events) if x is not None and x >= 0]
                if totals:
                    tokens.append(f"insulin_daily:{band(float(np.mean(totals)), (20, 40, 60, 100))}")
            if table == "glooko_alarms":
                tokens.append(f"n_alarms:{count_band(len(events))}")
            if table == "glooko_medication":
                tokens += [f"gmed:{w}" for w in dict.fromkeys(
                    word(getattr(e, "name", None)) for e in events) if w]
        if any(word(getattr(e, "insulin_u", None))
               for e in patient.get_events(event_type=DEXCOM_TABLE)):
            tokens.append("has:dexcom_insulin")
        return tokens

    def __call__(self, patient: Any) -> List[Dict[str, Any]]:
        """Builds the patient's one sample.

        Args:
            patient: A :class:`~pyhealth.data.Patient`.

        Returns:
            One sample with ``patient_id``, the streams and ``label``.
        """
        from .dka_osf import dka_label

        cgm = cgm_frame(patient)
        has_cgm = cgm.height > 0
        if self.leak_tier == 5 and not has_cgm:
            return []
        sample: Dict[str, Any] = {"patient_id": patient.patient_id}
        streams = self.streams(patient, cgm)
        if self.leak_tier >= 4:
            # One flat set: a source the patient lacks adds nothing, no [none].
            sample[FLAT_STREAM] = [CLS] + list(dict.fromkeys(
                t for tokens in streams.values() for t in tokens))
        else:
            for name, tokens in streams.items():
                sample[name] = [CLS] + (tokens or [NONE])
        if self.max_tokens is not None:
            for name in self.stream_names:
                sample[name] = sample[name][:self.max_tokens]
        sample["label"] = dka_label(patient)
        sample["has_cgm"] = int(has_cgm)
        sample["sources"] = self.sources(patient, has_cgm)
        return [sample]
