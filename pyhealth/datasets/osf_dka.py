"""OSF HealthCare diabetic ketoacidosis (DKA) extract."""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import narwhals as nw
import polars as pl
import yaml

from .base_dataset import SOURCE_ROW, BaseDataset
from .osf_dka_config import PATIENT_ID, STANDARD_TIME_FORMAT, prepare_osf_dka

logger = logging.getLogger(__name__)

BUNDLED_CONFIG = Path(__file__).parent / "configs" / "osf_dka.yaml"


class _StandardTimes:
    """A ``preprocess_<table>`` hook for :class:`OSFDKADataset`.

    Rewrites the event-time column in one format, so BaseDataset can parse
    columns that mix formats; values no format fits become blank. For a lab
    panel table, also drops rows without that panel's value and repeated
    rows.
    """

    def __init__(self, table: str, column: str, formats: Sequence[str],
                 value_column: Optional[str] = None, attributes: Sequence[str] = ()):
        self.__name__ = f"preprocess_{table}"
        self.column = column
        self.formats = list(formats)
        self.value_column = value_column
        self.attributes = list(attributes)

    def __call__(self, frame: nw.LazyFrame) -> nw.LazyFrame:
        text = pl.col(self.column).cast(pl.String).str.strip_chars()
        parsed = pl.coalesce(
            [text.str.to_datetime(fmt, strict=False, time_unit="ms") for fmt in self.formats]
            or [pl.lit(None, dtype=pl.Datetime("ms"))]
        )
        df = frame.to_native().with_columns(
            parsed.dt.strftime(STANDARD_TIME_FORMAT).alias(self.column)
        )
        frame = nw.from_native(df)
        if self.value_column:
            frame = frame.filter(~nw.col(self.value_column).is_null()).unique(
                subset=[PATIENT_ID, *self.attributes], keep="first", order_by=[SOURCE_ROW]
            )
        return frame


class OSFDKADataset(BaseDataset):
    """OSF HealthCare's DKA extract (request RITM0187468), with glucose data.

    The extract is a set of Epic Clarity CSV files, keyed by ``pat_mrn_id``.
    Table names are the lowercased file names, e.g.
    ``ritm0187468_json6_labs`` for ``RITM0187468_json6_Labs.csv``. Dexcom
    and Glooko glucose exports, which carry names but no MRN, are linked to
    MRNs and loaded as ``dexcom_events`` and ``glooko_<kind>`` tables (e.g.
    ``glooko_cgm``, ``glooko_bolus``). Every table is joined on
    ``pat_mrn_id`` into one timeline per patient.

    On first use, or when the inputs change, the dataset prepares itself
    with :func:`~pyhealth.datasets.osf_dka_config.prepare_osf_dka`:

    1. Links the glucose exports to MRNs (if ``dexcom_dir`` or
       ``glooko_root`` is given and no patient map exists yet).
    2. Flattens them into MRN-keyed CSVs.
    3. Writes the YAML config from the real CSV headers: each table's event
       time and the date formats it uses, per-panel lab tables
       (``ritm0187468_json6_labs_ph``, ``_a1c``, ``_cpep``) timed by their
       result times, and the glucose tables. ``pat_name`` is left out.

    Event times are rewritten in one format as each table loads, so columns
    that mix date formats load without error.

    Getting the data:
        The data is protected health information. It is only available on
        NCSA Nightingale to members of the approved project.

    Args:
        root: Directory containing the OSF CSV files.
        tables: Tables to load. Defaults to the ones
            :class:`~pyhealth.tasks.DKAPredictionOSF` reads: diagnoses, social
            history, pH and A1C results, and the base population. Its
            ``tables()`` method lists them, with the glucose tables if asked.
        dataset_name: Name of the dataset. Defaults to ``"osf_dka"``.
        config_path: A YAML config to use as is, skipping preparation.
            Defaults to the generated config in ``derived_dir``.
        dexcom_dir: Directory of ``Clarity_Export_*.csv`` files.
        glooko_root: Directory holding the ``'First Last'`` Glooko folders.
        derived_dir: Where the patient map, glucose tables and config are
            written. Defaults to ``<root>/glucose``. Must be in protected
            storage: the map holds paths, which contain names.
        rebuild: Redo linking, flattening and the config, as
            ``examples/osf_dka_prepare_glucose.py`` does.
        event_times: Event-time column per table, overriding
            :data:`~pyhealth.datasets.osf_dka_config.EVENT_TIMES`.
        keep_columns: Identifier columns to load anyway, e.g. ``["pat_name"]``.
        prepare_workers: Processes reading glucose files during preparation.
            Defaults to ``num_workers`` (a BaseDataset argument), else 1.
        **kwargs: Passed to :class:`~pyhealth.datasets.BaseDataset`, e.g.
            ``cache_dir``, ``num_workers`` and ``dev``. Pass ``cache_dir``
            inside your project's protected storage: the cache holds
            processed copies of the data.

    Examples:
        >>> from pyhealth.datasets import OSFDKADataset
        >>> dataset = OSFDKADataset(
        ...     root="/path/to/osf_dka_csv",
        ...     dexcom_dir="/path/to/dexcom",
        ...     glooko_root="/path/to/glooko",
        ...     tables=["ritm0187468_json3a_dx_hx_revised",
        ...             "ritm0187468_json6_labs_ph", "dexcom_events", "glooko_cgm"],
        ...     cache_dir="/path/to/protected/cache",
        ... )
    """

    DEFAULT_TABLES: List[str] = [
        "ritm0187468_json3a_dx_hx_revised",
        "ritm0187468_json4a_social_hx_revised",
        "ritm0187468_json6_labs_ph",
        "ritm0187468_json6_labs_a1c",
        "ritm0187468_json7_basepop_with_race_eth",
    ]

    def __init__(
        self,
        root: str,
        tables: Optional[List[str]] = None,
        dataset_name: Optional[str] = None,
        config_path: Optional[str] = None,
        dexcom_dir: Optional[str] = None,
        glooko_root: Optional[str] = None,
        derived_dir: Optional[str] = None,
        rebuild: bool = False,
        event_times: Optional[Dict[str, str]] = None,
        keep_columns: Sequence[str] = (),
        prepare_workers: Optional[int] = None,
        **kwargs,
    ) -> None:
        #: What preparation did on this call: counts per step that ran
        #: (``map``, ``glucose``, ``tables``) and the ``config`` path. Counts,
        #: formats and column names only.
        self.preparation: Dict[str, object] = {}
        if config_path is None:
            try:
                self.preparation = prepare_osf_dka(
                    root, dexcom_dir, glooko_root, derived_dir, rebuild,
                    event_times, keep_columns,
                    workers=prepare_workers or kwargs.get("num_workers") or 1,
                )
                config_path = self.preparation["config"]
                for step in ("map", "glucose"):
                    if step in self.preparation:
                        logger.info("OSF DKA %s step: %s", step, self.preparation[step])
            except OSError as error:
                if dexcom_dir or glooko_root or rebuild or not Path(root).is_dir():
                    raise  # preparation was asked for: don't silently skip it
                logger.warning(
                    "Could not prepare the OSF DKA data (%s); using the bundled config",
                    type(error).__name__,
                )
                config_path = str(BUNDLED_CONFIG)
        self._add_time_hooks(config_path)
        super().__init__(
            root=root,
            tables=list(tables) if tables is not None else list(self.DEFAULT_TABLES),
            dataset_name=dataset_name or "osf_dka",
            config_path=config_path,
            **kwargs,
        )

    def _add_time_hooks(self, config_path: str) -> None:
        """Adds a ``preprocess_<table>`` hook for each table whose config
        lists ``source_time_formats``."""
        tables = yaml.safe_load(Path(config_path).read_text()).get("tables", {})
        for name, cfg in tables.items():
            formats = cfg.get("source_time_formats")
            if cfg.get("timestamp") and formats is not None:
                setattr(self, f"preprocess_{name}", _StandardTimes(
                    name, cfg["timestamp"], formats, cfg.get("value_column"),
                    cfg.get("attributes", []),
                ))
