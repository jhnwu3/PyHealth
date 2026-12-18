"""OSF HealthCare diabetic ketoacidosis (DKA) extract."""

import logging
from pathlib import Path
from typing import List, Optional

from .base_dataset import BaseDataset

logger = logging.getLogger(__name__)


class OSFDKADataset(BaseDataset):
    """OSF HealthCare's DKA extract (request RITM0187468), loaded from CSV.

    The extract is a set of Epic Clarity CSV files, keyed by ``pat_mrn_id``.
    Table names are the lowercased file names, e.g.
    ``ritm0187468_json6_labs`` for ``RITM0187468_json6_Labs.csv``. See
    ``configs/osf_dka.yaml`` for every table and column.

    Getting the data:
        The data is protected health information. It is only available on
        NCSA Nightingale to members of the approved project.

    Args:
        root: Directory containing the CSV files.
        tables: Tables to load. Defaults to the four that
            :class:`~pyhealth.tasks.DKAPredictionOSF` reads: diagnoses, social
            history, labs and the base population.
        dataset_name: Name of the dataset. Defaults to ``"osf_dka"``.
        config_path: Path to a YAML config describing the tables. Defaults to
            ``<root>/glucose/osf_dka_glucose.yaml`` if
            :func:`~pyhealth.datasets.osf_dka_glucose.prepare_osf_glucose` has
            written it (adding the Dexcom and Glooko tables), else the
            bundled ``configs/osf_dka.yaml``.
        **kwargs: Passed to :class:`~pyhealth.datasets.BaseDataset`, e.g.
            ``cache_dir``, ``num_workers`` and ``dev``. Pass ``cache_dir``
            inside your project's protected storage: the cache holds
            processed copies of the data.

    Examples:
        >>> from pyhealth.datasets import OSFDKADataset
        >>> dataset = OSFDKADataset(
        ...     root="/path/to/osf_dka_csv",
        ...     cache_dir="/path/to/protected/cache",
        ... )
    """

    DEFAULT_TABLES: List[str] = [
        "ritm0187468_json3a_dx_hx_revised",
        "ritm0187468_json4a_social_hx_revised",
        "ritm0187468_json6_labs",
        "ritm0187468_json7_basepop_with_race_eth",
    ]

    def __init__(
        self,
        root: str,
        tables: Optional[List[str]] = None,
        dataset_name: Optional[str] = None,
        config_path: Optional[str] = None,
        **kwargs,
    ) -> None:
        if config_path is None:
            # prepare_osf_glucose writes a config that adds the glucose tables.
            prepared = Path(root) / "glucose" / "osf_dka_glucose.yaml"
            if prepared.exists():
                logger.info("Using the prepared glucose config in <root>/glucose")
                config_path = str(prepared)
            else:
                logger.info("No config path provided, using default config")
                config_path = str(Path(__file__).parent / "configs" / "osf_dka.yaml")
        super().__init__(
            root=root,
            tables=list(tables) if tables is not None else list(self.DEFAULT_TABLES),
            dataset_name=dataset_name or "osf_dka",
            config_path=config_path,
            **kwargs,
        )
