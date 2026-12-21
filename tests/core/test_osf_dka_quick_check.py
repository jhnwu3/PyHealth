import contextlib
import importlib.util
import io
import unittest
from pathlib import Path

import numpy as np

from pyhealth.datasets import create_sample_dataset
from pyhealth.models import RNN

PATH = Path(__file__).parents[2] / "examples" / "osf_dka_quick_check.py"
spec = importlib.util.spec_from_file_location("osf_dka_quick_check", PATH)
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


def invented(n_patients=40, segments=4, steps=24):
    """Patients with DKA (label 1) have higher glucose; a fifth is missing."""
    rng = np.random.default_rng(0)
    samples = []
    for p in range(n_patients):
        for s in range(segments):
            x = 140 + 60 * (p % 2) + rng.normal(0, 40) + rng.normal(0, 5, steps)
            x[rng.random(steps) < 0.2] = np.nan
            samples.append({
                "patient_id": f"p{p}", "record_id": f"p{p}_{s}", "label": p % 2,
                "glucose": {"time": list(range(steps)), "values": x[:, None]},
            })
    return samples


class TestQuickCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.samples = invented()
        cls.data = create_sample_dataset(
            cls.samples, {"glucose": "dense_series"}, {"label": "binary"})

    def test_measures_are_in_mg_dl(self):
        rows, labels, _ = check.glucose_measures(self.data)
        raw = self.samples[0]["glucose"]["values"]
        self.assertAlmostEqual(rows[0, 0], np.nanmean(raw), places=2)
        self.assertAlmostEqual(rows[0, 6], 100 * np.isfinite(raw).mean(), places=4)
        self.assertEqual(labels.sum(), 80)

    def test_finds_planted_signal(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            result = check.quick_check("RNN", lambda: RNN(self.data), self.data, self.data,
                                       "cpu", steps=60, batch_size=32)
        self.assertGreater(result["planted"], 0.9)
        self.assertGreater(result["memorize"], 0.7)
        self.assertIn("work", out.getvalue())
        self.assertNotIn("p0", out.getvalue())


if __name__ == "__main__":
    unittest.main()


class TestCoverageTable(unittest.TestCase):
    def test_bins_and_median(self):
        import sys

        sys.path.insert(0, str(PATH.parent))
        spec = importlib.util.spec_from_file_location(
            "osf_dka_prediction", PATH.parent / "osf_dka_prediction.py")
        prediction = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(prediction)
        hourly = {1: {"glucose": [0.0, 0.1, 0.3, 0.6, 0.9, 1.0]},
                  0: {"glucose": [0.0, 0.0, 1.0, 1.0]}}
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            prediction.print_coverage(hourly)
        dka, no_dka = out.getvalue().splitlines()[2:4]
        self.assertEqual(dka.split()[1:], ["DKA"] + ["17%"] * 6 + ["45%"])
        self.assertEqual(no_dka.split(), ["no", "DKA", "50%", "0%", "0%", "0%", "0%", "50%", "50%"])
