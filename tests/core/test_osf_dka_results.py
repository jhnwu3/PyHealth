import importlib.util
import tempfile
import unittest
from pathlib import Path

PATH = Path(__file__).parents[2] / "examples" / "osf_dka_results.py"
spec = importlib.util.spec_from_file_location("osf_dka_results", PATH)
collector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(collector)

# Invented log; SECRET marks text that must never be copied.
LOG = """[09:00:00] Stage setup: start
  code commit 0123abcd
  settings: task=multimodal seed=42 fields=treatment+labs note=SECRET max_segments=SECRET
  root: /private/SECRET/raw
Train: 400 samples
Model SECRET
Model RNN
  model: RNN, 99,585 parameters
Epochs: 2
--- Train epoch-0, step-2 ---
loss: 0.9
--- Eval epoch-0, step-2 ---
roc_auc: 0.6
SECRET: 0.5
Epoch 1 / 2: 50%\rEpoch 1 / 2: 100%
[09:01:00] Stage train: done in 60s, peak memory 1.0 GB
Test results (RNN):
  roc_auc: 0.7000
  loss: SECRET
Test results per patient (85 patients, 4 with DKA):
  roc_auc: 0.8000 (95% interval 0.60 to 0.90)
[without labs]
Test results per patient (85 patients, 33 with DKA):
  roc_auc: 0.7500
Model StageNet
--- Train epoch-0, step-2 ---
loss: 0.8
ValueError: SECRET
"""


class TestOSFDKAResults(unittest.TestCase):
    def test_reads_metrics(self):
        rows, history = collector.parse_log(LOG)
        self.assertEqual(
            [(r["model"], r["inputs"], r["status"]) for r in rows],
            [("RNN", "all", "ok"), ("RNN", "without labs", "ok"),
             ("StageNet", "all", "unfinished")],
        )
        self.assertEqual(rows[0]["segment_roc_auc"], "0.7000")
        self.assertEqual(rows[0]["patient_roc_auc_low"], "0.60")
        self.assertEqual(rows[0]["train_minutes"], "1.0")
        self.assertEqual(rows[0]["fields"], "treatment+labs")
        self.assertNotIn("segment_roc_auc", rows[1])
        self.assertEqual(rows[1]["patient_roc_auc"], "0.7500")
        self.assertEqual(history[0]["val_roc_auc"], "0.6")
        self.assertEqual(history[0]["train_loss"], "0.9")

    def test_drops_other_text_and_small_counts(self):
        rows, history = collector.parse_log(LOG)
        self.assertNotIn("SECRET", repr(rows) + repr(history))
        self.assertEqual(rows[0]["test_dka_patients"], "<11")
        self.assertEqual(rows[1]["test_dka_patients"], "33")

    def test_merge_replaces_same_run(self):
        rows, _ = collector.parse_log(LOG)
        columns = collector.RESULT_COLUMNS
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "results.csv"
            for _ in range(2):
                merged = collector.merge(path, columns, rows, {rows[0]["run"]})
            self.assertEqual(len(merged), len(rows))
            merged = collector.merge(path, columns, [{**rows[0], "run": "other"}], {"other"})
            self.assertEqual(len(merged), len(rows) + 1)

    def test_plot(self):
        _, history = collector.parse_log(LOG)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.png"
            collector.plot_history(history, path)
            self.assertGreater(path.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()


class TestTrainerLog(unittest.TestCase):
    def test_reads_trainer_log(self):
        log = ("2026-12-20 16:27:53 RNN(\n  (rnn): GRU(SECRET)\n)\n"
               "2026-12-20 16:27:53 Epochs: 3\n"
               "2026-12-20 16:27:54 --- Train epoch-0, step-5 ---\n"
               "2026-12-20 16:27:54 loss: 0.9000\n"
               "2026-12-20 16:27:55 --- Eval epoch-0, step-5 ---\n"
               "2026-12-20 16:27:55 roc_auc: 0.5500\n")
        rows, history = collector.parse_log(log, trainer_run="20261220-162753")
        self.assertEqual((rows[0]["run"], rows[0]["model"], rows[0]["epochs"]),
                         ("20261220-162753", "RNN", "3"))
        self.assertEqual((history[0]["train_loss"], history[0]["val_roc_auc"]), ("0.9000", "0.5500"))
        self.assertNotIn("SECRET", repr(rows))
