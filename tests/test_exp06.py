from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
from sklearn.preprocessing import StandardScaler

from src.experiments.exp01_classical_baselines import checkpoint, load_json
from src.experiments.exp06_analysis import paired_changes
from src.experiments.exp06_mar_evaluation import evaluate, mask_plan, source_inputs
from src.experiments.exp06_masks import calibrate, paired_masks
from src.utils import load_config


class MARTests(unittest.TestCase):
    def setUp(self):
        self.train = np.linspace(-2, 2, 200)
        self.test = np.linspace(-2, 2, 1000)
        self.cal = calibrate(self.train, .2, 1.)

    def test_logistic_and_matched_uniform(self):
        masks, probability = paired_masks(self.test, 20, 3, self.cal, [606, 1, 42])
        self.assertTrue(np.all(np.diff(probability) > 0))
        self.assertAlmostEqual(self.cal["expected_training_pct"], 20)
        self.assertTrue(all(mask[:, 3].all() for mask in masks.values()))
        self.assertEqual(np.count_nonzero(masks["MAR"] == 0), np.count_nonzero(masks["MCAR"] == 0))
        self.assertGreater(np.mean(masks["MAR"][:200]) - np.mean(masks["MAR"][-200:]), .20)
        self.assertLess(abs(np.mean(masks["MCAR"][:200]) - np.mean(masks["MCAR"][-200:])), .03)

    def test_training_only_and_hidden_values_irrelevant(self):
        data = np.column_stack([np.r_[self.train, self.test], np.arange(1200)])
        config = dict(conditioning={"d": "condition"}, seeds=[42], rates=[20], slope=1., namespace=606)
        a = dict(indices={"train": np.arange(200), "test": np.arange(200, 1200)}, split_sha256="test")
        available = np.ones((200, 2), dtype=np.uint8)
        available[:40, 0] = 0
        b = {**a, "available": available, "training_mask_sha256": "B"}
        cases = {("d", "A", 42): a, ("d", "B", 42): b}
        datasets = {"d": SimpleNamespace(names=("condition", "target"), values=data)}
        masks, rows, _, _ = mask_plan(config, datasets, cases)
        self.assertAlmostEqual(rows[0]["mean"], self.train[40:].mean())
        data[:40, 0] += 10000
        data[:, 1] -= 900
        repeat, changed, _, _ = mask_plan(config, datasets, cases)
        self.assertEqual(rows, changed)
        for key in masks:
            np.testing.assert_array_equal(masks[key], repeat[key])
        data[200:, 0] += 2
        _, shifted, _, _ = mask_plan(config, datasets, cases)
        self.assertEqual(rows, shifted)

    def test_invalid_calibration(self):
        for training, rate, slope in (([], .2, 1), ([1, 1], .2, 1), ([1, 2], .2, 0), ([1, 2], 0, 1)):
            with self.assertRaises(ValueError):
                calibrate(training, rate, slope)

    def test_resume_and_observed_preservation(self):
        raw = np.arange(12, dtype=float).reshape(4, 3)
        scaler = StandardScaler().fit(raw)
        mask = np.ones_like(raw, dtype=np.uint8)
        mask[[0, 2], 1] = 0
        truth = scaler.transform(raw)
        case = {"indices": {"test": np.arange(4)}, "scaler": scaler}
        data = SimpleNamespace(values=raw, names=("a", "b", "c"))
        def transform(values, observed):
            np.testing.assert_array_equal(observed, mask)
            return np.where(observed, values + 1000, values + 2)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.npz"
            note = path.with_suffix(".json")
            row = checkpoint(note, lambda: evaluate(data, case, mask, transform, path, [5]), path)
            self.assertAlmostEqual(row["rmse"], 2)
            self.assertAlmostEqual(row["mae"], 2)
            self.assertEqual(row["per_feature"][0]["count"], 0)
            self.assertEqual(row, checkpoint(note, lambda: self.fail("Repeated transform"), path))
            self.assertEqual(row, load_json(note))
            with np.load(path) as saved:
                np.testing.assert_allclose(saved["prediction_std"] - truth[saved["row"], saved["feature"]], 2)

    def test_paired_delta(self):
        shared = dict(dataset="d", protocol="B", requested_pct=20, model="mean", seed=42,
                      split_sha256="s", model_sha256="m", missing_cells=10)
        mar = dict(shared, mechanism="MAR", rmse=1.5, mae=.25)
        mcar = dict(shared, mechanism="MCAR", rmse=1., mae=.5)
        row, = paired_changes([mar, mcar])
        self.assertEqual((row["rmse_delta"], row["mae_delta"], row["rmse_relative_pct"], row["mae_relative_pct"]),
                         (.5, -.25, 50., -50.))
        with self.assertRaises(ValueError):
            paired_changes([mar, dict(mcar, missing_cells=9)])

    @unittest.skipUnless(Path("results/exp05_cross_dataset/integrity.json").exists()
                         and Path("data/processed").exists(), "Frozen local artifacts required")
    def test_frozen_inputs_compatible_and_shared(self):
        config = load_config("configs/exp06_mar_evaluation.yaml")
        datasets, cases, models, _ = source_inputs(config)
        masks, _, meta, _ = mask_plan(config, datasets, cases)
        self.assertEqual(len(models), 60)
        self.assertEqual(len(masks), 24)
        for row in meta:
            cases_for_mask = [case for (dataset, _, seed), case in cases.items()
                              if (dataset, seed) == (row["dataset"], row["seed"])]
            self.assertEqual(len(cases_for_mask), 2)
            self.assertTrue(all(case["split_sha256"] == row["split_sha256"] for case in cases_for_mask))

