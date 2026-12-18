from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from src.experiments.exp04_metrics import area, corruption_rate, nested_masks, relative_improvement, residual_quantiles
from src.experiments.exp03_training import combined_loss, loss_components
from src.experiments.exp01_classical_baselines import checkpoint, fingerprint
from src.experiments.exp02_verify import verify_prediction
from src.experiments.exp04_mcar_robustness import evaluate, load_baseline, measure


class RobustnessTests(TestCase):
    def test_nested_preservation_and_pairing(self):
        old = (np.random.default_rng(42).random((1000, 23)) >= .2).astype(np.uint8)
        rates = [10, 20, 30, 40, 50]
        a = nested_masks(old, rates, 42, 404, 2)
        b = nested_masks(old, rates, 42, 404, 2)
        np.testing.assert_array_equal(a[20], old)
        self.assertNotEqual(fingerprint(a[30]), fingerprint(nested_masks(old, rates, 42, 404, 1)[30]))
        for p in rates:
            self.assertEqual(fingerprint(a[p]), fingerprint(b[p]))
            self.assertAlmostEqual((a[p] == 0).mean(), p / 100, delta=.015)
        for lower, higher in zip(rates, rates[1:]):
            self.assertTrue(np.all(a[lower] >= a[higher]))

    def test_area_uses_trapezoids_even_for_nonmonotonic_errors(self):
        self.assertAlmostEqual(area([10, 20, 50], [1, 3, 1]), 2)
        self.assertAlmostEqual(area([.1, .5], [2, 4]), 3)
        with self.assertRaises(ValueError):
            area([20, 10], [2, 4])

    def test_relative_improvement_is_seed_level_and_signed(self):
        values = [relative_improvement(1, .5), relative_improvement(2, 2.5)]
        self.assertEqual(values, [50, -25])
        self.assertEqual(float(np.mean(values)), 12.5)
        with self.assertRaises(ValueError):
            relative_improvement(0, .5)

    def test_residual_quantiles(self):
        result = residual_quantiles(np.zeros(5), [0, -1, 2, 3, -4])
        self.assertEqual(result, {"p50": 2.0, "p75": 3.0, "p90": 3.6, "p95": 3.8, "p99": 3.96})

    def test_rate_matching_and_protected_targets(self):
        self.assertAlmostEqual(corruption_rate(.5, .2, .05)["additional_rate"], .375)
        self.assertFalse(corruption_rate(.1, .2, .05)["exact_feasible"])
        self.assertEqual(corruption_rate(.2, .2, .05)["matching"], "positive_floor")
        self.assertAlmostEqual(corruption_rate(.1, .2, .05)["expected_effective"], .24)
        p = torch.tensor([[1., 2., 3.]], requires_grad=True)
        a = torch.tensor([[True, False, True]])
        o = torch.tensor([[False, False, True]])
        loss = combined_loss(loss_components(p, torch.tensor([[0., torch.nan, 1.]]), a, o, "hybrid", .8))
        loss.backward()
        self.assertAlmostEqual(loss.item(), 1.6)
        self.assertEqual(p.grad[0, 1], 0)

    def test_timing_calls_reuse_transform_and_mask_inputs(self):
        seen = []

        def transform(values, mask):
            seen.append(len(values))
            self.assertTrue(np.isnan(values[mask == 0]).all())
            return np.nan_to_num(values)

        values = np.arange(12).reshape(6, 2)
        mask = np.array([[0, 1]] * 6)
        prediction, durations = measure(transform, values, mask, 2, 2, nan_input=True)
        self.assertEqual(seen, [2, 6, 6])
        self.assertEqual(len(durations), 2)
        self.assertEqual(prediction.shape, values.shape)

    def test_cached_fit_is_used_without_refit(self):
        train = np.array([[1., 3.], [2., 4.]])
        history = {"params": "{'strategy': 'mean'}"}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            model, original = load_baseline("mean", "A", 42, train, history, root, "run")
            with patch("src.experiments.exp04_mcar_robustness.fit_imputer",
                       side_effect=AssertionError("Unnecessary refit")):
                resumed, cached = load_baseline("mean", "A", 42, train, history, root, "run")
            self.assertEqual(original, cached)
            np.testing.assert_array_equal(model.statistics_, resumed.statistics_)
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                load_baseline("mean", "A", 42, train, history, root, "different")

    def test_resume_and_metric_replay_with_preserved_observed_values(self):
        raw = np.array([[2., 3.], [3., 1.], [4., 8.], [5., 3.]])
        mask = np.array([[0, 1], [1, 0], [0, 1], [1, 0]], dtype=np.uint8)
        scaler = StandardScaler().fit(raw[:2])
        names = ("AGE", "LIMIT_BAL")
        data = SimpleNamespace(values=raw, names=names, feature_types=dict.fromkeys(names, "continuous"))
        case = {"indices": {"test": np.arange(len(raw))}, "scaler": scaler, "books": {},
                "meta": {"split_hashes": {"test": "test"}}, "training_mask_sha256": "train"}
        config = {"warmup_rows": 2, "timing_repeats": 2}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "prediction.npz"
            record = Path(directory) / "record.json"
            result = checkpoint(record, lambda: evaluate(
                data, case, mask, lambda x, m: np.where(m, 1e9, 0.), config, path), path)
            with np.load(path, allow_pickle=False) as artifact:
                replay, _, count = verify_prediction(artifact, raw, scaler.transform(raw), mask, scaler,
                                                     names, data.feature_types, {})
            with patch("src.experiments.exp04_mcar_robustness.evaluate",
                       side_effect=AssertionError("Unexpected repeat inference")) as evaluator:
                resumed = checkpoint(record, evaluator, path)
        self.assertEqual(count, 4)
        self.assertEqual(result, resumed)
        self.assertEqual(replay["rmse"], result["rmse"])

