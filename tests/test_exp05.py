from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from src.experiments.exp01_classical_baselines import checkpoint
from src.experiments.exp03_training import loss_components, combined_loss
from src.experiments.exp05_cross_dataset import evaluate, rank_architectures
from src.experiments.exp05_inputs import chronological_indices, load_gas
from src.experiments.exp05_training import SensorDAE
from src.experiments.exp04_metrics import nested_masks
from src.models import count_parameters
from src.preprocessing import scale_available_training
from src.utils import load_config


class SensorTests(TestCase):
    def test_loaded_features_exclude_gas_class_and_batch(self):
        gas, _ = load_gas(load_config("configs/exp05_cross_dataset.yaml"))
        self.assertEqual(gas.values.shape, (13910, 128))
        self.assertEqual(gas.names, tuple(f"sensor_feature_{i}" for i in range(1, 129)))
        self.assertEqual(len(gas.batches), len(gas.values))
        self.assertEqual(sum(gas.quality["batch_sizes"].values()), 13910)

    def test_dimension_shapes_and_counts(self):
        for widths, count in (([256, 256, 512, 256, 128], 361600), ([256, 128, 256, 128, 128], 115328)):
            model = SensorDAE(widths, .1)
            self.assertEqual(model(torch.zeros(3, 256)).shape, (3, 128))
            self.assertEqual(count_parameters(model), count)
        with self.assertRaises(ValueError):
            SensorDAE([46, 256, 128], 0)

    def test_nonoverlapping_contiguous_chronology(self):
        batches = np.array([1, 2, 2, 3, 4, 5])
        groups = chronological_indices(batches, {"train": [1, 2], "validation": [3], "test": [4, 5]})
        self.assertEqual([len(r) for r in groups.values()], [3, 1, 2])
        for allocation in ({"train": [1, 3], "validation": [2], "test": [4, 5]},
                           {"train": [1, 2], "validation": [3], "test": [3, 4, 5]}):
            with self.assertRaises(ValueError):
                chronological_indices(batches, allocation)

    def test_unavailable_training_values_cannot_change_scaling_or_gradients(self):
        values = np.array([[1., 2.], [9., 4.], [3., 6.]])
        available = np.array([[1, 1], [0, 1], [1, 0]], dtype=np.uint8)
        left, _ = scale_available_training(values, available)
        values[available == 0] = 1e10
        right, matrix = scale_available_training(values, available)
        np.testing.assert_array_equal(left.mean_, right.mean_)
        self.assertTrue(np.isnan(matrix[available == 0]).all())
        target = torch.tensor(matrix, dtype=torch.float32)
        eligible = torch.tensor(available, dtype=torch.bool)
        observed = eligible.clone()
        observed[0, 0] = False
        pred = torch.randn_like(target, requires_grad=True)
        combined_loss(loss_components(pred, target, eligible, observed, "hybrid", .8)).backward()
        self.assertTrue(torch.all(pred.grad[~eligible] == 0))

    def test_selection_ignores_test_order_and_requires_all_seeds(self):
        rows = [{"protocol": "A", "seed": n, "architecture": m,
                 "validation_rmse": v, "test_rmse": -v} for n in (42, 123, 2026)
                for m, v in (("compact", .5), ("wide", .6))]
        self.assertEqual(rank_architectures(rows, [42, 123, 2026])["A"][0]["architecture"], "compact")
        with self.assertRaises(ValueError):
            rank_architectures(rows[:-1], [42, 123, 2026])

    def test_paired_masks_cached_prediction_replay_and_continuous_scoring(self):
        raw = np.arange(24, dtype=float).reshape(12, 2)
        scaler = StandardScaler().fit(raw[:6])
        data = SimpleNamespace(values=raw, names=("f1", "f2"), batches=np.array([1] * 6 + [2] * 6))
        anchor = np.tile(np.array([[0, 1], [1, 0]], dtype=np.uint8), (3, 1))
        masks = nested_masks(anchor, [20, 50], 42, 505, 2)
        np.testing.assert_array_equal(anchor, masks[20])
        np.testing.assert_array_equal(masks[50], nested_masks(anchor, [20, 50], 42, 505, 2)[50])
        case = {"indices": {"test": np.arange(6, 12)}, "scaler": scaler, "masks": {"test": masks},
                "meta": {"split_sha256": {"test": "test"}}}
        record = {"model": "optimized_dae"}
        config = {"warmup_rows": 2, "timing_repeats": 2}
        with TemporaryDirectory() as folder:
            path, metadata = Path(folder) / "a.npz", Path(folder) / "a.json"

            def measure(observed, mask):
                return np.where(mask, 1e9, 0.)

            def compute():
                return evaluate(data, case, measure, record, 20, config, path, False)

            scored = checkpoint(metadata, compute, path)
            with np.load(path, allow_pickle=False) as saved:
                delta = saved["truth_std"] - saved["prediction_std"]
                self.assertEqual(len(delta), int((anchor == 0).sum()))
                self.assertAlmostEqual(scored["rmse"], np.sqrt(np.mean(delta**2)))
                self.assertAlmostEqual(scored["mae"], np.mean(np.abs(delta)))
                self.assertEqual(scored["batch_scores"][0]["batch"], 2)
                self.assertFalse(any("categorical" in key or "ordinal" in key for key in scored))
            with patch("src.experiments.exp05_cross_dataset.evaluate", side_effect=AssertionError) as callback:
                self.assertEqual(checkpoint(metadata, callback, path), scored)
                callback.assert_not_called()

