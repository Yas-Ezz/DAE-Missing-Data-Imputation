import json
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest import TestCase

import numpy as np

from src.preprocessing import prepare


class PreprocessingTests(TestCase):
    def setUp(self):
        self.values = np.arange(200, dtype=float).reshape(100, 2)

    def test_partition_is_disjoint_complete_and_reproducible(self):
        first, second = prepare(self.values), prepare(self.values)
        self.assertEqual([len(rows) for rows in first.indices.values()], [70, 15, 15])
        np.testing.assert_array_equal(np.sort(np.concatenate(list(first.indices.values()))), np.arange(100))
        for name, rows in first.indices.items():
            np.testing.assert_array_equal(rows, second.indices[name])
            np.testing.assert_array_equal(first.clean[name], self.values[rows])

    def test_scaler_uses_only_training_and_keeps_ground_truth(self):
        original = prepare(self.values)
        shifted = self.values.copy()
        shifted[original.indices["validation"]] += 10000
        shifted[original.indices["test"]] -= 5000
        result = prepare(shifted)
        np.testing.assert_array_equal(result.scaler.mean_, original.scaler.mean_)
        np.testing.assert_array_equal(result.scaler.var_, original.scaler.var_)
        np.testing.assert_allclose(result.standardized["train"].mean(axis=0), 0, atol=1e-12)
        np.testing.assert_array_equal(result.clean["test"], shifted[result.indices["test"]])

    def test_indices_and_scaler_metadata_are_saved(self):
        result = prepare(self.values, seed=2026)
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            result.save(directory, {"source": "synthetic"})
            with np.load(directory / "split_indices.npz") as saved:
                np.testing.assert_array_equal(saved["validation"], result.indices["validation"])
            metadata = json.loads((directory / "preprocessing.json").read_text())
            self.assertEqual(metadata["seed"], 2026)
            self.assertEqual(metadata["scaler"]["fit_rows"], 70)
            np.testing.assert_array_equal(metadata["scaler"]["scale"], result.scaler.scale_)

    def test_incomplete_ground_truth_is_rejected(self):
        self.values[0, 0] = np.nan
        with self.assertRaises(ValueError):
            prepare(self.values)

