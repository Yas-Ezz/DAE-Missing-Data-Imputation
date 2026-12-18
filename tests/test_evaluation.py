from unittest import TestCase

import numpy as np

from src.evaluation import (
    aggregate_seeds, categorical_accuracy, mae, missingness_percentage,
    per_feature_errors, preserve_observed, record_time, rmse,
)


class EvaluationTests(TestCase):
    def setUp(self):
        self.truth = [[1, 2, 3], [4, 5, 6]]
        self.pred = [[3, 10, 0], [99, 1, -99]]
        self.mask = [[0, 1, 1], [1, 0, 1]]

    def test_masked_rmse_mae_and_per_feature(self):
        self.assertAlmostEqual(rmse(self.truth, self.pred, self.mask), np.sqrt(10))
        self.assertEqual(mae(self.truth, self.pred, self.mask), 3)
        self.assertEqual(per_feature_errors(self.truth, self.pred, self.mask), [
            {"count": 1, "rmse": 2, "mae": 2}, {"count": 1, "rmse": 4, "mae": 4},
            {"count": 0, "rmse": None, "mae": None},
        ])
        self.assertAlmostEqual(missingness_percentage(self.mask), 100 / 3)

    def test_observed_predictions_are_ignored_and_observed_values_preserved(self):
        predictions = np.array(self.pred, dtype=float)
        predictions[np.asarray(self.mask, dtype=bool)] = np.nan
        self.assertEqual(rmse(self.truth, predictions, self.mask), rmse(self.truth, self.pred, self.mask))
        self.assertEqual(mae(self.truth, predictions, self.mask), 3)
        np.testing.assert_array_equal(
            preserve_observed(self.truth, predictions, self.mask), [[3, 2, 3], [4, 1, 6]]
        )

    def test_invalid_inputs_are_rejected(self):
        for prediction, mask in [
            ([[np.inf, 1, 1], [0, 0, 0]], self.mask),
            (self.pred, np.ones((2, 3))),
            (self.pred, [[2, 0, 1], [1, 0, 1]]),
            (self.pred[:1], self.mask),
            (self.pred, []),
        ]:
            with self.subTest(mask=mask), self.assertRaises(ValueError):
                rmse(self.truth, prediction, mask)

    def test_categorical_exact_match(self):
        scores = categorical_accuracy(self.truth, self.pred, self.mask, {0: [1, 3, 4], 2: [3, 6]})
        self.assertEqual(scores, {0: 0.0, 2: None})
        with self.assertRaises(ValueError):
            categorical_accuracy(self.truth, self.pred, self.mask, {0: [1, 4]})

    def test_seed_aggregation_and_timer(self):
        self.assertEqual(aggregate_seeds({42: 1.0, 123: 3.0, 2026: 2.0}),
                         {"count": 3, "mean": 2.0, "std": 1.0})
        record = {}
        with record_time(record):
            pass
        self.assertGreaterEqual(record["elapsed_seconds"], 0)

