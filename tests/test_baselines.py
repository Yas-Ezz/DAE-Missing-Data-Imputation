from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from src.baselines import build_imputer, fit_imputer
from src.evaluation import preserve_observed
from src.experiments.exp01_classical_baselines import checkpoint
from src.experiments.exp01_scoring import codebooks, decode, score_predictions
from src.preprocessing import group_split, scale_available_training
from src.utils import load_config


class BaselineTests(TestCase):
    def test_grouped_rows_are_partitioned_and_seeded(self):
        groups = np.repeat(np.arange(20), np.tile([1, 2], 10))
        values = np.column_stack((groups, groups ** 2))
        first = group_split(values, 42)
        second = group_split(values, 42)
        changed = group_split(values, 123)
        np.testing.assert_array_equal(np.sort(np.concatenate(list(first.values()))), np.arange(len(groups)))
        self.assertEqual(sum(len(np.unique(groups[rows])) for rows in first.values()), 20)
        self.assertTrue(any(not np.array_equal(first[name], changed[name]) for name in first))
        for name in first:
            np.testing.assert_array_equal(first[name], second[name])

    def test_incomplete_scaling_has_no_access_to_hidden_values(self):
        data = np.array([[1., 6.], [2., 4.], [3., 9.]])
        mask = np.array([[1, 0], [1, 1], [0, 1]])
        scaler, train = scale_available_training(data, mask)
        altered = data.copy()
        altered[mask == 0] = 1e20
        replay, replay_train = scale_available_training(altered, mask)
        np.testing.assert_array_equal(scaler.mean_, [1.5, 6.5])
        np.testing.assert_array_equal(scaler.var_, replay.var_)
        np.testing.assert_array_equal(train, replay_train)
        with self.assertRaisesRegex(ValueError, "All-missing"):
            scale_available_training(data, mask * [1, 0])

    def test_models_fit_test_separately_and_are_reproducible(self):
        rng = np.random.default_rng(42)
        train = rng.normal(size=(50, 4))
        train[::4, 1] = np.nan
        test = rng.normal(size=(5, 4))
        test[::2, 2] = np.nan
        mask = np.isfinite(test)
        config = load_config("configs/exp01_classical_baselines.yaml")
        for name, candidates in config["models"].items():
            with self.subTest(model=name):
                predictions = []
                for _ in range(2):
                    model = build_imputer(name, candidates[0], 42)
                    fit_imputer(model, train)
                    completed = preserve_observed(test, model.transform(test), mask)
                    np.testing.assert_equal(completed.shape, test.shape)
                    self.assertTrue(np.isfinite(completed).all())
                    np.testing.assert_array_equal(completed[mask], test[mask])
                    predictions.append(completed)
                np.testing.assert_allclose(*predictions)

    def test_discrete_scoring_uses_available_codes_and_valid_rank_pairs(self):
        names = ("AGE", "EDUCATION", "PAY_0")
        types = dict(zip(names, ("continuous", "categorical", "ordinal")))
        available = np.array([[3, 0, -1], [4, 2, 0], [8, np.nan, 2]])
        books = codebooks(names, available)
        np.testing.assert_array_equal(decode(np.array([1.]), books[1]), [0])
        raw = np.array([[3., 2., 1.], [9., 0., -2.]])
        estimate = np.array([[4., 0., 2.], [9., 0., 0.]])
        mask = np.array([[0, 0, 0], [1, 0, 0]])
        scores, _, _ = score_predictions(raw, estimate, raw, mask, estimate, names, types, books)
        self.assertEqual(scores["categorical_accuracy_all"], 0.5)
        self.assertEqual(scores["categorical_accuracy_documented"], 0.0)
        self.assertEqual(scores["ordinal_rank_count"], 1)
        self.assertEqual(scores["ordinal_rank_mae"], 1.0)

    def test_checkpoint_resumes_and_recovers_missing_artifact(self):
        with TemporaryDirectory() as temporary:
            base = Path(temporary)
            state, artifact = base / "state.json", base / "prediction"
            calls = []

            def compute():
                calls.append(True)
                artifact.write_bytes(b"predictions")
                return {"rmse": 1.0}

            result = checkpoint(state, compute, artifact)
            self.assertEqual(result, checkpoint(state, compute, artifact))
            self.assertEqual(len(calls), 1)
            artifact.unlink()
            self.assertEqual(result, checkpoint(state, compute, artifact))
            self.assertEqual(len(calls), 2)

