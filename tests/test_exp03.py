import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn

from src.experiments.exp03_hyperparameter_tuning import (
    fingerprint_config, make_spec, rank, search_design, trial_identity,
)
from src.experiments.exp03_training import combined_loss, fit, loss_components, model_for
from src.experiments.exp02_dae_architectures import score_test
from src.experiments.exp02_verify import verify_prediction
from src.training import predict
from src.utils import load_config


class LossTests(TestCase):
    def test_known_losses_and_unavailable_targets(self):
        available = torch.tensor([[True, True, True, False]])
        observed = torch.tensor([[True, False, False, False]])
        target = torch.tensor([[0., 0., 0., float("nan")]])
        clean_hidden = torch.tensor([[0., 0., 0., 1e8]])
        for objective, alpha, answer in (("full", None, 14 / 3), ("missing", None, 6.5),
                                          ("hybrid", .5, 3.75), ("hybrid", .8, 5.4)):
            gradients = []
            for values in (target, clean_hidden):
                pred = torch.tensor([[1., 2., 3., 4.]], requires_grad=True)
                loss = combined_loss(loss_components(pred, values, available, observed, objective, alpha))
                self.assertAlmostEqual(loss.item(), answer, places=5)
                loss.backward()
                self.assertEqual(pred.grad[0, -1], 0)
                gradients.append(pred.grad)
            torch.testing.assert_close(*gradients)

    def test_empty_components(self):
        prediction = torch.tensor([[3.]])
        targets = torch.tensor([[1.]])
        yes, no = torch.tensor([[True]]), torch.tensor([[False]])
        self.assertIsNone(combined_loss(loss_components(prediction, targets, yes, yes, "missing")))
        self.assertEqual(combined_loss(loss_components(prediction, targets, yes, yes, "hybrid", .8)), 4)
        self.assertIsNone(combined_loss(loss_components(prediction, targets, no, no, "hybrid", .5)))

    def test_tunable_model_keeps_linear_output_and_mask_dimensions(self):
        for arch, width in (("DAE-02", 23), ("DAE-04", 46)):
            for activation, cls in (("ReLU", nn.ReLU), ("Tanh", nn.Tanh), ("LeakyReLU", nn.LeakyReLU)):
                model = model_for({"architecture": arch, "hidden": [64, 64], "activation": activation, "dropout": .2})
                self.assertEqual(tuple(model(torch.zeros(3, width)).shape), (3, 23))
                self.assertIsInstance(model.network[1], cls)
                self.assertIsInstance(model.network[2], nn.Dropout)
                self.assertIsInstance(model.network[-1], nn.Linear)

    def test_tunable_model_holdout_artifact_replays_and_ignores_observed_predictions(self):
        raw = np.random.default_rng(42).normal(size=(6, 23))
        mask = np.ones(raw.shape, dtype=np.uint8)
        mask[::2, :] = 0
        columns = tuple(f"value_{i}" for i in range(raw.shape[1]))
        types = dict.fromkeys(columns, "continuous")
        scaler = StandardScaler().fit(raw[:3])
        dataset = SimpleNamespace(values=raw, names=columns, feature_types=types)
        case = {"indices": {"test": np.arange(len(raw))}, "scaler": scaler,
                "masks": {"test": mask}, "books": {}}
        model = model_for({"architecture": "DAE-04", "hidden": [16], "activation": "Tanh", "dropout": .1})

        def infer(truth, observed, value):
            result = predict(model, truth, observed, 3)
            result[observed == 1] = value
            return result, 0

        with TemporaryDirectory() as directory:
            path = Path(directory) / "prediction.npz"
            before = score_test(dataset, case, lambda t, m: infer(t, m, 2), path)
            after = score_test(dataset, case, lambda t, m: infer(t, m, 1e9), path)
            with np.load(path, allow_pickle=False) as artifact:
                replay, _, count = verify_prediction(artifact, raw, scaler.transform(raw), mask,
                                                     scaler, columns, types, {})
        self.assertEqual(count, 69)
        self.assertEqual(before["rmse"], after["rmse"])
        self.assertEqual(after["rmse"], replay["rmse"])
        self.assertEqual(after["mae"], replay["mae"])


class SearchTests(TestCase):
    def setUp(self):
        self.config = load_config("configs/exp03_hyperparameter_tuning.yaml")
        self.training = load_config("configs/exp02_dae_architectures.yaml")["training"]

    def test_reproducible_search_with_reference(self):
        ranks = {p: {a: [{"spec": make_spec(self.training, a, "missing")}] for a in ("DAE-02", "DAE-04")}
                 for p in ("A", "B")}
        design = search_design(self.config, self.training, ranks)
        self.assertEqual(design, search_design(self.config, self.training, ranks))
        for trials in design["sampled"].values():
            self.assertEqual(len({fingerprint_config(spec) for spec in trials}), 16)
            self.assertEqual(trials[0], design["reference"])
            self.assertTrue(all(s["max_epochs"] == 150 and s["patience"] == 15 for s in trials))

    def test_selection_uses_validation_and_simpler_tie_break(self):
        a, b = make_spec(self.training, "DAE-02"), make_spec(self.training, "DAE-04")
        state = [{"spec": a, "seed": 42, "parameters": 10, "validation_rmse": .50005,
                  "training_seconds": 1, "test_rmse": .9},
                 {"spec": b, "seed": 42, "parameters": 20, "validation_rmse": .5,
                  "training_seconds": 2, "test_rmse": .1}]
        self.assertEqual(rank(state)[0]["spec"], b)
        self.assertEqual(rank(state, .0001)[0]["spec"], a)
        self.assertEqual(fingerprint_config(dict(reversed(list(a.items())))), fingerprint_config(a))
        self.assertNotEqual(trial_identity("A", 42, a, "hash"), trial_identity("B", 42, a, "hash"))

    def test_dropout_resume_reproduces_weights_and_completed_reuse(self):
        rng = np.random.default_rng(3)
        rows = rng.normal(size=(16, 23))
        available = rng.random(rows.shape) > .2
        valid = rng.normal(size=(8, 23))
        observed = rng.random(valid.shape) > .2
        spec = {**make_spec(self.training, "DAE-04", "hybrid", .8), "dropout": .2,
                "batch_size": 8, "hidden": [12], "max_epochs": 3}
        args = (spec, 42, rows, available, valid, observed)
        from src.experiments.exp03_training import save_checkpoint

        def interrupt(path, state):
            save_checkpoint(path, state)
            raise InterruptedError

        with TemporaryDirectory() as directory:
            path = Path(directory) / "resume.pt"
            expected = fit(*args, Path(directory) / "continuous.pt", "same")
            with patch("src.experiments.exp03_training.save_checkpoint", side_effect=interrupt):
                with self.assertRaises(InterruptedError):
                    fit(*args, path, "same")
            actual = fit(*args, path, "same")
            with patch("src.experiments.exp03_training.save_checkpoint") as save:
                fit(*args, path, "same")
                save.assert_not_called()
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                fit(*args, path, "other")
        self.assertTrue(math.isfinite(actual["best"]["rmse"]))
        self.assertEqual(actual["best"]["rmse"], expected["best"]["rmse"])
        for key, weights in actual["best"]["weights"].items():
            torch.testing.assert_close(weights, expected["best"]["weights"][key], rtol=0, atol=0)

