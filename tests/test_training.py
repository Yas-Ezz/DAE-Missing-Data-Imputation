from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np
from sklearn.preprocessing import StandardScaler

from src.experiments.exp01_classical_baselines import fingerprint
from src.experiments.exp02_dae_architectures import rank_validation, score_test
from src.experiments.exp02_inputs import verify_partition
from src.experiments.exp02_verify import verify_prediction
from src.preprocessing import SPLITS


class ArtifactTests(TestCase):
    def test_matching_fingerprints_and_mutated_mask(self):
        rows = np.arange(12).reshape(3, 4)
        arrays = {name: part for name, part in zip(SPLITS, rows)}
        arrays.update({f"{name}_mask": np.ones((4, 2), dtype=np.uint8) for name in SPLITS})
        metadata = {"seed": 42, "sizes": dict.fromkeys(SPLITS, 4),
                    "split_hashes": {n: fingerprint(arrays[n].astype("<i8")) for n in SPLITS},
                    "mask_hashes": {n: fingerprint(arrays[f"{n}_mask"]) for n in SPLITS}}
        verify_partition(arrays, metadata, (12, 2))
        arrays["train_mask"][0, 0] = 0
        with self.assertRaisesRegex(ValueError, "differs"):
            verify_partition(arrays, metadata, (12, 2))

    def test_artifact_metric_reproduction_and_observed_invariance(self):
        raw = np.array([[3., 0.], [9., 2.], [7., 1.]])
        mask = np.array([[0, 0], [1, 0], [1, 1]], dtype=np.uint8)
        scaler = StandardScaler().fit(raw)
        names = ("AGE", "EDUCATION")
        types = {"AGE": "continuous", "EDUCATION": "categorical"}
        dataset = SimpleNamespace(values=raw, names=names, feature_types=types)
        case = {"indices": {"test": np.arange(len(raw))}, "scaler": scaler,
                "masks": {"test": mask}, "books": {1: np.array([0., 1., 2.])}}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "prediction.npz"
            recorded = score_test(dataset, case,
                                  lambda truth, m: (np.where(m, np.nan, truth + 2), 0.0), path)
            with np.load(path) as artifact:
                scores, features, count = verify_prediction(
                    artifact, raw, scaler.transform(raw), mask, scaler, names, types, case["books"])
        self.assertAlmostEqual(scores["rmse"], 2)
        self.assertAlmostEqual(scores["mae"], 2)
        self.assertEqual(scores["rmse"], recorded["rmse"])
        self.assertEqual(features, recorded["per_feature"])
        self.assertEqual(count, 3)

    def test_selection_uses_validation_and_separates_protocols(self):
        rows = [
            {"protocol": "A", "seed": 42, "architecture": "DAE-01", "best_validation_rmse": .7, "rmse": .4},
            {"protocol": "A", "seed": 42, "architecture": "DAE-02", "best_validation_rmse": .5, "rmse": .9},
            {"protocol": "B", "seed": 42, "architecture": "DAE-01", "best_validation_rmse": .4, "rmse": .9},
        ]
        self.assertEqual(rank_validation(rows)["A"][0]["architecture"], "DAE-02")
        self.assertEqual(rank_validation(rows)["B"][0]["architecture"], "DAE-01")


@skipUnless(find_spec("torch") is not None, "CPU PyTorch is not installed")
class TorchTrainingTests(TestCase):
    def test_observation_mask_combination_and_reproducible_corruption(self):
        import torch
        from src.training import corrupt, model_input

        available = torch.tensor([[True, False, True], [False, True, True]])
        values = torch.tensor([[1., float("nan"), 2.], [float("inf"), 5., 7.]])
        left = corrupt(available, .2, torch.Generator().manual_seed(42))
        right = corrupt(available, .2, torch.Generator().manual_seed(42))
        self.assertTrue(torch.equal(left, right))
        self.assertFalse(left[~available].any())
        inputs = model_input(values, left, True)
        torch.testing.assert_close(inputs[:, :3], torch.where(left, values, 0.0))
        torch.testing.assert_close(inputs[:, 3:], left.float())
        self.assertEqual(tuple(model_input(values, left, False).shape), (2, 3))

    def test_losses_match_known_values_and_hidden_targets_have_no_gradient(self):
        import torch
        from src.training import eligible_mse

        prediction = torch.tensor([[1., 2., 3.]], requires_grad=True)
        targets = torch.tensor([[0., 0., 1.]])
        self.assertAlmostEqual(eligible_mse(prediction, targets, torch.ones_like(targets, dtype=torch.bool)).item(), 3)
        available = torch.tensor([[True, False, True]])
        missing = targets.clone()
        missing[~available] = torch.nan
        loss = eligible_mse(prediction, missing, available)
        self.assertEqual(loss.item(), 2.5)
        self.assertEqual(eligible_mse(prediction, targets, available).item(), loss.item())
        loss.backward()
        torch.testing.assert_close(prediction.grad, torch.tensor([[1., 0., 2.]]))

    def test_early_stopping_and_best_checkpoint_restore(self):
        import torch
        from src.models import DenoisingAutoencoder
        from src.training import restore_model, save_checkpoint, update_best

        model = DenoisingAutoencoder("DAE-01")
        best, stopped = update_best(model, None, 1, .5, 2)
        self.assertFalse(stopped)
        with torch.no_grad():
            next(model.parameters()).add_(1)
        best, stopped = update_best(model, best, 2, .7, 2)
        self.assertFalse(stopped)
        best, stopped = update_best(model, best, 3, .5, 2)
        self.assertTrue(stopped)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "best.pt"
            save_checkpoint(path, {"architecture": "DAE-01", "best": best})
            restored, _ = restore_model(path, "DAE-01")
        for key, weights in restored.state_dict().items():
            torch.testing.assert_close(weights, best["weights"][key])

    def test_interrupted_resume_matches_uninterrupted_training(self):
        import torch
        from src.training import save_checkpoint, train_fit

        rng = np.random.default_rng(2)
        train = rng.normal(size=(16, 23))
        available = np.ones_like(train, dtype=bool)
        available[::2, ::3] = False
        validation = rng.normal(size=(6, 23))
        mask = np.ones_like(validation, dtype=bool)
        mask[:, 5] = False
        settings = {"learning_rate": .001, "weight_decay": 0, "batch_size": 8,
                    "dynamic_rate": .2, "max_epochs": 3, "patience": 3}

        def interrupt(path, state):
            save_checkpoint(path, state)
            raise InterruptedError

        with TemporaryDirectory() as directory:
            base = Path(directory)
            args = ("DAE-03", 42, train, available, validation, mask, settings)
            reference = train_fit(*args, base / "reference.pt", "reference")
            with patch("src.training.save_checkpoint", side_effect=interrupt), self.assertRaises(InterruptedError):
                train_fit(*args, base / "resume.pt", "resume")
            resumed = train_fit(*args, base / "resume.pt", "resume")
        self.assertEqual(len(reference["history"]), len(resumed["history"]))
        self.assertEqual(reference["best"]["rmse"], resumed["best"]["rmse"])
        for key, weights in resumed["best"]["weights"].items():
            torch.testing.assert_close(weights, reference["best"]["weights"][key], rtol=0, atol=0)

