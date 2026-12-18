from importlib.util import find_spec
from unittest import TestCase, skipUnless


@skipUnless(find_spec("torch") is not None, "CPU PyTorch is not installed")
class ModelTests(TestCase):
    def test_architecture_shapes_activations_and_parameter_counts(self):
        import torch
        from torch import nn
        from src.models import DenoisingAutoencoder, count_parameters

        expected = {"DAE-01": (23, 749), "DAE-02": (23, 7057),
                    "DAE-03": (46, 1025), "DAE-04": (46, 7747)}
        for name, (features, parameters) in expected.items():
            with self.subTest(architecture=name):
                model = DenoisingAutoencoder(name)
                self.assertEqual(tuple(model(torch.zeros(5, features)).shape), (5, 23))
                self.assertEqual(count_parameters(model), parameters)
                self.assertIsInstance(model.network[-1], nn.Linear)
                self.assertTrue(all(isinstance(layer, nn.ReLU) for layer in model.network[1::2]))

