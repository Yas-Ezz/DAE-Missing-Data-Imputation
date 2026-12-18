from unittest import TestCase

import numpy as np

from src.masking import mar_mask, masked_inputs, mcar_mask


class MaskingTests(TestCase):
    def test_fixed_mcar_masks_have_correct_rates_and_encoding(self):
        for rate in (0.1, 0.2, 0.3, 0.4, 0.5):
            with self.subTest(rate=rate):
                mask = mcar_mask((300, 30), rate, 42)
                self.assertEqual(set(np.unique(mask)), {0, 1})
                np.testing.assert_array_equal(mask, mcar_mask(mask.shape, rate, 42))
                self.assertAlmostEqual((mask == 0).mean(), rate, delta=0.02)

    def test_training_generator_advances_and_replays(self):
        first, second = np.random.default_rng(123), np.random.default_rng(123)
        masks = [mcar_mask((30, 10), 0.4, first) for _ in range(2)]
        self.assertFalse(np.array_equal(*masks))
        for mask in masks:
            np.testing.assert_array_equal(mask, mcar_mask(mask.shape, 0.4, second))

    def test_mar_depends_only_on_observed_conditioning_features(self):
        data = np.zeros((1000, 8))
        data[:, 0] = np.linspace(-2, 2, len(data))
        mask = mar_mask(data, 0.4, [0], 2026)
        data[:, 1:] = 123
        np.testing.assert_array_equal(mask, mar_mask(data, 0.4, [0], 2026))
        np.testing.assert_array_equal(mask[:, 0], 1)
        eligible = mask[:, 1:] == 0
        self.assertAlmostEqual(eligible.mean(), 0.4, delta=0.02)
        self.assertGreater(eligible[-250:].mean(), eligible[:250].mean())

    def test_model_inputs_follow_convention(self):
        clean = np.array([[4.0, 3.0], [0.0, 2.0]])
        mask = np.array([[0, 1], [1, 0]])
        classical, neural, explicit = masked_inputs(clean, mask)
        np.testing.assert_array_equal(np.isnan(classical), mask == 0)
        np.testing.assert_array_equal(neural, [[0, 3], [0, 0]])
        np.testing.assert_array_equal(explicit, mask)
        np.testing.assert_array_equal(clean, [[4, 3], [0, 2]])

