from __future__ import annotations

import unittest

import numpy as np

from toneleak.features import N_MELS, SAMPLE_RATE, logmel_summary


class FeatureTests(unittest.TestCase):
    def test_logmel_summary_is_finite_and_fixed_size(self) -> None:
        time = np.arange(SAMPLE_RATE, dtype=np.float32) / SAMPLE_RATE
        audio = np.sin(2 * np.pi * 440.0 * time).astype(np.float32)
        features = logmel_summary(audio)
        self.assertEqual(features.shape, (N_MELS * 4,))
        self.assertTrue(np.all(np.isfinite(features)))


if __name__ == "__main__":
    unittest.main()
