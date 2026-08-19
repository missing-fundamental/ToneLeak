from __future__ import annotations

import unittest

import numpy as np

from toneleak.touch_metrics import SAMPLE_RATE, output_metrics


class TouchMetricTests(unittest.TestCase):
    def test_identical_audio_has_zero_error(self) -> None:
        time = np.arange(SAMPLE_RATE, dtype=np.float32) / SAMPLE_RATE
        audio = (0.1 * np.sin(2 * np.pi * 220 * time)).astype(np.float32)
        metrics = output_metrics(audio, audio, include_vibrato=True)
        for value in metrics.values():
            self.assertAlmostEqual(value, 0.0, places=6)

    def test_level_change_increases_dynamics_error(self) -> None:
        time = np.arange(SAMPLE_RATE, dtype=np.float32) / SAMPLE_RATE
        reference = (0.1 * np.sin(2 * np.pi * 220 * time)).astype(np.float32)
        metrics = output_metrics(reference * 0.5, reference)
        self.assertGreater(metrics["rms_envelope_rmse_db"], 5.0)

    def test_short_audio_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least"):
            output_metrics(np.zeros(100), np.zeros(100))


if __name__ == "__main__":
    unittest.main()
