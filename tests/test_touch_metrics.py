from __future__ import annotations

import unittest

import numpy as np

from toneleak.touch_metrics import SAMPLE_RATE, output_metrics, pitch_metrics


def tone(
    duration: float = 3.0,
    f0: float = 196.0,
    vibrato_hz: float = 0.0,
    vibrato_cents: float = 0.0,
    bend_cents: float = 0.0,
) -> np.ndarray:
    """Synthesize a tone with known vibrato and a linear bend as pitch ground truth."""

    time = np.arange(int(duration * SAMPLE_RATE)) / SAMPLE_RATE
    cents = vibrato_cents * np.sin(2 * np.pi * vibrato_hz * time) + bend_cents * (
        time / duration
    )
    frequency = f0 * 2 ** (cents / 1_200.0)
    phase = 2 * np.pi * np.cumsum(frequency) / SAMPLE_RATE
    return (0.1 * np.sin(phase)).astype(np.float32)


class TouchMetricTests(unittest.TestCase):
    def test_identical_audio_has_zero_error(self) -> None:
        audio = tone(duration=1.0, f0=220.0)
        metrics = output_metrics(audio, audio, include_pitch=True)
        for key, value in metrics.items():
            if key == "vibrato_rate_error_hz":
                self.assertTrue(np.isnan(value))
            else:
                self.assertAlmostEqual(value, 0.0, places=5)

    def test_level_change_increases_dynamics_error(self) -> None:
        reference = tone(duration=1.0, f0=220.0)
        metrics = output_metrics(reference * 0.5, reference)
        self.assertGreater(metrics["rms_envelope_rmse_db"], 5.0)

    def test_short_audio_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least"):
            output_metrics(np.zeros(100), np.zeros(100))

    def test_vibrato_extent_recovers_injected_depth(self) -> None:
        metrics = pitch_metrics(tone(vibrato_hz=6.0, vibrato_cents=50.0), tone())
        self.assertGreaterEqual(metrics["vibrato_extent_error_cents"], 40.0)
        self.assertLessEqual(metrics["vibrato_extent_error_cents"], 55.0)
        self.assertLess(metrics["bend_depth_error_cents"], 10.0)

    def test_bend_depth_recovers_injected_bend(self) -> None:
        metrics = pitch_metrics(tone(bend_cents=200.0), tone())
        self.assertGreaterEqual(metrics["bend_depth_error_cents"], 180.0)
        self.assertLessEqual(metrics["bend_depth_error_cents"], 215.0)
        self.assertLess(metrics["vibrato_extent_error_cents"], 8.0)

    def test_vibrato_and_bend_are_separated(self) -> None:
        metrics = pitch_metrics(
            tone(vibrato_hz=6.0, vibrato_cents=50.0, bend_cents=200.0),
            tone(bend_cents=200.0),
        )
        self.assertLess(metrics["bend_depth_error_cents"], 10.0)
        self.assertGreaterEqual(metrics["vibrato_extent_error_cents"], 38.0)
        self.assertLessEqual(metrics["vibrato_extent_error_cents"], 55.0)

    def test_vibrato_rate_error_measures_rate_difference(self) -> None:
        metrics = pitch_metrics(
            tone(vibrato_hz=5.0, vibrato_cents=50.0),
            tone(vibrato_hz=7.0, vibrato_cents=50.0),
        )
        self.assertAlmostEqual(metrics["vibrato_rate_error_hz"], 2.0, delta=0.5)
        self.assertLess(metrics["vibrato_extent_error_cents"], 5.0)

    def test_vibrato_rate_resolves_sub_hertz_differences(self) -> None:
        metrics = pitch_metrics(
            tone(vibrato_hz=6.0, vibrato_cents=50.0),
            tone(vibrato_hz=6.5, vibrato_cents=50.0),
        )
        self.assertAlmostEqual(metrics["vibrato_rate_error_hz"], 0.5, delta=0.15)

    def test_pitch_mae_keeps_tail_differences(self) -> None:
        reference = tone()
        shifted = tone(f0=196.0 * 2 ** (100.0 / 1_200.0))
        estimate = reference.copy()
        length = len(estimate)
        estimate[int(0.7 * length) : int(0.9 * length)] = shifted[
            int(0.7 * length) : int(0.9 * length)
        ]
        metrics = pitch_metrics(estimate, reference)
        self.assertGreaterEqual(metrics["pitch_contour_mae_cents"], 12.0)


if __name__ == "__main__":
    unittest.main()
