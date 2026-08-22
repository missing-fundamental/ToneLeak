from __future__ import annotations

import unittest

from toneleak.reference_gcn import CORE_METRICS, _gate_c_decision


def ratios(*values: float) -> dict[str, float]:
    return dict(zip(CORE_METRICS, values, strict=True))


class GateCDecisionTests(unittest.TestCase):
    def test_quality_gate_failure_short_circuits(self) -> None:
        self.assertEqual(
            _gate_c_decision("fail", ratios(9.0, 9.0, 9.0, 9.0)),
            "model_quality_gate_failed",
        )

    def test_pilot_010_primary_checkpoint_is_generic_sensitivity(self) -> None:
        self.assertEqual(
            _gate_c_decision("pass", ratios(1.018, 1.030, 1.025, 1.055)),
            "generic_reference_sensitivity",
        )

    def test_pilot_010_seed_11_replicates_the_verdict(self) -> None:
        self.assertEqual(
            _gate_c_decision("pass", ratios(1.086, 1.289, 1.460, 1.428)),
            "generic_reference_sensitivity",
        )

    def test_source_specific_requires_three_metrics_above_upper(self) -> None:
        self.assertEqual(
            _gate_c_decision("pass", ratios(1.7, 1.6, 1.55, 1.1)),
            "source_specific_sensitivity",
        )

    def test_inert_source_direction(self) -> None:
        self.assertEqual(
            _gate_c_decision("pass", ratios(0.4, 0.5, 0.6, 1.2)),
            "source_direction_inert",
        )

    def test_split_verdict_when_no_rule_reaches_three(self) -> None:
        self.assertEqual(
            _gate_c_decision("pass", ratios(1.7, 1.6, 0.5, 0.4)),
            "split_verdict",
        )

    def test_degenerate_conditioning_is_not_scored(self) -> None:
        nan = float("nan")
        self.assertEqual(
            _gate_c_decision("pass", ratios(nan, nan, nan, nan)),
            "degenerate_conditioning_no_verdict",
        )

    def test_upper_threshold_is_inclusive_for_outcome_a(self) -> None:
        self.assertEqual(
            _gate_c_decision("pass", ratios(1.5, 1.5, 1.5, 1.0)),
            "source_specific_sensitivity",
        )


if __name__ == "__main__":
    unittest.main()
