from __future__ import annotations

import unittest
from dataclasses import replace

from toneleak.manifest import (
    ManifestError,
    ManifestRecord,
    summarize,
    tone_counterfactual_pairs,
    touch_contrast_pairs,
    validate_manifest,
)


def record(sample_id: str, dry_id: str, tone_id: str, **changes: str) -> ManifestRecord:
    values = {
        "sample_id": sample_id,
        "dataset": "pilot",
        "dry_id": dry_id,
        "dry_path": f"{dry_id}.wav",
        "wet_path": f"{sample_id}.wav",
        "start_seconds": 0.0,
        "end_seconds": 4.0,
        "player_id": "player-a",
        "guitar_id": "les-paul",
        "pickup_id": "bridge",
        "content_id": "riff-01",
        "technique_id": "bend;vibrato",
        "tone_id": tone_id,
        "split": "train",
    }
    values.update(changes)
    return ManifestRecord(**values)


class ManifestTests(unittest.TestCase):
    def setUp(self) -> None:
        self.records = [
            record("a-clean", "dry-a", "clean"),
            record("a-drive", "dry-a", "drive"),
            record(
                "b-clean",
                "dry-b",
                "clean",
                player_id="player-b",
                guitar_id="strat",
                split="test",
            ),
            record(
                "b-drive",
                "dry-b",
                "drive",
                player_id="player-b",
                guitar_id="strat",
                split="test",
            ),
        ]

    def test_valid_factorial_manifest(self) -> None:
        validate_manifest(self.records)
        summary = summarize(self.records)
        self.assertEqual(summary["tone_counterfactual_pairs"], 2)
        self.assertEqual(summary["touch_contrast_pairs"], 2)

    def test_tone_pairs_hold_exact_performance_constant(self) -> None:
        pairs = tone_counterfactual_pairs(self.records)
        self.assertEqual({pair.changed for pair in pairs}, {("tone_id",)})
        self.assertTrue(all("dry_id" in pair.controlled for pair in pairs))

    def test_touch_pairs_hold_content_and_tone_constant(self) -> None:
        pairs = touch_contrast_pairs(self.records)
        self.assertTrue(pairs)
        self.assertTrue(
            all(pair.controlled == ("dataset", "content_id", "tone_id") for pair in pairs)
        )
        self.assertTrue(all("dry_id" in pair.changed for pair in pairs))

    def test_rejects_cross_split_dry_performance(self) -> None:
        invalid = list(self.records)
        invalid[1] = replace(invalid[1], split="test")
        with self.assertRaisesRegex(ManifestError, "inconsistent split"):
            validate_manifest(invalid)

    def test_rejects_duplicate_render_for_same_tone(self) -> None:
        invalid = list(self.records)
        invalid[1] = replace(invalid[1], tone_id="clean")
        with self.assertRaisesRegex(ManifestError, "repeats a tone_id"):
            validate_manifest(invalid)


if __name__ == "__main__":
    unittest.main()
