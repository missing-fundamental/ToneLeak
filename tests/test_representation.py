from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from toneleak.representation import _matched_factorial_mask, run


class RepresentationAuditTests(unittest.TestCase):
    def test_factorial_mask_drops_incomplete_content(self) -> None:
        players = np.asarray(["a", "a", "b", "b", "a"])
        contents = np.asarray(["full", "full", "full", "full", "partial"])
        tones = np.asarray(["x", "y", "x", "y", "x"])
        self.assertEqual(
            _matched_factorial_mask(players, contents, tones).tolist(),
            [True, True, True, True, False],
        )

    def test_run_reports_tone_and_source_probes(self) -> None:
        features = []
        players = []
        tones = []
        contents = []
        dry_ids = []
        techniques = []
        for content_index in range(20):
            for player_index, player in enumerate(("a", "b")):
                for tone_index, tone in enumerate(("clean", "gain")):
                    features.append([float(player_index), float(tone_index)])
                    players.append(player)
                    tones.append(tone)
                    contents.append(f"content-{content_index}")
                    dry_ids.append(f"dry-{content_index}-{player}")
                    techniques.append("vibrato" if content_index % 2 else "harmonic")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "features.npz"
            np.savez_compressed(
                path,
                features=np.asarray(features),
                feature_name=np.asarray("synthetic"),
                dry_id=np.asarray(dry_ids),
                tone_id=np.asarray(tones),
                technique_id=np.asarray(techniques),
                player_id=np.asarray(players),
                content_id=np.asarray(contents),
            )
            report = run(path)
        self.assertEqual(report["matched_contents"], 20)
        self.assertGreater(report["tone_utility_probe"]["mean_balanced_accuracy"], 0.9)
        self.assertGreater(
            report["source_combination_probe_all_tones"]["mean_balanced_accuracy"], 0.9
        )


if __name__ == "__main__":
    unittest.main()
