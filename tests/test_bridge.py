from __future__ import annotations

import unittest

import numpy as np

from toneleak.bridge import fit_reference_bridge


class ReferenceBridgeTests(unittest.TestCase):
    def test_centroid_is_source_invariant_and_projection_removes_directions(self) -> None:
        rng = np.random.default_rng(7)
        tones = np.asarray(["clean", "clean", "drive", "drive"] * 12)
        sources = np.asarray(["p1", "p2", "p1", "p2"] * 12)
        features = rng.normal(scale=0.01, size=(len(tones), 4))
        features[:, 0] += (tones == "drive") * 2.0
        features[:, 1] += (sources == "p2") * 2.0
        targets = np.stack(
            [(tones == "drive").astype(float), (tones == "clean").astype(float)], axis=1
        )
        train = np.arange(len(tones)) % 4 != 0
        bridge = fit_reference_bridge(
            features,
            tones,
            sources,
            targets,
            train,
            source_dimensions=1,
        )

        centroid = bridge.transform(features, tones, "tone_centroid")
        self.assertTrue(np.allclose(centroid[tones == "clean"], centroid[1]))
        projected = bridge.transform(features, tones, "source_projected")
        direction = bridge.source_directions[0]
        self.assertLess(np.max(np.abs(projected @ direction)), 1e-5)

    def test_unknown_mode_is_rejected(self) -> None:
        features = np.arange(32, dtype=float).reshape(8, 4)
        tones = np.asarray(["a", "a", "b", "b"] * 2)
        sources = np.asarray(["p1", "p2", "p1", "p2"] * 2)
        targets = np.ones((8, 2))
        bridge = fit_reference_bridge(features, tones, sources, targets, np.ones(8, bool))
        with self.assertRaisesRegex(ValueError, "unknown bridge mode"):
            bridge.transform(features, tones, "mystery")


if __name__ == "__main__":
    unittest.main()
