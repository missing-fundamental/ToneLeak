from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from toneleak.causal import (
    _cluster_bootstrap_mean_interval,
    _reference_content_map,
    run,
    select_ridge_alpha,
)


class CausalProtocolTests(unittest.TestCase):
    def test_reference_rotation_never_uses_the_query_content(self) -> None:
        contents = {"a", "b", "c", "d", "e"}
        techniques = {content: "vibrato" for content in contents}
        mapping = _reference_content_map(contents, techniques, offset=3)
        self.assertEqual(set(mapping), contents)
        self.assertTrue(all(query != reference for query, reference in mapping.items()))

    def test_reference_rotation_rejects_wrapped_self_reference(self) -> None:
        contents = {"a", "b", "c"}
        techniques = {content: "vibrato" for content in contents}
        with self.assertRaisesRegex(ValueError, "invalid"):
            _reference_content_map(contents, techniques, offset=3)

    def test_alpha_selection_does_not_read_outer_test_rows(self) -> None:
        rng = np.random.default_rng(4)
        features = rng.normal(size=(60, 4))
        targets = features[:, :2] + rng.normal(scale=0.05, size=(60, 2))
        contents = np.asarray([f"content-{index // 2:02d}" for index in range(60)])
        techniques = np.asarray(["a" if index < 30 else "b" for index in range(60)])
        outer_train = np.arange(60) < 48
        selected, scores = select_ridge_alpha(
            features, targets, contents, techniques, outer_train
        )
        altered = features.copy()
        altered[~outer_train] = 1e6
        selected_after, scores_after = select_ridge_alpha(
            altered, targets, contents, techniques, outer_train
        )
        self.assertEqual(selected, selected_after)
        self.assertEqual(scores, scores_after)

    def test_cluster_bootstrap_averages_repeated_cluster_rows(self) -> None:
        interval = _cluster_bootstrap_mean_interval(
            [1.0, 1.0, 1.0, 1.0], ["a", "a", "b", "b"]
        )
        self.assertEqual(interval, [1.0, 1.0])

    def test_run_rejects_zero_reference_rotations_before_io(self) -> None:
        with self.assertRaisesRegex(ValueError, "must be positive"):
            run(
                Path("missing-di.csv"),
                Path("missing-rendered.csv"),
                Path("missing-features.npz"),
                openamp_root=Path("missing-openamp"),
                reference_rotations=0,
            )


if __name__ == "__main__":
    unittest.main()
