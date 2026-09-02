from __future__ import annotations

import unittest

import numpy as np

from toneleak.baseline import fixed_split_probe, grouped_probe


class BaselineTests(unittest.TestCase):
    def test_grouped_probe_handles_paired_classes(self) -> None:
        features = []
        labels = []
        groups = []
        for group_index in range(20):
            for class_index, label in enumerate(("a", "b")):
                features.append([float(class_index), float(group_index % 3)])
                labels.append(label)
                groups.append(f"group-{group_index}")
        result = grouped_probe(
            np.asarray(features), np.asarray(labels), np.asarray(groups), folds=5
        )
        self.assertGreater(result["mean_balanced_accuracy"], 0.9)

    def test_fixed_split_probe_does_not_refit_on_test_domain(self) -> None:
        train_features = np.asarray([[-2.0], [-1.0], [1.0], [2.0]])
        train_labels = np.asarray(["left", "left", "right", "right"])
        test_features = np.asarray([[-3.0], [-0.5], [0.5], [3.0]])
        test_labels = np.asarray(["left", "left", "right", "right"])
        result = fixed_split_probe(
            train_features, train_labels, test_features, test_labels
        )
        self.assertEqual(result["balanced_accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
