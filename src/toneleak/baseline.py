"""Run grouped log-mel sanity probes before evaluating learned tone representations."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def grouped_probe(
    features: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    *,
    folds: int = 5,
) -> dict[str, object]:
    """Evaluate a linear probe while keeping paired renders in the same fold."""

    class_names, encoded_labels = np.unique(labels, return_inverse=True)
    class_counts = np.bincount(encoded_labels)
    if len(class_names) < 2:
        raise ValueError("a probe requires at least two classes")
    if np.min(class_counts) < folds:
        raise ValueError(
            f"smallest class has {np.min(class_counts)} samples, fewer than {folds} folds"
        )

    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=0)
    fold_results: list[dict[str, float]] = []
    for train_indices, test_indices in splitter.split(features, encoded_labels, groups):
        classifier = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2_000, class_weight="balanced", random_state=0),
        )
        classifier.fit(features[train_indices], encoded_labels[train_indices])
        predictions = classifier.predict(features[test_indices])
        fold_results.append(
            {
                "balanced_accuracy": float(
                    balanced_accuracy_score(encoded_labels[test_indices], predictions)
                ),
                "macro_f1": float(
                    f1_score(encoded_labels[test_indices], predictions, average="macro")
                ),
            }
        )

    return {
        "classes": class_names.tolist(),
        "class_counts": class_counts.tolist(),
        "chance_balanced_accuracy": 1.0 / len(class_names),
        "folds": fold_results,
        "mean_balanced_accuracy": float(
            np.mean([result["balanced_accuracy"] for result in fold_results])
        ),
        "mean_macro_f1": float(np.mean([result["macro_f1"] for result in fold_results])),
    }


def fixed_split_probe(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    test_features: np.ndarray,
    test_labels: np.ndarray,
) -> dict[str, object]:
    """Train on one source domain and evaluate on another without refitting."""

    class_names = np.unique(np.concatenate((train_labels, test_labels)))
    class_to_index = {label: index for index, label in enumerate(class_names)}
    encoded_train = np.asarray([class_to_index[label] for label in train_labels])
    encoded_test = np.asarray([class_to_index[label] for label in test_labels])
    classifier = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2_000, class_weight="balanced", random_state=0),
    )
    classifier.fit(train_features, encoded_train)
    predictions = classifier.predict(test_features)
    return {
        "classes": class_names.tolist(),
        "train_samples": len(train_features),
        "test_samples": len(test_features),
        "chance_balanced_accuracy": 1.0 / len(class_names),
        "balanced_accuracy": float(balanced_accuracy_score(encoded_test, predictions)),
        "macro_f1": float(f1_score(encoded_test, predictions, average="macro")),
    }


def run(feature_archive: Path) -> dict[str, object]:
    """Run tone-utility and technique-decodability sanity probes."""

    with np.load(feature_archive) as archive:
        features = archive["features"]
        dry_ids = archive["dry_id"]
        tone_ids = archive["tone_id"]
        technique_ids = archive["technique_id"]
        player_ids = archive["player_id"]
        content_ids = archive["content_id"]

    players = np.unique(player_ids)
    di_mask = tone_ids == "di"
    di_content_counts = Counter(content_ids[di_mask].tolist())
    matched_contents = {
        content_id for content_id, count in di_content_counts.items() if count == len(players)
    }
    matched_di_mask = di_mask & np.isin(content_ids, list(matched_contents))

    per_player_tone_probes = {
        player: grouped_probe(
            features[player_ids == player],
            tone_ids[player_ids == player],
            dry_ids[player_ids == player],
        )
        for player in players
    }

    cross_source_technique: dict[str, object] = {}
    if len(players) == 2:
        for train_player, test_player in ((players[0], players[1]), (players[1], players[0])):
            train_mask = matched_di_mask & (player_ids == train_player)
            test_mask = matched_di_mask & (player_ids == test_player)
            cross_source_technique[f"{train_player}_to_{test_player}"] = fixed_split_probe(
                features[train_mask],
                technique_ids[train_mask],
                features[test_mask],
                technique_ids[test_mask],
            )

    return {
        "status": "cross_source_handcrafted_baseline",
        "warning": (
            "Player, guitar, pickup, room, and recording chain are confounded in Guitar-TECHS. "
            "The source probe therefore measures a source combination, not pure player identity. "
            "Log-mel is not a learned tone embedding."
        ),
        "samples": len(features),
        "players": players.tolist(),
        "feature_dimension": int(features.shape[1]),
        "matched_di_samples": int(np.sum(matched_di_mask)),
        "matched_contents": len(matched_contents),
        "per_player_tone_probes": per_player_tone_probes,
        "matched_di_source_combination_probe": grouped_probe(
            features[matched_di_mask],
            player_ids[matched_di_mask],
            content_ids[matched_di_mask],
        ),
        "matched_di_technique_probe": grouped_probe(
            features[matched_di_mask],
            technique_ids[matched_di_mask],
            content_ids[matched_di_mask],
        ),
        "cross_source_di_technique_probes": cross_source_technique,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("output", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    report = run(args.features)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
