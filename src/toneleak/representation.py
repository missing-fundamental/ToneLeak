"""Audit learned tone representations with source-controlled factorial probes."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from toneleak.baseline import fixed_split_probe, grouped_probe


def _matched_factorial_mask(
    player_ids: np.ndarray, content_ids: np.ndarray, tone_ids: np.ndarray
) -> np.ndarray:
    players = set(player_ids.tolist())
    tones = set(tone_ids.tolist())
    observed: dict[str, set[tuple[str, str]]] = {}
    for player, content, tone in zip(player_ids, content_ids, tone_ids, strict=True):
        observed.setdefault(str(content), set()).add((str(player), str(tone)))
    required = {(str(player), str(tone)) for player in players for tone in tones}
    matched_contents = {
        content for content, combinations in observed.items() if combinations == required
    }
    return np.isin(content_ids, list(matched_contents))


def _probe_suite(
    features: np.ndarray,
    dry_ids: np.ndarray,
    tone_ids: np.ndarray,
    technique_ids: np.ndarray,
    player_ids: np.ndarray,
    content_ids: np.ndarray,
) -> dict[str, object]:
    player_names = np.unique(player_ids)
    tone_names = np.unique(tone_ids)
    suite: dict[str, object] = {
        "source_combination_probe_all_tones": grouped_probe(
            features, player_ids, content_ids
        ),
        "technique_probe_all_tones": grouped_probe(features, technique_ids, content_ids),
        "source_combination_probes_by_tone": {
            str(tone): grouped_probe(
                features[tone_ids == tone],
                player_ids[tone_ids == tone],
                content_ids[tone_ids == tone],
            )
            for tone in tone_names
        },
    }
    if len(tone_names) >= 2:
        suite["tone_utility_probe"] = grouped_probe(features, tone_ids, dry_ids)
        cross_source: dict[str, object] = {}
        for train_player in player_names:
            for test_player in player_names:
                if train_player == test_player:
                    continue
                train_mask = player_ids == train_player
                test_mask = player_ids == test_player
                cross_source[f"{train_player}_to_{test_player}"] = fixed_split_probe(
                    features[train_mask],
                    tone_ids[train_mask],
                    features[test_mask],
                    tone_ids[test_mask],
                )
        suite["cross_source_tone_utility_probes"] = cross_source
    return suite


def run(feature_archive: Path) -> dict[str, object]:
    """Measure intended tone utility and unintended source/technique decodability."""

    with np.load(feature_archive) as archive:
        features = archive["features"]
        feature_name = str(archive["feature_name"])
        dry_ids = archive["dry_id"]
        tone_ids = archive["tone_id"]
        technique_ids = archive["technique_id"]
        player_ids = archive["player_id"]
        content_ids = archive["content_id"]

    matched_mask = _matched_factorial_mask(player_ids, content_ids, tone_ids)
    if not np.any(matched_mask):
        raise ValueError("archive contains no complete player x content x tone factorial cells")
    x = features[matched_mask]
    dry = dry_ids[matched_mask]
    tones = tone_ids[matched_mask]
    techniques = technique_ids[matched_mask]
    players = player_ids[matched_mask]
    contents = content_ids[matched_mask]
    player_names = np.unique(players)
    tone_names = np.unique(tones)

    report: dict[str, object] = {
        "status": "learned_representation_factorial_audit",
        "warning": (
            "Guitar-TECHS confounds player, guitar, pickup, and recording source. "
            "Source probes must not be interpreted as pure performer identity."
        ),
        "feature_name": feature_name,
        "samples": len(x),
        "feature_dimension": int(x.shape[1]),
        "players": player_names.tolist(),
        "tones": tone_names.tolist(),
        "matched_contents": len(np.unique(contents)),
    }
    report.update(_probe_suite(x, dry, tones, techniques, players, contents))
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    normalized = x / np.maximum(norms, np.finfo(x.dtype).eps)
    report["l2_normalized_audit"] = _probe_suite(
        normalized, dry, tones, techniques, players, contents
    )
    return report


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
