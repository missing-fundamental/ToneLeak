"""Run the held-out OpenAmp-Ref reference-swap causal pilot."""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

from toneleak.bridge import fit_reference_bridge
from toneleak.manifest import ManifestRecord, load_manifest, validate_manifest
from toneleak.openamp import (
    DEFAULT_CHECKPOINT,
    DEFAULT_PRE_ROLL_SECONDS,
    OPENAMP_COMMIT,
    SAMPLE_RATE,
    _load_segment,
    _load_universal_amp,
    _resolve_device,
    device_conditions,
    process_with_condition,
)
from toneleak.touch_metrics import output_metrics

MODES = ("raw", "source_projected", "tone_centroid")


def held_out_contents(content_ids: np.ndarray, technique_ids: np.ndarray) -> set[str]:
    """Select every fifth sorted content within each technique for a deterministic 80/20 split."""

    selected: set[str] = set()
    for technique in np.unique(technique_ids):
        contents = sorted(set(content_ids[technique_ids == technique].tolist()))
        selected.update(contents[::5])
    return selected


def select_queries(
    di_records: Sequence[ManifestRecord], test_contents: set[str], per_source_technique: int
) -> list[ManifestRecord]:
    """Choose a balanced, deterministic query subset from held-out contents."""

    grouped: dict[tuple[str, str], list[ManifestRecord]] = defaultdict(list)
    for record in di_records:
        if record.content_id in test_contents:
            grouped[(record.player_id, record.technique_id)].append(record)
    selected: list[ManifestRecord] = []
    for key in sorted(grouped):
        candidates = sorted(grouped[key], key=lambda record: record.content_id)
        selected.extend(candidates[:per_source_technique])
    return selected


def _reference_content_map(
    test_contents: set[str], technique_by_content: dict[str, str], *, offset: int = 1
) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for technique in sorted(set(technique_by_content.values())):
        contents = sorted(
            content for content in test_contents if technique_by_content[content] == technique
        )
        if offset < 1 or offset >= len(contents):
            raise ValueError(
                f"reference offset {offset} is invalid for {technique!r} with "
                f"{len(contents)} test contents"
            )
        mapping.update(
            {
                content: contents[(index + offset) % len(contents)]
                for index, content in enumerate(contents)
            }
        )
    return mapping


def _device_id(tone_id: str) -> int:
    match = re.match(r"openamp-d(\d+)__", tone_id)
    if match is None:
        raise ValueError(f"cannot parse OpenAmp device ID from {tone_id!r}")
    return int(match.group(1))


def _mean_metrics(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    keys = sorted({key for row in rows for key in row})
    return {key: float(np.nanmean([row.get(key, np.nan) for row in rows])) for key in keys}


def _bootstrap_mean_interval(
    values: Sequence[float], *, seed: int = 20260819, iterations: int = 2_000
) -> list[float]:
    array = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    sampled = rng.choice(array, size=(iterations, len(array)), replace=True).mean(axis=1)
    return [float(value) for value in np.percentile(sampled, (2.5, 97.5))]


def _cluster_bootstrap_mean_interval(
    values: Sequence[float],
    cluster_ids: Sequence[str],
    *,
    seed: int = 20260819,
    iterations: int = 2_000,
) -> list[float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for value, cluster_id in zip(values, cluster_ids, strict=True):
        grouped[cluster_id].append(value)
    cluster_means = np.asarray([np.mean(grouped[key]) for key in sorted(grouped)])
    return _bootstrap_mean_interval(cluster_means, seed=seed, iterations=iterations)


def select_ridge_alpha(
    features: np.ndarray,
    target_conditions: np.ndarray,
    content_ids: np.ndarray,
    technique_ids: np.ndarray,
    outer_train_mask: np.ndarray,
    candidates: Sequence[float] = (0.1, 1.0, 10.0, 100.0, 1_000.0),
) -> tuple[float, dict[str, float]]:
    """Select bridge regularization on an inner content-disjoint training split."""

    validation_contents: set[str] = set()
    for technique in np.unique(technique_ids[outer_train_mask]):
        contents = sorted(
            set(content_ids[outer_train_mask & (technique_ids == technique)].tolist())
        )
        validation_contents.update(contents[::5])
    validation_mask = outer_train_mask & np.isin(content_ids, list(validation_contents))
    inner_train_mask = outer_train_mask & ~validation_mask
    scaler = StandardScaler().fit(features[inner_train_mask])
    standardized = scaler.transform(features)
    scores: dict[str, float] = {}
    for alpha in candidates:
        prediction = Ridge(alpha=alpha).fit(
            standardized[inner_train_mask], target_conditions[inner_train_mask]
        ).predict(standardized[validation_mask])
        scores[str(alpha)] = float(
            np.sqrt(np.mean((prediction - target_conditions[validation_mask]) ** 2))
        )
    selected = min(candidates, key=lambda alpha: scores[str(alpha)])
    return float(selected), scores


def run(
    di_manifest: Path,
    rendered_manifest: Path,
    feature_archive: Path,
    *,
    openamp_root: Path,
    compute_device: str = "auto",
    per_source_technique: int = 5,
    ridge_alpha: float = 10.0,
    source_dimensions: int = 5,
    reference_rotations: int = 1,
    select_alpha: bool = False,
) -> dict[str, object]:
    """Run fixed-query, fixed-tone reference swaps on held-out content."""

    if reference_rotations < 1:
        raise ValueError("reference_rotations must be positive")
    try:
        import torch
    except ImportError as error:
        raise RuntimeError("causal inference requires torch") from error

    di_records = load_manifest(di_manifest)
    rendered_records = load_manifest(rendered_manifest)
    validate_manifest(di_records, check_paths=True)
    validate_manifest(rendered_records, check_paths=True)
    with np.load(feature_archive) as archive:
        features = archive["features"]
        sample_ids = archive["sample_id"]
        tone_ids = archive["tone_id"]
        source_ids = archive["player_id"]
        content_ids = archive["content_id"]
        technique_ids = archive["technique_id"]

    rendered_by_id = {record.sample_id: record for record in rendered_records}
    if set(sample_ids.tolist()) != set(rendered_by_id):
        raise ValueError("feature archive and rendered manifest do not contain identical samples")
    sources = sorted(np.unique(source_ids).tolist())
    tones = sorted(np.unique(tone_ids).tolist())
    test_contents = held_out_contents(content_ids, technique_ids)
    train_mask = ~np.isin(content_ids, list(test_contents))

    compute_device = _resolve_device(compute_device)
    model, _ = _load_universal_amp(openamp_root, DEFAULT_CHECKPOINT, compute_device=compute_device)
    device_ids = [_device_id(str(tone)) for tone in tone_ids]
    with torch.inference_mode():
        target_conditions = (
            device_conditions(model, device_ids, compute_device=compute_device)
            .detach()
            .cpu()
            .numpy()
        )
    alpha_selection: dict[str, object] | None = None
    if select_alpha:
        ridge_alpha, alpha_scores = select_ridge_alpha(
            features,
            target_conditions,
            content_ids,
            technique_ids,
            train_mask,
        )
        alpha_selection = {
            "method": "inner content-disjoint validation within outer training contents",
            "validation_rmse_by_alpha": alpha_scores,
            "selected_alpha": ridge_alpha,
        }
    bridge = fit_reference_bridge(
        features,
        tone_ids,
        source_ids,
        target_conditions,
        train_mask,
        ridge_alpha=ridge_alpha,
        source_dimensions=source_dimensions,
    )

    test_mask = ~train_mask
    source_labels = (source_ids == sources[1]).astype(int)
    source_probe: dict[str, float] = {}
    condition_diagnostics: dict[str, object] = {}
    for mode in MODES:
        transformed = bridge.transform(features, tone_ids, mode)
        classifier = LogisticRegression(C=0.001, class_weight="balanced", max_iter=5_000).fit(
            transformed[train_mask], source_labels[train_mask]
        )
        source_probe[mode] = float(
            balanced_accuracy_score(
                source_labels[test_mask], classifier.predict(transformed[test_mask])
            )
        )
        predicted = bridge.predict(features[test_mask], tone_ids[test_mask], mode)
        condition_diagnostics[mode] = {
            "target_condition_rmse": float(
                np.sqrt(np.mean((predicted - target_conditions[test_mask]) ** 2))
            )
        }

    feature_by_key = {
        (
            rendered_by_id[str(sample_id)].content_id,
            rendered_by_id[str(sample_id)].player_id,
            rendered_by_id[str(sample_id)].tone_id,
        ): features[index]
        for index, sample_id in enumerate(sample_ids)
    }
    target_by_key = {(record.dry_id, record.tone_id): record for record in rendered_records}
    technique_by_content = {record.content_id: record.technique_id for record in di_records}
    reference_maps = [
        _reference_content_map(test_contents, technique_by_content, offset=offset)
        for offset in range(1, reference_rotations + 1)
    ]
    queries = select_queries(di_records, test_contents, per_source_technique)
    if len(queries) != len(sources) * len(np.unique(technique_ids)) * per_source_technique:
        raise ValueError("not enough held-out queries for the requested balanced subset")

    target_errors: dict[str, list[dict[str, float]]] = {mode: [] for mode in MODES}
    swap_errors: dict[str, list[dict[str, float]]] = {mode: [] for mode in MODES}
    swap_by_tone: dict[str, dict[str, list[dict[str, float]]]] = {
        mode: defaultdict(list) for mode in MODES
    }
    swap_by_technique: dict[str, dict[str, list[dict[str, float]]]] = {
        mode: defaultdict(list) for mode in MODES
    }
    swap_cluster_ids: list[str] = []
    completed = 0
    base_units = len(queries) * len(tones)
    total = base_units * reference_rotations
    with torch.inference_mode():
        for reference_for in reference_maps:
            for query in queries:
                query_audio, crop_samples = _load_segment(
                    query, pre_roll_seconds=DEFAULT_PRE_ROLL_SECONDS
                )
                expected_samples = round((query.end_seconds - query.start_seconds) * SAMPLE_RATE)
                query_tensor = torch.from_numpy(query_audio).reshape(1, 1, -1)
                reference_content = reference_for[query.content_id]
                for tone in tones:
                    reference_features = np.stack(
                        [
                            feature_by_key[(reference_content, source, tone)]
                            for source in sources
                        ]
                    )
                    reference_tones = np.asarray([tone, tone])
                    conditions = np.concatenate(
                        [
                            bridge.predict(reference_features, reference_tones, mode)
                            for mode in MODES
                        ]
                    )
                    batch = (
                        query_tensor.expand(len(conditions), -1, -1)
                        .contiguous()
                        .to(compute_device)
                    )
                    condition_tensor = torch.from_numpy(conditions).to(compute_device)
                    output = process_with_condition(model, batch, condition_tensor)
                    output = (
                        output[:, 0, crop_samples : crop_samples + expected_samples]
                        .detach()
                        .cpu()
                        .numpy()
                        .astype(np.float32, copy=False)
                    )
                    target_record = target_by_key[(query.dry_id, tone)]
                    target, _ = _load_segment(target_record)
                    include_vibrato = query.technique_id == "vibrato"
                    for mode_index, mode in enumerate(MODES):
                        pair = output[
                            mode_index * len(sources) : (mode_index + 1) * len(sources)
                        ]
                        target_errors[mode].extend(
                            output_metrics(
                                estimate,
                                target,
                                include_vibrato=include_vibrato,
                            )
                            for estimate in pair
                        )
                        swap_metric = output_metrics(
                            pair[0],
                            pair[1],
                            include_vibrato=include_vibrato,
                        )
                        swap_errors[mode].append(swap_metric)
                        swap_by_tone[mode][tone].append(swap_metric)
                        swap_by_technique[mode][query.technique_id].append(swap_metric)
                    swap_cluster_ids.append(f"{query.dry_id}::{tone}")
                    completed += 1
                    if completed % 24 == 0 or completed == total:
                        print(f"evaluated {completed}/{total} reference-swap units", flush=True)

    for mode in MODES:
        predicted = bridge.predict(features[test_mask], tone_ids[test_mask], mode)
        paired_condition_differences: list[float] = []
        for content in sorted(test_contents):
            for tone in tones:
                indices = np.where(test_mask & (content_ids == content) & (tone_ids == tone))[0]
                if len(indices) != len(sources):
                    continue
                local = [np.flatnonzero(np.flatnonzero(test_mask) == index)[0] for index in indices]
                paired_condition_differences.append(
                    float(np.sqrt(np.mean((predicted[local[0]] - predicted[local[1]]) ** 2)))
                )
        condition_diagnostics[mode]["paired_reference_condition_rms"] = float(
            np.mean(paired_condition_differences)
        )

    aggregate_swaps = {mode: _mean_metrics(rows) for mode, rows in swap_errors.items()}
    aggregate_targets = {mode: _mean_metrics(rows) for mode, rows in target_errors.items()}
    raw_intervals = {
        key: _cluster_bootstrap_mean_interval(
            [row[key] for row in swap_errors["raw"] if key in row],
            [
                cluster_id
                for row, cluster_id in zip(
                    swap_errors["raw"], swap_cluster_ids, strict=True
                )
                if key in row
            ],
        )
        for key in aggregate_swaps["raw"]
    }
    swap_change = {
        mode: {
            key: float(100.0 * (value / aggregate_swaps["raw"][key] - 1.0))
            if aggregate_swaps["raw"][key] != 0
            else 0.0
            for key, value in aggregate_swaps[mode].items()
        }
        for mode in MODES[1:]
    }
    target_change = {
        mode: {
            key: float(100.0 * (value / aggregate_targets["raw"][key] - 1.0))
            if aggregate_targets["raw"][key] != 0
            else 0.0
            for key, value in aggregate_targets[mode].items()
        }
        for mode in MODES[1:]
    }
    decision = "negative_or_inconclusive"
    if aggregate_swaps["raw"]["onset_envelope_rmse"] > 0.05:
        decision = "reference_sensitive_follow_up_required"
    return {
        "status": (
            "openamp_ref_robustness_audit"
            if reference_rotations > 1 or select_alpha
            else "openamp_ref_causal_pilot"
        ),
        "date": "2026-08-19",
        "claim_boundary": (
            "This is a controlled public bridge, not a reproduction of the proprietary "
            "ISMIR 2024 reference-guided system. Source means player/guitar/pickup/session combination."
        ),
        "software": {
            "openamp_commit": OPENAMP_COMMIT,
            "checkpoint": DEFAULT_CHECKPOINT,
            "compute_device": compute_device,
        },
        "design": {
            "train_contents": len(set(content_ids[train_mask].tolist())),
            "test_contents": len(test_contents),
            "queries": len(queries),
            "query_tone_units": base_units,
            "reference_rotations": reference_rotations,
            "reference_swap_units": total,
            "references_per_unit": len(sources),
            "sources": sources,
            "tones": tones,
            "ridge_alpha": ridge_alpha,
            "removed_source_dimensions": len(bridge.source_directions),
        },
        "alpha_selection": alpha_selection,
        "held_out_source_probe_balanced_accuracy": source_probe,
        "condition_diagnostics": condition_diagnostics,
        "target_error_mean": aggregate_targets,
        "reference_swap_error_mean": aggregate_swaps,
        "reference_swap_error_by_tone": {
            mode: {tone: _mean_metrics(rows) for tone, rows in groups.items()}
            for mode, groups in swap_by_tone.items()
        },
        "reference_swap_error_by_technique": {
            mode: {technique: _mean_metrics(rows) for technique, rows in groups.items()}
            for mode, groups in swap_by_technique.items()
        },
        "raw_reference_swap_mean_95ci": raw_intervals,
        "intervention_change_percent": {
            "reference_swap_error": swap_change,
            "target_error": target_change,
        },
        "gate_c_decision": decision,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("di_manifest", type=Path)
    parser.add_argument("rendered_manifest", type=Path)
    parser.add_argument("feature_archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--openamp-root", type=Path, required=True)
    parser.add_argument("--compute-device", choices=("auto", "cpu", "mps"), default="auto")
    parser.add_argument("--per-source-technique", type=int, default=5)
    parser.add_argument("--ridge-alpha", type=float, default=10.0)
    parser.add_argument("--source-dimensions", type=int, default=5)
    parser.add_argument("--reference-rotations", type=int, default=1)
    parser.add_argument("--select-alpha", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    report = run(
        args.di_manifest,
        args.rendered_manifest,
        args.feature_archive,
        openamp_root=args.openamp_root,
        compute_device=args.compute_device,
        per_source_technique=args.per_source_technique,
        ridge_alpha=args.ridge_alpha,
        source_dimensions=args.source_dimensions,
        reference_rotations=args.reference_rotations,
        select_alpha=args.select_alpha,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
