"""Train a directly reference-conditioned FiLM-GCN with the official PyNeuralFx toolkit."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.neural_network import MLPClassifier

from toneleak.causal import (
    _cluster_bootstrap_mean_interval,
    _mean_metrics,
    _reference_content_map,
    held_out_contents,
    select_queries,
)
from toneleak.manifest import ManifestRecord, load_manifest, validate_manifest
from toneleak.openamp import OPENAMP_COMMIT, SAMPLE_RATE, _load_segment, _resolve_device
from toneleak.touch_metrics import output_metrics

PYNEURALFX_COMMIT = "53f65363189085a44ee9826b70b6cc395cda88a5"
DEFAULT_CHUNK_SAMPLES = 16_384
INTERVENTION_MODES = ("raw", "source_projected", "tone_centroid")
CORE_METRICS = (
    "log_spectral_rmse",
    "onset_envelope_rmse",
    "rms_envelope_rmse_db",
    "dynamic_range_error_db",
)
# Preregistered Gate C thresholds on R = (E_s/D_s)/(E_c/D_c); see docs/PREREGISTRATION.md.
GATE_C_LOWER = 0.67
GATE_C_UPPER = 1.5


def _gate_c_decision(
    quality_gate: str, distance_normalized_ratio: dict[str, float]
) -> str:
    """Apply the preregistered Gate C rule to the distance-normalized content ratio.

    The statistic is R = (E_s / D_s) / (E_c / D_c), comparing the source swap against an
    on-manifold content swap per unit of embedding motion. Thresholds and outcome names were
    frozen in `docs/PREREGISTRATION.md` before any content-control number existed; a verdict
    needs at least three of the four core metrics. Ratios are undefined when the deployed
    conditioning is constant (tone-centroid checkpoints), which is reported rather than scored.
    """

    if quality_gate == "fail":
        return "model_quality_gate_failed"
    ratios = [
        distance_normalized_ratio[key]
        for key in CORE_METRICS
        if key in distance_normalized_ratio
        and math.isfinite(distance_normalized_ratio[key])
    ]
    if len(ratios) < 3:
        return "degenerate_conditioning_no_verdict"
    if sum(ratio >= GATE_C_UPPER for ratio in ratios) >= 3:
        return "source_specific_sensitivity"
    if sum(GATE_C_LOWER < ratio < GATE_C_UPPER for ratio in ratios) >= 3:
        return "generic_reference_sensitivity"
    if sum(ratio <= GATE_C_LOWER for ratio in ratios) >= 3:
        return "source_direction_inert"
    return "split_verdict"


class ReferenceGCNError(RuntimeError):
    """Raised when the external toolkit or training data violate the experiment contract."""


@dataclass(frozen=True, slots=True)
class TrainingExample:
    feature_index: int
    dry: ManifestRecord
    target: ManifestRecord


def _load_film_gcn(pyneuralfx_root: Path):
    required = (
        pyneuralfx_root / "LICENSE",
        pyneuralfx_root / "src" / "pyneuralfx" / "models" / "cnn" / "gcn.py",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise ReferenceGCNError(f"PyNeuralFx checkout is incomplete: {', '.join(missing)}")
    source = str((pyneuralfx_root / "src").resolve())
    if source not in sys.path:
        sys.path.insert(0, source)
    try:
        from pyneuralfx.models.cnn.gcn import FiLMGCN
    except ImportError as error:
        raise ReferenceGCNError(f"could not import PyNeuralFx: {error}") from error
    return FiLMGCN


def _read_mono_window(path: Path, start_frame: int, frames: int) -> np.ndarray:
    """Read an exact-length mono window, padding beyond either file boundary with zeros."""

    info = sf.info(path)
    if info.samplerate != SAMPLE_RATE:
        raise ReferenceGCNError(
            f"expected {SAMPLE_RATE} Hz audio, found {info.samplerate} Hz: {path}"
        )
    left_padding = max(0, -start_frame)
    source_start = max(0, start_frame)
    available = max(0, min(frames - left_padding, info.frames - source_start))
    if available:
        audio, _ = sf.read(
            path,
            start=source_start,
            stop=source_start + available,
            always_2d=True,
            dtype="float32",
        )
        mono = np.mean(audio, axis=1)
    else:
        mono = np.empty(0, dtype=np.float32)
    right_padding = frames - left_padding - len(mono)
    return np.pad(mono, (left_padding, right_padding)).astype(np.float32, copy=False)


def _load_segment_retrying(
    record: ManifestRecord, *, attempts: int = 3
) -> tuple[np.ndarray, int]:
    """Retry transient filesystem failures so hour-long runs survive brief I/O stalls."""

    for attempt in range(1, attempts + 1):
        try:
            return _load_segment(record)
        except sf.LibsndfileError:
            if attempt == attempts:
                raise
            print(
                f"retrying audio load ({attempt}/{attempts}): {record.wet_path}",
                flush=True,
            )
            time.sleep(float(attempt))
    raise AssertionError("unreachable")


@lru_cache(maxsize=128)
def _record_audio(record: ManifestRecord) -> np.ndarray:
    """Load a manifest interval through the shared 44.1-kHz alignment path."""

    return _load_segment_retrying(record)[0]


def _slice_padded(audio: np.ndarray, start: int, frames: int) -> np.ndarray:
    left_padding = max(0, -start)
    source_start = max(0, start)
    available = max(0, min(frames - left_padding, len(audio) - source_start))
    values = audio[source_start : source_start + available]
    right_padding = frames - left_padding - len(values)
    return np.pad(values, (left_padding, right_padding)).astype(np.float32, copy=False)


def aligned_chunk(
    dry: ManifestRecord,
    target: ManifestRecord,
    *,
    output_start: int,
    output_samples: int,
    receptive_field: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Load causal input context and the exactly aligned wet target chunk."""

    context = receptive_field - 1
    input_audio = _slice_padded(
        _record_audio(dry), output_start - context, output_samples + context
    )
    target_audio = _slice_padded(_record_audio(target), output_start, output_samples)
    return input_audio, target_audio


def _inner_validation_contents(
    content_ids: np.ndarray, technique_ids: np.ndarray, outer_train: np.ndarray
) -> set[str]:
    selected: set[str] = set()
    for technique in np.unique(technique_ids[outer_train]):
        contents = sorted(
            set(content_ids[outer_train & (technique_ids == technique)].tolist())
        )
        selected.update(contents[::5])
    return selected


def _standardize(
    features: np.ndarray, fit_mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = features[fit_mask].mean(axis=0)
    scale = features[fit_mask].std(axis=0)
    scale = np.maximum(scale, np.finfo(np.float32).eps)
    return ((features - mean) / scale).astype(np.float32), mean, scale


def _source_directions(
    standardized: np.ndarray,
    source_ids: np.ndarray,
    fit_mask: np.ndarray,
    *,
    dimensions: int = 5,
) -> np.ndarray:
    """Learn orthogonal linear source directions from model-training contents only."""

    sources = np.unique(source_ids[fit_mask])
    if len(sources) != 2:
        raise ReferenceGCNError("source intervention requires exactly two sources")
    labels = (source_ids == sources[1]).astype(int)
    residual = standardized.copy()
    directions: list[np.ndarray] = []
    for _ in range(dimensions):
        classifier = LogisticRegression(
            C=0.001, class_weight="balanced", max_iter=5_000
        ).fit(residual[fit_mask], labels[fit_mask])
        direction = classifier.coef_[0].astype(np.float64, copy=True)
        for previous in directions:
            direction -= np.dot(direction, previous) * previous
        norm = np.linalg.norm(direction)
        if norm <= np.finfo(np.float64).eps:
            break
        direction /= norm
        directions.append(direction)
        residual -= np.outer(residual @ direction, direction)
    return (
        np.stack(directions).astype(np.float32)
        if directions
        else np.empty((0, standardized.shape[1]), dtype=np.float32)
    )


def _intervene_conditions(
    standardized: np.ndarray,
    tone_ids: np.ndarray,
    fit_mask: np.ndarray,
    directions: np.ndarray,
    mode: str,
) -> np.ndarray:
    if mode == "raw":
        return standardized.astype(np.float32, copy=False)
    if mode == "source_projected":
        return (
            standardized - (standardized @ directions.T) @ directions
        ).astype(np.float32, copy=False)
    if mode == "tone_centroid":
        centroids = {
            str(tone): standardized[fit_mask & (tone_ids == tone)].mean(axis=0)
            for tone in np.unique(tone_ids[fit_mask])
        }
        return np.stack([centroids[str(tone)] for tone in tone_ids]).astype(
            np.float32, copy=False
        )
    raise ValueError(f"unknown intervention mode: {mode}")


def _reverse_gradient(value, weight: float):
    """DANN gradient reversal: identity forward, -weight-scaled gradient backward."""

    import torch

    class _Reverse(torch.autograd.Function):
        @staticmethod
        def forward(ctx, tensor):
            return tensor.view_as(tensor)

        @staticmethod
        def backward(ctx, grad):
            return -weight * grad

    return _Reverse.apply(value)


def _build_adversary(condition_size: int, hidden_size: int = 64):
    """Small source classifier attached to the shared FiLM embedding."""

    from torch import nn

    return nn.Sequential(
        nn.Linear(condition_size, hidden_size),
        nn.LeakyReLU(0.2),
        nn.Linear(hidden_size, 2),
    )


def _loss(prediction, target):
    """Batch-level ESR plus pre-emphasized ESR, following PyNeuralFx's ESR scaling."""

    error = prediction - target
    energy = target.square().mean().clamp_min(1e-4)
    esr = error.square().mean() / energy
    prediction_pre = prediction[..., 1:] - 0.95 * prediction[..., :-1]
    target_pre = target[..., 1:] - 0.95 * target[..., :-1]
    pre_energy = target_pre.square().mean().clamp_min(1e-4)
    pre_esr = (prediction_pre - target_pre).square().mean() / pre_energy
    return esr + 0.5 * pre_esr


def _examples(
    rendered_records: Sequence[ManifestRecord],
    sample_ids: np.ndarray,
    dry_by_id: dict[str, ManifestRecord],
) -> list[TrainingExample]:
    rendered_by_id = {record.sample_id: record for record in rendered_records}
    if set(sample_ids.tolist()) != set(rendered_by_id):
        raise ReferenceGCNError(
            "feature archive and rendered manifest do not contain identical samples"
        )
    return [
        TrainingExample(
            feature_index=index,
            dry=dry_by_id[rendered_by_id[str(sample_id)].dry_id],
            target=rendered_by_id[str(sample_id)],
        )
        for index, sample_id in enumerate(sample_ids)
    ]


def _reference_candidates(
    tone_ids: np.ndarray, content_ids: np.ndarray, mask: np.ndarray
) -> dict[str, np.ndarray]:
    return {
        str(tone): np.flatnonzero(mask & (tone_ids == tone))
        for tone in np.unique(tone_ids[mask])
    }


def _choose_reference(
    candidates: np.ndarray,
    content_ids: np.ndarray,
    query_content: str,
    rng: np.random.Generator,
) -> int:
    valid = candidates[content_ids[candidates] != query_content]
    if not len(valid):
        raise ReferenceGCNError("no non-self reference is available")
    return int(rng.choice(valid))


def _batch(
    examples: Sequence[TrainingExample],
    indices: np.ndarray,
    *,
    standardized_features: np.ndarray,
    tone_ids: np.ndarray,
    content_ids: np.ndarray,
    reference_candidates: dict[str, np.ndarray],
    receptive_field: int,
    chunk_samples: int,
    rng: np.random.Generator,
    random_start: bool,
):
    import torch

    inputs: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    conditions: list[np.ndarray] = []
    reference_indices: list[int] = []
    for index in indices:
        example = examples[int(index)]
        duration = round(
            (example.target.end_seconds - example.target.start_seconds) * SAMPLE_RATE
        )
        max_start = duration - chunk_samples
        if max_start < 0:
            raise ReferenceGCNError("training target is shorter than the requested chunk")
        start = int(rng.integers(0, max_start + 1)) if random_start else max_start // 2
        input_audio, target_audio = aligned_chunk(
            example.dry,
            example.target,
            output_start=start,
            output_samples=chunk_samples,
            receptive_field=receptive_field,
        )
        tone = str(tone_ids[example.feature_index])
        reference_index = _choose_reference(
            reference_candidates[tone],
            content_ids,
            str(content_ids[example.feature_index]),
            rng,
        )
        inputs.append(input_audio)
        targets.append(target_audio)
        conditions.append(standardized_features[reference_index])
        reference_indices.append(reference_index)
    return (
        torch.from_numpy(np.stack(inputs)[:, np.newaxis, :]),
        torch.from_numpy(np.stack(targets)[:, np.newaxis, :]),
        torch.from_numpy(np.stack(conditions)),
        np.asarray(reference_indices),
    )


def train(
    di_manifest: Path,
    rendered_manifest: Path,
    feature_archive: Path,
    checkpoint: Path,
    report_path: Path,
    *,
    pyneuralfx_root: Path,
    compute_device: str = "auto",
    epochs: int = 30,
    batch_size: int = 16,
    chunk_samples: int = DEFAULT_CHUNK_SAMPLES,
    learning_rate: float = 1e-4,
    patience: int = 6,
    max_train_batches: int | None = None,
    max_validation_batches: int | None = None,
    condition_mode: str = "raw",
    source_dimensions: int = 5,
    adversary_weight: float = 0.0,
    n_channels: int = 16,
    resume: bool = True,
    seed: int = 20260819,
) -> dict[str, object]:
    """Train a content-disjoint FiLM-GCN on unpaired same-tone reference embeddings."""

    import torch

    if epochs < 1 or batch_size < 1 or chunk_samples < 1:
        raise ValueError("epochs, batch_size, and chunk_samples must be positive")
    if condition_mode not in INTERVENTION_MODES:
        raise ValueError(f"unknown condition mode: {condition_mode}")
    if adversary_weight < 0:
        raise ValueError("adversary weight must be non-negative")
    if adversary_weight > 0 and condition_mode != "raw":
        raise ValueError("the FiLM adversary only composes with raw conditioning")
    compute_device = _resolve_device(compute_device)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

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

    dry_by_id = {record.dry_id: record for record in di_records}
    examples = _examples(rendered_records, sample_ids, dry_by_id)
    outer_test_contents = held_out_contents(content_ids, technique_ids)
    outer_train = ~np.isin(content_ids, list(outer_test_contents))
    validation_contents = _inner_validation_contents(
        content_ids, technique_ids, outer_train
    )
    validation_mask = outer_train & np.isin(content_ids, list(validation_contents))
    fit_mask = outer_train & ~validation_mask
    standardized, feature_mean, feature_scale = _standardize(features, fit_mask)
    directions = np.empty((0, standardized.shape[1]), dtype=np.float32)
    if condition_mode != "raw":
        directions = _source_directions(
            standardized, source_ids, fit_mask, dimensions=source_dimensions
        )
        standardized = _intervene_conditions(
            standardized, tone_ids, fit_mask, directions, condition_mode
        )
    fit_indices = np.flatnonzero(fit_mask)
    validation_indices = np.flatnonzero(validation_mask)
    fit_references = _reference_candidates(tone_ids, content_ids, fit_mask)
    validation_references = _reference_candidates(tone_ids, content_ids, validation_mask)

    FiLMGCN = _load_film_gcn(pyneuralfx_root)
    model_config = {
        "n_inp": 1,
        "n_output": 1,
        "n_cond": int(features.shape[1]),
        "sample_rate": SAMPLE_RATE,
        "n_blocks": 9,
        "kernel_size": 3,
        "dilation_growth": 2,
        "n_channels": n_channels,
        "causal": True,
        "pre_film_size": 128,
        "pre_film_blocks": 3,
    }
    model = FiLMGCN(**model_config).to(compute_device)
    receptive_field = int(model.compute_receptive_field()[0])
    trainable = list(model.parameters())
    adversary = None
    source_labels = None
    if adversary_weight > 0:
        adversary = _build_adversary(int(model_config["pre_film_size"])).to(
            compute_device
        )
        trainable += list(adversary.parameters())
        sources = sorted(np.unique(source_ids).tolist())
        if len(sources) != 2:
            raise ReferenceGCNError("the FiLM adversary requires exactly two sources")
        source_labels = (source_ids == sources[1]).astype(np.int64)
    optimizer = torch.optim.Adam(trainable, lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=4
    )
    history: list[dict[str, float | int]] = []
    best_validation = float("inf")
    best_epoch = 0
    stale_epochs = 0
    checkpoint.parent.mkdir(parents=True, exist_ok=True)

    config_fingerprint = {
        "epochs": epochs,
        "batch_size": batch_size,
        "chunk_samples": chunk_samples,
        "learning_rate": learning_rate,
        "patience": patience,
        "max_train_batches": max_train_batches,
        "max_validation_batches": max_validation_batches,
        "condition_mode": condition_mode,
        "source_dimensions": source_dimensions,
        "adversary_weight": adversary_weight,
        "n_channels": n_channels,
        "seed": seed,
    }
    state_path = checkpoint.with_name(checkpoint.stem + ".state.pt")
    start_epoch = 1
    if resume and state_path.exists():
        saved = torch.load(state_path, map_location="cpu", weights_only=False)
        if saved["config"] != config_fingerprint:
            raise ReferenceGCNError(
                f"resume state {state_path} was written with a different configuration"
            )
        model.load_state_dict(saved["model_state"])
        optimizer.load_state_dict(saved["optimizer_state"])
        scheduler.load_state_dict(saved["scheduler_state"])
        if adversary is not None:
            adversary.load_state_dict(saved["adversary_state"])
        history = saved["history"]
        best_validation = saved["best_validation"]
        best_epoch = saved["best_epoch"]
        stale_epochs = saved["stale_epochs"]
        rng.bit_generator.state = saved["numpy_rng_state"]
        torch.set_rng_state(saved["torch_rng_state"])
        if compute_device == "mps" and saved.get("mps_rng_state") is not None:
            torch.mps.set_rng_state(saved["mps_rng_state"])
        start_epoch = saved["completed_epochs"] + 1
        print(f"resuming training from epoch {start_epoch}", flush=True)

    def _save_training_state(completed_epochs: int) -> None:
        snapshot = {
            "config": config_fingerprint,
            "completed_epochs": completed_epochs,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "adversary_state": adversary.state_dict() if adversary is not None else None,
            "history": history,
            "best_validation": best_validation,
            "best_epoch": best_epoch,
            "stale_epochs": stale_epochs,
            "numpy_rng_state": rng.bit_generator.state,
            "torch_rng_state": torch.get_rng_state(),
            "mps_rng_state": (
                torch.mps.get_rng_state() if compute_device == "mps" else None
            ),
        }
        temporary = state_path.with_name(state_path.name + ".tmp")
        torch.save(snapshot, temporary)
        temporary.replace(state_path)

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        shuffled = rng.permutation(fit_indices)
        training_losses: list[float] = []
        adversary_hits: list[bool] = []
        validation_adversary_hits: list[bool] = []
        for batch_number, start in enumerate(range(0, len(shuffled), batch_size), 1):
            if max_train_batches is not None and batch_number > max_train_batches:
                break
            batch_indices = shuffled[start : start + batch_size]
            inputs, targets, conditions, reference_indices = _batch(
                examples,
                batch_indices,
                standardized_features=standardized,
                tone_ids=tone_ids,
                content_ids=content_ids,
                reference_candidates=fit_references,
                receptive_field=receptive_field,
                chunk_samples=chunk_samples,
                rng=rng,
                random_start=True,
            )
            inputs = inputs.to(compute_device)
            targets = targets.to(compute_device)
            conditions = conditions.to(compute_device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(inputs, conditions)
            loss = _loss(prediction, targets)
            if adversary is not None:
                film = model.pre_film(conditions)
                logits = adversary(_reverse_gradient(film, adversary_weight))
                labels = torch.from_numpy(source_labels[reference_indices]).to(
                    compute_device
                )
                adversary_loss = torch.nn.functional.cross_entropy(logits, labels)
                loss = loss + adversary_loss
                adversary_hits.extend(
                    (logits.argmax(dim=1) == labels).detach().cpu().numpy().tolist()
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            training_losses.append(float(loss.detach().cpu()))

        model.eval()
        validation_losses: list[float] = []
        validation_rng = np.random.default_rng(seed)
        with torch.inference_mode():
            for batch_number, start in enumerate(
                range(0, len(validation_indices), batch_size), 1
            ):
                if (
                    max_validation_batches is not None
                    and batch_number > max_validation_batches
                ):
                    break
                batch_indices = validation_indices[start : start + batch_size]
                inputs, targets, conditions, reference_indices = _batch(
                    examples,
                    batch_indices,
                    standardized_features=standardized,
                    tone_ids=tone_ids,
                    content_ids=content_ids,
                    reference_candidates=validation_references,
                    receptive_field=receptive_field,
                    chunk_samples=chunk_samples,
                    rng=validation_rng,
                    random_start=False,
                )
                conditions = conditions.to(compute_device)
                prediction = model(inputs.to(compute_device), conditions)
                validation_losses.append(
                    float(_loss(prediction, targets.to(compute_device)).cpu())
                )
                if adversary is not None:
                    logits = adversary(model.pre_film(conditions))
                    labels = torch.from_numpy(
                        source_labels[reference_indices]
                    ).to(compute_device)
                    validation_adversary_hits.extend(
                        (logits.argmax(dim=1) == labels).cpu().numpy().tolist()
                    )
        train_loss = float(np.mean(training_losses))
        validation_loss = float(np.mean(validation_losses))
        scheduler.step(validation_loss)
        entry: dict[str, float | int] = {
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
        }
        progress = f"epoch {epoch}/{epochs}: train={train_loss:.6f} val={validation_loss:.6f}"
        if adversary is not None:
            entry["train_adversary_accuracy"] = float(np.mean(adversary_hits))
            entry["validation_adversary_accuracy"] = float(
                np.mean(validation_adversary_hits)
            )
            progress += (
                f" adv_train={entry['train_adversary_accuracy']:.3f}"
                f" adv_val={entry['validation_adversary_accuracy']:.3f}"
            )
        history.append(entry)
        print(progress, flush=True)
        if validation_loss < best_validation:
            best_validation = validation_loss
            best_epoch = epoch
            stale_epochs = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "model_config": model_config,
                    "feature_mean": feature_mean,
                    "feature_scale": feature_scale,
                    "receptive_field": receptive_field,
                    "pyneuralfx_commit": PYNEURALFX_COMMIT,
                    "openamp_commit": OPENAMP_COMMIT,
                    "best_epoch": best_epoch,
                    "best_validation_loss": best_validation,
                    "condition_mode": condition_mode,
                    "source_directions": directions,
                    "adversary_weight": adversary_weight,
                    "seed": seed,
                },
                checkpoint,
            )
        else:
            stale_epochs += 1
        _save_training_state(epoch)
        if stale_epochs >= patience:
            print(f"early stop after epoch {epoch}", flush=True)
            break

    state_path.unlink(missing_ok=True)
    report: dict[str, object] = {
        "status": "reference_conditioned_film_gcn_training",
        "claim_boundary": (
            "Uses the MIT-licensed author-maintained PyNeuralFx FiLM-GCN, not the proprietary "
            "encoder or checkpoint from the ISMIR 2024 system."
        ),
        "software": {
            "pyneuralfx_commit": PYNEURALFX_COMMIT,
            "openamp_commit": OPENAMP_COMMIT,
            "compute_device": compute_device,
        },
        "model": {
            **model_config,
            "parameters": int(sum(parameter.numel() for parameter in model.parameters())),
            "receptive_field_samples": receptive_field,
        },
        "design": {
            "fit_contents": len(set(content_ids[fit_mask].tolist())),
            "validation_contents": len(validation_contents),
            "outer_test_contents": len(outer_test_contents),
            "fit_examples": len(fit_indices),
            "validation_examples": len(validation_indices),
            "chunk_samples": chunk_samples,
            "batch_size": batch_size,
            "condition_mode": condition_mode,
            "removed_source_dimensions": len(directions),
            "adversary_weight": adversary_weight,
            "seed": seed,
        },
        "training": {
            "requested_epochs": epochs,
            "completed_epochs": len(history),
            "best_epoch": best_epoch,
            "best_validation_loss": best_validation,
            "history": history,
        },
        "checkpoint": str(checkpoint),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def evaluate(
    di_manifest: Path,
    rendered_manifest: Path,
    feature_archive: Path,
    checkpoint: Path,
    *,
    pyneuralfx_root: Path,
    compute_device: str = "auto",
    per_source_technique: int = 2,
    reference_rotations: int = 2,
    source_dimensions: int = 5,
    seed: int = 20260819,
) -> dict[str, object]:
    """Audit a trained FiLM-GCN with held-out paired reference swaps and interventions."""

    import torch

    if per_source_technique < 1 or reference_rotations < 1:
        raise ValueError("query count and reference rotations must be positive")
    compute_device = _resolve_device(compute_device)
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
        raise ReferenceGCNError("feature archive and rendered manifest samples differ")
    dry_by_id = {record.dry_id: record for record in di_records}
    target_by_key = {(record.dry_id, record.tone_id): record for record in rendered_records}
    sources = sorted(np.unique(source_ids).tolist())
    tones = sorted(np.unique(tone_ids).tolist())
    test_contents = held_out_contents(content_ids, technique_ids)
    outer_train = ~np.isin(content_ids, list(test_contents))
    validation_contents = _inner_validation_contents(
        content_ids, technique_ids, outer_train
    )
    fit_mask = outer_train & ~np.isin(content_ids, list(validation_contents))

    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if state.get("pyneuralfx_commit") != PYNEURALFX_COMMIT:
        raise ReferenceGCNError("checkpoint PyNeuralFx commit does not match the audit")
    mean = np.asarray(state["feature_mean"])
    scale = np.asarray(state["feature_scale"])
    standardized = ((features - mean) / scale).astype(np.float32)
    trained_condition_mode = str(state.get("condition_mode", "raw"))
    stored_directions = np.asarray(
        state.get("source_directions", np.empty((0, standardized.shape[1])))
    ).astype(np.float32)
    directions = (
        stored_directions
        if len(stored_directions)
        else _source_directions(
            standardized, source_ids, fit_mask, dimensions=source_dimensions
        )
    )
    conditions = {
        mode: _intervene_conditions(
            standardized, tone_ids, fit_mask, directions, mode
        )
        for mode in INTERVENTION_MODES
    }
    if trained_condition_mode != "raw":
        # The "raw" slot audits the deployed pipeline the checkpoint was trained with.
        conditions["raw"] = conditions[trained_condition_mode]

    source_labels = (source_ids == sources[1]).astype(int)
    test_mask = ~outer_train

    def _probe_pair(values: np.ndarray) -> dict[str, float]:
        scores: dict[str, float] = {}
        for name, classifier in (
            (
                "linear",
                LogisticRegression(C=0.001, class_weight="balanced", max_iter=5_000),
            ),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=(32,), max_iter=2_000, random_state=seed
                ),
            ),
        ):
            classifier.fit(values[fit_mask], source_labels[fit_mask])
            scores[name] = float(
                balanced_accuracy_score(
                    source_labels[test_mask], classifier.predict(values[test_mask])
                )
            )
        return scores

    condition_probes = {mode: _probe_pair(conditions[mode]) for mode in INTERVENTION_MODES}
    source_probe = {mode: scores["linear"] for mode, scores in condition_probes.items()}

    FiLMGCN = _load_film_gcn(pyneuralfx_root)
    model = FiLMGCN(**state["model_config"])
    model.load_state_dict(state["model_state"])
    model.to(compute_device).eval()
    receptive_field = int(state["receptive_field"])
    with torch.inference_mode():
        film_embedding = (
            model.pre_film(torch.from_numpy(conditions["raw"]).to(compute_device))
            .cpu()
            .numpy()
        )
    film_probe = _probe_pair(film_embedding)

    feature_index_by_key = {
        (
            rendered_by_id[str(sample_id)].content_id,
            rendered_by_id[str(sample_id)].player_id,
            rendered_by_id[str(sample_id)].tone_id,
        ): index
        for index, sample_id in enumerate(sample_ids)
    }
    technique_by_content = {record.content_id: record.technique_id for record in di_records}
    # One extra rotation map supplies the same-source different-content control.
    reference_maps = [
        _reference_content_map(test_contents, technique_by_content, offset=offset)
        for offset in range(1, reference_rotations + 2)
    ]
    queries = select_queries(di_records, test_contents, per_source_technique)
    expected_queries = len(sources) * len(np.unique(technique_ids)) * per_source_technique
    if len(queries) != expected_queries:
        raise ReferenceGCNError("not enough held-out queries for the balanced audit")

    target_errors: dict[str, list[dict[str, float]]] = {
        mode: [] for mode in INTERVENTION_MODES
    }
    swap_errors: dict[str, list[dict[str, float]]] = {
        mode: [] for mode in INTERVENTION_MODES
    }
    dry_errors: list[dict[str, float]] = []
    random_errors: list[dict[str, float]] = []
    content_errors: list[dict[str, float]] = []
    source_swap_distances: list[float] = []
    content_swap_distances: list[float] = []
    cluster_ids: list[str] = []
    perturbation_rng = np.random.default_rng(seed)
    total = (len(reference_maps) - 1) * len(queries) * len(tones)
    completed = 0
    with torch.inference_mode():
        for rotation, reference_for in enumerate(reference_maps[:-1], 1):
            for query in queries:
                dry = dry_by_id[query.dry_id]
                duration = round((query.end_seconds - query.start_seconds) * SAMPLE_RATE)
                input_audio, dry_audio = aligned_chunk(
                    dry,
                    dry,
                    output_start=0,
                    output_samples=duration,
                    receptive_field=receptive_field,
                )
                input_tensor = torch.from_numpy(input_audio).reshape(1, 1, -1)
                reference_content = reference_for[query.content_id]
                control_content = reference_maps[rotation][query.content_id]
                for tone in tones:
                    reference_indices = np.asarray(
                        [
                            feature_index_by_key[(reference_content, source, tone)]
                            for source in sources
                        ]
                    )
                    raw_pair = conditions["raw"][reference_indices]
                    swap_distance = float(np.linalg.norm(raw_pair[1] - raw_pair[0]))
                    source_swap_distances.append(swap_distance)
                    direction = perturbation_rng.normal(size=raw_pair.shape[1])
                    direction /= np.linalg.norm(direction)
                    perturbed = (raw_pair[0] + swap_distance * direction).astype(
                        np.float32
                    )
                    control_condition = conditions["raw"][
                        feature_index_by_key[(control_content, sources[0], tone)]
                    ]
                    content_swap_distances.append(
                        float(np.linalg.norm(control_condition - raw_pair[0]))
                    )
                    stacked_conditions = np.concatenate(
                        [conditions[mode][reference_indices] for mode in INTERVENTION_MODES]
                        + [perturbed[np.newaxis], control_condition[np.newaxis]]
                    )
                    batch = input_tensor.expand(len(stacked_conditions), -1, -1).to(
                        compute_device
                    )
                    prediction = model(
                        batch, torch.from_numpy(stacked_conditions).to(compute_device)
                    )
                    output = prediction[:, 0].detach().cpu().numpy().astype(np.float32)
                    target, _ = _load_segment_retrying(
                        target_by_key[(query.dry_id, tone)]
                    )
                    include_pitch = query.technique_id == "vibrato"
                    if rotation == 1:
                        dry_errors.append(
                            output_metrics(
                                dry_audio, target, include_pitch=include_pitch
                            )
                        )
                    for mode_index, mode in enumerate(INTERVENTION_MODES):
                        pair = output[
                            mode_index * len(sources) : (mode_index + 1) * len(sources)
                        ]
                        target_errors[mode].extend(
                            output_metrics(
                                estimate, target, include_pitch=include_pitch
                            )
                            for estimate in pair
                        )
                        swap_errors[mode].append(
                            output_metrics(
                                pair[0], pair[1], include_pitch=include_pitch
                            )
                        )
                    random_errors.append(
                        output_metrics(
                            output[0], output[-2], include_pitch=include_pitch
                        )
                    )
                    content_errors.append(
                        output_metrics(
                            output[0], output[-1], include_pitch=include_pitch
                        )
                    )
                    cluster_ids.append(f"{query.dry_id}::{tone}")
                    completed += 1
                    if completed % 24 == 0 or completed == total:
                        print(f"evaluated {completed}/{total} FiLM-GCN swap units", flush=True)

    target_means = {
        mode: _mean_metrics(rows) for mode, rows in target_errors.items()
    }
    swap_means = {mode: _mean_metrics(rows) for mode, rows in swap_errors.items()}
    dry_mean = _mean_metrics(dry_errors)
    quality_improvement = {
        key: float(100.0 * (1.0 - target_means["raw"][key] / value))
        if value != 0 and key in target_means["raw"]
        else 0.0
        for key, value in dry_mean.items()
    }
    improved = sum(quality_improvement[key] > 0 for key in CORE_METRICS)
    quality_gate = "pass" if improved >= 3 else "fail"
    raw_intervals = {
        key: _cluster_bootstrap_mean_interval(
            [row[key] for row in swap_errors["raw"] if key in row],
            [
                cluster_id
                for row, cluster_id in zip(
                    swap_errors["raw"], cluster_ids, strict=True
                )
                if key in row
            ],
            seed=seed,
        )
        for key in swap_means["raw"]
    }
    random_mean = _mean_metrics(random_errors)
    random_intervals = {
        key: _cluster_bootstrap_mean_interval(
            [row[key] for row in random_errors if key in row],
            [
                cluster_id
                for row, cluster_id in zip(random_errors, cluster_ids, strict=True)
                if key in row
            ],
            seed=seed,
        )
        for key in random_mean
    }
    swap_to_random_ratio = {
        key: float(swap_means["raw"][key] / random_mean[key])
        if random_mean.get(key)
        else float("nan")
        for key in swap_means["raw"]
    }
    content_mean = _mean_metrics(content_errors)
    content_intervals = {
        key: _cluster_bootstrap_mean_interval(
            [row[key] for row in content_errors if key in row],
            [
                cluster_id
                for row, cluster_id in zip(content_errors, cluster_ids, strict=True)
                if key in row
            ],
            seed=seed,
        )
        for key in content_mean
    }
    swap_to_content_ratio = {
        key: float(swap_means["raw"][key] / content_mean[key])
        if content_mean.get(key)
        else float("nan")
        for key in swap_means["raw"]
    }
    mean_source_distance = float(np.mean(source_swap_distances))
    mean_content_distance = float(np.mean(content_swap_distances))
    distance_normalized_ratio = {
        key: float(
            (swap_means["raw"][key] / mean_source_distance)
            / (content_mean[key] / mean_content_distance)
        )
        if content_mean.get(key) and mean_source_distance
        else float("nan")
        for key in swap_means["raw"]
    }
    intervention_change = {
        mode: {
            key: float(100.0 * (value / swap_means["raw"][key] - 1.0))
            if swap_means["raw"][key] != 0
            else 0.0
            for key, value in swap_means[mode].items()
        }
        for mode in INTERVENTION_MODES[1:]
    }
    decision = _gate_c_decision(quality_gate, distance_normalized_ratio)
    return {
        "status": "reference_conditioned_film_gcn_pilot",
        "date": "2026-08-19",
        "claim_boundary": (
            "Directly reference-conditioned public FiLM-GCN pilot; it is not the unpublished "
            "ISMIR 2024 or EG-VAE model and does not establish population-level leakage."
        ),
        "software": {
            "pyneuralfx_commit": PYNEURALFX_COMMIT,
            "openamp_commit": OPENAMP_COMMIT,
            "checkpoint_best_epoch": int(state["best_epoch"]),
            "trained_condition_mode": trained_condition_mode,
            "adversary_weight": float(state.get("adversary_weight", 0.0)),
            "compute_device": compute_device,
        },
        "design": {
            "fit_contents": len(set(content_ids[fit_mask].tolist())),
            "test_contents": len(test_contents),
            "queries": len(queries),
            "tones": len(tones),
            "reference_rotations": reference_rotations,
            "swap_units": total,
            "sources": sources,
            "removed_source_dimensions": len(directions),
        },
        "held_out_source_probe_balanced_accuracy": source_probe,
        "held_out_source_probe_mlp_balanced_accuracy": {
            mode: scores["mlp"] for mode, scores in condition_probes.items()
        },
        "film_embedding_source_probe_balanced_accuracy": film_probe,
        "quality_gate": {
            "decision": quality_gate,
            "rule": "raw model must improve at least three of four core metrics over dry input",
            "dry_to_target_error_mean": dry_mean,
            "raw_model_to_target_error_mean": target_means["raw"],
            "raw_improvement_over_dry_percent": quality_improvement,
        },
        "target_error_mean": target_means,
        "reference_swap_error_mean": swap_means,
        "raw_reference_swap_mean_95ci": raw_intervals,
        "random_matched_perturbation_error_mean": random_mean,
        "random_matched_perturbation_mean_95ci": random_intervals,
        "swap_to_matched_random_ratio": swap_to_random_ratio,
        "random_control_note": (
            "The control perturbs the first reference embedding by a random isotropic "
            "direction scaled to the exact P1-P2 embedding distance; ratios near or "
            "below 1 mean swaps are indistinguishable from generic condition "
            "sensitivity."
        ),
        "content_control_error_mean": content_mean,
        "content_control_mean_95ci": content_intervals,
        "swap_to_content_control_ratio": swap_to_content_ratio,
        "distance_normalized_swap_to_content_ratio": distance_normalized_ratio,
        "embedding_distance_mean": {
            "source_swap": mean_source_distance,
            "content_swap": mean_content_distance,
        },
        "content_control_note": (
            "The content control keeps the source and tone fixed and swaps only the "
            "reference content (an on-manifold, product-legitimate variation); compare "
            "against the source swap with the embedding distances above, since the two "
            "perturbations are not distance-matched by construction."
        ),
        "intervention_change_percent": intervention_change,
        "intervention_change_note": (
            "source_projected and tone_centroid arms apply inference-time interventions "
            "to this checkpoint's trained weights; for raw-trained checkpoints they "
            "reflect train/test mismatch and are superseded by trained-in comparisons "
            "(Pilots 007/010). Do not quote them as mitigation results."
        ),
        "gate_c_decision": decision,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("di_manifest", type=Path)
    parser.add_argument("rendered_manifest", type=Path)
    parser.add_argument("feature_archive", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--pyneuralfx-root", type=Path, required=True)
    parser.add_argument("--compute-device", choices=("auto", "cpu", "mps"), default="auto")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--chunk-samples", type=int, default=DEFAULT_CHUNK_SAMPLES)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--max-train-batches", type=int)
    parser.add_argument("--max-validation-batches", type=int)
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--condition-mode", choices=INTERVENTION_MODES, default="raw")
    parser.add_argument("--adversary-weight", type=float, default=0.0)
    parser.add_argument("--n-channels", type=int, default=16)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--seed", type=int, default=20260819)
    parser.add_argument("--per-source-technique", type=int, default=2)
    parser.add_argument("--reference-rotations", type=int, default=2)
    parser.add_argument("--source-dimensions", type=int, default=5)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.evaluate:
        report = evaluate(
            args.di_manifest,
            args.rendered_manifest,
            args.feature_archive,
            args.checkpoint,
            pyneuralfx_root=args.pyneuralfx_root,
            compute_device=args.compute_device,
            per_source_technique=args.per_source_technique,
            reference_rotations=args.reference_rotations,
            source_dimensions=args.source_dimensions,
        )
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    else:
        report = train(
            args.di_manifest,
            args.rendered_manifest,
            args.feature_archive,
            args.checkpoint,
            args.report,
            pyneuralfx_root=args.pyneuralfx_root,
            compute_device=args.compute_device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            chunk_samples=args.chunk_samples,
            learning_rate=args.learning_rate,
            patience=args.patience,
            max_train_batches=args.max_train_batches,
            max_validation_batches=args.max_validation_batches,
            condition_mode=args.condition_mode,
            source_dimensions=args.source_dimensions,
            adversary_weight=args.adversary_weight,
            n_channels=args.n_channels,
            resume=not args.no_resume,
            seed=args.seed,
        )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
