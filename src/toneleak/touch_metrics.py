"""Objective output metrics for the first ToneLeak causal pilot."""

from __future__ import annotations

import librosa
import numpy as np

SAMPLE_RATE = 44_100
N_FFT = 2_048
HOP_LENGTH = 512


def _same_length(left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    length = min(len(left), len(right))
    if length < N_FFT:
        raise ValueError(f"audio must contain at least {N_FFT} samples")
    return np.asarray(left[:length], dtype=np.float32), np.asarray(right[:length], dtype=np.float32)


def _rms_db(audio: np.ndarray) -> np.ndarray:
    rms = librosa.feature.rms(y=audio, frame_length=N_FFT, hop_length=HOP_LENGTH)[0]
    return librosa.amplitude_to_db(np.maximum(rms, 1e-7), ref=1.0, top_db=None)


def output_metrics(
    estimate: np.ndarray,
    reference: np.ndarray,
    *,
    include_vibrato: bool = False,
    sample_rate: int = SAMPLE_RATE,
) -> dict[str, float]:
    """Measure tone, onset, dynamics, and optional pitch-contour discrepancy."""

    estimate, reference = _same_length(estimate, reference)
    estimate_stft = np.abs(librosa.stft(estimate, n_fft=N_FFT, hop_length=HOP_LENGTH))
    reference_stft = np.abs(librosa.stft(reference, n_fft=N_FFT, hop_length=HOP_LENGTH))
    log_spectral_rmse = float(
        np.sqrt(np.mean((np.log1p(100.0 * estimate_stft) - np.log1p(100.0 * reference_stft)) ** 2))
    )

    estimate_onset = librosa.onset.onset_strength(
        y=estimate, sr=sample_rate, n_fft=N_FFT, hop_length=HOP_LENGTH
    )
    reference_onset = librosa.onset.onset_strength(
        y=reference, sr=sample_rate, n_fft=N_FFT, hop_length=HOP_LENGTH
    )
    onset_scale = max(float(np.percentile(reference_onset, 95)), 1e-6)
    onset_envelope_rmse = float(
        np.sqrt(np.mean(((estimate_onset - reference_onset) / onset_scale) ** 2))
    )

    estimate_rms = _rms_db(estimate)
    reference_rms = _rms_db(reference)
    rms_envelope_rmse_db = float(np.sqrt(np.mean((estimate_rms - reference_rms) ** 2)))
    estimate_range = np.percentile(estimate_rms, 95) - np.percentile(estimate_rms, 10)
    reference_range = np.percentile(reference_rms, 95) - np.percentile(reference_rms, 10)
    metrics = {
        "log_spectral_rmse": log_spectral_rmse,
        "onset_envelope_rmse": onset_envelope_rmse,
        "rms_envelope_rmse_db": rms_envelope_rmse_db,
        "dynamic_range_error_db": float(abs(estimate_range - reference_range)),
    }
    if include_vibrato:
        metrics.update(_vibrato_metrics(estimate, reference, sample_rate=sample_rate))
    return metrics


def _pitch_contour(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    pitch = librosa.yin(
        audio,
        fmin=65.0,
        fmax=1_400.0,
        sr=sample_rate,
        frame_length=4_096,
        hop_length=HOP_LENGTH,
    )
    return 1_200.0 * np.log2(np.maximum(pitch, 1e-6))


def _vibrato_metrics(
    estimate: np.ndarray, reference: np.ndarray, *, sample_rate: int
) -> dict[str, float]:
    estimate_cents = _pitch_contour(estimate, sample_rate)
    reference_cents = _pitch_contour(reference, sample_rate)
    length = min(len(estimate_cents), len(reference_cents))
    estimate_cents = estimate_cents[:length]
    reference_cents = reference_cents[:length]
    reference_rms = _rms_db(reference)[:length]
    active = reference_rms > np.percentile(reference_rms, 25)
    active &= np.isfinite(estimate_cents) & np.isfinite(reference_cents)
    if np.count_nonzero(active) < 8:
        return {"pitch_contour_mae_cents": float("nan"), "vibrato_extent_error_cents": float("nan")}
    estimate_centered = estimate_cents[active] - np.median(estimate_cents[active])
    reference_centered = reference_cents[active] - np.median(reference_cents[active])
    return {
        "pitch_contour_mae_cents": float(np.median(np.abs(estimate_centered - reference_centered))),
        "vibrato_extent_error_cents": float(
            abs(
                np.percentile(estimate_centered, 90)
                - np.percentile(estimate_centered, 10)
                - (np.percentile(reference_centered, 90) - np.percentile(reference_centered, 10))
            )
        ),
    }
