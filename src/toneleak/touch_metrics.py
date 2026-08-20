"""Objective output metrics for the ToneLeak causal pilots."""

from __future__ import annotations

import librosa
import numpy as np

SAMPLE_RATE = 44_100
N_FFT = 2_048
HOP_LENGTH = 512
PITCH_FRAME_LENGTH = 2_048
MIN_SEGMENT_FRAMES = 64
BEND_BAND_MAX_HZ = 2.5
VIBRATO_BAND_HZ = (4.0, 8.0)
RATE_EXTENT_FLOOR_CENTS = 10.0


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
    include_pitch: bool = False,
    sample_rate: int = SAMPLE_RATE,
) -> dict[str, float]:
    """Measure tone, onset, dynamics, and optional pitch-based touch discrepancy."""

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
    if include_pitch:
        metrics.update(pitch_metrics(estimate, reference, sample_rate=sample_rate))
    return metrics


def _pitch_contour(audio: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    """Track pitch in cents with pYIN, returning the contour and its voiced mask."""

    pitch, voiced, _ = librosa.pyin(
        audio,
        fmin=65.0,
        fmax=1_400.0,
        sr=sample_rate,
        frame_length=PITCH_FRAME_LENGTH,
        hop_length=HOP_LENGTH,
    )
    cents = 1_200.0 * np.log2(np.maximum(np.nan_to_num(pitch, nan=1.0), 1e-6))
    return cents, voiced & np.isfinite(pitch)


def _segments(mask: np.ndarray, minimum_frames: int) -> list[slice]:
    """Contiguous True runs of at least minimum_frames, as slices."""

    padded = np.diff(np.concatenate(([0], mask.astype(int), [0])))
    starts = np.flatnonzero(padded == 1)
    stops = np.flatnonzero(padded == -1)
    return [
        slice(start, stop)
        for start, stop in zip(starts, stops, strict=True)
        if stop - start >= minimum_frames
    ]


def _pitch_trend(contour: np.ndarray, frame_rate: float) -> np.ndarray:
    """Slow pitch motion: linear detrend plus an FFT low-pass in the bend band."""

    positions = np.arange(len(contour), dtype=float)
    slope, intercept = np.polyfit(positions, contour, 1)
    line = slope * positions + intercept
    spectrum = np.fft.rfft(contour - line)
    frequencies = np.fft.rfftfreq(len(contour), d=1.0 / frame_rate)
    low = np.fft.irfft(
        np.where(frequencies <= BEND_BAND_MAX_HZ, spectrum, 0.0), n=len(contour)
    )
    return low + line


RATE_FFT_SIZE = 4_096


def _band_component(residual: np.ndarray, frame_rate: float) -> tuple[float, float]:
    """Sinusoid extent (cents) and peak rate (Hz) of the vibrato band of a residual.

    The extent uses the segment-length FFT so the band-passed RMS stays exact; the
    rate uses a zero-padded FFT (~0.02 Hz grid) because raw segment bins are ~1.3 Hz
    apart, far too coarse to compare realistic vibrato rates.
    """

    spectrum = np.fft.rfft(residual)
    frequencies = np.fft.rfftfreq(len(residual), d=1.0 / frame_rate)
    in_band = (frequencies >= VIBRATO_BAND_HZ[0]) & (frequencies <= VIBRATO_BAND_HZ[1])
    if not np.any(in_band):
        return 0.0, float("nan")
    band_pass = np.fft.irfft(np.where(in_band, spectrum, 0.0), n=len(residual))
    extent = float(np.sqrt(2.0) * np.sqrt(np.mean(band_pass**2)))
    padded_size = max(RATE_FFT_SIZE, len(residual))
    padded = np.abs(np.fft.rfft(residual * np.hanning(len(residual)), n=padded_size))
    padded_frequencies = np.fft.rfftfreq(padded_size, d=1.0 / frame_rate)
    padded_band = (padded_frequencies >= VIBRATO_BAND_HZ[0]) & (
        padded_frequencies <= VIBRATO_BAND_HZ[1]
    )
    rate = float(padded_frequencies[padded_band][np.argmax(padded[padded_band])])
    return extent, rate


def pitch_metrics(
    estimate: np.ndarray, reference: np.ndarray, *, sample_rate: int = SAMPLE_RATE
) -> dict[str, float]:
    """Per-segment pitch-contour, bend-depth, and vibrato discrepancies.

    Frames voiced in both signals and RMS-active in the reference are split into
    contiguous segments (roughly per note). Within each segment a median-filtered
    trend separates slow pitch motion (bends) from the vibrato-band residual, so
    extents are compared per segment instead of cancelling across a whole phrase.
    """

    empty = {
        "pitch_contour_mae_cents": float("nan"),
        "bend_depth_error_cents": float("nan"),
        "vibrato_extent_error_cents": float("nan"),
        "vibrato_rate_error_hz": float("nan"),
    }
    estimate, reference = _same_length(estimate, reference)
    estimate_cents, estimate_voiced = _pitch_contour(estimate, sample_rate)
    reference_cents, reference_voiced = _pitch_contour(reference, sample_rate)
    length = min(len(estimate_cents), len(reference_cents))
    reference_rms = _rms_db(reference)[:length]
    active = reference_rms >= np.percentile(reference_rms, 95) - 30.0
    used = estimate_voiced[:length] & reference_voiced[:length] & active
    segments = _segments(used, MIN_SEGMENT_FRAMES)
    if not segments:
        return empty

    frame_rate = sample_rate / HOP_LENGTH
    weights: list[int] = []
    contour_errors: list[float] = []
    bend_errors: list[float] = []
    extent_errors: list[float] = []
    rate_errors: list[float] = []
    for segment in segments:
        estimate_segment = estimate_cents[segment]
        reference_segment = reference_cents[segment]
        offset_free = (estimate_segment - np.median(estimate_segment)) - (
            reference_segment - np.median(reference_segment)
        )
        contour_errors.append(float(np.mean(np.abs(offset_free))))
        estimate_trend = _pitch_trend(estimate_segment, frame_rate)
        reference_trend = _pitch_trend(reference_segment, frame_rate)
        bend_errors.append(
            float(
                abs(
                    (estimate_trend.max() - estimate_trend.min())
                    - (reference_trend.max() - reference_trend.min())
                )
            )
        )
        estimate_extent, estimate_rate = _band_component(
            estimate_segment - estimate_trend, frame_rate
        )
        reference_extent, reference_rate = _band_component(
            reference_segment - reference_trend, frame_rate
        )
        extent_errors.append(float(abs(estimate_extent - reference_extent)))
        if min(estimate_extent, reference_extent) >= RATE_EXTENT_FLOOR_CENTS:
            rate_errors.append(float(abs(estimate_rate - reference_rate)))
        else:
            rate_errors.append(float("nan"))
        weights.append(segment.stop - segment.start)

    weight_array = np.asarray(weights, dtype=float)

    def _weighted(values: list[float]) -> float:
        array = np.asarray(values, dtype=float)
        valid = np.isfinite(array)
        if not np.any(valid):
            return float("nan")
        return float(np.average(array[valid], weights=weight_array[valid]))

    return {
        "pitch_contour_mae_cents": _weighted(contour_errors),
        "bend_depth_error_cents": _weighted(bend_errors),
        "vibrato_extent_error_cents": _weighted(extent_errors),
        "vibrato_rate_error_hz": _weighted(rate_errors),
    }
