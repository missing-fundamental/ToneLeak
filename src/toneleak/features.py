"""Extract a reproducible handcrafted baseline from a ToneLeak manifest."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from toneleak.manifest import ManifestRecord, load_manifest, validate_manifest

SAMPLE_RATE = 22_050
N_MELS = 64
N_FFT = 2_048
HOP_LENGTH = 512


def load_aligned_segment(record: ManifestRecord, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Load, downmix, resample, and length-normalize the wet interval for one record."""

    info = sf.info(record.wet_path)
    start_frame = round(record.start_seconds * info.samplerate)
    stop_frame = round(record.end_seconds * info.samplerate)
    audio, native_rate = sf.read(
        record.wet_path,
        start=start_frame,
        stop=stop_frame,
        always_2d=True,
        dtype="float32",
    )
    audio = np.mean(audio, axis=1)
    if native_rate != sample_rate:
        audio = librosa.resample(audio, orig_sr=native_rate, target_sr=sample_rate)

    expected_samples = round((record.end_seconds - record.start_seconds) * sample_rate)
    if len(audio) < expected_samples:
        audio = np.pad(audio, (0, expected_samples - len(audio)))
    else:
        audio = audio[:expected_samples]
    return audio.astype(np.float32, copy=False)


def logmel_summary(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Summarize log-mel energy and first-order temporal differences."""

    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sample_rate,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        fmin=40.0,
        fmax=sample_rate / 2,
        power=2.0,
    )
    logmel = librosa.power_to_db(mel, ref=np.max)
    delta = librosa.feature.delta(logmel)
    features = np.concatenate(
        (
            np.mean(logmel, axis=1),
            np.std(logmel, axis=1),
            np.mean(delta, axis=1),
            np.std(delta, axis=1),
        )
    )
    return features.astype(np.float32)


def extract(records: Sequence[ManifestRecord]) -> np.ndarray:
    """Extract one fixed-dimensional feature vector per record."""

    vectors = [logmel_summary(load_aligned_segment(record)) for record in records]
    return np.stack(vectors)


def save_feature_archive(
    output: Path,
    records: Sequence[ManifestRecord],
    features: np.ndarray,
    *,
    feature_name: str = "logmel-mean-std-delta-v1",
    sample_rate: int = SAMPLE_RATE,
) -> None:
    """Save features with the labels and grouping variables required by probes."""

    output.parent.mkdir(parents=True, exist_ok=True)
    metadata_fields = (
        "sample_id",
        "dry_id",
        "tone_id",
        "technique_id",
        "player_id",
        "guitar_id",
        "pickup_id",
        "content_id",
        "split",
    )
    arrays = {
        field: np.asarray([getattr(record, field) for record in records])
        for field in metadata_fields
    }
    np.savez_compressed(
        output,
        features=features,
        feature_name=np.asarray(feature_name),
        sample_rate=np.asarray(sample_rate),
        **arrays,
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    records = load_manifest(args.manifest)
    validate_manifest(records, check_paths=True)
    features = extract(records)
    save_feature_archive(args.output, records, features)
    print(f"wrote {args.output}: shape={features.shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
