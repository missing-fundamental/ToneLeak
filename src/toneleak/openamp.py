"""Render counterfactual guitar tones and extract OpenAmp Fx embeddings.

OpenAmp remains an external research dependency because its repository does not currently
declare a software license. This module loads a user-provided checkout without copying any
OpenAmp source or weights into ToneLeak.
"""

from __future__ import annotations

import argparse
import importlib
import json
import re
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from toneleak.features import save_feature_archive
from toneleak.manifest import (
    ManifestRecord,
    load_manifest,
    validate_manifest,
    write_manifest,
)

SAMPLE_RATE = 44_100
OPENAMP_COMMIT = "b57993408a61d94bf9425ca0acf7af4b3c27f3eb"
DEFAULT_CHECKPOINT = "conf102-UniFx-GiddyDisco113-ep3.pt"
DEFAULT_PRE_ROLL_SECONDS = 0.25


class OpenAmpError(RuntimeError):
    """Raised when the external OpenAmp checkout cannot satisfy the experiment contract."""


def matched_di_records(records: Sequence[ManifestRecord]) -> list[ManifestRecord]:
    """Return DI records whose content is represented by every source in the manifest."""

    di_records = [record for record in records if record.tone_id == "di"]
    players = {record.player_id for record in di_records}
    players_by_content: dict[str, set[str]] = {}
    for record in di_records:
        players_by_content.setdefault(record.content_id, set()).add(record.player_id)
    matched_contents = {
        content_id
        for content_id, content_players in players_by_content.items()
        if content_players == players
    }
    return [record for record in di_records if record.content_id in matched_contents]


def _verify_checkout(root: Path) -> None:
    required = (
        root / "Utils" / "fxenc_models.py",
        root / "Utils" / "uniamp_models.py",
        root / "Checkpoints" / "conf_fxenc.py",
        root / "Checkpoints" / "UniFxModel" / "uniamp_confs.py",
        root / "Checkpoints" / "UniFxModel" / "train_index.csv",
        root / "Checkpoints" / "FxEncoder-splendidbreeze23-ep45.pt",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise OpenAmpError(f"OpenAmp checkout is incomplete: {', '.join(missing)}")


def _import_openamp(root: Path):
    _verify_checkout(root)
    root_text = str(root.resolve())
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    try:
        conf_fxenc = importlib.import_module("Checkpoints.conf_fxenc")
        uniamp_confs = importlib.import_module("Checkpoints.UniFxModel.uniamp_confs")
        fxenc_models = importlib.import_module("Utils.fxenc_models")
        uniamp_models = importlib.import_module("Utils.uniamp_models")
    except ImportError as error:
        raise OpenAmpError(f"could not import OpenAmp from {root}: {error}") from error
    return conf_fxenc, uniamp_confs, fxenc_models, uniamp_models


def _resolve_device(requested: str) -> str:
    try:
        import torch
    except ImportError as error:
        raise OpenAmpError("OpenAmp inference requires torch") from error
    if requested == "auto":
        return "mps" if torch.backends.mps.is_available() else "cpu"
    if requested == "mps" and not torch.backends.mps.is_available():
        raise OpenAmpError("MPS was requested but is not available")
    if requested not in {"cpu", "mps"}:
        raise OpenAmpError(f"unsupported compute device: {requested}")
    return requested


def _load_universal_amp(
    root: Path, checkpoint: str = DEFAULT_CHECKPOINT, *, compute_device: str = "cpu"
):
    try:
        import pandas as pd
        import torch
    except ImportError as error:
        raise OpenAmpError("OpenAmp inference requires pandas and torch") from error

    _, uniamp_confs, _, uniamp_models = _import_openamp(root)
    checkpoint_path = root / "Checkpoints" / "UniFxModel" / checkpoint
    if not checkpoint_path.is_file():
        raise OpenAmpError(f"universal amp checkpoint not found: {checkpoint_path}")
    match = re.match(r"conf(\d+)-", checkpoint)
    if match is None:
        raise OpenAmpError(f"cannot infer OpenAmp configuration from checkpoint: {checkpoint}")
    config_id = int(match.group(1))
    index_path = root / "Checkpoints" / "UniFxModel" / "train_index.csv"
    device_table = pd.read_csv(index_path, index_col=0)
    model = uniamp_models.TCN(
        **uniamp_confs.main(model_conf=config_id), num_emb=device_table.shape[0]
    )
    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.to(compute_device)
    model.eval()
    return model, device_table


def _load_fx_encoder(root: Path, *, compute_device: str = "cpu"):
    try:
        import torch
    except ImportError as error:
        raise OpenAmpError("Fx-Encoder inference requires torch") from error

    conf_fxenc, _, fxenc_models, _ = _import_openamp(root)
    checkpoint = root / "Checkpoints" / "FxEncoder-splendidbreeze23-ep45.pt"
    config = conf_fxenc.main(config_set=1, db_path="")
    model = fxenc_models.FXencoder(config["encoder_conf"])
    state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.to(compute_device)
    model.eval()
    return model


def device_conditions(model, device_ids: Sequence[int], *, compute_device: str = "cpu"):
    """Return the continuous conditions used internally for OpenAmp device IDs."""

    try:
        import torch
    except ImportError as error:
        raise OpenAmpError("OpenAmp inference requires torch") from error

    ids = torch.as_tensor(device_ids, dtype=torch.long, device=compute_device)
    conditions = model.emb(ids)
    if model.emb_proj:
        conditions = model.projector(conditions)
    return conditions


def process_with_condition(model, audio, condition):
    """Run the public universal amp with an explicitly supplied condition tensor."""

    if audio.ndim != 3 or audio.shape[1] != 1:
        raise OpenAmpError("audio must have shape (batch, 1, samples)")
    if condition.ndim != 2 or condition.shape[0] != audio.shape[0]:
        raise OpenAmpError("condition must have shape (batch, condition_dimension)")
    hidden = model.first_conv(audio)
    skip = 0
    for block in model.blocks:
        hidden, contribution = block(hidden, condition)
        skip += contribution
    return model.last_conv(skip)


def _load_segment(
    record: ManifestRecord,
    *,
    sample_rate: int = SAMPLE_RATE,
    pre_roll_seconds: float = 0.0,
) -> tuple[np.ndarray, int]:
    path = Path(record.wet_path)
    info = sf.info(path)
    requested_start = record.start_seconds - pre_roll_seconds
    source_start = max(0.0, requested_start)
    start_frame = round(source_start * info.samplerate)
    stop_frame = round(record.end_seconds * info.samplerate)
    audio, native_rate = sf.read(
        path,
        start=start_frame,
        stop=stop_frame,
        always_2d=True,
        dtype="float32",
    )
    audio = np.mean(audio, axis=1)
    if native_rate != sample_rate:
        audio = librosa.resample(audio, orig_sr=native_rate, target_sr=sample_rate)

    missing_pre_roll = max(0.0, -requested_start)
    if missing_pre_roll:
        audio = np.pad(audio, (round(missing_pre_roll * sample_rate), 0))
    expected = round(
        (record.end_seconds - record.start_seconds + pre_roll_seconds) * sample_rate
    )
    if len(audio) < expected:
        audio = np.pad(audio, (0, expected - len(audio)))
    return audio[:expected].astype(np.float32, copy=False), round(pre_roll_seconds * sample_rate)


def _safe_slug(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "-", value).strip("-")


def render(
    records: Sequence[ManifestRecord],
    *,
    openamp_root: Path,
    output_directory: Path,
    device_ids: Sequence[int],
    checkpoint: str = DEFAULT_CHECKPOINT,
    pre_roll_seconds: float = DEFAULT_PRE_ROLL_SECONDS,
    compute_device: str = "auto",
    force: bool = False,
) -> list[ManifestRecord]:
    """Render every DI record with identical OpenAmp devices and return a paired manifest."""

    try:
        import torch
    except ImportError as error:
        raise OpenAmpError("OpenAmp inference requires torch") from error

    if not device_ids:
        raise OpenAmpError("at least one device ID is required")
    compute_device = _resolve_device(compute_device)
    model, device_table = _load_universal_amp(
        openamp_root, checkpoint, compute_device=compute_device
    )
    print(f"OpenAmp compute device: {compute_device}", flush=True)
    invalid = [device_id for device_id in device_ids if device_id not in device_table.index]
    if invalid:
        raise OpenAmpError(f"unknown device IDs: {invalid}")

    output_directory.mkdir(parents=True, exist_ok=True)
    rendered: list[ManifestRecord] = []
    total = len(records) * len(device_ids)
    completed = 0
    with torch.inference_mode():
        for record in records:
            audio, crop_samples = _load_segment(record, pre_roll_seconds=pre_roll_seconds)
            tensor = torch.from_numpy(audio).reshape(1, 1, -1)
            expected_samples = round(
                (record.end_seconds - record.start_seconds) * SAMPLE_RATE
            )
            pending: list[tuple[int, str, Path]] = []
            for device_id in device_ids:
                device_name = str(device_table.loc[device_id, "model"])
                device_slug = _safe_slug(Path(device_name).stem)
                tone_id = f"openamp-d{device_id:03d}__{device_slug}"
                destination = output_directory / tone_id / f"{record.dry_id}.wav"
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.is_file() and not force:
                    info = sf.info(destination)
                    if info.samplerate == SAMPLE_RATE and info.frames == expected_samples:
                        completed += 1
                    else:
                        pending.append((device_id, tone_id, destination))
                else:
                    pending.append((device_id, tone_id, destination))
                rendered.append(
                    replace(
                        record,
                        sample_id=f"{record.dry_id}__openamp-d{device_id:03d}",
                        wet_path=str(destination.resolve()),
                        start_seconds=0.0,
                        end_seconds=expected_samples / SAMPLE_RATE,
                        tone_id=tone_id,
                    )
                )
            if pending:
                batch = tensor.expand(len(pending), -1, -1).contiguous().to(compute_device)
                batch_device_ids = [device_id for device_id, _, _ in pending]
                with torch.device(compute_device):
                    output = model.proc_with_emb_id(batch, batch_device_ids)
                for batch_index, (_, _, destination) in enumerate(pending):
                    values = output[
                        batch_index, 0, crop_samples : crop_samples + expected_samples
                    ]
                    values = values.detach().cpu().numpy().astype(np.float32, copy=False)
                    sf.write(destination, values, SAMPLE_RATE, subtype="FLOAT")
                    completed += 1
            if completed % 50 < len(device_ids) or completed == total:
                print(f"rendered {completed}/{total}", flush=True)
    return rendered


def extract_fx_embeddings(
    records: Sequence[ManifestRecord],
    *,
    openamp_root: Path,
    compute_device: str = "auto",
    batch_size: int = 4,
) -> np.ndarray:
    """Extract one 64-dimensional published OpenAmp Fx embedding per record."""

    try:
        import torch
    except ImportError as error:
        raise OpenAmpError("Fx-Encoder inference requires torch") from error

    compute_device = _resolve_device(compute_device)
    model = _load_fx_encoder(openamp_root, compute_device=compute_device)
    print(f"OpenAmp compute device: {compute_device}", flush=True)
    if batch_size < 1:
        raise OpenAmpError("batch size must be positive")
    vectors: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(records), batch_size):
            batch_records = records[start : start + batch_size]
            batch_audio = [_load_segment(record)[0] for record in batch_records]
            if len({len(audio) for audio in batch_audio}) == 1:
                tensor = torch.from_numpy(np.stack(batch_audio)[:, np.newaxis, :])
                embeddings = model(tensor.to(compute_device)).detach().cpu().numpy()
            else:
                embeddings = np.concatenate(
                    [
                        model(
                            torch.from_numpy(audio)
                            .reshape(1, 1, -1)
                            .to(compute_device)
                        )
                        .detach()
                        .cpu()
                        .numpy()
                        for audio in batch_audio
                    ]
                )
            vectors.extend(
                embedding.astype(np.float32, copy=False) for embedding in embeddings
            )
            completed = start + len(batch_records)
            if completed % 100 < batch_size or completed == len(records):
                print(f"encoded {completed}/{len(records)}", flush=True)
    return np.stack(vectors)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    render_parser = subparsers.add_parser("render", help="render DI with fixed OpenAmp devices")
    render_parser.add_argument("manifest", type=Path)
    render_parser.add_argument("output_directory", type=Path)
    render_parser.add_argument("output_manifest", type=Path)
    render_parser.add_argument("--openamp-root", type=Path, required=True)
    render_parser.add_argument("--device-id", type=int, action="append", required=True)
    render_parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    render_parser.add_argument("--compute-device", choices=("auto", "cpu", "mps"), default="auto")
    render_parser.add_argument("--force", action="store_true")
    render_parser.add_argument("--all-di", action="store_true")

    encode_parser = subparsers.add_parser("encode", help="extract published Fx embeddings")
    encode_parser.add_argument("manifest", type=Path)
    encode_parser.add_argument("output", type=Path)
    encode_parser.add_argument("--openamp-root", type=Path, required=True)
    encode_parser.add_argument("--compute-device", choices=("auto", "cpu", "mps"), default="auto")
    encode_parser.add_argument("--batch-size", type=int, default=4)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    records = load_manifest(args.manifest)
    validate_manifest(records, check_paths=True)
    if args.command == "render":
        di_records = [record for record in records if record.tone_id == "di"]
        if not args.all_di:
            di_records = matched_di_records(records)
        rendered = render(
            di_records,
            openamp_root=args.openamp_root,
            output_directory=args.output_directory,
            device_ids=args.device_id,
            checkpoint=args.checkpoint,
            compute_device=args.compute_device,
            force=args.force,
        )
        validate_manifest(rendered, check_paths=True)
        write_manifest(args.output_manifest, rendered)
        tones = Counter(record.tone_id for record in rendered)
        print(json.dumps({"records": len(rendered), "tones": tones}, indent=2))
        return 0
    if args.command == "encode":
        features = extract_fx_embeddings(
            records,
            openamp_root=args.openamp_root,
            compute_device=args.compute_device,
            batch_size=args.batch_size,
        )
        save_feature_archive(
            args.output,
            records,
            features,
            feature_name=f"openamp-fxencoder-{OPENAMP_COMMIT[:12]}-64d",
            sample_rate=SAMPLE_RATE,
        )
        print(f"wrote {args.output}: shape={features.shape}")
        return 0
    raise AssertionError(f"unexpected command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
