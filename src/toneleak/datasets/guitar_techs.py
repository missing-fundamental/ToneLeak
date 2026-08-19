"""Create a ToneLeak manifest from extracted Guitar-TECHS technique archives."""

from __future__ import annotations

import argparse
import re
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from toneleak.manifest import ManifestRecord, summarize, validate_manifest, write_manifest


@dataclass(frozen=True, slots=True)
class PlayerMetadata:
    player_id: str
    guitar_id: str
    pickup_id: str
    amp_tone_id: str
    split: str


PLAYERS = {
    "P1": PlayerMetadata(
        player_id="guitar-techs-player-01",
        guitar_id="ibanez-pf300",
        pickup_id="bridge",
        amp_tone_id="orange-cr60__sm57__flat",
        split="train",
    ),
    "P2": PlayerMetadata(
        player_id="guitar-techs-player-02",
        guitar_id="evh-wolfgang",
        pickup_id="neck",
        amp_tone_id="yamaha-yb15__at2020__flat",
        split="test",
    ),
}

TECHNIQUE_NAMES = {
    "Harmonics": "harmonic",
    "PalmMute": "palm-mute",
    "PinchHarmonics": "pinch-harmonic",
    "Vibrato": "vibrato",
}

SEGMENT_SECONDS = 4.0


class GuitarTechsLayoutError(ValueError):
    """Raised when an extracted archive does not match the published layout."""


def wav_duration_seconds(path: Path) -> float:
    """Read a RIFF/WAVE duration without requiring an audio package.

    Guitar-TECHS contains both PCM and IEEE-float WAV files. Python's :mod:`wave` rejects the
    latter on some versions, while duration only requires the byte rate and data chunk size.
    """

    with path.open("rb") as handle:
        header = handle.read(12)
        if len(header) != 12 or header[:4] != b"RIFF" or header[8:] != b"WAVE":
            raise GuitarTechsLayoutError(f"unsupported WAV header: {path}")

        byte_rate: int | None = None
        data_size: int | None = None
        while chunk_header := handle.read(8):
            if len(chunk_header) != 8:
                raise GuitarTechsLayoutError(f"truncated WAV chunk header: {path}")
            chunk_id, chunk_size = struct.unpack("<4sI", chunk_header)
            if chunk_id == b"fmt ":
                payload = handle.read(chunk_size)
                if len(payload) < 12:
                    raise GuitarTechsLayoutError(f"invalid fmt chunk: {path}")
                byte_rate = struct.unpack_from("<I", payload, 8)[0]
            elif chunk_id == b"data":
                data_size = chunk_size
                handle.seek(chunk_size, 1)
            else:
                handle.seek(chunk_size, 1)
            if chunk_size % 2:
                handle.seek(1, 1)
            if byte_rate is not None and data_size is not None:
                if byte_rate <= 0:
                    raise GuitarTechsLayoutError(f"invalid byte rate in {path}")
                return data_size / byte_rate

    raise GuitarTechsLayoutError(f"missing fmt or data chunk: {path}")


def discover_records(root: Path) -> list[ManifestRecord]:
    """Discover aligned DI/mic-amp sessions and emit DI plus wet rows for each session."""

    records: list[ManifestRecord] = []
    player_dirs = sorted(path for path in root.glob("P*_techniques") if path.is_dir())
    if not player_dirs:
        raise GuitarTechsLayoutError(f"no P*_techniques directories found under {root}")

    for player_dir in player_dirs:
        match = re.fullmatch(r"(P\d+)_techniques", player_dir.name)
        if match is None or match.group(1) not in PLAYERS:
            continue
        player_key = match.group(1)
        metadata = PLAYERS[player_key]
        direct_dir = player_dir / "audio" / "directinput"
        amp_dir = player_dir / "audio" / "micamp"

        for dry_path in sorted(direct_dir.glob("directinput_*.wav")):
            published_name = dry_path.stem.removeprefix("directinput_")
            technique = TECHNIQUE_NAMES.get(published_name)
            if technique is None:
                # Bendings are free-duration performances and require MIDI-event segmentation.
                # They are intentionally excluded from the fixed-grid pilot.
                continue
            wet_path = amp_dir / f"micamp_{published_name}.wav"
            if not wet_path.is_file():
                raise GuitarTechsLayoutError(f"missing aligned amp recording: {wet_path}")

            paired_duration = min(wav_duration_seconds(dry_path), wav_duration_seconds(wet_path))
            segment_count = int(paired_duration // SEGMENT_SECONDS)
            for segment_index in range(segment_count):
                start_seconds = segment_index * SEGMENT_SECONDS
                end_seconds = start_seconds + SEGMENT_SECONDS
                dry_id = f"guitar-techs__{player_key.lower()}__{technique}__{segment_index:04d}"
                common = {
                    "dataset": "guitar-techs",
                    "dry_id": dry_id,
                    "dry_path": str(dry_path.resolve()),
                    "start_seconds": start_seconds,
                    "end_seconds": end_seconds,
                    "player_id": metadata.player_id,
                    "guitar_id": metadata.guitar_id,
                    "pickup_id": metadata.pickup_id,
                    "content_id": (f"guitar-techs__protocol__{technique}__{segment_index:04d}"),
                    "technique_id": technique,
                    "split": metadata.split,
                }
                records.extend(
                    (
                        ManifestRecord(
                            sample_id=f"{dry_id}__di",
                            wet_path=str(dry_path.resolve()),
                            tone_id="di",
                            **common,
                        ),
                        ManifestRecord(
                            sample_id=f"{dry_id}__micamp",
                            wet_path=str(wet_path.resolve()),
                            tone_id=metadata.amp_tone_id,
                            **common,
                        ),
                    )
                )

    if not records:
        raise GuitarTechsLayoutError(f"no supported player archives found under {root}")
    return records


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory containing P1_techniques, etc.")
    parser.add_argument("output", type=Path, help="output CSV manifest")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    records = discover_records(args.root)
    validate_manifest(records, check_paths=True)
    write_manifest(args.output, records)
    coverage = summarize(records)
    print(f"wrote {args.output} with {coverage}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
