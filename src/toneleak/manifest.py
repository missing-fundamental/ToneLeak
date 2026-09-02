"""Validate ToneLeak metadata and construct counterfactual evaluation pairs."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

REQUIRED_FIELDS = (
    "sample_id",
    "dataset",
    "dry_id",
    "dry_path",
    "wet_path",
    "start_seconds",
    "end_seconds",
    "player_id",
    "guitar_id",
    "pickup_id",
    "content_id",
    "technique_id",
    "tone_id",
    "split",
)


class ManifestError(ValueError):
    """Raised when a manifest violates the counterfactual experiment contract."""


@dataclass(frozen=True, slots=True)
class ManifestRecord:
    sample_id: str
    dataset: str
    dry_id: str
    dry_path: str
    wet_path: str
    start_seconds: float
    end_seconds: float
    player_id: str
    guitar_id: str
    pickup_id: str
    content_id: str
    technique_id: str
    tone_id: str
    split: str

    @classmethod
    def from_mapping(cls, row: Mapping[str, str], row_number: int) -> ManifestRecord:
        missing = [field for field in REQUIRED_FIELDS if field not in row]
        if missing:
            raise ManifestError(f"row {row_number}: missing columns: {', '.join(missing)}")

        raw_values = {field: (row[field] or "").strip() for field in REQUIRED_FIELDS}
        empty = [field for field, value in raw_values.items() if not value]
        if empty:
            raise ManifestError(f"row {row_number}: empty values: {', '.join(empty)}")
        try:
            start_seconds = float(raw_values.pop("start_seconds"))
            end_seconds = float(raw_values.pop("end_seconds"))
        except ValueError as error:
            raise ManifestError(f"row {row_number}: invalid time value") from error
        values: dict[str, str | float] = {
            **raw_values,
            "start_seconds": start_seconds,
            "end_seconds": end_seconds,
        }
        return cls(**values)


@dataclass(frozen=True, slots=True)
class CounterfactualPair:
    kind: str
    left_sample_id: str
    right_sample_id: str
    controlled: tuple[str, ...]
    changed: tuple[str, ...]


def load_manifest(path: Path) -> list[ManifestRecord]:
    """Load a CSV manifest and validate its row-level schema."""

    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ManifestError("manifest has no header")
        missing = [field for field in REQUIRED_FIELDS if field not in reader.fieldnames]
        if missing:
            raise ManifestError(f"missing columns: {', '.join(missing)}")
        records = [ManifestRecord.from_mapping(row, index) for index, row in enumerate(reader, 2)]

    if not records:
        raise ManifestError("manifest contains no records")
    return records


def write_manifest(path: Path, records: Sequence[ManifestRecord]) -> None:
    """Write records using the canonical field order."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=REQUIRED_FIELDS)
        writer.writeheader()
        for record in records:
            writer.writerow({field: getattr(record, field) for field in REQUIRED_FIELDS})


def validate_manifest(
    records: Sequence[ManifestRecord],
    *,
    root: Path | None = None,
    check_paths: bool = False,
) -> None:
    """Validate identities, grouped splits, paired-render consistency, and optional paths."""

    _require_unique(records, "sample_id")
    _require_unique_windows(records)

    for record in records:
        if record.start_seconds < 0:
            raise ManifestError(f"sample_id {record.sample_id!r} starts before zero")
        if record.end_seconds <= record.start_seconds:
            raise ManifestError(f"sample_id {record.sample_id!r} has a non-positive interval")

    stable_within_dry = (
        "dataset",
        "dry_path",
        "start_seconds",
        "end_seconds",
        "player_id",
        "guitar_id",
        "pickup_id",
        "content_id",
        "technique_id",
        "split",
    )
    by_dry = _group(records, "dry_id")
    for dry_id, group in by_dry.items():
        for field in stable_within_dry:
            values = {getattr(record, field) for record in group}
            if len(values) != 1:
                raise ManifestError(f"dry_id {dry_id!r} has inconsistent {field}: {sorted(values)}")
        tones = [record.tone_id for record in group]
        if len(tones) != len(set(tones)):
            raise ManifestError(f"dry_id {dry_id!r} repeats a tone_id")

    if check_paths:
        base = root or Path.cwd()
        missing_paths: set[str] = set()
        for record in records:
            for raw_path in (record.dry_path, record.wet_path):
                path = Path(raw_path)
                resolved = path if path.is_absolute() else base / path
                if not resolved.is_file():
                    missing_paths.add(str(resolved))
        if missing_paths:
            preview = ", ".join(sorted(missing_paths)[:5])
            suffix = "" if len(missing_paths) <= 5 else f" (+{len(missing_paths) - 5} more)"
            raise ManifestError(f"audio files not found: {preview}{suffix}")


def tone_counterfactual_pairs(
    records: Sequence[ManifestRecord],
) -> list[CounterfactualPair]:
    """Pair the exact same DI performance rendered with different production tones."""

    pairs: list[CounterfactualPair] = []
    for group in _group(records, "dry_id").values():
        for left, right in itertools.combinations(sorted(group, key=lambda item: item.tone_id), 2):
            if left.tone_id == right.tone_id:
                continue
            pairs.append(
                CounterfactualPair(
                    kind="tone",
                    left_sample_id=left.sample_id,
                    right_sample_id=right.sample_id,
                    controlled=(
                        "dry_id",
                        "player_id",
                        "guitar_id",
                        "pickup_id",
                        "content_id",
                        "technique_id",
                    ),
                    changed=("tone_id",),
                )
            )
    return pairs


def touch_contrast_pairs(records: Sequence[ManifestRecord]) -> list[CounterfactualPair]:
    """Pair matched content/tone with distinct performances or source factors."""

    groups: dict[tuple[str, str, str], list[ManifestRecord]] = defaultdict(list)
    for record in records:
        groups[(record.dataset, record.content_id, record.tone_id)].append(record)

    pairs: list[CounterfactualPair] = []
    factor_fields = ("dry_id", "player_id", "guitar_id", "pickup_id", "technique_id")
    for group in groups.values():
        for left, right in itertools.combinations(
            sorted(group, key=lambda item: item.sample_id), 2
        ):
            changed = tuple(
                field for field in factor_fields if getattr(left, field) != getattr(right, field)
            )
            if "dry_id" not in changed:
                continue
            pairs.append(
                CounterfactualPair(
                    kind="touch",
                    left_sample_id=left.sample_id,
                    right_sample_id=right.sample_id,
                    controlled=("dataset", "content_id", "tone_id"),
                    changed=changed,
                )
            )
    return pairs


def summarize(records: Sequence[ManifestRecord]) -> dict[str, object]:
    """Return dataset coverage and counterfactual-pair counts."""

    tone_pairs = tone_counterfactual_pairs(records)
    touch_pairs = touch_contrast_pairs(records)
    return {
        "records": len(records),
        "dry_performances": len({record.dry_id for record in records}),
        "tones": len({record.tone_id for record in records}),
        "players": len({record.player_id for record in records}),
        "guitars": len({record.guitar_id for record in records}),
        "contents": len({record.content_id for record in records}),
        "techniques": len(
            {label for record in records for label in record.technique_id.split(";") if label}
        ),
        "splits": sorted({record.split for record in records}),
        "tone_counterfactual_pairs": len(tone_pairs),
        "touch_contrast_pairs": len(touch_pairs),
    }


def _group(records: Iterable[ManifestRecord], field: str) -> dict[str, list[ManifestRecord]]:
    grouped: dict[str, list[ManifestRecord]] = defaultdict(list)
    for record in records:
        grouped[getattr(record, field)].append(record)
    return grouped


def _require_unique(records: Sequence[ManifestRecord], field: str) -> None:
    values = [getattr(record, field) for record in records]
    duplicates = sorted(value for value, count in Counter(values).items() if count > 1)
    if duplicates:
        raise ManifestError(f"duplicate {field}: {', '.join(duplicates)}")


def _require_unique_windows(records: Sequence[ManifestRecord]) -> None:
    windows = [(record.wet_path, record.start_seconds, record.end_seconds) for record in records]
    duplicates = [window for window, count in Counter(windows).items() if count > 1]
    if duplicates:
        preview = ", ".join(f"{path}[{start}:{end}]" for path, start, end in duplicates[:3])
        raise ManifestError(f"duplicate wet audio windows: {preview}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    validate = subparsers.add_parser("validate", help="validate a manifest and report coverage")
    validate.add_argument("manifest", type=Path)
    validate.add_argument(
        "--check-paths",
        action="store_true",
        help="require every dry_path and wet_path to exist",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "validate":
        try:
            records = load_manifest(args.manifest)
            validate_manifest(
                records,
                root=args.manifest.parent.parent,
                check_paths=args.check_paths,
            )
        except (OSError, ManifestError) as error:
            print(json.dumps({"valid": False, "error": str(error)}, indent=2))
            return 1
        print(json.dumps({"valid": True, **summarize(records)}, indent=2))
        return 0
    raise AssertionError(f"unexpected command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
