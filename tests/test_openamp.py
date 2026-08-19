from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch import nn

from toneleak.manifest import ManifestRecord
from toneleak.openamp import (
    SAMPLE_RATE,
    OpenAmpError,
    _load_segment,
    matched_di_records,
    process_with_condition,
)


def record(sample_id: str, player_id: str, content_id: str, tone_id: str = "di"):
    return ManifestRecord(
        sample_id=sample_id,
        dataset="test",
        dry_id=sample_id,
        dry_path="dry.wav",
        wet_path="wet.wav",
        start_seconds=0.0,
        end_seconds=1.0,
        player_id=player_id,
        guitar_id=f"guitar-{player_id}",
        pickup_id="bridge",
        content_id=content_id,
        technique_id="vibrato",
        tone_id=tone_id,
        split="test",
    )


class OpenAmpAdapterTests(unittest.TestCase):
    def test_matched_di_records_requires_every_source(self) -> None:
        records = [
            record("a1", "a", "shared"),
            record("b1", "b", "shared"),
            record("a2", "a", "only-a"),
            record("wet", "b", "shared", tone_id="amp"),
        ]
        self.assertEqual(
            [item.sample_id for item in matched_di_records(records)], ["a1", "b1"]
        )

    def test_load_segment_adds_pre_roll_at_file_start(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "audio.wav"
            sf.write(path, np.ones(SAMPLE_RATE, dtype=np.float32), SAMPLE_RATE)
            item = replace(record("a", "a", "content"), wet_path=str(path))
            audio, crop_samples = _load_segment(item, pre_roll_seconds=0.25)
        self.assertEqual(crop_samples, SAMPLE_RATE // 4)
        self.assertEqual(len(audio), SAMPLE_RATE + crop_samples)
        self.assertTrue(np.all(audio[:crop_samples] == 0.0))
        self.assertGreater(np.mean(audio[crop_samples:]), 0.99)

    def test_explicit_condition_validates_shapes(self) -> None:
        class DummyModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.first_conv = nn.Identity()
                self.blocks = nn.ModuleList()
                self.last_conv = nn.Identity()

        with self.assertRaisesRegex(OpenAmpError, "audio must have shape"):
            process_with_condition(DummyModel(), torch.zeros(1, 10), torch.zeros(1, 2))


if __name__ == "__main__":
    unittest.main()
