from __future__ import annotations

import tempfile
import unittest
import wave
from pathlib import Path

from toneleak.datasets.guitar_techs import discover_records
from toneleak.manifest import summarize, validate_manifest


class GuitarTechsAdapterTests(unittest.TestCase):
    @staticmethod
    def _write_wav(path: Path, seconds: int = 8) -> None:
        with wave.open(str(path), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(8_000)
            handle.writeframes(b"\x00\x00" * 8_000 * seconds)

    def test_discovers_di_and_amp_counterfactual(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            for player in ("P1", "P2"):
                direct = root / f"{player}_techniques" / "audio" / "directinput"
                amp = root / f"{player}_techniques" / "audio" / "micamp"
                direct.mkdir(parents=True)
                amp.mkdir(parents=True)
                self._write_wav(direct / "directinput_Vibrato.wav")
                self._write_wav(amp / "micamp_Vibrato.wav")

            records = discover_records(root)
            validate_manifest(records, check_paths=True)
            summary = summarize(records)
            self.assertEqual(summary["records"], 8)
            self.assertEqual(summary["tone_counterfactual_pairs"], 4)
            self.assertEqual(summary["touch_contrast_pairs"], 2)


if __name__ == "__main__":
    unittest.main()
