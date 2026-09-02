from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from toneleak.manifest import ManifestRecord
from toneleak.reference_gcn import (
    SAMPLE_RATE,
    _build_adversary,
    _intervene_conditions,
    _loss,
    _reverse_gradient,
    _source_directions,
    _standardize,
    aligned_chunk,
)


def record(path: Path, *, start: float = 0.0, end: float = 1.0) -> ManifestRecord:
    return ManifestRecord(
        sample_id="sample",
        dataset="test",
        dry_id="dry",
        dry_path=str(path),
        wet_path=str(path),
        start_seconds=start,
        end_seconds=end,
        player_id="p1",
        guitar_id="g1",
        pickup_id="bridge",
        content_id="content",
        technique_id="vibrato",
        tone_id="di",
        split="train",
    )


class ReferenceGCNTests(unittest.TestCase):
    def test_aligned_chunk_adds_causal_left_context(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "audio.wav"
            audio = np.arange(20, dtype=np.float32) / 20
            sf.write(path, audio, SAMPLE_RATE, subtype="FLOAT")
            dry = record(path, end=len(audio) / SAMPLE_RATE)
            target = record(path, end=len(audio) / SAMPLE_RATE)
            inputs, targets = aligned_chunk(
                dry,
                target,
                output_start=0,
                output_samples=4,
                receptive_field=3,
            )
        self.assertTrue(np.allclose(inputs, [0.0, 0.0, 0.0, 0.05, 0.1, 0.15]))
        self.assertTrue(np.allclose(targets, [0.0, 0.05, 0.1, 0.15]))

    def test_standardization_fits_selected_rows_only(self) -> None:
        features = np.asarray([[0.0], [2.0], [1_000.0]], dtype=np.float32)
        standardized, mean, scale = _standardize(features, np.asarray([True, True, False]))
        self.assertTrue(np.allclose(mean, [1.0]))
        self.assertTrue(np.allclose(scale, [1.0]))
        self.assertTrue(np.allclose(standardized[:2, 0], [-1.0, 1.0]))

    def test_training_loss_is_zero_for_identical_audio(self) -> None:
        audio = torch.randn(3, 1, 128)
        self.assertEqual(float(_loss(audio, audio)), 0.0)

    def test_gradient_reversal_negates_and_scales_the_backward_pass(self) -> None:
        value = torch.ones(3, requires_grad=True)
        reversed_value = _reverse_gradient(value * 2.0, 0.5)
        self.assertTrue(torch.equal(reversed_value, value.detach() * 2.0))
        reversed_value.sum().backward()
        self.assertTrue(torch.allclose(value.grad, torch.full((3,), -1.0)))

    def test_adversary_maps_film_embedding_to_two_logits(self) -> None:
        adversary = _build_adversary(128)
        logits = adversary(torch.zeros(4, 128))
        self.assertEqual(tuple(logits.shape), (4, 2))

    def test_source_directions_are_orthonormal_and_projectable(self) -> None:
        rng = np.random.default_rng(0)
        features = rng.normal(size=(40, 6)).astype(np.float32)
        sources = np.asarray(["p1", "p2"] * 20)
        features[sources == "p2", 0] += 3.0
        fit = np.ones(40, dtype=bool)
        directions = _source_directions(features, sources, fit, dimensions=2)
        self.assertEqual(directions.shape, (2, 6))
        self.assertTrue(np.allclose(directions @ directions.T, np.eye(2), atol=1e-5))
        tones = np.asarray(["a"] * 40)
        projected = _intervene_conditions(
            features, tones, fit, directions, "source_projected"
        )
        self.assertTrue(np.allclose(projected @ directions.T, 0.0, atol=1e-4))

    def test_interventions_remove_direction_or_replace_with_tone_centroid(self) -> None:
        features = np.asarray([[1.0, 2.0], [3.0, 2.0], [5.0, 6.0]], dtype=np.float32)
        tones = np.asarray(["a", "a", "b"])
        fit = np.asarray([True, True, True])
        directions = np.asarray([[1.0, 0.0]], dtype=np.float32)
        projected = _intervene_conditions(
            features, tones, fit, directions, "source_projected"
        )
        centroid = _intervene_conditions(
            features, tones, fit, directions, "tone_centroid"
        )
        self.assertTrue(np.allclose(projected[:, 0], 0.0))
        self.assertTrue(np.allclose(centroid[:2], [[2.0, 2.0], [2.0, 2.0]]))


if __name__ == "__main__":
    unittest.main()
