# Pilot 001 — Guitar-TECHS P1 Pipeline Sanity Check

Date: 2026-08-19

## Purpose

Verify that the manifest, aligned-window loading, feature extraction, and grouped-probe
pipeline operate correctly before interpreting a learned tone representation.

## Data

- Guitar-TECHS Player 01 technique subset.
- 365 complete four-second DI intervals.
- Two render conditions per interval: DI and Orange CR-60 recorded with an SM57.
- Four fixed-grid technique protocols: harmonic, palm mute, pinch harmonic, and vibrato.
- Bendings are deliberately deferred to MIDI-event segmentation because their durations are
  performer-defined rather than fixed at four seconds.

## Representation and evaluation

- 256-dimensional summary: mean/std of 64-bin log-mel energy and its temporal delta.
- Five-fold `StratifiedGroupKFold` grouped by exact `dry_id`, so the DI and amp rendering of
  one performance never cross folds.
- Balanced logistic regression probe.

## Results

| Probe | Classes | Chance balanced accuracy | Mean balanced accuracy | Mean macro F1 |
|---|---:|---:|---:|---:|
| Render condition | 2 | 50.0% | **91.6%** | **91.6%** |
| Playing technique | 4 | 25.0% | **84.1%** | **85.0%** |

The generated machine-readable report is
`outputs/reports/guitar-techs-p1-baseline.json` and the cached features are
`outputs/features/guitar-techs-p1-logmel.npz`; both are intentionally ignored by Git.

## Interpretation boundary

This is **not** evidence of player leakage or a failure of a tone embedding:

- only one player/guitar is present;
- log-mel is a generic acoustic baseline, not a published tone encoder;
- DI versus a miked amplifier includes room/microphone differences;
- technique decodability from generic audio features is expected.

The result establishes only that the first pipeline is functioning and that the data contains
enough tone and technique signal to justify the P2 cross-source experiment.

## Next falsifiable experiment

1. Add Guitar-TECHS P2 and regenerate matched DI touch contrasts.
2. Render P1 and P2 DI through identical software amp models to remove the player/amp
   confound.
3. Replace log-mel with the published zero-shot guitar-tone encoder.
4. Test whether technique/source remains decodable when tone utility and target processor are
   controlled.
