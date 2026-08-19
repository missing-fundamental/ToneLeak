# Pilot 002 — Guitar-TECHS P1/P2 Cross-Source Sanity Check

Date: 2026-08-19

## Purpose

Test whether the matched Guitar-TECHS subset supports a strict cross-source experiment before
auditing a learned tone representation. This pilot uses handcrafted log-mel summaries only.

## Factorial subset

- 340 score/protocol-matched four-second contents performed by both published players.
- 680 DI segments total, balanced across two source combinations.
- Four techniques: harmonic, palm mute, pinch harmonic, and vibrato.
- P1 is an Ibanez PF300 bridge pickup; P2 is an EVH Wolfgang neck pickup.
- Player, guitar, pickup, and recording session are therefore fully confounded.

## Results

| Probe | Chance BA | Balanced accuracy | Macro F1 |
|---|---:|---:|---:|
| Matched DI source combination | 50.0% | **99.7%** | **99.7%** |
| Matched DI technique, mixed sources | 25.0% | **81.9%** | **82.1%** |
| Technique: P1 train → P2 test | 25.0% | **43.8%** | **30.7%** |
| Technique: P2 train → P1 test | 25.0% | **45.0%** | **39.9%** |

Within each player, DI versus that player's published physical amp/microphone chain is also
readily separable: 91.6% balanced accuracy for P1 and 100.0% for P2.

## Interpretation

The near-perfect source result is a warning, not yet the ToneLeak finding. A generic spectrum
summary can distinguish the two player/guitar/pickup/session combinations even after content
and technique protocol are matched. Technique remains above its 25% chance level across
sources, but drops sharply from 81.9% in mixed-source grouped validation to roughly 44–45% in
strict cross-source transfer. This establishes substantial domain shift.

It would be invalid to label the 99.7% result “performer identity leakage,” because the public
data do not separate performer from instrument and pickup. The next experiment removes the
physical amp/microphone difference by sending both DI sources through the same three OpenAmp
models, then audits a published 64-dimensional Fx representation.

## Reproducible artifacts

- Features: `outputs/features/guitar-techs-p1-p2-logmel.npz`
- Machine-readable report: `outputs/reports/guitar-techs-p1-p2-baseline.json`

Both are generated locally and intentionally excluded from Git.
