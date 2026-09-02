# Pilot 004 — Held-Out OpenAmp-Ref Causal Reference Swap

Date: 2026-08-19

## Question

When query DI, intended tone, and generator are fixed, does changing only the source of a
matched tone reference alter the generated performance? If so, can removing a linearly
source-predictive embedding subspace reduce the change without sacrificing target fidelity?

## Design

- The public 64-D OpenAmp Fx encoder and universal amp are frozen.
- A ridge bridge maps Fx embeddings to the universal amp's continuous 64-D condition.
- The bridge is trained on 271 contents and evaluated on 69 disjoint contents.
- Evaluation uses 40 balanced query DIs: five per source × four techniques.
- Each query is evaluated at clean, crunch, and high-gain targets: 120 query-tone units.
- Every unit uses a paired P1/P2 reference from the same different content, technique, and
  target processor. Only the reference source combination changes.
- The exact device-ID render of the same query DI is the target `H_t(x)`.
- A five-direction iterative linear projection is learned only on training contents.
- A per-tone training centroid is included as a closed-set invariance control.
- Means use query-tone units; raw-reference 95% intervals use 2,000 bootstrap resamples.

The explicit-condition generator adapter was checked against a saved device-ID target and was
sample-identical (`max_abs_error = 0`).

## Bridge checks

| Condition | Held-out source BA | Target-condition RMSE | Paired condition RMS |
|---|---:|---:|---:|
| Raw reference | 82.6% | 0.108 | 0.108 |
| Source-projected | 47.3% | 0.153 | 0.088 |
| Tone centroid | 50.0% | 0.055 | 0.000 |

The bridge predicts target conditions better than the overall-mean baseline (RMSE 0.205), and
the held-out raw conditions remain strongly source-decodable. The projection removes linear
source decodability but worsens target-condition recovery.

## Causal reference-swap result

| Output discrepancy, P1 vs P2 reference | Raw mean | Bootstrap 95% CI | Source-projected mean |
|---|---:|---:|---:|
| Log-spectral RMSE | **0.538** | [0.461, 0.627] | 0.529 (-1.5%) |
| Onset-envelope RMSE | **0.178** | [0.158, 0.199] | 0.189 (+6.5%) |
| RMS-envelope RMSE | **3.78 dB** | [3.17, 4.42] | 3.19 dB (-15.6%) |
| Dynamic-range error | **3.93 dB** | [3.21, 4.69] | 3.06 dB (-22.1%) |
| Vibrato-extent error | **56.3 cents** | [2.6, 149.7] | 33.9 cents (-39.7%) |

The raw-reference effect appears across every evaluated technique. It is tone-dependent:
high gain has the largest spectral swap discrepancy (1.022), while clean has the largest RMS
envelope discrepancy (5.01 dB).

## Target fidelity and mitigation decision

Removing five source-predictive dimensions is **not** a viable mitigation in this pilot. Even
though it reduces some P1/P2 swap differences, it increases error against the exact same-DI
target by 51.3% for log spectrum, 75.4% for onset envelope, and 82.3% for RMS envelope. It also
increases pitch-contour and onset swap error.

The tone-centroid control makes P1/P2 swaps identical by construction and improves target
errors over the raw bridge (35.9% spectral, 39.7% onset, and 24.0% RMS reductions). This shows
that reference-specific embedding variation is unnecessary—and harmful—in this closed
three-tone setting. It is not a zero-shot mitigation because it uses the known tone label and
training centroid.

## What this establishes

- The public learned representation can carry matched-reference variation through a frozen
  bridge into materially different outputs.
- The difference is caused by the reference swap under fixed query, nominal tone, generator,
  and reference protocol content.
- Removing decodable source information does not automatically preserve intended tone; the
  leakage-removal/tone-fidelity trade-off must be measured rather than assumed.

## What this does not establish

- P1/P2 still bind player, guitar, pickup, and session, and their nominally matched protocol
  segments are different performances. The result cannot isolate performer identity.
- OpenAmp-Ref is a controlled public fallback, not a reproduction of the proprietary ISMIR
  2024 reference-guided system.
- Objective discrepancy is not yet perceptual harm. A preregistered guitarist listening test
  remains necessary.
- The vibrato-extent interval is wide and the pitch estimator is distortion-sensitive; these
  metrics are exploratory until manual/event-level validation.

## Gate decision

**Gate C: reference-sensitive; follow-up required.** The next experiment should replace the
closed-set ridge bridge with a published end-to-end reference-conditioned model, cross player
and instrument factors, validate events, and run guitarist listening tests. The present
source-subspace projection should be reported as a negative mitigation result.
