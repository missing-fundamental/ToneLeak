# Pilot 006 — Directly Reference-Conditioned FiLM-GCN

Date: 2026-08-19

## Why this pilot exists

Pilots 004 and 005 kept the audio generator frozen and injected the reference only through a
linear ridge bridge into a universal amp's condition space. A reviewer could argue that the
observed reference sensitivity is an artifact of that linear bridge rather than a property of
a generator trained end-to-end on reference conditioning. Pilot 006 removes the bridge: a
PyNeuralFx FiLM-GCN (95,776 parameters, causal, 1,023-sample receptive field) is trained from
scratch to map a dry query DI to the OpenAmp target render while FiLM layers consume the
standardized 64-D Fx embedding of a *different-content, same-tone* reference. The reference
therefore modulates every block of the generator during training, which is structurally closer
to the unverified ISMIR 2024 design than the frozen-amp bridge.

## Design

- Content-disjoint splits: 215 fit, 56 inner-validation, and 69 outer-test contents, with the
  same deterministic every-fifth-content rule as Pilots 004–005.
- Training pairs each (query DI, tone) target with a same-tone, same-technique reference from a
  different content; loss is batch-level ESR plus 0.5 × pre-emphasized ESR.
- 30 epochs on MPS; best checkpoint at epoch 29 with validation ESR 0.625.
- The audit uses 16 balanced held-out queries (two per source × technique), three tones, and
  two reference rotations: 96 paired P1/P2 swap units over 48 query-tone clusters.
- Confidence intervals resample the 48 query-tone clusters with 2,000 bootstrap draws.
- The five-direction source projection and per-tone centroid controls are learned only on fit
  contents, exactly as before.

## Model-quality gate

The audit is only meaningful if the trained model actually moves the dry input toward the
target render. The raw model passes the pre-registered rule (improve at least three of four
core metrics over the dry baseline):

| Error vs. exact same-DI target | Dry input | Raw FiLM-GCN | Improvement |
|---|---:|---:|---:|
| Log-spectral RMSE | 1.621 | **0.908** | 44.0% |
| Onset-envelope RMSE | 0.371 | **0.251** | 32.4% |
| RMS-envelope RMSE | 28.11 dB | **3.43 dB** | 87.8% |
| Dynamic-range error | 9.04 dB | **3.42 dB** | 62.2% |

ESR ≈ 0.6 is far from production amp-modeling quality; the gate certifies "clearly better than
doing nothing," not "a usable amp model."

## Causal reference-swap result

With query DI, intended tone, notes, and generator fixed, swapping only the P1/P2 source of the
matched reference changes the output:

| Output discrepancy, P1 vs P2 reference | Raw mean | Cluster-bootstrap 95% CI |
|---|---:|---:|
| Log-spectral RMSE | **0.352** | [0.277, 0.437] |
| Onset-envelope RMSE | **0.119** | [0.103, 0.134] |
| RMS-envelope RMSE | **3.19 dB** | [2.65, 3.80] |
| Dynamic-range error | **2.71 dB** | [2.20, 3.26] |

All four stable-metric intervals exclude zero, and a single-rotation smoke run reproduced the
same means to within a few percent, so the effect is not tied to one reference pairing. The
tone-centroid control produces *exactly* zero swap discrepancy, confirming that the measured
differences flow only through the reference conditioning path.

The direct FiLM-GCN effect is smaller than the frozen-bridge effect in Pilot 005 (log-spectral
0.352 vs 0.521; onset 0.119 vs 0.178; RMS 3.19 vs 3.83 dB; dynamic range 2.71 vs 3.90 dB) but
remains clearly non-zero. End-to-end training reduces, and does not remove, the downstream
consequence of reference-source information.

## Interventions again fail as mitigation

The five-direction projection still deletes linear source decodability on held-out contents
(balanced accuracy 82.6% → 42.5%; tone centroid 50.0%). It is still not a mitigation:

- Swap discrepancy moves in mixed directions: onset +17.7%, dynamic range +25.2%, RMS +7.6%,
  log-spectral −7.8%.
- Target fidelity degrades: log-spectral +10.2%, onset +3.4%, RMS +43.9%, dynamic range +40.9%.

The tone-centroid condition — full invariance by construction — also costs fidelity
(log-spectral +13.1%, RMS +40.2%). Per-reference information in the embedding therefore
contributes to this generator's accuracy, so naive invariance trades target match for
source-blindness, matching the Pareto failure seen in Pilots 004–005.

## Metric audit

Pitch-contour and vibrato-extent measures remain exploratory: the vibrato swap interval spans
[0.17, 4.41] cents and the training gate even shows a small vibrato regression (−8.2%),
consistent with `librosa.yin` instability under distortion. The central claim again uses only
log spectrum, onset envelope, RMS envelope, and dynamic range.

## Conclusion

In a public, end-to-end trained, directly reference-conditioned FiLM-GCN, matched-source
reference swaps produce repeatable spectral, onset, and dynamics changes on held-out contents,
and the linear source-subspace projection still fails as a mitigation. Gate C's
reference-sensitivity finding now holds for both a frozen-generator bridge and a trained
conditioned generator. This pilot does not reproduce the ISMIR 2024 or EG-VAE systems, does not
disentangle player from guitar/pickup/session, and does not establish audibility; those remain
the next experiments.
