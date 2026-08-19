# Pilot 005 — Reference-Rotation and Regularization Robustness

Date: 2026-08-19

## Why this audit exists

Pilot 004 used one deterministic reference-content pairing and a manually fixed ridge
regularization value (`alpha = 10`). A reviewer could reasonably argue that its downstream
effect was peculiar to that pairing or hyperparameter. Pilot 005 changes neither the research
hypothesis nor the held-out query set; it stress-tests those two analytical choices.

## Design

- The outer split remains 271 training and 69 held-out contents.
- Ridge alpha is selected only inside the outer training set with a second content-disjoint,
  technique-stratified split.
- Candidates are 0.1, 1, 10, 100, and 1,000; inner validation selects 100.
- The same 40 balanced queries and three tones produce 120 query-tone clusters.
- Each cluster is evaluated against four different non-self reference-content rotations,
  producing 480 paired P1/P2 reference swaps.
- Confidence intervals resample the 120 query-tone clusters, not the 480 dependent rows.
- The generator, Fx encoder, target renders, five-dimensional source intervention, and output
  metrics are otherwise identical to Pilot 004.

## Training-only alpha selection

| Ridge alpha | Inner-validation condition RMSE |
|---:|---:|
| 0.1 | 0.116076 |
| 1 | 0.116064 |
| 10 | 0.115992 |
| **100** | **0.115904** |
| 1,000 | 0.117303 |

The minimum is shallow: alpha 10 and 100 differ by less than 0.0001 RMSE. Selecting alpha 100
without reading outer-test outcomes therefore tests whether the Pilot 004 conclusion survives
a reasonable regularization change.

## Robustness result

| Raw P1/P2 reference-swap discrepancy | Pilot 004 | Pilot 005 | Cluster-bootstrap 95% CI |
|---|---:|---:|---:|
| Log-spectral RMSE | 0.538 | **0.521** | [0.459, 0.589] |
| Onset-envelope RMSE | 0.178 | **0.178** | [0.161, 0.195] |
| RMS-envelope RMSE | 3.78 dB | **3.83 dB** | [3.28, 4.39] |
| Dynamic-range error | 3.93 dB | **3.90 dB** | [3.34, 4.50] |

The four stable metrics reproduce closely despite changing both the bridge regularization and
reference-content pairing. High gain again has the largest spectral discrepancy (0.928), while
clean again has the largest RMS-envelope discrepancy (5.43 dB). All four techniques retain
non-zero spectral, onset, RMS, and dynamic-range effects.

## Intervention remains a negative result

The five-direction projection still reduces held-out source BA from 82.6% to 47.3%. Relative
to the raw bridge, it reduces reference-swap RMS error by 13.6% and dynamic-range error by
18.8%, but increases swap log-spectral error by 2.7% and onset error by 7.1%.

More importantly, projection increases error against the exact same-DI target:

| Exact-target error | Change after source projection |
|---|---:|
| Log-spectral RMSE | **+53.0%** |
| Onset-envelope RMSE | **+78.1%** |
| RMS-envelope RMSE | **+77.5%** |

The intervention therefore fails under multiple references and training-only alpha selection,
not just in the original single-pair pilot.

## Metric audit

Pitch-contour and vibrato-extent measurements are not stable enough for the central claim.
Their means and intervals vary sharply across reference rotations and tone, consistent with
octave/harmonic errors from `librosa.yin` under distortion. They remain in the machine-readable
result for transparency but are explicitly exploratory. The paper's robustness claim relies
only on log spectrum, onset envelope, RMS envelope, and dynamic range.

## Conclusion

Pilot 005 strengthens one narrow statement: in this controlled public bridge, matched-source
reference variation produces repeatable downstream spectral, onset, and dynamics changes that
are not an artifact of one reference pairing or the manually chosen ridge alpha. It does not
solve the player/guitar/pickup/session confound, validate audibility, or establish behavior in a
published end-to-end reference-conditioned model.
