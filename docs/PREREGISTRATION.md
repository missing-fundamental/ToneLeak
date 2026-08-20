# Preregistration — Pilot 010 Content-Control Interpretation

Written: 2026-08-21, while the Pilot 010 deep sweep is still running.

## Why this document exists

Three times in this project the interpretation of a result was decided after seeing the
numbers, and three times an artifact was mistaken for a finding (inference-time projection
"catastrophic" in P004–006; training-time projection "costless" in P007; every pre-rebuild
pitch number). This document fixes the interpretation of the decisive content-swap control
*before* any of its numbers exist, implementing the stop rule already present in
`PROTOCOL.md`: "If the embedding is decodable but reference swaps do not harm the output,
report the negative result and do not claim that the model steals touch."

## Disclosure of what has already been seen

At writing time the author of this document has seen: (a) the deep raw model's matched
random-perturbation ratios (0.60–0.79, i.e. swaps smaller than random); (b) deep raw vs
projected validation ESR at one seed (0.208 vs 0.340); (c) all 30-epoch results. **No
content-control number exists anywhere yet** — the raw audit was deleted for re-run and no
other audit has executed the content-control code path.

## Frozen statistics

For each audited checkpoint, over the four stable metrics (log-spectral RMSE,
onset-envelope RMSE, RMS-envelope RMSE, dynamic-range error):

- `E_s` = mean source-swap output discrepancy; `D_s` = mean source-swap embedding distance.
- `E_c` = mean content-swap output discrepancy; `D_c` = mean content-swap embedding distance.
- Decision statistic **R = (E_s / D_s) / (E_c / D_c)** — the
  `distance_normalized_swap_to_content_ratio` field in the audit JSON.

Primary checkpoint: deep raw, seed 20260819. Replication check: the same rule applied to
every completed deep seed; the conclusion is whatever holds for the majority of completed
raw-condition seeds. A run is "completed" only if training passed epoch 30 before early
stop; runs that stalled earlier (e.g. P009 raw-seed22 at 7 epochs) are excluded as failed
optimization and never enter any table.

## Decision rules (committed before data)

- **A — source-specific behavioral sensitivity.** R ≥ 1.5 on at least 3 of 4 core metrics.
  Interpretation: the source direction is behaviorally more potent than legitimate
  same-source reference variation. The behavioral claim stands and strengthens; README's
  central-finding section keeps its behavioral half.
- **B — generic reference sensitivity.** 0.67 < R < 1.5 on at least 3 of 4 metrics.
  Interpretation: swapping the source does nothing that swapping the reference content does
  not also do per unit of embedding motion. The "behavioral leakage" framing is **retired**;
  Gate C is recorded as a negative result per the PROTOCOL stop rule; the paper's claims
  reduce to the representation-level removability findings (P008 probes), which this
  outcome does not touch. README edits: the central-finding section drops the swap-effect
  bullets to a "behavioral null" subsection mirroring the pitch-null section; the title
  keeps its removability framing.
- **C — source direction unusually inert.** R ≤ 0.67 on at least 3 of 4 metrics. Same
  consequences as B, reported as an even stronger negative (the source direction is *less*
  potent than ordinary reference variation).
- **Split verdicts** (no rule reaches 3 of 4): report metric-by-metric with no headline
  behavioral claim; treat as B for README purposes.

The already-observed random-control ratios below 1 are interpreted, regardless of outcome,
only as "isotropic off-manifold perturbations move the output at least as much as real
swaps" — a statement about generator robustness, never about source specificity.

## Also frozen: the projected-fidelity question

Training-time projection is declared to have a real fidelity cost iff the projected model's
best validation ESR is worse than raw's by more than 10% relative in the majority of
completed deep seed pairs. Otherwise the P007-vs-P010 discrepancy is reported as
seed/convergence noise with no cost claim in either direction.

## What no outcome can change

The mechanism results are independent of every rule above and stand regardless: linear
projection leaves MLP decodability at 94.2% (conditions) and ~92% (FiLM layer); the DANN
adversary is defeated online yet post-hoc probes read 90.6%; the tone-centroid condition
zeroes both probes and all swap effects but only in a closed tone set. The validated
vibrato null (0.55 cents, threshold 5–25 cents) likewise stands.
