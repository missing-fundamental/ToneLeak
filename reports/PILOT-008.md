# Pilot 008 — Adversarial Training and the Nonlinear-Residue Mechanism

Date: 2026-08-19

## Why this pilot exists

Pilot 007 showed that training-time linear projection removes linear source decodability at no
fidelity cost while leaving the reference-swap effect intact. That left two questions: does a
*learned, nonlinear* invariance objective (a DANN-style adversary) do better, and can the
"nonlinear residue" explanation be measured directly rather than inferred from behavior?

## Part 1 — Measured mechanism: MLP probes on the same embeddings

Every checkpoint's deployed conditioning was probed twice on held-out contents: the original
linear probe and an MLP probe (one 32-unit hidden layer). The FiLM embedding — the generator's
own internal conditioning representation — was probed the same way.

| Model | Conditions: linear | Conditions: MLP | FiLM layer: linear | FiLM layer: MLP |
|---|---:|---:|---:|---:|
| Raw (P006) | 82.6% | **95.4%** | 51.2% | **93.2%** |
| Projected, trained-in (P007) | 42.5% | **94.2%** | 55.3% | **92.0%** |
| Tone centroid (P007) | 50.0% | 50.0% | 50.0% | 50.0% |

This is the paper's mechanism table. Linear projection moves the linear probe to chance while
an MLP probe on the *identical* vectors still reads 94.2% — the projection deleted one view of
the source information, not the information. The centroid rows confirm both probes behave
(exactly chance when the information is removed by construction).

## Part 2 — A DANN adversary at the FiLM layer fails the same way

A gradient-reversal adversary (two-layer MLP, weight 1.0) was attached to the shared 128-D
FiLM embedding during training, with architecture, data, and seed otherwise identical to
Pilot 006. The online adversary was driven to chance (validation accuracy 51–58% throughout;
54.2% at the end). But:

- a freshly fit post-hoc probe on the trained FiLM layer still reads **70.8% linear / 90.6%
  MLP** — the encoder defeated *that particular adversary*, not the decodability;
- the swap effect survives: log-spectral 0.240 [0.179, 0.309], onset 0.095 [0.079, 0.114],
  RMS 3.52 dB [2.91, 4.26], dynamic range 2.80 dB [2.34, 3.29] — all CIs exclude zero;
- fidelity is the worst of any trained variant (validation ESR 0.815, best epoch 16, early
  stop at 22; target log-spectral 1.14 vs 0.91 raw), so the adversary also paid a real
  optimization cost.

This is the classic adversarial-invariance failure mode (an equilibrium against one adversary
is not information removal), now demonstrated on the exact setup where linear projection also
fails.

## Interpretation and limits

Together with Pilot 007, the ledger for mitigation candidates on this task reads: linear
projection — costless but cuts nothing; single online adversary — costly and cuts nothing;
closed-set tone centroid — cuts everything but does not generalize to unseen tones. The open
problem is precise: remove MLP-decodable source information from a 64-D conditioning space
while preserving open-set tone transfer.

Caveats: the adversarial run used one weight (1.0) and one seed, converged worse than its
peers, and inherits every standing limitation (two confounded source combinations, underfit
generators pending the deeper-training sweep, swap sensitivity ≠ harm). Pitch/vibrato numbers
in the machine-readable output predate the rebuilt touch metrics and are deprecated.
