# Pilot 007 — Training-Time Mitigation of Reference Conditioning

Date: 2026-08-19

## Why this pilot exists

Pilots 004–006 applied the source-subspace projection and tone-centroid interventions at
inference time, to models (or bridges) that were trained on raw reference embeddings. Their
consistent "mitigation fails" result therefore has an obvious alternative explanation: the
fidelity loss could be train/test distribution mismatch rather than evidence that source
information is necessary. Pilot 007 closes that gap by retraining the Pilot 006 FiLM-GCN from
scratch under each mitigation, so every model is audited on the exact conditioning pipeline it
was trained with. Directions and centroids are learned only on fit contents and are stored in
the checkpoint; the audit reuses the stored transform rather than re-deriving it.

## Design

- Identical to Pilot 006 in every other respect: same architecture (95,776 parameters), data
  splits, loss, 30 epochs, seed, and the same 96-swap-unit / 48-cluster held-out audit.
- Three training conditions:
  - **raw** — the unchanged Pilot 006 checkpoint (best epoch 29, validation ESR 0.625);
  - **source-projected** — the five source-predictive directions are removed from every
    conditioning embedding before training (best epoch 29, validation ESR 0.582);
  - **tone-centroid** — every reference embedding is replaced by its fit-set tone centroid
    (best epoch 28, validation ESR 0.287).
- A first projected run crashed at epoch 28 on a transient filesystem error; audio loading now
  retries bounded times, and the rerun reproduced the interrupted run's losses exactly before
  completing. All reported numbers come from complete 30-epoch runs.

## Result 1 — Training-time projection restores fidelity

The projected model passes the quality gate and is slightly *better* than raw on all four core
metrics against the exact same-DI target:

| Error vs. target | Raw (P006) | Projected | Change | Centroid |
|---|---:|---:|---:|---:|
| Log-spectral RMSE | 0.908 | 0.845 | −6.9% | **0.723** |
| Onset-envelope RMSE | 0.251 | 0.244 | −2.7% | **0.228** |
| RMS-envelope RMSE | 3.43 dB | 3.25 dB | −5.5% | **2.78 dB** |
| Dynamic-range error | 3.42 dB | 3.38 dB | −1.4% | 3.92 dB |

This overturns the Pilot 004–006 fidelity objection: the 40–80% fidelity losses seen there were
an artifact of applying the intervention to a raw-trained model. When the model trains on
projected conditions, deleting the linearly source-predictive subspace costs nothing.

## Result 2 — Projection still does not remove the behavioral effect

The projected model's deployed conditioning is at chance for linear source decoding (balanced
accuracy 42.5% vs 82.6% raw), yet its reference-swap sensitivity is statistically unchanged:

| Swap discrepancy, P1 vs P2 reference | Raw (P006) | Projected | Cluster-bootstrap 95% CI |
|---|---:|---:|---:|
| Log-spectral RMSE | 0.352 | **0.346** | [0.276, 0.425] |
| Onset-envelope RMSE | 0.119 | **0.111** | [0.096, 0.126] |
| RMS-envelope RMSE | 3.19 dB | **3.20 dB** | [2.67, 3.73] |
| Dynamic-range error | 2.71 dB | **2.39 dB** | [1.97, 2.84] |

All four intervals exclude zero. Linear decodability and behavioral leakage are therefore
dissociable: the generator keeps reacting to which source produced the reference through
information a linear probe cannot see. "Remove the linearly decodable subspace" fails as a
mitigation not because it costs fidelity — it doesn't, when trained in — but because it does
not cut the channel.

## Result 3 — Full invariance is Pareto-dominant in this closed-set task

The centroid-trained model receives only one fixed vector per tone, so it is
reference-invariant by construction (swap discrepancy exactly 0, source probe at chance). It
passes the quality gate and posts the *best* fidelity on three of four core metrics (table
above), with only dynamic-range error worse (+14.5% vs raw). Within this task, per-reference
information contributes nothing the generator needs: the raw model's reference sensitivity is
gratuitous leakage, not useful signal.

The decisive caveat: with three tones, centroid conditioning collapses to three per-tone
models. It wins here precisely because the tone set is closed, and it cannot generalize to an
unseen reference tone — which is the actual selling point of reference-conditioned products.
The open-set version of this trade-off is untested.

## Metric audit

Pitch-contour and vibrato measures remain exploratory (the centroid model shows a −88.5%
vibrato "regression" against dry with a wide interval), consistent with the `librosa.yin`
instability documented in Pilots 005–006.

## Conclusion

Training-time evaluation splits the old "mitigation fails" result into two sharper claims.
First, the linear source-subspace projection is costless when trained in but leaves the
reference-swap effect intact, so the behavioral leakage travels through nonlinear or residual
per-reference information. Second, full tone-centroid invariance eliminates the effect and
improves fidelity in this closed-set setting, showing the leakage carries no task value here.
The open problems are now concrete: mitigations that cut nonlinear source information while
keeping open-set tone generalization (adversarial or contrastive training), and confound-
breaking data to separate player from guitar/pickup. This pilot still audits a controlled
public FiLM-GCN, not the ISMIR 2024 or EG-VAE systems, and establishes no population-level or
perceptual claims.
