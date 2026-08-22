# Pilot 010 — Deep Training, Seed Replication, and the Preregistered Content-Control Verdict

Date: 2026-08-22

## Why this pilot exists

Pilots 007–008 established that neither training-time linear projection nor a DANN adversary
removes source information from reference conditioning, and that the generator's output keeps
responding to which source produced the reference. Two objections remained. First, every
comparison so far ran on 30-epoch models that were still underfit, so condition rankings could
be optimization noise. Second — and decisively — a reference-conditioned generator is
*supposed* to react to its reference, so a non-zero swap effect is not by itself evidence that
source information does anything special.

Pilot 010 answers both: 100-epoch training with seed replicates, and an on-manifold content
control whose interpretation was frozen in [`docs/PREREGISTRATION.md`](../docs/PREREGISTRATION.md)
before any of its numbers existed.

## Design

Identical to Pilot 006/007 except for training length and seeds: 215 fit contents, 69 held-out
test contents, 16 queries, 3 tones, 2 reference rotations, 96 swap units, 100 requested epochs,
patience 15, `n_channels=16` (95,776 parameters).

Each swap unit renders one query DI under one tone and compares four outputs against the raw
source-A output:

| Comparison | What changes | On manifold? | Distance |
|---|---|---|---|
| Source swap | source A → B, content and tone fixed | yes | 8.825 |
| **Content control** | reference content changes, source and tone fixed | **yes** | 6.218 |
| Random control | isotropic direction scaled to the source-swap distance | no | 8.825 |

The two real perturbations are not distance-matched by construction, so the preregistered
decision statistic normalizes by embedding motion:

**R = (E_s / D_s) / (E_c / D_c)**

## Completion filter

`PREREGISTRATION.md` counts a run only if training passed epoch 30 before early stop. Applying
that rule mechanically:

| Condition | Seed | Best epoch | Best val loss | Epochs | Counted |
|---|---|---:|---:|---:|---|
| raw | 20260819 | 99 | 0.2076 | 100 | yes (primary) |
| raw | 11 | 55 | 0.6599 | 70 | yes |
| raw | 22 | 12 | 1.0260 | 27 | **no — stalled** |
| source_projected | 20260819 | 50 | 0.3396 | 65 | yes |
| source_projected | 11 | 3 | 1.3075 | 18 | **no — stalled** |
| tone_centroid | 20260819 | 57 | 0.1626 | 72 | yes |

Note that `best_validation_loss` is `esr + 0.5 * pre_esr`, not plain ESR; it is not comparable
to published amp-modeling ESR figures. Splitting the two terms in the logs is outstanding work.

## Result 1 — Verdict B: the source direction is behaviorally unremarkable

| R, core metric | raw seed 20260819 (primary) | raw seed 11 |
|---|---:|---:|
| Log-spectral RMSE | **1.018** | 1.086 |
| Onset-envelope RMSE | **1.030** | 1.289 |
| RMS-envelope RMSE | **1.025** | 1.460 |
| Dynamic-range error | **1.055** | 1.428 |

Rule B is `0.67 < R < 1.5` on at least 3 of 4 metrics. Both counted raw seeds satisfy it on
**4 of 4**. The verdict is **B**, and the primary checkpoint lands within 6% of exactly 1.0.

Per unit of embedding motion, swapping the reference *source* changes the output by the same
amount as swapping the reference *content* — a variation any user produces routinely and which
nobody would call leakage. **The behavioral-leakage framing is retired.** Gate C is recorded as
a negative result under the stop rule already present in `PROTOCOL.md`.

## Result 2 — why the control was necessary

Without distance normalization the same data reads:

| Uncontrolled ratio E_s / E_c (primary) | |
|---|---:|
| Log-spectral RMSE | 1.445 |
| Onset-envelope RMSE | 1.461 |
| RMS-envelope RMSE | 1.455 |
| Dynamic-range error | 1.498 |

A source swap moves the output about 45% more than a content swap — which, reported alone,
looks like a source-specific behavioral effect. It is not: the source swap also moves the
embedding 42% further (8.825 vs 6.218). The apparent effect is explained by distance, not
direction.

Absolute discrepancies with cluster-bootstrap 95% CIs (primary checkpoint):

| Metric | Source swap | Content control | Random control |
|---|---|---|---|
| Log-spectral RMSE | 0.302 [0.250, 0.355] | 0.209 [0.162, 0.262] | 0.413 [0.317, 0.523] |
| Onset-envelope RMSE | 0.103 [0.090, 0.119] | 0.071 [0.060, 0.082] | 0.130 [0.111, 0.149] |
| RMS-envelope RMSE (dB) | 2.101 [1.752, 2.480] | 1.444 [1.173, 1.722] | 3.527 [2.895, 4.229] |
| Dynamic-range error (dB) | 2.267 [1.842, 2.673] | 1.514 [1.210, 1.810] | 3.503 [2.729, 4.319] |

Every interval excludes zero, so the generator is genuinely reference-sensitive. That is
conditioning working as designed, not leakage.

**This is the pilot's transferable methodological result:** a reference-swap experiment without
an on-manifold, distance-normalized control will mistake ordinary conditioning sensitivity for
attribute-specific leakage. We know because running it both ways here changes the conclusion.

## Result 3 — the random control is off-manifold

Swap-to-random ratios on the primary checkpoint are 0.730 / 0.795 / 0.596 / 0.647: an isotropic
direction of *identical magnitude* moves the output substantially more than a real source swap.
As preregistered, this is read only as a statement about generator robustness under unrealistic
conditioning, never about source specificity. It also demonstrates why the matched-random
control alone could not have settled the question, and why the on-manifold control was added.

## Result 4 — the contested fidelity claim, resolved as far as the data allows

Pilot 007 reported training-time projection as costless (30-epoch raw 0.625 vs projected 0.582).
At 100 epochs the ordering reverses: raw 0.2076 vs projected 0.3396, **63.6% worse**, with the
projected model's training loss also higher — so this is a fitting deficit, not regularization.

The preregistered rule declares a real fidelity cost if projection is worse by more than 10%
relative in the majority of completed seed pairs. Exactly **one** pair is currently complete
(seed 20260819), and it triggers the rule. The rule is therefore satisfied, but on n=1 pair.
**P007's "costless" claim is withdrawn; the replacement cost claim is provisional** until
projected seeds 11 and 22 complete.

One observation, not yet a finding: both stalled projected runs (P009 seed 11 at 9 epochs,
P010 seed 11 at 18 epochs with best epoch 3) failed to optimize, while two of three raw runs
trained past epoch 55. If projection destabilizes optimization, that would corroborate the cost
claim from a second direction — but raw seed 22 also stalled, so the sample cannot support the
pattern yet.

Target-error means on the primary checkpoint, for reference:

| Deployed condition | Log-spectral | Onset | RMS (dB) | Dyn. range (dB) |
|---|---:|---:|---:|---:|
| raw | 0.679 | 0.213 | 2.066 | 2.272 |
| source_projected | 0.754 | 0.249 | 3.485 | 3.332 |
| tone_centroid | 0.659 | 0.203 | 1.953 | 2.286 |

## Result 5 — what verdict B does not touch

The representation-level results are probe measurements on embeddings and are independent of
every behavioral rule above. They replicate unchanged at deep training:

| Deployed conditioning | Linear probe | MLP probe |
|---|---:|---:|
| Raw | 82.6% | 95.4% |
| Linearly projected (trained-in) | 42.5% (chance) | **94.2%** |
| Tone centroid | 50.0% | 50.0% |
| FiLM internal layer (raw model) | 50.7% | **92.5%** |

Source information is decodable from a *published* encoder's tone embeddings, and standard
removal methods delete only the linear view of it. The validated vibrato null also stands
(swap-induced vibrato-extent difference 0.549 cents against a 5–25 cent discrimination
threshold, with instruments proven to recover injected 50-cent vibrato).

## Conclusion

The three results now compose a single message. Source information in reference conditioning is
**decodable** (95.4% under an MLP probe on a published encoder), **not removable** by the
field's standard methods (94.2% survives linear projection; 90.6% survives a DANN adversary),
and yet **behaviorally unremarkable** (R ≈ 1.02 against an on-manifold control). The alarm about
representation leakage may be misdirected at both ends: the verification method is inadequate,
and the assumed downstream harm does not appear in this setting.

## Standing limitations

- Two fully collinear source combinations (player, guitar, pickup position, and session are
  confounded); nothing here may be attributed to a performer.
- One 95,776-parameter FiLM-GCN trained on public components — not the ISMIR 2024 or EG-VAE
  system. Verdict B is a statement about this generator, not about deployed products.
- Two counted raw seeds and one counted pair per off-diagonal condition; the sweep is
  incomplete and the fidelity claim in particular awaits replication.
- `best_validation_loss` is a composite of ESR and pre-emphasized ESR and must not be compared
  to published ESR figures until the terms are logged separately.
- The `gate_c_decision` field still reports `reference_sensitivity_observed`, which reflects
  only the swap CIs excluding zero. It predates the content control and does not encode the
  adjudicated verdict; read this report, not that field.
