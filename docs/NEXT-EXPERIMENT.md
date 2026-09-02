# Next Decisive Experiment

> Status (2026-08-19): the OpenAmp-Ref fallback below has now been implemented as Pilot 004.
> It found reference-sensitive output, but the source-subspace projection damaged target
> fidelity. Pilot 005 reproduced the stable output effects across four reference rotations
> after training-only hyperparameter selection. See
> [`reports/PILOT-004.md`](../reports/PILOT-004.md) and
> [`reports/PILOT-005.md`](../reports/PILOT-005.md). Pilot 006 then replaced the frozen-amp
> bridge with an end-to-end trained, directly reference-conditioned PyNeuralFx FiLM-GCN and
> reproduced both findings — non-zero reference-swap effects and a failing source-subspace
> projection — on held-out contents; see [`reports/PILOT-006.md`](../reports/PILOT-006.md).
> Pilot 007 retrained that FiLM-GCN under each mitigation: training-time projection restores
> full fidelity yet leaves the swap effect intact (linear decodability and behavioral leakage
> dissociate), while closed-set tone-centroid invariance removes the effect with the best
> fidelity; see [`reports/PILOT-007.md`](../reports/PILOT-007.md). Pilot 008 measured the
> mechanism (MLP probes read ~94% source from linearly-cleaned embeddings) and showed a DANN
> adversary fails the same way; see [`reports/PILOT-008.md`](../reports/PILOT-008.md).
> The project has been repositioned around this dissociation result; the touch metrics were
> rebuilt with synthetic ground-truth validation, and a deeper-training multi-seed sweep is
> running to retire the underfit and single-seed caveats.
> The preferred published-model replication and perceptual validation remain future work.

## Why Pilot 003 is not the paper yet

Pilot 003 establishes useful tone information and unintended source information in a public
Fx representation. It does not show that the nuisance signal changes a generated performance.
The next result must connect representation leakage to an output consequence under a direct
intervention.

## Experiment: reference swap with fixed input and fixed intended tone

For each target device `t`, choose two references that were produced by the same device but
come from different matched source combinations:

```text
y_A = G(x_query, E(reference_from_source_A, tone_t))
y_B = G(x_query, E(reference_from_source_B, tone_t))
```

The query DI `x_query`, nominal tone `t`, notes, and model are identical. Only the reference
source changes. If `y_A` and `y_B` differ systematically in bend, vibrato, transient, or
dynamics measures, reference-source information has a downstream behavioral consequence.

Compare both outputs with the deterministic target render `H_t(x_query)`. The primary score is
excess touch error relative to `H_t(x_query)`, not distance from the dry input.

## Model paths

### Preferred: authors' ISMIR 2024 model

The project page and GitHub search expose audio examples but no generator, encoder checkpoint,
or source code as of 2026-08-19. Contact the authors for research-only access to the Positive
Grid encoder and FiLM-GCN. This is the cleanest direct extension of the paper's unverified
style/content-disentanglement assumption.

### Reproducible fallback: OpenAmp-Ref

Build a small public reference-conditioning bridge without retraining the audio generator:

1. extract the public 64-D Fx embedding from references rendered by many OpenAmp devices;
2. learn a training-source-only map from Fx embeddings to the universal amp's continuous
   conditioning space;
3. freeze the encoder, bridge, and universal amp;
4. run reference swaps on held-out contents and source combinations;
5. compare raw, tone-centroid, and source-adversarial bridge variants.

This fallback must be labeled a controlled experimental model, not a reproduction of the
ISMIR 2024 system.

## Confound-breaking data

Guitar-TECHS cannot distinguish performer from guitar/pickup. Use it for the source-combination
result, then add one of:

- GOAT, if paired audio access is granted, with explicit player/guitar factors;
- a small local Les Paul dataset with the same guitar/pickup and deliberately varied touch;
- a collaborator dataset crossing multiple players with a shared guitar and re-amping chain.

The local set needs only DI: the same public software processors generate all target tones.

## Stop/go rule

Proceed to mitigation only if reference swaps produce a repeatable excess-touch effect while
tone match remains comparable. If the embedding is decodable but reference swaps do not harm
the output, report the negative result and do not claim that the model “steals touch.”
