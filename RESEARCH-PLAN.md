# Research Plan

## Scope

The first result is a counterfactual audit, not a new large generative model. We first test
existing tone encoders and tone-transfer/effect models with paired ground truth. Model
training begins only after the benchmark demonstrates a reproducible failure.

## Operational definitions

- **Content:** notes, chord voicing, and nominal rhythm represented by `content_id`.
- **Performance/touch:** the realized timing, bend and vibrato trajectories, articulation,
  pick transient, and dynamics represented by an exact DI performance (`dry_id`).
- **Source:** player, guitar, and pickup.
- **Production tone:** the amp, cabinet, effect chain, and fixed settings represented by
  `tone_id`.

Tone and touch interact physically. The target is therefore not waveform invariance. For a
DI performance \(x\), target processor \(H_t\), and learned output \(G(x,t)\), preservation is
measured as the *excess* deviation of \(G(x,t)\) from the paired reference \(H_t(x)\).

## Hypotheses

- **H1 — Tone utility:** A tone representation predicts `tone_id` above chance on held-out
  performances and source instruments.
- **H2 — Leakage:** The same representation predicts player, guitar, technique, or content
  above properly grouped baselines.
- **H3 — Behavioral consequence:** Leakage predicts excess changes in bend, vibrato,
  articulation, attack, or dynamics in tone-transfer outputs.
- **H4 — Mitigation:** Leakage-subspace intervention lowers leakage and excess performance change while retaining
  target-tone match.
- **H5 — Perception:** Guitarists prefer outputs with lower measured excess performance change
  when tone match is controlled.

## Decision gates

### Gate A — Dataset validity

- No `dry_id` crosses train, validation, and test splits.
- Each evaluated `dry_id` has at least two `tone_id` renderings.
- Touch contrasts use the same `content_id` and `tone_id` but different exact performances.
- Test players and guitars are absent from training for the strict generalization condition.

### Gate B — Representation result

Continue to downstream transfer experiments if the representation has useful tone signal and
at least one nuisance factor is reproducibly decodable above chance/majority controls.

**Status (2026-08-19): passed for the public OpenAmp Fx encoder.** Tone utility is 99.3%
balanced accuracy, while source-combination decodability remains 87.3% overall and 94.3–100%
within fixed tones. The interpretation remains limited by player/guitar/pickup confounding.

### Gate C — Behavioral result

Continue to mitigation experiments if leakage is associated with output errors beyond the paired target
render. If representation leakage is present but has no behavioral consequence, report that
negative result rather than claiming harm.

**Status (2026-08-19): reference sensitivity observed in both model families.** Matched-source
reference swaps change held-out outputs in the frozen-amp bridge (Pilots 004–005) and in an
end-to-end trained, directly reference-conditioned FiLM-GCN (Pilot 006), with cluster-bootstrap
intervals excluding zero on the four stable metrics. Pilot 007 retrained the FiLM-GCN under
each mitigation and sharpened the picture: the linear source-subspace projection is costless
when trained in (it even slightly improves fidelity) but leaves the swap effect statistically
unchanged, so the behavioral leakage travels through nonlinearly encoded reference information;
full tone-centroid invariance eliminates the effect with the best fidelity, but only because
this task's tone set is closed. Pilot 008 measured the mechanism directly — an MLP probe still
decodes the source at 94.2% from linearly-cleaned embeddings — and showed a DANN adversary at
the FiLM layer fails the same way (online accuracy at chance, post-hoc probe 90.6%). The
remaining H4 question is a mitigation that cuts MLP-decodable source information while
preserving open-set tone generalization. All of this is subject to the underfit-model and
single-seed caveats; a deeper-training, multi-seed sweep is in progress.

**Update (2026-08-21).** Three corrections sharpen the claims. First, the validated metrics
show the swap effect does not reach the pitch domain: vibrato/bend/contour differences are
0.5–2.2 cents, an order of magnitude below perception, while ~2 dB dynamics and ~0.30
log-spectral differences survive — H2's "touch harm" framing is retired in favor of a
detection-guaranteed pitch null plus dynamics-limited effects. Second, the two sources are
fully collinear with guitar and pickup position (Ibanez/bridge vs EVH/neck), so decodability
cannot be attributed to performers; all claims are framed as removability of source
information. Third, audits now include a matched-norm random-perturbation control so swap
sensitivity can be separated from generic condition sensitivity; deep-trained results
(ESR 0.218) reproduce the dissociation.

## Twelve-week path

1. **Weeks 1–2:** obtain a small factorial subset; validate metadata and paired renders.
2. **Weeks 3–4:** evaluate log-mel and one published tone encoder with grouped probes.
3. **Weeks 5–6:** implement bend, vibrato, attack, dynamics, and technique metrics.
4. **Weeks 7–8:** evaluate one deterministic effect model and one reference-guided model.
5. **Weeks 9–10:** train low-rank projection, adversarial, and contrastive mitigation variants.
6. **Weeks 11–12:** run a small guitarist study and publish an audio A/B report.

## Minimum publishable result

| Component | Minimum evidence |
|---|---|
| Factorial data | Same DI across tones; matched content across performances |
| Leakage | Grouped linear and nonlinear probes with chance/majority controls |
| Downstream harm | At least two touch metrics plus paired audio examples |
| Generalization | Held-out player or guitar and held-out tone |
| Mitigation | Pareto comparison against the unmodified representation |
| Perception | Guitarist ratings for tone match and touch preservation separately |
