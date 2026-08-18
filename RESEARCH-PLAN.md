# Research Plan

## Scope

The initial project is a representation audit and benchmark. A full tone-transfer model, real-time plug-in, and interactive user study are later extensions, not first-stage requirements.

## Hypotheses

- **H1 — Tone utility:** A learned tone embedding predicts amplifier/effect identity substantially above chance.
- **H2 — Representation leakage:** Existing tone embeddings also encode playing technique, source guitar/pickup, performer, or musical content.
- **H3 — Reduced leakage:** Factor-aware contrastive training reduces nuisance-factor probe accuracy without materially reducing amplifier/effect accuracy.
- **H4 — Generalization:** Reduced leakage improves retrieval or tone matching on held-out performers, guitars, and amplifiers.

## Four-week pilot

### Week 1 — Data pipeline

- Record a short dry DI test file.
- Load, visualize, segment, normalize, and export audio.
- Obtain a small public-data subset.
- Define `data/metadata.csv` columns and validate file paths.

### Week 2 — Tone baseline

- Compute log-mel features.
- Train a small CNN encoder with an amplifier/effect classification head.
- Split data by dry source recording to prevent paired dry/wet leakage.
- Save the encoder checkpoint and baseline metrics.

### Week 3 — Leakage probes

- Freeze the tone encoder.
- Train linear probes for amplifier, technique, guitar/pickup, performer, and note/content labels.
- Visualize embeddings colored separately by each factor.
- Repeat evaluation with held-out performer and held-out guitar splits when labels permit.

### Week 4 — Decision gate

Continue to factor-aware model development if:

1. amplifier/effect prediction is reliable; and
2. at least one nuisance factor is predicted materially above its chance or majority baseline.

If amplifier prediction is weak, improve the encoder or dataset before interpreting leakage. If nuisance probes remain at chance, document the negative result and reconsider whether technique preservation rather than embedding leakage is the stronger research question.

## Minimum result table

| Representation | Amp/effect | Technique | Guitar/pickup | Performer | Notes/content |
|---|---:|---:|---:|---:|---:|
| Log-mel baseline | TBD | TBD | TBD | TBD | TBD |
| Baseline tone encoder | TBD | TBD | TBD | TBD | TBD |
| Factor-aware encoder | TBD | TBD | TBD | TBD | TBD |

Desired behavior: high amp/effect accuracy and low nuisance-factor accuracy, reported alongside chance and majority baselines.

## Later extensions

- Performance-preserving reference tone transfer.
- Independent control of notes, performance, and tone.
- Listening study with guitarists.
- Interactive web demonstration.
- Real-time inference or plug-in deployment.
