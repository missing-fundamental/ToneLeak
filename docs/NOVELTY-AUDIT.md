# Novelty Audit

Search date: **2026-08-19**

## What can and cannot be claimed

No literature search can prove that no person has ever attempted an idea. It can establish a
defensible, time-stamped claim about indexed publications and publicly discoverable work.

Use this wording:

> To the best of our knowledge, prior work has not systematically connected nuisance-factor
> leakage in guitar-tone representations to touch-specific errors in tone-transfer outputs
> using paired counterfactual renders and guitarist perception.

Do not claim that ToneLeak is the first work on timbre/content disentanglement, guitar-effect
generalization, content preservation, or guitar-technique recognition.

## Search coverage

Sources searched included ISMIR/TISMIR, DAFx, NIME, ICASSP/TASLP, ACM/IEEE indexes, arXiv,
OpenAlex, DBLP, journal sites, paper reference lists, and general web search. Query families
included combinations of:

- `guitar tone transfer` + performance/touch/articulation/vibrato/bend/preservation;
- `guitar timbre transfer` + performer identity/playing technique/content leakage;
- `tone embedding` + guitar/effect/player/technique/disentanglement;
- `guitar amplifier modeling` + source/content/technique/generalization;
- `audio effect representation` + leakage/invariance/equivariance;
- `guitarist identification` + audio/timbre/playing style.

## Closest work matrix

| Work | What it already covers | Missing relative to ToneLeak |
|---|---|---|
| Wright et al., *Adversarial Guitar Amplifier Modelling With Unpaired Data* (ICASSP 2023) | Unpaired guitar-timbre transformation and listening tests | No tone-embedding leakage audit; no touch-specific paired-reference metrics |
| Hinrichs et al., *Blind Extraction of Guitar Effects* (EURASIP JASMP 2024) | Effect removal/copying; discusses applying the learned effect without changing characteristic guitar timbre and notes content errors in generative methods | Does not operationalize bends, vibrato, attack, dynamics, or performer touch; no representation-to-output leakage analysis |
| Yeh et al., *Towards Zero-Shot Amplifier Modeling* (ISMIR 2024) | Reference tone embeddings, one-to-many amp modeling, tone/content contrastive construction | Assumes rather than fully verifies the semantic boundary; no player/technique factorial audit or touch-specific downstream study |
| Wright et al., *Open-Amp* (ICASSP 2025) | Public universal amp checkpoint and contrastively trained Fx encoder over many crowd-sourced models | No factorial player/guitar/technique audit and no link from nuisance leakage to touch preservation |
| Comunità et al., *Differentiable Black-box and Gray-box Modeling* (Frontiers 2025) | ToneTwist AFx, unseen source/content evaluation, many effects and subjective tests | General model accuracy, not reference-embedding leakage or excess touch change against same-DI counterfactual ground truth |
| Loth et al., *GOAT* (ISMIR 2025) | Multiple electric guitars/players, DI, tablature, techniques, amp augmentation | Dataset paper; does not conduct the proposed audit |
| Ibáñez-Martínez et al., *Evaluating Disentangled Representations* (ICASSP 2026) | Probing informativeness, equivariance, invariance, and disentanglement in controllable music models | Generic music representations; no guitar-factorial protocol, same-DI target renders, touch metrics, or guitarist study |
| Yeh et al., *EG-VAE* (2026 preprint) | Joint electric-guitar tone transfer/removal; frame content and global tone VAE; objective and subjective evaluation | Does not report the proposed player/guitar/technique leakage-to-touch-harm chain |
| Caspe et al., *FM Tone Transfer with Envelope Learning* (Audio Mostly 2023) | Identifies articulation/transient preservation as a tone-transfer problem | FM synthesis rather than guitar; attributes loss to architecture rather than representation leakage |
| Yeh et al., *HyperRNN* (DAFx 2024) | Objective transient reconstruction for black-box audio effects | No reference-embedding nuisance audit or performer-touch attribution |
| Yeh et al., *Fx-Encoder++* (ISMIR 2025) | Public instrument-wise audio-effect representations from mixtures | No guitar-factorial source/technique audit or downstream touch analysis |
| Kim et al., *AdaTT* (2026 preprint) | Addresses expressive mismatch, including source vibrato, in instrument timbre transfer | Not a guitar-tone embedding leakage study; no same-DI effect ground truth |
| Wellington et al., *Quantifying Source Speaker Leakage* (BIOSIG 2024) | Direct source-leakage quantification template for voice conversion | Speech rather than musical-instrument tone transfer |
| Liu et al., *RelFx* (ISMIR 2026) | Relative effect representations without dry references | No touch-specific causal audit; a new representation target for ToneLeak |
| Yeh et al., *EGDB-PG / tone-informed transcription* (TASLP 2026 line) | Paired rendered-guitar infrastructure and tone-aware transcription | Studies tone variation harming transcription, not reference tone leakage harming performance |

## Adjacent work that narrows the claim

- TimbreTron, WaveTransfer, diffusion timbre transfer, and related systems already target
  pitch/rhythm/content preservation.
- TENT, EG-Solo, Guitar-TECHS, the multimodal guitar-technique dataset, and SpectroFusionNet
  already recognize or annotate guitar techniques.
- Performer identification and music stylometry already show that identity can be predicted
  from rhythm or performance features.
- Audio-effect and amp-modeling studies already use waveform, spectral, perceptual, and
  generalization evaluations.
- Clean2FX, GuitarFlow, and EG-IPT are additional recent adjacent guitar systems/datasets; they
  narrow broad guitar-AI claims but do not perform the proposed audit-to-harm chain.

## Defensible research gap

The unfilled intersection is:

1. a **reference-conditioned guitar tone representation**;
2. a **factorial design** distinguishing exact performance, score-level content, source, and
   production tone;
3. **same-DI target renders** that define what the requested effect legitimately changes;
4. **touch-specific excess-error metrics** rather than only waveform/timbre/content scores;
5. a test of whether **representation leakage predicts output harm**;
6. a mitigation and **two-axis guitarist study** separating tone match from touch preservation.

This gap remains valid even if an individual adjacent component has appeared elsewhere.

## Falsification watchlist

Before submission, rerun the query families and review citations/new versions of EG-VAE,
EGDB-PG/TASLP, RelFx, AdaTT, Fx-Encoder++, ToneTwist AFx, GOAT, and the ICASSP 2026
disentanglement evaluation. The claim must be revised if a new paper combines paired guitar
renders, touch-specific evaluation, and representation leakage.

## Primary links

- https://arxiv.org/abs/2211.00943
- https://doi.org/10.1186/s13636-024-00330-0
- https://arxiv.org/abs/2407.10646
- https://arxiv.org/abs/2411.14972
- https://doi.org/10.3389/frsip.2025.1580395
- https://arxiv.org/abs/2509.22655
- https://arxiv.org/abs/2602.10058
- https://arxiv.org/abs/2608.05513
- https://doi.org/10.1145/3616195.3616196
- https://arxiv.org/abs/2408.04829
- https://arxiv.org/abs/2507.02273
- https://arxiv.org/abs/2606.15813
- https://doi.org/10.1109/BIOSIG61931.2024.10786731
- https://arxiv.org/abs/2608.10573
- https://arxiv.org/abs/2607.08863
