# ToneLeak

> **ToneLeak: Why Linear Disentanglement Fails in Reference-Conditioned Guitar Tone Models**
>
> A counterfactual auditing methodology for source leakage in reference conditioning

ToneLeak audits whether the source information carried by a conditioning reference can be
*removed* by standard disentanglement methods while the query performance and intended tone
are held fixed — and shows, with measured mechanisms, why linear projection and adversarial
training both fail to remove it. The claim is deliberately about **removability**, not about
what the information means or whom it belongs to (see the collinearity limitation below).
The audit methodology is the contribution: paired reference swaps against deterministic
same-DI counterfactual renders, an on-manifold content-swap control, a matched-norm
random-perturbation control, pre-registered decision gates, and machine-readable claim
boundaries.

## Central finding: linear projection removes only the linear view

In an end-to-end FiLM-GCN trained on public components, removing every linearly
source-predictive direction from the conditioning embedding **at training time** drops a
held-out linear source probe from 82.6% to 42.5% balanced accuracy — chance — while an MLP
probe still decodes the source at **94.2%** from the very same cleaned embeddings (95.4%
raw). The projection erases the linear *view* of the information, not the information. The
same pattern appears inside the generator: its FiLM conditioning layer reads 50.7% under a
linear probe and **92.5%** under an MLP probe.

An online DANN-style adversary at the FiLM layer fails the same way (Pilot 008): it drives its
own training accuracy to chance while a freshly fit post-hoc probe still reads 90.6%, and it
pays the worst fidelity of any variant.

**Training-time projection carries a fidelity cost.** Pilot 007's "costless" reading came from
30-epoch models that were both underfit. At 100 epochs the ordering reverses decisively (0.208
raw vs 0.340 projected on the composite validation loss, with training loss also worse — a
fitting deficit, not regularization), plausibly because pickup and guitar timbre in a reference
recording *is* part of its tone, so the deleted directions carry fitting capacity. The
preregistered 10%-relative rule is satisfied, but on a single completed seed pair: treat the
cost as **provisional** (Pilot 010).

Inference-time projection applied to a raw-trained model looks catastrophic (+40–80% fidelity
loss, Pilots 004–005), but that is a train/test mismatch artifact corrected by Pilot 007. A
tone-centroid condition removes reference sensitivity entirely with the best fidelity of all —
only because this task's tone set is closed; it is not a zero-shot mitigation.

| Held-out audit, deep training (96 swap units) | Raw | Linearly projected (trained-in) | Tone centroid |
|---|---:|---:|---:|
| Linear source probe | 82.6% | 42.5% | 50.0% |
| MLP source probe | 95.4% | **94.2%** | 50.0% |
| Target log-spectral RMSE | 0.679 | 0.754 | 0.659 |
| Composite validation loss | 0.208 | 0.340 | 0.163 |

## Behavioral null: the source direction is not special

Whether that unremovable information *does* anything was adjudicated by a rule frozen in
[`docs/PREREGISTRATION.md`](docs/PREREGISTRATION.md) before any of its numbers existed. Pilot
010 compares the source swap against an **on-manifold content control** — same source, same
tone, different reference content, a variation any user produces routinely — normalizing by how
far each perturbation moves the embedding: **R = (E_s / D_s) / (E_c / D_c)**, with rule B
(generic reference sensitivity) at 0.67 < R < 1.5 on at least 3 of 4 core metrics.

| R, core metric | raw seed 20260819 (primary) | raw seed 11 |
|---|---:|---:|
| Log-spectral RMSE | **1.018** | 1.086 |
| Onset-envelope RMSE | **1.030** | 1.289 |
| RMS-envelope RMSE | **1.025** | 1.460 |
| Dynamic-range error | **1.055** | 1.428 |

Both counted seeds satisfy rule B on 4 of 4 metrics, and the primary checkpoint lands within 6%
of exactly 1.0. **Per unit of embedding motion, swapping the reference source does nothing that
swapping the reference content does not also do.** The behavioral-leakage framing is therefore
retired and Gate C is recorded as a negative result under the `PROTOCOL.md` stop rule.

The control was necessary to reach that conclusion. Without distance normalization the same
data reads 1.45–1.50, which alone looks like a 45% source-specific effect; it is not, because
the source swap also moves the embedding 42% further (8.825 vs 6.218). **A reference-swap
experiment without an on-manifold, distance-normalized control will mistake ordinary
conditioning sensitivity for attribute-specific leakage.**

## Supporting result: the representation is tone-useful but source-decodable

340 matched Guitar-TECHS contents across two source combinations, rendered through identical
clean/crunch/high-gain OpenAmp models, give 2,040 published 64-D Fx embeddings (Pilot 003):

| Grouped linear probe | Chance BA | Raw embedding | L2-normalized |
|---|---:|---:|---:|
| Intended tone | 33.3% | **99.3%** | **99.8%** |
| Source combination | 50.0% | **87.3%** | **91.2%** |
| Playing technique | 25.0% | **68.4%** | **68.5%** |

## Validated pitch-domain null: the effect lives in dynamics and spectrum, not touch gestures

With the rebuilt, synthetically validated metrics, the deep-trained model's measurable
pitch-domain swap effects are an order of magnitude below musical pitch-discrimination
thresholds (5–25 cents): vibrato-extent difference 0.55 cents and pitch-contour difference
0.56 cents, across 482 vibrato excerpts, measured by an instrument proven to recover
50-cent vibrato. **No bend claim is made**: the dataset contains zero bent notes, so the
~2.2-cent bend-depth swap number and the ~4.3-cent DI-vs-target bend "error" are both pYIN
tracking-noise-floor measurements, not bend-preservation evidence. What survives the swap
is spectral and dynamic: ~0.30 log-spectral RMSE, ~2.1 dB RMS-envelope and ~2.3 dB
dynamic-range differences. Those survivors are **generic condition sensitivity, not
source-specific reading**: the on-manifold content control settles this above (R ≈ 1.02), and
a matched-norm random direction moves the output *more* than a real source swap does (ratios
0.60–0.79), which bounds how much the generator's reference response can mean. A
detection-guaranteed null on vibrato — the gesture this project was named after — is itself a
finding, and it retires the "steals your vibrato" framing.

## Standing limitations (read before citing)

- **Sources are recording setups with a fully collinear pickup position.** In this
  Guitar-TECHS subset, player-01 always plays an Ibanez PF300 on the bridge pickup and
  player-02 an EVH Wolfgang on the neck pickup; player, guitar, pickup position, and session
  are perfectly confounded, and pickup position alone is a large legitimate timbre factor.
  The decodable "source" signal may therefore be mostly instrument timbre, which is why every
  claim is framed as removability of the information, never attribution to a performer.
- **Swap sensitivity is not harm — this is now measured, not assumed.** A reference-conditioned
  model is *supposed* to react to its reference, and Pilot 010's preregistered verdict B shows
  the source direction is no more behaviorally potent than an ordinary content direction. What
  remains claimed is that the reaction carries source information a linear probe cannot see,
  and that in this closed-set task the model does not need it.
- **Audited models remain modest.** The deep-trained raw model reaches a composite validation
  loss of 0.208 (down from 0.625) with the dissociation result unchanged, but its best epoch was
  99/100, so training was capped rather than converged. That figure is
  `esr + 0.5 * pre_esr`, **not** plain ESR, and must not be compared to the 0.01–0.05 range
  reported for dedicated one-device amp models — which are a categorically easier task than
  reference-conditioned one-to-many rendering. Splitting the two loss terms in the logs is
  outstanding work. The deep sweep is incomplete: two raw seeds and one seed pair per
  off-diagonal condition are counted, and two runs (raw seed 22, projected seed 11) stalled
  before epoch 30 and are excluded under the preregistered completion rule.
- **Touch metrics were rebuilt** with synthetic ground-truth validation (per-segment pYIN,
  band-limited vibrato extent, zero-padded sub-Hz rate estimation, low-pass bend depth).
  Pitch and vibrato numbers from Pilots 004–007 predate this validation and are deprecated;
  the bend metric's real-data resolution is bounded by the ~4.3-cent pYIN noise floor, and
  the dataset contains no bent notes. Inference-time intervention percentages inside
  raw-model audit JSONs are train/test-mismatch artifacts and are labeled as such in the
  files — do not quote them as mitigation results.

- [Read the pilot preprint](output/pdf/ToneLeak-preprint.pdf) (predates the repositioning)
- [**Pilot 010: deep training, seed replicates, and the preregistered content-control verdict**](reports/PILOT-010.md)
- [Pilot 008: adversarial training and the nonlinear-residue mechanism](reports/PILOT-008.md)
- [Pilot 007: training-time mitigation](reports/PILOT-007.md)
- [Pilot 006: directly conditioned FiLM-GCN](reports/PILOT-006.md)
- [Pilot 005: robustness audit](reports/PILOT-005.md) ·
  [Pilot 004: causal reference swap](reports/PILOT-004.md) ·
  [Pilot 003: representation audit](reports/PILOT-003.md)

## Research questions and their current answers

Given source performance \(x\), target tone \(t\), reference rendering \(H_t(x)\), and model
output \(G(x,t)\):

1. **Do tone representations encode source instrument/player or musical content?**
   Yes — 82.6% linear and 95.4% MLP balanced accuracy for source combination on a published
   encoder's embeddings, against a 50% chance baseline.
2. **Can standard disentanglement methods remove it?**
   No. Training-time linear projection reaches chance under a linear probe while an MLP probe
   still reads 94.2%, and it costs fidelity; a DANN adversary is defeated online yet post-hoc
   probes read 90.6%. Only closed-set tone-centroid conditioning removes it, and that does not
   generalize to unseen tones.
3. **Does the un-removed information change the rendered performance?**
   Not in any source-specific way (Pilot 010, preregistered verdict B): per unit of embedding
   motion the source direction is indistinguishable from an ordinary content direction, and
   pitch-domain differences sit an order of magnitude below discrimination thresholds.

## Contributions

- a counterfactual audit protocol: paired same-DI renders, source swaps, an on-manifold
  content control, and a matched-norm random control, with decision rules preregistered before
  the numbers exist;
- evidence that linear-probe verification of disentanglement is inadequate in conditioned audio
  models, with the nonlinear residue measured rather than inferred;
- synthetically validated touch metrics (per-segment pYIN, band-limited vibrato extent and
  sub-Hz rate, low-pass bend depth) that recover injected 50-cent vibrato and 200-cent bends;
- two detection-guaranteed null results — pitch-domain preservation, and the absence of
  source-specific behavioral potency — reported rather than buried.

Still future work: a confound-breaking dataset, replication on a published reference-conditioned
system, and a guitarist-facing perceptual study.

The defensible novelty claim and closest prior work are recorded in
[`docs/NOVELTY-AUDIT.md`](docs/NOVELTY-AUDIT.md). The experiment contract is in
[`docs/PROTOCOL.md`](docs/PROTOCOL.md), and the next causal test is specified in
[`docs/NEXT-EXPERIMENT.md`](docs/NEXT-EXPERIMENT.md).

## Start here

Validate the example factorial manifest and inspect its counterfactual coverage:

```bash
PYTHONPATH=src python -m toneleak.manifest validate data/manifest.example.csv
```

Run the tests:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

Copy `data/manifest.example.csv`, replace the placeholder paths with local audio, and rerun
validation with file checks:

```bash
PYTHONPATH=src python -m toneleak.manifest validate data/manifest.csv --check-paths
```

For the P1/P2 log-mel sanity baseline:

```bash
.venv/bin/python -m toneleak.features \
  data/guitar-techs.local.csv outputs/features/guitar-techs-p1-p2-logmel.npz
.venv/bin/python -m toneleak.baseline \
  outputs/features/guitar-techs-p1-p2-logmel.npz \
  outputs/reports/guitar-techs-p1-p2-baseline.json
```

The first public learned-representation experiment uses an external OpenAmp checkout. Pin it to
commit `b57993408a61d94bf9425ca0acf7af4b3c27f3eb` and fetch its Git LFS checkpoints, then run:

```bash
PYTHONPATH=src .venv/bin/python -m toneleak.openamp render \
  data/guitar-techs.local.csv \
  outputs/audio/openamp-p1-p2 \
  outputs/manifests/guitar-techs-p1-p2-openamp.csv \
  --openamp-root /path/to/OpenAmp \
  --device-id 10 --device-id 6 --device-id 55

PYTHONPATH=src .venv/bin/python -m toneleak.openamp encode \
  outputs/manifests/guitar-techs-p1-p2-openamp.csv \
  outputs/features/guitar-techs-p1-p2-openamp-fx.npz \
  --openamp-root /path/to/OpenAmp

PYTHONPATH=src .venv/bin/python -m toneleak.representation \
  outputs/features/guitar-techs-p1-p2-openamp-fx.npz \
  outputs/reports/guitar-techs-p1-p2-openamp-fx-audit.json

PYTHONPATH=src .venv/bin/python -m toneleak.causal \
  outputs/manifests/guitar-techs-p1-p2-matched-di.csv \
  outputs/manifests/guitar-techs-p1-p2-openamp.csv \
  outputs/features/guitar-techs-p1-p2-openamp-fx.npz \
  results/pilot-004.json \
  --openamp-root /path/to/OpenAmp

# Robustness audit: training-only alpha selection and four reference rotations
PYTHONPATH=src .venv/bin/python -m toneleak.causal \
  outputs/manifests/guitar-techs-p1-p2-matched-di.csv \
  outputs/manifests/guitar-techs-p1-p2-openamp.csv \
  outputs/features/guitar-techs-p1-p2-openamp-fx.npz \
  results/pilot-005.json \
  --openamp-root /path/to/OpenAmp \
  --reference-rotations 4 --select-alpha
```

## Project structure

```text
ToneLeak/
├── data/          Manifests and acquisition instructions; no large audio
├── docs/          Novelty audit and experiment protocol
├── notebooks/     Exploration only
├── output/pdf/    Reviewed pilot preprint
├── outputs/       Generated models, figures, and audio; ignored by Git
├── paper/         LaTeX source and bibliography
├── reports/       Experiment reports
├── results/       Small public machine-readable summaries
├── src/toneleak/  Reusable research code
└── tests/          Automated tests
```

Store audio outside the repository, for example in
`/path/to/datasets/`, and use paths in a local manifest.
