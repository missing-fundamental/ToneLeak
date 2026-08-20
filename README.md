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
same-DI counterfactual renders, a matched-norm random-perturbation control, pre-registered
decision gates, and machine-readable claim boundaries.

## Central finding: linear decodability and behavioral leakage dissociate

In an end-to-end FiLM-GCN trained on public components (Pilots 006–007), removing every
linearly source-predictive direction from the conditioning embedding **at training time**:

- drops a held-out linear source probe from 82.6% to 42.5% balanced accuracy (chance);
- and leaves the behavioral reference-swap effect statistically unchanged
  (log-spectral 0.352 → 0.346; onset 0.119 → 0.111; every 95% CI excludes zero).

**Fidelity cost is currently contested.** At 30 epochs (both models underfit) the projected
model looked slightly *better*; the deep-trained single-seed runs reverse this hard
(validation ESR 0.208 raw vs 0.340 projected, with worse training loss — the deleted
directions appear to carry fitting capacity, plausibly because pickup/guitar timbre in the
reference *is* part of tone). Seed replicates are running; do not cite either direction yet.

The mechanism is measurable: an MLP probe still decodes the source at **94.2%** from the very
same linearly-cleaned embeddings (95.4% raw). Linear projection erases the linear *view* of
the source information, not the information itself, and the generator keeps using what
remains. An online DANN-style adversary at the FiLM layer fails the same way (Pilot 008): it
drives its own training accuracy to chance while a freshly fit post-hoc probe still reads
90.6%.

Two further results calibrate the claim. Inference-time projection applied to a raw-trained
model *does* look catastrophic (+40–80% fidelity loss, Pilots 004–005) — that failure is a
train/test mismatch artifact, which Pilot 007 corrects. And a tone-centroid condition removes
the swap effect entirely with the best fidelity of all — but only because this task's tone set
is closed; it is not a zero-shot mitigation.

| Held-out audit (96 swap units) | Raw | Linearly projected (trained-in) | Tone centroid |
|---|---:|---:|---:|
| Linear source probe | 82.6% | 42.5% | 50.0% |
| MLP source probe | 95.4% | **94.2%** | 50.0% |
| Swap onset-envelope RMSE | 0.119 | 0.111 | 0.0 |
| Target log-spectral RMSE (30-epoch runs; fidelity ordering contested, see note above) | 0.908 | 0.845 | 0.723 |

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
dynamic-range differences — though the matched random-perturbation control shows even these
are *smaller* than a generic same-distance condition perturbation (ratios 0.60–0.79), so
they must be read as condition sensitivity, not source-specific reading, pending the
on-manifold content-swap control. A detection-guaranteed null on vibrato — the gesture this
project was named after — is itself a finding, and it retires the "steals your vibrato"
framing.

## Standing limitations (read before citing)

- **Sources are recording setups with a fully collinear pickup position.** In this
  Guitar-TECHS subset, player-01 always plays an Ibanez PF300 on the bridge pickup and
  player-02 an EVH Wolfgang on the neck pickup; player, guitar, pickup position, and session
  are perfectly confounded, and pickup position alone is a large legitimate timbre factor.
  The decodable "source" signal may therefore be mostly instrument timbre, which is why every
  claim is framed as removability of the information, never attribution to a performer.
- **Swap sensitivity is not yet harm.** A reference-conditioned model is *supposed* to react
  to its reference. What is shown is that the reaction carries source information a linear
  probe cannot see, and that in this closed-set task the model does not need it.
- **Audited models remain modest.** The deep-trained raw model reaches validation ESR 0.218
  (down from 0.625), with the dissociation result unchanged — but its best epoch was 99/100,
  so training was capped rather than converged, and production amp models reach 0.01–0.05.
  The multi-seed deep sweep is still in progress; single-condition comparisons at matched
  convergence are not yet available.
- **Touch metrics were rebuilt** with synthetic ground-truth validation (per-segment pYIN,
  band-limited vibrato extent, zero-padded sub-Hz rate estimation, low-pass bend depth).
  Pitch and vibrato numbers from Pilots 004–007 predate this validation and are deprecated;
  the bend metric's real-data resolution is bounded by the ~4.3-cent pYIN noise floor, and
  the dataset contains no bent notes. Inference-time intervention percentages inside
  raw-model audit JSONs are train/test-mismatch artifacts and are labeled as such in the
  files — do not quote them as mitigation results.

- [Read the pilot preprint](output/pdf/ToneLeak-preprint.pdf) (predates the repositioning)
- [Pilot 007: training-time mitigation](reports/PILOT-007.md)
- [Pilot 006: directly conditioned FiLM-GCN](reports/PILOT-006.md)
- [Pilot 005: robustness audit](reports/PILOT-005.md) ·
  [Pilot 004: causal reference swap](reports/PILOT-004.md) ·
  [Pilot 003: representation audit](reports/PILOT-003.md)

## Research question

Given source performance \(x\), target tone \(t\), reference rendering \(H_t(x)\), and model
output \(G(x,t)\):

1. Do tone representations encode source player, guitar, technique, or musical content?
2. Does representation leakage predict excess performance change in \(G(x,t)\) relative to
   \(H_t(x)\)?
3. Can a lightweight factor-aware adapter reduce leakage without reducing tone match?

## Contributions under investigation

- a paired, factorial benchmark separating exact performance, musical content, source
  instrument/player, and production tone;
- touch-specific output metrics for bend trajectory, vibrato, onset/attack, dynamics, and
  technique consistency;
- an analysis connecting representation leakage to audible downstream errors;
- a leakage-subspace intervention evaluated on a tone-match/touch-preservation Pareto frontier;
- a guitarist-facing A/B study and interactive demonstration.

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
