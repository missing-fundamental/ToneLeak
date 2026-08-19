# ToneLeak

> **ToneLeak: Does Guitar Tone Transfer Steal Your Touch?**
>
> Counterfactual Auditing and Control of Performance Leakage in Guitar Tone Models

ToneLeak tests whether a guitar-tone model changes only the requested production tone, or
also changes performance attributes that should remain attributable to the source player:
bends, vibrato, articulation, pick attack, and dynamics.

The project does **not** assume that tone and touch are acoustically independent. Instead, it
uses the output of a real or deterministic effect applied to the exact same DI performance as
counterfactual ground truth. A learned model is penalized only when it changes performance
cues beyond the changes produced by that target effect itself.

## Pilot results

We matched 340 Guitar-TECHS contents across two source combinations, rendered 680 DI excerpts
through the same clean, crunch, and high-gain OpenAmp models, and audited 2,040 published
64-dimensional Fx embeddings.

| Grouped linear probe | Chance BA | Raw embedding | L2-normalized |
|---|---:|---:|---:|
| Intended tone | 33.3% | **99.3%** | **99.8%** |
| Source combination | 50.0% | **87.3%** | **91.2%** |
| Playing technique | 25.0% | **68.4%** | **68.5%** |

Within a fixed tone, source-combination balanced accuracy remains 100.0% for clean, 95.3% for
crunch, and 94.3% for high gain. This establishes that the public representation is highly
tone-informative but not source-invariant. Guitar-TECHS confounds player, guitar, pickup, and
session, so this is **not** evidence of pure performer leakage.

We then built a frozen public OpenAmp-Ref bridge and ran a held-out causal reference swap:
40 balanced query DIs, three fixed intended tones, and paired P1/P2 references from different
matched contents. A robustness audit selects bridge regularization inside the training set and
uses four non-self reference-content rotations, for 480 swaps over 120 query-tone clusters.
Changing only the reference source changes the output despite an identical query and tone
target.

| Raw-reference swap discrepancy | Mean | Bootstrap 95% CI |
|---|---:|---:|
| Log-spectral RMSE | **0.521** | [0.459, 0.589] |
| Onset-envelope RMSE | **0.178** | [0.161, 0.195] |
| RMS-envelope RMSE | **3.83 dB** | [3.28, 4.39] |
| Dynamic-range error | **3.90 dB** | [3.34, 4.50] |

Projecting five source-predictive dimensions reduced held-out source BA from 82.6% to 47.3%
and reduced swap RMS error by 13.6%, but increased same-DI target errors by 53--78% on the
spectral, onset, and RMS measures. It is therefore **not** a successful mitigation. A
tone-centroid control removed reference sensitivity and improved target fidelity, but it is a
closed-set oracle for these three known tones, not a zero-shot solution.

- [Read the updated pilot preprint](output/pdf/ToneLeak-preprint.pdf)
- [Read Pilot 005: robustness audit](reports/PILOT-005.md)
- [Inspect Pilot 005 machine-readable results](results/pilot-005.json)
- [Read Pilot 004: causal reference swap](reports/PILOT-004.md)
- [Inspect Pilot 004 machine-readable results](results/pilot-004.json)
- [Read Pilot 003: representation audit](reports/PILOT-003.md)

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
