# ToneLeak

Working title:

> **ToneLeak: Do Neural Guitar Tone Embeddings Encode the Amp—or the Player?**

This project studies whether neural guitar-tone representations isolate amplifier/effect tone, or unintentionally encode musical content, playing technique, guitar/pickup, and performer identity.

## Research question

Can a tone embedding remain useful for amplifier identification and tone transfer while being invariant to:

- notes and rhythm;
- playing techniques such as bends, vibrato, palm mute, and picking style;
- guitar and pickup configuration;
- performer identity?

## First milestone

Build a reproducible leakage benchmark before training a tone-transfer generator:

1. Prepare dry/wet guitar pairs and a metadata table.
2. Train a small tone encoder to classify amplifier/effect identity.
3. Freeze the encoder.
4. Train linear probes for technique, guitar/pickup, performer, and note content.
5. Evaluate on held-out performers, guitars, and amplifiers.

The first decision gate is documented in [RESEARCH-PLAN.md](RESEARCH-PLAN.md).

## Project structure

```text
toneleak/
├── README.md
├── RESEARCH-PLAN.md
├── pyproject.toml
├── configs/       Experiment configurations
├── data/          Metadata and download instructions only
├── notebooks/     Exploration and sanity checks
├── outputs/       Generated models, figures, and audio (ignored by Git)
├── paper/         Proposal and manuscript drafts
├── reports/       Experiment reports
├── src/           Reusable Python code
└── tests/         Automated tests
```

Large audio datasets must not be committed here. Store them in a shared directory outside the repository, such as `/Users/jesse/Documents/Research/Datasets/`, and refer to them through configuration files or environment variables.

## First notebook

Create `notebooks/01_audio_sanity_check.ipynb` and verify that it can:

1. load a dry guitar DI recording;
2. plot its waveform and log-mel spectrogram;
3. split it into fixed-length segments;
4. normalize and save a segment to `outputs/`.
