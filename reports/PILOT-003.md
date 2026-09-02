# Pilot 003 — Public OpenAmp Fx-Encoder Factorial Audit

Date: 2026-08-19

## Question

Does a published guitar-effect representation retain source information even when musical
content and the applied software amp are controlled?

This pilot is motivated directly by the style/content boundary assumed in reference-guided
zero-shot amplifier modeling. It audits the public OpenAmp Fx encoder as a reproducible proxy;
the 512-dimensional Positive Grid encoder used by Yeh et al. (ISMIR 2024) is proprietary and
cannot yet be tested from its paper alone.

## Design

- 340 Guitar-TECHS contents performed by two published source combinations.
- 680 matched four-second DI recordings.
- Every DI is rendered through the exact same three OpenAmp conditions:
  - device 10: ElCoyote Trainwreck Clean;
  - device 6: ElCoyote Trainwreck Crunch;
  - device 55: SLO High Gain at gain 1.00.
- OpenAmp repository commit: `b57993408a61d94bf9425ca0acf7af4b3c27f3eb`.
- Universal amp checkpoint: `conf102-UniFx-GiddyDisco113-ep3.pt`.
- Public Fx encoder checkpoint: `FxEncoder-splendidbreeze23-ep45.pt`.
- A 250 ms pre-roll initializes the causal amp model and is discarded.
- Five-fold linear probes keep all variants of a `content_id` or `dry_id` in one fold.

The result contains 2,040 rendered clips and 64-dimensional Fx embeddings. All clips are
four-second float WAV at 44.1 kHz; this avoids clipping values above 0 dBFS.

## Results

| Probe | Chance BA | Raw embedding BA | L2-normalized BA |
|---|---:|---:|---:|
| Tone utility, grouped by exact performance | 33.3% | **99.3%** | **99.8%** |
| Source combination, all tones, grouped by content | 50.0% | **87.3%** | **91.2%** |
| Technique, all tones, grouped by content | 25.0% | **68.4%** | **68.5%** |
| Source within clean tone | 50.0% | **100.0%** | **99.9%** |
| Source within crunch tone | 50.0% | **95.3%** | **92.2%** |
| Source within high-gain tone | 50.0% | **94.3%** | **89.9%** |

Tone classification trained on P1 and tested on P2 obtains 89.5% BA with raw embeddings;
P2-to-P1 obtains 82.5%. With L2 normalization these become 85.9% and 96.9%, respectively.

As a control, applying the same Fx encoder directly to the 680 matched DI clips yields 100%
source-combination balanced accuracy in both raw and L2-normalized spaces. The amp rendering
therefore does not create all of the source information; the learned representation retains a
large amount that already exists in the input.

## What this establishes

The public encoder has excellent intended tone utility, but it is not source-invariant under
this factorial test. The source signal survives cosine-style L2 normalization, so the result is
not explained only by embedding magnitude. This satisfies the project's representation gate
and justifies testing downstream consequences.

## What this does not establish

- Guitar-TECHS binds player, guitar, pickup, and session, so this is source-combination
  leakage—not pure performer identity or “touch theft.”
- OpenAmp's Fx encoder is not the proprietary encoder used in the ISMIR 2024 zero-shot model.
- A decodable nuisance does not prove audible output harm.
- The present universal amp is device-ID conditioned; it does not feed the audited Fx embedding
  into its generator.

The next decisive experiment must intervene on a reference embedding in a reference-guided
generator and measure excess bend, vibrato, transient, and dynamics error against the exact
same-DI target render.

## Generated artifacts

- Rendered manifest: `outputs/manifests/guitar-techs-p1-p2-openamp.csv`
- Rendered audio: `outputs/audio/openamp-p1-p2/`
- Fx archive: `outputs/features/guitar-techs-p1-p2-openamp-fx.npz`
- Audit report: `outputs/reports/guitar-techs-p1-p2-openamp-fx-audit.json`
- DI control report: `outputs/reports/guitar-techs-p1-p2-di-openamp-fx-audit.json`

Generated data and model outputs are intentionally excluded from Git.
