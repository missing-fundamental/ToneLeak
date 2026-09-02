# Counterfactual Evaluation Protocol

## Unit of analysis

Each manifest row is one wet rendering of one exact DI performance under one production tone.
The exact DI waveform is identified by `dry_id`; a score-equivalent phrase shared by multiple
performances is identified by `content_id`.

## Required contrasts

### Tone counterfactual

Hold `dry_id` fixed and change `tone_id`. This controls player, guitar, pickup, content, and
the realized performance. It tests whether an embedding responds to production tone.

### Touch contrast

Hold `content_id` and `tone_id` fixed, but change `dry_id` and at least one source/performance
factor. It tests whether the tone representation responds to performer or technique despite a
fixed production tone and matched musical material.

## Split rules

1. Every rendering of the same `dry_id` must remain in one split.
2. Strict player generalization holds out all `player_id` values in the test set.
3. Strict guitar generalization holds out all `guitar_id` values in the test set.
4. Strict tone generalization holds out target processors/settings, not merely clips.
5. Report all three conditions separately; do not collapse them into a random clip split.

## Representation metrics

- tone retrieval/classification;
- grouped linear and nonlinear probes for player, guitar, pickup, technique, and content;
- within-factor/between-factor distances;
- invariance and equivariance under controlled transforms;
- confidence intervals over dry-performance groups, not individual segments.

The first public learned-representation audit uses OpenAmp at commit
`b57993408a61d94bf9425ca0acf7af4b3c27f3eb`. Both source DIs are rendered through device IDs
10 (clean), 6 (crunch), and 55 (high gain). A 250 ms pre-roll initializes the causal model and
is removed before saving each four-second counterfactual. The repository has no declared
software license as of the audit date, so it remains an external dependency rather than copied
source.

## Output metrics

For model output \(G(x,t)\), compare against the paired target render \(H_t(x)\):

- pitch-contour and bend-trajectory deviation;
- vibrato rate, extent, and onset deviation;
- transient/onset-envelope deviation;
- loudness-envelope and dynamic-range deviation;
- technique-label consistency;
- target-tone similarity;
- conventional waveform and multi-resolution spectral error as supporting metrics.

The primary quantity is excess touch error relative to the target render, not raw difference
from the dry input.

## Human evaluation

Ask separate questions:

1. How closely does the output match the requested target tone?
2. How well does it preserve the source performance/touch?

Do not combine these into one overall quality score. Include a hidden paired target render and
a deliberately degraded touch anchor.
