# Data

Keep only metadata, manifests, split definitions, and download instructions here. Store large
audio outside this repository.

Store the dataset outside this repository, for example:

```text
/path/to/datasets/Guitar-TECHS/
```

## Dataset priority

1. **GOAT** — primary candidate: multiple players/guitars, DI, tablature, techniques, and amp
   augmentation. Access may require a request.
2. **Guitar-TECHS** — useful external test: diverse players/hardware with DI and amplified
   recordings.
3. **ToneTwist AFx** — paired dry/wet effect-modeling data with source/content diversity.
4. **EGFxSet** — useful effect baseline, but its single-player design cannot establish player
   invariance.
5. A small **Les Paul held-out set** — external-domain validation, not the main training data.

Useful sources:

- GOAT: https://zenodo.org/records/17706552/latest
- Guitar-TECHS: https://arxiv.org/abs/2501.03720
- ToneTwist AFx paper/data pointers: https://doi.org/10.3389/frsip.2025.1580395
- EGFxSet: https://zenodo.org/records/7044411

## Manifest schema

```csv
sample_id,dataset,dry_id,dry_path,wet_path,start_seconds,end_seconds,player_id,guitar_id,pickup_id,content_id,technique_id,tone_id,split
```

- `dry_id`: exact DI performance; all its renders must stay in one split.
- `start_seconds`, `end_seconds`: aligned interval used from both the DI and wet files.
- `content_id`: score-equivalent phrase shared across different performances.
- `technique_id`: one label or a semicolon-separated label set.
- `tone_id`: amp/cab/effect chain plus fixed settings.

Run:

```bash
PYTHONPATH=src python -m toneleak.manifest validate data/manifest.example.csv
```

After downloading and extracting Guitar-TECHS player technique archives, generate a manifest:

```bash
PYTHONPATH=src python -m toneleak.datasets.guitar_techs \
  /path/to/datasets/Guitar-TECHS/extracted \
  data/guitar-techs.local.csv
```
