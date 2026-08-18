# Data

Keep only metadata, manifests, split definitions, and download instructions in this directory.

Store large datasets outside this project, preferably at:

```text
/Users/jesse/Documents/Research/Datasets/
```

Suggested initial manifest fields:

```csv
sample_id,dry_path,wet_path,player,guitar,pickup,technique,amp
```

Every wet sample must retain the identifier of its originating dry recording so that related dry/wet versions cannot accidentally cross train, validation, and test boundaries.
