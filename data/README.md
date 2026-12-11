# Data

Raw, intermediate and processed data is **not committed** to git. The final dataset will be published on Hugging Face Datasets.

```
data/raw/        downloaded sources           (gitignored)
data/interim/    cleaned / translated         (gitignored)
data/processed/  final SFT-ready JSONL        (gitignored)
data/samples/    a few small example records  (committed)
```

Before adding a source, record it in [../docs/DATA_LICENSES.md](../docs/DATA_LICENSES.md).
