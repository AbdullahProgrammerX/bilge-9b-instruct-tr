# Data

Raw, intermediate and processed data is **not committed** to git. The final dataset will be published on Hugging Face Datasets.

```
data/raw/        downloaded sources           (gitignored)
data/interim/    cleaned / translated         (gitignored)
data/processed/  final SFT-ready JSONL        (gitignored)
data/samples/    a few small example records  (committed)
```

Before adding a source, record it in [../docs/DATA_LICENSES.md](../docs/DATA_LICENSES.md).

## Rebuilding the SFT data

```bash
python scripts/download_raw.py                                   # ~870 MB into data/raw/
python scripts/build_sft_data.py --tokenizer BILGEM-AI/Bilge-9B-base
python scripts/build_sft_data.py --no-marul --out data/processed_no_marul   # Marul-free fallback
```

The output is `data/processed/{train,val}.jsonl` in the canonical record format described in
[../bilgetr/chat_format.py](../bilgetr/chat_format.py), plus `stats.json` with the drop count of
every cleaning step. A committed copy of the stats is kept in `docs/data_stats_v0.1.json`.
