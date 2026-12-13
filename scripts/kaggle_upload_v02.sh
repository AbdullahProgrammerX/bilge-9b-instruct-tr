#!/usr/bin/env bash
# Upload the approved v0.2 training data as a PRIVATE Kaggle dataset (frozen: the sessions check its SHA-256).
set -euo pipefail
TMP="outputs/kaggle_v02_data"
rm -rf "$TMP" && mkdir -p "$TMP/v02"
cp data/v02g_train/{train.jsonl,val.jsonl,lengths.json} "$TMP/v02/"
echo '{"title": "sezgi-v02-data", "id": "doganabdullah/sezgi-v02-data", "licenses": [{"name": "other"}]}' > "$TMP/dataset-metadata.json"
kaggle datasets create -p "$TMP" --dir-mode zip   # private by default
