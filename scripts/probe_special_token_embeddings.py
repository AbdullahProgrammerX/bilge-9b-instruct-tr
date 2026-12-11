"""Check whether Bilge-9B-base's special tokens were actually trained.

Reads only the needed embedding rows from the safetensors shards with HTTP
range requests, so the ~18 GB weights are not downloaded.

An untrained token keeps a small, near-init norm, the same as the reserved
tokens. A trained token has a norm comparable to ordinary vocabulary tokens.

Usage:  python scripts/probe_special_token_embeddings.py
(requires accepted license + `hf auth login`)
"""

import struct

import numpy as np
import requests
from huggingface_hub import get_safetensors_metadata, get_token, hf_hub_url
from transformers import AutoTokenizer

REPO_ID = "BILGEM-AI/Bilge-9B-base"
SPECIAL_IDS = list(range(0, 9)) + [100, 255]           # 0-7 named, 8+ reserved
REFERENCE_IDS = [1000, 5000, 50000, 120000]            # ordinary vocabulary


def read_rows(meta, tensor_name, ids, headers):
    fname = meta.weight_map[tensor_name]
    info = meta.files_metadata[fname].tensors[tensor_name]
    assert info.dtype == "BF16", info.dtype
    url = hf_hub_url(REPO_ID, fname)
    header_len = struct.unpack("<Q", requests.get(url, headers={**headers, "Range": "bytes=0-7"}).content)[0]
    base = 8 + header_len + info.data_offsets[0]
    row_bytes = info.shape[1] * 2
    rows = {}
    for i in ids:
        start = base + i * row_bytes
        raw = requests.get(url, headers={**headers, "Range": f"bytes={start}-{start + row_bytes - 1}"}).content
        rows[i] = (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
    return info.shape, rows


def main() -> None:
    tok = AutoTokenizer.from_pretrained(REPO_ID)
    meta = get_safetensors_metadata(REPO_ID)
    headers = {"Authorization": f"Bearer {get_token()}"}
    ids = SPECIAL_IDS + REFERENCE_IDS
    for name in ["model.embed_tokens.weight", "lm_head.weight"]:
        if name not in meta.weight_map:
            print(f"{name}: not present (tied embeddings)")
            continue
        shape, rows = read_rows(meta, name, ids, headers)
        print(f"\n{name} {shape}")
        for i in ids:
            print(f"  id={i:<7} {tok.convert_ids_to_tokens(i)!s:<38} norm={np.linalg.norm(rows[i]):.3f}")


if __name__ == "__main__":
    main()
