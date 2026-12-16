"""Upload Sezgi v0.3 to Hugging Face: merged bf16 weights + LoRA adapter in one repository, GGUF files in a second one.

Every file is checked against the sha256 recorded in log 039 before the upload, and the hashes Hugging Face stores
are compared again afterwards. New repositories are created private; making them public is a separate, manual step.
The token comes from the environment (HF_TOKEN) or a Kaggle secret of the same name and is never printed.

  python scripts/upload_hf.py --merged DIR --gguf DIR --adapter DIR --user abdullahdogan [--dry-run]
  python scripts/upload_hf.py --cards-only --user abdullahdogan   # only the three cards, into the existing repositories
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "Sezgi-Bilge-9B-Instruct-TR"
BASE = "BILGEM-AI/Bilge-9B-base"
BANNER = "assets/banner.png"  # relative to docs/; drawn by scripts/make_banner.py, served from the same path in both repositories
MERGED = {  # log 039, job sezgi-v03-birlesik
    "model-00001-of-00004.safetensors": "6949a6f757836e705d13da9f2404e0dca3748832888452bf576cc37d99c822b0",
    "model-00002-of-00004.safetensors": "b2ea3730994158c1f16b3f4539968d06a9b7fbc685e307a2f85481e0063cabbf",
    "model-00003-of-00004.safetensors": "876b4ec776c7a27a2d8ba61d96f1f6a796da698ea01dce1e2041f551e031a296",
    "model-00004-of-00004.safetensors": "53daf17591c398c73dd6db7131e184e2b2cd9f1e13abd083973814a80f8c9f95",
}
MERGED_SMALL = ["config.json", "generation_config.json", "model.safetensors.index.json", "tokenizer.json",
                "tokenizer_config.json", "chat_template.jinja"]
GGUF = {"Sezgi-Bilge-9B-v0.3-Q8_0.gguf": "735402b077901637994ac059c32e5669d61b935d7fc465e03e2a0e783f184767",
        "Sezgi-Bilge-9B-v0.3-Q4_K_M.gguf": "c9a67a0af3cb9063aa96fa844c3ac4a871be089d4459407444e39dd322089a76"}
ADAPTER = {"adapter_model.safetensors": "a3be1597ee9b3984ebd00255ebbce1369399cfbcbded8e42bf576adacba2c1d6",
           "tool_tokens.safetensors": "2fe6f3c7f4ece923a2016522f8af1d1773b92848c6b7f1e9f5ea072dd46e6d93"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def check(folder: Path, expected: dict[str, str]) -> None:
    for name, digest in expected.items():
        got = sha256(folder / name)
        if got != digest:
            sys.exit(f"WRONG FILE: {folder / name} has sha256 {got}, expected {digest}")
        print(f"ok {name}", flush=True)


def cards(docs: Path) -> dict[str, str]:
    """The model cards as Hugging Face shows them: README.md (English), MODEL_KARTI.md (Turkish), and the GGUF card."""
    en = (docs / "MODEL_CARD.md").read_text(encoding="utf-8").replace("](tr/MODEL_KARTI.md)", "](MODEL_KARTI.md)")
    tr = (docs / "tr/MODEL_KARTI.md").read_text(encoding="utf-8").replace("](../MODEL_CARD.md)", "](README.md)")
    tr = tr.replace("](../assets/banner.png)", "](assets/banner.png)")
    gguf = (docs / "GGUF_CARD.md").read_text(encoding="utf-8")
    for text in (en, tr, gguf):
        if "<!--" in text:
            sys.exit("a card still has a placeholder")
    for text in (en, tr, gguf):
        if "](assets/banner.png)" not in text:
            sys.exit("a card does not show the banner")
    if not (docs / BANNER).exists():
        sys.exit(f"missing {docs / BANNER}")
    return {"README.md": en, "MODEL_KARTI.md": tr, "gguf/README.md": gguf}


def adapter_config(adapter: Path) -> bytes:
    """The adapter config names the base model by its Hugging Face id, not by the training machine's cache path."""
    cfg = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    cfg["base_model_name_or_path"] = BASE
    return (json.dumps(cfg, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def token() -> str:
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception as e:  # noqa: BLE001
        sys.exit(f"no HF_TOKEN: add it as a Kaggle secret and attach it to this notebook ({type(e).__name__})")


def commit(api, repo: str, ops: list, message: str) -> None:
    for attempt in range(1, 4):
        try:
            api.create_commit(repo_id=repo, operations=ops, commit_message=message)
            return
        except Exception as e:  # noqa: BLE001
            print(f"upload attempt {attempt} failed: {type(e).__name__}: {str(e)[:300]}", flush=True)
            if attempt == 3:
                raise
            time.sleep(60 * attempt)


def verify(api, repo: str, expected: dict[str, str]) -> None:
    infos = {i.path: i for i in api.get_paths_info(repo, list(expected), expand=True)}
    for path, digest in expected.items():
        lfs = getattr(infos.get(path), "lfs", None)
        got = lfs.sha256 if lfs else None
        if got != digest:
            sys.exit(f"CHECK AFTER UPLOAD FAILED: {repo}/{path} has {got}, expected {digest}")
    print(f"{repo}: all {len(expected)} large files match", flush=True)


def upload_cards(api, main_repo: str, gguf_repo: str, texts: dict[str, str], banner: bytes) -> None:
    """Replace only the cards and the banner. The repositories must already exist; their other files and visibility stay."""
    from huggingface_hub import CommitOperationAdd, hf_hub_download
    targets = {main_repo: {"README.md": texts["README.md"].encode("utf-8"), "MODEL_KARTI.md": texts["MODEL_KARTI.md"].encode("utf-8"),
                           BANNER: banner},
               gguf_repo: {"README.md": texts["gguf/README.md"].encode("utf-8"), BANNER: banner}}
    for repo, files in targets.items():
        print(repo, "private" if api.model_info(repo).private else "PUBLIC", flush=True)
        commit(api, repo, [CommitOperationAdd(n, b) for n, b in files.items()], "Model card: dataset list, banner and links")
        for name, data in files.items():
            if Path(hf_hub_download(repo, name, token=api.token, force_download=True)).read_bytes() != data:
                sys.exit(f"CHECK AFTER UPLOAD FAILED: {repo}/{name} differs from the local file")
        print(f"{repo}: {len(files)} file(s) match", flush=True)
    print("CARDS OK")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", type=Path)
    ap.add_argument("--gguf", type=Path)
    ap.add_argument("--adapter", type=Path)
    ap.add_argument("--docs", type=Path, default=ROOT / "docs")
    ap.add_argument("--user", required=True)
    ap.add_argument("--cards-only", action="store_true", help="upload only the model cards into the existing repositories")
    ap.add_argument("--dry-run", action="store_true", help="check files and cards, upload nothing")
    a = ap.parse_args()
    texts = cards(a.docs)
    main_repo, gguf_repo = f"{a.user}/{NAME}", f"{a.user}/{NAME}-GGUF"
    for text in texts.values():
        if f"huggingface.co/{a.user}/" not in text and f"{a.user}/{NAME}" not in text:
            sys.exit(f"a card does not point to the account {a.user}")
    if a.cards_only:
        if a.dry_run:
            print("dry run: the cards of", main_repo, "and", gguf_repo, "would be replaced")
            return
        from huggingface_hub import HfApi
        api = HfApi(token=token())
        if api.whoami()["name"] != a.user:
            sys.exit("the token belongs to another account")
        upload_cards(api, main_repo, gguf_repo, texts, (a.docs / BANNER).read_bytes())
        return
    if not (a.merged and a.gguf and a.adapter):
        sys.exit("--merged, --gguf and --adapter are needed unless --cards-only")
    check(a.merged, MERGED)
    check(a.gguf, GGUF)
    check(a.adapter, ADAPTER)
    for name in MERGED_SMALL:
        assert (a.merged / name).exists(), name
    if json.loads((a.merged / "generation_config.json").read_text())["repetition_penalty"] != 1.0:
        sys.exit("generation_config must have repetition_penalty 1.0")
    if a.dry_run:
        print("dry run: everything is in place;", main_repo, "and", gguf_repo, "would be uploaded")
        return

    from huggingface_hub import CommitOperationAdd, HfApi
    api = HfApi(token=token())
    if api.whoami()["name"] != a.user:
        sys.exit("the token belongs to another account")
    for repo in (main_repo, gguf_repo):
        api.create_repo(repo, repo_type="model", private=True, exist_ok=True)  # an existing repository keeps its visibility
        print(repo, "private" if api.model_info(repo).private else "PUBLIC", flush=True)

    with tempfile.TemporaryDirectory() as tmp:
        cfg = Path(tmp) / "adapter_config.json"
        cfg.write_bytes(adapter_config(a.adapter))
        ops = [CommitOperationAdd(n, str(a.merged / n)) for n in [*MERGED_SMALL, *MERGED]]
        ops += [CommitOperationAdd(f"lora/{n}", str(a.adapter / n)) for n in ADAPTER]
        ops += [CommitOperationAdd("lora/adapter_config.json", str(cfg))]
        ops += [CommitOperationAdd(n, texts[n].encode("utf-8")) for n in ("README.md", "MODEL_KARTI.md")]
        ops += [CommitOperationAdd(BANNER, str(a.docs / BANNER))]
        commit(api, main_repo, ops, "Sezgi v0.3: merged bf16 weights, LoRA adapter and model card")
    verify(api, main_repo, {**MERGED, **{f"lora/{n}": d for n, d in ADAPTER.items()}})

    ops = [CommitOperationAdd(n, str(a.gguf / n)) for n in GGUF]
    ops += [CommitOperationAdd("README.md", texts["gguf/README.md"].encode("utf-8")), CommitOperationAdd(BANNER, str(a.docs / BANNER))]
    commit(api, gguf_repo, ops, "Sezgi v0.3: GGUF Q8_0 and Q4_K_M")
    verify(api, gguf_repo, GGUF)
    print("UPLOAD OK:", f"https://huggingface.co/{main_repo}", f"https://huggingface.co/{gguf_repo}")


if __name__ == "__main__":
    main()
