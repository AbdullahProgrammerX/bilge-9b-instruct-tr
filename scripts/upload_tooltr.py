"""Upload the Turkish tool-calling test to Hugging Face (log 040): README.md, score.py and data/test.jsonl.

Each file is checked against its sha256 from the build (scripts/build_tooltr_release.py) before the upload and read back
afterwards. A new repository is created private; making it public is a separate, manual step.

  python scripts/upload_tooltr.py --dir outputs/hf_tooltr --user abdullahdogan --sha FILE=SHA256 ... [--dry-run]
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from upload_hf import token  # noqa: E402

NAME = "turkish-tool-calling-test"
FILES = ("README.md", "score.py", "data/test.jsonl")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--user", required=True)
    ap.add_argument("--sha", nargs="+", required=True, help="FILE=SHA256 for every file")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    want = dict(s.split("=", 1) for s in a.sha)
    if set(want) != set(FILES):
        sys.exit(f"--sha must name exactly {FILES}")
    data = {}
    for f in FILES:
        data[f] = (a.dir / f).read_bytes()
        got = hashlib.sha256(data[f]).hexdigest()
        if got != want[f]:
            sys.exit(f"WRONG FILE: {f} has sha256 {got}, expected {want[f]}")
        print("ok", f, flush=True)
    if "<!--" in data["README.md"].decode("utf-8"):
        sys.exit("the card still has a placeholder")
    repo = f"{a.user}/{NAME}"
    if a.dry_run:
        print("dry run: everything is in place;", repo, "would be uploaded")
        return

    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
    api = HfApi(token=token())
    if api.whoami()["name"] != a.user:
        sys.exit("the token belongs to another account")
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)  # an existing repository keeps its visibility
    print(repo, "private" if api.dataset_info(repo).private else "PUBLIC", flush=True)
    commit_ops = [CommitOperationAdd(f, data[f]) for f in FILES]
    for attempt in range(1, 4):
        try:
            api.create_commit(repo_id=repo, repo_type="dataset", operations=commit_ops, commit_message="Turkish tool-calling test 1.0")
            break
        except Exception as e:  # noqa: BLE001
            print(f"upload attempt {attempt} failed: {type(e).__name__}: {str(e)[:300]}", flush=True)
            if attempt == 3:
                raise
    for f in FILES:
        back = Path(hf_hub_download(repo, f, repo_type="dataset", token=api.token, force_download=True)).read_bytes()
        if back != data[f]:
            sys.exit(f"CHECK AFTER UPLOAD FAILED: {f}")
    print(f"{repo}: {len(FILES)} files match")
    print("UPLOAD OK:", f"https://huggingface.co/datasets/{repo}")


if __name__ == "__main__":
    main()
