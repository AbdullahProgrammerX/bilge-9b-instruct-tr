"""The public scorer (eval/tooltr/score.py) must agree with bilgetr/tooltr.py on every stored answer."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ["docs/runs/tooltr/bilge-base", "docs/runs/v02_main/t4", "docs/runs/v03_main/t4", "docs/runs/kivilcim/t4"]


def build(tmp_path):
    subprocess.run([sys.executable, str(ROOT / "scripts/build_tooltr_release.py"), "--out", str(tmp_path), "--draft"],
                   check=True, capture_output=True)
    return [json.loads(line) for line in (tmp_path / "data/test.jsonl").read_text(encoding="utf-8").splitlines()]


def test_release_rows(tmp_path):
    rows = build(tmp_path)
    assert len(rows) == 160 and len({r["id"] for r in rows}) == 160
    pairs = {}
    for r in rows:
        if r["pair"]:
            pairs.setdefault(r["pair"], []).append(r)
    assert len(pairs) == 50 and all(len(p) == 2 and p[0]["tools"] == p[1]["tools"] for p in pairs.values())
    for r in rows:
        exp, names = json.loads(r["expected"]), [t["function"]["name"] for t in json.loads(r["tools"])]
        assert all(c["name"] in names for c in exp.get("calls", []))


def test_public_scorer_matches_stored_scores(tmp_path):
    build(tmp_path)
    for run in RUNS:
        stored = [json.loads(line) for line in (ROOT / run / "tooltr.jsonl").read_text(encoding="utf-8").splitlines()]
        ans = tmp_path / "answers.jsonl"
        ans.write_text("".join(json.dumps({"id": r["id"], "output": r["output"]}, ensure_ascii=False) + "\n" for r in stored),
                       encoding="utf-8")
        det = tmp_path / "details.jsonl"
        subprocess.run([sys.executable, "-I", str(tmp_path / "score.py"), str(tmp_path / "data/test.jsonl"), str(ans),
                        "--details", str(det)], check=True, capture_output=True)
        got = {json.loads(line)["id"]: json.loads(line)["correct"] for line in det.read_text(encoding="utf-8").splitlines()}
        assert {r["id"]: r["correct"] for r in stored} == got, run
