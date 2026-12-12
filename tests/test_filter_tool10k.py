"""The v0.2 filter drops invented Tool10k arguments and leaves every other source alone."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = [{"type": "function", "function": {"name": "ters", "description": "Diziyi ters çevir", "parameters": {
    "type": "object", "properties": {"dizi": {"type": "string"}}, "required": ["dizi"]}}}]


def rec(i, source, user, value):
    return {"id": i, "source": source, "tools": TOOLS, "messages": [
        {"role": "user", "content": user},
        {"role": "assistant", "content": "", "tool_calls": [{"name": "ters", "arguments": {"dizi": value}}]}]}


def test_filter(tmp_path):
    src, out = tmp_path / "in", tmp_path / "out"
    src.mkdir()
    rows = [rec("a", "tool10k", "ATCG dizisini ters çevir", "ATCG"), rec("b", "tool10k", "Elimdeki diziyi ters çevir", "ATCG"),
            rec("c", "marul", "Elimdeki diziyi ters çevir", "ATCG")]
    lines = [json.dumps(r, ensure_ascii=False) for r in rows]
    (src / "train.jsonl").write_bytes(("\n".join(lines) + "\n").encode())
    (src / "val.jsonl").write_bytes((lines[1] + "\n").encode())
    subprocess.run([sys.executable, str(ROOT / "scripts/filter_tool10k.py"), "--data", str(src), "--out", str(out)], check=True)
    assert (out / "train.jsonl").read_bytes() == ("\n".join([lines[0], lines[2]]) + "\n").encode()
    assert (out / "removed_tool10k.jsonl").read_bytes() == (lines[1] + "\n").encode()
    assert (out / "val.jsonl").read_bytes() == (src / "val.jsonl").read_bytes()
