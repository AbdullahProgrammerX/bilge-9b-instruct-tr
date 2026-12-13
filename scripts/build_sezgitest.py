"""Build the Turkish skill test: eval/sezgitest/*.yaml -> items.jsonl and SORULAR.md (to read), with every check that needs no model (log 030).

- fields, number of questions, no repeated question
- "dogrula": the reference answer is computed again by Python
- the reference answer passes the content checks of its own question
- --pool FILE...: overlap with the training data (whole questions and runs of 7 words) -> leakage.json

  python scripts/build_sezgitest.py --pool data/v02g_train/train.jsonl data/v02g_train/val.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from datetime import date, timedelta
from itertools import permutations
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bilgetr.sezgitest import CONTENT, FORMAT, low, one  # noqa: E402

DIR = ROOT / "eval/sezgitest"
FIELDS = {"zorluk", "beceri", "soru", "turlar", "metin", "cevap", "olcut", "kontrol", "dogrula", "yalniz_sezgi", "tur"}
NAMES = {"permutations": permutations, "date": date, "timedelta": timedelta}
N = 7


def load() -> list[dict]:
    items = []
    for f in sorted(DIR.glob("[0-9][0-9]_*.yaml")):
        group = f.stem[3:]
        for i, q in enumerate(yaml.safe_load(f.read_text(encoding="utf-8")), 1):
            where = f"{f.name} #{i}"
            assert set(q) <= FIELDS, (where, set(q) - FIELDS)
            assert q["zorluk"] in ("kolay", "orta", "zor") and q["beceri"], where
            assert ("soru" in q) != ("turlar" in q), where
            assert q.get("olcut") or q.get("kontrol"), where
            assert set(q.get("kontrol") or {}) <= FORMAT | CONTENT, (where, q["kontrol"])
            if "dogrula" in q:
                assert eval(q["dogrula"], dict(NAMES)) is True, (where, q["dogrula"])
            turns = [str(t) for t in q.pop("turlar", None) or [q.pop("soru")]]
            if "metin" in q:
                turns[0] = (DIR / "metinler" / q["metin"]).read_text(encoding="utf-8").strip() + "\n\n" + turns[0]
            if "cevap" in q:
                q["cevap"] = str(q["cevap"])
                for k, v in (q.get("kontrol") or {}).items():
                    if k in CONTENT | {"aynen", "satirlar"}:
                        assert one(k, v, q["cevap"], []), (where, k, v, q["cevap"])
            q.setdefault("olcut", "Sonuç doğru ve cevap açık.")
            items.append({"id": f"{f.stem[:2]}-{i:02d}", "grup": group, "turlar": turns, **q})
    seen = Counter(low(it["turlar"][0]) + "|" + low(it["turlar"][-1]) for it in items)
    assert max(seen.values()) == 1, [k for k, n in seen.items() if n > 1]
    return items


def readable(items: list[dict]) -> str:
    out = ["# Sezgi beceri testi: bütün sorular", "", "Bu dosyayı `scripts/build_sezgitest.py` yazar; düzeltme `.yaml` dosyalarında yapılır."]
    group = None
    for it in items:
        if it["grup"] != group:
            group = it["grup"]
            out += ["", f"## {it['id'][:2]} {group}"]
        first = it["turlar"][0].split("\n\n")[-1] if "metin" in it else it["turlar"][0]
        out += ["", f"### {it['id']} · {it['beceri']} · {it['zorluk']}", ""]
        if "metin" in it:
            out += [f"Metin: [{it['metin']}](metinler/{it['metin']})", ""]
        for i, t in enumerate([first, *it["turlar"][1:]], 1):
            out += [f"**{f'{i}. mesaj' if len(it['turlar']) > 1 else 'Soru'}:** {t}", ""]
        if "cevap" in it:
            out.append(f"- Doğru cevap: {it['cevap']}")
        out.append(f"- Tam puan için: {it['olcut']}")
        if it.get("kontrol"):
            out.append(f"- Programın baktığı: {', '.join(it['kontrol'])}")
    return "\n".join(out) + "\n"


def tokens(s: str) -> list[str]:
    return re.findall(r"\w+", low(s))


def leakage(items: list[dict], pool: list[Path]) -> dict:
    whole, grams = {}, {}
    for it in items:
        for t in it["turlar"]:
            w = tokens(t)
            if len(w) >= 4:
                whole.setdefault(" ".join(w), it["id"])
            for i in range(len(w) - N + 1):
                grams.setdefault(tuple(w[i:i + N]), it["id"])
    hit_whole, hit_gram, rows = Counter(), {}, 0
    for p in pool:
        for line in p.open(encoding="utf-8"):
            rows += 1
            for m in json.loads(line)["messages"]:
                w = tokens(m["content"] or "")
                if " ".join(w) in whole:
                    hit_whole[whole[" ".join(w)]] += 1
                for i in range(len(w) - N + 1):
                    g = tuple(w[i:i + N])
                    if g in grams:
                        hit_gram.setdefault(g, [grams[g], 0])[1] += 1
    by_item: dict[str, list] = {}
    for g, (i, n) in hit_gram.items():
        by_item.setdefault(i, []).append([" ".join(g), n])
    return {"pool": [p.relative_to(ROOT).as_posix() for p in pool], "conversations": rows, "whole_questions_in_pool": dict(hit_whole),
            f"word_{N}grams": len(grams), f"word_{N}grams_in_pool": len(hit_gram), "by_question": dict(sorted(by_item.items()))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", type=Path, nargs="*", default=[])
    a = ap.parse_args()
    items = load()
    text = "".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items)
    (DIR / "items.jsonl").write_text(text, encoding="utf-8", newline="\n")
    (DIR / "SORULAR.md").write_text(readable(items), encoding="utf-8", newline="\n")
    for g, n in Counter(it["grup"] for it in items).items():
        print(f"{n:4d} {g:15s}", dict(Counter(it["zorluk"] for it in items if it["grup"] == g)))
    print(len(items), "questions |", sum("dogrula" in it for it in items), "answers computed |", sum(bool(it.get("kontrol")) for it in items),
          "with automatic checks |", sum(len(it["turlar"]) > 1 for it in items), "multi-turn | sha256", hashlib.sha256(text.encode()).hexdigest()[:16])
    if a.pool:
        out = leakage(items, [p.resolve() for p in a.pool])
        (DIR / "leakage.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
        print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
