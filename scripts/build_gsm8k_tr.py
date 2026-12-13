"""Training rows from our own Turkish translation of the GSM8K TRAINING split (scripts/translate_gsm8k.py; log 029).

Keeps a translation if the number checks passed, the calculations of the English original are right, the text contains none
of the faults found in review, and it is neither close to a test question nor overlaps a benchmark. Nothing is merged here.

  python scripts/build_gsm8k_tr.py --translation outputs/gsm8k_tr/gsm8k_tr_q4.jsonl --report docs/data_gsm8k_tr.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_extra_v02 import annotations_ok, nfc, pair, trigrams  # noqa: E402
from translate_gsm8k import DATA, numbers  # noqa: E402

# Wrong words of this translation, found by comparing every word with the vocabulary of the v0.2 data and reading the rest
WORDS = """pounddır poundlık poundı poundın olacakse kullanacakse azaltamazse döşiyor donutlerin sürmiştir kabu kraket inekların
marangozın parsela onslık onsını onstır kollı heykale olduğından takımuna üssi ürünlarına yolculık tutıyor evlardan yerında
kurtarmesi muzı kaçinci topı toptır arabesine üçinin şarkiye jelibonı yatırdikten unı kaşikleri ayakkabilerin misketı
büyümiştir halilerin haliler onı göründiğine dönüştürin doldurulmış doldurulırsa kavanozdır tuttılar limonı kırkinde dördı
hayvanleri hayvanlerinin kamyonı paylaştikleri stoklıyor kardeşiyla yumurtlıyor yumurtlıyorsa yumurtlıyorlar makaronı makaronın
makarondır ciritı galonluktır uymıştır lepistesı konuğının oluşturttı bloklık pitonı ikesinde hapishat düzin altış yaşısını
yaşısının haftaın erkekdir adıyor aldığıdan pizzoda biledirmesi kaybetip yemistir arabadı mangou kamonet oyuncakçidan
yavrularlardan hamburgerslerin kütukların karnavale gereceği binüş salılarının yaşındır"""
WORDS = set(WORDS.split())
FAULTS = {"wrong_suffix": re.compile(r"[aıou][^\W\daeıioöuü]*ebil\w|\w+[aı]cakse\b"),
          "burns_miles": re.compile(r"\bmil(?:lik)?(?: yol)? yak")}  # "burns 50 miles per gallon"


def low(t: str) -> str:
    return t.replace("I", "ı").replace("İ", "i").lower()


def fault(text: str) -> str | None:
    t = low(text)
    if WORDS & set(re.findall(r"\w+", t)):
        return "misspelled_word"
    return next((k for k, p in FAULTS.items() if p.search(t)), None)


def turkish_result(res: str, body: str) -> str:
    """The final answer in Turkish notation, with a thousands dot unless the solution itself writes the number without one."""
    whole, _, dec = res.replace(",", "").partition(".")
    dotted = f"{int(whole):,}".replace(",", ".") + (f",{dec}" if dec else "")
    plain = whole + (f",{dec}" if dec else "")
    return plain if re.search(rf"(?<![\d.,]){re.escape(plain)}(?![\d]|[.,]\d)", body) else dotted


def main() -> None:
    import pandas as pd
    from huggingface_hub import hf_hub_download

    import decontaminate as D
    ap = argparse.ArgumentParser()
    ap.add_argument("--translation", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("data/extra_v02/gsm8k_tr.jsonl"))
    ap.add_argument("--report", type=Path, default=None)
    a = ap.parse_args()
    df = pd.read_parquet(hf_hub_download(DATA[0], DATA[1], revision=DATA[2], repo_type="dataset"))
    index, _ = D.build_index(D.eval_fields())
    prefixes = D.build_prefixes(index)
    hits = lambda t: bool(D.record_hits({"messages": [{"content": t}]}, index, prefixes))  # noqa: E731
    test = [trigrams(r["question"]) for r in json.load(open(D.EVAL / "GSM8K-TR/test_translated.json", encoding="utf-8"))["data"]]
    inv = defaultdict(set)
    for j, s in enumerate(test):
        for g in s:
            inv[g].add(j)
    out, c, dropped, models = [], Counter(), {}, Counter()
    for line in a.translation.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        c["translated"] += 1
        models[r["model"]] += 1
        en = df.iloc[r["i"]]
        why = r["problem"] and "translation_check: " + r["problem"]
        if not why:
            q, body = nfc(r["soru"]).strip(), re.sub(r"\n{2,}", "\n", nfc(r["cozum"])).strip()
            s = trigrams(en.question)
            near = Counter(j for g in s for j in inv.get(g, ()) if len(inv[g]) < 200).most_common(1)
            if not annotations_ok(en.answer):
                why = "calculation_wrong_in_original"
            elif not numbers(r["sonuc"]).keys() <= numbers(body).keys():
                why = "result_not_in_solution"
            elif near and near[0][1] / len(s | test[near[0][0]]) >= 0.4:
                why = "near_test_item"
            elif hits(q + "\n" + body) or hits(en.question + "\n" + en.answer):
                why = "benchmark_overlap"
            else:
                why = fault(q + " " + body)
        if why:
            c[why] += 1
            dropped.setdefault(why, []).append(r["i"])
            continue
        c["kept"] += 1
        out.append(pair(q, f"{body}\n\n**Cevap: {turkish_result(r['sonuc'], body)}**", f"gsm8k-tr-{r['i']:05d}", "gsm8k_tr"))
    out.sort(key=lambda r: r["id"])
    a.out.write_bytes("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out).encode())
    rep = {"source": f"{DATA[0]} {DATA[1]} @ {DATA[2]}", "translator": dict(models), "counts": dict(c),
           "characters": sum(len(m["content"]) for r in out for m in r["messages"]),
           "dropped_ids": {k: v for k, v in dropped.items() if not k.startswith("translation_check")}}
    print(json.dumps({k: v for k, v in rep.items() if k != "dropped_ids"}, ensure_ascii=False, indent=2))
    if a.report:
        a.report.write_text(json.dumps(rep, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
