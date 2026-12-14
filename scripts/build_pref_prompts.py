"""Prompt pool for the preference training of v0.3 (log 038): prompts only, each with a check that a program can run.

v0.2 will write several answers to each prompt; the check separates right from wrong ones. Groups:

  math         translated GSM8K TRAIN problems; the final number is known
  rules        unused EuroMultiSynth prompts + one or two rules, checked by bilgetr/sezgitest.py
  keep_rule    the rule is given in the first turn, the question follows later
  recall       a detail of the first turn is asked for after another question and answer
  letter       multiple-choice questions of the training pool; only the letter is wanted
  tool_call    complete requests: the right tool with the values of the request
  tool_ask     requests without a needed value: ask, do not call
  tool_none    tools are offered, but the reference answers without one
  open         ordinary questions: only endless repetition and unfinished answers are wrong

Prompts that share word sequences with a benchmark, the tool test or the skill test are dropped.

  python scripts/build_pref_prompts.py --out data/pref
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import decontaminate as D  # noqa: E402
from bilgetr.sezgitest import low  # noqa: E402
from build_extra_v02 import EMS  # noqa: E402
from build_sft_data import nfc  # noqa: E402

TARGET = {"math": 900, "rules": 1200, "keep_rule": 250, "recall": 150, "letter": 600, "tool_call": 500, "tool_ask": 600,
          "tool_none": 300, "open": 500}
GRAM = 7
OPTION = re.compile(r"^\s*\**\(?([A-E])[).:]\**\s*(\S.*)$", re.M)
SAID = re.compile(r"(?i:do[ğg]ru\s+(?:cevap|yan[ıi]t|seçenek|şık)|cevap|yanıt)\W{0,8}(?:(?i:seçeneği|şıkkı|seçenek|şık)\W{0,4})?"
                  r"([A-E])(?=\W|$)")
LETTER_ASK = ["Sadece doğru şıkkın harfini yaz.", "Tek harfle cevap ver.", "Açıklama yapma, yalnızca harfi söyle.",
              "Cevabın tek bir harf olsun.", "Doğru seçenek hangisi? Harfinden başka bir şey yazma."]
MATH_ASK = ["", "İşlemleri sırayla göster, sonucu en sona yaz.", "Kısaca çöz ve sonucu ayrı bir satırda ver.",
            "Çözümü adımlarıyla anlat.", "Sonuç kaç?"]
OWN_RULE = re.compile(r"kelime|cümle|paragraf|madde|satır|en fazla|en az|karakter|kullanma|geçmesin|liste|tablo|json|adım", re.I)
NAMES = ["Nermin", "Tuncay", "Şule", "Orhan", "Feride", "Kaan", "Gülten", "Serkan", "Melis", "Yavuz"]
CITIES = ["Giresun", "Uşak", "Kırklareli", "Batman", "Isparta", "Artvin", "Aksaray", "Bartın"]
FACTS = [("Merhaba, ben {n}.", "Bu arada adım neydi, hatırlıyor musun?", "n"),
         ("Selam, {c} ilinde oturuyorum.", "Hangi ilde oturduğumu söylemiştim?", "c"),
         ("Bir not: toplantı kodum {k}.", "Sana verdiğim toplantı kodunu tekrar yazar mısın?", "k")]


def rule(rng: random.Random) -> tuple[str, dict]:
    """(text, check) in the format of bilgetr/sezgitest.py."""
    n = rng.randint
    k = rng.choice(["cumle", "kelime_max", "kelime_aralik", "madde", "madde_kelime", "paragraf", "json", "tablo", "biter", "baslar",
                    "rakam_yok", "baslik_yok", "soru", "harf"])
    if k == "cumle":
        x = n(1, 5)
        return rng.choice([f"Tam {x} cümleyle cevap ver.", f"Cevabın {x} cümle olsun, ne eksik ne fazla."]), {"cumle": x}
    if k == "kelime_max":
        x = rng.choice([15, 25, 35, 45, 70])
        return rng.choice([f"{x} kelimeyi aşma.", f"Cevabın {x} kelimeden uzun olmasın."]), {"kelime": [3, x]}
    if k == "kelime_aralik":
        x = rng.choice([30, 50, 80, 110])
        return f"Cevabın {x} ile {x + 30} kelime arasında olsun.", {"kelime": [x, x + 30]}
    if k == "madde":
        x = n(3, 7)
        return f"Yalnızca {x} maddelik bir liste yaz.", {"madde": x, "satir": x}
    if k == "madde_kelime":
        x, w = n(3, 5), rng.choice([4, 6, 8])
        return f"{x} madde yaz; hiçbir madde {w} kelimeyi geçmesin, başka bir şey ekleme.", {"madde": x, "madde_kelime": w, "satir": x}
    if k == "paragraf":
        x = n(2, 4)
        return f"Cevabı {x} paragrafa böl, aralarında boş satır bırak.", {"paragraf": x}
    if k == "json":
        keys = rng.choice([["ozet", "oneri"], ["konu", "aciklama", "sonuc"], ["baslik", "metin"]])
        return f"Yalnızca geçerli bir JSON nesnesi döndür; anahtarlar sırasıyla {', '.join(keys)} olsun.", {"json": keys}
    if k == "tablo":
        c, r = n(2, 3), n(3, 5)
        return f"Cevabı {c} sütunlu bir Markdown tablosu olarak ver; başlık satırı dışında {r} satır olsun.", {"tablo": [c, r]}
    if k in ("biter", "baslar"):
        x = rng.choice(["Umarım işine yarar", "Kısaca durum bu", "Özetle anlatayım", "Şöyle düşünelim"])
        return (f"Cevabını \"{x}\" sözleriyle {'bitir' if k == 'biter' else 'başlat'}.", {k: x})
    if k == "rakam_yok":
        return "Cevabında hiç rakam olmasın; sayıları yazıyla yaz.", {"rakam_yok": True}
    if k == "baslik_yok":
        return "Başlık ve madde işareti olmadan, düz yazıyla anlat.", {"baslik_yok": True, "madde": 0}
    if k == "soru":
        return "Bana cevap verme; yalnızca tek bir soru cümlesi yaz.", {"soru_cumlesi": 1, "cumle": 1}
    x = rng.choice("jğöc")
    return f"İçinde \"{x}\" harfi geçen hiçbir kelime kullanma ve en çok 25 kelime yaz.", {"yasak_harf": x, "kelime": [4, 25]}


def single_question(text: str) -> bool:
    """Exactly one option block that runs A, B, C ... without a second one."""
    letters = [m.group(1) for m in OPTION.finditer(text)]
    return 3 <= len(letters) <= 5 and letters == list("ABCDE"[:len(letters)])


def answer_letter(text: str) -> str | None:
    found = set(SAID.findall(text))
    if m := re.match(r"\W*([A-E])\s*(?:[).:*]|$)", text):
        found.add(m.group(1))
    return found.pop() if len(found) == 1 else None


def first_call(r: dict) -> tuple[str, dict] | None:
    """(name, arguments) if the first answer is exactly one call of an offered tool."""
    turns = [m for m in r["messages"] if m["role"] != "system"]
    calls = turns[1].get("tool_calls") or []
    if len(calls) != 1:
        return None
    f = calls[0].get("function", calls[0])
    args = json.loads(f["arguments"]) if isinstance(f["arguments"], str) else f["arguments"]
    return f["name"], args


def spec_of(r: dict, name: str) -> dict | None:
    return next((t.get("function", t) for t in r["tools"] if t.get("function", t)["name"] == name), None)


def literal(v, text: str) -> bool:
    return isinstance(v, (str, int, float)) and not isinstance(v, bool) and len(str(v)) > 1 and low(str(v)) in low(text)


def value_came_later(r: dict, turns: list[dict]) -> bool:
    """The call after the question uses a required value that only the second request contains. Without this test, requests
    for a confirmation would count as requests with a missing value."""
    i = next((i for i, m in enumerate(turns[2:], 2) if m["role"] == "assistant"), None)
    if i != 3 or not turns[3].get("tool_calls"):
        return False
    f = turns[3]["tool_calls"][0]
    f = f.get("function", f)
    args = json.loads(f["arguments"]) if isinstance(f["arguments"], str) else f["arguments"]
    need = ((spec_of(r, f["name"]) or {}).get("parameters") or {}).get("required") or []
    return any(literal(args.get(k), turns[2]["content"]) and not literal(args.get(k), turns[0]["content"]) for k in need)


def grams(text: str) -> set[tuple]:
    w = D.norm_tokens(text)
    return {tuple(w[i:i + GRAM]) for i in range(len(w) - GRAM + 1)}


def own_tests() -> tuple[set, set]:
    """Word 7-grams and whole short questions of the tool test and the skill test."""
    texts = []
    for line in open(ROOT / "eval/sezgitest/items.jsonl", encoding="utf-8"):
        texts += [t if isinstance(t, str) else t.get("content", "") for t in json.loads(line)["turlar"]]
    for line in open(ROOT / "eval/tooltr/items.jsonl", encoding="utf-8"):
        texts += [t["content"] for t in json.loads(line)["turns"] if t["role"] == "user"]
    return set().union(*map(grams, texts)), {" ".join(D.norm_tokens(t)) for t in texts}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, default=ROOT / "data/v02g_train/train.jsonl")
    ap.add_argument("--out", type=Path, default=ROOT / "data/pref")
    ap.add_argument("--report", type=Path, default=ROOT / "docs/data_pref_prompts.json")
    ap.add_argument("--seed", type=int, default=38)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    index, _ = D.build_index(D.eval_fields())
    prefixes = D.build_prefixes(index)
    test_grams, test_whole = own_tests()
    dropped, available = Counter(), Counter()
    pool: dict[str, list[dict]] = {g: [] for g in TARGET}

    rows = [json.loads(line) for line in open(a.train, encoding="utf-8")]
    val = {json.loads(line)["id"] for line in open(a.train.with_name("val.jsonl"), encoding="utf-8")}
    rng.shuffle(rows)

    def clean(messages: list[dict]) -> bool:
        texts = [m["content"] for m in messages if m["role"] == "user"]
        if D.record_hits({"messages": [{"content": t} for t in texts]}, index, prefixes):
            dropped["benchmark"] += 1
            return False
        if any(grams(t) & test_grams or " ".join(D.norm_tokens(t)) in test_whole for t in texts):
            dropped["own tests"] += 1
            return False
        return True

    def add(group: str, i: str, messages: list[dict], check: dict, tools=None) -> None:
        """Candidates are counted; only the first ones up to the target are kept."""
        available[group] += 1
        if len(pool[group]) < TARGET[group] and clean(messages):
            pool[group].append({"id": f"{group}-{i}", "group": group, "tools": tools, "messages": messages, "check": check})

    user = lambda t: {"role": "user", "content": t}  # noqa: E731
    said = lambda t: {"role": "assistant", "content": t}  # noqa: E731

    for r in rows:
        ms = r["messages"]
        turns = [m for m in ms if m["role"] != "system"]
        head = [m for m in ms if m["role"] == "system"]
        if len(turns) < 2 or turns[0]["role"] != "user" or turns[1]["role"] != "assistant":
            continue
        q, ans = turns[0]["content"], turns[1].get("content") or ""
        if r["source"] == "gsm8k_tr":
            if m := re.search(r"Cevap:\s*(-?[\d.,]+)", ans):
                ask = rng.choice(MATH_ASK)
                add("math", r["id"], [user(f"{q}\n\n{ask}" if ask else q)], {"answer": m.group(1).rstrip(".,")})
        elif r["tools"]:
            call = first_call(r)
            if call and (spec := spec_of(r, call[0])):
                need = (spec.get("parameters") or {}).get("required") or []
                if need and all(literal(call[1].get(k), q) for k in need):
                    add("tool_call", r["id"], [*head, user(q)], {"name": call[0], "values": {k: call[1][k] for k in need}}, r["tools"])
            elif not turns[1].get("tool_calls"):
                if "?" in ans and value_came_later(r, turns):
                    add("tool_ask", r["id"], [*head, user(q)], {"no_call": True, "reference": ans}, r["tools"])
                elif "?" not in ans and not any(m.get("tool_calls") for m in turns):
                    add("tool_none", r["id"], [*head, user(q)], {"no_call": True, "reference": ans}, r["tools"])
        elif r["source"] == "marul":
            if single_question(q):
                if x := answer_letter(ans):
                    add("letter", r["id"], [user(f"{q.strip()}\n\n{rng.choice(LETTER_ASK)}")], {"letter": x})
            elif not head and len(q.split()) <= 120:
                add("open", r["id"], [user(q)], {"finished": True})

    used = {r["id"].removesuffix("-rule") for r in rows} | {i.removesuffix("-rule") for i in val}
    df = pd.read_parquet(EMS)
    ems = [(f"ems-{r.id}", nfc(r.messages[0]["content"]), nfc(r.messages[1]["content"]))
           for r in df[df.judge_score >= 9].itertuples(index=False)
           if f"ems-{r.id}" not in used and len(r.messages) == 2
           and not r.domain.startswith(("math", "coding", "translation", "data analysis"))]
    ems = [x for x in ems if len(x[1].split()) <= 60 and not OWN_RULE.search(x[1])]
    available["unused EuroMultiSynth questions without a rule of their own"] = len(ems)
    rng.shuffle(ems)
    # many of these questions are about Istanbul; here they get at most one place in eight
    ist = [x for x in ems if "istanbul" in low(x[1])]
    rest = [x for x in ems if "istanbul" not in low(x[1])]
    available["of these about Istanbul"] = len(ist)
    it = iter([x for i in range(len(rest) // 7) for x in (*rest[7 * i:7 * i + 7], *ist[i:i + 1])])
    while len(pool["rules"]) < TARGET["rules"]:
        i, q, _ = next(it)
        text, check = rule(rng)
        add("rules", i, [user(f"{q} {text}" if rng.random() < 0.5 else f"{q}\n\n{text}")], check)
    while len(pool["keep_rule"]) < TARGET["keep_rule"]:
        i, q, _ = next(it)
        text, check = rule(rng)
        add("keep_rule", i, [user(f"Bundan sonraki sorumda şu kurala uy: {text}"), said("Tamam, bu kurala uyacağım. Sorunu bekliyorum."),
                             user(q)], check)
    while len(pool["recall"]) < TARGET["recall"]:
        i, q, ans = next(it)
        if len(ans.split()) > 250:
            continue
        first, ask, key = rng.choice(FACTS)
        if key == "c" and re.search(r"yaşıyorum|yaşayan|oturuyorum|oturan|yerleşik|['’][dt][ae]\b", q):
            continue  # the question names another place
        fact = {"n": rng.choice(NAMES), "c": rng.choice(CITIES), "k": str(rng.randint(1000, 9999))}
        add("recall", i, [user(f"{first.format(**fact)} {q}"), said(ans), user(ask)], {"icerir": [fact[key]]})

    recs = [x for g in pool.values() for x in g]
    assert len({x["id"] for x in recs}) == len(recs)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "prompts.jsonl").write_bytes("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in recs).encode())
    report = {"kept": {g: len(v) for g, v in pool.items()}, "total": len(recs), "candidates": dict(available), "dropped": dict(dropped),
              "letters": dict(Counter(x["check"]["letter"] for x in pool["letter"])),
              "rule_kinds": dict(Counter("+".join(x["check"]) for x in pool["rules"] + pool["keep_rule"]))}
    a.report.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
