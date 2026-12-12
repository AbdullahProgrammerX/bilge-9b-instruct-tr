"""Candidate additions for v0.2 (log 026): maths and verifiable instructions. Writes one file per set; nothing is merged.

  gsm8k   openai/gsm8k TRAIN split in Turkish (NovusResearch translation, MIT). BİLGEM's own translation is not used: its
          card says it is for evaluation only. Kept if the numbers of question and result equal the English original and
          every annotated calculation is right; near copies of test items are dropped. NOT USED FOR TRAINING: the model or
          person that made this translation is not documented, which our provenance rule excludes (log 026).
  math    unused EuroMultiSynth maths rows (top judge score): no wrong calculation found, no "/ 30" volume-weight formula,
          the two dominant topics capped.
  rules   unused EuroMultiSynth rows whose answer already satisfies a checkable rule; the rule is appended to the prompt.

  python scripts/build_extra_v02.py --data data/v02 --out data/extra_v02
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import decontaminate as D  # noqa: E402
from build_sft_data import nfc  # noqa: E402

NOVUS = ("NovusResearch/gsm8k-Translated-TR", "train.parquet")
EMS = "data/raw/euromultisynth/data/tr/train-00000-of-00001.parquet"
TOPICS = [("e-ticaret", r"e-ticaret|kargo|trendyol"), ("gezi", r"kapadokya|gezi|tatil|otel|konaklama"),
          ("finans", r"kredi|faiz|yatırım|mevduat|taksit")]
OPS = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b, "/": lambda a, b: a / b if b else None}


def pair(q: str, a: str, i: str, src: str) -> dict:
    return {"id": i, "source": src, "tools": None, "messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]}


# ------------------------------------------------------------------ gsm8k
def digits(t: str) -> Counter:
    return Counter(re.sub(r"[.,]", "", x).lstrip("0") or "0" for x in re.findall(r"\d[\d.,]*(?<![.,])", t))


def annotations_ok(a: str) -> bool:
    for e, r in re.findall(r"<<([^=<>]+)=([^<>]+)>>", a):
        e, r = e.replace(",", ""), r.replace(",", "")
        if not re.fullmatch(r"[\d.+\-*/() ]+", e) or not re.fullmatch(r"-?[\d.]+", r):
            return False
        try:
            v = eval(e, {"__builtins__": {}})  # noqa: S307 - digits and operators only, checked above
        except (SyntaxError, ZeroDivisionError, TypeError):
            return False
        if abs(v - float(r)) > max(0.011, abs(v) * 0.005):
            return False
    return True


def trigrams(t: str) -> set:
    w = re.sub(r"\d[\d.,]*", "#", t.lower()).split()
    return {tuple(w[i:i + 3]) for i in range(len(w) - 2)}


def build_gsm(hits, stats) -> list[dict]:
    from huggingface_hub import HfApi, hf_hub_download
    rev = HfApi().dataset_info(NOVUS[0]).sha
    stats["gsm8k_revision"] = rev
    df = pd.read_parquet(hf_hub_download(*NOVUS, repo_type="dataset", revision=rev))
    test = [trigrams(r["question"]) for r in json.load(open(D.EVAL / "GSM8K-TR/test_translated.json", encoding="utf-8"))["data"]]
    inv: dict = {}
    for j, s in enumerate(test):
        for g in s:
            inv.setdefault(g, set()).add(j)
    out, c = [], Counter(raw=len(df))
    for i, r in enumerate(df.itertuples(index=False)):
        q, a = nfc(r.translated_question), nfc(r.translated_answer)
        s = trigrams(r.question)
        near = Counter(j for g in s for j in inv.get(g, ()) if len(inv[g]) < 200).most_common(1)
        if "####" not in a or not q:
            c["no_result"] += 1
        elif digits(q) != digits(r.question):
            c["question_numbers_differ"] += 1
        elif digits(a.split("####")[-1]) != digits(r.answer.split("####")[-1]):
            c["result_differs"] += 1
        elif not annotations_ok(a) or re.findall("<<.*?>>", a) != re.findall("<<.*?>>", r.answer):
            c["calculation_wrong_or_changed"] += 1
        elif near and near[0][1] / len(s | test[near[0][0]]) >= 0.4:
            c["near_test_item"] += 1
        elif hits(q + "\n" + a) or hits(r.question + "\n" + r.answer):
            c["benchmark_overlap"] += 1
        else:
            body, res = re.sub(r"<<.*?>>", "", a).split("####")
            body = re.sub(r"[​-‍]", "", body).strip()
            out.append(pair(q, f"{body}\n\n**Cevap: {res.strip()}**", f"gsm8k-{i:05d}", "gsm8k_train"))
            c["kept"] += 1
    stats["gsm8k"] = dict(c)
    return out


# ------------------------------------------------------------------ EuroMultiSynth
NUM = r"(\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:[.,]\d+)?)"
EQ = re.compile(r"(?<![\w.,^])" + NUM + r"\s*([+\-−–×x*·/÷:])\s*" + NUM + r"\s*=\s*" + NUM + r"(?![\d^])")


def values(s: str) -> set[float]:
    if re.fullmatch(r"\d{1,3}(\.\d{3})+(,\d+)?", s):
        return {float(s.replace(".", "").replace(",", "."))} | ({float(s)} if s.count(".") == 1 and "," not in s else set())
    return {float(s.replace(",", "."))}


def wrong_equation(t: str) -> bool:
    t = re.sub(r"\\(times|cdot)", "×", t).replace("\\div", "÷").replace("{,}", ",")
    t = re.sub(r"[$]|\*\*|\\,", "", t)
    for m in EQ.finditer(t):
        if re.search(r"[+\-−–×x*·/÷:(^%=]\s*$", t[max(0, m.start() - 4):m.start()]):
            continue  # part of a longer expression
        a, o, b, c = m.groups()
        f = OPS["+" if o == "+" else "-" if o in "-−–" else "*" if o in "×x*·" else "/"]
        vals = [f(x, y) for x in values(a) for y in values(b)]
        if not any(v is not None and abs(v - z) <= max(0.051, abs(v) * 0.006) for v in vals for z in values(c)):
            return True
    return False


def topic(q: str) -> str:
    return next((n for n, rx in TOPICS if re.search(rx, q.lower())), "diğer")


def build_math(rows, hits, caps, stats) -> list[dict]:
    out, c, per = [], Counter(), Counter()
    for r in rows:
        if not r["domain"].startswith("math"):
            continue
        c["unused"] += 1
        g = topic(r["q"])
        if re.search(r"(?:/|÷|\\div|bölü)\s*30\b[^\n]{0,40}desi|desi[^\n]{0,80}(?:/|÷)\s*30\b(?!0)", r["q"] + "\n" + r["a"], re.I):
            c["volume_weight_formula"] += 1
        elif wrong_equation(r["a"]):
            c["wrong_calculation"] += 1
        elif hits(r["q"] + "\n" + r["a"]):
            c["benchmark_overlap"] += 1
        elif per[g] >= caps.get(g, 10**9):
            c["topic_cap"] += 1
        else:
            per[g] += 1
            out.append(pair(r["q"], r["a"], r["id"], "euromultisynth"))
    stats["math"] = {**c, "kept": len(out), "topics": dict(per)}
    return out


# ------------------------------------------------------------------ verifiable rules
WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?", re.UNICODE)
STOP = set("""bir bu şu ve ile için ama fakat ancak çok daha gibi kadar olan olarak bana benim sen senin beni bunu nasıl nedir ne hangi
var yok mı mi mu mü lütfen merhaba yaz yazar mısın misin musun şekilde üzerine hakkında sonra önce her hem de da ki en""".split())


def lower(t: str) -> str:
    return t.replace("I", "ı").replace("İ", "i").lower()


def n_words(t: str) -> int:
    return len(re.sub(r"[*#>`_|-]", " ", t).split())


def rules_for(q: str, a: str, rng: random.Random) -> list[tuple[str, str]]:
    """(kind, rule text) for every rule that the answer satisfies."""
    out = []
    n = n_words(a)
    if n >= 40:
        cap = next(x for x in (50, 75, 100, 120, 150, 200, 250, 300, 400, 500, 700, 1000, 2000) if x >= n)
        if n >= cap * 0.7:
            out.append(("max_words", rng.choice([f"Cevabın en fazla {cap} kelime olsun.", f"{cap} kelimeyi geçme."])))
        low = next(x for x in (500, 400, 300, 250, 200, 150, 100, 75, 50, 40) if x <= n)
        if n <= low * 1.5:
            out.append(("min_words", f"Cevabın en az {low} kelime olsun."))
    bullets = len(re.findall(r"(?m)^\s*[*\-•]\s+\S", a))
    numbered = len(re.findall(r"(?m)^\s*\d+[.)]\s+\S", a))
    if 3 <= bullets <= 10 and not numbered and not re.search(r"(?m)^\s{2,}[*\-•]", a):
        out.append(("bullets", f"Cevabında tam olarak {bullets} madde işareti kullan."))
    if 3 <= numbered <= 10 and not bullets:
        out.append(("numbered", f"Cevabını tam olarak {numbered} maddelik numaralı bir liste içerecek şekilde yaz."))
    paras = [p for p in re.split(r"\n\s*\n", a.strip()) if p.strip()]
    if 2 <= len(paras) <= 6 and not bullets and not numbered and "#" not in a and "|" not in a and "```" not in a:
        out.append(("paragraphs", f"Tam olarak {len(paras)} paragraf yaz, paragrafların arasında birer boş satır bırak."))
    if "," not in a and n >= 20:
        out.append(("no_comma", "Cevabında hiç virgül kullanma."))
    if "!" not in a and "!" in q:
        out.append(("no_exclamation", "Cevabında ünlem işareti kullanma."))
    al = lower(a)
    cand = [w for w in dict.fromkeys(WORD.findall(lower(q))) if len(w) >= 5 and w not in STOP and w[:5] not in al]
    if cand:
        w = rng.choice(cand)
        out.append(("forbidden", rng.choice([f"Cevabında '{w}' kelimesi hiç geçmesin.", f"'{w}' kelimesini kullanma."])))
    freq = [w for w, k in Counter(WORD.findall(al)).items() if k >= 2 and len(w) >= 5 and w not in STOP and w not in lower(q)]
    if freq:
        w = rng.choice(sorted(freq))
        out.append(("keyword", f"Cevabında '{w}' kelimesi en az iki kez geçsin."))
    if not re.search(r"\*\*|__|^#|`", a, re.M) and not bullets and not numbered:
        out.append(("plain", "Kalın yazı, başlık veya liste kullanma; düz metin yaz."))
    return out


def build_rules(rows, hits, target, stats, seed) -> list[dict]:
    rng = random.Random(seed)
    skip = ("math", "coding", "translation", "data analysis")
    own = re.compile(r"kelime|cümle|paragraf|madde|satır|en fazla|en az|karakter|kullanma|geçmesin|liste", re.I)
    kinds, out, c = Counter(), [], Counter()
    quota = target * 2 // 10  # no rule kind may dominate
    for r in rows:
        if len(out) >= target:
            break
        if r["domain"].startswith(skip) or own.search(r["q"]) or len(r["q"].split()) > 90:
            continue
        rules = [x for x in rules_for(r["q"], r["a"], rng) if kinds[x[0]] < quota]
        if not rules or hits(r["q"] + "\n" + r["a"]):
            continue
        rng.shuffle(rules)
        rules.sort(key=lambda x: kinds[x[0]])  # rare kinds first
        pick, seen = [], set()
        for k, t in rules:
            fam = {"max_words": "len", "min_words": "len", "bullets": "form", "numbered": "form", "paragraphs": "form", "plain": "form"}.get(k, k)
            if fam not in seen and len(pick) < rng.choice([1, 2, 2, 3]):
                pick.append((k, t))
                seen.add(fam)
        for k, _ in pick:
            kinds[k] += 1
        c[len(pick)] += 1
        texts = [t for _, t in pick]
        tail = " ".join(texts) if len(texts) < 3 else "Şu kurallara uy:\n" + "\n".join(f"{i}. {t}" for i, t in enumerate(texts, 1))
        rec = pair(r["q"] + ("\n\n" if len(texts) == 3 or rng.random() < 0.5 else " ") + tail, r["a"], r["id"] + "-rule", "euromultisynth")
        out.append({**rec, "meta": {"rules": [k for k, _ in pick]}})
    stats["rules"] = {"kept": len(out), "kinds": dict(kinds), "rules_per_row": {str(k): v for k, v in sorted(c.items())}}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/v02"))
    ap.add_argument("--out", type=Path, default=Path("data/extra_v02"))
    ap.add_argument("--report", type=Path, default=None)
    ap.add_argument("--topic-cap", type=int, default=700, help="for e-commerce and for travel maths")
    ap.add_argument("--rules", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    index, _ = D.build_index(D.eval_fields())
    prefixes = D.build_prefixes(index)

    def hits(text: str) -> bool:
        return bool(D.record_hits({"messages": [{"content": text}]}, index, prefixes))

    used = {json.loads(line)["id"] for s in ("train", "val") for line in open(a.data / f"{s}.jsonl", encoding="utf-8")}
    df = pd.read_parquet(EMS)
    rows = [{"id": f"ems-{r.id}", "domain": r.domain, "q": nfc(r.messages[0]["content"]), "a": nfc(r.messages[1]["content"])}
            for r in df[df.judge_score >= 10].itertuples(index=False) if len(r.messages) == 2 and f"ems-{r.id}" not in used]
    random.Random(a.seed).shuffle(rows)
    stats: dict = {"unused_ems_rows": len(rows)}
    sets = {"gsm8k": build_gsm(hits, stats), "math": build_math(rows, hits, {"e-ticaret": a.topic_cap, "gezi": a.topic_cap}, stats),
            "rules": build_rules(rows, hits, a.rules, stats, a.seed)}
    a.out.mkdir(parents=True, exist_ok=True)
    for n, recs in sets.items():
        (a.out / f"{n}.jsonl").write_bytes("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs).encode())
        stats[n]["characters"] = sum(len(m["content"]) for r in recs for m in r["messages"])
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    if a.report:
        a.report.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
