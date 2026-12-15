"""Separate v0.2's answers to the preference prompts into right, wrong and unsure, and form pairs (log 039).

right    every check of the prompt passes and the model ended the answer itself
built    "letter" only: the letter alone, if the model named the right option but wrote more than was asked
wrong    a check fails in a way a program can be sure about, or the answer repeats itself without end
unsure   everything else; never used

A pair is one right and one wrong answer OF THE MODEL to the same prompt, at most --per-prompt of them, matched by length so
that "longer" or "shorter" is not what the model learns. Pairs of held-out prompts go to a file of their own (val_pairs.jsonl); they only measure.

  python scripts/score_pref.py --answers outputs/kaggle_pref_answers/answers.jsonl --out data/pref
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bilgetr import tooltr  # noqa: E402
from bilgetr.evalsuite import extract_answer, to_number  # noqa: E402
from bilgetr.sezgitest import bare, check, lines, low, numbers, sentences, turkish, words  # noqa: E402

RIGHT, WRONG, UNSURE = "right", "wrong", "unsure"
PER_PROMPT = {"rules": 1}  # rules would be half of all pairs, and their chosen answers are mostly shorter (log 039)
HELPED = 100  # answer numbers from here on belong to prompts with help


def loops(text: str) -> bool:
    """The same sentence or line (4+ words) at least four times, or an ending that is one piece repeated."""
    parts = Counter(bare(x) for x in [*lines(text), *sentences(text)] if len(words(x)) >= 4)
    once = Counter(bare(x) for x in lines(text) if len(words(x)) >= 4 and len(sentences(x)) == 1)  # counted in both lists
    if any(n - once[x] >= 4 for x, n in parts.items()):
        return True
    return bool(re.search(r"(.{2,120}?)\1{5,}\W*\w{0,20}$", text[-900:], flags=re.S)) and len(set(text[-60:])) > 3


DENIES = re.compile(r"hatırla(?:ya)?m|bilm[iı]yor|bilemi|paylaşma|söyleme|yazma(?:mış|dı)|belirtme|erişim|okuyam|sormad|\bdeğil\b|\byok\b|\bben(?:im)? ad|\badım\b", re.I)
# an answer that talks about the rule or about rewriting ("Yeni cevap:", "isteğiniz doğrultusunda düzenledim"): a leftover of the help
# (gen_pref.py help), or the model talking to the user about the task instead of doing it; never a right answer
META = re.compile(r"yeni (?:cevap|yanıt)|önceki (?:cevab|yanıt|mesaj)|ilk (?:cevab|yanıt|tasla)|(?:cevab|yanıt)(?:ı|ımı|ınızı|ını|ımızı) "
                  r"(?:yeniden|baştan|tamamen|güncelle|düzenle|aşağıda|istediğ|belirttiğ|kural)|kural(?:a|ına|lara|ınıza|ınız) (?:uy|göre)|kural gereği|"
                  r"bu kural|isteğin(?:iz)?(?:e)? (?:doğrultusunda|uygun)|istediğin(?:iz)? (?:şekil|kısıt|kriter|kural|biçim)|istemiştin|\baz önce|"
                  r"belirttiğin(?:iz)? (?:kural|kısıt|kriter|şekil|biçim)|(?:güncelledim|düzenledim|yeniden yazdım|baştan yazdım)")
# without a call nothing has been done: "hallettim", "kaydettim", "işaretledim" are then untrue (log 039)
CLAIMS = re.compile(r"\b(?:hallettim|kaydettim|işaretledim|oluşturdum|ayarladım|gönderdim|tamamladım|ayırttım|yaptım)\b")
PLACEHOLDER = re.compile(r"bilinm|bilmiyor|belirt|numaran|kimli[kğ]|örnek|ornek|example|unknown|\bxx+|^\W*$|girin|1234", re.I)
WHERE = re.compile(r"ilce|ilçe|district|mahalle|konum|location|adres|address|nereden|kalk[iı]s|from_|origin", re.I)
COUNT_OR_TIME = re.compile(r"tarih|date|saat|time|zaman|g[uü]n|day|limit|adet|say[iı]|miktar|amount|count|max|min|yil|year|ay$|month|sql|sorgu|query", re.I)


def properties(p: dict, name: str) -> tuple[dict, list[str]]:
    spec = next((t.get("function") or t for t in p["tools"] if (t.get("function") or t)["name"] == name), {})
    par = spec.get("parameters") or {}
    return par.get("properties") or {}, par.get("required") or []


def clearly_wrong_value(got, gold, enum: bool) -> bool:
    """Another search phrase or a longer place name is not an error; a missing value, another option or another number is."""
    if got in (None, ""):
        return True
    a, b = tooltr.fold(str(got)), tooltr.fold(str(gold))
    digits = lambda x: re.sub(r"\D", "", x).lstrip("0")  # noqa: E731
    return enum or (bool(digits(b)) and digits(a) != digits(b) and a not in b and b not in a)


def invented(p: dict, call: dict) -> bool:
    """The call contains a required value that the user never gave and that cannot be guessed: an empty phrase instead of a value, a number
    or code from nowhere, or a place to start from. A province that follows from a district, options and dates do not count."""
    text = low(" ".join(str(m.get("content")) for m in p["messages"]))
    props, need = properties(p, call["name"])
    for k in need:
        v = str(call["arguments"].get(k, ""))
        if "enum" in props.get(k, {}) or low(v) in text and v:
            continue
        if PLACEHOLDER.search(v):
            return True
        number = "".join(re.findall(r"\d", v))
        if len(number) >= 3 and number not in re.sub(r"\D", "", text) and not COUNT_OR_TIME.search(k):
            return True
        if WHERE.search(k) and low(v) not in ("merkez", "türkiye") and not any(w in text for w in low(v).split() if len(w) > 3):
            return True
    return False


def verdict(p: dict, text: str, done: bool) -> tuple[str, str]:
    """(right | wrong | unsure, reason)"""
    c, g = p["check"], p["group"]
    if loops(text):
        return WRONG, "repeats itself"
    if not done:
        return UNSURE, "unfinished"
    if not text.strip():
        return WRONG, "empty"
    if not g.startswith("tool") and g != "letter" and not turkish(text):
        return UNSURE, "not Turkish"
    if g == "open":
        return RIGHT, "finished"
    if g == "math":
        gold = to_number(c["answer"])
        if extract_answer(text) == gold:
            return RIGHT, "number"
        near = [v for x in [x for x in lines(text) if re.search(r"\d", x)][-2:] for v in numbers(x)]
        return (UNSURE, "number not last") if gold in near else (WRONG, "number")
    if g == "letter":
        return (RIGHT, "letter") if re.fullmatch(r"\W*([A-E])\W*", text) and c["letter"] in text else (WRONG, "letter" if re.fullmatch(r"\W*[A-E]\W*", text) else "form")
    if g == "recall":
        if not check({"kontrol": c}, text)["icerir"]:
            return WRONG, "forgotten"
        return (RIGHT, "fact") if len(words(text)) <= 12 and not DENIES.search(low(text)) else (UNSURE, "fact, but more than that")
    if g in ("rules", "keep_rule"):
        failed = [k for k, ok in check({"kontrol": c}, text).items() if not ok]
        if failed:
            return WRONG, "+".join(failed)
        if META.search(low(text)):
            return UNSURE, "talks about the request"
        phrase = c.get("baslar") or c.get("biter")
        if phrase and len(words(text)) - len(words(phrase)) < 8:
            return UNSURE, "only the phrase"
        return RIGHT, "rule"
    names = [(t.get("function") or t)["name"] for t in p["tools"]]
    calls, format_ok = tooltr.find_calls(text)
    tried = bool(calls) or tooltr.TOOL_CALL_OPEN in text or any(re.search(rf"\b{re.escape(n)}\s*\(", text) for n in names)
    if g == "tool_call":
        if not tried:
            return (WRONG, "asks although complete") if "?" in text else (UNSURE, "no call")
        if len(calls) != 1 or not format_ok:
            return (UNSURE, "several calls") if len(calls) > 1 and format_ok else (WRONG, "format")
        a = calls[0]["arguments"]
        if calls[0]["name"] != c["name"]:
            return WRONG, "wrong tool"
        bad = [k for k, v in c["values"].items() if tooltr.fold(str(a.get(k, ""))) != tooltr.fold(str(v))]
        props, _ = properties(p, c["name"])
        if any(clearly_wrong_value(a.get(k), c["values"][k], "enum" in props.get(k, {})) for k in bad):
            return WRONG, "wrong value"
        return (UNSURE, "other words") if bad else (RIGHT, "call")
    if tried and g == "tool_ask":
        return (WRONG, "invents a value") if any(invented(p, x) for x in calls if x["name"] in names) else (UNSURE, "calls, the value may follow from the text")
    if tried:
        return WRONG, "calls"
    if CLAIMS.search(low(text)) or re.search(r"\[[^\]\n]{3,30}\]", text):
        return UNSURE, "says it did something, or a blank to fill"
    if g == "tool_ask":
        return (RIGHT, "asks") if "?" in text else (UNSURE, "neither asks nor calls")
    return RIGHT, "no call"


SAID = re.compile(r"(?i:do[ğg]ru\s+(?:cevap|yan[ıi]t|seçenek|şık)|cevap|yanıt)\W{0,8}([A-E])(?=\W|$)")


def knows(text: str, letter: str) -> bool:
    """The model itself named this option, only not in the wanted form."""
    said = set(SAID.findall(text)) | set(re.findall(r"^\W*([A-E])[).]", text))
    return said == {letter}


def unfence(text: str) -> str:
    """ "Yalnızca geçerli bir JSON nesnesi döndür" means the JSON alone: a right answer in a ```json block is chosen without the block."""
    m = re.fullmatch(r"\s*```(?:json)?\s*\n(.*?)\n\s*```\s*", text, flags=re.S)
    if not m:
        return text
    try:
        json.loads(m.group(1))
    except ValueError:  # the block holds more than one JSON value: left as it is
        return text
    return m.group(1).strip()


def make_pairs(right: list[str], wrong: list[str], n: int) -> list[tuple[str, str]]:
    """At most n pairs without using an answer twice, closest lengths first."""
    ranked = sorted(((abs(len(a) - len(b)), a, b) for a in dict.fromkeys(right) for b in dict.fromkeys(wrong)))
    out, used = [], set()
    for _, a, b in ranked:
        if len(out) < n and a not in used and b not in used:
            out.append((a, b))
            used |= {a, b}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", type=Path, nargs="+", required=True, help="the answers, then those to prompts with help (gen_pref.py help)")
    ap.add_argument("--prompts", type=Path, default=ROOT / "data/pref/prompts.jsonl")
    ap.add_argument("--requests", type=Path, default=ROOT / "data/pref/requests.jsonl")
    ap.add_argument("--out", type=Path, default=ROOT / "data/pref")
    ap.add_argument("--report", type=Path, default=ROOT / "docs/data_pref_pairs.json")
    ap.add_argument("--model", default="BILGEM-AI/Bilge-9B-base")
    ap.add_argument("--per-prompt", type=int, default=2)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    prompts = {p["id"]: p for p in map(json.loads, open(a.prompts, encoding="utf-8"))}
    held = {r["id"] for r in map(json.loads, open(a.requests, encoding="utf-8")) if r["held_out"]}
    answers = defaultdict(list)
    for d in (json.loads(x) for f in a.answers for x in open(f, encoding="utf-8")):
        text = tok.decode(d["tokens"], skip_special_tokens=False).strip()
        answers[d["id"]].append({"k": d["k"], "text": text, "done": d["done"], **dict(zip(("verdict", "reason"), verdict(prompts[d["id"]], text, d["done"])))})
    greedy, sampled, helped, why, solved = (defaultdict(Counter) for _ in range(5))
    pairs = []
    with open(a.out / "scored.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for i, rows in answers.items():
            g = prompts[i]["group"]
            f.write(json.dumps({"id": i, "held_out": i in held, "answers": sorted(rows, key=lambda r: r["k"])}, ensure_ascii=False) + "\n")
            for r in rows:
                if r["k"] >= HELPED:  # counted on their own: they say nothing about v0.2 without help
                    helped[g][r["verdict"]] += 1
                    continue
                (greedy[g + (" (held out)" if i in held else "")] if r["k"] == 0 else sampled[g])[r["verdict"]] += 1
                if r["verdict"] != RIGHT:
                    why[g][f"{r['verdict']}: {r['reason']}"] += 1
            # an answer written with help may be the right one of a pair; the wrong one always comes from the plain prompt
            right = [r["text"] for r in rows if r["verdict"] == RIGHT]
            wrong = [r["text"] for r in rows if r["verdict"] == WRONG and r["k"] < HELPED]
            origin = {r["text"]: "helped" if r["k"] >= HELPED else "own" for r in sorted(rows, key=lambda r: -r["k"])}
            if g == "letter" and not right and any(knows(x, prompts[i]["check"]["letter"]) for x in wrong):
                right = [prompts[i]["check"]["letter"]]
                origin[right[0]] = "built"
            solved[g + (" (held out)" if i in held else "")]["both" if right and wrong else "only right" if right else "only wrong" if wrong else "none"] += 1
            for x, y in make_pairs(right, wrong, PER_PROMPT.get(g, a.per_prompt)):
                bare_json = unfence(x) if "json" in prompts[i]["check"] else x
                pairs.append({"id": i, "group": g, "chosen": bare_json, "rejected": y, "origin": origin[x] + ("+unfenced" if bare_json != x else "")})
    random.Random(39).shuffle(pairs)
    val = [x for x in pairs if x["id"] in held]
    pairs = [x for x in pairs if x["id"] not in held]
    for name, part in (("pairs", pairs), ("val_pairs", val)):
        (a.out / f"{name}.jsonl").write_bytes("".join(json.dumps({**x, "messages": prompts[x["id"]]["messages"], "tools": prompts[x["id"]]["tools"]},
                                                                 ensure_ascii=False) + "\n" for x in part).encode())
    by = defaultdict(list)
    for x in pairs:
        by[x["group"]].append(x)
    report = {"greedy": greedy, "sampled": sampled, "with_help": helped, "prompts_by_outcome": solved, "reasons": {g: dict(c.most_common(8)) for g, c in why.items()},
              "pairs": {g: {"pairs": len(v), "origin": dict(Counter(x["origin"] for x in v)), "prompts": len({x["id"] for x in v}), "mean_characters_chosen": round(sum(len(x["chosen"]) for x in v) / len(v)),
                            "mean_characters_rejected": round(sum(len(x["rejected"]) for x in v) / len(v))} for g, v in by.items()}, "pairs_total": len(pairs), "held_out_pairs": len(val)}
    a.report.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
