"""Automatic checks of the Turkish skill test (eval/sezgitest, log 030).

check(item, answer, earlier) returns {name of the check: passed}. Checks of FORMAT are strict rules of the prompt: if one
fails, the answer can get 1 point at most. The others look for the expected content and only warn the judge, because a right
answer can be worded in a way they do not know.

"python" and "sql" run code written by a model. Use them only on a machine that may be thrown away (Colab, Kaggle).
"""
from __future__ import annotations

import difflib
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile

FORMAT = {"cumle", "kelime", "madde", "madde_kelime", "satir", "paragraf", "tablo", "json", "json_dizi", "json_deger_kelime", "baslar",
          "biter", "aynen", "yasak", "yasak_harf", "rakam_yok", "soru_cumlesi", "tirnak", "son_satir_baslar", "satir_basi",
          "cumle_kelime", "satirlar", "kez", "parca", "baslik_yok", "turkce", "tekrar_yok", "onceki_farkli", "python", "sql", "kod_yasak"}
CONTENT = {"icerir", "sayi", "sayi_var", "regex", "sirali"}

BULLET = re.compile(r"^\s*(?:[-*•–]|\d+[.)])\s+")
MARK = re.compile(r"[*_`#>]+")
ABBR = re.compile(r"\b(Dr|Prof|Doç|Av|Sn|vb|vs|örn|Örn|M\.Ö|M\.S|Hz|No|Cad|Sok|T\.C)\.")
QUOTES = "\"“”„«»'‘’"
ENGLISH = set("the and is are of to in that this with for you your it can was were have has not from they".split())


def low(s: str) -> str:
    """Lower case by Turkish rules, without circumflexes (kâğıt = kağıt)."""
    return s.replace("İ", "i").replace("I", "ı").lower().translate(str.maketrans("âîû", "aiu"))


def has(text: str, needle: str) -> bool:
    """Alternatives are separated by |. Numbers must stand alone: 2 is not in 20 or 1,2."""
    for n in needle.split("|"):
        if re.fullmatch(r"[\d.,:/]+", n):
            if re.search(rf"(?<!\d)(?<!\d[.,]){re.escape(n)}(?![.,]?\d)", text):
                return True
        elif low(n) in low(text) or n.lower() in text.lower():
            return True
    return False


def words(s: str) -> list[str]:
    return [w for w in s.split() if any(c.isalnum() for c in w)]


def lines(s: str) -> list[str]:
    return [x.strip() for x in s.splitlines() if x.strip()]


def sentences(s: str) -> list[str]:
    """Sentences of every line; a line without a closing mark counts as one sentence."""
    out = []
    for line in lines(s):
        line = ABBR.sub(r"\1", MARK.sub("", BULLET.sub("", line)))
        out += [x for x in re.split(rf"(?<=[.!?…])[{QUOTES})]*\s+(?=[{QUOTES}(]?[A-ZÇĞİÖŞÜ0-9])", line) if words(x)]
    return out


def numbers(s: str) -> list[float]:
    """Numbers in Turkish or English notation: 1.075 = 1075, 22,5 = 22.5."""
    out = []
    for x in re.findall(r"\d+(?:[.,]\d+)*", s):
        if re.fullmatch(r"\d{1,3}(?:\.\d{3})+(?:,\d+)?", x):
            x = x.replace(".", "").replace(",", ".")
        elif re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?", x):
            x = x.replace(",", "")
        else:
            x = x.replace(",", ".")
        try:
            out.append(float(x))
        except ValueError:
            pass
    return out


def within(n: int, want) -> bool:
    return n == want if isinstance(want, int) else want[0] <= n <= want[1]


def bare(s: str) -> str:
    return re.sub(r"^[^\w]+|[^\w]+$", "", low(MARK.sub("", s)))


def blocks(s: str, lang: str = "") -> list[str]:
    """Fenced code blocks of one language (a block without a name counts too), or the whole text without any fence."""
    found = re.findall(r"```([^\n`]*)\n(.*?)(?:```|\Z)", s, flags=re.S)
    if not found:
        return [s]
    return [b for tag, b in found if not lang or not tag.strip() or lang in tag.lower()] or [b for _, b in found]


def load_json(s: str):
    try:
        return json.loads(blocks(s)[0] if s.strip().startswith("```") else s)
    except ValueError:
        return None


def table(s: str, cols: int, rows: int | None) -> bool:
    rowsets = [[c.strip() for c in x.strip("|").split("|")] for x in lines(s) if x.startswith("|") and x.endswith("|")]
    ruler = [i for i, r in enumerate(rowsets) if all(re.fullmatch(r":?-+:?", c) for c in r)]
    return ruler == [1] and all(len(r) == cols for r in rowsets) and len(rowsets) > 2 and rows in (None, len(rowsets) - 2)


def in_order(s: str, names: list[str]) -> bool:
    pos = [low(s).find(low(n)) for n in names]
    return -1 not in pos and pos == sorted(pos)


def forbidden(s: str, terms: list[str]) -> bool:
    """Whole words; a term that ends with * also matches its suffixed forms."""
    return any(re.search(r"(?<!\w)" + re.escape(low(t).rstrip("*")) + ("" if t.endswith("*") else r"(?!\w)"), low(s)) for t in terms)


def turkish(s: str) -> bool:
    w = [bare(x) for x in words(s)]
    foreign = re.search(r"[Ͱ-ۿ぀-ヿ一-鿿가-힯]", s)
    return not foreign and sum(x in ENGLISH for x in w) < max(2, 0.03 * len(w))


def run_python(answer: str, tests: str, timeout: float = 15) -> bool:
    """The tests pass with all code blocks together or with one of them (some answers repeat the faulty code first)."""
    found = blocks(answer, "py")
    for code in dict.fromkeys(["\n\n".join(found), *reversed(found)]):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "t.py")
            with open(path, "w", encoding="utf-8") as f:
                f.write(code + "\n\n" + tests + "\nprint('SEZGITEST_OK')\n")
            try:
                r = subprocess.run([sys.executable, "-I", path], cwd=d, capture_output=True, timeout=timeout, stdin=subprocess.DEVNULL)
            except subprocess.TimeoutExpired:
                continue
        if r.returncode == 0 and r.stdout.rstrip().endswith(b"SEZGITEST_OK"):
            return True
    return False


def run_sql(answer: str, spec: dict) -> bool:
    for code in blocks(answer, "sql"):
        db = sqlite3.connect(":memory:")
        try:
            db.executescript(spec["kur"])
            start = re.search(r"\b(select|with)\b", code, flags=re.I)
            got = db.execute(code[start.start():].strip().rstrip(";") if start else "").fetchall()
            if [list(r) for r in got] == spec["sonuc"]:
                return True
        except (sqlite3.Error, sqlite3.Warning):
            pass
        finally:
            db.close()
    return False


def one(name: str, want, s: str, earlier: list[str]) -> bool:
    items = [x for x in lines(s) if BULLET.match(x)]
    match name:
        case "cumle":
            return within(len(sentences(s)), want)
        case "cumle_kelime":
            return all(len(words(x)) == want for x in sentences(s))
        case "kelime":
            return within(len(words(s)), want)
        case "madde":
            return within(len(items), want)
        case "madde_kelime":
            return all(len(words(BULLET.sub("", x))) <= want for x in items)
        case "satir":
            return within(len(lines(s)), want)
        case "satir_basi":
            return "".join(bare(x)[:1] for x in lines(s)) == low(want)
        case "satirlar":
            return [x.replace("; ", ";") for x in lines(blocks(s)[0])] == want
        case "paragraf":
            return len([x for x in re.split(r"\n\s*\n", s.strip()) if x.strip()]) == want
        case "parca":
            return len([x for x in s.split(want[0]) if words(x)]) == want[1] and s.count(want[0]) == want[1] - 1
        case "baslik_yok":
            return not any(re.match(r"#{1,6}\s", x) or re.fullmatch(r"\*\*[^*]+\*\*:?", x) for x in lines(s))
        case "tablo":
            return table(s, *want)
        case "json":
            d = load_json(s)
            return isinstance(d, dict) and list(d) == want
        case "json_dizi":
            d = load_json(s)
            return isinstance(d, list) and len(d) == want[0] and all(isinstance(x, dict) and set(x) == set(want[1]) for x in d)
        case "json_deger_kelime":
            d = load_json(s)
            return isinstance(d, list) and all(len(words(str(x.get(want[0], "")))) <= want[1] for x in d if isinstance(x, dict))
        case "baslar":
            return bare(s).startswith(bare(want))
        case "biter":
            return bare(s).endswith(bare(want))
        case "aynen":
            return s.strip().strip(QUOTES + ". ") == want
        case "son_satir_baslar":
            return bool(lines(s)) and bare(lines(s)[-1]).startswith(bare(want))
        case "tirnak":
            t = s.strip()
            return len(t) > 2 and t[0] in "\"“«" and t[-1] in "\"”»" and not any(c in "\"“”«»" for c in t[1:-1])
        case "yasak":
            return not forbidden(s, want)
        case "yasak_harf":
            return want not in low(s)
        case "rakam_yok":
            return not re.search(r"\d", s)
        case "kez":
            return low(s).count(low(want[0])) == want[1]
        case "soru_cumlesi":
            return s.count("?") == want and all(x.rstrip(QUOTES + " ").endswith("?") for x in sentences(s))
        case "turkce":
            return turkish(s)
        case "tekrar_yok":
            x = [low(v) for v in sentences(s) if len(words(v)) >= 4]
            return len(x) == len(set(x))
        case "onceki_farkli":
            return all(difflib.SequenceMatcher(None, low(e), low(s), autojunk=False).ratio() < 0.9 for e in earlier)
        case "python":
            return run_python(s, want)
        case "sql":
            return run_sql(s, want)
        case "kod_yasak":
            return not any(re.search(rf"\b{re.escape(t)}\b", b) for b in blocks(s, "py") for t in want)
        case "icerir":
            return all(has(s, str(n)) for n in want)
        case "sayi":  # the result is expected in one of the last two lines with a number
            return any(abs(v - want) < 1e-6 for x in [x for x in lines(s) if re.search(r"\d", x)][-2:] for v in numbers(x))
        case "sayi_var":
            return any(abs(v - want) < 1e-6 for v in numbers(s))
        case "regex":
            return bool(re.search(want, low(s)))
        case "sirali":
            return in_order(s, want)
    raise KeyError(name)


def check(item: dict, answer: str, earlier: list[str] = ()) -> dict[str, bool]:
    return {k: one(k, v, answer, list(earlier)) for k, v in (item.get("kontrol") or {}).items()}


def cap(results: dict[str, bool]) -> int:
    """The highest score that the rules of the prompt allow."""
    return 1 if any(not ok for k, ok in results.items() if k in FORMAT) else 2
