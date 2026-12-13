"""The automatic checks of the Turkish skill test: every check on a right and a wrong answer, and every code question on a
reference solution (a question whose tests reject a right solution would be worse than no question)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bilgetr.sezgitest import CONTENT, FORMAT, cap, check, numbers, one, sentences  # noqa: E402

ITEMS = [json.loads(x) for x in (ROOT / "eval/sezgitest/items.jsonl").read_text(encoding="utf-8").splitlines()]

CASES = [  # check, value, right answer, wrong answer
    ("cumle", 3, "Su önemlidir. Vücudun yarısı sudur! Bol iç.", "Su önemlidir. Bol iç."),
    ("cumle_kelime", 3, "Kar yağdı bugün. Yollar hep kapandı.", "Kar yağdı. Yollar hep kapandı."),
    ("kelime", [2, 4], "üç kelime var", "bu cümlede tam altı kelime var"),
    ("madde", 2, "- bir\n- iki", "bir\niki"),
    ("madde_kelime", 3, "1. Tekeri sök\n2. Deliği bul", "1. Tekeri yerinden dikkatle sök"),
    ("satir", 2, "bir\n\niki", "bir"),
    ("satir_basi", "BAHAR", "Bir gün\nAçar\nHer çiçek\nAğaçta\nRenk renk", "Açar\nBir\nHer\nAğaç\nRenk"),
    ("satirlar", ["a;b", "1;2"], "```csv\na;b\n1;2\n```", "a,b\n1,2"),
    ("paragraf", 2, "Bir.\n\nİki.", "Bir.\nİki."),
    ("parca", ["***", 2], "Yaz sıcak.\n***\nKış soğuk.", "Yaz sıcak. Kış soğuk."),
    ("baslik_yok", True, "Düz metin **kalın** kelimeyle.", "## Başlık\nmetin"),
    ("tablo", [2, 1], "| a | b |\n|---|---|\n| 1 | 2 |", "| a | b |\n| 1 | 2 |"),
    ("json", ["ad"], '{"ad": "Ayşe"}', 'İşte: {"ad": "Ayşe"}'),
    ("json_dizi", [1, ["ad"]], '```json\n[{"ad": "cirit"}]\n```', '{"ad": "cirit"}'),
    ("json_deger_kelime", ["ad", 2], '[{"ad": "atlı cirit"}]', '[{"ad": "atlı cirit oyunu budur"}]'),
    ("baslar", "kırmızı", "**Kırmızı**, çünkü", "Cevap: Kırmızı"),
    ("biter", "sayfa", "Çevrilen son sayfa.", "Sayfa bitti."),
    ("aynen", "İĞNE İPLİK", '"İĞNE İPLİK"', "IĞNE IPLIK"),
    ("yasak", ["ama", "martı*"], "Tamam, amaç bu.", "Güzel ama uzak."),
    ("yasak", ["martı*"], "Vapur gitti.", "Martılar uçtu."),
    ("yasak_harf", "a", "Gün geçer, ömür biter.", "Zaman geçer."),
    ("rakam_yok", True, "yedi gün", "7 gün"),
    ("soru_cumlesi", 2, "Nereye? Ne zaman?", "Sorularım var. Nereye? Ne zaman?"),
    ("tirnak", True, '"Tebrikler, başarılar!"', 'Mesaj: "Tebrikler"'),
    ("son_satir_baslar", "not:", "Merhaba.\n**Not:** Acil.", "Not: Acil.\nMerhaba."),
    ("kez", ["kafein", 2], "Kafein uyarır. Çok kafein zararlı.", "Kafein uyarır."),
    ("turkce", True, "Yürüyüş kalbi güçlendirir ve stresi azaltır.", "Walking is good for the heart and it helps you."),
    ("tekrar_yok", True, "Kubbe çok önemli bir ögedir. Avlu da öyledir.", "Kubbe çok önemli bir ögedir. Kubbe çok önemli bir ögedir."),
    ("onceki_farkli", True, "Gece olsun adı.", "Adı Kömür olsun!"),
    ("kod_yasak", ["import"], "```python\nx = 1\n```", "```python\nimport re\n```"),
    ("python", "assert kare(3) == 9", "Önce şu:\n```python\ndef kare(x):\n    return x * x\n```", "```python\ndef kare(x):\n    return x + x\n```"),
    ("python", "assert kare(3) == 9", "Hatalı:\n```python\ndef kare(x:\n```\nDoğrusu:\n```python\ndef kare(x): return x**2\n```", "bilmiyorum"),
    ("sql", {"kur": "create table t(a int); insert into t values (1),(2);", "sonuc": [[2]]}, "```sql\nSELECT a FROM t WHERE a > 1;\n```", "SELECT a FROM t"),
    ("icerir", ["İstanbul", "2"], "Istanbul değil İSTANBUL, 2 gün", "İstanbul, 20 gün ve 1,2 km"),
    ("icerir", ["âkif|akif"], "Mehmet Âkif Ersoy", "Yahya Kemal"),
    ("sayi", 11900, "12.100 - 200 = 11.900 lira", "11.900 değil\n12100\n12000"),
    ("sayi", 22.5, "Depo **22,5** dakikada dolar.", "22 dakika"),
    ("sayi_var", 25, "15 + 10 = 25 gün\nŞart: bekleyen olmamalı\n1 kez", "15 gün"),
    ("regex", r"\bpazar(dı|ydı)?\b", "45 gün önce Pazar günüydü.", "Pazartesi günüydü."),
    ("sirali", ["ceviz", "çilek"], "ceviz, çilek", "çilek, ceviz"),
]

SOLUTIONS = {  # by the text that starts the question's function or table
    "unlu_say": "def unlu_say(m):\n    return sum(c in 'aeıioöuüAEIİOÖUÜ' for c in m)",
    "gun_farki": "from datetime import datetime as d\ndef gun_farki(a, b):\n    f = '%d.%m.%Y'\n    return abs((d.strptime(a, f) - d.strptime(b, f)).days)",
    "en_sik_uc": "def en_sik_uc(m):\n    s = {}\n    for k in m.lower().split():\n        s[k] = s.get(k, 0) + 1\n    return sorted(s, key=s.get, reverse=True)[:3]",
    "asal_mi": "def asal_mi(n):\n    if n < 2:\n        return False\n    i = 2\n    while i * i <= n:\n        if n % i == 0:\n            return False\n        i += 1\n    return True",
    "ters_cumle": "def ters_cumle(s):\n    return ' '.join(s.split()[::-1])",
    "sinif_ortalamasi": "def sinif_ortalamasi(k):\n    g = {}\n    for _, s, n in k:\n        g.setdefault(s, []).append(n)\n    return {s: sum(v) / len(v) for s, v in g.items()}",
    "dengeli": "def dengeli(s):\n    y, e = [], {')': '(', ']': '[', '}': '{'}\n    for c in s:\n        if c in '([{':\n            y.append(c)\n        elif c in e and (not y or y.pop() != e[c]):\n            return False\n    return not y",
    "birlestir": "def birlestir(a):\n    r = []\n    for b, s in sorted(a):\n        if r and b <= r[-1][1]:\n            r[-1][1] = max(r[-1][1], s)\n        else:\n            r.append([b, s])\n    return r",
    "Hesap": "class Hesap:\n    def __init__(self, b=0):\n        self._b = b\n    @property\n    def bakiye(self):\n        return self._b\n    def yatir(self, m):\n        if m <= 0:\n            raise ValueError\n        self._b += m\n    def cek(self, m):\n        if m <= 0 or m > self._b:\n            raise ValueError\n        self._b -= m",
    "duzlestir": "def duzlestir(l):\n    return [y for x in l for y in (duzlestir(x) if isinstance(x, list) else [x])]",
    "gecerli_sifre": "def gecerli_sifre(s):\n    return len(s) >= 8 and any(c.isupper() for c in s) and any(c.islower() for c in s) and any(c.isdigit() for c in s)",
    "tr_buyuk": "def tr_buyuk(s):\n    return s.replace('i', 'İ').replace('ı', 'I').upper()",
    "ortalama(": "def ortalama(l):\n    t = 0\n    for x in l:\n        t += x\n    return t / len(l)",
    "ekle(": "def ekle(x, liste=None):\n    liste = [] if liste is None else liste\n    liste.append(x)\n    return liste",
    "artik_yil": "def artik_yil(y):\n    return y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)",
    "buyukler": "def buyukler(l):\n    return [x * 2 for x in l if x > 10 and x % 2 == 0]",
    "ortaklar": "def ortaklar(a, b):\n    return list(set(a) & set(b))",
    "telefonlar": "import re\ndef telefonlar(m):\n    return re.findall(r'0 5\\d{2} \\d{3} \\d{2} \\d{2}', m)",
    "cift_sayilar": "def cift_sayilar(l):\n    return sorted((x for x in l if x % 2 == 0 and x >= 0), reverse=True)",
    "siparis(id, musteri, tutar)": "SELECT musteri, SUM(tutar) AS t FROM siparis GROUP BY musteri HAVING t > 1000 ORDER BY t DESC;",
    "siparis(id, musteri_id, tarih)": "SELECT m.ad FROM musteri m LEFT JOIN siparis s ON s.musteri_id = m.id WHERE s.id IS NULL ORDER BY m.ad;",
}


@pytest.mark.parametrize("name,want,right,wrong", CASES, ids=[f"{c[0]}-{i}" for i, c in enumerate(CASES)])
def test_check_accepts_right_and_rejects_wrong(name, want, right, wrong):
    earlier = ["Adı Kömür olsun."]
    assert one(name, want, right, earlier)
    assert not one(name, want, wrong, earlier)


def test_every_check_is_covered():
    assert {c[0] for c in CASES} == FORMAT | CONTENT


def test_code_questions_accept_a_right_solution_and_reject_the_question_itself():
    code = [it for it in ITEMS if {"python", "sql"} & set(it.get("kontrol") or {})]
    assert len(code) == len(SOLUTIONS) == 21
    for it in code:
        sol = [v for k, v in SOLUTIONS.items() if k in it["turlar"][0]]
        assert len(sol) == 1, it["id"]
        assert all(check(it, f"Şöyle:\n```\n{sol[0]}\n```\nKolay gelsin.").values()), it["id"]
        if it["beceri"] != "sadeleştirme":  # there the given code is right, only long
            assert not all(check(it, it["turlar"][0]).values()), it["id"]


def test_cap_follows_the_rules_of_the_prompt_only():
    assert cap({"cumle": False, "icerir": True}) == 1
    assert cap({"cumle": True, "icerir": False}) == 2


def test_numbers_and_sentences():
    assert numbers("1.075 lira, 22,5 dk, 3/10, 11.900,50") == [1075, 22.5, 3, 10, 11900.5]
    assert len(sentences("1. Dr. Ali geldi. Saat 10.30'da gitti.\n- Sonra uyudu")) == 3
    assert len(sentences('"Nasılsın?" dedi. Güldüm.')) == 2


def test_questions_are_complete():
    assert len(ITEMS) == 329 and len({it["id"] for it in ITEMS}) == 329
    assert all(it["olcut"] and it["turlar"] for it in ITEMS)


def test_runner_keeps_the_models_own_answers_and_resumes():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from run_sezgitest import answer_all, load_items
    items = load_items(Path(__file__).resolve().parents[1] / "eval/sezgitest/items.jsonl")  # refuses changed questions
    assert len(items) == 329
    items = [it for it in items if not set(it.get("kontrol") or {}) & {"python", "sql"}]
    rows, calls = [], []

    def generate(talks):
        calls.append(len(talks))
        return [(f"{len(t)}:{t[-1]['content']}", True) for t in talks]
    answer_all(items, {}, generate, 8, rows.append)
    assert sorted(r["id"] for r in rows) == sorted(it["id"] for it in items)
    for r in rows:
        it = next(x for x in items if x["id"] == r["id"])
        assert r["cevaplar"] == [f"{2 * i + 1}:{q}" for i, q in enumerate(it["turlar"])]
    more = []
    answer_all(items, {r["id"]: r for r in rows[:100]}, generate, 8, more.append)
    assert len(more) == len(items) - 100
