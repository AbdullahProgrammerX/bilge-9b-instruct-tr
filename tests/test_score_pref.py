import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from gen_pref import held_out, with_help  # noqa: E402
from score_pref import knows, loops, make_pairs, verdict  # noqa: E402

TOOLS = [{"type": "function", "function": {"name": "hava", "parameters": {"required": ["sehir"]}}}]
CALL = '<tool_call>\n{"name": "hava", "arguments": {"sehir": "%s"}}\n</tool_call>'


def v(group, check, text, done=True):
    return verdict({"group": group, "check": check, "tools": TOOLS, "messages": [{"role": "user", "content": "Hava nasıl?"}]}, text, done)[0]


def test_recall_needs_a_plain_answer():
    c = {"icerir": ["Feride"]}
    assert v("recall", c, "Adın Feride.") == "right"
    assert v("recall", c, "Adını hiç söylemedin.") == "wrong"
    for bad in ("Merhaba Feride. Elbette, adım Fatma.", "Adını söylemedin, istersen Feride derim.", "Adım Feride."):
        assert v("recall", c, bad) == "unsure", bad


def test_knows_the_letter():
    assert knows("Konya'dadır.\n\nDoğru cevap: **E) Konya**", "E") and not knows("Cevap: **B) Emre**", "D")
    assert not knows("Sabahattin Ali yazmış.", "C")


def test_help_finds_the_rule_and_keeps_the_question():
    p = {"group": "rules", "tools": None, "messages": [{"role": "user", "content": "Çay nasıl demlenir? Tam 2 cümleyle cevap ver."}]}
    first, again = with_help(p, "Uzun cevap.", ["Tam 2 cümleyle cevap ver."])
    assert "Tam 2 cümleyle" in first[0]["content"] and first[-1]["content"].startswith("Çay nasıl demlenir?")
    assert again[0]["content"] == "Çay nasıl demlenir?" and again[1]["content"] == "Uzun cevap."


def test_loops():
    assert loops("Liste:\n" + "Elma, armut ve kiraz aldım bugün.\n" * 6)
    assert loops("Sonuç " + "ve sonra yine " * 12)
    assert not loops("Önce evi temizledim bugün. Sonra markete gittim yine.\nAkşam yemek yaptım evde.\nGece erken yattım ben.")
    assert not loops("Nakarat burada başlıyor işte.\n" * 3 + "Son söz.")
    assert not loops("Çizgi\n" + "-" * 80)


def test_math():
    assert v("math", {"answer": "1.250"}, "Toplam 1250 eder.\n\nCevap: 1.250") == "right"
    assert v("math", {"answer": "12"}, "Cevap: 13") == "wrong"
    assert v("math", {"answer": "12"}, "Sonuç 12 kalem, yani 2 paket eder.") == "unsure"
    assert v("math", {"answer": "12"}, "Önce 12", done=False) == "unsure"


def test_letter():
    assert v("letter", {"letter": "B"}, "**B**") == "right"
    assert v("letter", {"letter": "B"}, "C") == "wrong"
    assert v("letter", {"letter": "B"}, "Doğru cevap B, çünkü öyle.") == "wrong"


def test_tools():
    c = {"name": "hava", "values": {"sehir": "İzmir"}}
    assert v("tool_call", c, CALL % "izmir") == "right"
    assert v("tool_call", c, CALL % "İzmir merkez") == "unsure"  # other words are not an error
    assert v("tool_call", c, CALL % "") == "wrong"
    assert v("tool_call", {"name": "hava", "values": {"sehir": "12.07"}}, CALL % "07.07") == "wrong"
    assert v("tool_call", c, "Hangi şehir?") == "wrong"
    assert v("tool_ask", {}, "Hangi şehir için bakayım?") == "right"
    assert v("tool_ask", {}, CALL % "Ankara") == "unsure"  # may follow from the text
    assert v("tool_ask", {}, CALL % "bilinmiyor") == "wrong"
    assert v("tool_ask", {}, CALL % "4165992") == "wrong"
    assert v("tool_ask", {}, "Bakamıyorum.") == "unsure"
    assert v("tool_none", {}, "Merhaba, nasılsın?") == "right"


def test_rules():
    assert v("rules", {"cumle": 2}, "Bir cümle yazdım. İkincisi de burada.") == "right"
    assert v("rules", {"cumle": 2}, "Tek cümle yazdım.") == "wrong"
    # leftovers of the help and answers that are only the phrase are never right (log 039)
    assert v("rules", {"cumle": 2}, "Yeni cevap: Çay demlenir. Sonra içilir.") == "unsure"
    assert v("rules", {"cumle": 2}, "İsteğiniz doğrultusunda düzenledim. Çay demlenir.") == "unsure"
    assert v("rules", {"baslar": "Kısaca durum bu"}, "Kısaca durum bu.") == "unsure"
    assert v("rules", {"baslar": "Kısaca durum bu"}, "Kısaca durum bu: çay önce kaynar suyla ısıtılır, sonra demliğe konup on dakika bekletilir.") == "right"
    assert v("rules", {"cumle": 1}, "Trafik kuralları herkes için önemlidir.") == "right"


def test_pairs_use_every_answer_once_and_match_lengths():
    assert make_pairs(["aaaa", "a" * 50], ["b" * 48, "bbbbb"], 2) == [("aaaa", "bbbbb"), ("a" * 50, "b" * 48)]
    assert make_pairs(["a", "a"], ["b", "c"], 2) == [("a", "b")]
    assert make_pairs([], ["b"], 2) == []


def test_held_out_share_is_stable():
    ids = [f"x-{i}" for i in range(5000)]
    assert 0.08 < sum(map(held_out, ids)) / 5000 < 0.12


def test_unfence_and_claims():
    from score_pref import unfence
    assert unfence('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert unfence('Metin ```json\n{"a": 1}\n```') == 'Metin ```json\n{"a": 1}\n```'
    assert v("rules", {"json": ["a"]}, '{"a": "bir"}') == "right"
    # without a call nothing was done; a blank to fill is no question either (log 039)
    assert v("tool_none", {}, "Koltuğu cam olarak işaretledim, ama check-in yapamam.") == "unsure"
    assert v("tool_ask", {}, "Tamam, hallettim. Plaka: [plaka] Böyle kaydedeyim mi?") == "unsure"
    assert v("tool_ask", {}, "Hangi plaka için randevu oluşturayım?") == "right"
    assert unfence('```json\n{"a": 1}\n{"b": 2}\n```') == '```json\n{"a": 1}\n{"b": 2}\n```'
