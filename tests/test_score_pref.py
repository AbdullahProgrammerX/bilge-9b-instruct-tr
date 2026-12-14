import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from gen_pref import held_out  # noqa: E402
from score_pref import loops, make_pairs, verdict  # noqa: E402

TOOLS = [{"type": "function", "function": {"name": "hava", "parameters": {"required": ["sehir"]}}}]
CALL = '<tool_call>\n{"name": "hava", "arguments": {"sehir": "%s"}}\n</tool_call>'


def v(group, check, text, done=True):
    return verdict({"group": group, "check": check, "tools": TOOLS}, text, done)[0]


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
    assert v("tool_call", c, CALL % "Ankara") == "wrong"
    assert v("tool_call", c, "Hangi şehir?") == "wrong"
    assert v("tool_ask", {}, "Hangi şehir için bakayım?") == "right"
    assert v("tool_ask", {}, CALL % "Ankara") == "wrong"
    assert v("tool_ask", {}, "Bakamıyorum.") == "unsure"
    assert v("tool_none", {}, "Merhaba, nasılsın?") == "right"


def test_rules():
    assert v("rules", {"cumle": 2}, "Bir cümle yazdım. İkincisi de burada.") == "right"
    assert v("rules", {"cumle": 2}, "Tek cümle yazdım.") == "wrong"


def test_pairs_use_every_answer_once_and_match_lengths():
    assert make_pairs(["aaaa", "a" * 50], ["b" * 48, "bbbbb"], 2) == [("aaaa", "bbbbb"), ("a" * 50, "b" * 48)]
    assert make_pairs(["a", "a"], ["b", "c"], 2) == [("a", "b")]
    assert make_pairs([], ["b"], 2) == []


def test_held_out_share_is_stable():
    ids = [f"x-{i}" for i in range(5000)]
    assert 0.08 < sum(map(held_out, ids)) / 5000 < 0.12
