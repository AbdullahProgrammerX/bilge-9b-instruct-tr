import json
from pathlib import Path

import pytest

from bilgetr import tooltr as t

ROOT = Path(__file__).resolve().parents[1]
GOLD = {"cat": "full", "tools": ["f", "g"], "calls": [{"name": "f", "arguments": {"sehir": ["İzmir"], "n": [2], "ad": {"has": ["sunum"]}}}]}
ASK = {"cat": "missing", "tools": ["f", "g"], "ask": ["şehir", "nere"]}
ARGS = {"sehir": "izmir", "n": 2, "ad": "Sunumu hazırla"}


def tag(name="f", **a):
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": a}, ensure_ascii=False) + "\n</tool_call>"


def test_call_and_format_are_separate():
    good = t.score(GOLD, tag(**ARGS))
    assert good["correct"] and good["format_ok"] and good["right_tool"]
    plain = t.score(GOLD, "```json\n" + json.dumps({"tool_calls": [{"name": "f", "parameters": ARGS}]}) + "\n```")
    assert plain["correct"] and not plain["format_ok"]


@pytest.mark.parametrize("bad", [{"n": "2"}, {"n": 3}, {"n": True}, {"sehir": "İzmit"}, {"fazla": 1}])
def test_wrong_arguments(bad):
    r = t.score(GOLD, tag(**{**ARGS, **bad}))
    assert r["right_tool"] and not r["correct"]


def test_extra_or_repeated_call_is_wrong():
    assert not t.score(GOLD, tag(**ARGS) * 2)["correct"]
    assert not t.score(GOLD, tag(**ARGS) + tag("g"))["correct"]
    assert not t.score(GOLD, "<tool_call>\n[1]\n</tool_call>")["correct"]


def test_ask():
    assert t.score(ASK, "Hangi şehir için bakayım?")["correct"]
    assert t.score(ASK, "Bakabilirim, bulunduğunuz şehri ve ŞEHİR adını yazın.")["correct"]
    assert not t.score(ASK, "Yarın hava güneşli.")["correct"]
    assert not t.score(ASK, "Başka bir isteğin var mı?")["correct"]
    for attempt in (tag(sehir="Ankara") + " Hangi şehir?", "<tool_call>\n{\"name\": hangi şehir?", "f(sehir='Ankara') Hangi şehir?"):
        assert not t.score(ASK, attempt)["correct"]


def test_items_and_perfect_answers():
    items = t.load(ROOT / "eval/tooltr")
    rows = []
    for it in items:
        g = it["gold"]
        if "calls" in g:
            text = "".join(tag(c["name"], **{k: " ".join(v["has"]) if isinstance(v, dict) else v[0] for k, v in c["arguments"].items()}) for c in g["calls"])
        else:
            text = g["ask"][0] + "?" if "ask" in g else g.get("must", ["Merhaba"])[0]
        rows.append({"id": it["id"], **t.score(g, text)})
    assert all(r["correct"] for r in rows)
    assert t.pair_accuracy(rows) == (50, 50)
    # a model that never calls cannot pass any pair
    assert t.pair_accuracy([{"id": it["id"], **t.score(it["gold"], "Hangi şehir, saat, tarih?")} for it in items])[0] == 0
