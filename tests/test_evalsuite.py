import json

import pytest

from bilgetr import evalsuite as e


@pytest.mark.parametrize("s,v", [("1.250", 1250), ("1,450,000", 1450000), ("3,5", 3.5), ("3.5", 3.5), ("-3", -3),
                                 ("1.250,50", 1250.5), ("0.125", 0.125), ("70", 70)])
def test_to_number(s, v):
    assert e.to_number(s) == v


def test_extract_answer():
    assert e.extract_answer("32 − 12 = 20\nCevap: 20") == 20
    assert e.extract_answer("**Cevap: 1.250 TL**") == 1250
    assert e.extract_answer("Yani sınıfta **20 erkek** vardır.") == 20
    assert e.extract_answer("bilmiyorum") is None


def test_gsm8k_gold_thousands():
    assert e.score_generation("gsm8k", "276,000", "Cevap: 276000")["correct"]
    assert not e.score_generation("gsm8k", "70", "Cevap: 7")["correct"]


def _call(**a):
    return "<tool_call>\n" + json.dumps({"name": "f", "arguments": a}) + "\n</tool_call>"


def test_tools():
    gold = [{"name": "f", "arguments": {"x": 1, "y": "a"}}]
    ok = e.score_generation("tools", gold, _call(y="a", x=1.0))
    assert ok["correct"] and ok["extra_calls"] == 0
    twice = e.score_generation("tools", gold, _call(x=1, y="a") * 2)
    assert not twice["correct"] and twice["extra_calls"] == 1
    assert not e.score_generation("tools", gold, _call(x=True, y="a"))["correct"]
    assert not e.score_generation("tools", gold, _call(x=2, y="a"))["correct"]
    assert not e.score_generation("tools", gold, "Bilmiyorum")["valid_json"]
    assert not e.score_generation("tools", gold, "<tool_call>\n[1]\n</tool_call>")["correct"]
