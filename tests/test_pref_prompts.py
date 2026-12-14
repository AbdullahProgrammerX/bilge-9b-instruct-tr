import json
import random
import sys
from pathlib import Path

import pytest

pytest.importorskip("pandas")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import build_pref_prompts as B  # noqa: E402
from bilgetr.sezgitest import check  # noqa: E402


def test_one_option_block():
    assert B.single_question("Soru?\nA) bir\nB) iki\nC) üç")
    assert not B.single_question("1?\nA) bir\nB) iki\nC) üç\n2?\nA) bir\nB) iki\nC) üç")


def test_answer_letter():
    assert B.answer_letter("Doğru cevap: **D) Trabzon**") == "D"
    assert B.answer_letter("C) Grönland") == "C"
    assert B.answer_letter("Doğru cevap: A. Yanıt: B") is None
    assert B.answer_letter("Cevap Ankara") is None


def test_every_rule_can_be_checked():
    rng = random.Random(0)
    for _ in range(300):
        text, spec = B.rule(rng)
        assert text and set(check({"kontrol": spec}, "Bir cevap.")) == set(spec)


def test_value_came_later():
    tool = {"function": {"name": "ev", "parameters": {"required": ["sehir"]}}}
    call = {"role": "assistant", "tool_calls": [{"function": {"name": "ev", "arguments": json.dumps({"sehir": "Bursa"})}}]}

    def turns(first, second):
        return [{"role": "user", "content": first}, {"role": "assistant", "content": "?"}, {"role": "user", "content": second}, call]
    assert B.value_came_later({"tools": [tool]}, turns("Ev bak", "Bursa"))
    assert not B.value_came_later({"tools": [tool]}, turns("Bursa'da ev bak", "Evet, Bursa"))
