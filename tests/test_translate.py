import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from translate_gsm8k import EXAMPLE, numbers, problem_of, split_answer  # noqa: E402


def test_numbers_ignore_the_notation_only():
    assert numbers("1,200.50 and 4.00") == numbers("1.200,50 ve 4")
    assert numbers("1,000") != numbers("1")
    assert numbers("3 and 3") != numbers("3")


def test_the_example_in_the_prompt_is_acceptable():
    en, tr = EXAMPLE
    assert problem_of(en["problem"], en["solution"], tr["soru"], tr["cozum"]) is None


def test_bad_translations_are_caught():
    en, tr = EXAMPLE
    bad = lambda **k: problem_of(en["problem"], en["solution"], *{**tr, **k}.values())
    assert bad(soru=tr["soru"].replace("3 paket", "4 paket")) == "question_numbers"
    assert bad(cozum=tr["cozum"] + " 12 kalem.") == "solution_numbers"
    assert bad(soru=tr["soru"].replace("Her pakette", "Each pakette")) == "english_words"


def test_split_answer():
    assert split_answer("2*3=<<2*3=6>>6\n#### 6") == ("2*3=6", "6")
