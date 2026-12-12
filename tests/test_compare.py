import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compare_evals import first_answer, mcnemar, paired  # noqa: E402


def test_mcnemar_exact():
    assert mcnemar(0, 0) == 1.0
    assert mcnemar(5, 5) == 1.0
    assert abs(mcnemar(0, 5) - 2 / 32) < 1e-12
    assert mcnemar(2, 9) == mcnemar(9, 2)


def test_paired_difference():
    r = paired([True, True, False, True], [True, False, False, False])
    assert (r["only_first"], r["only_second"], r["diff"]) == (2, 0, 0.5)


def test_first_answer_ignores_run_on_text():
    assert first_answer("3+4=7\nCevap: **7**\n\nYeni soru ... Cevap: 12") == 7
    assert first_answer("sonuç 9") == 9
