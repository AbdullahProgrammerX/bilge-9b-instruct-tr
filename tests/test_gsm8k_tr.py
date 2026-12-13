import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_gsm8k_tr import fault, turkish_result  # noqa: E402


def test_faults():
    assert fault("Problemi 1,5 dakikada cevaplayebiliyorsa") == "wrong_suffix"
    assert fault("İneklerin ve inekların sayısı") == "misspelled_word"
    assert fault("Araba galon başına 50 mil yakmaktadır.") == "burns_miles"
    assert fault("Günde 50 mil koşabiliyor, yiyebilir, görebilir, okuyabilir, götürebilir.") is None


def test_result_is_written_as_in_the_solution():
    assert turkish_result("1350", "450 x 3 = 1.350 dakika.") == "1.350"
    assert turkish_result("1350", "450 x 3 = 1350 dakika.") == "1350"
    assert turkish_result("1,350", "") == "1.350"
    assert turkish_result("2.5", "5 / 2 = 2,5") == "2,5"
    assert turkish_result("-7", "3 - 10 = -7") == "-7"
