import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "check_docs", Path(__file__).resolve().parent.parent / "scripts" / "check_docs.py")
check_docs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_docs)


def test_github_slug():
    assert check_docs.github_slug("## 001 · License, naming and landscape audit"[3:]) == \
        "001--license-naming-and-landscape-audit"
    assert check_docs.github_slug("008 · Kaggle'da pilot denemeleri: altyapı") == \
        "008--kaggleda-pilot-denemeleri-altyapı"
    assert check_docs.github_slug("009 · 2×T4 üzerinde") == "009--2t4-üzerinde"


def test_docs_consistent():
    assert check_docs.check() == []
