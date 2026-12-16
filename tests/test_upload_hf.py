import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from upload_hf import BASE, adapter_config, cards  # noqa: E402


def test_cards_have_no_placeholders_and_link_each_other():
    texts = cards(ROOT / "docs")
    assert texts["README.md"].startswith("---\nlicense: other")
    assert "](MODEL_KARTI.md)" in texts["README.md"] and "](README.md)" in texts["MODEL_KARTI.md"]
    assert "Built with Bilge" in texts["README.md"] and "Bilge ile geliştirilmiştir" in texts["MODEL_KARTI.md"]
    assert "65c49a2" in texts["gguf/README.md"]


def test_adapter_config_names_the_hub_base(tmp_path):
    (tmp_path / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "/root/.cache/x", "r": 64}))
    cfg = json.loads(adapter_config(tmp_path))
    assert cfg == {"base_model_name_or_path": BASE, "r": 64}


def test_cards_point_to_the_renamed_hub_account():
    for text in cards(ROOT / "docs").values():
        assert "huggingface.co/AbdullahProgrammerX" not in text and "AbdullahProgrammerX/Sezgi" not in text
        assert "abdullahdogan/Sezgi-Bilge-9B-Instruct-TR" in text
