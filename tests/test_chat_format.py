"""Checks for bilgetr/chat_format.py.

Run: python -m pytest tests/ -q
The tokenizer test needs access to the gated BILGEM-AI/Bilge-9B-base repo and is skipped otherwise.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bilgetr.chat_format import parse_tool_calls, render_text, tokenize_conversation  # noqa: E402

TOOLS = [{"type": "function", "function": {
    "name": "kargo_takip", "description": "Kargo durumunu sorgular.",
    "parameters": {"type": "object", "properties": {"takip_no": {"type": "string"}}, "required": ["takip_no"]}}}]

CONV = [
    {"role": "user", "content": "Kargom nerede? Takip no 123."},
    {"role": "assistant", "content": "", "tool_calls": [{"name": "kargo_takip", "arguments": {"takip_no": "123"}}]},
    {"role": "tool", "content": '{"durum": "Dağıtımda"}'},
    {"role": "assistant", "content": "Kargonuz dağıtımda."},
]


def test_render_roundtrip():
    text = render_text(CONV, TOOLS)
    assert text.startswith("<|im_start|>system\n")
    assert '<tool_call>\n{"name": "kargo_takip", "arguments": {"takip_no": "123"}}\n</tool_call><|im_end|>' in text
    assert "<|im_start|>tool\n" in text
    assert text.endswith("Kargonuz dağıtımda.<|im_end|>\n")
    first_reply = text.split("<|im_start|>assistant\n")[1]
    assert parse_tool_calls(first_reply) == [{"name": "kargo_takip", "arguments": {"takip_no": "123"}}]


def test_no_system_without_tools():
    text = render_text(CONV[:1] + [{"role": "assistant", "content": "Merhaba"}])
    assert text.startswith("<|im_start|>user\n")


def test_generation_prompt():
    assert render_text(CONV[:1], add_generation_prompt=True).endswith("<|im_start|>assistant\n")


@pytest.fixture(scope="module")
def tok():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained("BILGEM-AI/Bilge-9B-base")
    except Exception as e:  # gated / offline
        pytest.skip(f"tokenizer unavailable: {e}")


def test_tokenize_masks_and_bos(tok):
    out = tokenize_conversation(tok, CONV, TOOLS)
    ids, labels = out["input_ids"], out["labels"]
    im_start, im_end = tok.convert_tokens_to_ids("<|im_start|>"), tok.convert_tokens_to_ids("<|im_end|>")
    tc_open, tc_close = tok.convert_tokens_to_ids("<tool_call>"), tok.convert_tokens_to_ids("</tool_call>")
    assert ids[0] == im_start and ids[1] != im_start, "BOS must not be doubled"
    # tokenizing segment by segment must equal tokenizing the whole text
    assert ids == tok(render_text(CONV, TOOLS), add_special_tokens=False)["input_ids"]
    trained = [t for t, l in zip(ids, labels) if l != -100]
    # exactly the two assistant replies are trained, each ending with <|im_end|>
    assert trained.count(im_end) == 2
    assert tc_open in trained and tc_close in trained
    assert im_start not in trained
    # the <tool_call> special tokens are single tokens, also inside the system prompt text
    assert ids.count(tc_open) >= 1
