"""The published Jinja template must give exactly the text the model was trained on."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bilgetr.chat_format import render_text  # noqa: E402


def jinja(messages, tools=None, gen=False):
    from transformers.utils.chat_template_utils import render_jinja_template
    out, _ = render_jinja_template([messages], tools=tools, add_generation_prompt=gen,
                                   chat_template=(ROOT / "bilgetr/chat_template.jinja").read_text(encoding="utf-8"))
    return out[0]


TOOLS = [json.loads(json.dumps(t)) for t in (
    {"type": "function", "function": {"name": "hava", "description": "Şehrin havası <b> & 'tırnak'",
                                      "parameters": {"type": "object", "properties": {"şehir": {"type": "string"}}}}},
    {"type": "function", "function": {"name": "saat", "parameters": {"type": "object", "properties": {}}}})]
CALLS = [{"name": "hava", "arguments": {"şehir": "Iğdır", "gün": 2}}, {"name": "saat", "arguments": {}}]


def test_same_text_as_training():
    for system in ([], [{"role": "system", "content": "Kısa yaz."}]):
        for tools in (None, TOOLS):
            for content in ("", " Bakıyorum. "):
                msgs = system + [{"role": "user", "content": "Iğdır'da hava?\n"}, {"role": "assistant", "content": content, "tool_calls": CALLS},
                                 {"role": "tool", "content": '{"derece": 4}'}, {"role": "assistant", "content": " 4 derece.\n"},
                                 {"role": "user", "content": "Sağ ol"}]
                for gen in (False, True):
                    assert jinja(msgs, tools, gen) == render_text(msgs, tools, gen)
