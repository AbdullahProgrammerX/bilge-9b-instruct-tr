"""ChatML rendering and assistant-only label masking for Bilge-9B-base.

The same module is used by the data pipeline (validation, statistics) and by the
training notebook, so the format the model is trained on is defined in exactly one place.
See docs/CHAT_TEMPLATE.md for the design.

Canonical record format (one JSON object per line in data/processed/*.jsonl):

    {
      "id": "marul-000123",
      "source": "marul",
      "tools": [ {"type": "function", "function": {...json schema...}} ] | null,
      "messages": [
        {"role": "system" | "user" | "assistant" | "tool",
         "content": "...",
         "tool_calls": [{"name": "...", "arguments": {...}}]   # assistant only, optional
        }, ...
      ]
    }
"""
from __future__ import annotations

import json
from typing import Any

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
TOOL_CALL_OPEN = "<tool_call>"
TOOL_CALL_CLOSE = "</tool_call>"

DEFAULT_TOOL_SYSTEM = "Sen yardımsever bir Türkçe yapay zeka asistanısın."

TOOLS_HEADER = (
    "# Araçlar\n\n"
    "Kullanıcıya yardım etmek için aşağıdaki fonksiyonları çağırabilirsin. "
    "Fonksiyon imzaları <tools></tools> etiketleri arasında JSON şeması olarak verilmiştir.\n\n"
    "<tools>\n{tools}\n</tools>\n\n"
    "Bir fonksiyon çağırmak için her çağrıyı ayrı bir <tool_call></tool_call> bloğu içinde, "
    'şu biçimde bir JSON nesnesi olarak yaz:\n<tool_call>\n{{"name": <fonksiyon-adı>, "arguments": <argümanlar>}}\n</tool_call>\n'
    "Gerekli bir bilgi eksikse çağrı yapmadan önce kullanıcıya sor. "
    "Uygun bir fonksiyon yoksa ya da çağrı gerekmiyorsa doğrudan yanıt ver."
)


def _dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False)


def render_system(system: str | None, tools: list[dict] | None) -> str | None:
    """Return the system prompt text, with the tool section appended when tools exist."""
    if not tools:
        return system
    tool_lines = "\n".join(_dumps(t) for t in tools)
    section = TOOLS_HEADER.format(tools=tool_lines)
    base = system if system else DEFAULT_TOOL_SYSTEM
    return f"{base}\n\n{section}"


def render_assistant(msg: dict) -> str:
    parts = []
    content = (msg.get("content") or "").strip()
    if content:
        parts.append(content)
    for call in msg.get("tool_calls") or []:
        payload = _dumps({"name": call["name"], "arguments": call["arguments"]})
        parts.append(f"{TOOL_CALL_OPEN}\n{payload}\n{TOOL_CALL_CLOSE}")
    return "\n".join(parts)


def render_segments(messages: list[dict], tools: list[dict] | None = None) -> list[tuple[str, bool]]:
    """Render a conversation as (text, is_trained) segments.

    Only the assistant reply bodies plus their closing <|im_end|> are trained.
    The leading "<|im_start|>assistant\\n" header is part of the prompt (not trained),
    which is what the model sees at inference time as the generation prompt.
    """
    msgs = list(messages)
    system = None
    if msgs and msgs[0]["role"] == "system":
        system = msgs[0]["content"]
        msgs = msgs[1:]
    system = render_system(system, tools)

    segs: list[tuple[str, bool]] = []
    if system:
        segs.append((f"{IM_START}system\n{system}{IM_END}\n", False))
    for m in msgs:
        role = m["role"]
        if role == "assistant":
            segs.append((f"{IM_START}assistant\n", False))
            segs.append((f"{render_assistant(m)}{IM_END}", True))
            segs.append(("\n", False))
        elif role in ("user", "tool"):
            segs.append((f"{IM_START}{role}\n{m['content']}{IM_END}\n", False))
        else:
            raise ValueError(f"unexpected role {role!r}")
    return segs


def render_text(messages: list[dict], tools: list[dict] | None = None, add_generation_prompt: bool = False) -> str:
    text = "".join(t for t, _ in render_segments(messages, tools))
    if add_generation_prompt:
        text += f"{IM_START}assistant\n"
    return text


def tokenize_conversation(tokenizer, messages: list[dict], tools: list[dict] | None = None,
                          max_len: int | None = None) -> dict:
    """Tokenize with assistant-only labels (-100 elsewhere).

    add_special_tokens=False is essential: the Bilge tokenizer auto-adds <|im_start|> as BOS,
    which would double the first <|im_start|> of the template.
    """
    input_ids: list[int] = []
    labels: list[int] = []
    for text, trained in render_segments(messages, tools):
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        input_ids.extend(ids)
        labels.extend(ids if trained else [-100] * len(ids))
    if max_len is not None:
        input_ids, labels = input_ids[:max_len], labels[:max_len]
    return {"input_ids": input_ids, "labels": labels, "attention_mask": [1] * len(input_ids)}


def parse_tool_calls(text: str) -> list[dict]:
    """Extract tool calls from generated assistant text (used by evaluation)."""
    calls = []
    start = 0
    while True:
        i = text.find(TOOL_CALL_OPEN, start)
        if i < 0:
            break
        j = text.find(TOOL_CALL_CLOSE, i)
        if j < 0:
            break
        body = text[i + len(TOOL_CALL_OPEN):j].strip()
        try:
            obj = json.loads(body)
            if not isinstance(obj, dict):
                raise ValueError("tool call is not a JSON object")
            calls.append({"name": obj.get("name"), "arguments": obj.get("arguments", {})})
        except ValueError:  # includes JSONDecodeError
            calls.append({"name": None, "arguments": None, "raw": body})
        start = j + len(TOOL_CALL_CLOSE)
    return calls
