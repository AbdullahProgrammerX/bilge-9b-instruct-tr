"""Trainable rows for the special tokens that Bilge-9B-base never learned (<tool_call>, </tool_call>).

Why (research log 011): in the pilot, the rows were mean-initialized but stayed frozen, because LoRA
does not touch embed_tokens or lm_head. The adapter then wrote a perfect tool-call JSON without the
<tool_call> tags, since a frozen mean row cannot win the argmax.

PEFT's `trainable_token_indices` would also train them. But it rebuilds the full 144k x 4096 weight on
every forward, and its dense gradient costs about 4.7 GB more on a 15 GB T4. Instead, this module
wraps the two layers:
  - input embedding: the output vectors at positions holding one of `ids` are replaced by rows of `emb_rows`;
  - lm_head: the logits of `ids` are replaced by hidden @ head_rows^T.
Both parameters hold the *final* rows. Merging is therefore plain row assignment (`merge_into`), and
`tool_tokens.safetensors` next to the LoRA adapter is all that needs to be shipped.
The parameters are always part of the graph, so DDP with find_unused_parameters=False works even
when a micro-batch contains no tool token.
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

TOOL_TOKEN_IDS = (6, 7)
FILENAME = "tool_tokens.safetensors"


def _mean_row(weight: torch.Tensor) -> torch.Tensor:
    return weight[256:].float().mean(dim=0)  # rows 0-255 are special/reserved tokens


class RowOverrideEmbedding(nn.Module):
    def __init__(self, base: nn.Embedding, ids, rows: torch.Tensor):
        super().__init__()
        self.base = base
        self.register_buffer("ids", torch.tensor(ids, dtype=torch.long), persistent=False)
        self.rows = nn.Parameter(rows.clone().float())

    @property
    def weight(self):  # keep `get_input_embeddings().weight` working for callers
        return self.base.weight

    def forward(self, input_ids):
        out = self.base(input_ids)
        m = (input_ids.unsqueeze(-1) == self.ids).to(out.dtype)       # [B, L, k]
        repl = (m @ self.rows.to(out.dtype))                            # [B, L, H]
        return out * (1 - m.sum(-1, keepdim=True)) + repl


class RowOverrideHead(nn.Module):
    def __init__(self, base: nn.Linear, ids, rows: torch.Tensor):
        super().__init__()
        self.base = base
        self.register_buffer("ids", torch.tensor(ids, dtype=torch.long), persistent=False)
        self.rows = nn.Parameter(rows.clone().float())

    @property
    def weight(self):
        return self.base.weight

    def forward(self, hidden):
        logits = self.base(hidden)
        new = hidden @ self.rows.to(hidden.dtype).t()                   # [..., k]
        return logits.index_copy(-1, self.ids, new.to(logits.dtype))


def _core(model):
    """The transformers CausalLM inside a possible PEFT/DDP wrapper: the module that directly owns
    `lm_head`. (PeftModel forwards attribute access, so `hasattr(peft_model, "lm_head")` is not enough.)"""
    for m in model.modules():
        if "lm_head" in m._modules:
            return m
    raise RuntimeError("lm_head not found")


def attach(model, ids=TOOL_TOKEN_IDS, init: str = "mean", trainable: bool = True):
    """Wrap embed_tokens and lm_head of `model` (call after get_peft_model). Returns the two parameters."""
    core = _core(model)
    emb, head = core.get_input_embeddings(), core.lm_head
    if isinstance(emb, RowOverrideEmbedding):
        raise RuntimeError("tool-token rows already attached")
    if init == "mean":
        e_rows = _mean_row(emb.weight).expand(len(ids), -1)
        h_rows = _mean_row(head.weight).expand(len(ids), -1)
    elif init == "base":
        e_rows, h_rows = emb.weight[list(ids)], head.weight[list(ids)]
    else:
        raise ValueError(init)
    new_emb = RowOverrideEmbedding(emb, ids, e_rows).to(emb.weight.device)
    new_head = RowOverrideHead(head, ids, h_rows).to(head.weight.device)
    core.set_input_embeddings(new_emb)
    core.lm_head = new_head
    for p in (new_emb.rows, new_head.rows):
        p.requires_grad_(trainable)
    return new_emb.rows, new_head.rows


def state(model) -> dict[str, torch.Tensor]:
    core = _core(model)
    emb, head = core.get_input_embeddings(), core.lm_head
    return {"ids": emb.ids.cpu(), "embed_rows": emb.rows.detach().float().cpu(),
            "lm_head_rows": head.rows.detach().float().cpu()}


def save(model, directory) -> None:
    from safetensors.torch import save_file
    Path(directory).mkdir(parents=True, exist_ok=True)
    save_file(state(model), str(Path(directory) / FILENAME))


def load_into(model, directory, trainable: bool = False) -> bool:
    """Attach (if needed) and set the rows from `directory`/tool_tokens.safetensors. False if absent."""
    f = Path(directory) / FILENAME
    if not f.exists():
        return False
    from safetensors.torch import load_file
    st = load_file(str(f))
    core = _core(model)
    if not isinstance(core.get_input_embeddings(), RowOverrideEmbedding):
        attach(model, ids=tuple(st["ids"].tolist()), init="mean", trainable=trainable)
    with torch.no_grad():
        core.get_input_embeddings().rows.copy_(st["embed_rows"])
        core.lm_head.rows.copy_(st["lm_head_rows"])
    return True


def merge_into(model) -> None:
    """Write the rows into the plain weights and remove the wrappers (for export / GGUF)."""
    core = _core(model)
    emb, head = core.get_input_embeddings(), core.lm_head
    with torch.no_grad():
        emb.base.weight[emb.ids] = emb.rows.to(emb.base.weight.dtype)
        head.base.weight[head.ids] = head.rows.to(head.base.weight.dtype)
    core.set_input_embeddings(emb.base)
    core.lm_head = head.base
