"""CPU tests for bilgetr.tool_tokens on a tiny random Qwen3 (no download needed)."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bilgetr import tool_tokens  # noqa: E402

transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")


def tiny(seed=0, vocab=300):
    torch.manual_seed(seed)
    cfg = transformers.Qwen3Config(vocab_size=vocab, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, head_dim=8, tie_word_embeddings=False)
    return transformers.Qwen3ForCausalLM(cfg).eval()


def lora(model):
    return peft.get_peft_model(model, peft.LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"],
                                                      task_type="CAUSAL_LM"))


def test_non_tool_positions_unchanged_and_tool_logits_replaced():
    m = lora(tiny())
    ids = torch.tensor([[10, 20, 30, 40]])
    with torch.no_grad():
        ref = m(input_ids=ids).logits
    tool_tokens.attach(m)
    core = tool_tokens._core(m)
    with torch.no_grad():
        out = m(input_ids=ids, output_hidden_states=True)
    keep = [i for i in range(ref.shape[-1]) if i not in tool_tokens.TOOL_TOKEN_IDS]
    assert torch.allclose(out.logits[..., keep], ref[..., keep], atol=1e-5)
    h = out.hidden_states[-1]
    expect = h @ core.lm_head.rows.t()
    assert torch.allclose(out.logits[..., list(tool_tokens.TOOL_TOKEN_IDS)], expect, atol=1e-5)


def test_embedding_rows_replace_tool_tokens_only():
    m = lora(tiny())
    tool_tokens.attach(m)
    emb = tool_tokens._core(m).get_input_embeddings()
    ids = torch.tensor([[6, 11, 7]])
    out = emb(ids)
    assert torch.allclose(out[0, 0], emb.rows[0], atol=1e-6)
    assert torch.allclose(out[0, 2], emb.rows[1], atol=1e-6)
    assert torch.allclose(out[0, 1], emb.base.weight[11], atol=1e-6)


def test_rows_get_gradients_and_are_always_in_graph():
    m = lora(tiny())
    e_rows, h_rows = tool_tokens.attach(m)
    # a batch with no tool token: rows still receive a (zero for embedding) gradient -> DDP-safe
    loss = m(input_ids=torch.tensor([[10, 11, 12]]), labels=torch.tensor([[10, 11, 12]])).loss
    loss.backward()
    assert e_rows.grad is not None and h_rows.grad is not None
    assert torch.count_nonzero(e_rows.grad) == 0
    assert torch.count_nonzero(h_rows.grad) > 0          # softmax pushes the tool logits down
    m.zero_grad()
    # target is <tool_call>: lm_head row gets a real gradient, embedding row too once it is an input
    loss = m(input_ids=torch.tensor([[10, 6, 12]]), labels=torch.tensor([[10, 6, 12]])).loss
    loss.backward()
    assert torch.count_nonzero(e_rows.grad[0]) > 0


def test_learns_to_emit_tool_call():
    m = lora(tiny())
    e_rows, h_rows = tool_tokens.attach(m)
    seq = torch.tensor([[10, 11, 6, 50, 51, 7, 12]])
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=5e-2)
    def p_tool():
        with torch.no_grad():
            return torch.softmax(m(input_ids=seq[:, :2]).logits[0, -1], -1)[6].item()
    before = p_tool()
    for _ in range(40):
        opt.zero_grad()
        m(input_ids=seq, labels=seq).loss.backward()
        opt.step()
    assert p_tool() > 0.5 > before


def test_save_load_merge_roundtrip(tmp_path):
    m = lora(tiny())
    tool_tokens.attach(m)
    with torch.no_grad():
        for p in (tool_tokens._core(m).get_input_embeddings().rows, tool_tokens._core(m).lm_head.rows):
            p.add_(torch.randn_like(p))
    ids = torch.tensor([[6, 15, 7, 20]])
    with torch.no_grad():
        ref = m(input_ids=ids).logits
    tool_tokens.save(m, tmp_path)
    m2 = lora(tiny())  # same seed -> same base weights
    assert tool_tokens.load_into(m2, tmp_path)
    with torch.no_grad():
        assert torch.allclose(m2(input_ids=ids).logits, ref, atol=1e-5)
    tool_tokens.merge_into(m2)
    assert isinstance(tool_tokens._core(m2).lm_head, torch.nn.Linear)
    with torch.no_grad():
        assert torch.allclose(m2(input_ids=ids).logits, ref, atol=1e-5)
    assert not tool_tokens.load_into(lora(tiny()), tmp_path / "missing")
