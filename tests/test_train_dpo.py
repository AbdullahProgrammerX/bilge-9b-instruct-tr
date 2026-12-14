import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from train_dpo import answer_logps, batches, dpo_loss  # noqa: E402


class Toy:
    """Logits that depend only on the current token, so the right sum is easy to write down."""
    table = torch.randn(11, 11, generator=torch.Generator().manual_seed(0))

    def __call__(self, input_ids, attention_mask, logits_to_keep, use_cache):
        return SimpleNamespace(logits=self.table[input_ids][:, logits_to_keep])


def test_only_answer_tokens_count_and_padding_does_not():
    b = [{"start": 2, "chosen": [1, 2, 3, 4, 5], "rejected": [1, 2, 6]}, {"start": 3, "chosen": [7, 8, 9, 2], "rejected": [7, 8, 9, 3, 3, 3]}]
    lp, n = answer_logps(Toy(), b, "cpu")
    want = []
    for k in ("chosen", "rejected"):
        for x in b:
            want.append(sum(Toy.table[x[k][i - 1]].log_softmax(-1)[x[k][i]].item() for i in range(x["start"], len(x[k]))))
    assert lp.tolist() == pytest.approx(want, abs=1e-5)
    assert n.tolist() == [3, 1, 1, 3]


def test_loss_starts_at_log_two_and_falls_when_the_margin_grows():
    ref, count = torch.tensor([-5.0, -9.0]), torch.tensor([4, 4])
    start, _ = dpo_loss(ref, count, ref, 0.1, 0.0)
    assert start.item() == pytest.approx(math.log(2))
    better, margin = dpo_loss(torch.tensor([-4.0, -12.0]), count, ref, 0.1, 0.0)
    assert better < start and margin.item() == pytest.approx(0.4)
    assert dpo_loss(ref, count, ref, 0.1, 0.1)[0].item() == pytest.approx(math.log(2) + 0.1 * 5 / 4)


def test_batches_use_every_pair_once():
    items = [{"id": i, "chosen": [0] * (i % 7 + 1), "rejected": [0]} for i in range(23)]
    assert sorted(x["id"] for b in batches(items, 4, 1) for x in b) == list(range(23))


def test_whole_program_with_a_tiny_model(tmp_path):
    pytest.importorskip("peft")
    from peft import LoraConfig, get_peft_model
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM
    from bilgetr import tool_tokens
    words = ["<unk>", "<|im_end|>", "<|im_start|>", *map(str, range(300))]
    t = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=t, unk_token="<unk>", pad_token="<unk>", additional_special_tokens=["<|im_end|>", "<|im_start|>"])
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(Qwen3Config(vocab_size=len(words), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                                         num_key_value_heads=1, head_dim=16, tie_word_embeddings=False))
    model.save_pretrained(tmp_path / "base")
    tok.save_pretrained(tmp_path / "base")
    model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.05, task_type="CAUSAL_LM", target_modules=["q_proj", "v_proj"]))
    tool_tokens.attach(model)
    model.save_pretrained(tmp_path / "adapter")
    tool_tokens.save(model, tmp_path / "adapter")
    row = lambda i: {"id": f"p{i}", "group": "g", "tools": None, "messages": [{"role": "user", "content": str(i)}],  # noqa: E731
                     "chosen": "1 2 3", "rejected": "4 5 6 7"}
    for name, ids in (("pairs", range(10, 50)), ("val_pairs", range(60, 70))):
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(row(i)) + "\n" for i in ids))
    cmd = [sys.executable, str(ROOT / "scripts/train_dpo.py"), "--model", str(tmp_path / "base"), "--adapter", str(tmp_path / "adapter"), "--data", str(tmp_path),
           "--out", str(tmp_path / "run"), "--epochs", "4", "--lr", "1e-2", "--saves", "2", "--grad-accum", "2",
           "--dtype", "float16" if torch.cuda.is_available() and not torch.cuda.is_bf16_supported(including_emulation=False) else "bfloat16"]
    p = subprocess.run(cmd, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-2000:]
    s = json.loads((tmp_path / "run/summary.json").read_text())
    assert s["pairs"] == 40 and s["held_out_pairs"] == 10 and len(s["history"]) == 2
    last = s["history"][-1]
    assert last["held_out_improved"] == 1.0 and last["held_out_loss"] < 0.6 and last["chosen_change"] > last["rejected_change"]
    assert {"adapter_model.safetensors", "tool_tokens.safetensors"} <= {f.name for f in (tmp_path / f"run/step-{last['step']}").iterdir()}
    # a lost session: only the first save is left; the continued run ends with the same weights
    from safetensors.torch import load_file
    first, full = s["history"][0]["step"], tmp_path / f"run/step-{last['step']}"
    code = (f"import sys, train_dpo as t\nkeep = t.save_state\ndef cut(out, step, data):\n    keep(out, step, data)\n    sys.exit('lost')\n"
            "t.save_state = cut\nt.main()")
    args = [*cmd[2:cmd.index("--out") + 1], str(tmp_path / "cut"), *cmd[cmd.index("--out") + 2:]]
    p = subprocess.run([sys.executable, "-c", code, *args], capture_output=True, text=True, cwd=ROOT / "scripts")
    assert "lost" in p.stderr and (tmp_path / f"cut/state-{first}/state.pt").exists() and not (tmp_path / "cut/summary.json").exists()
    other = subprocess.run([*cmd[:2], *args, "--beta", "0.2"], capture_output=True, text=True)
    assert other.returncode and "['beta']" in other.stderr
    p = subprocess.run([*cmd[:2], *args], capture_output=True, text=True)
    assert p.returncode == 0 and f"continues after step {first}" in p.stdout, p.stderr[-2000:]
    for f in ("adapter_model.safetensors", "tool_tokens.safetensors"):
        x, y = load_file(full / f), load_file(tmp_path / f"cut/step-{last['step']}" / f)
        assert all(torch.allclose(x[k].float(), y[k].float(), atol=1e-6) for k in x)
    assert [h["step"] for h in json.loads((tmp_path / "cut/summary.json").read_text())["history"]] == [h["step"] for h in s["history"]]
    (tmp_path / "val_pairs.jsonl").write_text(json.dumps(row(10)) + "\n")  # a training prompt among the held-out ones is refused
    p = subprocess.run([*cmd[:cmd.index("--out") + 1], str(tmp_path / "run2")], capture_output=True, text=True)
    assert p.returncode and "held-out prompt" in p.stderr
