"""A resumed run must get its optimizer state back in paged memory, with the same values (log 022)."""
import io
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from train_sft import restore_paged_state  # noqa: E402


def fake_paged(*shape, dtype, device):
    t = torch.zeros(shape, dtype=dtype)
    t.is_paged, t.page_deviceid, t.managed = True, 0, True
    return t


def test_loaded_state_returns_to_paged_memory_unchanged():
    saved = fake_paged(4, 3, dtype=torch.uint8, device="cpu")
    saved.copy_(torch.arange(12).view(4, 3))
    f = io.BytesIO()
    torch.save({"state1": saved, "small": torch.ones(2), "step": 6}, f)
    f.seek(0)
    loaded = torch.load(f, weights_only=True)
    assert loaded["state1"].is_paged
    del loaded["state1"].managed  # only the label survives in reality, the memory does not
    small = loaded["small"]
    opt = SimpleNamespace(state={torch.zeros(1): loaded}, page_mng=SimpleNamespace(paged_tensors=[]))
    assert restore_paged_state(opt, fake_paged) == 1
    assert loaded["state1"].managed and torch.equal(loaded["state1"], saved)
    assert loaded["small"] is small and loaded["step"] == 6
    assert opt.page_mng.paged_tensors[0] is loaded["state1"]
