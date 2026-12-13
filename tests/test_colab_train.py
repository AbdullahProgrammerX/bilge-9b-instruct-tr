import math
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from colab_train import MARK, checkpoints, insist, intact, put, restore, sync  # noqa: E402
from train_sft import HealthCallback  # noqa: E402


def ckpt(d: Path, step: int, text: str = "x") -> Path:
    c = d / f"checkpoint-{step}"
    c.mkdir(parents=True)
    for f in ("adapter_model.safetensors", "optimizer.pt", "trainer_state.json", "tool_tokens.safetensors"):
        (c / f).write_text(text * step)
    return c


def test_a_half_copied_checkpoint_is_never_used(tmp_path):
    local, drive = tmp_path / "l", tmp_path / "d"
    drive.mkdir()
    put(ckpt(local, 100), drive / "checkpoint-100")
    put(ckpt(local, 200), drive / "checkpoint-200")
    (drive / "checkpoint-200/optimizer.pt").write_text("cut")      # lost in the middle of the upload
    ckpt(drive, 1000)                                              # no marker at all
    assert not intact(drive / "checkpoint-200") and not intact(drive / "checkpoint-1000")
    last = restore(local, drive)
    assert last.name == "checkpoint-100" and [c.name for c in checkpoints(local)] == ["checkpoint-100"]
    assert not (last / MARK).exists() and (last / "optimizer.pt").read_text() == "x" * 100


def test_sync_keeps_the_newest_two_and_skips_unfinished_ones(tmp_path):
    local, drive = tmp_path / "l", tmp_path / "d"
    drive.mkdir()
    for s in (900, 1000, 1100):
        ckpt(local, s)
        sync(local, drive, quiet=-1)
    (ckpt(local, 1200) / "tool_tokens.safetensors").unlink()       # still being written
    (local / "run_config.json").write_text(json.dumps({}))
    sync(local, drive, quiet=-1)
    assert [c.name for c in checkpoints(drive)] == ["checkpoint-1000", "checkpoint-1100"]
    assert (drive / "run_config.json").exists()


def test_nothing_to_restore(tmp_path):
    assert restore(tmp_path / "l", tmp_path / "d") is None


def test_milestones_stay_on_drive(tmp_path):
    local, drive = tmp_path / "l", tmp_path / "d"
    local.mkdir()
    for n in (600, 750, 900, 1050):
        ckpt(local, n)
        sync(local, drive, quiet=-1)
    assert [c.name for c in checkpoints(drive)] == ["checkpoint-600", "checkpoint-900", "checkpoint-1050"]


def test_insist_repeats_after_a_drive_error():
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise OSError("Drive")
    insist(flaky, wait=0)
    assert len(calls) == 3


def test_broken_run_is_stopped():
    h = HealthCallback()
    state = SimpleNamespace(global_step=10, log_history=[{"eval_loss": 1.4}])
    bf16, fp16 = SimpleNamespace(fp16=False), SimpleNamespace(fp16=True)
    h.on_log(bf16, state, None, logs={"loss": 1.5, "grad_norm": 0.2, "eval_loss": 1.45})
    h.on_log(fp16, state, None, logs={"loss": 1.5, "grad_norm": math.inf})
    for bad in ({"grad_norm": math.nan}, {"loss": math.inf}, {"eval_loss": 1.6}):
        with pytest.raises(RuntimeError):
            h.on_log(bf16, state, None, logs=bad)
