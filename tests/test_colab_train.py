import math
import os
import subprocess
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


FAKE = """import sys, json, os
from pathlib import Path
a = sys.argv; out = Path(a[a.index('--out') + 1]); below = int(a[a.index('--no-ckpt-below') + 1]); log = Path(os.environ['CALLS'])
log.open('a').write(f"{below} {'--resume' in a}\\n")
n = len(log.read_text().splitlines())
def save(step):
    c = out / f'checkpoint-{step}'; c.mkdir()
    for f in ('trainer_state.json', 'tool_tokens.safetensors'): (c / f).write_text('x')
plan = os.environ['PLAN'].split(',')[n - 1]
if plan.startswith('save'): save(int(plan[4:])); plan = 'oom'
if plan == 'oom': print('torch.OutOfMemoryError: CUDA out of memory'); sys.exit(1)
if plan == 'err': sys.exit(1)
(out / 'adapter').mkdir(); (out / 'adapter/x').write_text('x')
(out / 'summary.json').write_text(json.dumps({'steps': 9, 'planned_steps': 9, 'eval': {'eval_loss': 1.0}, 'tokens_per_sec': 1, 'train_hours': 1}))
"""


@pytest.mark.parametrize("plan,code,calls", [
    ("oom,ok", 0, ["1000 False", "700 False"]),                       # before the first checkpoint: from the start, with less memory
    ("save150,ok", 0, ["1000 False", "700 True"]),                    # later: from the checkpoint
    ("save150,oom,oom,ok", 0, ["1000 False", "700 True", "489 True", "0 True"]),
    ("save150,oom,oom,oom", 1, ["1000 False", "700 True", "489 True", "0 True"]),  # nothing left to save
    ("err", 1, ["1000 False"]),                                       # any other error at the same place: stop
])
def test_driver_after_a_crash(tmp_path, plan, code, calls):
    (tmp_path / "fake.py").write_text(FAKE)
    env = dict(os.environ, CALLS=str(tmp_path / "calls"), PLAN=plan, PYTHONUTF8="1")
    p = subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1] / "scripts/colab_train.py"), "--drive", str(tmp_path / "d"), "--local",
                        str(tmp_path / "l"), "--every", "60", "--no-ckpt-below", "1000", "--script", str(tmp_path / "fake.py"), "--", "--x", "1"], env=env, capture_output=True)
    got = (tmp_path / "calls").read_text().splitlines()
    print(p.stdout.decode(), p.stderr.decode())
    assert got == calls and p.returncode == code
    assert (tmp_path / "d/adapter/TAMAM.json").exists() == (code == 0)
