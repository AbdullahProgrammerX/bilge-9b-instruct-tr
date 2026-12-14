import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from colab_dpo import estimate, restore, size, sync, trial_pairs  # noqa: E402


def save(d: Path, n: int) -> None:
    for name, f in ((f"step-{n}", "adapter_model.safetensors"), (f"state-{n}", "state.pt")):
        (d / name).mkdir(parents=True)
        (d / name / f).write_text("x" * n)


def test_drive_keeps_every_step_and_only_the_newest_state(tmp_path):
    local, drive = tmp_path / "l", tmp_path / "d"
    drive.mkdir()
    for n in (70, 140):
        save(local, n)
        sync(local, drive)
    (local / "step-210").mkdir()  # still being written: no state yet
    sync(local, drive)
    assert {p.name for p in drive.iterdir()} == {"step-70", "step-140", "state-140"}
    assert restore(tmp_path / "new", drive) == 140
    assert {p.name for p in (tmp_path / "new").iterdir()} == {"step-140", "state-140"}


def test_a_half_copied_save_is_not_used(tmp_path):
    local, drive = tmp_path / "l", tmp_path / "d"
    drive.mkdir()
    save(local, 70)
    sync(local, drive)
    save(drive, 140)  # no marker: the session ended during the copy
    assert restore(tmp_path / "new", drive) == 70
    (drive / "step-70/adapter_model.safetensors").write_text("cut")
    assert restore(tmp_path / "new", drive) == 0


def test_trial_has_the_longest_pairs_and_the_estimate_corrects_for_them():
    rows = [{"id": i, "messages": [], "tools": None, "chosen": "x" * (i % 50), "rejected": ""} for i in range(1000)]
    part = trial_pairs(rows, 128)
    assert len(part) == 128 == len({r["id"] for r in part}) and max(map(size, part)) == max(map(size, rows))
    h = estimate({"sec_per_step": 10, "pairs_measured_per_sec": 2}, rows, rows, 100, 16, 4)
    assert h == pytest.approx((63 * 10 + 1500 / 2) / 3600)
    assert estimate({"sec_per_step": 10, "pairs_measured_per_sec": 2}, rows, part, 100, 16, 4) < h
    json.dumps(part)
