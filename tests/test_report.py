"""The training report must work with whatever a run has left so far, and count correctly."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import colab_job  # noqa: E402
import report_run as rr  # noqa: E402

LOG = [{"step": s, "loss": 2 - s / 100, "grad_norm": 1.0, "learning_rate": 1e-4, "train_tokens_per_second": 2000.0} for s in range(5, 55, 5)]


def jsonl(f, rows):
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def during(run: Path) -> None:
    for step in (25, 50):
        c = run / f"checkpoint-{step}"
        c.mkdir(parents=True)
        (c / "trainer_state.json").write_text(json.dumps({"global_step": step, "max_steps": 100, "log_history": [h for h in LOG if h["step"] <= step] + [{"step": step, "eval_loss": 1.5}]}))
    (run / "checkpoint-75").mkdir()
    (run / "checkpoint-75/trainer_state.json").write_text('{"global_step": 75, "log_hi')  # being copied


def test_newest_readable_checkpoint_is_used(tmp_path):
    during(tmp_path)
    log, step, planned = rr.history(tmp_path)
    assert (step, planned, len(log)) == (50, 100, 11)


def test_counts_and_matrices(tmp_path):
    run, pack = tmp_path / "v02", tmp_path / "pack"
    during(run)
    arc = lambda preds: [{"id": str(i), "gold": g, "pred": p, "correct": g == p} for i, (g, p) in enumerate(preds)]  # noqa: E731
    jsonl(run / "olcum/sonuc/sezgi-v02/arc.jsonl", arc([(0, 0), (1, 1), (2, 1), (3, 3)]))
    jsonl(pack / "onceki/bilge-base/arc.jsonl", arc([(0, 0), (1, 0), (2, 0), (3, 0)]))
    calls = [("full", {"calls": []}, True, True), ("full", {"calls": []}, False, False), ("missing", {"ask": []}, True, False), ("none", {}, False, True)]
    jsonl(run / "olcum/sonuc/sezgi-v02/tooltr.jsonl", [{"id": str(i), "gold": g, "cat": c, "tried_call": t, "correct": ok, "output": ""} for i, (c, g, t, ok) in enumerate(calls)])
    (run / "olcum/val_bilge-base.json").write_text(json.dumps({"rows": [{"source": "a", "n": 1, "loss": 4.0, "hit": 0}, {"source": "a", "n": 3, "loss": 4.0, "hit": 2}]}))
    rep = rr.collect(run, None)
    assert rep["harf_matrisi"]["arc"]["sezgi-v02"] == [[1, 0, 0, 0], [0, 1, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]]
    assert rep["arac_matrisi"]["sezgi-v02"] == [[1, 1], [1, 1]]  # rows: should call / should not; columns: called / did not
    assert rep["arac_turleri"]["sezgi-v02"]["full"] == [1, 2]
    assert rep["dogrulama"]["bilge-base"]["a"] == {"satir": 2, "token": 4, "kayip": 2.0, "isabet": 0.5}  # per token, not per row
    (pack / "tooltr").mkdir()
    for f in ("tools.json", "items.jsonl"):
        (pack / "tooltr" / f).write_text("{}" if f == "tools.json" else "", encoding="utf-8")
    (pack / "tooltr/tools.json").write_text('{"system": "", "tools": {}}', encoding="utf-8")
    rep = rr.collect(run, pack)
    d = rep["karsilastirma"]["arc"]["bilge-base"]
    assert (d["only_first"], d["only_second"], d["diff"]) == (2, 0, 0.5)


def test_report_during_training(tmp_path):
    pytest.importorskip("matplotlib")
    during(tmp_path)
    rr.write(rr.collect(tmp_path, None), tmp_path / "rapor")
    text = (tmp_path / "rapor/rapor.md").read_text(encoding="utf-8")
    assert "50 / 100" in text and "sürüyor" in text and (tmp_path / "rapor/1_kayip.png").stat().st_size > 5000
    assert {f.name for f in (tmp_path / "rapor/en").iterdir()} == {"1_kayip.png", "1_kayip.svg", "2_saglik.png", "2_saglik.svg"}


def test_failed_measurement_does_not_stop_the_job(tmp_path, monkeypatch, capsys):
    ran = []

    def fail(cmd, **kw):
        ran.append(cmd[2])
        raise colab_job.subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(colab_job.subprocess, "run", fail)
    colab_job.after(tmp_path, "m")
    assert ran == ["scripts/report_run.py"]  # no adapter yet: nothing to measure
    (tmp_path / "adapter").mkdir()
    (tmp_path / "adapter/TAMAM.json").write_text("{}")
    colab_job.after(tmp_path, "m")
    assert ran[1:] == ["scripts/measure_val.py", "scripts/evaluate.py", "scripts/report_run.py"]
    assert "eğitim sonucu bundan etkilenmez" in capsys.readouterr().out
