import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import v02_session as v  # noqa: E402
from order_v02 import order  # noqa: E402


def bench(gb=(5, 8, 11, 14), diff=0.0):
    ns = (256, 512, 1024, 2048)
    rows = [{"length": n, "checkpointing": True, "sec": n / 100, "peak_gb": 5} for n in ns]
    rows += [{"length": n, "checkpointing": False, "sec": n / 150, "peak_gb": g} for n, g in zip(ns, gb)]
    return {"rows": rows, "equality": {"grad_diff_repeat": 0.0, "grad_diff_no_ckpt": diff}}


LENGTHS = [600] * 120_000  # 72M tokens, about 62 h at v0.1's speed


def test_plan_uses_the_speed_up_only_where_it_fits():
    p = v.make_plan(bench(), LENGTHS, 46)
    assert p["no_ckpt_below"] == 1024 and p["speedup"] == pytest.approx(1.5, abs=0.01)
    assert p["first"] == p["steps"] * 32 == 120_000  # 41 h: everything fits


def test_plan_shrinks_without_speed_up():
    for b in (bench(gb=(13, 14, 15, 15)), bench(diff=0.1)):
        p = v.make_plan(b, LENGTHS, 46)
        assert p["no_ckpt_below"] == 0 and p["speedup"] == 1
        assert p["share_of_pool"] == pytest.approx(46 / p["full_pool_hours"], abs=0.01)


def test_priority_rows_come_first_and_nothing_is_lost():
    rows = [(str(i), {"id": f"m{i}", "source": "marul"}) for i in range(50)] + [("a", {"id": "a", "source": "identity"}), ("b", {"id": "b", "source": "euromultisynth"})]
    out, n = order(rows, {"b"}, 1)
    assert n == 2 and {x for x, _ in out[:2]} == {"a", "b"} and sorted(x for x, _ in out) == sorted(x for x, _ in rows)


@pytest.fixture
def session(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    (data / "lengths.json").write_text(json.dumps(LENGTHS[:3200]))
    (tmp_path / "scripts").mkdir()
    import hashlib
    (tmp_path / "scripts/v02_sha256.json").write_text(json.dumps({"lengths.json": hashlib.sha256((data / "lengths.json").read_bytes()).hexdigest()}))
    monkeypatch.setattr(v, "ROOT", tmp_path)
    monkeypatch.delenv("SESSION_T0", raising=False)
    out, calls = tmp_path / "v02", []

    def go(codes, *extra):
        codes = iter(codes)

        def run(cmd):
            calls.append(cmd)
            if "bench_speed" in cmd[1]:
                Path(cmd[cmd.index("--out") + 1]).write_text(json.dumps(bench()))
                return 0
            (out / "checkpoint-50").mkdir(exist_ok=True)
            (out / "summary.json").write_text('{"steps": 50}')
            return next(codes)
        monkeypatch.setattr(v, "run", run)
        monkeypatch.setattr(sys, "argv", ["x", "--model", "m", "--data", str(data), "--out", str(out), "--hours", "11.6", *extra])
        v.main()
        return calls
    return go


def test_session_falls_back_and_later_sessions_keep_the_plan(session):
    calls = session([1, 0])
    assert len(calls) == 3  # benchmark, crashed training, continued training
    assert "--resume" not in calls[1] and "--resume" in calls[2]
    assert calls[2][calls[2].index("--no-ckpt-below") + 1] == "0"
    calls = session([0], "--resume")
    assert len(calls) == 4 and "--resume" in calls[3]
    assert calls[3][calls[3].index("--no-ckpt-below") + 1] == "0"  # the crash is remembered
    for flag in ("--first", "--max-steps"):
        assert len({c[c.index(flag) + 1] for c in calls[1:]}) == 1


def test_wrong_data_is_refused(session, tmp_path):
    (tmp_path / "data/lengths.json").write_text("[]")
    with pytest.raises(SystemExit, match="not the approved"):
        session([0])
