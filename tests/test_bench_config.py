import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from bench_config import batches, choose  # noqa: E402


def test_choose_stops_at_the_first_batch_that_does_not_fit():
    rows = [{"padded": p, "tokens": p, "sec_on": p / 100, "sec_off": off, "peak_off": gb}
            for p, off, gb in ((100, 0.5, 10), (200, 1.0, 20), (400, 2.0, 35), (800, None, 0))]
    below, speed = choose(rows, 32)
    assert below == 200 and speed == 1500 / (0.5 + 1.0 + 4 + 8)


def test_sample_is_like_the_pool():
    s = json.loads((ROOT / "scripts/bench_lengths.json").read_text())
    assert len(s) == 400 and 580 < sum(x[0] for x in s) / 400 < 665 and all(0 < b < a <= 1897 for a, b in s)
    assert [len(g) for g in batches(s, 8, 12)] == [8] * 12
