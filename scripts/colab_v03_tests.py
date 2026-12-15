"""After the preference training on Colab: choose the save by a rule written down before the results, then run every test (log 039).

1. The saves of the run answer the 491 held-out preference prompts (scripts/select_save.py; nf4, greedy, as everywhere).
2. A save qualifies only if no group falls more than MARGIN right answers below v0.2 (V02, counted on a T4 by the
   select_v03 job); for tool calls that is 40 of 49, for maths 66 of 87. Among those, the most right answers win.
   All saves of the run are compared. None qualifies: no test, the run is not released.
3. The chosen save takes the tests v0.2 and Kivilcim took: ARC, HellaSwag, PIQA, GSM8K (400), the tool test and the skill test,
   loaded and decoded the same way. The GPU differs (A100 here, T4 for the earlier models); the report says so.
Everything goes to Drive at once; started again, finished parts are skipped.

  python scripts/colab_v03_tests.py --out /content/drive/MyDrive/sezgi_v02 --run v03b
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

V02 = {"keep_rule": 8, "letter": 17, "math": 68, "open": 45, "recall": 5, "rules": 5, "tool_ask": 19, "tool_call": 42, "tool_none": 32}
MARGIN = 2
FLOOR = {g: n - MARGIN for g, n in V02.items()}
REVISION = "80a1afcddd45b33cebad7924d3233316d33dde88"


def py(*args: str, timeout: float = 3 * 3600) -> None:
    subprocess.run([sys.executable, "-u", *args], check=True, timeout=timeout)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--last", type=int, default=99, help="how many of the latest saves are compared")
    a = ap.parse_args()
    drive = a.out / a.run
    if not (drive / "summary.json").exists():
        sys.exit("eğitim bitmemiş, önce o")
    code = ("from huggingface_hub import snapshot_download as d; print(d('BILGEM-AI/Bilge-9B-base', revision='%s', "
            "allow_patterns=['*.json', '*.safetensors', '*.model', '*.txt', '*.jinja']))" % REVISION)
    model = subprocess.run([sys.executable, "-c", code], check=True, stdout=subprocess.PIPE, text=True).stdout.strip().splitlines()[-1]
    saves = sorted((d for d in drive.glob("step-*") if (d / "TAMAM.json").exists()), key=lambda d: int(d.name.split("-")[1]))[-a.last:]
    sel = drive / "secim"
    prompts = "eval/pref_heldout/prompts.jsonl"
    for d in saves:
        if len((sel / d.name / "answers.jsonl").read_text(encoding="utf-8").splitlines() if (sel / d.name / "answers.jsonl").exists() else []) < 491:
            print(f"\nSEÇİM: {d.name}", flush=True)
            py("scripts/select_save.py", "--model", model, "--adapter", str(d), "--tag", d.name, "--prompts", prompts, "--out", str(sel), "--batch", "16")
    py("scripts/select_save.py", "--out", str(sel), "--prompts", prompts, "--summary")
    res = json.loads((sel / "summary.json").read_text(encoding="utf-8"))
    ok = {t: r for t, r in res.items() if all(r["groups"].get(g, {}).get("right", 0) >= f for g, f in FLOOR.items())}
    for t, r in res.items():
        low = {g: r["groups"].get(g, {}).get("right", 0) for g, f in FLOOR.items() if r["groups"].get(g, {}).get("right", 0) < f}
        print(t, "uygun" if t in ok else f"uygun değil, v0.2'nin altında: {low}", flush=True)
    if not ok:
        (drive / "secilen.json").write_text(json.dumps({"chosen": None, "floor": FLOOR}), encoding="utf-8")
        sys.exit(f"HİÇBİR KAYIT ŞARTLARI SAĞLAMADI (hiçbir grup v0.2'nin {MARGIN} altına düşmemeli). Testler başlatılmadı.")
    best = max(ok, key=lambda t: (ok[t]["right"], int(t.split("-")[1])))
    (drive / "secilen.json").write_text(json.dumps({"chosen": best, "floor": FLOOR, "right": ok[best]["right"]}), encoding="utf-8")
    print(f"\nSEÇİLEN KAYIT: {best} ({ok[best]['right']} doğru)", flush=True)
    adapter = str(drive / best)
    res_dir = drive / "olcum"
    print("\nTEST: ARC, HellaSwag, PIQA, GSM8K, araç testi", flush=True)
    py("scripts/evaluate.py", "--model", model, "--adapter", adapter, "--tag", "sezgi-v03", "--data", "eval_data", "--out", str(res_dir / "sonuc"),
       "--tasks", "arc", "hellaswag", "piqa", "gsm8k", "tooltr", "--limit", "gsm8k=400")
    py("scripts/evaluate.py", "--out", str(res_dir / "sonuc"), "--summary")
    print("\nTEST: beceri testi", flush=True)
    py("scripts/run_sezgitest.py", "--model", model, "--adapter", adapter, "--tag", "sezgi-v03", "--out", str(res_dir / "beceri"))
    py("scripts/run_sezgitest.py", "--out", str(res_dir / "beceri"), "--summary")
    shutil.copyfile(sel / "summary.json", res_dir / "secim_ozeti.json")
    print("\nTESTLER BİTTİ. Sonuçlar Drive'da:", res_dir, flush=True)


if __name__ == "__main__":
    main()
