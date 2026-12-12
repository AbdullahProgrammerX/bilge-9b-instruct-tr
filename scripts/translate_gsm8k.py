"""Translate the TRAINING split of openai/gsm8k (MIT) into Turkish with Gemma 4 (Apache-2.0), for v0.2 (log 028).

Self-contained: downloads llama.cpp and the model, starts a local server, translates in a fixed random order and appends
every finished item to --out. Started again, it continues where it stopped, so a lost Colab session costs nothing.
An item is accepted only if every number of the English text is there again and none was added; otherwise it is tried
again, up to three times, and then written with its reason. The final answer is never translated: it is copied.

  python scripts/translate_gsm8k.py --model 12b --out /content/drive/MyDrive/sezgi_gsm8k/12b.jsonl --hours 3.5
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import random
import re
import subprocess
import tarfile
import threading
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LLAMA = "b13171"
MODELS = {"12b": ("google/gemma-4-12B-it-qat-q4_0-gguf", "gemma-4-12b-it-qat-q4_0.gguf", "29d097773436b69ff9feafd636ab4cf873786537"),
          "26b": ("google/gemma-4-26B-A4B-it-qat-q4_0-gguf", "gemma-4-26B_q4_0-it.gguf", "d1c082be9cf3c8a514acf63b8761f4b41935842e"),
          # the same model with 8 bits per weight: 27 GB, for A100/G4
          "26b-q8": ("unsloth/gemma-4-26B-A4B-it-GGUF", "gemma-4-26B-A4B-it-Q8_0.gguf", "c099eb48e663fd284577b04978a94ffccb261841")}
DATA = ("openai/gsm8k", "main/train-00000-of-00001.parquet", "740312add88f781978c0658806c59bc2815b9866")
PORT = 8097

SYSTEM = """Sen İngilizceden Türkçeye çeviri yapan, ana dili Türkçe olan bir matematik öğretmenisin. Sana bir problem ve çözümü verilecek.

Kurallar:
- Anlamı eksiksiz aktar ama kelime kelime çevirme; bir Türk öğretmenin yazacağı gibi doğal ve akıcı yaz.
- Bütün sayıları rakamla yazıldıysa rakamla, yazıyla yazıldıysa yazıyla bırak. Hiçbir sayıyı değiştirme, ekleme veya çıkarma. "twice" iki katı, "half" yarısı, "a dozen" bir düzine olur.
- Türkçe sayı yazımını kullan: ondalık ayırıcı virgül (1.5 → 1,5), binlik ayırıcı nokta (1,200 → 1.200), yüzde işareti başta (%20).
- Para birimini yazıyla ve sayıdan sonra yaz: $5 → 5 dolar. Birimleri dönüştürme (mil mil kalır).
- Kişi adlarını aynen koru ve Türkçe ekleri kesme işaretiyle ekle (Julie'nin). Çözümdeki adlar problemdekilerle aynı olsun.
- Kesirleri doğru söyle: "three-eighths as many as" sekizde üçü kadar, "two-fifths" beşte ikisi. "Mr./Mrs." yerine Bay/Bayan yaz.
- Çözümün adımlarını ve satırlarını koru, işlemleri aynen yaz. Yeni açıklama, sonuç satırı veya yorum ekleme.

Yalnızca {"soru": "...", "cozum": "..."} biçiminde JSON döndür."""
EXAMPLE = ({"problem": "Tom bought 3 packs of pencils for $1.50 each. Each pack has a dozen pencils. How much did he spend?",
            "solution": "The 3 packs cost 3 * 1.50 = $4.50.\nSo Tom spent $4.50."},
           {"soru": "Tom, tanesi 1,50 dolardan 3 paket kurşun kalem aldı. Her pakette bir düzine kalem var. Tom toplam kaç dolar harcadı?",
            "cozum": "3 paketin fiyatı 3 * 1,50 = 4,50 dolardır.\nYani Tom 4,50 dolar harcadı."})


def parse(t: str) -> dict:
    """The JSON object in an answer. The server is not told to force JSON: its grammar check runs on one CPU core and made
    the A100 trial about five times slower (log 028). A malformed answer is simply asked again."""
    d = json.loads(t[t.index("{"):t.rindex("}") + 1], strict=False)
    if not (isinstance(d.get("soru"), str) and isinstance(d.get("cozum"), str)):
        raise ValueError("fields missing")
    return d


def numbers(t: str) -> Counter:
    """Every number without its separators, so 1,200.50 and 1.200,50 are equal."""
    out = Counter()
    for x in re.findall(r"\d[\d.,]*", t):
        x = re.sub(r"(?<=\d)[.,]00?$", "", x.rstrip(".,"))  # 4.00 = 4, but the zeros of 1,000 count
        out[re.sub(r"[.,]", "", x).lstrip("0") or "0"] += 1
    return out


def split_answer(a: str) -> tuple[str, str]:
    """(solution without the <<...>> calculator notes, final answer)"""
    body, res = a.split("####")
    return re.sub(r"<<.*?>>", "", body).strip(), res.strip()


def problem_of(en_q: str, en_s: str, soru: str, cozum: str) -> str | None:
    """Why a translation is not acceptable, or None."""
    if not soru.strip() or not cozum.strip():
        return "empty"
    if numbers(soru) != numbers(en_q):
        return "question_numbers"
    if numbers(cozum) != numbers(en_s):
        return "solution_numbers"
    if "$" in soru + cozum:
        return "dollar_sign"
    if re.search(r"\b(the|and|of|is|she|he|they|how|many|each|with)\b", soru + " " + cozum, re.I):
        return "english_words"
    if re.search(r"[^\x00-ɏ -⋿]", soru + cozum):
        return "foreign_script"
    if re.search(r"\b(toplamde|kasede|kasedin|yarımı|iki katını kadar|miks tepi\w*|(iki|üç|dört|beş|yedi) (üçte|dörtte|beşte|altıda|yedide|sekizde|onda) bir\w*)\b", soru + " " + cozum, re.I):  # seen in the trial
        return "typo"
    for en, tr in ((en_q, soru), (en_s, cozum)):
        if not 0.4 <= len(tr) / len(en) <= 2.2:
            return "length"
    return None


def fetch(work: Path, model: str) -> tuple[Path, Path, list[dict]]:
    import pandas as pd
    from huggingface_hub import hf_hub_download
    cuda = subprocess.run("nvidia-smi", shell=True, capture_output=True).returncode == 0
    names = [f"llama-{LLAMA}-bin-ubuntu-cuda-12.8-x64", f"cudart-llama-{LLAMA}-bin-ubuntu-cuda-12.8-x64"] if cuda else [f"llama-{LLAMA}-bin-ubuntu-x64"]
    d = work / ("llama_cuda" if cuda else "llama_cpu")
    if not d.exists():
        for n in names:
            f, _ = urllib.request.urlretrieve(f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA}/{n}.tar.gz", work / f"{n}.tar.gz")
            with tarfile.open(f) as t:
                t.extractall(d, filter="data")
    server = next(d.rglob("llama-server"))
    repo, file, rev = MODELS[model]
    gguf = Path(hf_hub_download(repo, file, revision=rev))
    df = pd.read_parquet(hf_hub_download(DATA[0], DATA[1], revision=DATA[2], repo_type="dataset"))
    rows = [{"i": i, "q": r.question, "a": r.answer} for i, r in enumerate(df.itertuples(index=False))]
    random.Random(42).shuffle(rows)
    return server, gguf, rows


def start_server(server: Path, gguf: Path, parallel: int, extra: list[str], log: Path, port: int) -> subprocess.Popen:
    libs = ":".join(sorted({str(p.parent) for p in server.parents[0].parent.rglob("*.so*")}))
    cmd = [str(server), "-m", str(gguf), "--host", "127.0.0.1", "--port", str(port), "-np", str(parallel), "-c", str(2048 * parallel),
           "-ngl", "99", "--jinja", *extra]
    p = subprocess.Popen(cmd, stdout=log.open("w"), stderr=subprocess.STDOUT, env={**os.environ, "LD_LIBRARY_PATH": libs + ":" + os.environ.get("LD_LIBRARY_PATH", "")})
    for _ in range(600):
        if p.poll() is not None:
            break
        try:
            if urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5).status == 200:
                return p
        except OSError:
            time.sleep(1)
    p.kill()
    raise SystemExit("llama-server did not start:\n" + log.read_text(errors="replace")[-3000:])


def ask(q: str, s: str, temperature: float, seed: int, port: int = PORT) -> tuple[dict, int]:
    dump = lambda x: json.dumps(x, ensure_ascii=False)
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": dump(EXAMPLE[0])}, {"role": "assistant", "content": dump(EXAMPLE[1])},
            {"role": "user", "content": dump({"problem": q, "solution": s})}]
    body = {"messages": msgs, "temperature": temperature, "seed": seed, "max_tokens": 1100, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=1800))
    return parse(r["choices"][0]["message"]["content"]), r["usage"]["completion_tokens"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), default="12b")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--work", type=Path, default=Path("/tmp/ceviri"))
    ap.add_argument("--hours", type=float, default=3.5)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--parallel", type=int, default=12)
    ap.add_argument("--servers", type=int, default=0, help="0 = as many copies of the model as fit on the GPU, at most 3")
    ap.add_argument("--max-total", type=float, default=None, help="stop after 100 items if the whole job would take more hours than this")
    ap.add_argument("--server-args", default="")
    a = ap.parse_args()
    end = time.time() + a.hours * 3600
    a.work.mkdir(parents=True, exist_ok=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    server, gguf, rows = fetch(a.work, a.model)
    done = set()
    if a.out.exists():
        for line in a.out.read_text(encoding="utf-8").splitlines():
            try:
                done.add(json.loads(line)["i"])
            except ValueError:  # half a line from a lost session
                pass
        with a.out.open("a", encoding="utf-8") as f:
            f.write("\n")
    todo = [r for r in rows[:a.limit] if r["i"] not in done]
    print(f"{len(done)} done, {len(todo)} to do", flush=True)
    if not todo:
        return
    if not a.servers:
        smi = subprocess.run("nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits", shell=True, capture_output=True, text=True)
        free = int(smi.stdout.split()[0]) / 1024 if smi.returncode == 0 else 0
        a.servers = max(1, min(3, int(free / (gguf.stat().st_size / 2**30 * 1.15 + 4))))
    ports = [PORT + i for i in range(a.servers)]
    procs = [start_server(server, gguf, a.parallel, a.server_args.split(), a.work / f"server{x}.log", x) for x in ports]
    print(f"{a.servers} server(s) ready;", subprocess.run("nvidia-smi --query-gpu=memory.used --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.strip(), "GPU memory", flush=True)
    free_ports: queue.Queue = queue.Queue()
    for _ in range(a.parallel):
        for x in ports:
            free_ports.put(x)
    lock, stats, t0, tokens, errors = threading.Lock(), Counter(), time.time(), [0], []
    stop = threading.Event()

    def work(r: dict) -> None:
        if time.time() > end or len(errors) > 20 or stop.is_set():
            return
        port = free_ports.get()
        try:
            translate(r, port)
        finally:
            free_ports.put(port)

    def translate(r: dict, port: int) -> None:
        s, res = split_answer(r["a"])
        got, why, n = {}, None, 0
        for n, temp in enumerate((0.0, 0.5, 0.8), 1):
            try:
                got, k = ask(r["q"], s, temp, n, port)
            except ValueError:  # malformed JSON
                why = "bad_json"
                continue
            except OSError as e:  # server gone: leave the item for the next start
                errors.append(repr(e))
                return
            tokens[0] += k
            why = problem_of(r["q"], s, got["soru"], got["cozum"])
            if why is None:
                break
        rec = {"i": r["i"], "soru": got.get("soru"), "cozum": got.get("cozum"), "sonuc": res, "problem": why, "tries": n, "model": MODELS[a.model][0]}
        with lock:
            with a.out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            stats[why or "ok"] += 1
            k = sum(stats.values())
            if k % 25 == 0 or k == len(todo):
                h = (time.time() - t0) / 3600
                print(f"{len(done) + k}/{len(done) + len(todo)}  {tokens[0] / h / 3600:.0f} token/sn  kalan ~{(len(todo) - k) * h / k:.1f} saat  {dict(stats)}", flush=True)
                if a.max_total and k == 100 and len(todo) * h / k > a.max_total and not stop.is_set():
                    stop.set()
                    print(f"DURDURULDU: bu hızla tamamı {len(todo) * h / k:.1f} saat sürer, sınır {a.max_total} saat", flush=True)

    with ThreadPoolExecutor(a.parallel * a.servers) as ex:
        list(ex.map(work, todo))
    for p in procs:
        p.kill()
    if errors:
        print("server errors:", errors[:3], (a.work / f"server{PORT}.log").read_text(errors="replace")[-1500:])
    left = len(todo) - sum(stats.values())
    print(f"BİTTİ: {dict(stats)}" if not left else f"SÜRE DOLDU, {left} soru kaldı; aynı hücreyi tekrar çalıştır: {dict(stats)}")


if __name__ == "__main__":
    main()
