"""v0.2 answers every prompt of the preference pool several times (log 039). Two steps:

  python scripts/gen_pref.py prepare          local: renders and tokenizes the prompts, marks the held-out part
  python scripts/gen_pref.py help --scored data/pref/scored.jsonl      local: the prompts without any right answer once more, with help
  python scripts/gen_pref.py run --gguf F --requests R --out O      Kaggle: one llama.cpp server per GPU

Token ids go in and come out, so no template or tokenizer of the server can change a prompt. Answer 0 is greedy, the others
are sampled (temperature 0.8, top_p 0.95, no other sampler, no repetition penalty). All prompts get answer 0 first, then all
get answer 1, and so on: a session that ends early still covers every group. Started again, it continues.
Held-out prompts (10 % of each group, chosen by a hash of the id) are answered too, but only to measure: they never enter training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LLAMA = "b13171"
SLOT, MAX_NEW, MAX_PROMPT = 2048, 1024, 1400
IM_END, HOLDOUT = "<|im_end|>", 0.10
GREEDY = {"temperature": 0.0, "top_k": 1}
SAMPLED = {"temperature": 0.8, "top_p": 0.95, "top_k": 0, "min_p": 0.0, "samplers": ["top_p", "temperature"]}


def held_out(i: str) -> bool:
    return int(hashlib.sha256(f"sezgi-v03:{i}".encode()).hexdigest()[:8], 16) / 2**32 < HOLDOUT


def prepare(a) -> None:
    sys.path.insert(0, str(ROOT))
    from transformers import AutoTokenizer
    from bilgetr.chat_format import render_text
    tok = AutoTokenizer.from_pretrained(a.model)
    stop = tok.convert_tokens_to_ids(IM_END)
    out, long, count = [], 0, {}
    for line in open(a.prompts, encoding="utf-8"):
        r = json.loads(line)
        ids = tok(render_text(r["messages"], r["tools"], add_generation_prompt=True), add_special_tokens=False)["input_ids"]
        if len(ids) > MAX_PROMPT:
            long += 1
            continue
        held = held_out(r["id"])
        n = count.setdefault(r["group"], [0, 0])
        n[held] += 1
        out.append({"id": r["id"], "ids": ids, "held_out": held, "stop": sorted({stop, tok.eos_token_id} - {None})})
    a.out.write_bytes("".join(json.dumps(x) + "\n" for x in out).encode())
    print(json.dumps({"prompts": len(out), "too_long": long, "train / held out": count, "longest": max(len(x["ids"]) for x in out)}, indent=1))


def known_rules() -> list[str]:
    """Every sentence that build_pref_prompts.rule can write, longest first."""
    import random
    from build_pref_prompts import rule
    rng = random.Random(0)
    return sorted({rule(rng)[0] for _ in range(20000)}, key=len, reverse=True)


def with_help(p: dict, greedy: str, rules: list[str]) -> list[list[dict]]:
    """Conversations that lead v0.2 to the right behaviour. Their answers are checked against the ORIGINAL prompt, and only that one is
    trained on: the model learns to do without the help."""
    user, said = (lambda t: {"role": "user", "content": t}), (lambda t: {"role": "assistant", "content": t})
    ms, g = p["messages"], p["group"]
    if g in ("rules", "keep_rule"):
        turn = ms[-1] if g == "rules" else ms[0]
        text = next(r for r in rules if turn["content"].endswith(r))
        q = turn["content"].removesuffix(text).strip() if g == "rules" else ms[-1]["content"]
        return [[user(f"Bundan sonraki sorumda şu kurala uy: {text}"), said("Tamam, bu kurala uyacağım. Sorunu bekliyorum."),
                 user(f"{q}\n\nUnutma, kural şu: {text} Yalnızca kurala uyan cevabı yaz.")],
                [user(q), said(greedy), user(f"Bu cevabı şu kurala tam uyacak biçimde baştan yaz: {text} Yalnızca yeni cevabı yaz.")]]
    if g == "recall":
        return [[*ms[:-1], user(f"{ms[-1]['content']} İlk mesajımda yazmıştım; tek kısa cümleyle söyle.")],
                [ms[0], user(f"{ms[-1]['content']} Bu mesajımda yazıyor; tek kısa cümleyle söyle.")]]
    if g == "tool_ask":
        note = "Bir aracın zorunlu bilgisi kullanıcının mesajında yoksa aracı çağırma ve tahmin etme; eksik bilgiyi kısa bir soruyla iste."
        head = ms[0]["content"] + "\n\n" if ms[0]["role"] == "system" else ""
        rest = ms[1:] if head else ms
        return [[{"role": "system", "content": head + note}, *rest], [*ms[:-1], user(f"{ms[-1]['content']}\n\n(Eksik bilgi varsa önce bana sor, tahmin etme.)")]]
    return []


def helped(a) -> None:
    sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
    from transformers import AutoTokenizer
    from bilgetr.chat_format import render_text
    tok = AutoTokenizer.from_pretrained(a.model)
    prompts = {p["id"]: p for p in map(json.loads, open(a.prompts, encoding="utf-8"))}
    stop = sorted({tok.convert_tokens_to_ids(IM_END), tok.eos_token_id} - {None})
    rules, out, count = known_rules(), [], {}
    for s in map(json.loads, open(a.scored, encoding="utf-8")):
        p, v = prompts[s["id"]], [x["verdict"] for x in s["answers"]]
        if "right" in v or "wrong" not in v:
            continue
        for n, ms in enumerate(with_help(p, s["answers"][0]["text"], rules)):
            ids = tok(render_text(ms, p["tools"], add_generation_prompt=True), add_special_tokens=False)["input_ids"]
            if len(ids) <= MAX_PROMPT:
                out.append({"id": p["id"], "ids": ids, "held_out": s["held_out"], "stop": stop, "first_k": 100 * (n + 1)})
                count[p["group"]] = count.get(p["group"], 0) + 1
    a.out.write_bytes("".join(json.dumps(x) + "\n" for x in out).encode())
    print(json.dumps({"requests": len(out), "by group": count}, indent=1))


def fetch_server(work: Path) -> Path:
    work.mkdir(parents=True, exist_ok=True)
    d = work / "llama"
    for n in (f"llama-{LLAMA}-bin-ubuntu-cuda-12.8-x64", f"cudart-llama-{LLAMA}-bin-ubuntu-cuda-12.8-x64"):
        f, _ = urllib.request.urlretrieve(f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA}/{n}.tar.gz", work / f"{n}.tar.gz")
        with tarfile.open(f) as t:
            t.extractall(d, filter="data")
    return next(d.rglob("llama-server"))


def start(server: Path, gguf: str, gpu: int, port: int, parallel: int, work: Path) -> subprocess.Popen:
    libs = ":".join(sorted({str(p.parent) for p in server.parent.parent.rglob("*.so*")}))
    log = work / f"server{gpu}.log"
    cmd = [str(server), "-m", gguf, "--host", "127.0.0.1", "--port", str(port), "-np", str(parallel), "-c", str(SLOT * parallel), "-ngl", "99",
           "--override-kv", "tokenizer.ggml.pre=str:llama-bpe"]  # this release does not know "bilge"; it only ever sees token ids
    p = subprocess.Popen(cmd, stdout=log.open("w"), stderr=subprocess.STDOUT, env={
        **os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "LD_LIBRARY_PATH": libs + ":" + os.environ.get("LD_LIBRARY_PATH", "")})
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


def complete(port: int, r: dict, k: int) -> dict:
    """One answer as token ids. `done`: the model ended it itself."""
    body = {"prompt": r["ids"], "n_predict": min(MAX_NEW, SLOT - len(r["ids"]) - 8), "seed": 1000 + k, "repeat_penalty": 1.0,
            "return_tokens": True, "cache_prompt": False, **(GREEDY if k % 100 == 0 else SAMPLED)}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
    d = json.load(urllib.request.urlopen(req, timeout=1800))
    tokens = d["tokens"]
    end = next((i for i, t in enumerate(tokens) if t in r["stop"]), None)
    return {"id": r["id"], "k": k, "tokens": tokens[:end], "done": end is not None or d.get("stop_type") == "eos"}


def run(a) -> None:
    end = time.time() + a.hours * 3600
    rows = [json.loads(line) for line in open(a.requests, encoding="utf-8")]
    if a.limit:
        rows = rows[::max(1, len(rows) // a.limit)]
    have = set()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if a.out.exists():
        for line in a.out.read_text().splitlines():
            try:
                d = json.loads(line)
                have.add((d["id"], d["k"]))
            except ValueError:  # half a line from a lost session
                pass
    todo = [(r, k) for j in range(a.samples) for r in rows for k in [r.get("first_k", 0) + j] if (r["id"], k) not in have]
    gpus = int(subprocess.run("nvidia-smi -L | wc -l", shell=True, capture_output=True, text=True).stdout)
    server = fetch_server(a.work)
    procs = [start(server, a.gguf, g, 8100 + g, a.parallel, a.work) for g in range(gpus)]
    print(f"{len(have)} answers kept, {len(todo)} to write, {gpus} GPUs;",
          subprocess.run("nvidia-smi --query-gpu=memory.used --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.split("\n"), flush=True)
    ports: queue.Queue = queue.Queue()
    for _ in range(a.parallel):
        for g in range(gpus):
            ports.put(8100 + g)
    lock, t0, n, tokens, errors = threading.Lock(), time.time(), 0, 0, []
    f = a.out.open("a", encoding="utf-8")

    def work(x) -> None:
        nonlocal n, tokens
        if time.time() > end or len(errors) > 20:
            return
        port = ports.get()
        try:
            d = complete(port, *x)
        except Exception as e:  # noqa: BLE001 - counted; more than 20 stop the run
            with lock:
                errors.append(repr(e))
                print("error", x[0]["id"], repr(e)[:200], flush=True)
            return
        finally:
            ports.put(port)
        with lock:
            f.write(json.dumps(d) + "\n")
            f.flush()
            n, tokens = n + 1, tokens + len(d["tokens"])
            if n % 250 == 0:
                s = time.time() - t0
                print(f"{n}/{len(todo)} answers, {tokens / s:.0f} tokens/s, {s / 60:.0f} min, about {s / n * (len(todo) - n) / 60:.0f} min left", flush=True)

    with ThreadPoolExecutor(a.parallel * gpus) as ex:
        list(ex.map(work, todo))
    for p in procs:
        p.terminate()
    print(f"wrote {n} answers, {tokens} tokens, {len(errors)} errors, {(time.time() - t0) / 60:.0f} min", flush=True)
    if len(errors) > 20:
        raise SystemExit("too many errors: " + errors[0])


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--prompts", type=Path, default=ROOT / "data/pref/prompts.jsonl")
    p.add_argument("--out", type=Path, default=ROOT / "data/pref/requests.jsonl")
    p.add_argument("--model", default="BILGEM-AI/Bilge-9B-base")
    p = sub.add_parser("help")
    p.add_argument("--scored", type=Path, default=ROOT / "data/pref/scored.jsonl")
    p.add_argument("--prompts", type=Path, default=ROOT / "data/pref/prompts.jsonl")
    p.add_argument("--out", type=Path, default=ROOT / "data/pref/requests_help.jsonl")
    p.add_argument("--model", default="BILGEM-AI/Bilge-9B-base")
    p = sub.add_parser("run")
    p.add_argument("--gguf", required=True)
    p.add_argument("--requests", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--work", type=Path, default=Path("/tmp/pref"))
    p.add_argument("--samples", type=int, default=5, help="answers per prompt, the greedy one included")
    p.add_argument("--parallel", type=int, default=12, help="per GPU")
    p.add_argument("--hours", type=float, default=7)
    p.add_argument("--limit", type=int)
    a = ap.parse_args()
    {"prepare": prepare, "help": helped, "run": run}[a.cmd](a)


if __name__ == "__main__":
    main()
