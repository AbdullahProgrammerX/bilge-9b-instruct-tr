"""Build the v0.1 SFT data mix from the raw sources in data/raw/.

Steps (each step's drop counts are written to the stats file):
  1. load + convert every source to the canonical record format (bilgetr/chat_format.py)
  2. source-specific cleaning (Marul identity handling, judge-score filters, ...)
  3. structural validation (role order, non-empty turns, tool-call schema checks)
  4. exact deduplication on the normalized first user turn (across sources)
  5. optional token-length statistics and max-length filter with the Bilge tokenizer
  6. per-source caps, train/validation split, write JSONL + stats

Usage:
  python scripts/download_raw.py
  python scripts/build_sft_data.py --tokenizer BILGEM-AI/Bilge-9B-base
  python scripts/build_sft_data.py --no-marul        # Marul-free fallback / ablation
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bilgetr.chat_format import render_segments  # noqa: E402

RAW = Path("data/raw")
STATS: dict = collections.defaultdict(lambda: collections.Counter())


def nfc(s: str | None) -> str:
    return unicodedata.normalize("NFC", s or "").strip()


def drop(source: str, reason: str) -> None:
    STATS[source][f"drop:{reason}"] += 1


# ---------------------------------------------------------------- Marul-SFT-TR
# "marul" alone is also the vegetable (lettuce): 373 assistant turns use it in recipes, so only the
# org forms count. "Yedikule" is also a fortress/district in Istanbul: keep those in user turns.
ORG_RE = re.compile(r"marul[\s\-]?ai\b|marul\.ai|marulai", re.I)
IDENTITY_RE = re.compile(r"yedikule|marul[\s\-]?ai\b|marul\.ai|marulai", re.I)
# System prompts that state Yedikule's model facts, which are false for a Bilge-9B fine-tune.
FALSE_FACTS_RE = re.compile(r"sıfırdan eğit|202 ?milyon|202M\b|2048 token|24[,.]3 milyar|48 bin", re.I)
# Org mentions that describe Marul AI as a company with products (web site, mobile/Android app, Play Store,
# founder). They are false for our model, whose developer is a person, so such rows are dropped (log 013).
ORG_PRODUCT_RE = re.compile(
    r"marul[\s\-]?ai(?:'?[ıi]n)?\W{0,3}(?:web|mobil|uygulama|android)|marulai\.com|marul\.ai\b|play store"
    r"|marul[\s\-]?ai'?[ıi]n kurucu|marul[\s\-]?ai'?[ıi] kim kurdu|marul[\s\-]?ai'?[ıi] (?:ne zaman )?kur", re.I)
# Phrasings that only read well for an organization: rewritten before the generic replacement.
ORG_REWRITES = [
    (re.compile(r"marul[\s\-]?ai'da geliştiril", re.I), "{org} tarafından geliştiril"),
    (re.compile(r"marul[\s\-]?ai ekibi seni", re.I), "{org} seni"),
]
YEDIKULE_RE = re.compile(r"Yedikule(?!\W{0,3}(?:hisar|zindan|kale|sur|semt|kap[ıi]|istasyon|mahalle))", re.I)


def load_marul(name: str, org: str) -> list[dict]:
    """Marul-SFT-TR (Apache-2.0 + NOTICE). See research log 004/005.

    - reasoning_content is dropped (v0.1 trains a non-thinking model; kept for a later variant).
    - rows where an assistant turn talks about Yedikule/Marul are dropped: those are identity
      claims with facts that are false for our model (202M params, trained from scratch,
      2048 context) and fake image URLs on marul.ai.
    - in system and user turns the persona name and org are replaced. The replacement name must
      end in a front vowel (e/i) so Turkish suffixes after the apostrophe stay correct
      (Yedikule'sin, Yedikule'ye, Yedikule'nin ...).
    """
    out = []
    path = RAW / "marul" / "marul_sft_tr.jsonl"
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            STATS["marul"]["raw"] += 1
            msgs = r["messages"]
            if any(m["role"] == "assistant" and (IDENTITY_RE.search(m["content"] or "")
                                                 or IDENTITY_RE.search(m.get("reasoning_content") or ""))
                   for m in msgs):
                drop("marul", "assistant_identity")
                continue
            if any(m["role"] == "system" and FALSE_FACTS_RE.search(m["content"] or "") for m in msgs):
                drop("marul", "system_false_model_facts")
                continue
            if any(m["role"] == "tool" and ORG_RE.search(m["content"] or "") for m in msgs):
                drop("marul", "tool_result_marul_service")  # fake marul.ai image/support services
                continue
            if any(m["role"] in ("system", "user") and ORG_PRODUCT_RE.search(m["content"] or "") for m in msgs):
                drop("marul", "org_product_context")
                continue
            new = []
            for m in msgs:
                content = nfc(m["content"])
                if m["role"] in ("system", "user"):
                    content = YEDIKULE_RE.sub(name, content)
                    for rx, rep in ORG_REWRITES:
                        content = rx.sub(rep.format(org=org), content)
                    content = ORG_RE.sub(org, content)
                nm = {"role": m["role"], "content": content}
                if m["role"] == "assistant" and m.get("tool_calls"):
                    calls = []
                    for tc in m["tool_calls"]:
                        fn = tc["function"]
                        args = fn["arguments"]
                        try:
                            args = json.loads(args) if isinstance(args, str) else args
                        except json.JSONDecodeError:
                            args = None
                        calls.append({"name": fn["name"], "arguments": args})
                    nm["tool_calls"] = calls
                new.append(nm)
            tools = r.get("tools")
            if isinstance(tools, str):
                tools = json.loads(tools)
            out.append({"id": f"marul-{i:06d}", "source": "marul", "tools": tools or None, "messages": new})
    return out


# ---------------------------------------------------------------- EuroMultiSynth-Instruct (tr)
def load_ems(min_score: int) -> list[dict]:
    df = pd.read_parquet(RAW / "euromultisynth" / "data" / "tr" / "train-00000-of-00001.parquet")
    out = []
    for row in df.itertuples(index=False):
        STATS["euromultisynth"]["raw"] += 1
        if row.judge_score < min_score:
            drop("euromultisynth", f"judge_score<{min_score}")
            continue
        msgs = [{"role": m["role"], "content": nfc(m["content"])} for m in row.messages]
        out.append({"id": f"ems-{row.id}", "source": "euromultisynth", "tools": None,
                    "messages": msgs, "meta": {"domain": row.domain}})
    return out


# ---------------------------------------------------------------- Aya (Turkish, human-written)
def load_aya(min_chars: int) -> list[dict]:
    df = pd.read_parquet(RAW / "aya" / "data" / "train-00000-of-00001.parquet")
    df = df[df.language == "Turkish"]
    out = []
    for i, row in enumerate(df.itertuples(index=False)):
        STATS["aya"]["raw"] += 1
        q, a = nfc(row.inputs), nfc(row.targets)
        if len(a) < min_chars:
            drop("aya", f"answer<{min_chars}chars")
            continue
        out.append({"id": f"aya-{i:05d}", "source": "aya", "tools": None,
                    "messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]})
    return out


# ---------------------------------------------------------------- turkish-tool-calling-10k
def load_tool10k(min_score: float, max_calls: int) -> list[dict]:
    df = pd.read_parquet(RAW / "tool10k" / "data" / "train-00000-of-00001.parquet")
    out = []
    for row in df.itertuples(index=False):
        STATS["tool10k"]["raw"] += 1
        judge = json.loads(row.judge)
        if judge.get("verdict") != "accept" or judge.get("score", 0) < min_score:
            drop("tool10k", "judge_reject_or_low")
            continue
        calls_raw = json.loads(row.assistant_calls) if row.assistant_calls else []
        if not calls_raw or len(calls_raw) > max_calls:
            drop("tool10k", f"calls_0_or_>{max_calls}")
            continue
        calls = []
        for c in calls_raw:
            args = c["function"]["arguments"]
            try:
                args = json.loads(args) if isinstance(args, str) else args
            except json.JSONDecodeError:
                args = None
            calls.append({"name": c["function"]["name"], "arguments": args})
        msgs = [{"role": m["role"], "content": nfc(m["content"])} for m in json.loads(row.messages)]
        msgs.append({"role": "assistant", "content": "", "tool_calls": calls})
        out.append({"id": f"t10k-{row.id}", "source": "tool10k", "tools": json.loads(row.tools), "messages": msgs})
    return out


# ---------------------------------------------------------------- validation
def validate(rec: dict) -> str | None:
    """Return a drop reason, or None if the record is well-formed."""
    msgs = rec["messages"]
    if not msgs:
        return "empty"
    body = msgs[1:] if msgs[0]["role"] == "system" else msgs
    if any(m["role"] == "system" for m in body):
        return "system_not_first"
    if not body or body[0]["role"] != "user":
        return "first_not_user"
    if body[-1]["role"] != "assistant":
        return "last_not_assistant"
    tool_names = {t["function"]["name"]: t["function"] for t in (rec["tools"] or [])}
    prev = None
    pending_calls = 0
    for m in body:
        r = m["role"]
        if r == "user" and prev not in (None, "assistant"):
            return "bad_order_user"
        if r == "assistant" and prev not in ("user", "tool"):
            return "bad_order_assistant"
        if r == "tool":
            if pending_calls <= 0:
                return "tool_without_call"
            pending_calls -= 1
        if r in ("user", "tool") and not m["content"]:
            return f"empty_{r}"
        if r == "assistant":
            calls = m.get("tool_calls") or []
            if not m["content"] and not calls:
                return "empty_assistant"
            for c in calls:
                if c["name"] not in tool_names:
                    return "call_unknown_tool"
                if not isinstance(c["arguments"], dict):
                    return "call_args_not_object"
                required = tool_names[c["name"]].get("parameters", {}).get("required", [])
                if any(k not in c["arguments"] for k in required):
                    return "call_missing_required"
            pending_calls = len(calls)
        prev = r
    return None


def first_user_key(rec: dict) -> str:
    u = next(m["content"] for m in rec["messages"] if m["role"] == "user")
    return hashlib.sha1(re.sub(r"\s+", " ", u.lower()).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--no-marul", action="store_true", help="exclude Marul-SFT-TR (fallback / ablation)")
    ap.add_argument("--no-identity", action="store_true", help="exclude the template identity set (log 010)")
    ap.add_argument("--developer", default="Abdullah Doğan",
                    help="developer named in the identity set (used only with 'tarafından')")
    ap.add_argument("--assistant-name", default="Sezgi",
                    help="replaces 'Yedikule'; must end in e/i for correct Turkish suffixes")
    ap.add_argument("--org-name", default="Abdullah Doğan",
                    help="replaces 'Marul AI' in system/user turns; should end in a back-vowel syllable + "
                         "consonant so \"'ın\", \"'a\" suffixes written for 'AI' stay correct")
    ap.add_argument("--ems-min-score", type=int, default=10)
    ap.add_argument("--aya-min-chars", type=int, default=20)
    ap.add_argument("--t10k-min-score", type=float, default=0.9)
    ap.add_argument("--t10k-max-calls", type=int, default=6)
    ap.add_argument("--cap", nargs="*", default=["euromultisynth=12000", "tool10k=4000"],
                    help="per-source caps applied after cleaning, e.g. marul=40000")
    ap.add_argument("--val-frac", type=float, default=0.01)
    ap.add_argument("--tokenizer", default=None, help="HF id/path; enables token stats and --max-tokens")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    if args.assistant_name[-1].lower() not in "ei":
        sys.exit("--assistant-name must end in a front vowel (e/i) to keep Turkish suffixes correct")

    records: list[dict] = []
    if not args.no_marul:
        records += load_marul(args.assistant_name, args.org_name)
    records += load_ems(args.ems_min_score)
    records += load_aya(args.aya_min_chars)
    records += load_tool10k(args.t10k_min_score, args.t10k_max_calls)
    if not args.no_identity:
        from bilgetr.identity import build_identity
        records += build_identity(args.assistant_name, args.developer, seed=args.seed)

    # validate
    valid = []
    for rec in records:
        reason = validate(rec)
        if reason:
            drop(rec["source"], f"invalid:{reason}")
        else:
            valid.append(rec)

    # exact dedup on first user turn (shuffle first so no source is systematically preferred)
    rng.shuffle(valid)
    seen: set[str] = set()
    deduped = []
    for rec in valid:
        k = first_user_key(rec)
        if k in seen:
            drop(rec["source"], "duplicate_first_user")
            continue
        seen.add(k)
        deduped.append(rec)

    # token lengths
    if args.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.tokenizer)
        kept = []
        for rec in deduped:
            segs = render_segments(rec["messages"], rec["tools"])
            n_all = n_train = 0
            for text, trained in segs:
                n = len(tok(text, add_special_tokens=False)["input_ids"])
                n_all += n
                n_train += n if trained else 0
            if n_all > args.max_tokens:
                drop(rec["source"], f"tokens>{args.max_tokens}")
                continue
            rec["n_tokens"], rec["n_train_tokens"] = n_all, n_train
            kept.append(rec)
        deduped = kept

    # caps
    caps = dict(c.split("=") for c in args.cap)
    by_src = collections.defaultdict(list)
    for rec in deduped:
        by_src[rec["source"]].append(rec)
    final = []
    for src, recs in by_src.items():
        cap = int(caps.get(src, len(recs)))
        if len(recs) > cap:
            STATS[src]["drop:cap"] += len(recs) - cap
        final += recs[:cap]  # already shuffled
    rng.shuffle(final)

    # split per source
    train, val = [], []
    counters = collections.Counter()
    totals = collections.Counter(r["source"] for r in final)
    for rec in final:
        s = rec["source"]
        if counters[s] < max(1, int(totals[s] * args.val_frac)):
            val.append(rec)
            counters[s] += 1
        else:
            train.append(rec)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("val", val)):
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for rec in rows:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # stats
    summary: dict = {"args": vars(args), "sources": {}}
    for src in sorted(set(STATS) | set(totals)):
        recs = by_src.get(src, [])
        kept = [r for r in final if r["source"] == src]
        s = dict(STATS[src])
        s["final"] = len(kept)
        s["multi_turn"] = sum(1 for r in kept if sum(m["role"] == "user" for m in r["messages"]) > 1)
        s["with_tools"] = sum(1 for r in kept if r["tools"])
        s["with_tool_call"] = sum(1 for r in kept if any(m.get("tool_calls") for m in r["messages"]))
        if kept and "n_tokens" in kept[0]:
            toks = sorted(r["n_tokens"] for r in kept)
            s["tokens_total"] = sum(toks)
            s["train_tokens_total"] = sum(r["n_train_tokens"] for r in kept)
            s["tokens_p50"] = toks[len(toks) // 2]
            s["tokens_p95"] = toks[int(len(toks) * 0.95)]
            s["tokens_max"] = toks[-1]
        summary["sources"][src] = s
    summary["train"], summary["val"] = len(train), len(val)
    (out / "stats.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
