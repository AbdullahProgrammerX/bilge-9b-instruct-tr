"""Consistency checks for the bilingual documentation system (see docs/README.md).

- RESEARCH_LOG.md (EN) and tr/ARASTIRMA_GUNLUGU.md (TR) have the same entry numbers, in order,
  each with a date line, and the same date per entry.
- Each log's index table links to every entry with a working GitHub anchor.
- Every row of experiments.csv names an existing log entry, a known status, and artifact paths that exist.

Exit code 0 if everything is consistent; prints one line per problem otherwise.
"""
from __future__ import annotations

import csv
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
EN_LOG = DOCS / "RESEARCH_LOG.md"
TR_LOG = DOCS / "tr" / "ARASTIRMA_GUNLUGU.md"
REGISTRY = DOCS / "experiments.csv"
STATUSES = {"planned", "running", "done", "failed", "cancelled"}
DATE_RE = {"en": re.compile(r"^\*\*Date:\*\* (\d{4}-\d{2}-\d{2})"),
           "tr": re.compile(r"^\*\*Tarih:\*\* (\d{4}-\d{2}-\d{2})")}


def github_slug(heading: str) -> str:
    """GitHub's heading anchor: lowercase, drop punctuation except '-' and '_', spaces to '-'."""
    out = []
    for ch in heading.strip().lower():
        if ch in " ":
            out.append("-")
        elif ch in "-_" or unicodedata.category(ch)[0] in "LN":
            out.append(ch)
    return "".join(out)


def parse_log(path: Path, lang: str):
    """Return ({number: (slug, date)}, [anchors linked from the index])."""
    lines = path.read_text(encoding="utf-8").splitlines()
    entries, order = {}, []
    for i, line in enumerate(lines):
        m = re.match(r"^## (\d{3}) · (.+)$", line)
        if m:
            date = None
            for nxt in lines[i + 1:i + 3]:
                d = DATE_RE[lang].match(nxt)
                if d:
                    date = d.group(1)
            entries[m.group(1)] = (github_slug(line[3:]), date)
            order.append(m.group(1))
    links = re.findall(r"^\| \[(\d{3})\]\(#([^)]+)\)", "\n".join(lines), flags=re.M)
    return entries, order, links


def check() -> list[str]:
    problems = []
    logs = {}
    for lang, path in (("en", EN_LOG), ("tr", TR_LOG)):
        if not path.exists():
            problems.append(f"missing {path.relative_to(ROOT)}")
            continue
        entries, order, links = parse_log(path, lang)
        logs[lang] = (entries, order)
        name = path.relative_to(ROOT)
        if order != sorted(order):
            problems.append(f"{name}: entries out of order {order}")
        for num, (slug, date) in entries.items():
            if date is None:
                problems.append(f"{name}: entry {num} has no date line")
        linked = {num: anchor for num, anchor in links}
        for num, (slug, _) in entries.items():
            if num not in linked:
                problems.append(f"{name}: index table has no row for {num}")
            elif linked[num] != slug:
                problems.append(f"{name}: index link for {num} is #{linked[num]}, heading anchor is #{slug}")
    if len(logs) == 2:
        (en, en_order), (tr, tr_order) = logs["en"], logs["tr"]
        if en_order != tr_order:
            problems.append(f"entry numbers differ: EN {en_order} vs TR {tr_order}")
        for num in set(en) & set(tr):
            if en[num][1] != tr[num][1]:
                problems.append(f"entry {num}: date EN {en[num][1]} vs TR {tr[num][1]}")
    known = set(logs.get("en", ({}, []))[0])
    if not REGISTRY.exists():
        problems.append("missing docs/experiments.csv")
        return problems
    with REGISTRY.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    seen = set()
    for row in rows:
        rid = row["id"]
        if rid in seen:
            problems.append(f"experiments.csv: duplicate id {rid}")
        seen.add(rid)
        if row["status"] not in STATUSES:
            problems.append(f"experiments.csv {rid}: unknown status {row['status']!r}")
        for num in filter(None, row["log"].split("/")):
            if num not in known:
                problems.append(f"experiments.csv {rid}: log entry {num} does not exist")
        for art in filter(None, (a.strip() for a in row["artifacts"].split(";"))):
            if not (ROOT / art).exists():
                problems.append(f"experiments.csv {rid}: artifact {art} not found")
    return problems


if __name__ == "__main__":
    found = check()
    for p in found:
        print(p)
    print("docs OK" if not found else f"{len(found)} problem(s)")
    sys.exit(1 if found else 0)
