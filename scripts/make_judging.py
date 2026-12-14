"""One HTML page on which the author scores answers of the skill test without seeing which model wrote them (log 035).

Open questions only (no automatic check), spread over the groups, all answers in shuffled order. Questions in which an answer
names a model or its developer are left out. The page works offline; the scores are saved in the browser and downloaded as
puanlar.json. The key (number -> question, model) goes to a separate file that must not be opened before scoring is finished.

  python scripts/make_judging.py --out outputs/puanlama
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["sezgi-v01", "sezgi-v02", "mert-bilge"]
NAMES = re.compile(r"sezgi|bilge|mert|abdullah|bilgem|t[üu]b[iİ]tak", re.I)

PAGE = """<!DOCTYPE html>
<html lang="tr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Sezgi: kör puanlama</title>
<style>
:root{color-scheme:light dark}
body{font:17px/1.55 system-ui,sans-serif;max-width:800px;margin:0 auto;padding:20px 16px 130px}
h1{font-size:1.25rem;margin:0}.k{opacity:.7;font-size:.9rem}
.t{white-space:pre-wrap;overflow-wrap:anywhere;border-radius:10px;padding:10px 14px;margin:8px 0;background:#8881}
.s{border-left:4px solid #888}.c{border-left:4px solid #257de0}.son{background:#257de01f}
#alt{position:fixed;bottom:0;left:0;right:0;background:Canvas;border-top:1px solid #8886;padding:10px;display:flex;gap:8px;justify-content:center;flex-wrap:wrap}
button{font:inherit;padding:10px 16px;border-radius:8px;border:1px solid #8888;cursor:pointer;background:ButtonFace;color:ButtonText}
button.sec{background:#257de0;color:#fff;border-color:#257de0}button:focus-visible{outline:3px solid #f47230}
</style></head><body>
<h1>Kör puanlama</h1><p class="k" id="sayac" aria-live="polite"></p><main id="m"></main>
<div id="alt"><button id="geri">← Geri</button><button data-p="0">0 · Yanlış</button><button data-p="1">1 · Kısmen</button><button data-p="2">2 · İyi ve tam</button><button id="ileri">İleri →</button><button id="indir">Puanları indir</button></div>
<script>
const V=__DATA__,A="sezgi-puan-__ID__";let P={},n=0;try{P=JSON.parse(localStorage.getItem(A)||"{}")}catch(e){}
const bos=()=>V.findIndex(v=>!(v.no in P));n=Math.max(0,bos());
const el=(c,t,b)=>{const d=document.createElement("div");if(b){const h=document.createElement("div");h.className="k";h.textContent=b;d.append(h)}const x=document.createElement("div");x.className="t "+c;x.textContent=t;d.append(x);return d};
function ciz(){const v=V[n],m=document.getElementById("m");m.replaceChildren();
v.soru.forEach((s,i)=>{const son=i==v.soru.length-1;m.append(el("s",s,son?"Soru":"Önceki mesaj"));m.append(el(son?"c son":"c",v.cevap[i],son?"PUANLANACAK CEVAP":"Modelin önceki cevabı"))});
if(!v.bitti)m.append(el("","Bu cevap uzunluk sınırına takılıp yarıda kaldı."));
if(v.dogru)m.append(el("",v.dogru,"Beklenen cevap"));m.append(el("",v.olcut,"Neye bakmalı?"));
const k=Object.keys(P).length;document.getElementById("sayac").textContent=`${n+1}. cevap / ${V.length} · ${k} tanesi puanlandı`+(k==V.length?" · Hepsi bitti, puanları indir":"");
document.querySelectorAll("[data-p]").forEach(b=>{const s=P[v.no]==b.dataset.p;b.className=s?"sec":"";b.setAttribute("aria-pressed",s)});scrollTo(0,0)}
function ver(p){P[V[n].no]=p;try{localStorage.setItem(A,JSON.stringify(P))}catch(e){}if(n<V.length-1)n++;ciz()}
function git(d){n=Math.min(V.length-1,Math.max(0,n+d));ciz()}
document.querySelectorAll("[data-p]").forEach(b=>b.onclick=()=>ver(+b.dataset.p));geri.onclick=()=>git(-1);ileri.onclick=()=>git(1);
indir.onclick=()=>{const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([JSON.stringify({id:"__ID__",puan:P})],{type:"application/json"}));a.download="puanlar.json";a.click()};
onkeydown=e=>{if("012".includes(e.key))ver(+e.key);else if(e.key=="ArrowLeft")git(-1);else if(e.key=="ArrowRight")git(1)};ciz();
</script></body></html>"""


def choose(items: list[dict], answers: dict[str, dict], n: int, rng: random.Random) -> list[dict]:
    """n open questions, taken in turn from each group."""
    groups: dict[str, list[dict]] = {}
    for it in items:
        if not it.get("kontrol") and not it.get("yalniz_sezgi") and it["grup"] != "kod" \
                and not any(NAMES.search(t) for a in answers.values() for t in a[it["id"]]["cevaplar"]):
            groups.setdefault(it["grup"], []).append(it)
    for g in groups.values():
        rng.shuffle(g)
    names, out = sorted(groups), []
    rng.shuffle(names)
    while len(out) < n and any(groups.values()):
        for g in names:
            if groups[g] and len(out) < n:
                out.append(groups[g].pop())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", type=Path, default=ROOT / "docs/runs/sezgitest")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/puanlama")
    ap.add_argument("--questions", type=int, default=16)
    ap.add_argument("--seed", type=int, default=34)
    a = ap.parse_args()
    read = lambda f: [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]  # noqa: E731
    items = read(ROOT / "eval/sezgitest/items.jsonl")
    answers = {m: {r["id"]: r for r in read(a.answers / m / "sezgitest.jsonl")} for m in MODELS}
    rng = random.Random(a.seed)
    cards = [(it, m) for it in choose(items, answers, a.questions, rng) for m in MODELS]
    rng.shuffle(cards)
    data = [{"no": i, "soru": it["turlar"], "cevap": answers[m][it["id"]]["cevaplar"], "bitti": all(answers[m][it["id"]]["bitti"]),
             "dogru": str(it.get("cevap") or ""), "olcut": it["olcut"]} for i, (it, m) in enumerate(cards, 1)]
    a.out.mkdir(parents=True, exist_ok=True)
    page = PAGE.replace("__ID__", f"{a.seed}-{len(data)}").replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
    (a.out / "puanlama.html").write_text(page, encoding="utf-8")
    (a.out / "anahtar_ACMA.json").write_text(json.dumps([{"no": i, "id": it["id"], "grup": it["grup"], "model": m} for i, (it, m) in enumerate(cards, 1)]), encoding="utf-8")
    print(len(data), "answers to", len(cards) // len(MODELS), "questions, groups:", sorted({it["grup"] for it, _ in cards}))


if __name__ == "__main__":
    main()
