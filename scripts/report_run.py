"""The training report: every curve, test result and matrix of one run, for people and for further analysis (log 033).

Reads only files that the training job left on Drive, needs no GPU, and shows whatever exists: during training the loss curves of the
newest checkpoint, afterwards also the measurements. Writes into <run>/rapor:
  rapor.md + *.png   for reading; show() displays them in a notebook
  *.svg, en/         every chart also as a vector file and with English labels, for the papers, the model card and the documentation
  rapor.json         the same numbers in full
and <run>/sezgi_v02_rapor.zip with both, the answers of the model and the log.

  python scripts/report_run.py --run /content/drive/MyDrive/sezgi_v02/v02 --pack eval_data
"""
from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bilgetr import tooltr  # noqa: E402
from bilgetr.evalsuite import LETTERS, MC_TASKS, load_task  # noqa: E402
from compare_evals import paired  # noqa: E402
from evaluate import read_jsonl, wilson  # noqa: E402

NEW = "sezgi-v02"
# the colour belongs to the model, in every chart (palette checked for colour blindness in this order)
MODELS = {NEW: ("Sezgi v0.2", "#257de0"), "sezgi-v01": ("Sezgi v0.1", "#f47230"),
          "bilge-base": ("Ham Bilge", "#00b894"), "mert-bilge": ("mert-bilge", "#f2a600")}
TESTS = {"arc": "ARC (fen)", "hellaswag": "HellaSwag (devamını seç)", "piqa": "PIQA (günlük akıl)", "gsm8k": "GSM8K (matematik)",
         "tooltr": "Araç çağırma"}
CATS = {"full": "bilgi tam", "missing": "bilgi eksik", "multi": "birden çok çağrı", "none": "araç gerekmez", "followup": "sonuçtan sonra"}
EN = {  # English labels of the charts
    "Ham Bilge": "Bilge base", "ARC (fen)": "ARC (science)", "HellaSwag (devamını seç)": "HellaSwag (continuation)", "PIQA (günlük akıl)": "PIQA (common sense)",
    "GSM8K (matematik)": "GSM8K (maths)", "Araç çağırma": "Tool calling", "tümü": "all",
    "Eğitim ve doğrulama kaybı (düşük olan iyi)": "Training and validation loss (lower is better)", "eğitim, her 5 adım": "training, every 5 steps",
    "eğitim, yumuşatılmış": "training, smoothed", "doğrulama (eğitimde görülmeyen veri)": "validation (data not seen in training)", "adım": "step",
    "Eğitimin sağlığı": "Training health", "öğrenme hızı": "learning rate", "gradyan büyüklüğü": "gradient norm",
    "hız (token/sn, oturum ortalaması)": "speed (tokens/s, session average)", "Eğitim verisi": "Training data", "modelin öğrendiği token (milyon)": "trained tokens (millions)",
    "satır": "rows", "konuşma uzunluğu (token) ve satır sayısı": "conversation length (tokens) and number of rows",
    "Hangi veri türünde ne kadar öğrendi?": "Validation by data source", "doğrulama kaybı (düşük olan iyi)": "validation loss (lower is better)",
    "sıradaki tokeni doğru bilme, % (yüksek olan iyi)": "next-token accuracy, % (higher is better)",
    "Sınav sonuçları, doğru yüzdesi (çizgiler %95 güven aralığı)": "Test results, % correct (lines: 95% confidence intervals)",
    "doğru şık": "correct choice", "seçilen şık": "chosen choice", "Araç çağırma kararı": "Decision to call a tool", "çağırmalı": "should call", "çağırmamalı": "should not call",
    "çağırdı": "called", "çağırmadı": "did not call", "doğrusu": "correct action", "modelin yaptığı": "what the model did",
    "Araç soruları, türüne göre tamamen doğru cevap": "Tool questions, fully correct answers by type",
    "bilgi tam": "complete request", "bilgi eksik": "missing information", "birden çok çağrı": "several calls", "araç gerekmez": "no tool needed", "sonuçtan sonra": "after a result"}
SAME = {"Sezgi v0.2", "Sezgi v0.1", "mert-bilge"}
LANG = "tr"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def read_json(f: Path):
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def history(run: Path) -> tuple[list[dict], int | None, int | None]:
    """(log lines, step reached, planned steps): from the finished run, else from the newest readable checkpoint."""
    s = read_json(run / "summary.json") or {}
    best = (s.get("log_history", []), s.get("steps"), s.get("planned_steps"))
    for c in run.glob("checkpoint-*"):
        try:
            t = json.loads((c / "trainer_state.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):  # still being copied
            continue
        if t["global_step"] > (best[1] or 0):
            best = (t["log_history"], t["global_step"], t["max_steps"])
    return best


def collect(run: Path, pack: Path | None) -> dict:
    log, step, planned = history(run)
    s = read_json(run / "summary.json") or {}
    rep = {"adim": step, "planlanan": planned, "ayarlar": read_json(run / "run_config.json"), "gecmis": log,
           "ozet": {k: v for k, v in s.items() if k not in ("log_history", "samples")}, "ornekler": s.get("samples", []),
           "veri": read_json(pack / "veri_profili.json") if pack else None}

    val = {}
    for f in sorted((run / "olcum").glob("val_*.json")):
        by: dict = {}
        for r in read_json(f)["rows"]:
            for k in (r["source"], "tümü"):
                b = by.setdefault(k, {"satir": 0, "token": 0, "loss": 0.0, "hit": 0})
                b["satir"] += 1
                b["token"] += r["n"]
                b["loss"] += r["loss"]
                b["hit"] += r["hit"]
        val[f.stem[4:]] = {k: {"satir": b["satir"], "token": b["token"], "kayip": b["loss"] / b["token"], "isabet": b["hit"] / b["token"]} for k, b in by.items()}
    rep["dogrulama"] = val

    res = {t: {} for t in TESTS}
    for m in MODELS:
        d = run / "olcum/sonuc" / m if m == NEW else (pack / "onceki" / m if pack else None)
        for t in TESTS if d else ():
            if rows := read_jsonl(d / f"{t}.jsonl"):
                res[t][m] = {r["id"]: r for r in rows}
    rep["testler"], rep["karsilastirma"], rep["harf_matrisi"], rep["arac_matrisi"], rep["arac_turleri"] = {}, {}, {}, {}, {}
    for t, by in res.items():
        for m, rows in by.items():
            n, k = len(rows), sum(r["correct"] for r in rows.values())
            rep["testler"].setdefault(t, {})[m] = {"n": n, "dogru": k, "oran": k / n, "aralik95": wilson(k, n)}
            if t in MC_TASKS:
                size = 1 + max(max(r["gold"], r["pred"]) for r in rows.values())
                mat = [[0] * size for _ in range(size)]
                for r in rows.values():
                    mat[r["gold"]][r["pred"]] += 1
                rep["harf_matrisi"].setdefault(t, {})[m] = mat
            if t == "tooltr":
                mat = [[0, 0], [0, 0]]
                for r in rows.values():
                    mat["calls" not in r["gold"]][not r["tried_call"]] += 1
                rep["arac_matrisi"][m] = mat
                rep["arac_turleri"][m] = {c: [sum(r["correct"] for r in rows.values() if r["cat"] == c), sum(r["cat"] == c for r in rows.values())]
                                          for c in tooltr.CATEGORIES}
        for m in by:
            ids = sorted(by[m].keys() & by.get(NEW, {}).keys())
            if m != NEW and ids:
                rep["karsilastirma"].setdefault(t, {})[m] = paired([by[NEW][i]["correct"] for i in ids], [by[m][i]["correct"] for i in ids])
    rep["yanlislar"] = {}
    for t in ("gsm8k", "tooltr"):
        rows = res[t].get(NEW)
        if rows and pack:
            for it in load_task(t, pack):
                r = rows.get(it["id"])
                if r and not r["correct"]:
                    rep["yanlislar"].setdefault(t, []).append({"id": it["id"], "soru": it["messages"][-1]["content"], "dogrusu": it["gold"], "cevap": r["output"]})
    return rep


# ---------------------------------------------------------------- charts

def L(s: str) -> str:
    """The label in the language of the chart being drawn. A missing translation is an error, not a half-Turkish chart."""
    return s if LANG == "tr" or s in SAME else EN[s]


def both(chart, *args, out: Path) -> str:
    """Draw a chart in English (out/en) and in Turkish (out); returns the line for the Turkish report."""
    global LANG
    (out / "en").mkdir(exist_ok=True)
    try:
        LANG = "en"
        chart(*args, out / "en")
    finally:
        LANG = "tr"
    return chart(*args, out)


def axes(title: str, n: int = 1, size=(9, 4.2), **kw):
    import matplotlib
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                                "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "svg.fonttype": "none", "svg.hashsalt": "sezgi"})
    fig, ax = plt.subplots(1, n, figsize=size, dpi=130, layout="constrained", squeeze=False, **kw)
    fig.suptitle(L(title), x=0.01, ha="left", fontweight="bold", fontsize=12)
    return fig, list(ax[0])


def save(fig, out: Path, name: str) -> str:
    import matplotlib.pyplot as plt
    fig.savefig(out / f"{name}.png", facecolor="white", dpi=200)
    fig.savefig(out / f"{name}.svg", facecolor="white")
    plt.close(fig)
    return f"![{name}]({name}.png)"


def smooth(v: list[float], k: int = 9) -> list[float]:
    return [sum(w) / len(w) for w in (v[max(0, i - k // 2):i + k // 2 + 1] for i in range(len(v)))]


def points(log: list[dict], key: str) -> tuple[list, list]:
    d = {h["step"]: h[key] for h in log if key in h and "step" in h}
    return sorted(d), [d[k] for k in sorted(d)]


def loss_chart(log, out):
    fig, (ax,) = axes("Eğitim ve doğrulama kaybı (düşük olan iyi)")
    x, y = points(log, "loss")
    ax.plot(x, y, color="#257de0", lw=0.8, alpha=0.3, label=L("eğitim, her 5 adım"))
    ax.plot(x, smooth(y), color="#257de0", lw=2, label=L("eğitim, yumuşatılmış"))
    ex, ey = points(log, "eval_loss")
    ax.plot(ex, ey, color="#f47230", lw=2, marker="o", ms=7, mec="white", mew=1.5, label=L("doğrulama (eğitimde görülmeyen veri)"))
    for i in {0, len(ey) - 1} if ey else ():
        ax.annotate(f"{ey[i]:.3f}", (ex[i], ey[i]), xytext=(0, 9), textcoords="offset points", ha="center")
    ax.set_xlabel(L("adım"))
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.legend(frameon=False)
    return save(fig, out, "1_kayip")


def health_chart(log, out):
    fig, ax = axes("Eğitimin sağlığı", 3, (12, 3.4))
    for a, (k, t) in zip(ax, (("learning_rate", "öğrenme hızı"), ("grad_norm", "gradyan büyüklüğü"), ("train_tokens_per_second", "hız (token/sn, oturum ortalaması)"))):
        x, y = points(log, k)
        a.plot(x, y, color="#257de0", lw=1.5)
        a.set_title(L(t), fontsize=10)
        a.set_xlabel(L("adım"))
        a.grid(axis="y", color=GRID, lw=0.7)
        a.set_ylim(bottom=0)
    return save(fig, out, "2_saglik")


def data_chart(p, out):
    fig, (a, b) = axes("Eğitim verisi", 2, (12, 3.8))
    src = sorted(p["sources"].items(), key=lambda x: x[1]["trained"])
    a.barh([k for k, _ in src], [v["trained"] / 1e6 for _, v in src], color="#257de0", height=0.55)
    for i, (_, v) in enumerate(src):
        a.text(v["trained"] / 1e6, i, f"  {v['trained'] / 1e6:.2f} M · {v['rows']:,} {L('satır')}".replace(",", "." if LANG == "tr" else ","), va="center")
    a.set_title(L("modelin öğrendiği token (milyon)"), fontsize=10)
    a.margins(x=0.35)
    a.set_xlim(left=0)
    x = [int(k) for k in p["lengths"]]
    b.bar(x, list(p["lengths"].values()), width=p["bin"] * 0.9, align="edge", color="#257de0")
    b.set_title(L("konuşma uzunluğu (token) ve satır sayısı"), fontsize=10)
    b.grid(axis="y", color=GRID, lw=0.7)
    b.set_axisbelow(True)
    return save(fig, out, "3_veri")


def grouped(ax, groups: list[str], series: dict[str, list], err: dict | None = None, fmt="{:.0f}"):
    w = 0.8 / len(series)
    for j, (m, v) in enumerate(series.items()):
        xs = [i + (j - (len(series) - 1) / 2) * w for i, y in enumerate(v) if y is not None]
        ys = [y for y in v if y is not None]
        e = [[a for a in side if a is not None] for side in err[m]] if err else None
        ax.bar(xs, ys, w * 0.9, color=MODELS[m][1], label=L(MODELS[m][0]), yerr=e, error_kw={"ecolor": MUTED, "elinewidth": 1})
        for k, (x, y) in enumerate(zip(xs, ys)):
            ax.annotate(fmt.format(y), (x, y + (e[1][k] if e else 0)), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=8)
    ax.set_xticks(range(len(groups)), groups)
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.set_axisbelow(True)


def val_chart(val, out):
    models = [m for m in MODELS if m in val]
    src = sorted(val[models[0]], key=lambda k: -val[models[0]][k]["token"])
    fig, (a, b) = axes("Hangi veri türünde ne kadar öğrendi?", 2, (13, 4))
    names = [L(s) if s == "tümü" else s for s in src]
    grouped(a, names, {m: [val[m].get(s, {}).get("kayip") for s in src] for m in models}, fmt="{:.2f}")
    grouped(b, names, {m: [val[m][s]["isabet"] * 100 if s in val[m] else None for s in src] for m in models})
    a.set_title(L("doğrulama kaybı (düşük olan iyi)"), fontsize=10)
    b.set_title(L("sıradaki tokeni doğru bilme, % (yüksek olan iyi)"), fontsize=10)
    fig.legend(*a.get_legend_handles_labels(), loc="outside lower left", ncols=4, frameon=False)
    return save(fig, out, "4_kaynaklar")


def test_chart(tests, out):
    names = list(tests)
    models = [m for m in MODELS if any(m in tests[t] for t in names)]
    cell = lambda m, f: [f(tests[t][m]) if m in tests[t] else None for t in names]  # noqa: E731
    fig, (ax,) = axes("Sınav sonuçları, doğru yüzdesi (çizgiler %95 güven aralığı)", 1, (13, 4.6))
    grouped(ax, [L(TESTS[t]) for t in names], {m: cell(m, lambda r: r["oran"] * 100) for m in models},
            {m: (cell(m, lambda r: max(0, r["oran"] - r["aralik95"][0]) * 100), cell(m, lambda r: max(0, r["aralik95"][1] - r["oran"]) * 100)) for m in models})
    ax.set_ylim(0, 105)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower left", ncols=4, frameon=False)
    return save(fig, out, "5_sinavlar")


BLUES = ["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"]


def matrices(title, mats: dict, rows, cols, ylabel, xlabel, name, out):
    """One heat map per model; the colour is the share of the row, the text shows the counts."""
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("mavi", BLUES)
    fig, ax = axes(title, len(mats), (3.4 * len(mats) + 0.6, 1.9 + 0.55 * len(rows)))
    for a, (m, mat) in zip(ax, mats.items()):
        share = [[v / max(1, sum(r)) for v in r] for r in mat]
        a.imshow(share, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        for i, r in enumerate(mat):
            for j, v in enumerate(r):
                a.text(j, i, f"{v}\n" + ("%{:.0f}" if LANG == "tr" else "{:.0f}%").format(share[i][j] * 100), ha="center", va="center", fontsize=8, color="white" if share[i][j] > 0.55 else INK)
        a.set_xticks(range(len(cols)), [c if len(c) == 1 else L(c) for c in cols])
        a.set_yticks(range(len(rows)), [c if len(c) == 1 else L(c) for c in rows] if a is ax[0] else [""] * len(rows))
        a.set_title(L(MODELS[m][0]), fontsize=10)
        a.set_xlabel(L(xlabel))
        a.tick_params(length=0)
        a.spines[:].set_visible(False)
    ax[0].set_ylabel(L(ylabel))
    return save(fig, out, name)


def tool_chart(kinds: dict, out):
    """A heat map of models against kinds of question."""
    from matplotlib.colors import LinearSegmentedColormap
    fig, (ax,) = axes("Araç soruları, türüne göre tamamen doğru cevap", 1, (9, 1.5 + 0.5 * len(kinds)))
    share = [[a / max(1, b) for a, b in v.values()] for v in kinds.values()]
    ax.imshow(share, cmap=LinearSegmentedColormap.from_list("mavi", BLUES), vmin=0, vmax=1, aspect="auto")
    for i, v in enumerate(kinds.values()):
        for j, (a, b) in enumerate(v.values()):
            ax.text(j, i, f"{a}/{b}", ha="center", va="center", color="white" if share[i][j] > 0.55 else INK)
    ax.set_xticks(range(len(CATS)), [L(c) for c in CATS.values()])
    ax.set_yticks(range(len(kinds)), [L(MODELS[m][0]) for m in kinds])
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    return save(fig, out, "7b_arac_turleri")


# ---------------------------------------------------------------- text

def table(head: list[str], rows: list[list]) -> str:
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in [head, ["---"] * len(head), *rows])


def quote(s: str, n: int = 900) -> str:
    s = str(s)
    return "\n".join("> " + x for x in (s if len(s) <= n else s[:n] + " …").replace("<", "&lt;").split("\n"))


def write(rep: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for old in [*out.rglob("*.png"), *out.rglob("*.svg")]:
        old.unlink()
    (out / "rapor.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    by_name = lambda d: {m: d[m] for m in MODELS if m in d}  # noqa: E731
    log, oz, md = rep["gecmis"], rep["ozet"], ["# Sezgi v0.2 eğitim raporu"]
    done = rep["adim"] and rep["adim"] == rep["planlanan"]
    ev = points(log, "eval_loss")
    facts = [["durum", "bitti" if done else "sürüyor ya da yarıda"], ["adım", f"{rep['adim']} / {rep['planlanan']}"]]
    if ev[1]:
        facts += [["doğrulama kaybı, ilk → son", f"{ev[1][0]:.4f} → {ev[1][-1]:.4f}"], ["en düşük", f"{min(ev[1]):.4f} (adım {ev[0][ev[1].index(min(ev[1]))]})"]]
    if oz:
        facts += [["son oturumun süresi", f"{oz['train_hours']} saat"], ["hız", f"{oz['tokens_per_sec']} token/sn"], ["en çok bellek", f"{oz['max_gpu_mem_gb']} GB"],
                  ["görülen token", f"{oz['tokens_seen']:,}".replace(",", ".")]]
    md.append(table(["", ""], facts))
    if log:
        md += ["## 1. Öğrenme eğrisi", "Mavi çizgi eğitimde görülen verinin, turuncu çizgi hiç görülmeyen verinin hatasıdır. İkisi birlikte düşüyorsa öğrenme sağlıklıdır. "
               "Turuncu yükselmeye başlarsa model ezberliyor demektir.", both(loss_chart, log, out=out),
               "## 2. Eğitimin sağlığı", "Öğrenme hızı önce kısa süre artar, sonra yavaşça sıfıra iner. Gradyan büyüklüğünde tek tük sıçrama normaldir, sürekli artış değildir.", both(health_chart, log, out=out)]
        if ev[0]:
            md.append(table(["adım", "doğrulama kaybı"], [[a, f"{b:.4f}"] for a, b in zip(*ev)]))
    if rep["veri"]:
        md += ["## 3. Eğitim verisi", both(data_chart, rep["veri"], out=out)]
    if rep["dogrulama"]:
        v = by_name(rep["dogrulama"])
        md += ["## 4. Veri türlerine göre doğrulama", "Doğrulama verisinin tamamı, eğitimden önceki (ham) ve sonraki modelle. Satırı az olan türlerde (identity) sayı güvenilir değildir.", both(val_chart, v, out=out),
               table(["kaynak", "satır", "token"] + [f"{MODELS[m][0]}: kayıp / isabet" for m in v],
                     [[s, x["satir"], x["token"]] + [f"{v[m][s]['kayip']:.3f} / %{v[m][s]['isabet'] * 100:.1f}" if s in v[m] else "" for m in v]
                      for s, x in next(iter(v.values())).items()])]
    if rep["testler"]:
        t = rep["testler"]
        md += ["## 5. Sınavlar", "Bütün modeller aynı soruları aynı ayarla cevapladı. Güven aralıkları örtüşen iki model için aşağıdaki farklar tablosuna bak.", both(test_chart, t, out=out),
               table(["sınav", "soru"] + [MODELS[m][0] for m in MODELS], [[TESTS[k], max(r["n"] for r in x.values())] + [f"%{x[m]['oran'] * 100:.1f}" if m in x else "" for m in MODELS] for k, x in t.items()])]
    if rep["karsilastirma"]:
        rows = [[TESTS[k], MODELS[m][0], f"{d['diff'] * 100:+.1f}", f"{d['ci95'][0] * 100:+.1f} … {d['ci95'][1] * 100:+.1f}", f"{d['p']:.3g}",
                 "belirsiz" if d["p"] >= 0.05 else "v0.2 daha iyi" if d["diff"] > 0 else "v0.2 daha kötü"] for k, x in rep["karsilastirma"].items() for m, d in by_name(x).items()]
        md += ["### v0.2 ile diğerleri arasındaki fark", "Fark puan cinsindendir. \"Belirsiz\", farkın şans eseri de çıkabileceği anlamına gelir (p ≥ 0,05).",
               table(["sınav", "karşısındaki", "fark", "%95 aralık", "p", "sonuç"], rows)]
    if rep["harf_matrisi"]:
        md += ["## 6. Çoktan seçmeli sınavların karışıklık matrisleri", "Satır doğru şık, sütun modelin seçtiği şık. Köşegen (sol üstten sağ alta) ne kadar koyuysa o kadar iyi. "
               "Bir sütun baştan sona koyuysa model hep aynı harfi seçiyor demektir."]
        for i, (k, x) in enumerate(rep["harf_matrisi"].items()):
            x = by_name(x)
            size = max(map(len, x.values()))
            gold = max(i + 1 for a in x.values() for i, r in enumerate(a) if sum(r))  # no rows for letters that are never correct
            x = {m: ([r + [0] * (size - len(r)) for r in a] + [[0] * size] * size)[:gold] for m, a in x.items()}
            md.append(both(matrices, TESTS[k], x, LETTERS[:gold], LETTERS[:size], "doğru şık", "seçilen şık", f"6{'abc'[i]}_{k}", out=out))
    if rep["arac_matrisi"]:
        x = by_name(rep["arac_matrisi"])
        prec = [[MODELS[m][0], f"%{a[0][0] / max(1, a[0][0] + a[1][0]) * 100:.0f}", f"%{a[0][0] / max(1, sum(a[0])) * 100:.0f}", f"%{a[1][0] / max(1, sum(a[1])) * 100:.0f}"] for m, a in x.items()]
        md += ["## 7. Araç çağırma", "Aracı çağırması gerekirken çağırdı mı, gerekmezken uzak durdu mu?",
               both(matrices, "Araç çağırma kararı", x, ["çağırmalı", "çağırmamalı"], ["çağırdı", "çağırmadı"], "doğrusu", "modelin yaptığı", "7a_arac_karari", out=out),
               table(["model", "çağırdıklarının ne kadarı gerekliydi", "gereken çağrıların ne kadarını yaptı", "gereksiz yere çağırma"], prec),
               "Soru türüne göre tamamen doğru cevaplar (doğru araç, doğru bilgiler):", both(tool_chart, by_name(rep["arac_turleri"]), out=out),
               table(["model"] + list(CATS.values()), [[MODELS[m][0]] + [f"{a}/{b}" for a, b in rep["arac_turleri"][m].values()] for m in x])]
    if rep["ornekler"]:
        md.append("## 8. Modelin örnek cevapları")
        md += [f"**{x['prompt']}**\n\n{quote(x['output'])}" for x in rep["ornekler"]]
    for k, x in rep["yanlislar"].items():
        md += [f"### {TESTS[k]}: yanlışlardan ilk {min(5, len(x))} tanesi (toplam {len(x)}, hepsi rapor.json içinde)"]
        md += [f"**Soru:**\n\n{quote(r['soru'])}\n\n**Doğrusu:** `{json.dumps(r['dogrusu'], ensure_ascii=False)}`\n\n**Modelin cevabı:**\n\n{quote(r['cevap'])}" for r in x[:5]]
    (out / "rapor.md").write_text("\n\n".join(md) + "\n", encoding="utf-8")


def show(out: Path) -> None:
    """Display the report in a notebook."""
    from IPython.display import Image, Markdown, display
    text: list[str] = []
    for line in (Path(out) / "rapor.md").read_text(encoding="utf-8").splitlines() + ["![]()"]:
        if line.startswith("!["):
            display(Markdown("\n".join(text)))
            text = []
            if name := line[line.index("(") + 1:-1]:
                display(Image(str(Path(out) / name), width=1000))
        else:
            text.append(line)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--pack", type=Path, help="the test questions and the answers of the older models (scripts/make_colab_train.py)")
    a = ap.parse_args()
    out = a.run / "rapor"
    write(collect(a.run, a.pack), out)
    with zipfile.ZipFile(a.run / "sezgi_v02_rapor.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in [*sorted(out.rglob("*")), *sorted((a.run / "olcum").rglob("*.json*")), *(a.run / n for n in ("run_config.json", "summary.json", "train.log", "trace_rank0.jsonl"))]:
            if f.is_file():
                z.write(f, f.relative_to(a.run).as_posix())
    print("RAPOR HAZIR:", out, "| indirilecek dosya:", a.run / "sezgi_v02_rapor.zip")


if __name__ == "__main__":
    main()
