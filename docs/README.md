# Documentation system · Dokümantasyon sistemi

Everything this project does is recorded here in **English and Turkish**, so that at the end any output (model card, technical report, paper, blog post, Turkish report, slides) can be written from the records alone, without memory or chat history.

Projede yapılan her şey burada **İngilizce ve Türkçe** olarak kayıt altına alınır. Böylece proje sonunda istenen her çıktı (model kartı, teknik rapor, makale, blog yazısı, Türkçe rapor, sunum) yalnızca bu kayıtlardan üretilebilir.

## Layout · Yapı

| File · Dosya | Language | Role · Rolü |
|---|---|---|
| [RESEARCH_LOG.md](RESEARCH_LOG.md) | EN | Chronological lab notebook: every stage, finding, decision. **Canonical source.** |
| [tr/ARASTIRMA_GUNLUGU.md](tr/ARASTIRMA_GUNLUGU.md) | TR | Full Turkish edition of the research log, same entry numbers. · Araştırma günlüğünün tam Türkçe sürümü. |
| [experiments.csv](experiments.csv) | EN | Registry of every run (data builds, trainings, diagnoses, evaluations) with commit, config, key metrics and artifact paths. · Tüm deneylerin kayıt tablosu. |
| [runs/](runs/) | – | Raw run outputs (summary JSON, diagnosis JSON) referenced by the registry. · Ham deney çıktıları. |
| [report/OUTLINE.md](report/OUTLINE.md) | EN + TR | Skeleton of the technical report / paper, findings ledger (claim → evidence), planned tables and figures. · Rapor/makale iskeleti ve bulgu defteri. |
| [outreach/PLAN.md](outreach/PLAN.md) | EN + TR | Release artifacts, channels, BİLGEM contact, launch checklist. · Yayın ve tanıtım planı. |
| [GLOSSARY.md](GLOSSARY.md) | EN ↔ TR | Fixed term translations so both editions stay consistent. · Terim sözlüğü. |
| [MODEL_CARD.md](MODEL_CARD.md), [CHAT_TEMPLATE.md](CHAT_TEMPLATE.md), [DATA_LICENSES.md](DATA_LICENSES.md) | EN | Release documents (Turkish editions are written at release time under `tr/`). |
| `data_stats_*.json`, `decontamination_*.json`, `dataset_scan_*.csv` | – | Machine-readable data evidence. |

## Rules · Kurallar

1. **Every stage gets a log entry** in both `RESEARCH_LOG.md` and `tr/ARASTIRMA_GUNLUGU.md`, with the same number and date, in the same commit. Negative results, failed runs and dead ends are logged too.
   *Her aşama iki dilde, aynı numarayla, aynı commit'te kaydedilir. Başarısız denemeler ve olumsuz sonuçlar da yazılır.*
2. **Every run gets a row** in `experiments.csv` (status `running` when started, updated when finished) and its raw outputs go to `runs/<run-id>/`.
3. **Every number in a log entry must be traceable** to a file in `runs/`, a `docs/*.json` file, or a script that reproduces it.
4. **Entry template** (both languages):
   - EN: *Date · Stage* → **Question** → **Method** → **Findings / Results** → **Decision(s)** → **Open questions** → *Artifacts* (runs, commits).
   - TR: *Tarih · Aşama* → **Soru** → **Yöntem** → **Bulgular / Sonuçlar** → **Karar(lar)** → **Açık sorular** → *Çıktılar*.
5. **Notable findings** (anything that could appear in the report's results or discussion) are added to the findings ledger in `report/OUTLINE.md` with a pointer to their evidence.
6. Terms follow `GLOSSARY.md`; identifiers, code, file names, metric names and model outputs stay verbatim in both editions.
7. `python scripts/check_docs.py` (also run by the test suite) checks that both logs have the same entries, that every registry row points to an existing entry, and that referenced artifact paths exist.

## Producing outputs at the end · Proje sonunda çıktı üretme

| Output | Built from |
|---|---|
| Model card (EN + TR) | MODEL_CARD.md + final rows of experiments.csv + DATA_LICENSES.md |
| Technical report / paper (EN) | report/OUTLINE.md (structure, findings ledger) + RESEARCH_LOG.md (details) + runs/ (tables, figures) |
| Türkçe rapor | report/OUTLINE.md + tr/ARASTIRMA_GUNLUGU.md |
| Blog post, slides, CV summary | findings ledger + headline metrics |
