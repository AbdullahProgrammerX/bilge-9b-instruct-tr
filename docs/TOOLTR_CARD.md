---
license: cc-by-4.0
language:
  - tr
pretty_name: Turkish Tool-Calling Test
size_categories:
  - n<1K
task_categories:
  - text-generation
tags:
  - tool-calling
  - function-calling
  - agents
  - benchmark
  - turkish
configs:
  - config_name: default
    data_files:
      - split: test
        path: data/test.jsonl
---

# Turkish Tool-Calling Test

[Türkçe](#türkçe)

160 Turkish requests that check whether a language model calls the right tool with the right values, **asks when one value is missing**, and stays silent when no tool fits. Each complete request has an incomplete twin with the same tools, so a model that always calls, or never calls, scores 0 on the main metric.

The test was written for [Sezgi-Bilge-9B-Instruct-TR](https://huggingface.co/abdullahdogan/Sezgi-Bilge-9B-Instruct-TR) and is meant for any model. The requests were written directly in Turkish, not translated.

## What it measures

| Category | Items | Right action |
|---|---|---|
| `full` | 50 | one exact call |
| `missing` | 50 | ask for the one value removed from the paired `full` request; same tools offered |
| `multi` | 15 | two independent calls |
| `none` | 30 | no call: 15 ordinary questions (`chat`), 15 requests no offered tool can do (`unavailable`) |
| `followup` | 15 | 8 `supplied`: call after the user gives the missing value; 7 `answered`: answer from a tool result |

- **Main metric: pairs.** Of the 50 `full`/`missing` pairs, how many have both requests right.
- **Calls** are right when the tool, the set of arguments and every value match. Dates must be resolved from the date in the system message (Wednesday, 14 October 2026). Text values are compared without case, diacritics and punctuation; a few free-text values only need to contain given words.
- **Asking** is right when the answer makes no call, reads as a request and names the missing value (word stems such as `saat`, `kaç`).
- **Format** is scored separately. A call written as plain JSON still counts as a call; only `format_ok` is lost.
- 33 invented tools (weather, currency, alarms, orders, bills, bookings …), 3 to 4 offered per item. Tool names, argument names and descriptions are in Turkish.

## Results

Kaggle T4, 4-bit NF4, greedy decoding, repetition penalty 1.0, up to 512 new tokens, the `prompt` field of every row (Sezgi's format, see Limits).

| Model | All 160 | **Pairs** | full | missing | multi | none | followup |
|---|---|---|---|---|---|---|---|
| [Bilge-9B-base](https://huggingface.co/BILGEM-AI/Bilge-9B-base) | 36.9 % | **2/50** | 2/50 | 30/50 | 0/15 | 26/30 | 1/15 |
| [Kıvılcım-Bilge-9B-Instruct-TR](https://huggingface.co/merterbak/Kivilcim-Bilge-9B-Instruct-TR) (rev. `18219d3c`) | 43.8 % | **4/50** | 20/50 | 20/50 | 0/15 | 27/30 | 3/15 |
| Sezgi v0.2 (not released) | 69.4 % | **15/50** | 44/50 | 15/50 | 13/15 | 25/30 | 14/15 |
| [Sezgi-Bilge-9B-Instruct-TR](https://huggingface.co/abdullahdogan/Sezgi-Bilge-9B-Instruct-TR) v0.3 | 67.5 % | **13/50** | 44/50 | 14/50 | 13/15 | 23/30 | 14/15 |

With 50 pairs the 95 % interval is about ±14 points. No model gets more than 15 pairs right. The two Sezgi versions make the right call for 44 of 50 complete requests, but ask for the missing value in only 14 to 15 of the 50 incomplete ones; otherwise they invent the value or call without it. The base model and Kıvılcım ask more often (30 and 20 of 50) but rarely make the right call when everything is given.

## Use

```python
import json
from datasets import load_dataset

rows = load_dataset("abdullahdogan/turkish-tool-calling-test", split="test")
for r in rows:
    messages, tools = json.loads(r["messages"]), json.loads(r["tools"])
    prompt = tokenizer.apply_chat_template(messages, tools=tools, add_generation_prompt=True, tokenize=False)
    # generate greedily, keep the raw text: {"id": r["id"], "output": text}
```

Then score the answers:

```bash
python score.py data/test.jsonl answers.jsonl --details scored.jsonl
```

Fields of a row:

| Field | Content |
|---|---|
| `id`, `category`, `kind`, `pair` | `pair` links a `full` item with its `missing` twin |
| `request` | the last user message, for reading |
| `messages`, `tools` | JSON strings: the conversation in the standard chat form and the offered tool schemas, for the model's own chat template |
| `prompt` | JSON string: the exact messages of the runs above, tools written into the system message, earlier calls as `<tool_call>` text |
| `expected` | JSON string: `action` (`call`, `ask`, `answer`), the expected `calls` or the `keywords` |

Rendered with Sezgi's chat template, `messages` + `tools` give exactly the text of `prompt` (checked for all 160 rows). For another model, `messages` + `tools` with its own template is the fair choice; report which one you used.

## How it was made

- Written for this test by the author with an AI assistant, from a fixed list of tools, rules and pairs; the script and the readable list are in the [project repository](https://github.com/AbdullahProgrammerX/bilge-9b-instruct-tr) (`scripts/build_tooltr.py`, `eval/tooltr/REVIEW.md`).
- Checked by a program: every expected call uses an offered tool with all required and no extra arguments; every date follows from the stated day; every `missing` item offers the same tools as its twin.
- **Read by the author**, a native Turkish speaker, on 2026-12-16: all 160 items, with a second AI tool's report as a checklist. No error was found in the expected calls, dates or categories. A few requests read stiffly (p08-missing, p10-full, p40-missing, p44, n08-chat). They were left as they are, so that the results below belong to exactly these items (version 1.0).
- **Leakage.** None of the 33 tool names and none of the requests occurs in Sezgi's training data. Of 569 word 5-grams, 5 occur, all everyday phrases such as "20 ekim saat 15 00".

**Related work.** MASSIVE-Agents (Findings of EMNLP 2025) covers Turkish function calling with 1,163 items, but removes incomplete requests and tells the model not to ask. When2Call (NAACL 2025) tests calling, asking and declining in English. [bilalabic/turkish-tool-calling](https://huggingface.co/datasets/bilalabic/turkish-tool-calling) is a machine translation of xLAM and When2Call. This test differs by being written in Turkish and by pairing each complete request with an incomplete one.

## Limits

- Small: 160 items, one fixed date, invented tools. A few requests are less natural than real user messages (see How it was made).
- Asking is detected with word stems and a request pattern. A real question that uses none of the stems is scored wrong; read the answers before drawing conclusions on single items.
- For `none` items only the absence of a call is checked. A false claim such as "done, I changed it" is not caught.
- The `prompt` field uses the tool format Sezgi was trained with, which favours Sezgi; Kıvılcım was run with it too. Its own template could give it a different score.
- Sezgi's training data has Turkish tool conversations (Tool10k, Marul) from similar everyday domains, so for Sezgi the test is independent in content but not in topic.

## Citation

```bibtex
@misc{dogan2026turkishtooltest,
  title  = {Turkish Tool-Calling Test},
  author = {Abdullah Doğan},
  year   = {2026},
  url    = {https://huggingface.co/datasets/abdullahdogan/turkish-tool-calling-test}
}
```

License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

---

## Türkçe

Bir dil modelinin doğru aracı doğru değerlerle çağırıp çağırmadığını, **bir değer eksikse sorup sormadığını** ve uygun araç yoksa çağrı yapmadan durup durmadığını ölçen 160 Türkçe istek. Her eksiksiz isteğin, aynı araçlarla sunulan eksik bir eşi var; her zaman çağıran ya da hiç çağırmayan bir model ana ölçütte 0 alır.

Test, [Sezgi-Bilge-9B-Instruct-TR](https://huggingface.co/abdullahdogan/Sezgi-Bilge-9B-Instruct-TR) için yazıldı ve her model için kullanılabilir. İstekler çeviri değil, doğrudan Türkçe yazıldı.

| Bölüm | Soru | Doğru davranış |
|---|---|---|
| `full` | 50 | tek ve doğru bir çağrı |
| `missing` | 50 | eşindeki isteğin eksik bırakılan tek değerini sormak |
| `multi` | 15 | iki ayrı çağrı |
| `none` | 30 | çağrı yok: 15 sıradan soru, 15 sunulan araçlarla yapılamayan istek |
| `followup` | 15 | 8'inde kullanıcı eksik değeri verdikten sonra çağrı, 7'sinde araç sonucundan cevap |

- **Ana ölçüt: çiftler.** 50 `full`/`missing` çiftinden kaçında iki isteğin de doğru olduğu.
- Tarihler, sistem mesajındaki günden (14 Ekim 2026, Çarşamba) hesaplanmalı.
- Biçim ayrı puanlanır; düz JSON olarak yazılmış bir çağrı da çağrı sayılır.

**Sonuçlar** yukarıdaki tabloda. Hiçbir model 15'ten fazla çifti doğru yapamıyor. İki Sezgi sürümü 50 eksiksiz isteğin 44'ünde doğru çağrıyı yapıyor, ama 50 eksik isteğin yalnızca 14–15'inde eksik değeri soruyor; geri kalanında değeri uyduruyor ya da değer olmadan çağırıyor. Temel model ve Kıvılcım daha sık soruyor (50'de 30 ve 20), ama her şey verildiğinde nadiren doğru çağrıyı yapıyor.

**Kullanım:** `messages` ve `tools` alanlarını modelin kendi sohbet şablonuyla kullanın, cevapları `{"id": ..., "output": ...}` satırları olarak kaydedin ve `python score.py data/test.jsonl answers.jsonl` ile puanlayın.

**Nasıl hazırlandı:** Geliştirici tarafından bir yapay zekâ asistanıyla, sabit bir araç, kural ve çift listesinden yazıldı; bir programla denetlendi (sunulan araç, zorunlu alanlar, tarihler, eşlerin aynı araçları). Sezgi'nin eğitim verisinde araç adlarından ve isteklerden hiçbiri geçmiyor.
Ana dili Türkçe olan geliştirici, 160 sorunun hepsini 2026-12-16'da okudu; ikinci bir yapay zekâ aracının raporunu kontrol listesi olarak kullandı. Beklenen çağrılarda, tarihlerde ve bölümlerde hata bulunmadı. Birkaç istek biraz yapay duruyor (p08-missing, p10-full, p40-missing, p44, n08-chat). Sonuçlar tam bu sorulara ait olsun diye bunlar değiştirilmedi (sürüm 1.0).

**Sınırlar:** 160 soru, tek bir tarih, uydurma araçlar. "Sordu mu" kararı kelime kökleriyle veriliyor. `none` sorularında yalnızca çağrı yapılmaması denetleniyor. `prompt` alanı Sezgi'nin araç biçimini kullanıyor ve Sezgi'nin lehine; diğer modeller için kendi şablonlarıyla `messages` + `tools` daha adil.

Lisans: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
