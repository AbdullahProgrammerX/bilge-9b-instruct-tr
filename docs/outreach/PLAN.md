# Release and outreach plan · Yayın ve tanıtım planı

The work is only half the project; the other half is publishing it, showing what it contributes and explaining how it was done. Every item below is produced from the records in `docs/` (see [docs/README.md](../README.md)).

Proje işin yarısıdır; diğer yarısı onu yayımlamak, katkısını göstermek ve nasıl yapıldığını anlatmaktır. Aşağıdaki her çıktı `docs/` içindeki kayıtlardan üretilir.

## Release artifacts · Yayın çıktıları
| Item | Where | Language |
|---|---|---|
| Model: LoRA adapter, merged BF16, GGUF (Q4_K_M, Q8_0) | Hugging Face `Sezgi-Bilge-9B-Instruct-TR` | – |
| Model card (with "Built with Bilge", rp 1.0 note, limitations) | HF | EN + TR |
| Demo Space | HF Spaces | TR UI |
| Turkish tool-calling benchmark | HF dataset + GitHub | EN + TR card |
| Code, data pipeline, research log | GitHub (public at release) | EN + TR |
| Technical report | arXiv (+ possible workshop/SIU submission) | EN; TR summary |
| Ollama model | ollama.com library | – |

## Channels · Kanallar
| Channel | Content | Timing |
|---|---|---|
| Hugging Face | model + Space + benchmark; post in community / discussions | release day |
| GitHub | README with results table, release notes | release day |
| LinkedIn (TR + EN) | launch post with results and demo link; later: series of short "what we found" posts (DeepSeek identity, rp 1.1 pitfall, T4 recipe, benchmark) | release day, then weekly |
| X / Twitter | thread with figures, tag HF and Turkish NLP accounts | release day |
| Blog (HF blog / Medium, TR + EN) | "How we turned Bilge-9B into a Turkish assistant on free GPUs" | within a week |
| Turkish AI communities (Reddit r/Turkey tech, Discord/Telegram groups, Ekşi/Webrazzi-type tech press) | short announcement + demo | release week |
| YouTube / short video (optional) | demo: chat + tool call, running locally with Ollama | release week |
| arXiv | technical report | 1–3 weeks after release |

## TÜBİTAK BİLGEM contact · BİLGEM ile iletişim
1. After v0.1 and benchmark results: HF discussion on Bilge-9B-base reporting the `repetition_penalty: 1.1` greedy-decoding issue with measurements (log 011). Others have already published it (log 016): check existing discussions first, credit them, claim no priority.
2. Note on the HellaSwag-TR ↔ Aya overlap (log 007).
3. DeepSeek-identity finding (logs 010–011): shared privately a few days before the public report, in neutral technical language.
4. Short introduction message (bilge.gov.tr contact, LinkedIn) with links. Never imply endorsement; "Built with Bilge", "not affiliated with TÜBİTAK or BİLGEM".

## Launch checklist · Yayın kontrol listesi
- [ ] Results table final (benchmarks vs base, tool calling)
- [ ] Model card EN + TR, license and attribution checked against log 001
- [ ] GGUF tested in llama.cpp and Ollama with the correct chat template and rp 1.0
- [ ] Space works on free hardware
- [ ] Repo made public; secrets scan clean
- [ ] Posts drafted (LinkedIn TR/EN, X thread, blog) with figures from `docs/runs/`
- [ ] BİLGEM messages drafted
