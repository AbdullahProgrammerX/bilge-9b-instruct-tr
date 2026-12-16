# Release notes

[Türkçe](tr/SURUM_NOTLARI.md)

## v0.3 (2026-12-16)

The first public version of Sezgi-Bilge-9B-Instruct-TR. v0.1 and v0.2 were internal steps and were not released.

**What changed against v0.2.** A preference training (DPO) on v0.2's own answers, whose right and wrong answers a program sorted (log 039).

- Multiple-choice questions are answered with the letter, as asked: ARC 63.1 → 69.3 %, HellaSwag 58.0 → 60.5 %, PIQA 69.5 → 73.2 % (all significant).
- Tool calling stays at v0.2's level: 67.5 % on the Turkish tool test (v0.2: 69.4 %, Kıvılcım: 43.8 %).
- The skill test is level: 99 of 159 (v0.2: 98).
- Maths is slightly lower: GSM8K 61.5 % (v0.2: 64.8 %, not significant).

**Known weaknesses.**

- It often invents a value the user did not give instead of asking (asks in 14 of 50 such requests). Confirm every tool call before executing it.
- Multi-step arithmetic is often wrong, and some long answers repeat themselves until the length limit.
- HellaSwag and GSM8K remain below Kıvılcım.

**Files.** LoRA adapter with tool-token rows, merged bf16 weights, GGUF Q8_0 and Q4_K_M. Use repetition penalty 1.0.

**Evaluation note.** The preference data was built after looking at errors in these tests. No test question went into training, but the tests are no longer untouched for v0.3.
