"""Write (and optionally push) a Kaggle notebook for one job: a reproducible record of what ran.

The notebooks mount the Bilge-9B mirror output (`bilge-9b-mirror`, log 009/010) and need no secrets,
so they can be pushed from the CLI. Kaggle drops secrets on CLI pushes (log 008).
Each job:
  1. copies the code snapshot (Kaggle dataset) and prints CODE_VERSION;
  2. installs the training stack;
  3. copies the model to local disk: 131 s, against ~40 min when loading through the mount (log 011);
  4. runs the job's shell steps.

  python scripts/kaggle_job.py pilot2 --push
"""
from __future__ import annotations

import argparse
import base64
import gzip
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USER = "doganabdullah"
BUSY = 75  # exit code: both GPU sessions are taken, try again later
CODE_DATASET = f"{USER}/bilge-9b-instruct-tr-code"
MIRROR = f"{USER}/bilge-9b-mirror"

DATA_STEPS = [
    "python scripts/download_raw.py",
    "python scripts/build_sft_data.py --out data/processed | tail -3",
    "python scripts/decontaminate.py --report data/processed/decontamination.json",
    "wc -l data/processed/train.jsonl data/processed/val.jsonl",
]

DIAG = ("python scripts/diagnose_precision.py --model $MODEL --adapter {adapter} --data data/processed/val.jsonl "
        "--dtype fp16 --max-new 300 --out /kaggle/working/{tag}.json {extra}")

RESUME_RUN = ("python scripts/train_sft.py --model $MODEL --data data/processed --max-train 2000 --max-steps 12 --max-val 40 "
              "--save-steps 100 --eval-steps 100 --out /kaggle/working/{out} {extra}")

# USE_HUB_KERNELS=0: transformers otherwise downloads optimized layers from the Hub at load time, unpinned, and two
# processes doing that at once crashed the first tooltr run (both write the same signature file)
TOOLTR = ("USE_HUB_KERNELS=0 python scripts/evaluate.py --model {model} --tag {tag} --tasks tooltr --data eval "
          "--out /kaggle/working/tooltr > /kaggle/working/tooltr/{tag}.log 2>&1")

SKILL = ("USE_HUB_KERNELS=0 python scripts/run_sezgitest.py --model {model} --tag {tag} "
         "--out /kaggle/working/sezgitest > /kaggle/working/sezgitest/{tag}.log 2>&1")

# the save of run v03c chosen by select_v03c and the first 16 hex of its sha256 (set when the selection is known)
V03_SAVE, V03_SHA = os.environ.get("V03_SAVE", "step-0"), os.environ.get("V03_SHA", "0" * 16)

JOBS = {
    "pilot2": {
        "title": "bilge-9b-pilot2",
        "about": ("Pilot 2 (research log 011). Same setup as pilot 1 (2,000 examples, 120 steps, 2xT4 DDP), "
                  "plus:\n"
                  "- the template identity set (224 rows, always kept in full);\n"
                  "- trainable `<tool_call>` rows;\n"
                  "- generation with `repetition_penalty=1.0`.\n\n"
                  "Then a diagnosis on general val data and on tool-call val data."),
        "steps": DATA_STEPS + [
            "python scripts/train_sft.py --model $MODEL --data data/processed --max-train 2000 --max-steps 120 "
            "--save-steps 60 --eval-steps 60 --out /kaggle/working/pilot2",
            # both diagnoses in parallel, one per GPU
            "CUDA_VISIBLE_DEVICES=0 " + DIAG.format(adapter="/kaggle/working/pilot2/adapter", tag="diag_general",
                                                    extra="--n-eval 64") + " > /kaggle/working/diag_general.log 2>&1 & "
            "CUDA_VISIBLE_DEVICES=1 " + DIAG.format(adapter="/kaggle/working/pilot2/adapter", tag="diag_tools",
                                                    extra="--n-eval 40 --eval-source tool10k --skip-base")
            + " > /kaggle/working/diag_tools.log 2>&1; wait; tail -c 6000 /kaggle/working/diag_general.log; "
              "tail -c 4000 /kaggle/working/diag_tools.log",
            "rm -rf /kaggle/working/pilot2/checkpoint-*",  # keep the output small: adapter + summary
        ],
    },
    # Resume check on real hardware (log 020): an uninterrupted run against one split over two Kaggle sessions.
    "resume_a": {
        "title": "sezgi-resume-a",
        "about": "Resume check, session 1: 12 steps without a break, then the same run stopped at step 6.",
        "steps": DATA_STEPS + [
            RESUME_RUN.format(out="full", extra=""),
            RESUME_RUN.format(out="split", extra="--stop-at-step 6"),
            "rm -rf data/raw data/processed",  # session 2 must rebuild the data itself
        ],
    },
    "resume_b": {
        "title": "sezgi-resume-b",
        "about": "Resume check, session 2: continue the stopped run from session 1's output and compare the two.",
        "after": "sezgi-resume-a",
        "restore": ["full", "split"],
        "steps": DATA_STEPS + [
            RESUME_RUN.format(out="split", extra="--resume"),
            "python scripts/check_resume.py --compare /kaggle/working/full /kaggle/working/split",
            "rm -rf data/raw data/processed /kaggle/working/full",
        ],
    },
    "bench": {
        "title": "sezgi-speed",
        "about": "Time and memory per sequence length with and without gradient checkpointing (log 020).",
        "steps": ["USE_HUB_KERNELS=0 python scripts/bench_speed.py --model $MODEL --out /kaggle/working/bench.json"],
    },
    "tooltr": {
        "title": "sezgi-tooltr",
        "about": ("Turkish tool-calling test (log 019) for Sezgi v0.1, the base model and Mert-Bilge, 160 items each. "
                  "Moved here from Colab, whose free GPU limit was reached."),
        "inputs": ["sezgi-v01"],
        "steps": [
            # the items are rebuilt from their source and must be identical to the committed files
            "python scripts/build_tooltr.py\n"
            "echo 'a9c610bbc1d040b32c7bddd89339e8e2cd95fd99efceafbb3eaa12e3a00994f0  eval/tooltr/tools.json\nbfdcbf066014cb79fb83080242198aa092c088530556927275a8ea75d044722b  eval/tooltr/items.jsonl' | sha256sum -c",
            "mkdir -p /kaggle/working/tooltr; df -h /tmp /kaggle/working\n"
            "ADAPTER=$(find /kaggle/input -type d -path '*sezgi-v01*/v01/adapter' | head -1); ls -l $ADAPTER\n"
            "CUDA_VISIBLE_DEVICES=0 " + TOOLTR.format(model="$MODEL --adapter $ADAPTER", tag="sezgi-v01") + " & A=$!\n"
            "CUDA_VISIBLE_DEVICES=1 " + TOOLTR.format(model="$MODEL", tag="bilge-base") + " & B=$!\n"
            "wait $A || { tail -40 /kaggle/working/tooltr/sezgi-v01.log; exit 1; }\n"
            "wait $B || { tail -40 /kaggle/working/tooltr/bilge-base.log; exit 1; }",
            "rm -rf /tmp/bilge-9b-base  # room for the next model\n"
            + TOOLTR.format(model="merterbak/Mert-Bilge-9B-Instruct-TR", tag="mert-bilge")
            + " || { tail -40 /kaggle/working/tooltr/mert-bilge.log; exit 1; }",
            "python scripts/evaluate.py --out /kaggle/working/tooltr --summary",
        ],
    },
    "sezgitest": {
        "title": "sezgi-beceri-testi",
        "about": ("Our own Turkish skill test (log 030): 329 locked questions for Sezgi v0.1, the base model and Mert-Bilge, "
                  "same settings for all. Answers and automatic checks only; the judging follows outside Kaggle."),
        "inputs": ["sezgi-v01"],
        "inline": ["scripts/evaluate.py", "scripts/run_sezgitest.py", "bilgetr/sezgitest.py", "eval/sezgitest/items.jsonl"],
        "mkdir": ["eval/sezgitest"],
        "steps": [
            "mkdir -p /kaggle/working/sezgitest; df -h /tmp /kaggle/working\n"
            "ADAPTER=$(find /kaggle/input -type d -path '*sezgi-v01*/v01/adapter' | head -1); ls -l $ADAPTER\n"
            "CUDA_VISIBLE_DEVICES=0 " + SKILL.format(model="$MODEL --adapter $ADAPTER", tag="sezgi-v01") + " & A=$!\n"
            "CUDA_VISIBLE_DEVICES=1 " + SKILL.format(model="$MODEL", tag="bilge-base") + " & B=$!\n"
            # one failed model must not discard the other one
            "wait $A || { echo 'SEZGI FAILED'; tail -40 /kaggle/working/sezgitest/sezgi-v01.log; }\n"
            "wait $B || { echo 'BASE FAILED'; tail -40 /kaggle/working/sezgitest/bilge-base.log; }",
            "rm -rf /tmp/bilge-9b-base  # room for the next model\n"
            + SKILL.format(model="merterbak/Mert-Bilge-9B-Instruct-TR", tag="mert-bilge")
            + " || { echo 'MERT FAILED'; tail -40 /kaggle/working/sezgitest/mert-bilge.log; }",
            "python scripts/run_sezgitest.py --out /kaggle/working/sezgitest --summary",
        ],
    },
    "sezgitest_v02": {
        "title": "sezgi-v02-testler",
        "about": ("Sezgi v0.2 (log 034): the 329 locked questions of the skill test on one T4; on the other, the benchmarks of the "
                  "training day again, because the older models were measured on a T4 and v0.2 on an A100."),
        "datasets": ["sezgi-v02-adapter"],
        "inline": ["scripts/evaluate.py", "scripts/run_sezgitest.py", "bilgetr/sezgitest.py", "eval/sezgitest/items.jsonl"],
        "mkdir": ["eval/sezgitest"],
        "steps": [
            "IN=$(dirname $(dirname $(find /kaggle/input -path '*sezgi-v02-adapter*' -name adapter_model.safetensors | head -1))); ls -l $IN $IN/adapter $IN/eval_data\n"
            "echo \"d154bad72981a1cf3b65b19d1e960ee3eadbf1028267aa6a611acf33bfe625ca  $IN/adapter/adapter_model.safetensors\" | sha256sum -c\n"
            "mkdir -p /kaggle/working/sezgitest /kaggle/working/t4\n"
            "CUDA_VISIBLE_DEVICES=0 " + SKILL.format(model="$MODEL --adapter $IN/adapter", tag="sezgi-v02") + " & A=$!\n"
            "CUDA_VISIBLE_DEVICES=1 USE_HUB_KERNELS=0 python scripts/evaluate.py --model $MODEL --adapter $IN/adapter --tag sezgi-v02 "
            "--data $IN/eval_data --tasks tooltr gsm8k arc hellaswag piqa --limit gsm8k=400 --out /kaggle/working/t4 > /kaggle/working/t4/sezgi-v02.log 2>&1 & B=$!\n"
            # one failed half must not discard the other one
            "wait $A || { echo 'SKILL TEST FAILED'; tail -40 /kaggle/working/sezgitest/sezgi-v02.log; }\n"
            "wait $B || { echo 'BENCHMARKS FAILED'; tail -40 /kaggle/working/t4/sezgi-v02.log; }",
            "python scripts/run_sezgitest.py --out /kaggle/working/sezgitest --summary; python scripts/evaluate.py --out /kaggle/working/t4 --summary",
        ],
    },
    "tests_v03": {
        "title": "sezgi-v03-testler",
        "about": ("Sezgi v0.3 (log 039): the save chosen by the rule fixed beforehand takes the tests v0.2 and Kivilcim took, on the same "
                  "GPUs (T4) and loaded the same way: the skill test on one T4, the benchmarks and the tool test on the other."),
        "datasets": ["sezgi-v02-adapter", "sezgi-v03c-saves"],  # v02 only for its eval_data folder
        "inline": ["scripts/evaluate.py", "scripts/run_sezgitest.py", "bilgetr/sezgitest.py", "eval/sezgitest/items.jsonl"],
        "mkdir": ["eval/sezgitest"],
        "steps": [
            "DATA=$(dirname $(dirname $(find /kaggle/input -path '*sezgi-v02-adapter*' -name ARC-Challenge-TR.json | head -1)))\n"
            "AD=$(dirname $(find /kaggle/input -path '*sezgi-v03c-saves*/" + V03_SAVE + "/*' -name adapter_model.safetensors | head -1)); ls -l $AD\n"
            "sha256sum $AD/adapter_model.safetensors | grep -q ^" + V03_SHA + "\n"
            "mkdir -p /kaggle/working/sezgitest /kaggle/working/t4\n"
            "CUDA_VISIBLE_DEVICES=0 " + SKILL.format(model="$MODEL --adapter $AD", tag="sezgi-v03") + " & A=$!\n"
            "CUDA_VISIBLE_DEVICES=1 USE_HUB_KERNELS=0 python scripts/evaluate.py --model $MODEL --adapter $AD --tag sezgi-v03 "
            "--data $DATA --tasks tooltr gsm8k arc hellaswag piqa --limit gsm8k=400 --out /kaggle/working/t4 > /kaggle/working/t4/sezgi-v03.log 2>&1 & B=$!\n"
            "wait $A || { echo 'SKILL TEST FAILED'; tail -40 /kaggle/working/sezgitest/sezgi-v03.log; }\n"
            "wait $B || { echo 'BENCHMARKS FAILED'; tail -40 /kaggle/working/t4/sezgi-v03.log; }",
            "python scripts/run_sezgitest.py --out /kaggle/working/sezgitest --summary; python scripts/evaluate.py --out /kaggle/working/t4 --summary",
        ],
    },
    "kivilcim": {
        "title": "sezgi-kivilcim-testi",
        "about": ("Mert-Bilge was renamed Kivilcim-Bilge-9B-Instruct-TR and got new weights on 2026-12-13 (two epochs, then DPO). "
                  "The new version answers the same questions as all other models: the skill test on one T4, the benchmarks on the other."),
        "datasets": ["sezgi-v02-adapter"],  # only for its eval_data folder
        "inline": ["scripts/evaluate.py", "scripts/run_sezgitest.py", "bilgetr/sezgitest.py", "eval/sezgitest/items.jsonl"],
        "mkdir": ["eval/sezgitest"],
        "steps": [
            "rm -rf /tmp/bilge-9b-base  # room for the other model\n"
            "python -c \"from huggingface_hub import snapshot_download as d; print(d('merterbak/Kivilcim-Bilge-9B-Instruct-TR'))\"",
            "DATA=$(dirname $(dirname $(find /kaggle/input -path '*sezgi-v02-adapter*' -name ARC-Challenge-TR.json | head -1))); ls -l $DATA\n"
            "mkdir -p /kaggle/working/sezgitest /kaggle/working/t4\n"
            "CUDA_VISIBLE_DEVICES=0 " + SKILL.format(model="merterbak/Kivilcim-Bilge-9B-Instruct-TR", tag="kivilcim") + " & A=$!\n"
            "CUDA_VISIBLE_DEVICES=1 USE_HUB_KERNELS=0 python scripts/evaluate.py --model merterbak/Kivilcim-Bilge-9B-Instruct-TR --tag kivilcim "
            "--data $DATA --tasks tooltr gsm8k arc hellaswag piqa --limit gsm8k=400 --out /kaggle/working/t4 > /kaggle/working/t4/kivilcim.log 2>&1 & B=$!\n"
            "wait $A || { echo 'SKILL TEST FAILED'; tail -40 /kaggle/working/sezgitest/kivilcim.log; }\n"
            "wait $B || { echo 'BENCHMARKS FAILED'; tail -40 /kaggle/working/t4/kivilcim.log; }",
            "python scripts/run_sezgitest.py --out /kaggle/working/sezgitest --summary; python scripts/evaluate.py --out /kaggle/working/t4 --summary",
        ],
    },
    "translate_test": {
        "title": "sezgi-ceviri-deneme",
        "about": "Trial of scripts/translate_gsm8k.py on the CPU (no GPU quota): 30 items with each Gemma 4 model (log 028).",
        "gpu": False,
        "light": True,
        "inline": ["scripts/translate_gsm8k.py"],
        "steps": ["nproc; free -g | head -2; df -h /tmp | tail -1\n"
                  + "\n".join(f"python scripts/translate_gsm8k.py --model {m} --limit 30 --parallel 4 --hours 2 --out /kaggle/working/{m}.jsonl" for m in ("26b", "12b"))],
    },
    "translate": {
        "title": "sezgi-ceviri",
        "about": ("Turkish translation of the GSM8K training split (MIT) with Gemma 4 26B, 8-bit, split over two T4s (log 028). "
                  "If the 8-bit model does not fit, the 4-bit one is used."),
        "light": True,
        "inline": ["scripts/translate_gsm8k.py"],
        "steps": ["nvidia-smi -L; df -h /tmp | tail -1\n"
                  "RUN='python scripts/translate_gsm8k.py --servers 1 --parallel 12 --hours 10 --max-total 9.5'\n"
                  "$RUN --model 26b-q8 --out /kaggle/working/gsm8k_tr.jsonl || $RUN --model 26b --out /kaggle/working/gsm8k_tr_q4.jsonl"],
    },
    # LoRA rank for v0.2 (log 029): Colab had no A100 or G4 free, so both short runs go side by side on two free T4s
    "rank": {
        "title": "sezgi-rank",
        "about": ("LoRA r=16 against r=64: same 6,424 conversations, 200 steps of 32, one T4 each, same session. "
                  "4-bit base and fp16 as in v0.1. The data does not contain the GSM8K translation."),
        "datasets": ["sezgi-rank-data"],
        "steps": ["DATA=$(dirname $(find /kaggle/input -path '*sezgi-rank-data*' -name train.jsonl | head -1)); cd $DATA\n"
                  "echo 'f5e71c8b94e9c9aae220a79367d67f885957bf115293d4ce7bf1c5876c114815  train.jsonl\n1ddb38b9185732606bab969f9267cc17abbe169478e679ea89c615d1d457027f  val.jsonl' | sha256sum -c",
                  "DATA=$(dirname $(find /kaggle/input -path '*sezgi-rank-data*' -name train.jsonl | head -1)); free -g | head -2\n"
                  "run() { CUDA_VISIBLE_DEVICES=$1 USE_HUB_KERNELS=0 python scripts/train_sft.py --model $MODEL --data $DATA --batch 1 "
                  "--grad-accum 32 --lora-r $2 --lora-alpha $(($2 * 2)) --max-steps 200 --save-steps 50 --eval-steps 100 --max-val 400 "
                  "--time-budget-hours 10 --out /kaggle/working/rank_r$2 > /kaggle/working/rank_r$2.log 2>&1; }\n"
                  "run 0 16 & A=$!\nsleep 90; run 1 64 & B=$!\n"
                  # one failed run must not discard the other one
                  "wait $A || echo 'R16 FAILED'\nwait $B || echo 'R64 FAILED'\n"
                  "tail -c 6000 /kaggle/working/rank_r16.log; tail -c 6000 /kaggle/working/rank_r64.log",
                  "rm -rf /kaggle/working/rank_r*/checkpoint-*; ls -l /kaggle/working/rank_r*"],
    },
    "gguf": {
        "title": "sezgi-v01-gguf",
        "about": ("Merge the v0.1 adapter into Bilge-9B-base and convert it to GGUF for llama.cpp. CPU session: no GPU quota. "
                  "Needs a llama.cpp version with the `bilge` pre-tokenizer."),
        "inputs": ["sezgi-v01"],
        "gpu": False,
        "inline": ["bilgetr/chat_template.jinja", "scripts/export_merged.py", "scripts/check_gguf_tokenizer.py"],
        "steps": [
            "ADAPTER=$(find /kaggle/input -type d -path '*sezgi-v01*/v01/adapter' | head -1)\n"
            "USE_HUB_KERNELS=0 python scripts/export_merged.py --model $MODEL --adapter $ADAPTER --out /tmp/sezgi --dtype float16\n"
            "mkdir -p /tmp/base_tok && cp $MODEL/*.json /tmp/base_tok/ && rm -rf $MODEL",
            "cd /tmp && git clone -q --depth 1 https://github.com/ggml-org/llama.cpp && cd llama.cpp && git log -1 --oneline\n"
            "pip install -q ./gguf-py\n"
            "cmake -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF > /tmp/cmake.log || { tail -30 /tmp/cmake.log; exit 1; }\n"
            "cmake --build build -j 4 --target llama-quantize llama-tokenize llama-completion > /tmp/build.log 2>&1 || { tail -40 /tmp/build.log; exit 1; }",
            "cd /tmp/llama.cpp\n"
            "python convert_hf_to_gguf.py /tmp/sezgi --outtype f16 --outfile /tmp/sezgi-f16.gguf 2>&1 | grep -v 'blk\\.' | tail -40\n"
            "rm -rf /tmp/sezgi\n"
            "# the chat template already writes the first <|im_start|>\n"
            "python gguf-py/gguf/scripts/gguf_set_metadata.py /tmp/sezgi-f16.gguf tokenizer.ggml.add_bos_token false --force\n"
            "build/bin/llama-quantize /tmp/sezgi-f16.gguf /kaggle/working/Sezgi-Bilge-9B-v0.1-Q4_K_M.gguf Q4_K_M 2>&1 | tail -5",
            "python scripts/check_gguf_tokenizer.py --gguf /kaggle/working/Sezgi-Bilge-9B-v0.1-Q4_K_M.gguf --model /tmp/base_tok "
            "--llama-tokenize /tmp/llama.cpp/build/bin/llama-tokenize",
            "printf '<|im_start|>user\\nSen kimsin? Seni kim geliştirdi?<|im_end|>\\n<|im_start|>assistant\\n' > /tmp/p.txt\n"
            "timeout 900 /tmp/llama.cpp/build/bin/llama-completion -m /kaggle/working/Sezgi-Bilge-9B-v0.1-Q4_K_M.gguf -f /tmp/p.txt -n 80 "
            "--temp 0 --repeat-penalty 1.0 -no-cnv < /dev/null 2>/dev/null; ls -l /kaggle/working",
        ],
    },
    "gguf_v02": {
        "title": "sezgi-v02-gguf",
        "about": ("Merge the v0.2 adapter into Bilge-9B-base and convert it to GGUF (8-bit for writing the preference answers, log 039; "
                  "Q4_K_M as a release candidate). CPU session: no GPU quota."),
        "datasets": ["sezgi-v02-adapter"],
        "gpu": False,
        "inline": ["bilgetr/chat_template.jinja", "scripts/export_merged.py", "scripts/check_gguf_tokenizer.py"],
        "steps": [
            # b13171, the newest release, does not know the Bilge tokenizer: use the commit of log 022. The check comes before the long merge.
            "git init -q /tmp/llama.cpp && cd /tmp/llama.cpp && git remote add origin https://github.com/ggml-org/llama.cpp\n"
            "git fetch -q --depth 1 origin 65c49a2e29a4d87e03e2de4ad4a95141409a17e6 && git checkout -q FETCH_HEAD && git log -1 --oneline\n"
            "pip install -q ./gguf-py\n"
            "mkdir -p /tmp/base_tok && cp $MODEL/*.json /tmp/base_tok/\n"
            "python convert_hf_to_gguf.py /tmp/base_tok --vocab-only --outfile /tmp/vocab.gguf 2>&1 | tail -5\n"
            "cmake -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF > /tmp/cmake.log || { tail -30 /tmp/cmake.log; exit 1; }\n"
            "cmake --build build -j 4 --target llama-quantize llama-tokenize llama-completion > /tmp/build.log 2>&1 || { tail -40 /tmp/build.log; exit 1; }",
            "ADAPTER=$(dirname $(find /kaggle/input -path '*sezgi-v02-adapter*' -name adapter_model.safetensors | head -1))\n"
            "echo \"d154bad72981a1cf3b65b19d1e960ee3eadbf1028267aa6a611acf33bfe625ca  $ADAPTER/adapter_model.safetensors\" | sha256sum -c\n"
            "USE_HUB_KERNELS=0 python scripts/export_merged.py --model $MODEL --adapter $ADAPTER --out /tmp/sezgi --dtype float16\n"
            "rm -rf $MODEL",
            "cd /tmp/llama.cpp\n"
            "python convert_hf_to_gguf.py /tmp/sezgi --outtype f16 --outfile /tmp/sezgi-f16.gguf 2>&1 | grep -v 'blk\\.' | tail -20\n"
            "rm -rf /tmp/sezgi\n"
            "# the chat template already writes the first <|im_start|>\n"
            "python gguf-py/gguf/scripts/gguf_set_metadata.py /tmp/sezgi-f16.gguf tokenizer.ggml.add_bos_token false --force\n"
            "for q in Q8_0 Q4_K_M; do build/bin/llama-quantize /tmp/sezgi-f16.gguf /kaggle/working/Sezgi-Bilge-9B-v0.2-$q.gguf $q 2>&1 | tail -3; done",
            "for q in Q8_0 Q4_K_M; do\n"
            "python scripts/check_gguf_tokenizer.py --gguf /kaggle/working/Sezgi-Bilge-9B-v0.2-$q.gguf --model /tmp/base_tok "
            "--llama-tokenize /tmp/llama.cpp/build/bin/llama-tokenize; done",
            "printf '<|im_start|>user\\nSen kimsin? Seni kim geliştirdi?<|im_end|>\\n<|im_start|>assistant\\n' > /tmp/p.txt\n"
            "timeout 900 /tmp/llama.cpp/build/bin/llama-completion -m /kaggle/working/Sezgi-Bilge-9B-v0.2-Q4_K_M.gguf -f /tmp/p.txt -n 80 "
            "--temp 0 --repeat-penalty 1.0 -no-cnv < /dev/null 2>/dev/null\n"
            "cd /kaggle/working && rm -rf bilge && ls -l . && sha256sum *.gguf",
        ],
    },
    "gguf_v03": {
        "title": "sezgi-v03-gguf",
        "about": ("Merge the chosen v0.3 save (log 039) into Bilge-9B-base and convert it to GGUF, Q8_0 and Q4_K_M, the same way as v0.2: "
                  "llama.cpp commit of log 022, tokenizer checked against the original. CPU session: no GPU quota."),
        "datasets": ["sezgi-v03c-saves"],
        "gpu": False,
        "inline": ["bilgetr/chat_template.jinja", "scripts/export_merged.py", "scripts/check_gguf_tokenizer.py"],
        "steps": [
            # b13171, the newest release, does not know the Bilge tokenizer: use the commit of log 022. The check comes before the long merge.
            "git init -q /tmp/llama.cpp && cd /tmp/llama.cpp && git remote add origin https://github.com/ggml-org/llama.cpp\n"
            "git fetch -q --depth 1 origin 65c49a2e29a4d87e03e2de4ad4a95141409a17e6 && git checkout -q FETCH_HEAD && git log -1 --oneline\n"
            "pip install -q ./gguf-py\n"
            "mkdir -p /tmp/base_tok && cp $MODEL/*.json /tmp/base_tok/\n"
            "python convert_hf_to_gguf.py /tmp/base_tok --vocab-only --outfile /tmp/vocab.gguf 2>&1 | tail -5\n"
            "cmake -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF > /tmp/cmake.log || { tail -30 /tmp/cmake.log; exit 1; }\n"
            "cmake --build build -j 4 --target llama-quantize llama-tokenize llama-completion > /tmp/build.log 2>&1 || { tail -40 /tmp/build.log; exit 1; }",
            "ADAPTER=$(dirname $(find /kaggle/input -path '*sezgi-v03c-saves*/" + V03_SAVE + "/*' -name adapter_model.safetensors | head -1)); ls -l $ADAPTER\n"
            "sha256sum $ADAPTER/adapter_model.safetensors | grep -q ^" + V03_SHA + "\n"
            "USE_HUB_KERNELS=0 python scripts/export_merged.py --model $MODEL --adapter $ADAPTER --out /tmp/sezgi --dtype float16\n"
            "rm -rf $MODEL",
            "cd /tmp/llama.cpp\n"
            "python convert_hf_to_gguf.py /tmp/sezgi --outtype f16 --outfile /tmp/sezgi-f16.gguf 2>&1 | grep -v 'blk\\.' | tail -20\n"
            "rm -rf /tmp/sezgi\n"
            "# the chat template already writes the first <|im_start|>\n"
            "python gguf-py/gguf/scripts/gguf_set_metadata.py /tmp/sezgi-f16.gguf tokenizer.ggml.add_bos_token false --force\n"
            "for q in Q8_0 Q4_K_M; do build/bin/llama-quantize /tmp/sezgi-f16.gguf /kaggle/working/Sezgi-Bilge-9B-v0.3-$q.gguf $q 2>&1 | tail -3; done",
            "for q in Q8_0 Q4_K_M; do\n"
            "python scripts/check_gguf_tokenizer.py --gguf /kaggle/working/Sezgi-Bilge-9B-v0.3-$q.gguf --model /tmp/base_tok "
            "--llama-tokenize /tmp/llama.cpp/build/bin/llama-tokenize; done",
            "printf '<|im_start|>user\\nSen kimsin? Seni kim geliştirdi?<|im_end|>\\n<|im_start|>assistant\\n' > /tmp/p.txt\n"
            "timeout 900 /tmp/llama.cpp/build/bin/llama-completion -m /kaggle/working/Sezgi-Bilge-9B-v0.3-Q4_K_M.gguf -f /tmp/p.txt -n 80 "
            "--temp 0 --repeat-penalty 1.0 -no-cnv < /dev/null 2>/dev/null\n"
            "cd /kaggle/working && rm -rf bilge && ls -l . && sha256sum *.gguf",
        ],
    },
    "merge_v03": {
        "title": "sezgi-v03-birlesik",
        "about": ("Merge the chosen v0.3 save (log 039) into Bilge-9B-base and keep the merged model in bf16, for the release: "
                  "the merge is checked against base + adapter before saving. CPU session: no GPU quota."),
        "datasets": ["sezgi-v03c-saves"],
        "gpu": False,
        "inline": ["bilgetr/chat_template.jinja", "scripts/export_merged.py"],
        "steps": [
            "ADAPTER=$(dirname $(find /kaggle/input -path '*sezgi-v03c-saves*/" + V03_SAVE + "/*' -name adapter_model.safetensors | head -1)); ls -l $ADAPTER\n"
            "sha256sum $ADAPTER/adapter_model.safetensors | grep -q ^" + V03_SHA + "\n"
            "df -h /kaggle/working /tmp | tail -2\n"
            "USE_HUB_KERNELS=0 python scripts/export_merged.py --model $MODEL --adapter $ADAPTER "
            "--out /kaggle/working/Sezgi-Bilge-9B-Instruct-TR --dtype bfloat16\n"
            "rm -rf $MODEL",
            "cd /kaggle/working && rm -rf bilge && ls -l Sezgi-Bilge-9B-Instruct-TR && du -sh . && "
            "(cd Sezgi-Bilge-9B-Instruct-TR && sha256sum *.safetensors) && "
            "grep -n 'repetition_penalty' Sezgi-Bilge-9B-Instruct-TR/generation_config.json",
        ],
    },
    "upload_v03": {
        "title": "sezgi-v03-yukleme",
        "about": ("Upload Sezgi v0.3 to Hugging Face (log 039): merged bf16 weights and the LoRA adapter in one repository, the GGUF "
                  "files in another, both created private. Every file is checked against its recorded sha256 before and after. "
                  "Needs the Kaggle secret HF_TOKEN attached to this notebook."),
        "light": True,
        "gpu": False,
        "datasets": ["sezgi-v03c-saves"],
        "inputs": ["sezgi-v03-birlesik", "sezgi-v03-gguf"],
        "mkdir": ["docs/tr"],
        "inline": ["scripts/upload_hf.py", "docs/MODEL_CARD.md", "docs/tr/MODEL_KARTI.md", "docs/GGUF_CARD.md"],
        "inline_binary": ["docs/assets/banner.png"],
        "steps": [
            "MERGED=$(dirname $(find /kaggle/input -path '*sezgi-v03-birlesik*' -name model.safetensors.index.json | head -1))\n"
            "GGUF=$(dirname $(find /kaggle/input -path '*sezgi-v03-gguf*' -name 'Sezgi-Bilge-9B-v0.3-Q8_0.gguf' | head -1))\n"
            "ADAPTER=$(dirname $(find /kaggle/input -path '*sezgi-v03c-saves*/" + V03_SAVE + "/*' -name adapter_model.safetensors | head -1))\n"
            "echo $MERGED $GGUF $ADAPTER\n"
            "python scripts/upload_hf.py --merged $MERGED --gguf $GGUF --adapter $ADAPTER --user abdullahdogan --dry-run\n"
            "python scripts/upload_hf.py --merged $MERGED --gguf $GGUF --adapter $ADAPTER --user abdullahdogan",
        ],
    },
    "cards_v03": {
        "title": "sezgi-v03-kartlar",
        "about": ("Replace only the model cards in the two private Hugging Face repositories of Sezgi v0.3 after the account was renamed "
                  "to abdullahdogan, and later to add the dataset list and the banner (log 039). Weights are not touched; each card is read back and compared. Needs the Kaggle secret HF_TOKEN."),
        "light": True,
        "gpu": False,
        "mkdir": ["docs/tr"],
        "inline": ["scripts/upload_hf.py", "docs/MODEL_CARD.md", "docs/tr/MODEL_KARTI.md", "docs/GGUF_CARD.md"],
        "inline_binary": ["docs/assets/banner.png"],
        "steps": [
            "python scripts/upload_hf.py --cards-only --user abdullahdogan --dry-run\n"
            "python scripts/upload_hf.py --cards-only --user abdullahdogan",
        ],
    },
    "tooltr_upload": {
        "title": "sezgi-arac-testi-yukleme",
        "about": ("Upload the Turkish tool-calling test (log 040) to Hugging Face as the dataset turkish-tool-calling-test, created "
                  "private. The three files travel byte for byte and are checked against their build hashes before and after. "
                  "Needs the Kaggle secret HF_TOKEN."),
        "light": True,
        "gpu": False,
        "inline": ["scripts/upload_hf.py", "scripts/upload_tooltr.py"],
        "inline_binary": ["outputs/hf_tooltr/README.md", "outputs/hf_tooltr/score.py", "outputs/hf_tooltr/data/test.jsonl"],
        "steps": [
            "python scripts/upload_tooltr.py --dir outputs/hf_tooltr --user abdullahdogan --sha README.md=da65e69ddc2491d58b6cba8a425db9958b0814068647e8728045700b41bf4632 score.py=7b27d3c41137fc4ada899325132e8759a021511aff07e00120095414364bdfbc data/test.jsonl=f818ca84cbd75f14759b3fb827d44b0c332c9c351f173ecfe30462c50cb3bcb6 --dry-run\n"
            "python scripts/upload_tooltr.py --dir outputs/hf_tooltr --user abdullahdogan --sha README.md=da65e69ddc2491d58b6cba8a425db9958b0814068647e8728045700b41bf4632 score.py=7b27d3c41137fc4ada899325132e8759a021511aff07e00120095414364bdfbc data/test.jsonl=f818ca84cbd75f14759b3fb827d44b0c332c9c351f173ecfe30462c50cb3bcb6",
        ],
    },
    "pref_answers": {
        "title": "sezgi-v03-cevaplar",
        "about": ("Sezgi v0.2 writes up to five answers to each prompt of the preference pool (logs 038 and 039). Prompts only from "
                  "training sources; 10 % are held out and only measure the result. A trial of 40 prompts runs first."),
        "light": True,
        "datasets": ["sezgi-v03-sorular"],
        "inputs": ["sezgi-v02-gguf"],
        "inline": ["scripts/gen_pref.py"],
        "steps": [
            "nvidia-smi -L\n"
            "GGUF=$(find /kaggle/input -name 'Sezgi-Bilge-9B-v0.2-Q8_0.gguf' | head -1); REQ=$(find /kaggle/input -name requests.jsonl | head -1); ls -l $GGUF $REQ\n"
            "time cp $GGUF /tmp/model.gguf\n"
            "python scripts/gen_pref.py run --gguf /tmp/model.gguf --requests $REQ --out /tmp/trial.jsonl --limit 40 --samples 2\n"
            "sleep 10; python scripts/gen_pref.py run --gguf /tmp/model.gguf --requests $REQ --out /kaggle/working/answers.jsonl --samples 5 --hours 7\n"
            "wc -l /kaggle/working/answers.jsonl",
        ],
    },
    "pref_help": {
        "title": "sezgi-v03-cevaplar-2",
        "about": ("Second round of the preference data (log 039): prompts to which Sezgi v0.2 gave no right answer are asked once more with "
                  "help (the rule is stressed, or the model corrects its own answer). The answers are checked against the original prompts."),
        "light": True,
        "live": True,
        "datasets": ["sezgi-v03-sorular-2"],
        "inputs": ["sezgi-v02-gguf"],
        "inline": ["scripts/gen_pref.py"],
        "steps": [
            "nvidia-smi -L\n"
            "GGUF=$(find /kaggle/input -name 'Sezgi-Bilge-9B-v0.2-Q8_0.gguf' | head -1); REQ=$(find /kaggle/input -name requests_help.jsonl | head -1); ls -l $GGUF $REQ\n"
            "cp $GGUF /tmp/model.gguf\n"
            "python scripts/gen_pref.py run --gguf /tmp/model.gguf --requests $REQ --out /tmp/trial.jsonl --limit 40 --samples 1\n"
            "sleep 10; python scripts/gen_pref.py run --gguf /tmp/model.gguf --requests $REQ --out /kaggle/working/answers_help.jsonl --samples 4 --hours 3.5\n"
            "wc -l /kaggle/working/answers_help.jsonl",
        ],
    },
    "select_v03": {
        "title": "sezgi-v03-kayit-secimi",
        "about": ("Which save of the preference training becomes v0.3 (log 039): v0.2 and the saves after 74, 111 and 148 steps answer the "
                  "491 held-out preference prompts, loaded like every tested model (nf4, T4), two models per GPU one after the other."),
        "live": True,
        "datasets": ["sezgi-v02-adapter", "sezgi-v03-adapters"],
        "inline": ["scripts/select_save.py", "scripts/score_pref.py", "eval/pref_heldout/prompts.jsonl"],
        "mkdir": ["eval/pref_heldout"],
        "steps": [
            "V02=$(dirname $(find /kaggle/input -path '*sezgi-v02-adapter*' -name adapter_model.safetensors | head -1))\n"
            "V03=$(dirname $(dirname $(find /kaggle/input -path '*sezgi-v03-adapters*' -name adapter_model.safetensors | head -1))); ls -l $V02 $V03/*\n"
            "echo \"d154bad72981a1cf3b65b19d1e960ee3eadbf1028267aa6a611acf33bfe625ca  $V02/adapter_model.safetensors\" | sha256sum -c\n"
            "mkdir -p /kaggle/working/select\n"
            "S='python scripts/select_save.py --model '$MODEL' --prompts eval/pref_heldout/prompts.jsonl --out /kaggle/working/select'\n"
            "(export CUDA_VISIBLE_DEVICES=0 USE_HUB_KERNELS=0; $S --adapter $V02 --tag v02 && $S --adapter $V03/step-74 --tag step-074) > /kaggle/working/select/gpu0.log 2>&1 & A=$!\n"
            "(export CUDA_VISIBLE_DEVICES=1 USE_HUB_KERNELS=0; $S --adapter $V03/step-111 --tag step-111 && $S --adapter $V03/step-148 --tag step-148) > /kaggle/working/select/gpu1.log 2>&1 & B=$!\n"
            "while kill -0 $A 2>/dev/null || kill -0 $B 2>/dev/null; do sleep 300; tail -n 1 /kaggle/working/select/gpu0.log /kaggle/working/select/gpu1.log; done\n"
            "wait $A || { echo 'GPU0 FAILED'; tail -40 /kaggle/working/select/gpu0.log; }\n"
            "wait $B || { echo 'GPU1 FAILED'; tail -40 /kaggle/working/select/gpu1.log; }",
            "python scripts/select_save.py --out /kaggle/working/select --prompts eval/pref_heldout/prompts.jsonl --summary",
        ],
    },
    "select_v03c": {
        "title": "sezgi-v03c-kayit-secimi",
        "about": ("Third preference round (log 039): every save of run v03c and its start, step 176 of run v03b, answer the 491 held-out "
                  "preference prompts on a T4, loaded like every tested model (nf4, greedy). The save is chosen by the rule fixed "
                  "beforehand: no group more than two right answers below v0.2 (measured on a T4 by sezgi-v03-kayit-secimi)."),
        "live": True,
        "datasets": ["sezgi-v03b-step176", "sezgi-v03c-saves"],
        "inline": ["scripts/select_save.py", "scripts/score_pref.py", "eval/pref_heldout/prompts.jsonl"],
        "mkdir": ["eval/pref_heldout"],
        "steps": [
            "A176=$(dirname $(find /kaggle/input -path '*sezgi-v03b-step176*' -name adapter_model.safetensors | head -1))\n"
            "sha256sum $A176/adapter_model.safetensors | grep -q ^08f2c94dfc0e19c7\n"
            "L=\"$A176:v03b-step-176\"; for d in $(find /kaggle/input -path '*sezgi-v03c-saves*' -name adapter_model.safetensors | xargs -n1 dirname | sort -V); do L=\"$L $d:v03c-$(basename $d)\"; done; echo $L\n"
            "mkdir -p /kaggle/working/select\n"
            "S='python scripts/select_save.py --model '$MODEL' --prompts eval/pref_heldout/prompts.jsonl --out /kaggle/working/select'\n"
            "G0=''; G1=''; i=0; for x in $L; do if [ $((i % 2)) = 0 ]; then G0=\"$G0 $x\"; else G1=\"$G1 $x\"; fi; i=$((i+1)); done\n"
            "run() { for x in $2; do CUDA_VISIBLE_DEVICES=$1 USE_HUB_KERNELS=0 $S --adapter ${x%%:*} --tag ${x##*:} || return 1; done; }\n"
            "run 0 \"$G0\" > /kaggle/working/select/gpu0.log 2>&1 & A=$!\n"
            "run 1 \"$G1\" > /kaggle/working/select/gpu1.log 2>&1 & B=$!\n"
            "while kill -0 $A 2>/dev/null || kill -0 $B 2>/dev/null; do sleep 300; tail -n 1 /kaggle/working/select/gpu0.log /kaggle/working/select/gpu1.log; done\n"
            "wait $A || { echo 'GPU0 FAILED'; tail -40 /kaggle/working/select/gpu0.log; }\n"
            "wait $B || { echo 'GPU1 FAILED'; tail -40 /kaggle/working/select/gpu1.log; }",
            "python scripts/select_save.py --out /kaggle/working/select --prompts eval/pref_heldout/prompts.jsonl --summary",
        ],
    },
    "v03_fix_answers": {
        "title": "sezgi-v03-duzeltme-cevaplari",
        "about": ("Iterative preference round (log 039): the save after 111 steps no longer calls tools when all values are given and lost a little "
                  "in maths. It answers the 1,264 training prompts of these two groups (never the held-out ones); its wrong answers become the "
                  "rejected side of new pairs, v0.2's right answers the chosen side."),
        "live": True,
        "datasets": ["sezgi-v03-adapters", "sezgi-v03-fix-prompts"],
        "inline": ["scripts/select_save.py", "scripts/score_pref.py"],
        "steps": [
            "V03=$(dirname $(dirname $(find /kaggle/input -path '*sezgi-v03-adapters*' -name adapter_model.safetensors | head -1))); ls -l $V03/step-111\n"
            "echo \"21ff2dc1dd7e5186\" && sha256sum $V03/step-111/adapter_model.safetensors | grep -q ^21ff2dc1dd7e5186\n"
            "FP=$(find /kaggle/input -name fix_prompts.jsonl | head -1); wc -l $FP; mkdir -p /kaggle/working/fix\n"
            "S='python scripts/select_save.py --model '$MODEL' --adapter '$V03'/step-111 --prompts '$FP' --out /kaggle/working/fix --batch 16'\n"
            "(export CUDA_VISIBLE_DEVICES=0 USE_HUB_KERNELS=0; $S --tag part1 --part 1/2) > /kaggle/working/fix/gpu0.log 2>&1 & A=$!\n"
            "(export CUDA_VISIBLE_DEVICES=1 USE_HUB_KERNELS=0; $S --tag part2 --part 2/2) > /kaggle/working/fix/gpu1.log 2>&1 & B=$!\n"
            "while kill -0 $A 2>/dev/null || kill -0 $B 2>/dev/null; do sleep 180; tail -n 1 /kaggle/working/fix/gpu0.log /kaggle/working/fix/gpu1.log; done\n"
            "wait $A || { echo 'GPU0 FAILED'; tail -40 /kaggle/working/fix/gpu0.log; }\n"
            "wait $B || { echo 'GPU1 FAILED'; tail -40 /kaggle/working/fix/gpu1.log; }",
            "python scripts/select_save.py --out /kaggle/working/fix --prompts $(find /kaggle/input -name fix_prompts.jsonl | head -1) --summary",
        ],
    },
    "v03_tool_answers": {
        "title": "sezgi-v03-arac-cevaplari",
        "about": ("Third preference round (log 039): the second run's save after 176 steps calls tools again when all values are given, but "
                  "now asks for a missing value less often than v0.2. It answers the 1,265 training prompts of all three tool groups (call, ask, "
                  "no tool; never the held-out ones), so that the new pairs can teach both directions in balance."),
        "live": True,
        "datasets": ["sezgi-v03b-step176", "sezgi-v03-tool-prompts"],
        "inline": ["scripts/select_save.py", "scripts/score_pref.py"],
        "steps": [
            "A176=$(dirname $(find /kaggle/input -path '*sezgi-v03b-step176*' -name adapter_model.safetensors | head -1)); ls -l $A176\n"
            "echo \"08f2c94dfc0e19c7\" && sha256sum $A176/adapter_model.safetensors | grep -q ^08f2c94dfc0e19c7\n"
            "FP=$(find /kaggle/input -name tool_prompts.jsonl | head -1); wc -l $FP; mkdir -p /kaggle/working/tools\n"
            "S='python scripts/select_save.py --model '$MODEL' --adapter '$A176' --prompts '$FP' --out /kaggle/working/tools --batch 16'\n"
            "(export CUDA_VISIBLE_DEVICES=0 USE_HUB_KERNELS=0; $S --tag part1 --part 1/2) > /kaggle/working/tools/gpu0.log 2>&1 & A=$!\n"
            "(export CUDA_VISIBLE_DEVICES=1 USE_HUB_KERNELS=0; $S --tag part2 --part 2/2) > /kaggle/working/tools/gpu1.log 2>&1 & B=$!\n"
            "while kill -0 $A 2>/dev/null || kill -0 $B 2>/dev/null; do sleep 180; tail -n 1 /kaggle/working/tools/gpu0.log /kaggle/working/tools/gpu1.log; done\n"
            "wait $A || { echo 'GPU0 FAILED'; tail -40 /kaggle/working/tools/gpu0.log; }\n"
            "wait $B || { echo 'GPU1 FAILED'; tail -40 /kaggle/working/tools/gpu1.log; }",
            "python scripts/select_save.py --out /kaggle/working/tools --prompts $(find /kaggle/input -name tool_prompts.jsonl | head -1) --summary",
        ],
    },
    "v01": {
        "title": "sezgi-v01",
        "about": ("Sezgi v0.1 (research log 015): the first full run, on one Kaggle session.\n"
                  "- data pool rebuilt with the Sezgi / Abdullah Doğan identity (D04);\n"
                  "- 20,480 sampled examples + the full identity set, 640 steps (~12M tokens at the pilot-2 "
                  "rate of ~18.8k tokens/step);\n"
                  "- a 10.25 h training time budget: training stops and saves cleanly before the 12 h "
                  "session limit if throughput is lower than measured;\n"
                  "- the last checkpoint (with optimizer state) is kept so a later run can continue.\n\n"
                  "Then the pilot-2 diagnosis on general and tool-call val data."),
        "steps": DATA_STEPS + [
            "python scripts/train_sft.py --model $MODEL --data data/processed --max-train 20480 --max-steps 640 "
            "--save-steps 80 --eval-steps 80 --time-budget-hours 10.25 --out /kaggle/working/v01",
            "CUDA_VISIBLE_DEVICES=0 " + DIAG.format(adapter="/kaggle/working/v01/adapter", tag="diag_general",
                                                    extra="--n-eval 64") + " > /kaggle/working/diag_general.log 2>&1 & "
            "CUDA_VISIBLE_DEVICES=1 " + DIAG.format(adapter="/kaggle/working/v01/adapter", tag="diag_tools",
                                                    extra="--n-eval 40 --eval-source tool10k --skip-base")
            + " > /kaggle/working/diag_tools.log 2>&1; wait; tail -c 6000 /kaggle/working/diag_general.log; "
              "tail -c 4000 /kaggle/working/diag_tools.log",
        ],
    },
}

# v0.2: one run over several sessions (log 027). Hours per session follow the weekly GPU quota: 28.3 h until 19 Dec, then 30 h.
for i, hours in enumerate([11.6, 11.6, 4.6, 11.6, 11.6], 1):
    JOBS[f"v02_s{i}"] = {
        "title": f"sezgi-v02-s{i}",
        "about": f"Sezgi v0.2, session {i} (research log 027). Session 1 measures the speed and fixes the number of steps.",
        "datasets": ["sezgi-v02-data"],
        **({"after": f"sezgi-v02-s{i - 1}", "restore": ["v02"]} if i > 1 else {}),
        "steps": ["DATA=$(dirname $(find /kaggle/input -path '*sezgi-v02-data*' -name lengths.json | head -1)); ls -l $DATA; free -g | head -2\n"
                  f"python scripts/v02_session.py --model $MODEL --data $DATA --out /kaggle/working/v02 --hours {hours}"
                  + (" --resume" if i > 1 else "")],
    }


def notebook(job: dict) -> dict:
    setup = """import glob, os, shutil, subprocess, time
os.environ["SESSION_T0"] = str(time.time())
def one(pattern):
    hits = sorted(glob.glob(pattern, recursive=True))
    assert hits, f"missing input: {pattern}"
    return hits[0]
code = os.path.dirname(os.path.dirname(one("/kaggle/input/**/bilge-9b-instruct-tr-code/**/bilgetr/chat_format.py")))
shutil.copytree(code, "/kaggle/working/bilge", dirs_exist_ok=True)
src_model = os.path.dirname(one("/kaggle/input/**/bilge-9b-base/config.json"))
t0 = time.time()
shutil.copytree(src_model, "/tmp/bilge-9b-base", dirs_exist_ok=True)
print(f"model copied to local disk in {time.time() - t0:.0f} s")
os.environ["MODEL"] = "/tmp/bilge-9b-base"
print(open("/kaggle/working/bilge/CODE_VERSION").read())
%cd /kaggle/working/bilge"""
    for name in job.get("restore", []):  # checkpoints of the previous session
        setup += f'''
shutil.copytree(one("/kaggle/input/**/{job["after"]}/**/{name}/run_config.json").rsplit("/", 1)[0], "/kaggle/working/{name}", dirs_exist_ok=True)'''
    install = """!pip install -q -U transformers==5.27.1 peft==0.22.0 accelerate==1.16.0 bitsandbytes==0.51.0 datasets
import torch, transformers, peft, accelerate, bitsandbytes
print(torch.__version__, transformers.__version__, peft.__version__, accelerate.__version__, bitsandbytes.__version__, torch.cuda.device_count(), "GPUs")"""
    if job.get("light"):  # no model mirror, no training stack
        setup, install = "import os\nos.makedirs('scripts', exist_ok=True)", "!pip install -q huggingface_hub pandas pyarrow"
    cells = [("markdown", f"# {job['title']}\n\n{job['about']}\n\nGenerated by `scripts/kaggle_job.py`; do not edit by hand."),
             ("code", setup), ("code", install)]
    # files newer than the uploaded code snapshot
    if job.get("mkdir"):
        cells.append(("code", f"for d in {job['mkdir']}: os.makedirs(d, exist_ok=True)"))
    cells += [("code", f"%%writefile {f}\n" + (ROOT / f).read_text(encoding="utf-8")) for f in job.get("inline", [])]
    cells += [("code", "import base64, gzip, pathlib\n"  # exact bytes (pictures, data) travel gzipped in base64: Kaggle takes 1 MB at most
               f"pathlib.Path({f!r}).parent.mkdir(parents=True, exist_ok=True)\n"
               f"pathlib.Path({f!r}).write_bytes(gzip.decompress(base64.b64decode("
               f"{base64.b64encode(gzip.compress((ROOT / f).read_bytes(), mtime=0)).decode()!r})))")
              for f in job.get("inline_binary", [])]
    # %%bash: no IPython $var/{expr} expansion; set -eo pipefail stops the job. Its output reaches the log only when the cell ends;
    # a "live" job prints line by line, so `kaggle kernels logs -f` shows the progress.
    if job.get("live"):
        for i, step in enumerate(job["steps"]):
            cells += [("code", f"%%writefile step{i}.sh\nset -eo pipefail\n{step}"),
                      ("code", f"import subprocess\np = subprocess.Popen(['bash', 'step{i}.sh'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace')\n"
                               "for line in p.stdout:\n    print(line, end='', flush=True)\nassert p.wait() == 0, 'the step failed'")]
    else:
        cells += [("code", "%%bash\nset -eo pipefail\n" + step) for step in job["steps"]]
    return {"cells": [{"cell_type": t, "metadata": {}, "source": s,
                       **({"outputs": [], "execution_count": None} if t == "code" else {})} for t, s in cells],
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("job", choices=list(JOBS))
    ap.add_argument("--push", action="store_true")
    args = ap.parse_args()
    job = JOBS[args.job]
    d = ROOT / "notebooks" / f"kaggle_{args.job}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "job.ipynb").write_text(json.dumps(notebook(job), indent=1, ensure_ascii=False), encoding="utf-8")
    gpu = job.get("gpu", True)
    meta = {"id": f"{USER}/{job['title']}", "title": job["title"], "code_file": "job.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": gpu, "enable_internet": True,
            **({"machine_shape": "NvidiaTeslaT4"} if gpu else {}), "dataset_sources": [*([] if job.get("light") else [CODE_DATASET]), *(f"{USER}/{x}" for x in job.get("datasets", []))], "competition_sources": [],
            "kernel_sources": ([] if job.get("light") else [MIRROR]) + [f"{USER}/{k}" for k in [*job.get("inputs", []), *([job["after"]] if "after" in job else [])]]}
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("wrote", d)
    if args.push:
        # the CLI exits with 0 even when Kaggle rejects the push, so read its answer
        p = subprocess.run(["kaggle", "kernels", "push", "-p", str(d)], capture_output=True, text=True)
        print(p.stdout + p.stderr, flush=True)
        if p.returncode or "successfully pushed" not in p.stdout:
            raise SystemExit(BUSY if "session count" in p.stdout + p.stderr else 1)


if __name__ == "__main__":
    main()
