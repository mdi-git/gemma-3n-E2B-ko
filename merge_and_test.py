# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 mdi-git. Licensed under CC BY-NC-SA 4.0.
"""
Merge the QLoRA adapter into Gemma 3n E2B and run a Korean generation sanity check.
Outputs a merged 16-bit model usable for upload / evaluation.

Env vars:
  ADAPTER_DIR : LoRA adapter dir (default ./outputs/gemma3n-e2b-ko-lora)
  MERGED_DIR  : output merged model dir (default ./outputs/gemma3n-e2b-ko-merged)
"""
import os
from unsloth import FastModel
import torch

MODEL_DIR  = os.environ.get("MODEL_DIR", "/home/youlsa/leaderboard/models/gemma-3n-E2B-it")
ADAPTER_DIR = os.environ.get("ADAPTER_DIR", "/home/youlsa/leaderboard/outputs/gemma3n-e2b-ko-lora")
MERGED_DIR  = os.environ.get("MERGED_DIR", "/home/youlsa/leaderboard/outputs/gemma3n-e2b-ko-merged")
MAX_SEQ_LEN = int(os.environ.get("MAX_SEQ_LEN", "1024"))

# Load base in 16-bit then attach adapter for a clean merge
model, tokenizer = FastModel.from_pretrained(
    model_name = ADAPTER_DIR,   # adapter dir contains adapter + references base
    max_seq_length = MAX_SEQ_LEN,
    dtype = None,
    load_in_4bit = False,
)

from unsloth.chat_templates import get_chat_template
tokenizer = get_chat_template(tokenizer, chat_template="gemma-3")

# --- sanity generation BEFORE merge save ---
prompts = [
    "한국의 수도는 어디인가요? 한 문장으로 답하세요.",
    "광합성이 무엇인지 초등학생도 이해할 수 있게 설명해줘.",
    "다음 문장을 영어로 번역해줘: 오늘 날씨가 정말 좋네요.",
]
print("\n================ SANITY GENERATION ================")
try:
    for p in prompts:
        msgs = [{"role": "user", "content": [{"type": "text", "text": p}]}]
        inputs = tokenizer.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=True,
            return_tensors="pt", return_dict=True,
        ).to(model.device)
        out = model.generate(**inputs, max_new_tokens=200, temperature=0.7, top_p=0.95, do_sample=True)
        text = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"\n[Q] {p}\n[A] {text.strip()}")
except Exception as e:
    print(f"[warn] sanity generation skipped due to: {type(e).__name__}: {e}")
print("===================================================\n")

# --- merge + save 16-bit ---
print(f"[info] saving merged 16-bit model to {MERGED_DIR}")
model.save_pretrained_merged(MERGED_DIR, tokenizer, save_method="merged_16bit")
print(f"[done] merged model saved to {MERGED_DIR}")