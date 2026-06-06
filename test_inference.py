# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 mdi-git. Licensed under CC BY-NC-SA 4.0.
"""Standalone inference sanity test for the merged model using plain transformers."""
import os, torch
from transformers import AutoProcessor, AutoModelForImageTextToText

MERGED = os.environ.get("MERGED_DIR", "/home/youlsa/leaderboard/outputs/gemma3n-e2b-ko-merged")

proc = AutoProcessor.from_pretrained(MERGED)
model = AutoModelForImageTextToText.from_pretrained(
    MERGED, torch_dtype=torch.bfloat16, device_map="auto"
)
model.eval()

prompts = [
    "한국의 수도는 어디인가요? 한 문장으로 답하세요.",
    "광합성이 무엇인지 초등학생도 이해할 수 있게 짧게 설명해줘.",
    "다음 문장을 영어로 번역해줘: 오늘 날씨가 정말 좋네요.",
    "사과 3개와 배 2개가 있습니다. 과일은 모두 몇 개인가요?",
]

print("\n================ INFERENCE SANITY (plain transformers) ================")
for p in prompts:
    messages = [{"role": "user", "content": [{"type": "text", "text": p}]}]
    inputs = proc.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True,
        return_dict=True, return_tensors="pt",
    ).to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=200, do_sample=False)
    text = proc.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    print(f"\n[Q] {p}\n[A] {text.strip()}")
print("\n======================================================================")
print("[done] inference sanity complete")