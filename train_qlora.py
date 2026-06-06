# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 mdi-git. Licensed under CC BY-NC-SA 4.0.
"""
Gemma 3n E2B QLoRA fine-tuning on Korean instruction data (KoAlpaca v1.1a).
Target hardware: single RTX A5000 24GB.

Env vars:
  MAX_STEPS   : number of training steps (default 500). Set to 5 for smoke test.
  MAX_SAMPLES : cap number of training samples (default: all).
  OUTPUT_DIR  : where to write adapter (default ./outputs/gemma3n-e2b-ko-lora)
"""
import os
import pandas as pd

MODEL_DIR   = os.environ.get("MODEL_DIR", "/home/youlsa/leaderboard/models/gemma-3n-E2B-it")
DATA_PATH   = os.environ.get("DATA_PATH", "/home/youlsa/leaderboard/data/koalpaca_train.parquet")
OUTPUT_DIR  = os.environ.get("OUTPUT_DIR", "/home/youlsa/leaderboard/outputs/gemma3n-e2b-ko-lora")
MAX_STEPS   = int(os.environ.get("MAX_STEPS", "500"))
MAX_SAMPLES = int(os.environ.get("MAX_SAMPLES", "0"))  # 0 = all
MAX_SEQ_LEN = int(os.environ.get("MAX_SEQ_LEN", "1024"))
# 4-bit conflicts with Gemma3n AltUp weight clamping (uint8 cast error) -> default bf16 LoRA
LOAD_IN_4BIT = os.environ.get("LOAD_IN_4BIT", "0") == "1"

from unsloth import FastModel
from unsloth.chat_templates import get_chat_template, train_on_responses_only
import torch
from datasets import Dataset
from trl import SFTTrainer, SFTConfig

print(f"[info] torch {torch.__version__} cuda={torch.cuda.is_available()} dev={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}")

# ----------------------------------------------------------------------------
# 1. Load model (4-bit) + LoRA
# ----------------------------------------------------------------------------
model, tokenizer = FastModel.from_pretrained(
    model_name = MODEL_DIR,
    max_seq_length = MAX_SEQ_LEN,
    dtype = None,
    load_in_4bit = LOAD_IN_4BIT,
    full_finetuning = False,
)
print(f"[info] load_in_4bit={LOAD_IN_4BIT}")

model = FastModel.get_peft_model(
    model,
    r = 16,
    lora_alpha = 16,
    lora_dropout = 0,
    bias = "none",
    finetune_vision_layers = False,
    finetune_language_layers = True,
    finetune_attention_modules = True,
    finetune_mlp_modules = True,
    random_state = 3407,
)

tokenizer = get_chat_template(tokenizer, chat_template="gemma-3")

# ----------------------------------------------------------------------------
# 2. Build dataset (KoAlpaca -> chat -> formatted text)
# ----------------------------------------------------------------------------
df = pd.read_parquet(DATA_PATH)
print(f"[info] raw dataset: {len(df)} rows, columns={list(df.columns)}")

def to_messages(row):
    instr = str(row.get("instruction", "") or "").strip()
    inp = str(row.get("input", "") or "").strip() if "input" in row else ""
    out = str(row.get("output", "") or "").strip()
    user = instr if not inp else f"{instr}\n\n{inp}"
    return [
        {"role": "user", "content": user},
        {"role": "assistant", "content": out},
    ]

records = []
for _, row in df.iterrows():
    msgs = to_messages(row)
    if not msgs[0]["content"] or not msgs[1]["content"]:
        continue
    records.append({"messages": msgs})

if MAX_SAMPLES > 0:
    records = records[:MAX_SAMPLES]
print(f"[info] usable examples: {len(records)}")

ds = Dataset.from_list(records)

def formatting(examples):
    texts = [
        tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=False)
        for m in examples["messages"]
    ]
    return {"text": texts}

ds = ds.map(formatting, batched=True, remove_columns=ds.column_names)
print("[info] sample formatted text:\n", ds[0]["text"][:500])

# ----------------------------------------------------------------------------
# 3. Train
# ----------------------------------------------------------------------------
trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = ds,
    args = SFTConfig(
        dataset_text_field = "text",
        max_seq_length = MAX_SEQ_LEN,
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 4,
        warmup_steps = 5,
        max_steps = MAX_STEPS,
        learning_rate = 2e-4,
        logging_steps = 10,
        optim = "adamw_8bit",
        weight_decay = 0.01,
        lr_scheduler_type = "linear",
        seed = 3407,
        output_dir = OUTPUT_DIR,
        report_to = "none",
        save_strategy = "no",
    ),
)

# Train only on assistant responses (gemma-3 turn markers)
trainer = train_on_responses_only(
    trainer,
    instruction_part = "<start_of_turn>user\n",
    response_part = "<start_of_turn>model\n",
)

stats = trainer.train()
print("[info] train stats:", stats)

# ----------------------------------------------------------------------------
# 4. Save adapter
# ----------------------------------------------------------------------------
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"[done] adapter saved to {OUTPUT_DIR}")