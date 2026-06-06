# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 mdi-git. Licensed under CC BY-NC-SA 4.0.
"""
Upload the merged model to the Hugging Face Hub.
Requires a WRITE token (env HF_WRITE_TOKEN or HF_TOKEN).

Env vars:
  HF_WRITE_TOKEN / HF_TOKEN : write-enabled token (required)
  REPO_ID    : target repo id, e.g. ION-Communications/gemma-3n-E2B-ko (required)
  MERGED_DIR : merged model dir (default ./outputs/gemma3n-e2b-ko-merged)
  PRIVATE    : "1" to create a private repo (default public)
"""
import os, sys, shutil
from huggingface_hub import HfApi, create_repo

TOKEN = os.environ.get("HF_WRITE_TOKEN") or os.environ.get("HF_TOKEN")
# Fallback: read from a local token file (chmod 600)
_TOKEN_FILE = "/home/youlsa/leaderboard/.hf_write_token"
if not TOKEN and os.path.exists(_TOKEN_FILE):
    with open(_TOKEN_FILE) as f:
        TOKEN = f.read().strip()
REPO_ID = os.environ.get("REPO_ID", "ION-Communications/gemma-3n-E2B-ko")
MERGED_DIR = os.environ.get("MERGED_DIR", "/home/youlsa/leaderboard/outputs/gemma3n-e2b-ko-merged")
PRIVATE = os.environ.get("PRIVATE", "0") == "1"

if not TOKEN:
    sys.exit("ERROR: set HF_WRITE_TOKEN (write-enabled).")
if not REPO_ID:
    sys.exit("ERROR: set REPO_ID, e.g. ION-Communications/gemma-3n-E2B-ko")
if not os.path.isdir(MERGED_DIR):
    sys.exit(f"ERROR: merged dir not found: {MERGED_DIR}")

# Ensure a model card exists
card_src = "/home/youlsa/leaderboard/outputs/MODEL_CARD.md"
card_dst = os.path.join(MERGED_DIR, "README.md")
if os.path.exists(card_src) and not os.path.exists(card_dst):
    shutil.copy(card_src, card_dst)

api = HfApi(token=TOKEN)
create_repo(REPO_ID, token=TOKEN, private=PRIVATE, exist_ok=True, repo_type="model")
print(f"[info] uploading {MERGED_DIR} -> {REPO_ID} (private={PRIVATE})")
api.upload_folder(
    folder_path=MERGED_DIR,
    repo_id=REPO_ID,
    repo_type="model",
    commit_message="Add Gemma 3n E2B Korean QLoRA fine-tune",
)
print(f"[done] https://huggingface.co/{REPO_ID}")