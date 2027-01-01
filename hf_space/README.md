---
title: Simeron Recall
emoji: ⚡
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.49.1
app_file: app.py
pinned: false
license: apache-2.0
suggested_hardware: zero-a10g
short_description: Encrypted single-file AI memory with live edits and erasure
---

# Simeron Recall Interactive Hugging Face Space

Try **Simeron Recall** live in your browser:
1. **Try It Live:** Teach the AI any new fact, code, or rule it has never seen before. Compare **Base AI alone** vs **+ Simeron Recall** side by side, then update or delete facts in place.
2. **50,000-Doc Scale Test:** Hide your own secret fact inside **50,000 real Wikipedia articles** (`24.6 MiB`) and watch Simeron Recall retrieve it with zero plaintext database.
3. **Privacy Check:** Scan the saved `.srm` v2 memory file bytes for your secret word (`0 plain-text matches`) with per-bucket AES-256-GCM and optional whole-file password encryption.

## Space Configuration (Environment Variables)
- `SIMERON_MODEL_ID`: Frozen base model (default: `SimeronAI/Marlin-4B`)
- `SIMERON_SRM_REPO`: Hugging Face repo hosting pre-packed `.srm` v2 checkpoints (default: `SimeronAI/simeron-recall`, local `../artifacts_ready/*.srm` is checked first when running locally)
- `SIMERON_PRELOAD`: Set to `1` to warm CPU weights and `wiki_50k_zstd.srm` at boot on ZeroGPU workers (default: `1` on HF Spaces, `0` locally)
