#!/usr/bin/env python3
"""Run Simeron Recall (24.6 MiB Wikipedia 50K or local docs) offline on a laptop with Ollama + Marlin-4B.

Zero Hugging Face PyTorch LLM required, zero CUDA GPU required (<40 MiB scan RAM on CPU / Apple Silicon).

Usage:
    # 1. Start Ollama with Marlin-4B (2.6 GB):
    ollama pull hf.co/SimeronAI/Marlin-4B

    # 2. Run this script:
    python examples/quickstart_ollama_marlin.py
"""
from __future__ import annotations

import argparse
from huggingface_hub import hf_hub_download
from simeron_recall import RecallStore


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ollama:hf.co/SimeronAI/Marlin-4B", help="Generator (ollama:<name> or openai:<name>)")
    ap.add_argument("--base-url", default=None, help="Optional Ollama or llama-server / vLLM base URL")
    ap.add_argument("--question", default="Who won Super Bowl 50?")
    args = ap.parse_args()

    srm_path = hf_hub_download(repo_id="SimeronAI/simeron-recall", filename="wiki_50k_zstd.srm")
    store = RecallStore.load(srm_path)
    print(f"Loaded {store.n_records:,} passages from {srm_path} (no PyTorch LLM loaded)")

    hits = store.search(args.question, top_k=5)
    print(f"\nTop retrieval hit (id={hits[0].record_id}, score={hits[0].score:.3f}):\n  {hits[0].text[:200]}...")

    reply = store.ask(args.question, generator=args.model, base_url=args.base_url, top_k=5)
    print(f"\nAnswer ({args.model}, {reply.latency_ms:.0f} ms):\n  {reply.answer}")


if __name__ == "__main__":
    main()
