"""Quickstart: Atomic facts with zero-old-text edits, exact GDPR unlearning, and batched QPS."""
from __future__ import annotations

import argparse

from simeron_recall import RecallMemory


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="SimeronAI/Marlin-4B")
    parser.add_argument("--embedder", type=str, default="Qwen/Qwen3-Embedding-0.6B")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args(argv)

    mem = RecallMemory.from_pretrained(
        args.model,
        mode="facts",
        embedder_id=args.embedder,
        device=args.device,
    )
    facts = [
        ("What is the internal release codename for Simeron v4?", "Athena-1Bit"),
        ("What is the maximum quarterly API credit cap in Policy 2026?", "50,000 USD"),
        ("Who leads the Simeron Memory Research group?", "Costas Sarantinos"),
        ("What is the capital of Mars Colony Alpha?", "Olympus Prime"),
        ("Which port serves the internal Simeron API?", "9090"),
        ("Which standard specifies AES-GCM authenticated encryption?", "NIST SP 800-38D"),
        ("Which RFC defines the Zstandard compression format?", "RFC 8878"),
        ("Which regulation established the EU AI Act?", "Regulation 2024/1689"),
        ("What is the default RaBitQ precision for documents?", "4-bit"),
        ("Which city hosts the Simeron headquarters?", "Athens"),
        ("What file extension does Simeron Recall use?", ".srm"),
        ("What quantization width stores Simeron Recall bank weights?", "1-bit"),
    ]
    ids = mem.add(facts)
    print(f"Stored {len(ids)} facts in {mem.memory_footprint_mb():.2f} MiB (zero external text DB)")

    r1 = mem.ask("What is the internal release codename for Simeron v4?")
    print(f"Before update -> {r1.answer!r} (used_memory={r1.used_memory}, {r1.latency_ms} ms)")

    # Zero-old-text atomic overwrite in place
    mem.update(ids[0], "Hermes-DualPlane")
    r2 = mem.ask("What is the internal release codename for Simeron v4?")
    print(f"After update  -> {r2.answer!r} ({r2.latency_ms} ms)")

    # High-throughput batched query
    batch_res = mem.ask_batch([
        "What is the capital of Mars Colony Alpha?",
        "Which city hosts the Simeron headquarters?",
    ])
    print("Batch answers ->", [r.answer for r in batch_res])

    # Complete zero-old-text GDPR erasure (zstd vault + RaBitQ + tombstone)
    mem.delete(ids[0])
    r3 = mem.ask("What is the internal release codename for Simeron v4?")
    print(f"After erasure -> {r3.answer!r} (used_memory={r3.used_memory})")


if __name__ == "__main__":
    main()
