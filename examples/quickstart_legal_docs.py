"""Quickstart: Enterprise legal documents with exact codes, metadata filtering, zero-old-text edits & AES-256-GCM .srm v2."""
from __future__ import annotations

import argparse
import pathlib

from simeron_recall import RecallMemory


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="SimeronAI/Marlin-4B")
    parser.add_argument("--embedder", type=str, default="Qwen/Qwen3-Embedding-0.6B")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--out", type=str, default="legal_memory_encrypted.srm")
    args = parser.parse_args(argv)

    mem = RecallMemory.from_pretrained(
        args.model,
        mode="documents",
        embedder_id=args.embedder,
        device=args.device,
    )
    docs = [
        (
            "Regulatory Filing Record (Compliance Standard). Specifically under Directive-2024/14 Art. 14, "
            "the binding compliance reporting threshold is fixed at 25,000 EUR."
        ),
        (
            "Regulatory Filing Record (Policy Bulletin). Specifically under Policy-2018/07 Art. 7, "
            "the quarterly advance reserve retention rate is fixed at 55%."
        ),
        (
            "Regulatory Filing Record (EU Directive). Specifically under Directive-EU-2025/412 Art. 7, "
            "the cross-border reverse-charge reporting limit is fixed at 18,500 EUR."
        ),
        (
            "Regulatory Filing Record (Audit Standard). Specifically under Standard-2024/22 Art. 22, "
            "the annual software depreciation rate for independent practitioners is fixed at 25%."
        ),
    ]
    meta = [{"year": 2024}, {"year": 2018}, {"year": 2025}, {"year": 2024}]
    ids = mem.add(docs, metadata=meta)

    q = "Under Directive-2024/14 Art. 14, what is the binding reporting threshold?"
    print("Initial 2024:", mem.ask(q, top_k=2, self_rerank=True, rerank_mode="listwise", rerank_candidates=4).answer)

    # Zero-old-text atomic overwrite + metadata update
    new_law = (
        "Amended Regulatory Record (2026 Revision). Specifically under Directive-2024/14 Art. 14, "
        "the binding compliance reporting threshold is now 35,000 EUR."
    )
    mem.update(ids[0], new_law, metadata={"year": 2026})
    print("Amended 2026 (where year >= 2025):", mem.ask(q, top_k=2, where={"year": {">=": 2025}}).answer)

    # Save encrypted safe `.srm` v2 (`safetensors` + `AES-256-GCM`) and verify round-trip reload!
    out_path = pathlib.Path(args.out)
    pw = "demo-passphrase-change-me"
    mem.save(out_path, passphrase=pw)
    print(f"Saved encrypted .srm v2 checkpoint ({out_path.stat().st_size / 1048576:.2f} MiB)")

    reloaded = RecallMemory.load(
        out_path,
        model=mem.model,
        tokenizer=mem.tok,
        embedder=mem.embedder,
        device=str(mem.dev),
        passphrase=pw,
    )
    print("Reloaded encrypted checkpoint:", reloaded.ask(q, top_k=2, where={"year": {">=": 2025}}).answer)


if __name__ == "__main__":
    main()
