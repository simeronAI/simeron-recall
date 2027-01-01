#!/usr/bin/env python3
"""
Reproducible Industry RAG Showdown Benchmark for `simeron-recall` (v1.0.0).

Compares Simeron Recall (Dual-Plane RaBitQ + Keyed LexBloom + Zstd Vault / 1-Bit Bank) head-to-head
against standard production RAG architectures on the exact same frozen LLM, prompt,
candidate pool (`rerank_candidates=20`), and generation stop conditions:
  1. Simeron Recall (Zstd Vault or 1-bit Packed Bank + 4-bit RaBitQ + ZeroPlaintextLexBloom + optional Self-Rerank)
  2. BM25 Sparse RAG (Okapi BM25)
  3. Dense RAG (FP32 BGE-large / Qwen3-Embedding-0.6B)
  4. Hybrid RAG (BM25 + Dense RRF)
  5. Hybrid + Cross-Encoder Reranker (BAAI/bge-reranker-v2-m3, optional via --with-reranker)

Usage:
    python benchmarks/benchmark_industry_rags.py --model SimeronAI/Marlin-4B --n-docs 200 --self-rerank --with-reranker
"""
from __future__ import annotations

import argparse
import math
import re
import time
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from simeron_recall import RecallMemory
from simeron_recall.memory import _get_eos_ids


class SimpleBM25:
    """Lightweight BM25 lexical index for reproducible local benchmarking."""

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.N = len(docs)
        self.toks = [re.findall(r"[a-z0-9]+(?:[-/.][a-z0-9]+)*", d.lower()) for d in docs]
        self.lens = np.array([len(t) for t in self.toks], dtype=np.float32)
        self.avgdl = float(self.lens.mean()) if self.N else 1.0
        self.df: Counter[str] = Counter()
        self.tfs: list[Counter[str]] = []
        for t in self.toks:
            c = Counter(t)
            self.tfs.append(c)
            for w in c:
                self.df[w] += 1

    def search(self, query: str, topk: int = 20) -> list[int]:
        if self.N == 0 or topk <= 0:
            return []
        q_toks = re.findall(r"[a-z0-9]+(?:[-/.][a-z0-9]+)*", query.lower())
        scores = np.zeros(self.N, dtype=np.float32)
        for w in q_toks:
            df = self.df.get(w, 0)
            if df == 0:
                continue
            idf = math.log(1.0 + (self.N - df + 0.5) / (df + 0.5))
            for i, c in enumerate(self.tfs):
                tf = c.get(w, 0)
                if tf > 0:
                    denom = tf + self.k1 * (1.0 - self.b + self.b * (self.lens[i] / max(self.avgdl, 1e-6)))
                    scores[i] += idf * (tf * (self.k1 + 1.0)) / denom
        return np.argsort(-scores)[: min(topk, self.N)].tolist()


def build_synthetic_legal_benchmark(n_docs: int = 200) -> tuple[list[str], list[tuple[str, str]]]:
    """Deterministic legal-statute benchmark with buried alphanumeric codes."""
    if n_docs < 1:
        raise ValueError(f"n_docs must be >= 1, got {n_docs}")
    docs: list[str] = []
    qa: list[tuple[str, str]] = []
    for i in range(n_docs):
        code = f"Law-{5100 + i}/2024 Art. {(i % 45) + 1}"
        val = f"{15000 + i * 250:,} EUR"
        docs.append(
            f"Regulatory Compliance Filing {i + 1}. Standard administrative provisions apply to "
            f"registered entities across the European Single Market. Specifically under {code}, "
            f"the binding annual reporting threshold is fixed at {val} for active filers."
        )
        if i < min(20, n_docs):
            qa.append((f"Under {code}, what is the binding annual reporting threshold?", val))
    return docs, qa


def rrf_fuse(rank_a: list[int], rank_b: list[int], topk: int = 20) -> list[int]:
    scores: dict[int, float] = {}
    for r, idx in enumerate(rank_a):
        scores[idx] = scores.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
    for r, idx in enumerate(rank_b):
        scores[idx] = scores.get(idx, 0.0) + 1.0 / (60.0 + r + 1)
    return [k for k, _ in sorted(scores.items(), key=lambda kv: -kv[1])[:topk]]


def main(argv: list[str] | None = None) -> dict[str, dict[str, float]]:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="SimeronAI/Marlin-4B")
    parser.add_argument("--embedder", type=str, default="BAAI/bge-large-en-v1.5")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--n-docs", type=int, default=200)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--self-rerank", action="store_true", help="Enable Simeron Native LLM Self-Reranking")
    parser.add_argument("--rerank-mode", type=str, default="pointwise", choices=["pointwise", "listwise"])
    parser.add_argument("--with-reranker", action="store_true", help="Also benchmark BAAI/bge-reranker-v2-m3")
    args = parser.parse_args(argv)

    docs, qa = build_synthetic_legal_benchmark(args.n_docs)
    cand_k = min(20, len(docs))
    top_k = min(3, len(docs))
    print(f"Benchmarking {len(docs)} documents ({len(qa)} exact-code queries) on {args.model}...")

    # Load frozen model ONCE, then time pure ingest cleanly
    mem = RecallMemory.from_pretrained(
        args.model,
        mode="documents",
        embedder_id=args.embedder,
        device=args.device,
    )
    t0 = time.perf_counter()
    mem.add(docs)
    t_write = time.perf_counter() - t0

    sim_hits = 0
    sim_lat_ms: list[float] = []
    for q, gold in qa:
        resp = mem.ask(
            q,
            top_k=top_k,
            max_new_tokens=args.max_new_tokens,
            self_rerank=args.self_rerank,
            rerank_candidates=cand_k,
            rerank_mode=args.rerank_mode,
        )
        sim_lat_ms.append(resp.latency_ms)
        if gold.lower() in resp.answer.lower():
            sim_hits += 1

    sim_em = sim_hits / len(qa) * 100.0
    sim_ms = float(np.mean(sim_lat_ms))
    sim_mib = mem.memory_footprint_mb()
    print(
        f"[Simeron Recall  ] EM={sim_em:5.1f}% | lat={sim_ms:6.1f} ms | "
        f"disk={sim_mib:.2f} MiB (zero text DB) | ingest={t_write:.2f}s"
    )

    # 2. BM25, Dense RAG, Hybrid RAG, and optional Cross-Encoder Reranker (identical prompt & stop conditions!)
    bm25 = SimpleBM25(docs)
    doc_embs = mem.embedder(docs).cpu()
    doc_embs_n = F.normalize(doc_embs.float(), dim=-1)
    raw_text_mib = sum(len(d.encode("utf-8")) for d in docs) / 1048576.0
    dense_vec_mib = (doc_embs_n.numel() * 4) / 1048576.0

    rerank_tok, rerank_mod = None, None
    if args.with_reranker:
        rerank_tok = AutoTokenizer.from_pretrained("BAAI/bge-reranker-v2-m3")
        try:
            rerank_mod = AutoModelForSequenceClassification.from_pretrained(
                "BAAI/bge-reranker-v2-m3", dtype=mem.serve_dtype
            ).to(mem.dev).eval()
        except TypeError:
            rerank_mod = AutoModelForSequenceClassification.from_pretrained(
                "BAAI/bge-reranker-v2-m3", torch_dtype=mem.serve_dtype
            ).to(mem.dev).eval()

    eos_ids = sorted(_get_eos_ids(mem.tok))
    pad_id = mem.tok.pad_token_id if mem.tok.pad_token_id is not None else (eos_ids[0] if eos_ids else None)

    def _answer_rag(retrieved_ids: list[int], question: str) -> str:
        ctx = "\n".join(f"[{j + 1}] {docs[i]}" for j, i in enumerate(retrieved_ids))
        prompt = mem._format_chat(
            "Answer concisely using ONLY the retrieved reference passages.",
            f"Reference passages:\n{ctx}\n\nQuestion: {question.strip()}\nShort answer:",
        )
        enc = mem.tok(prompt, return_tensors="pt").to(mem.dev)
        if hasattr(mem.model, "model") and hasattr(mem.model.model, "rope_deltas"):
            try:
                mem.model.model.rope_deltas = None
            except Exception:
                pass
        elif hasattr(mem.model, "rope_deltas"):
            try:
                mem.model.rope_deltas = None
            except Exception:
                pass
        gen_kw: dict[str, object] = {
            "max_new_tokens": args.max_new_tokens,
            "do_sample": False,
        }
        if eos_ids:
            gen_kw["eos_token_id"] = eos_ids
        if pad_id is not None:
            gen_kw["pad_token_id"] = pad_id
        with torch.no_grad():
            out = mem.model.generate(**enc, **gen_kw)
        prompt_len = int(enc["input_ids"].shape[1])
        return mem.tok.decode(out[0, prompt_len:], skip_special_tokens=True).strip()

    counts: dict[str, int] = {"BM25": 0, "Dense": 0, "Hybrid_RRF": 0}
    lats: dict[str, list[float]] = {"BM25": [], "Dense": [], "Hybrid_RRF": []}
    disks: dict[str, float] = {
        "BM25": raw_text_mib,
        "Dense": raw_text_mib + dense_vec_mib,
        "Hybrid_RRF": raw_text_mib + dense_vec_mib,
    }
    if rerank_mod is not None:
        counts["Hybrid_Reranker"] = 0
        lats["Hybrid_Reranker"] = []
        disks["Hybrid_Reranker"] = raw_text_mib + dense_vec_mib

    for q, gold in qa:
        t0 = time.perf_counter()
        bm_top = bm25.search(q, topk=cand_k)
        ans_bm = _answer_rag(bm_top[:top_k], q)
        lats["BM25"].append((time.perf_counter() - t0) * 1000.0)
        if gold.lower() in ans_bm.lower():
            counts["BM25"] += 1

        t0 = time.perf_counter()
        q_emb = F.normalize(mem._encode_queries([q]).cpu().float(), dim=-1)
        dense_top = torch.topk((doc_embs_n @ q_emb.T).squeeze(-1), k=cand_k).indices.tolist()
        ans_dn = _answer_rag(dense_top[:top_k], q)
        lats["Dense"].append((time.perf_counter() - t0) * 1000.0)
        if gold.lower() in ans_dn.lower():
            counts["Dense"] += 1

        t0 = time.perf_counter()
        hyb_top = rrf_fuse(dense_top, bm_top, topk=cand_k)
        ans_hyb = _answer_rag(hyb_top[:top_k], q)
        lats["Hybrid_RRF"].append((time.perf_counter() - t0) * 1000.0)
        if gold.lower() in ans_hyb.lower():
            counts["Hybrid_RRF"] += 1

        if rerank_mod is not None and rerank_tok is not None:
            t0 = time.perf_counter()
            enc = rerank_tok(
                [q] * len(hyb_top),
                [docs[i] for i in hyb_top],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(mem.dev)
            with torch.no_grad():
                sc = rerank_mod(**enc).logits.reshape(-1).float().cpu().numpy()
            rr_top = [hyb_top[int(j)] for j in np.argsort(-sc)[:top_k]]
            ans_rr = _answer_rag(rr_top, q)
            lats["Hybrid_Reranker"].append((time.perf_counter() - t0) * 1000.0)
            if gold.lower() in ans_rr.lower():
                counts["Hybrid_Reranker"] += 1

    summary: dict[str, dict[str, float]] = {
        "Simeron_Recall": {"em": sim_em, "latency_ms": sim_ms, "disk_mib": sim_mib},
    }
    for name, c in counts.items():
        em_pct = c / len(qa) * 100.0
        lat_ms = float(np.mean(lats[name]))
        summary[name] = {"em": em_pct, "latency_ms": lat_ms, "disk_mib": disks[name]}
        print(
            f"[{name:16s}] EM={em_pct:5.1f}% | lat={lat_ms:6.1f} ms | "
            f"plaintext+vec={disks[name]:.2f} MiB"
        )
    return summary


if __name__ == "__main__":
    main()
