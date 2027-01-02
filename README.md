<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/banner_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/banner_light.svg">
  <img alt="Simeron Recall" src="assets/banner_light.svg" width="100%">
</picture>

<p align="center">
  <a href="#install">Install</a> |
  <a href="#quickstart">Quickstart</a> |
  <a href="#benchmarks">Benchmarks</a> |
  <a href="#security">Security</a> |
  <a href="https://pypi.org/project/simeron-recall/">PyPI</a> |
  <a href="https://colab.research.google.com/github/simeronAI/simeron-recall/blob/main/examples/simeron_recall_colab.ipynb">Colab</a> |
  <a href="https://huggingface.co/SimeronAI/simeron-recall">Hugging Face</a> |
  <a href="https://huggingface.co/spaces/SimeronAI/simeron-recall-demo">Demo</a> |
  <a href="https://arxiv.org/abs/2612.48768">Paper</a>
  <br>
  <b>Version</b>: 1.2.0 | <b>License</b>: Apache-2.0 | <b>Python</b>: &gt;=3.10
</p>

**Simeron Recall stores an AI app's searchable memory in one encrypted file and recalls it with SOTA accuracy.**

Instead of running a vector database server or keeping gigabytes of unencrypted folders on disk, you get one portable file per user or project that works with Ollama, `llama.cpp`, OpenAI, or local Hugging Face models. It searches by meaning and exact keywords together, filters by metadata, keeps the compressed text inside, and encrypts everything with AES-256.

On BEIR Quora, the whole encrypted index is 8x to 46x smaller than Zvec, LanceDB, Qdrant Edge, and DuckDB, full hybrid search with decryption runs around 2 ms on CPU (6x to 736x faster than LanceDB Hybrid, DuckDB Hybrid, and `sqlite-vec`), and indexing builds faster than every tested embedded database across all four BEIR datasets. Across those four BEIR benchmarks it beats Exact FP32 search and every tested embedded database, and at one million tokens it keeps 100% Rank #1 accuracy on exact IDs where vector-only engines drop to 0%.

## Install

```bash
pip install simeron-recall
```

Pre-built wheels include the multi-threaded C engine for Linux, macOS, and Windows (with automatic source build or NumPy fallback on other platforms).

<details>
<summary>Full bundle and optional extras</summary>

```bash
# Full bundle (adds FAISS, sentence-transformers, accelerate, sentencepiece, and Linux CUDA Triton)
pip install "simeron-recall[all]"

# Optional extras
pip install "simeron-recall[faiss]"           # faiss-cpu>=1.8.0
pip install "simeron-recall[triton]"          # triton>=2.2.0 (Linux x86_64 CUDA)
pip install "simeron-recall[qwen35]"          # transformers>=5.2.0, torch>=2.4.0, accelerate>=1.1.0
pip install "simeron-recall[embeddinggemma]"  # sentence-transformers>=3.0.0
pip install "simeron-recall[dev]"             # pytest>=8.0.0
```

</details>

## Quickstart

Use `RecallStore` with Ollama, OpenAI, `llama.cpp`, or search-only apps. Use `RecallMemory` when you run a local PyTorch Hugging Face model and want built-in reranking.

### Python

```bash
export SIMERON_SECRET_KEY="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
export SIMERON_PASSPHRASE="replace-with-your-passphrase"
```

```python
import os
from simeron_recall import RecallStore

vault_key = os.environ["SIMERON_SECRET_KEY"]
passphrase = os.environ["SIMERON_PASSPHRASE"]

store = RecallStore(embedder_id="Qwen/Qwen3-Embedding-0.6B", secret_key=vault_key)
store.add_documents(
    [
        "Under Directive-2024/14 Art. 14, the reporting threshold is 25,000 EUR.",
        "Under Policy-2018/07 Art. 7, quarterly reserve retention is 55%.",
    ],
    metadata=[{"tenant": "acme", "year": 2024}, {"tenant": "acme", "year": 2018}],
)
store.save("acme_memory.srm", passphrase=passphrase)

# Reload and search offline
loaded = RecallStore.load("acme_memory.srm", secret_key=vault_key, passphrase=passphrase)
hits = loaded.search("What is the reporting threshold?", where={"tenant": "acme", "year": {">=": 2024}})
print(hits[0].text)

# Append new documents incrementally without rewriting the whole file (~0.7 ms encrypted WAL commit)
with RecallStore.open("acme_memory.srm", secret_key=vault_key, passphrase=passphrase) as live:
    live.add_documents(["Under Addendum-2025/02, the audit deadline moved to May 15."], metadata=[{"tenant": "acme", "year": 2025}])
    live.commit()
```

To answer questions with a local Ollama model, pull it once and call `ask()`:

```bash
ollama pull hf.co/SimeronAI/Marlin-4B
```

```python
ans = loaded.ask("What is the reporting threshold?", llm="ollama:hf.co/SimeronAI/Marlin-4B")
print(ans.answer)
```

### CLI

```bash
simeron-recall index ./docs/ -o vault.srm --embedder Qwen/Qwen3-Embedding-0.6B
simeron-recall search vault.srm "What is the reporting threshold?"
simeron-recall ask vault.srm "Summarize Article 14." --llm ollama:hf.co/SimeronAI/Marlin-4B
```

<details>
<summary>Local Hugging Face model with built-in reranking (Marlin-4B)</summary>

```python
from huggingface_hub import hf_hub_download
from simeron_recall import RecallMemory

srm_path = hf_hub_download(repo_id="SimeronAI/simeron-recall", filename="wiki_50k_zstd.srm")
mem = RecallMemory.load_pretrained(srm_path, "SimeronAI/Marlin-4B")

reply = mem.ask(
    "Who won Super Bowl 50?",
    top_k=5,
    self_rerank=True,
    rerank_mode="listwise",
    rerank_candidates=16,
)
print(reply.answer)
```

</details>

## Benchmarks

All 2026 embedded-database benchmarks ran on an AMD EPYC AVX-512 CPU (`Qwen/Qwen3-Embedding-0.6B`, `B=1` single-query median excluding query embedding, `num_threads=8` default for Simeron, with `1T` numbers in the deep dive below). Sample `.srm` files are hosted on [Hugging Face](https://huggingface.co/SimeronAI/simeron-recall).

### CPU speed

![CPU Speed: Query, 4-BEIR Bulk Build, and Live Single-Doc Encrypted Insert](assets/chart_speed.png)

Simeron runs vector search, exact keyword search, and AES-256 decryption in one pass on BEIR Quora, and builds all four BEIR datasets (757K documents) in 11.3 to 12.0 seconds in multi-threaded C99. Appending a single document to the 268 MiB encrypted Quora file with `commit()` takes 0.68 ms (`fsync=True`, 0.72 ms with passphrase) and adds 0.8 KiB on disk, compared to 1.42 ms for unencrypted DuckDB `INSERT` and 4.97 ms for LanceDB `add()` at 20K rows.

| Embedded Database | Search | Single File | Encrypted | 4-BEIR NDCG@10 | Quora 523K Speed | 4-BEIR Build | Quora Disk | 1M NIAH Exact-ID |
|---|---|:---:|:---:|---:|---:|---:|---:|---:|
| **Simeron 4-bit (default)** | Hybrid | Yes | **Yes (0/20)** | **72.58** | 2.09 ms | 12.0 s | 268 MiB | **100%** |
| **Simeron 1-bit** | Hybrid | Yes | **Yes (0/20)** | 71.74 | 2.27 ms | **11.3 s** | **93 MiB** | **100%** |
| Zvec INT8 | Vector-only | No (14 files) | No (20/20) | 72.05 | 0.68 ms | 74.0 s | 2.66 GiB | 0% |
| Zvec INT4 | Vector-only | No (14 files) | No (20/20) | 71.65 | **0.64 ms** | 74.3 s | 2.39 GiB | 0% |
| Zvec FP32 | Vector-only | No (13 files) | No (20/20) | 72.04 | 1.74 ms | 77.9 s | 2.13 GiB | 0% |
| Qdrant Edge | Vector-only | No | No (18/20) | 72.01 | 69.97 ms | 43.6 s | 2.21 GiB | 0% |
| DuckDB VSS + FTS | Hybrid | Yes | No (1/20) | 71.73 | 72.82 ms | 65.4 s | 4.12 GiB | 0% |
| LanceDB Dense | Vector-only | No | No | 71.61 | 5.16 ms | 38.2 s | 2.62 GiB | 0% |
| `sqlite-vec` f32 + FTS5 | Hybrid | Yes | No (20/20) | 70.81 | 1,540 ms | 326 s | 2.07 GiB | 10% |
| LanceDB Hybrid | Hybrid | No | No | 69.19 | 12.75 ms | 38.2 s | 2.62 GiB | 0% |
| `sqlite-vec` bit + FTS5 | Hybrid | Yes | No (20/20) | 68.01 | 92.77 ms | 17.1 s | 137 MiB | 0% |

The Encrypted column counts how many of 20 test strings appear as readable text on disk (`0/20` means zero leaks). Enabling whole-file AES-256-GCM encryption (`passphrase=...`) adds no query latency (1.97 ms on Quora 523K) and under `0.02 MiB` on disk.

<details>
<summary>Pure vector-only speed (BEIR Quora 523K, no keyword search or encryption)</summary>

| System | Mode | CPU Speed (QPS) | Median Latency | Disk Size | Plaintext Leaks |
|---|---|---:|---:|---:|:---:|
| Zvec INT4 | Vector-only | **1,570 QPS** | **0.64 ms** | 2.39 GiB | 20/20 |
| Zvec INT8 | Vector-only | 1,466 QPS | 0.68 ms | 2.66 GiB | 20/20 |
| Zvec FP32 | Vector-only | 574 QPS | 1.74 ms | 2.13 GiB | 20/20 |
| **Simeron 4-bit** | Full hybrid + AES-256 | 478 QPS | 2.09 ms | 268 MiB | **0/20** |
| **Simeron 1-bit** | Full hybrid + AES-256 | 440 QPS | 2.27 ms | **93 MiB** | **0/20** |
| DuckDB VSS | Vector-only | 198 QPS | 5.05 ms | 4.11 GiB | 1/20 |
| LanceDB Dense | Vector-only | 194 QPS | 5.16 ms | 2.62 GiB | unencrypted |
| Qdrant Edge | Vector-only | 14 QPS | 69.97 ms | 2.21 GiB | 18/20 |

</details>

### Storage

![Storage Footprint on BEIR Quora and Cohere-1M](assets/chart_storage.png)

Measured on BEIR Quora and Cohere-1M. The vector-only libraries below do not store document text, keyword indexes, or encryption:

| Vector Index Library (No Text / No Encryption) | Quora 523K Scan | Quora Disk (+Zstd Text) | Cohere-1M Index | Cohere-1M Build+Save | Cohere-1M Speed | Cohere-1M R@10 |
|---|---:|---:|---:|---:|---:|---:|
| Simeron 1-bit IVF (Quora hybrid / C1M vector) | 2.27 ms | **93 MiB** | **99 MiB** | **5.5 s** | 2.08 ms | 80.7% |
| Simeron 4-bit IVF (Quora hybrid / C1M vector) | 2.09 ms | 268 MiB | 351 MiB | 6.2 s | 3.06 ms | **96.3%** |
| FAISS IVF-RaBitQ 4b (scan only) | 2.05 ms | 291 MiB | 398 MiB | 47.0 s | 3.79 ms | 96.2% |
| FAISS HNSW-RaBitQ 4b (scan only) | 0.33 ms | 421 MiB | 647 MiB | 61.2 s | 0.50 ms | 92.6% |
| FAISS HNSW FP32 (scan only) | 0.34 ms | 2.14 GiB | 3.11 GiB | 50.2 s | 0.47 ms | 95.7% |
| USearch i8 (scan only) | 0.37 ms | 601 MiB | 874 MiB | 19.2 s | 0.49 ms | 85.4% |
| USearch b1 (scan only) | **0.16 ms** | 154 MiB | 233 MiB | 16.5 s | **0.22 ms** | 55.7% |

### Accuracy

![Retrieval Accuracy Across 4 BEIR Corpora](assets/chart_accuracy.png)

Measured with `Qwen/Qwen3-Embedding-0.6B` across SciFact, FiQA, TREC-COVID, and BEIR Quora with no reranker:

| System | 4-BEIR Mean | SciFact (5.2K) | FiQA (57.6K) | TREC-COVID (171.3K) | BEIR Quora (523K) |
|---|---:|---:|---:|---:|---:|
| **Simeron 4-bit (default)** | **72.58** | 71.91 | 46.26 | **88.37** | **83.78** |
| FAISS HNSW-RaBitQ 4b | 72.16 | 70.42 | 46.70 | 88.16 | 83.36 |
| Zvec INT8 | 72.05 | 70.03 | 46.75 | 88.09 | 83.33 |
| Exact FP32 Oracle | 72.01 | 69.90 | **46.76** | 87.96 | 83.43 |
| Qdrant Edge | 72.01 | 69.90 | **46.76** | 87.96 | 83.40 |
| **Simeron 1-bit** | 71.74 | 70.96 | 45.36 | 86.92 | 83.72 |
| DuckDB VSS + FTS | 71.73 | 73.32 | 43.19 | 87.70 | 82.72 |
| `sqlite-vec` f32 + FTS5 | 70.81 | 71.81 | 43.19 | 86.31 | 81.93 |
| LanceDB Hybrid | 69.19 | **73.33** | 41.05 | 79.74 | 82.64 |

### Long-context recall

![1M-Token Needle-in-a-Haystack](assets/chart_niah.png)

Each one-million-token test hides 10 exact IDs and 10 semantic facts inside the text. Simeron answers in about 2 ms from a few-megabyte file, while LanceDB Hybrid reaches 90% Top-5 accuracy at 10% Rank #1.

<details>
<summary>Deep dive: single-thread vs. 8-thread speed, encryption overhead, LoCoMo chat memory, multi-embedder BEIR, Wiki 50K QA, and internals</summary>

#### Multi-threaded (8T default) vs. single-threaded (1T) CPU speed (AMD EPYC AVX-512)

| Dataset | Simeron 1-bit (1T) | Simeron 1-bit (8T) | Simeron 4-bit (1T) | Simeron 4-bit (8T) |
|---|---:|---:|---:|---:|
| SciFact (5.2K) | 2.96 ms | **2.11 ms** | 1.65 ms | **1.58 ms** |
| FiQA (57.6K) | 3.86 ms | **2.78 ms** | 2.49 ms | **2.42 ms** |
| TREC-COVID (171.3K) | **5.70 ms** | 5.73 ms | 4.35 ms | **4.34 ms** |
| BEIR Quora (523K) | 3.82 ms | **2.27 ms** | 2.63 ms | **2.09 ms** |
| Cohere-1M IVF (`np=82` / `np=160`) | 2.26 ms | **1.80 ms** | 4.89 ms | **3.06 ms** |

#### Index build time and incremental encrypted writes (AMD EPYC AVX-512)

| Dataset | Simeron 1-bit | Simeron 4-bit | `sqlite-vec` bit+FTS | LanceDB Hybrid | Qdrant Edge | DuckDB Hybrid | Zvec INT8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SciFact (5.2K) | 0.51 s | 0.29 s | **0.25 s** | 0.94 s | 0.35 s | 2.51 s | 0.51 s |
| FiQA (57.6K) | **1.01 s** | 1.03 s | 2.15 s | 5.34 s | 3.56 s | 8.83 s | 5.38 s |
| TREC-COVID (171.3K) | **4.41 s** | 4.67 s | 9.30 s | 12.11 s | 10.93 s | 23.76 s | 20.63 s |
| BEIR Quora (523K) | **5.38 s** | 5.98 s | 5.40 s | 19.77 s | 28.76 s | 30.35 s | 47.49 s |
| **4-BEIR Total (757K)** | **11.30 s** | 11.97 s | 17.09 s | 38.16 s | 43.61 s | 65.45 s | 74.01 s |
| Cohere-1M (1M vectors, vector-only)* | 5.45 s | 6.24 s | **4.72 s** (brute force) | 33.06 s | 39.84 s | 67.81 s | 74.82 s |

*Cohere-1M rows measure vector-only index build + disk save (`sqlite-vec bit`, LanceDB ANN, DuckDB VSS, Simeron `ConformalRaBitQ`), with no text or FTS plane.

Single-document encrypted append (`RecallStore.open()` + `commit()`) on the 268 MiB Quora 523K vault: **0.68 to 0.74 ms** (`fsync=True`, `0.58 to 0.67 ms` `fsync=False`, `0.75 KiB` appended, `0/20` leaks) and **0.72 to 0.80 ms** with full passphrase encryption (`fsync=True`, `0.78 KiB` appended, `0/20` leaks), compared to 0.26 ms for unencrypted `sqlite-vec` bit+FTS5 (`FULL`), 1.20 to 1.42 ms for DuckDB `INSERT` (20K rows, unencrypted), 4.86 to 4.97 ms for LanceDB `add()` (20K rows, unencrypted), and 379 to 385 ms for synchronous v1.2 compaction (down from 611 to 682 ms in v1.1).

In v1.2.0, `compact_background()` runs compaction on a background worker with **0.64 ms** submit time while serving 193 concurrent hybrid searches at **2.20 ms** median (`3.15 ms` p95, `0/20` leaks). Parallel multi-frame Zstd, parallel Merkle MAC (`v4`), overlapped Haar rotation, and coalesced WAL replay cut Quora 523K cold-start ready time (`open + first query`) to **362 ms** (1-bit), **493 ms** (4-bit, `363 ms` reloading with 40 pending WAL frames), and **732 ms** (passphrase), ahead of Qdrant Edge (1,231 ms) and DuckDB Hybrid (2,719 ms) while unencrypted memory-mapped engines open faster (30 to 37 ms Zvec, 61 ms LanceDB, 104 ms `sqlite-vec`). Isolated CPU index RAM delta is **273 MiB** (1-bit) and **466 MiB** (4-bit) vs. 681 MiB Zvec INT8, 877 MiB LanceDB, 4.1 GiB Qdrant Edge, and 4.9 GiB DuckDB (2.7 MiB disk-scanning `sqlite-vec`), and 1% metadata pre-filtering (`5,229 / 523K` docs) leads all hybrid engines at **4.03 ms** and **98.54 NDCG@10** (100% purity) vs. 14.32 ms LanceDB Hybrid, 17.85 ms `sqlite-vec`, and 106.16 ms DuckDB Hybrid (dense-only unencrypted Zvec and Qdrant Edge run in 1.34 to 1.68 ms).

#### Encryption overhead on BEIR datasets (SciFact, FiQA, TREC-COVID)

| Configuration | 3-BEIR Mean | Query Speed (SciFact / FiQA / TREC) | Disk (SciFact / FiQA / TREC) | Plaintext Leaks |
|---|---:|---:|---:|:---:|
| Simeron 4-bit (`secret_key`) | **68.85** | 1.58 / 2.42 / 4.34 ms | 6.52 / 50.30 / 171.32 MiB | **0/20** |
| Simeron 4-bit (`secret_key` + `passphrase`, full file) | **68.85** | 1.76 / 2.19 / 4.36 ms | 6.52 / 50.32 / 171.33 MiB | **0/20** |
| Simeron 4-bit (Bloom keyword mode, `lexical_mode="bloom"`) | 68.54 | 1.93 / 1.91 / **2.04 ms** | 5.69 / 49.81 / 166.27 MiB | **0/20** |

#### LoCoMo agent memory (10 conversations, 1,535 standard QAs; v1.0.0 std cats 1 to 4, v1.1.0 all-cats 46.96 at 1.49 ms)

| System | NDCG@10 | Recall@5 | Recall@10 | Speed | Total Disk (10 Convs) | Encrypted |
|---|---:|---:|---:|---:|---:|:---:|
| LanceDB Hybrid (Flat) | **53.70** | **60.26%** | **70.68%** | 8.83 ms | 24.29 MiB | No |
| **Simeron 4-bit** | 49.65 | 56.78% | 65.27% | 1.18 ms | 3.58 MiB | **Yes (0/20)** |
| **Simeron 1-bit** | 49.62 | 56.07% | 64.92% | 2.55 ms | **1.60 MiB** | **Yes (0/20)** |
| `sqlite-vec` f32 + FTS5 | 49.54 | 55.46% | 64.91% | 3.16 ms | 42.58 MiB | No (20/20) |
| DuckDB VSS + FTS | 49.10 | 55.38% | 64.49% | 25.68 ms | 64.87 MiB | No (20/20) |
| Zvec INT8 | 47.17 | 53.84% | 63.13% | **0.34 ms** | 78.52 MiB | No (20/20) |
| Memvid v2 (`.mv2` hybrid) | 27.06 | 31.06% | 35.45% | 0.95 ms | 54.32 MiB | No (20/20) |

On SciFact (5.2K docs), Memvid v2 timed out past 180 s during indexing, and LEANN reached 70.04 NDCG@10 in 22.63 MiB with 20/20 plaintext leaks on disk (31.1 s/query on GPU, CPU timed out past 120 s).

#### Multi-embedder 6-BEIR portability (3,727 queries, optional `lexical_mode="bloom"`, no reranker)

| Embedder | Simeron 4-bit | Simeron 1-bit | Full FP32 | SQLite + Binary | Pure BM25 |
|---|---:|---:|---:|---:|---:|
| `Qwen/Qwen3-Embedding-0.6B` (2025) | **55.12** | 54.16 | 55.07 | 51.74 | 40.42 |
| `voyageai/voyage-4-nano` (2026) | **53.49** | 51.63 | 53.09 | 49.93 | 40.34 |
| `BAAI/bge-large-en-v1.5` (2023) | **53.28** | 50.12 | 53.20 | 49.38 | 40.46 |
| `google/embeddinggemma-2` (2026) | **50.02** | 46.92 | 49.43 | 47.54 | 40.27 |

#### Wikipedia 50K QA (`N=1,000`, `Qwen/Qwen3-Embedding-0.6B` + frozen `Qwen/Qwen3.5-4B`, `lexical_mode="bloom"`)

| System | Disk | EM | F1 | R@5 |
|---|---:|---:|---:|---:|
| FP32 Dense | 224.7 MiB | 84.5% | 83.0 | 92.7% |
| SQLite + Binary | 73.1 MiB | 85.0% | 83.2 | 93.2% |
| Simeron 1-bit (no rerank) | **24.6 MiB** | 86.0% | 84.5 | 94.3% |
| Simeron 4-bit (no rerank) | 42.9 MiB | 86.2% | 84.4 | 94.8% |
| Simeron 4-bit + listwise self-rerank (+0 B) | 42.9 MiB | 87.1% | **85.6** | **96.9%** |
| SQLite + `Qwen3-Reranker-0.6B` (+1.11 GiB) | 1,209 MiB | 87.2% | 85.2 | 96.3% |
| Simeron 1-bit + listwise self-rerank (+0 B) | **24.6 MiB** | **87.6%** | 85.3 | **96.9%** |

#### `SimeronAI/Marlin-4B` (with `Qwen/Qwen3-Embedding-0.6B`, Simeron 4-bit)

- SQuAD 1K (`n=200`): **89.5% EM**, 87.6 F1, 99.0% R@5.
- Wikipedia 50K (`n=1,000`, listwise self-rerank +0 B): **85.1% EM**, 85.3 F1, 96.9% R@5.
- BEIR SciFact (`n=300`, listwise self-rerank +0 B): **73.35 NDCG@10**, 83.6% R@10.

#### How it works under the hood

```mermaid
flowchart LR
    Q[Query] --> E[Embedder]
    E --> R[Residual IVF-ExRaBitQ + FastScan]
    Q --> L[KeyedBM25-BMW]
    R --> F[QSG-CC Dual-Plane Fusion]
    L --> F
    F --> D[AES-256-GCM + Zstd Vault]
    D --> A[Top-K Passages / LLM]
```

- Vector plane uses orthogonal centroid-residual ExRaBitQ (4-bit default or 1-bit) with 32-vector interleaved FastScan LUTs and a fused single-wakeup multi-threaded C99 SIMD worker pool (`AVX-512`, `AVX2`, `ARM64 NEON`, scalar fallback).
- Keyword plane uses zero-plaintext keyed BLAKE2b-64 Block-Max WAND BM25 (`KeyedBM25-BMW`) with Snowball Porter2 stemming and query-specific gated convex fusion (`QSG-CC`), plus an optional zero-postings `lexical_mode="bloom"` mode (`ZeroPlaintextLexBloom`).
- Storage uses a zero-pickle `safetensors` v2 container with lossless Zstd-compressed buckets, Zstd-compressed 3-bit ExRaBitQ residuals and postings, per-bucket AES-256-GCM encryption, BLAKE2b-256 manifest MAC, and optional Tier-3 whole-file `scrypt` + AES-256-GCM encryption.

</details>

## Security

Check active protections at runtime with `store.security_report()`. See [SECURITY.md](SECURITY.md) for the full cryptographic design, threat model, and erasure guarantees.

| Mode | How to Enable | Protection on Disk |
|---|---|---|
| **Unencrypted (default)** | No key | Safe zero-pickle file with no readable word index |
| **Keyed encryption** | `secret_key` (32 bytes) | Encrypts stored passages and hides searchable keywords and text tags |
| **Full-file encryption** | `secret_key` + `passphrase` | Password-encrypts the entire file, including vectors, index data, and numbers |

## Limitations

- **Single-writer files:** `RecallStore.open()` supports single-writer incremental encrypted WAL appends (`commit()`, ~0.7 ms per doc with automatic or non-blocking `compact_background()` compaction) and `save()` writes a compacted snapshot. Simeron Recall fits local apps, per-user memory files, and single-writer workloads rather than multi-writer database clusters.
- **Vector-only engines:** Pure vector libraries (`FAISS HNSW`, `USearch`) and unencrypted vector-only databases (`Zvec INT4`/`INT8`) scan faster in RAM because they skip keyword search and encryption, using 1.6x to 29x more disk space.
- **Small multi-turn chat history:** On LoCoMo (10 small conversations, standard cats 1 to 4), LanceDB Hybrid scores 53.70 NDCG@10 vs. 49.65 for Simeron 4-bit (at 6.8x larger disk and 5.9x to 7.5x slower queries).
- **1-bit storage trade-off:** Use default 4-bit unless disk space is tight. Switching to 1-bit shrinks files by 2.9x to 3.6x and beats DuckDB Hybrid, LanceDB, and `sqlite-vec` across 4 BEIR datasets (71.74 mean NDCG@10), though it trails 4-bit on FiQA, TREC-COVID, and pure vector Cohere-1M (80.7% vs. 96.3% R@10).
- **Built-in reranking:** Self-reranking requires a local PyTorch Hugging Face model via `RecallMemory` (not Ollama or OpenAI via `RecallStore`). On counter-argument tasks like ArguAna, use `FastReranker` instead of listwise self-reranking.

## Contributing & License

Contributions are welcome via [CONTRIBUTING.md](CONTRIBUTING.md) and [GitHub Issues](https://github.com/simeronAI/simeron-recall/issues). Licensed under [Apache-2.0](LICENSE) (Copyright 2026 Simeron Technologies).

## Citation

```bibtex
@misc{simeron2026recall,
  title={{Simeron Recall} pairs dual-plane retrieval with encrypted and one-bit memory},
  author={Sarantinos, Konstantinos and Sarantinos, Gregory},
  year={2026},
  eprint={2612.48768},
  archivePrefix={arXiv},
  primaryClass={cs.IR},
  url={https://arxiv.org/abs/2612.48768}
}
```
