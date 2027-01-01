"""Universal 2023-2026 open-weight embedders and optional fast rerankers for Simeron Recall.

Automatically applies the official pooling and query/document instruction prefixes for:
  - `Qwen/Qwen3-Embedding-0.6B` / `4B` / `8B` (Apache-2.0, left-pad last-token pooling)
  - `google/embeddinggemma-2` (Apache-2.0, 270M text-only MRL via SentenceTransformer)
  - `voyageai/voyage-4-nano` (Apache-2.0, mean pooling, 1024d MRL, QAT binary)
  - `BAAI/bge-large-en-v1.5` & `BAAI/bge-m3` (MIT, CLS pooling)
  - Any standard Hugging Face `AutoModel` (mean-pooling fallback)

And optional lightweight external rerankers (`FastReranker`):
  - `Qwen/Qwen3-Reranker-0.6B` / `4B` (Apache-2.0, official yes/no causal LM prompt)
  - `BAAI/bge-reranker-v2-m3` / `mixedbread-ai/mxbai-rerank-*` (sequence classification)
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .math_ops import best_cuda_low_dtype
from .serialization import SRMSecurityError

# Official open-weight embedders allowed during auto-loading from `.srm` headers without explicit opt-in.
SAFE_EMBEDDER_ALLOWLIST: frozenset[str] = frozenset({
    "BAAI/bge-large-en-v1.5",
    "BAAI/bge-m3",
    "Qwen/Qwen3-Embedding-0.6B",
    "Qwen/Qwen3-Embedding-4B",
    "Qwen/Qwen3-Embedding-8B",
    "google/embeddinggemma-300m",
    "google/embeddinggemma-2",
    "voyageai/voyage-4-nano",
    "intfloat/e5-large-v2",
    "Snowflake/snowflake-arctic-embed-l-v2.0",
})


def _default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class UniversalEmbedder:
    """Drop-in sentence/passage embedder with official prompt & pooling recipes."""

    def __init__(
        self,
        model_id: str = "BAAI/bge-large-en-v1.5",
        device: str | None = None,
        truncate_dim: int | None = None,
        task_instruction: str = "Given a web search query, retrieve relevant passages that answer the query",
        trust_remote_code: bool = False,
    ):
        from transformers import AutoModel, AutoTokenizer

        self.model_id = str(model_id)
        self.device = torch.device(device or _default_device())
        self.truncate_dim = int(truncate_dim) if truncate_dim is not None else None
        self.task_instruction = str(task_instruction)
        self.trust_remote_code = bool(trust_remote_code)
        self._st_model: Any = None
        self.tok: Any = None
        self.model: Any = None

        low = self.model_id.lower()
        dtype = best_cuda_low_dtype(self.device) if self.device.type == "cuda" else torch.float32

        if self.model_id in ("google/embeddinggemma-2", "google/embeddinggemma-300m") or (
            "embeddinggemma-2" in low and self.trust_remote_code
        ):
            from sentence_transformers import SentenceTransformer

            self._kind = "st_gemma2"
            try:
                self._st_model = SentenceTransformer(
                    self.model_id,
                    device=str(self.device),
                    trust_remote_code=self.trust_remote_code,
                    model_kwargs={
                        "torch_dtype": dtype,
                        "use_safetensors": True,
                        "config_kwargs": {"vision_config": None, "audio_config": None},
                    },
                )
            except TypeError:
                self._st_model = SentenceTransformer(
                    self.model_id,
                    device=str(self.device),
                    trust_remote_code=self.trust_remote_code,
                    model_kwargs={"dtype": dtype, "use_safetensors": True},
                )
            if hasattr(self._st_model, "max_seq_length"):
                self._st_model.max_seq_length = 512
            self.dim = int(self._st_model.get_sentence_embedding_dimension())
            if self.truncate_dim is not None:
                self.dim = min(self.dim, self.truncate_dim)
        elif "qwen3-embedding" in low:
            self._kind = "qwen3_emb"
            self.tok = AutoTokenizer.from_pretrained(self.model_id, padding_side="left")
            self.model = self._load_auto(AutoModel, self.model_id, dtype=dtype, trust_remote_code=self.trust_remote_code).to(self.device).eval()
            self.dim = int(self.truncate_dim or self.model.config.hidden_size)
        elif self.model_id == "voyageai/voyage-4-nano" or "voyage-4-nano" in low:
            if not self.trust_remote_code:
                raise SRMSecurityError(
                    f"Embedder {self.model_id!r} requires custom Hugging Face code (`trust_remote_code=True`). "
                    "Pass `trust_remote_code=True` explicitly to opt in; automatic remote code execution is disabled."
                )
            self._kind = "voyage4"
            self.tok = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=True)
            self.model = self._load_auto(AutoModel, self.model_id, dtype=dtype, trust_remote_code=True).to(self.device).eval()
            self.dim = int(self.truncate_dim or 1024)
        elif "bge" in low:
            self._kind = "bge"
            self.tok = AutoTokenizer.from_pretrained(self.model_id)
            self.model = self._load_auto(AutoModel, self.model_id, dtype=dtype, trust_remote_code=self.trust_remote_code).to(self.device).eval()
            self.dim = int(self.truncate_dim or self.model.config.hidden_size)
        else:
            self._kind = "mean_pool"
            self.tok = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=self.trust_remote_code)
            self.model = self._load_auto(AutoModel, self.model_id, dtype=dtype, trust_remote_code=self.trust_remote_code).to(self.device).eval()
            self.dim = int(self.truncate_dim or self.model.config.hidden_size)

    @staticmethod
    def _load_auto(auto_cls, model_id: str, dtype: torch.dtype, trust_remote_code: bool = False):
        kw: dict[str, Any] = {"use_safetensors": True}
        if trust_remote_code:
            kw["trust_remote_code"] = True
        try:
            return auto_cls.from_pretrained(model_id, dtype=dtype, **kw)
        except TypeError:
            return auto_cls.from_pretrained(model_id, torch_dtype=dtype, **kw)

    @staticmethod
    def _last_token_pool(last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        B, L = attention_mask.shape
        if L == 0:
            return torch.zeros(
                (B, last_hidden_states.shape[-1]),
                device=last_hidden_states.device,
                dtype=last_hidden_states.dtype,
            )
        pos = torch.arange(L, device=attention_mask.device).unsqueeze(0)
        masked_pos = torch.where(attention_mask > 0, pos, torch.full_like(pos, -1))
        last_idx = masked_pos.max(dim=1).values
        has_tok = last_idx >= 0
        safe_idx = last_idx.clamp(min=0)
        pooled = last_hidden_states[torch.arange(B, device=last_hidden_states.device), safe_idx]
        if not bool(has_tok.all().item()):
            pooled = pooled * has_tok.to(pooled.dtype).unsqueeze(-1)
        return pooled

    @staticmethod
    def _mean_pool(last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).expand(last_hidden_states.size()).float()
        return torch.sum(last_hidden_states.float() * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)

    @torch.no_grad()
    def encode(
        self,
        texts: list[str],
        *,
        is_query: bool = False,
        batch_size: int = 128,
        max_length: int = 512,
    ) -> torch.Tensor:
        if not texts:
            return torch.zeros((0, self.dim), dtype=torch.float32)

        if self._kind == "st_gemma2":
            p_name = "SearchQuery" if is_query else "Document"
            safe_texts = [str(t)[:16384] for t in texts]
            if hasattr(self._st_model, "max_seq_length"):
                self._st_model.max_seq_length = int(max_length)
            try:
                arr = self._st_model.encode(
                    safe_texts,
                    prompt_name=p_name,
                    batch_size=batch_size,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                )
            except Exception:
                pref = "task: search result | query: " if is_query else "title: none | text: "
                arr = self._st_model.encode(
                    [pref + t for t in safe_texts],
                    batch_size=batch_size,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                )
            t = torch.from_numpy(np.asarray(arr, dtype=np.float32))
            if t.shape[1] > self.dim:
                t = F.normalize(t[:, : self.dim], dim=-1)
            return t

        outs: list[torch.Tensor] = []
        for s in range(0, len(texts), batch_size):
            batch = texts[s : s + batch_size]
            if self._kind == "qwen3_emb":
                if is_query:
                    batch = [f"Instruct: {self.task_instruction}\nQuery:{q}" for q in batch]
                enc = self.tok(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(self.device)
                h = self._last_token_pool(self.model(**enc).last_hidden_state, enc["attention_mask"]).float()
            elif self._kind == "voyage4":
                pref = (
                    "Represent the query for retrieving supporting documents: "
                    if is_query
                    else "Represent the document for retrieval: "
                )
                enc = self.tok([pref + x for x in batch], padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(self.device)
                h = self._mean_pool(self.model(**enc).last_hidden_state, enc["attention_mask"]).float()
            elif self._kind == "bge":
                if is_query and "bge-large-en" in self.model_id.lower():
                    batch = ["Represent this sentence for searching relevant passages: " + q for q in batch]
                enc = self.tok(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(self.device)
                h = self.model(**enc).last_hidden_state[:, 0].float()
            else:
                enc = self.tok(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(self.device)
                h = self._mean_pool(self.model(**enc).last_hidden_state, enc["attention_mask"]).float()
            if h.shape[1] > self.dim:
                h = h[:, : self.dim]
            outs.append(F.normalize(h, dim=-1).cpu())
        return torch.cat(outs, dim=0)

    def encode_documents(self, texts: list[str], batch_size: int = 128) -> torch.Tensor:
        return self.encode(texts, is_query=False, batch_size=batch_size)

    def encode_queries(self, texts: list[str], batch_size: int = 128) -> torch.Tensor:
        return self.encode(texts, is_query=True, batch_size=batch_size)

    def __call__(self, texts: list[str], batch_size: int = 128) -> torch.Tensor:
        return self.encode(texts, is_query=False, batch_size=batch_size)


class FastReranker:
    """Optional external reranker (`Qwen/Qwen3-Reranker-0.6B` or `BAAI/bge-reranker-v2-m3`)
    for ultra-low-latency (~15-30 ms) reranking when a 0.6B cross-encoder fits the budget.
    """

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3-Reranker-0.6B",
        device: str | None = None,
        instruction: str = "Given a web search query, retrieve relevant passages that answer the query",
    ):
        from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

        self.model_id = str(model_id)
        self.device = torch.device(device or _default_device())
        self.instruction = str(instruction)
        self.is_qwen3 = "qwen3-reranker" in self.model_id.lower()
        dtype = best_cuda_low_dtype(self.device) if self.device.type == "cuda" else torch.float32

        if self.is_qwen3:
            self.tok = AutoTokenizer.from_pretrained(self.model_id, padding_side="left")
            if self.tok.pad_token_id is None:
                self.tok.pad_token = self.tok.eos_token
            self.model = UniversalEmbedder._load_auto(AutoModelForCausalLM, self.model_id, dtype=dtype).to(self.device).eval()
            self.yes_id = int(self.tok.convert_tokens_to_ids("yes"))
            self.no_id = int(self.tok.convert_tokens_to_ids("no"))
            self._prefix_ids = self.tok.encode(
                "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query "
                "and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n"
                "<|im_start|>user\n",
                add_special_tokens=False,
            )
            self._suffix_ids = self.tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
        else:
            self.tok = AutoTokenizer.from_pretrained(self.model_id)
            self.model = UniversalEmbedder._load_auto(AutoModelForSequenceClassification, self.model_id, dtype=dtype).to(self.device).eval()

    @torch.no_grad()
    def score(self, query: str, documents: list[str], batch_size: int = 16, max_length: int = 768) -> np.ndarray:
        if not documents:
            return np.zeros(0, dtype=np.float32)
        scores = np.empty(len(documents), dtype=np.float32)
        if self.is_qwen3:
            body_cap = max(64, max_length - len(self._prefix_ids) - len(self._suffix_ids))
            for s in range(0, len(documents), batch_size):
                batch_docs = documents[s : s + batch_size]
                pairs = [f"<Instruct>: {self.instruction}\n<Query>: {query}\n<Document>: {d}" for d in batch_docs]
                enc = self.tok(
                    pairs,
                    padding=False,
                    truncation=True,
                    max_length=body_cap,
                    return_attention_mask=False,
                    add_special_tokens=False,
                )
                full_ids = [self._prefix_ids + ids + self._suffix_ids for ids in enc["input_ids"]]
                padded = self.tok.pad({"input_ids": full_ids}, padding=True, return_tensors="pt")
                padded = {k: v.to(self.device) for k, v in padded.items()}
                try:
                    logits = self.model(**padded, use_cache=False, logits_to_keep=1).logits[:, -1, :]
                except (TypeError, RuntimeError, ValueError):
                    logits = self.model(**padded, use_cache=False).logits[:, -1, :]
                pair_l = torch.stack([logits[:, self.no_id].float(), logits[:, self.yes_id].float()], dim=1)
                scores[s : s + len(batch_docs)] = F.softmax(pair_l, dim=1)[:, 1].cpu().numpy()
        else:
            for s in range(0, len(documents), batch_size):
                batch_docs = documents[s : s + batch_size]
                enc = self.tok(
                    [query] * len(batch_docs),
                    batch_docs,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                ).to(self.device)
                scores[s : s + len(batch_docs)] = self.model(**enc).logits.view(-1).float().cpu().numpy()
        return scores

    @torch.no_grad()
    def rerank(
        self,
        query: str,
        documents: list[Any],
        *,
        top_k: int | None = None,
        batch_size: int = 16,
        max_length: int = 768,
    ) -> list[tuple[Any, float]]:
        """Score and return `(document, score)` pairs sorted descending by relevance."""
        if not documents:
            return []
        texts = [d.text if hasattr(d, "text") else str(d) for d in documents]
        sc = self.score(query, texts, batch_size=batch_size, max_length=max_length)
        order = np.argsort(-sc)
        if top_k is not None:
            order = order[: max(0, int(top_k))]
        return [(documents[int(i)], float(sc[int(i)])) for i in order]
