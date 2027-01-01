"""Standalone Zero-LLM `RecallStore` + Ollama / llama.cpp / OpenAI-Compatible Client (v1.0.0).

Decouples Simeron Recall's encrypted dual-plane store (`ConformalRaBitQ` + `ZeroPlaintextLexBloom`
+ `ColumnarMetadataStore` + `EncryptedZstdVault`) from Hugging Face PyTorch LLMs so developers can:
  - Load `wiki_50k_zstd.srm` (24.6 MiB) on any laptop CPU or Apple Silicon Mac with <40 MiB scan RAM.
  - Retrieve decrypted passages in 2-5 ms with optional fast reranking (`Qwen/Qwen3-Reranker-0.6B`).
  - Answer questions offline using `Ollama` (`ollama:hf.co/SimeronAI/Marlin-4B`), `llama-server`,
    LM Studio, vLLM, or any OpenAI-compatible API endpoint in 3 lines of Python.
  - Share the exact same `.srm` v2 `backend="zstd"` checkpoint files with `RecallMemory`.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch

from . import _simd_cpu
from .chunking import chunk_documents
from .embedders import SAFE_EMBEDDER_ALLOWLIST, FastReranker, UniversalEmbedder
from .keyed_bm25 import BM25_B, BM25_K1, KeyedBM25, fuse_qsg_cc
from .lexbloom import (
    ZeroPlaintextLexBloom,
    extract_lex_tokens,
    fuse_dual_plane_scores,
    select_dual_plane_indices,
)
from .math_ops import fit_abtt
from .memory import RecallResponse, _validate_srm_v2_payload
from .metadata import ColumnarMetadataStore
from .rabitq import ConformalRaBitQ
from .serialization import (
    SRMSecurityError,
    derive_secret_params,
    load_srm_v2,
    save_srm_v2,
    save_srm_v2_bytes,
    verify_key_check_tag,
    verify_srm_v2_mac,
)
from .zstd_store import EncryptedZstdVault

_MAX_HTTP_RESPONSE_BYTES = 10 * 1024 * 1024


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(
            req.full_url, code, f"HTTP redirect refused for security (target: {newurl})", headers, fp
        )


_HTTP_OPENER = urllib.request.build_opener(_NoRedirectHandler)


def _is_loopback_host(hostname: str | None) -> bool:
    return (hostname or "").lower() in ("127.0.0.1", "localhost", "::1")


@dataclass
class SearchHit:
    record_id: int
    score: float
    text: str

    @property
    def doc_id(self) -> int:
        return self.record_id


def _validate_http_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Generator URL must use http:// or https:// scheme (got {url!r}).")
    return url


def _detect_default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _encode_texts(embedder: Any, texts: list[str], *, is_query: bool) -> torch.Tensor:
    if is_query and hasattr(embedder, "encode_queries"):
        return embedder.encode_queries(texts)
    if (not is_query) and hasattr(embedder, "encode_documents"):
        return embedder.encode_documents(texts)
    return embedder(texts)


def _strip_think_tags(text: str) -> str:
    """Strip any `<think>...</think>` reasoning block if an upstream server emits it in `content`."""
    s = str(text or "")
    if "</think>" in s:
        s = s.split("</think>", 1)[1]
    elif s.lstrip().startswith("<think>"):
        # Unclosed reasoning trace (exhausted token budget inside <think>): return empty so caller sees truncation cleanly.
        return ""
    return s.strip()


def _call_chat_generator(
    generator: str | Callable[[str, str], str],
    system_prompt: str,
    user_prompt: str,
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    max_tokens: int = 256,
    temperature: float = 0.0,
    think: bool = False,
    timeout: float = 120.0,
) -> str:
    """Call an Ollama model (`ollama:<name>`), OpenAI-compatible server (`llama-server`, vLLM,
    LM Studio, OpenAI), or custom Python callable using Python stdlib `urllib` (zero extra deps).
    """
    if callable(generator):
        try:
            return str(generator(system_prompt, user_prompt)).strip()
        except TypeError:
            return str(generator(f"{system_prompt}\n\n{user_prompt}")).strip()

    spec = str(generator).strip()
    if not spec:
        raise ValueError("generator must be a non-empty model spec (e.g., 'ollama:hf.co/SimeronAI/Marlin-4B') or callable.")

    if spec.startswith("ollama:"):
        model_name = spec[len("ollama:") :].strip()
        host = (base_url or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434").rstrip("/")
        if "://" not in host:
            host = "http://" + host
        url = _validate_http_url(f"{host}/api/chat")
        num_pred = int(max_tokens) if not think else max(int(max_tokens), 512)
        payload: dict[str, Any] = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "think": bool(think),
            "options": {"temperature": float(temperature), "num_predict": num_pred},
        }
        def _post_ollama(pl: dict[str, Any]) -> dict[str, Any]:
            req = urllib.request.Request(
                url,
                data=json.dumps(pl).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with _HTTP_OPENER.open(req, timeout=timeout) as resp:
                raw = resp.read(_MAX_HTTP_RESPONSE_BYTES + 1)
                if len(raw) > _MAX_HTTP_RESPONSE_BYTES:
                    raise ConnectionError(f"Ollama response exceeded {_MAX_HTTP_RESPONSE_BYTES} byte safety cap.")
                return json.loads(raw.decode("utf-8"))

        try:
            body = _post_ollama(payload)
        except urllib.error.HTTPError as exc:
            err_body = exc.read(512).decode("utf-8", errors="ignore")
            # Older Ollama servers without `think` field return HTTP 400; retry cleanly without it.
            if exc.code == 400 and "think" in err_body.lower():
                payload_compat = {k: v for k, v in payload.items() if k != "think"}
                try:
                    body = _post_ollama(payload_compat)
                except urllib.error.HTTPError as exc2:
                    err2 = exc2.read(512).decode("utf-8", errors="ignore")
                    raise ConnectionError(f"Ollama returned HTTP {exc2.code} at {url}: {err2}") from exc2
                except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc2:
                    raise ConnectionError(f"Ollama compatibility retry failed at {url} ({exc2}).") from exc2
            else:
                raise ConnectionError(f"Ollama returned HTTP {exc.code} at {url}: {err_body}") from exc
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            raise ConnectionError(
                f"Could not reach Ollama at {url} ({exc}). Start Ollama (`ollama serve`) or pass `base_url=...`."
            ) from exc
        msg = body.get("message") or {}
        return _strip_think_tags(str(msg.get("content") or ""))

    # OpenAI-compatible endpoint (`llama-server`, vLLM, LM Studio, OpenAI, OpenRouter)
    is_openai_prefixed = spec.startswith("openai:")
    model_name = spec[len("openai:") :].strip() if is_openai_prefixed else spec
    env_base = os.environ.get("OPENAI_BASE_URL")
    env_key = os.environ.get("OPENAI_API_KEY")
    if base_url:
        host = base_url.rstrip("/")
    elif env_base:
        host = env_base.rstrip("/")
    elif is_openai_prefixed and (api_key or env_key):
        host = "https://api.openai.com/v1"
    else:
        host = "http://127.0.0.1:8080/v1"
    url = _validate_http_url(host if host.endswith("/chat/completions") else f"{host}/chat/completions")
    parsed_u = urllib.parse.urlparse(url)
    headers = {"Content-Type": "application/json"}
    # Never silently forward OPENAI_API_KEY from shell env to non-OpenAI or cleartext HTTP endpoints!
    tok = api_key
    if not tok and parsed_u.scheme == "https" and (parsed_u.hostname or "").lower() == "api.openai.com":
        tok = env_key
    if tok:
        if parsed_u.scheme == "http" and not _is_loopback_host(parsed_u.hostname):
            raise SRMSecurityError(
                f"Refusing to transmit Authorization bearer token over non-loopback cleartext HTTP ({url}). Use https://."
            )
        headers["Authorization"] = f"Bearer {tok}"
    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": int(max_tokens) if not think else max(int(max_tokens), 512),
        "temperature": float(temperature),
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with _HTTP_OPENER.open(req, timeout=timeout) as resp:
            raw = resp.read(_MAX_HTTP_RESPONSE_BYTES + 1)
            if len(raw) > _MAX_HTTP_RESPONSE_BYTES:
                raise ConnectionError(f"OpenAI-compatible response exceeded {_MAX_HTTP_RESPONSE_BYTES} byte safety cap.")
            body = json.loads(raw.decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read(512).decode("utf-8", errors="ignore")
        raise ConnectionError(f"OpenAI-compatible endpoint returned HTTP {exc.code} at {url}: {err_body}") from exc
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise ConnectionError(f"Could not reach OpenAI-compatible endpoint at {url} ({exc}).") from exc
    choices = body.get("choices") or []
    if not choices:
        return ""
    return _strip_think_tags(str((choices[0].get("message") or {}).get("content") or ""))


class RecallStore:
    """Standalone zero-LLM encrypted dual-plane store (`backend="zstd"`).

    Works on CPU, Apple Silicon MPS, or CUDA without loading a Hugging Face PyTorch LLM.
    Compatible byte-for-byte with `.srm` v2 `backend="zstd"` checkpoints created by `RecallMemory`.
    """

    def __init__(
        self,
        embedder: Any = None,
        key_dim: int | None = None,
        mode: str = "documents",
        key_bits: int | None = None,
        lexbloom_bits: int = 1024,
        zstd_block_size: int | None = None,
        zstd_level: int = 9,
        device: str | None = None,
        rabitq_seed: int = 777,
        lexbloom_salt: bytes | None = None,
        secret_key: bytes | str | None = None,
        embedder_id: str | None = None,
        truncate_dim: int | None = None,
        trust_remote_code: bool = False,
        two_tier: bool | None = None,
        ivf_nlist: int | None = None,
        ivf_nprobe: int | None = None,
        lexical_mode: str = "bm25",
        residual_quantization: bool = True,
        _skip_vault_init: bool = False,
        _file_salt: bytes | None = None,
    ):
        if mode not in ("documents", "facts"):
            raise ValueError(f"Unsupported mode {mode!r}; expected 'documents' or 'facts'.")
        if lexical_mode not in ("bm25", "bloom"):
            raise ValueError(f"Unsupported lexical_mode {lexical_mode!r}; expected 'bm25' or 'bloom'.")
        self.dev = torch.device(device or _detect_default_device())
        if embedder is None:
            resolved_id = str(embedder_id or "BAAI/bge-large-en-v1.5")
            emb_kw: dict[str, Any] = {"device": str(self.dev), "truncate_dim": truncate_dim}
            if trust_remote_code:
                emb_kw["trust_remote_code"] = True
            embedder = UniversalEmbedder(resolved_id, **emb_kw)
        self.embedder = embedder
        self.embedder_id = str(embedder_id or getattr(embedder, "model_id", "custom"))
        self.key_dim = int(key_dim if key_dim is not None else getattr(embedder, "dim", 1024))
        self.mode = mode
        self.lexical_mode = str(lexical_mode)
        self.residual_quantization = bool(residual_quantization)
        self.two_tier = bool(two_tier) if two_tier is not None else (mode == "facts")
        self.backend = "zstd"
        self.key_bits = int(key_bits if key_bits is not None else (4 if mode == "documents" else 1))
        self.lexbloom_bits = int(lexbloom_bits)
        self.zstd_block_size = int(zstd_block_size if zstd_block_size is not None else (32 if mode == "documents" else 64))
        self.zstd_level = int(zstd_level)

        self._is_keyed = secret_key is not None
        self._file_salt: bytes | None = None
        self._key_check: str | None = None
        self._vault_aead_key: bytes | None = None
        self._meta_salt: bytes | None = None
        self._tier2_mac_key: bytes | None = None
        self._kbm25_salt: bytes | None = None
        if secret_key is not None:
            self._file_salt = bytes(_file_salt) if _file_salt is not None else (None if _skip_vault_init else os.urandom(16))
            derived = derive_secret_params(secret_key, file_salt=self._file_salt)
            lexbloom_salt = derived["lexbloom_salt"]
            rabitq_seed = derived["rabitq_seed"]
            self._vault_aead_key = derived["vault_aead_key"]
            self._meta_salt = derived["meta_salt"]
            self._tier2_mac_key = derived["tier2_mac_key"]
            self._key_check = derived["key_check"]
            self._kbm25_salt = hashlib.blake2b(bytes(lexbloom_salt) + b":kbm25", digest_size=32).digest()
        elif lexbloom_salt is not None:
            self._kbm25_salt = hashlib.blake2b(bytes(lexbloom_salt) + b":kbm25", digest_size=32).digest()
        self._rabitq_seed = int(rabitq_seed)
        self._ivf_nlist = ivf_nlist
        self._ivf_nprobe = ivf_nprobe
        self._conformal_calibrated = False

        self.vault: EncryptedZstdVault | None = (
            None
            if _skip_vault_init
            else EncryptedZstdVault(
                block_size=self.zstd_block_size,
                zstd_level=self.zstd_level,
                aead_key=self._vault_aead_key,
            )
        )
        self.rabitq: ConformalRaBitQ | None = None
        self.kbm25: KeyedBM25 | None = (
            KeyedBM25(key_salt=self._kbm25_salt, device=str(self.dev))
            if (mode == "documents" and self.lexical_mode == "bm25" and not _skip_vault_init)
            else None
        )
        self.lexbloom: ZeroPlaintextLexBloom | None = (
            ZeroPlaintextLexBloom(
                n_bits=self.lexbloom_bits,
                salt=lexbloom_salt if lexbloom_salt is not None else b"simeron-lexbloom-v4",
                device=str(self.dev),
            )
            if (mode == "documents" and self.lexical_mode == "bloom" and not _skip_vault_init)
            else None
        )
        self.metadata = ColumnarMetadataStore(str_salt=self._meta_salt)
        self.tombstones: set[int] = set()
        self.n_records = 0

    @classmethod
    def create(
        cls,
        embedder_id: str = "BAAI/bge-large-en-v1.5",
        *,
        embedder: Any = None,
        mode: str = "documents",
        key_bits: int | None = None,
        secret_key: bytes | str | None = None,
        device: str | None = None,
        truncate_dim: int | None = None,
        trust_remote_code: bool = False,
        **kwargs: Any,
    ) -> "RecallStore":
        """Create a standalone store with ONLY a lightweight embedder (zero PyTorch LLM)."""
        dev = device or _detect_default_device()
        emb_kw_c: dict[str, Any] = {"device": dev, "truncate_dim": truncate_dim}
        if trust_remote_code:
            emb_kw_c["trust_remote_code"] = True
        emb = embedder if embedder is not None else UniversalEmbedder(embedder_id, **emb_kw_c)
        kdim = int(getattr(emb, "dim", kwargs.pop("key_dim", 1024)))
        return cls(
            embedder=emb,
            key_dim=kdim,
            mode=mode,
            key_bits=key_bits,
            device=dev,
            secret_key=secret_key,
            embedder_id=getattr(emb, "model_id", embedder_id),
            trust_remote_code=trust_remote_code,
            **kwargs,
        )

    def add(
        self,
        items: list[str] | list[tuple[str, str]],
        metadata: list[dict[str, int | bool | str]] | None = None,
    ) -> list[int]:
        if not items:
            return []
        if self.mode == "facts":
            keys_txt, vals_txt = [], []
            for idx_i, pair in enumerate(items):
                if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                    raise TypeError(f"mode='facts' requires (question, answer) 2-tuples; item {idx_i} got {pair!r}")
                keys_txt.append(str(pair[0]))
                vals_txt.append(f"{str(pair[1]).strip()} | {str(pair[0]).strip()}" if self.two_tier else str(pair[1]))
        else:
            keys_txt = [str(x) for x in items]
            vals_txt = keys_txt

        self.metadata.validate_batch(len(items), metadata=metadata)
        # Validate UTF-8 encodability BEFORE mutating any plane (guards against lone surrogates).
        for v_s in vals_txt:
            v_s.encode("utf-8")
        raw_keys = _encode_texts(self.embedder, keys_txt, is_query=False)
        if raw_keys.shape[-1] != self.key_dim:
            raise ValueError(f"Embedder dim ({raw_keys.shape[-1]}) != store key_dim ({self.key_dim}).")

        if self.rabitq is None:
            if self.mode == "documents":
                mu = torch.zeros(self.key_dim, dtype=torch.float32)
                pcs = torch.zeros((0, self.key_dim), dtype=torch.float32)
            else:
                k_rem = min(3, max(0, len(keys_txt) - 5))
                mu, pcs = fit_abtt(raw_keys[: min(len(keys_txt), 20_000)], k_remove=k_rem)
            self.rabitq = ConformalRaBitQ(
                mu,
                pcs,
                d_key=self.key_dim,
                key_bits=self.key_bits,
                seed=self._rabitq_seed,
                device=str(self.dev),
                ivf_nlist=self._ivf_nlist,
                ivf_nprobe=self._ivf_nprobe,
                residual=(self.residual_quantization and self.mode == "documents" and self.key_bits in (1, 4)),
            )
        start = self.n_records
        self.rabitq.add_batch(raw_keys)
        if self.mode == "facts" and not self._conformal_calibrated and len(keys_txt) >= 10:
            self.rabitq.calibrate_conformal(raw_keys, start_id=start)
            self._conformal_calibrated = True
        if self.kbm25 is not None:
            self.kbm25.add_batch(keys_txt)
        if self.lexbloom is not None:
            self.lexbloom.add_batch(keys_txt)
        assert self.vault is not None
        self.vault.add_batch(vals_txt)
        self.metadata.add_batch(len(items), metadata=metadata)
        self.n_records += len(items)
        return list(range(start, self.n_records))

    def add_documents(
        self,
        documents: list[str],
        metadata: list[dict[str, int | bool | str]] | None = None,
        *,
        chunk_size: int = 280,
        chunk_overlap: int = 40,
    ) -> list[int]:
        """Auto-chunk long documents on paragraph/sentence boundaries and add them atomically."""
        chunks, chunk_meta = chunk_documents(
            documents, metadata=metadata, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        return self.add(chunks, metadata=chunk_meta)

    def update(
        self,
        record_id: int,
        new_content: str | tuple[str, str],
        metadata: dict[str, int | bool | str] | None = None,
    ) -> None:
        rid = int(record_id)
        if rid < 0 or rid >= self.n_records:
            raise IndexError(f"record_id {rid} out of range [0, {self.n_records})")
        assert self.vault is not None and self.rabitq is not None
        if self.mode == "facts":
            if isinstance(new_content, (tuple, list)):
                if len(new_content) != 2:
                    raise TypeError(f"mode='facts' tuple update requires (question, answer); got len={len(new_content)}")
                new_key = str(new_content[0])
                new_val = f"{str(new_content[1]).strip()} | {new_key.strip()}" if self.two_tier else str(new_content[1]).strip()
            else:
                if rid in self.tombstones:
                    raise ValueError(
                        "Cannot resurrect a deleted fact with a bare answer string; pass (question, new_answer)."
                    )
                s_new = str(new_content)
                if self.two_tier:
                    old_val = self.vault.get(rid)
                    if old_val is None or "|" not in old_val:
                        raise ValueError(
                            "In mode='facts', two_tier=True, pass (question, new_answer) when the prior `|` question suffix cannot be recovered."
                        )
                    old_q = old_val.rsplit(" | ", 1)[1].strip() if " | " in old_val else old_val.rsplit("|", 1)[1].strip()
                    new_key = old_q
                    new_val = f"{s_new.strip()} | {old_q}"
                else:
                    new_key = new_val = s_new
        else:
            new_key = new_val = str(new_content)
        self.metadata.validate_row_update(rid, metadata=metadata)
        # Preserve stored question embedding on bare-answer updates in mode="facts" (matching RecallMemory.update)
        should_update_routing = (self.mode == "documents") or isinstance(new_content, (tuple, list))
        new_emb = None
        if should_update_routing:
            # Encode BEFORE mutating vault so embedder errors cannot leave partial state!
            new_emb = _encode_texts(self.embedder, [new_key], is_query=False)
            if new_emb.shape[-1] != self.key_dim:
                raise ValueError(f"Embedder dim ({new_emb.shape[-1]}) != store key_dim ({self.key_dim}).")
        self.vault.update(rid, new_val)
        if should_update_routing and new_emb is not None:
            self.rabitq.update_row(rid, new_emb)
            if self.kbm25 is not None:
                self.kbm25.update_row(rid, new_key)
            if self.lexbloom is not None:
                self.lexbloom.update_row(rid, new_key)
        self.metadata.update_row(rid, metadata=metadata)
        self.tombstones.discard(rid)

    def rebuild_ivf(self, nlist: int | None = None, nprobe: int | None = None) -> None:
        """Build or compact the rotated-space IVF-RaBitQ cluster index without renumbering record IDs."""
        if self.rabitq is not None:
            self.rabitq.rebuild_ivf(nlist=nlist, nprobe=nprobe)

    def delete(self, record_id: int) -> None:
        rid = int(record_id)
        if rid < 0 or rid >= self.n_records:
            raise IndexError(f"record_id {rid} out of range [0, {self.n_records})")
        if rid in self.tombstones:
            return
        assert self.vault is not None and self.rabitq is not None
        self.vault.erase(rid)
        self.rabitq.erase_row(rid)
        if self.kbm25 is not None:
            self.kbm25.erase_row(rid)
        if self.lexbloom is not None:
            self.lexbloom.erase_row(rid)
        self.metadata.erase_row(rid)
        self.tombstones.add(rid)

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        k_cand: int = 64,
        where: dict[str, Any] | None = None,
        reranker: FastReranker | None = None,
        rerank_candidates: int = 16,
    ) -> list[SearchHit]:
        """Dual-plane retrieval (`RaBitQ` + keyed `LexBloom`) returning decrypted UTF-8 `SearchHit`s."""
        if top_k < 0:
            raise ValueError(f"top_k must be >= 0, got {top_k}")
        if top_k == 0 or self.n_records == 0 or self.rabitq is None or self.vault is None:
            return []
        active_mask = self.metadata.eval_mask(where=where, tombstones=self.tombstones)
        if active_mask is not None and not active_mask.any():
            return []

        # In mode="facts", stored keys and queries are both questions (encode symmetrically with is_query=False).
        q_emb = _encode_texts(self.embedder, [query], is_query=(self.mode == "documents"))
        n_active = int(active_mask.sum()) if active_mask is not None else self.n_records
        fetch_k = min(n_active, max(top_k, rerank_candidates if reranker is not None else top_k))
        k_c = min(max(int(k_cand), fetch_k), self.rabitq.n_entries)

        if self.kbm25 is not None:
            # Fused 1-wakeup C99 dual-plane fast path (Phase 1: Q@q + C@q || BMW -> Phase 2: FastScan -> Phase 3: ExRaBitQ || BM25)
            ivf = self.rabitq.ivf
            can_fused_c = (
                self.rabitq.residual_format
                and ivf is not None
                and ivf.fastscan_blocks is not None
                and ivf.cluster_blk_starts is not None
                and ivf.offsets is not None
                and ivf.doc_ids is not None
                and ivf.ivf_beta_f16 is not None
                and ivf.ivf_f1b_f16 is not None
                and ivf.centroids_raw_f32 is not None
                and self.rabitq.packed_sign is not None
                and self.rabitq.beta_f16 is not None
                and self.rabitq.f1b_f16 is not None
                and (not self.rabitq._has_abtt())
                and self.kbm25._n_superseded == 0
                and (not self.kbm25._delta_postings)
                and self.kbm25.k1 == BM25_K1
                and self.kbm25.b == BM25_B
                and self.n_records > 512
                and (active_mask is None or (ivf.nlist == 1 and int(np.count_nonzero(active_mask)) > 2048))
            )
            used_fused = False
            if can_fused_c and ivf is not None:
                w_hashes, _c_hashes, has_code_q, n_qtoks_q = self.kbm25.prepare_query(query)
                if not has_code_q:
                    used_fused = True
                    q_np = (
                        q_emb.detach().float().cpu().numpy().reshape(-1)
                        if isinstance(q_emb, torch.Tensor)
                        else np.asarray(q_emb, dtype=np.float32).reshape(-1)
                    )
                    q_norm = float(np.linalg.norm(q_np))
                    u_q = (q_np / max(q_norm, 1e-6)).astype(np.float32, copy=False)
                    # Match unfused FastScan shortlist budget & lexical top-32 stats window exactly
                    k_vec_c = min(self.n_records, max(256, k_c * 8, self.rabitq.rerank_k))
                    k_lex_c = min(self.n_records, max(k_c, 32))
                    delta_i32 = (
                        np.ascontiguousarray(ivf.delta_ids, dtype=np.int32)
                        if ivf.delta_ids
                        else np.empty(0, dtype=np.int32)
                    )
                    d_sign = np.ascontiguousarray(self.rabitq.packed_sign[delta_i32], dtype=np.uint8) if delta_i32.size > 0 else None
                    d_f1b = np.ascontiguousarray(self.rabitq.f1b_f16[delta_i32], dtype=np.float16) if delta_i32.size > 0 else None
                    fres = self.rabitq.f4b_f16 if (self.rabitq.key_bits == 4 and self.rabitq.f4b_f16 is not None) else self.rabitq.f1b_f16
                    ex3 = self.rabitq.packed_ex3 if self.rabitq.key_bits == 4 else None
                    em_rq = self.rabitq.erased_mask if self.rabitq._n_erased > 0 else None
                    eff_m = self.rabitq._combine_active_mask(active_mask=active_mask, tombstones=self.tombstones)
                    w_weights = np.ones(w_hashes.shape[0], dtype=np.float32) if w_hashes.size > 0 else None
                    c_dstarts_eff = np.where(ivf.dead_cluster_mask, ivf.offsets[1:], ivf.offsets[:-1])

                    u_ids, sem_sc, bm25_raw, q_idfs = _simd_cpu.dual_plane_search_cpu(
                        u_q,
                        self.rabitq._Q_T_np,
                        ivf.centroids_raw_f32,
                        ivf.centroids_f32,
                        ivf.nprobe,
                        ivf.fastscan_blocks,
                        ivf.cluster_blk_starts,
                        c_dstarts_eff,
                        ivf.offsets[1:],
                        ivf.doc_ids,
                        ivf.ivf_beta_f16,
                        ivf.ivf_f1b_f16,
                        self.rabitq.packed_sign,
                        ex3,
                        self.rabitq.beta_f16,
                        fres,
                        ivf.doc_clusters,
                        delta_sign_u8=d_sign,
                        delta_f1b_f16=d_f1b,
                        delta_ids_i32=delta_i32 if delta_i32.size > 0 else None,
                        term_hashes_u64=self.kbm25.term_hashes if w_hashes.size > 0 else None,
                        term_offsets_u64=self.kbm25.term_offsets if w_hashes.size > 0 else None,
                        term_df_u32=self.kbm25.term_df if w_hashes.size > 0 else None,
                        postings_u8=self.kbm25.postings if w_hashes.size > 0 else None,
                        dl_u16=self.kbm25.dl_u16 if w_hashes.size > 0 else None,
                        n_live=int(self.kbm25.n_live),
                        avgdl=float(self.kbm25.avgdl),
                        build_avgdl=float(self.kbm25._compacted_avgdl),
                        q_hashes_u64=w_hashes if w_hashes.size > 0 else None,
                        q_weights_f32=w_weights,
                        k_vec_cand=k_vec_c,
                        k_lex_cand=k_lex_c,
                        active_mask=eff_m,
                        erased_mask=em_rq,
                    )
                    if u_ids.size == 0:
                        return []
                    n_live_k = int(self.kbm25.n_live)
                    # Guarantee OOV query terms carry exact singleton-level IDF matching KeyedBM25._bm25_idf
                    if q_idfs.size > 0 and n_live_k > 0:
                        oov_idf = float(math.log(1.0 + (float(n_live_k) - 0.5) / 1.5))
                        q_idfs_eff = np.where(q_idfs > 0.0, q_idfs, np.float32(oov_idf))
                    else:
                        q_idfs_eff = q_idfs
                    i_word = float(q_idfs_eff.sum(dtype=np.float64)) if q_idfs_eff.size > 0 else 0.0
                    bm25_w_all = (bm25_raw / np.float32(i_word + 1e-6)).astype(np.float32, copy=False) if i_word > 0.0 else np.zeros_like(bm25_raw)
                    log_n1 = math.log(float(n_live_k) + 1.0) if n_live_k > 0 else 0.0
                    pos_idfs = [float(x) for x in q_idfs_eff.tolist() if x > 0.0]
                    if pos_idfs and log_n1 > 1e-6:
                        top3 = sorted(pos_idfs, reverse=True)[:3]
                        rare_d = float(np.clip((sum(top3) / float(len(top3))) / log_n1, 0.0, 1.0))
                    else:
                        rare_d = 0.0
                    top_w = np.zeros(32, dtype=np.float64)
                    if bm25_w_all.size > 0:
                        s_bw = np.sort(bm25_w_all)[::-1]
                        ntw = min(32, int(s_bw.shape[0]))
                        top_w[:ntw] = s_bw[:ntw].astype(np.float64)
                    q_meta_0 = {
                        "peak_cov": float(np.clip(top_w[0], 0.0, 1.5)),
                        "rho_lex": float((top_w[0] - top_w[15]) / (top_w[0] + 1e-6)) if top_w[0] > 0.0 else 0.0,
                        "rare_density": rare_d,
                        "n_qtoks": int(n_qtoks_q),
                        "bg_w": float(top_w[5]),
                    }
                    # Trim fusion candidate set to union(top-k_c semantic, top-k_c positive lexical) for exact span_sem parity
                    n_u_all = int(u_ids.shape[0])
                    if n_u_all > k_c:
                        sem_ord = np.lexsort((u_ids, -sem_sc))[:k_c]
                        keep_mask = np.zeros(n_u_all, dtype=bool)
                        keep_mask[sem_ord] = True
                        pos_lex = np.flatnonzero(bm25_w_all > 0.0)
                        if pos_lex.size > 0:
                            lex_ord = pos_lex[np.lexsort((u_ids[pos_lex], -bm25_w_all[pos_lex]))[:k_c]]
                            keep_mask[lex_ord] = True
                        u_ids = u_ids[keep_mask]
                        sem_sc = sem_sc[keep_mask]
                        bm25_w = bm25_w_all[keep_mask]
                    else:
                        bm25_w = bm25_w_all
                    zero_c = np.zeros_like(bm25_w)
                    tot = fuse_qsg_cc(sem_sc, bm25_w, zero_c, False, q_meta=q_meta_0)
                    order = select_dual_plane_indices(
                        tot,
                        bm25_w,
                        zero_c,
                        False,
                        min(fetch_k, int(u_ids.shape[0])),
                        reserve_lexical_for_rerank=(reranker is not None),
                    )
                    chosen_ids = u_ids[order]
                    chosen_scores = tot[order]

            if not used_fused:
                z_q = self.rabitq._rotate_unit(q_emb)
                sem_s, sem_i = self.rabitq.search_asymmetric(q_emb, topk=k_c, z_q=z_q, active_mask=active_mask)
                cand_arr, s_word, s_code, has_code, q_meta_list = self.kbm25.search_and_score_candidates(
                    [query], sem_i, k_lex=k_c, tombstones=self.tombstones, active_mask=active_mask
                )
                valid = cand_arr[0] >= 0
                n_v = int(valid.sum())
                if n_v == 0:
                    return []
                cand_v = cand_arr[:, :n_v]
                can_reuse_sem = not (self.rabitq.key_bits == 2 and self.rabitq.device.type in ("cuda", "mps"))
                if can_reuse_sem:
                    sem_map = {int(rid): float(sc) for rid, sc in zip(sem_i[0].tolist(), sem_s[0].tolist()) if rid >= 0}
                    s_sem_0 = np.empty(n_v, dtype=np.float32)
                    miss_pos: list[int] = []
                    miss_ids: list[int] = []
                    for pos, rid in enumerate(cand_v[0].tolist()):
                        cached = sem_map.get(rid)
                        if cached is not None:
                            s_sem_0[pos] = cached
                        else:
                            miss_pos.append(pos)
                            miss_ids.append(rid)
                    if miss_ids:
                        miss_arr = np.asarray(miss_ids, dtype=np.int64)[None, :]
                        s_miss, _ = self.rabitq.score_candidates(q_emb, miss_arr, z_q=z_q, return_anchors=False)
                        s_sem_0[np.asarray(miss_pos, dtype=np.int64)] = s_miss[0]
                else:
                    s_sem_full, _ = self.rabitq.score_candidates(q_emb, cand_v, z_q=z_q, return_anchors=False)
                    s_sem_0 = s_sem_full[0]
                tot = fuse_qsg_cc(
                    s_sem_0, s_word[0, :n_v], s_code[0, :n_v], bool(has_code[0]), q_meta=q_meta_list[0]
                )
                order = select_dual_plane_indices(
                    tot,
                    s_word[0, :n_v],
                    s_code[0, :n_v],
                    bool(has_code[0]),
                    min(fetch_k, n_v),
                    reserve_lexical_for_rerank=(reranker is not None),
                )
                chosen_ids = cand_v[0, order]
                chosen_scores = tot[order]
        elif self.lexbloom is not None:
            z_q = self.rabitq._rotate_unit(q_emb)
            sem_s, sem_i = self.rabitq.search_asymmetric(q_emb, topk=k_c, z_q=z_q, active_mask=active_mask)
            cand_arr, s_word, s_code, has_code = self.lexbloom.search_and_score_candidates(
                [query], sem_i, k_lex=k_c, tombstones=self.tombstones, active_mask=active_mask
            )
            valid = cand_arr[0] >= 0
            n_v = int(valid.sum())
            if n_v == 0:
                return []
            cand_v = cand_arr[:, :n_v]
            # Reuse semantic scores when search_asymmetric & score_candidates share identical FP32 precision.
            can_reuse_sem = not (self.rabitq.key_bits == 2 and self.rabitq.device.type in ("cuda", "mps"))
            if can_reuse_sem:
                sem_map = {int(rid): float(sc) for rid, sc in zip(sem_i[0].tolist(), sem_s[0].tolist()) if rid >= 0}
                s_sem_0 = np.empty(n_v, dtype=np.float32)
                miss_pos = []
                miss_ids = []
                for pos, rid in enumerate(cand_v[0].tolist()):
                    cached = sem_map.get(rid)
                    if cached is not None:
                        s_sem_0[pos] = cached
                    else:
                        miss_pos.append(pos)
                        miss_ids.append(rid)
                if miss_ids:
                    miss_arr = np.asarray(miss_ids, dtype=np.int64)[None, :]
                    s_miss, _ = self.rabitq.score_candidates(q_emb, miss_arr, z_q=z_q, return_anchors=False)
                    s_sem_0[np.asarray(miss_pos, dtype=np.int64)] = s_miss[0]
            else:
                s_sem_full, _ = self.rabitq.score_candidates(q_emb, cand_v, z_q=z_q, return_anchors=False)
                s_sem_0 = s_sem_full[0]
            n_qtoks = len(extract_lex_tokens(query, max_tokens=24))
            tot = fuse_dual_plane_scores(
                s_sem_0, s_word[0, :n_v], s_code[0, :n_v], bool(has_code[0]), n_query_tokens=n_qtoks
            )
            order = select_dual_plane_indices(
                tot,
                s_word[0, :n_v],
                s_code[0, :n_v],
                bool(has_code[0]),
                min(fetch_k, n_v),
                reserve_lexical_for_rerank=(reranker is not None),
            )
            chosen_ids = cand_v[0, order]
            chosen_scores = tot[order]
        else:
            z_q = self.rabitq._rotate_unit(q_emb)
            s_sem_top, i_sem_top = self.rabitq.search_asymmetric(q_emb, topk=fetch_k, z_q=z_q, active_mask=active_mask)
            valid = i_sem_top[0] >= 0
            chosen_ids = i_sem_top[0][valid]
            chosen_scores = s_sem_top[0][valid]

        texts = self.vault.get_batch(chosen_ids)
        if reranker is not None and len(texts) > 1:
            rr_scores = reranker.score(query, texts)
            order = np.argsort(-rr_scores)[:top_k]
            return [
                SearchHit(record_id=int(chosen_ids[i]), score=float(rr_scores[i]), text=texts[i])
                for i in order
            ]
        return [
            SearchHit(record_id=int(chosen_ids[i]), score=float(chosen_scores[i]), text=texts[i])
            for i in range(min(top_k, len(chosen_ids)))
        ]

    def ask(
        self,
        question: str,
        *,
        generator: str | Callable[[str, str], str] = "ollama:hf.co/SimeronAI/Marlin-4B",
        llm: str | Callable[[str, str], str] | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        top_k: int = 5,
        where: dict[str, Any] | None = None,
        reranker: FastReranker | None = None,
        rerank_candidates: int = 16,
        max_tokens: int = 256,
        temperature: float = 0.0,
        think: bool = False,
        system_prompt: str = (
            "Answer the question accurately and concisely using only the numbered reference passages below. "
            "If the passages do not contain the answer, say so clearly."
        ),
    ) -> RecallResponse:
        """Retrieve top-k passages and answer using Ollama, llama.cpp, Marlin-4B, or any OpenAI-compatible API."""
        gen = llm if llm is not None else generator
        t0 = time.perf_counter()
        hits = self.search(
            question,
            top_k=top_k,
            where=where,
            reranker=reranker,
            rerank_candidates=rerank_candidates,
        )
        if not hits:
            ans = _call_chat_generator(
                gen,
                system_prompt,
                f"Question: {question}",
                base_url=base_url,
                api_key=api_key,
                max_tokens=max_tokens,
                temperature=temperature,
                think=think,
            )
            return RecallResponse(answer=ans, used_memory=False, retrieved_ids=[], latency_ms=(time.perf_counter() - t0) * 1000.0)

        ctx = "\n\n".join(f"[{i + 1}] {h.text}" for i, h in enumerate(hits))
        user_msg = f"Reference passages:\n{ctx}\n\nQuestion: {question}"
        ans = _call_chat_generator(
            gen,
            system_prompt,
            user_msg,
            base_url=base_url,
            api_key=api_key,
            max_tokens=max_tokens,
            temperature=temperature,
            think=think,
        )
        return RecallResponse(
            answer=ans,
            used_memory=True,
            retrieved_ids=[h.record_id for h in hits],
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def security_report(self) -> dict[str, Any]:
        """Return an explicit, cryptographically honest security audit of this store."""
        enc = bool(self.vault is not None and self.vault.encrypted)
        return {
            "backend": "zstd",
            "n_records": self.n_records,
            "active_records": self.n_records - len(self.tombstones),
            "payload_encrypted_at_rest": enc,
            "keyed_blind_index": bool(self._is_keyed),
            "default_file_encryption": (
                "Per-file + per-bucket AES-256-GCM AEAD + Tier-2 BLAKE2b-256 manifest MAC (passphrase wraps whole file in SRM2ENC)"
                if enc
                else "None (zstd compressed only; pass secret_key and/or passphrase to encrypt at rest)"
            ),
            "zero_pickle_safetensors": True,
            "threat_model": {
                "protects_against": [
                    "plaintext scraping and raw file-theft reads (when secret_key or passphrase is set)",
                    "bucket swap, cross-file splicing, selective per-bucket rollback, and header/index tampering (per-file salt + per-bucket AES-256-GCM + Tier-2 BLAKE2b-256 manifest MAC; whole-file snapshot rollback still requires external version pinning)",
                    "unauthenticated LexBloom dictionary probing (when secret_key is set)",
                    "pickle deserialization RCE and untrusted embedder remote code execution (zero-pickle safetensors v2 + embedder allowlist)",
                ],
                "does_not_protect_against": [
                    "query-access pattern observation (not ORAM)",
                    "approximate pairwise vector geometry and rotated IVF cluster centroids/assignments in Tier 2 (add passphrase for Tier 3)",
                    "frequency and co-occurrence analysis on deterministic keyed KeyedBM25 per-term df/postings, LexBloom bit densities, or hashed string metadata equality in Tier 2 (add passphrase for Tier 3)",
                    "compress-then-encrypt cross-slot length leakage inside shared buckets (use zstd_block_size=1 if mixing untrusted text with secrets)",
                    "plaintext decompression if saved without both secret_key and passphrase",
                ],
            },
        }

    def _export_srm_v2(self) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        assert self.vault is not None
        omit_seeds = bool(self._is_keyed)
        tensors: dict[str, np.ndarray] = {}
        vt, vmeta = self.vault.export_tensors()
        tensors.update(vt)
        rq_meta = None
        if self.rabitq is not None:
            rq_t, rq_meta = self.rabitq.export_tensors(omit_seed=omit_seeds)
            tensors.update(rq_t)
        lex_meta = None
        kbm25_meta = None
        if self.kbm25 is not None:
            kt, kbm25_meta = self.kbm25.export_tensors(omit_salt=omit_seeds)
            tensors.update(kt)
        elif self.lexbloom is not None:
            lt, lex_meta = self.lexbloom.export_tensors(omit_seed=omit_seeds)
            tensors.update(lt)
        mt, mcols = self.metadata.export_tensors()
        tensors.update(mt)
        if self.tombstones:
            tensors["tombstones"] = np.array(sorted(self.tombstones), dtype=np.int64)
        meta: dict[str, Any] = {
            "version": "1.0.0",
            "backend": "zstd",
            "mode": self.mode,
            "lexical_mode": "bm25" if self.kbm25 is not None else ("bloom" if self.lexbloom is not None else "none"),
            "residual_quantization": bool(self.residual_quantization),
            "two_tier": self.two_tier,
            "use_orthogonal_keys": self.mode == "documents",
            "key_dim": self.key_dim,
            "max_slots": 320 if self.mode == "documents" else 40,
            "key_bits": self.key_bits,
            "lexbloom_bits": self.lexbloom_bits,
            "n_records": self.n_records,
            "embedder_id": self.embedder_id,
            "keyed": bool(self._is_keyed),
            "bank": None,
            "vault": vmeta,
            "rabitq": rq_meta,
            "lexbloom": lex_meta,
            "kbm25": kbm25_meta,
            "metadata_cols": mcols,
        }
        if self._file_salt is not None:
            meta["file_salt_hex"] = self._file_salt.hex()
        if self._key_check is not None:
            meta["key_check"] = self._key_check
        return tensors, meta

    def save(self, path: str | pathlib.Path, passphrase: str | bytes | None = None) -> None:
        tensors, meta = self._export_srm_v2()
        save_srm_v2(path, tensors=tensors, metadata=meta, passphrase=passphrase, mac_key=self._tier2_mac_key)

    def save_bytes(self, passphrase: str | bytes | None = None) -> bytes:
        tensors, meta = self._export_srm_v2()
        return save_srm_v2_bytes(tensors=tensors, metadata=meta, passphrase=passphrase, mac_key=self._tier2_mac_key)

    @classmethod
    def inspect(cls, path: str | pathlib.Path, passphrase: str | bytes | None = None) -> dict[str, Any]:
        """Inspect a `.srm` v2 file's header, size, embedder, and encryption status without loading any model."""
        p = pathlib.Path(path)
        fmt, _, meta, env = load_srm_v2(
            p, passphrase=passphrase, allow_unsafe_legacy_pickle=False, metadata_only=True, return_envelope=True
        )
        if not isinstance(meta, dict):
            raise SRMSecurityError("Invalid .srm metadata root (expected dict).")
        vmeta = meta.get("vault") if isinstance(meta.get("vault"), dict) else {}
        rqmeta = meta.get("rabitq") if isinstance(meta.get("rabitq"), dict) else {}
        return {
            "file": str(p),
            "size_mib": round(p.stat().st_size / 1048576.0, 3),
            "format": fmt,
            "version": meta.get("version"),
            "backend": meta.get("backend", "1bit"),
            "mode": meta.get("mode"),
            "n_records": int(meta.get("n_records", 0)),
            "embedder_id": meta.get("embedder_id"),
            "key_dim": int(meta.get("key_dim", (meta.get("bank") or {}).get("key_dim", 0))),
            "key_bits": meta.get("key_bits"),
            "has_ivf": bool(rqmeta.get("ivf")),
            "keyed": bool(meta.get("keyed", False)),
            "vault_encrypted": bool(vmeta.get("encrypted", False)),
            "srm2enc_encrypted": bool(env.get("srm2enc", False)),
            "tier2_authenticated": bool(env.get("srm_mac")),
            "metadata_cols": list(meta.get("metadata_cols") or []),
        }

    @classmethod
    def load(
        cls,
        path: str | pathlib.Path,
        *,
        embedder: Any = None,
        device: str | None = None,
        secret_key: bytes | str | None = None,
        passphrase: str | bytes | None = None,
        strict_embedder_check: bool = True,
        trust_remote_code: bool = False,
        allow_arbitrary_embedder: bool = False,
    ) -> "RecallStore":
        """Load any `.srm` v2 `backend="zstd"` checkpoint without loading a Hugging Face LLM."""
        fmt, tensors, meta, env = load_srm_v2(
            path, passphrase=passphrase, allow_unsafe_legacy_pickle=False, return_envelope=True
        )
        if fmt != "v2":
            raise SRMSecurityError("RecallStore only supports zero-pickle .srm v2 checkpoints.")
        if not isinstance(meta, dict):
            raise SRMSecurityError("Invalid .srm metadata root.")

        is_keyed = bool(meta.get("keyed", False))
        file_salt: bytes | None = None
        derived = None
        if is_keyed:
            if secret_key is None:
                raise SRMSecurityError("This .srm file was saved with secret_key; pass `secret_key=...` to load().")
            fs_hex = meta.get("file_salt_hex")
            if fs_hex is not None:
                try:
                    file_salt = bytes.fromhex(str(fs_hex))
                except ValueError as exc:
                    raise SRMSecurityError("Malformed file_salt_hex in .srm header.") from exc
            derived = derive_secret_params(secret_key, file_salt=file_salt)
            if not verify_key_check_tag(derived["key_check"], meta.get("key_check", "")):
                raise SRMSecurityError("Invalid secret_key for this .srm checkpoint.")
            saved_mac = env.get("srm_mac")
            if not verify_srm_v2_mac(
                derived["tier2_mac_key"], tensors, env.get("srm_meta_json"), saved_mac
            ):
                raise SRMSecurityError("Tier-2 manifest MAC verification failed: .srm file was tampered with.")
        elif secret_key is not None:
            raise SRMSecurityError("This .srm file was saved unkeyed; omit secret_key when loading.")

        _validate_srm_v2_payload(tensors, meta)
        if str(meta.get("backend", "1bit")) != "zstd":
            raise ValueError(
                "RecallStore loads model-agnostic `backend='zstd'` .srm files. "
                "Use `RecallMemory.load(...)` with the matching Hugging Face LLM for `backend='1bit'` files."
            )

        dev = device or _detect_default_device()
        saved_emb_id = str(meta.get("embedder_id") or "BAAI/bge-large-en-v1.5")
        if embedder is None:
            if (not allow_arbitrary_embedder) and saved_emb_id not in SAFE_EMBEDDER_ALLOWLIST:
                raise SRMSecurityError(
                    f"Refusing to auto-download untrusted embedder_id {saved_emb_id!r} from .srm header. "
                    "Pass an explicit `embedder=...` object or `allow_arbitrary_embedder=True` if you trust this file."
                )
            emb_kw_l: dict[str, Any] = {"device": dev, "truncate_dim": int(meta["key_dim"])}
            if trust_remote_code:
                emb_kw_l["trust_remote_code"] = True
            embedder = UniversalEmbedder(saved_emb_id, **emb_kw_l)
        elif strict_embedder_check:
            cur_id = getattr(embedder, "model_id", None)
            if cur_id and saved_emb_id != "custom" and cur_id != saved_emb_id:
                raise ValueError(f"Embedder mismatch: checkpoint uses {saved_emb_id!r}, got {cur_id!r}.")

        rq_meta = meta.get("rabitq")
        lex_meta = meta.get("lexbloom")
        kbm25_meta = meta.get("kbm25")
        rq_seed = int(derived["rabitq_seed"]) if derived else int((rq_meta or {}).get("seed", 777))
        lex_salt = (
            bytes(derived["lexbloom_salt"])
            if derived
            else (bytes.fromhex(lex_meta["salt_hex"]) if (lex_meta and "salt_hex" in lex_meta) else None)
        )
        kbm25_salt = (
            hashlib.blake2b(bytes(derived["lexbloom_salt"]) + b":kbm25", digest_size=32).digest()
            if derived
            else None
        )
        meta_salt = bytes(derived["meta_salt"]) if derived else None
        vmeta = meta["vault"]
        vkey = bytes(derived["vault_aead_key"]) if derived else None
        detected_lex_mode = "bm25" if kbm25_meta is not None else ("bloom" if lex_meta is not None else str(meta.get("lexical_mode", "bloom")))
        if detected_lex_mode not in ("bm25", "bloom"):
            detected_lex_mode = "bm25"
        if rq_meta is not None:
            is_res_fmt = str(rq_meta.get("format", "")) == "exrabitq"
        else:
            is_res_fmt = bool(meta.get("residual_quantization", detected_lex_mode == "bm25"))

        obj = cls(
            embedder=embedder,
            key_dim=int(meta["key_dim"]),
            mode=str(meta["mode"]),
            key_bits=int(meta.get("key_bits") or (rq_meta or {}).get("key_bits", 4)),
            lexbloom_bits=int((lex_meta or {}).get("n_bits", meta.get("lexbloom_bits", 1024))),
            zstd_block_size=int(vmeta["block_size"]),
            zstd_level=int(vmeta.get("zstd_level", 9)),
            device=dev,
            rabitq_seed=rq_seed,
            lexbloom_salt=lex_salt,
            secret_key=secret_key,
            embedder_id=saved_emb_id,
            two_tier=bool(meta.get("two_tier", str(meta["mode"]) == "facts")),
            lexical_mode=detected_lex_mode,
            residual_quantization=is_res_fmt,
            _skip_vault_init=True,
            _file_salt=file_salt,
        )
        obj._is_keyed = is_keyed
        obj._file_salt = file_salt
        obj._key_check = meta.get("key_check")
        obj._tier2_mac_key = bytes(derived["tier2_mac_key"]) if derived else None
        obj.vault = EncryptedZstdVault.from_tensors(tensors, vmeta, aead_key=vkey)
        obj.rabitq = ConformalRaBitQ.from_tensors(tensors, rq_meta, device=dev, seed_override=rq_seed) if rq_meta else None
        if kbm25_meta is not None:
            obj.kbm25 = KeyedBM25.from_tensors(tensors, kbm25_meta, key_salt=kbm25_salt, device=dev)
            obj.lexbloom = None
        elif lex_meta is not None and ("lexbloom.bitsliced_zstd" in tensors or "lexbloom.packed" in tensors):
            obj.lexbloom = ZeroPlaintextLexBloom.from_tensors(
                tensors, lex_meta, device=dev, salt_override=lex_salt, n_records=int(meta["n_records"])
            )
            obj.kbm25 = None
        elif str(meta["mode"]) == "documents":
            if detected_lex_mode == "bm25":
                obj.kbm25 = KeyedBM25(key_salt=kbm25_salt, device=dev)
                obj.lexbloom = None
            else:
                obj.lexbloom = ZeroPlaintextLexBloom(
                    n_bits=obj.lexbloom_bits,
                    salt=lex_salt if lex_salt is not None else b"simeron-lexbloom-v4",
                    device=dev,
                )
                obj.kbm25 = None
        obj.n_records = int(meta["n_records"])
        obj._conformal_calibrated = bool(obj.rabitq is not None and obj.n_records >= 10)
        obj.tombstones = set(int(x) for x in tensors["tombstones"].tolist()) if "tombstones" in tensors else set()
        obj.metadata = ColumnarMetadataStore.from_tensors(
            tensors, meta.get("metadata_cols", []), n_records=obj.n_records, str_salt=meta_salt
        )
        return obj
