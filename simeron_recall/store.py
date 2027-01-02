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

import concurrent.futures
import contextlib
import hashlib
import hmac
import json
import math
import os
import pathlib
import sys
import threading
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
from .memory import (
    RecallResponse,
    _encode_rabitq_wal_batch,
    _encode_rabitq_wal_row,
    _rabitq_add_batch,
    _replay_wal_ops_zstd,
    _safe_wal_add_hint,
    _validate_srm_v2_payload,
)
from .metadata import ColumnarMetadataStore
from .rabitq import ConformalRaBitQ, _build_haar_rotation
from .serialization import (
    CommitReceipt,
    SRMSecurityError,
    WAL_FLAG_ENCRYPTED,
    WAL_FLAG_INNER_T2_MAC,
    WAL_FLAG_TIER2,
    WAL_FLAG_TIER3,
    WAL_OP_ADD,
    WAL_OP_DELETE,
    WAL_OP_UPDATE,
    WAL_VEC_NONE,
    _derive_aead_key,
    _fsync_dir,
    _stream_save_to_fileobj,
    acquire_exclusive_lock,
    acquire_process_lock,
    build_wal_frame,
    derive_secret_params,
    derive_wal_keys,
    load_srm_v2,
    read_wal_frames,
    reacquire_os_lock,
    release_exclusive_lock,
    save_srm_v2,
    save_srm_v2_bytes,
    verify_key_check_tag,
    verify_srm_v2_mac,
    write_all_fd,
    zero_bytearray,
)
from .zstd_store import EncryptedZstdVault

_MAX_HTTP_RESPONSE_BYTES = 10 * 1024 * 1024
_O_BINARY = getattr(os, "O_BINARY", 0)
_PREFER_CLOSE_BEFORE_LINK = sys.platform == "win32"


def _sha256_fd(fd: int) -> bytes:
    """Compute SHA-256 of the full contents of file descriptor `fd` from offset 0."""
    os.lseek(fd, 0, os.SEEK_SET)
    h = hashlib.sha256()
    while True:
        chunk = os.read(fd, 65536)
        if not chunk:
            break
        h.update(chunk)
    return h.digest()


def _is_unsupported_hardlink_error(exc: OSError) -> bool:
    import errno as _errno

    winerr = getattr(exc, "winerror", None)
    if winerr in (1, 5, 17, 50):  # INVALID_FUNCTION, ACCESS_DENIED, NOT_SAME_DEVICE, NOT_SUPPORTED
        return True
    return exc.errno in (
        _errno.EPERM,
        _errno.ENOTSUP,
        getattr(_errno, "EOPNOTSUPP", _errno.ENOTSUP),
        _errno.EXDEV,
    )


def _compute_scrypt_key_check(scrypt_key: bytes | bytearray, salt: bytes) -> bytes:
    """Non-reversible keyed BLAKE2b-256 verifier for Tier-3 scrypt keys (safe to retain after zeroing key)."""
    return hashlib.blake2b(
        b"srm-scrypt-check:v1" + bytes(salt),
        key=bytes(scrypt_key),
        digest_size=32,
    ).digest()


def _posix_inode_from_stat(st: os.stat_result) -> tuple[int, int] | None:
    if sys.platform == "win32":
        return None
    return (int(st.st_dev), int(st.st_ino))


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
        self._wal_t2_enc_key: bytes | None = None
        self._wal_t2_inner_mac_key: bytes | None = None
        self._kbm25_salt: bytes | None = None
        if secret_key is not None:
            self._file_salt = bytes(_file_salt) if _file_salt is not None else (None if _skip_vault_init else os.urandom(16))
            derived = derive_secret_params(secret_key, file_salt=self._file_salt)
            lexbloom_salt = derived["lexbloom_salt"]
            rabitq_seed = derived["rabitq_seed"]
            self._vault_aead_key = derived["vault_aead_key"]
            self._meta_salt = derived["meta_salt"]
            self._tier2_mac_key = derived["tier2_mac_key"]
            self._wal_t2_enc_key = derived["wal_enc_key"]
            self._wal_t2_inner_mac_key = derived["wal_inner_mac_key"]
            self._key_check = derived["key_check"]
            self._kbm25_salt = hashlib.blake2b(bytes(lexbloom_salt) + b":kbm25", digest_size=32).digest()
        elif lexbloom_salt is not None:
            self._kbm25_salt = hashlib.blake2b(bytes(lexbloom_salt) + b":kbm25", digest_size=32).digest()
        self._rabitq_seed = int(rabitq_seed)
        self._ivf_nlist = ivf_nlist
        self._ivf_nprobe = ivf_nprobe
        self._conformal_calibrated = False

        # Single-file encrypted WAL handle & lifecycle state
        self._wal_anchor: bytes = os.urandom(16)
        self._snapshot_epoch: int = 1
        self._path: pathlib.Path | None = None
        self._wal_fd: int | None = None
        self._wal_lock_key: pathlib.Path | None = None
        self._closed: bool = False
        self._wal_enabled: bool = False
        self._needs_format_upgrade: bool = False
        self._needs_compact: bool = False
        self._cached_scrypt_key: bytearray | None = None
        self._cached_scrypt_salt: bytes | None = None
        self._cached_scrypt_params: tuple[int, int, int] | None = None
        self._scrypt_key_check: bytes | None = None
        self._wal_inode: tuple[int, int] | None = None
        self._file_anchor_salt: bytes | None = None
        self._wal_tip_hash: bytes | None = None
        self._base_file_bytes: int = 0
        self._wal_valid_end_offset: int = 0
        self._wal_pending_frames: int = 0
        self._wal_pending_bytes: int = 0
        self._wal_op_count: int = 0
        self._wal_uncompacted_deletes: int = 0
        self._pending_wal_ops: list[dict[str, Any]] = []
        self._auto_compact_ops: int = 256
        self._auto_compact_ratio: float = 0.25
        self._shred_on_delete: bool = True
        self._loaded_srm2enc: bool = False
        self._wal_attached: bool = False
        self._wal_detached: bool = False
        self._search_lock = threading.RLock()
        self._stats_lock = threading.Lock()
        self._close_lock = threading.Lock()
        self._bg_guard = threading.Lock()
        self._ticket_cond = threading.Condition(self._bg_guard)
        self._next_ticket: int = 0
        self._serving_ticket: int = 0
        self._cancelled_tickets: set[int] = set()
        self._bg_worker_tid: int | None = None
        self._tls = threading.local()
        self._closing: bool = False
        self._bg_compact_pool: concurrent.futures.ThreadPoolExecutor | None = None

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

    def __enter__(self) -> "RecallStore":
        if self._closed:
            raise RuntimeError("RecallStore is closed.")
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def _advance_serving_unlocked(self) -> None:
        """Advance `_serving_ticket` past any cancelled tickets (caller MUST hold `self._ticket_cond`)."""
        while self._serving_ticket in self._cancelled_tickets:
            self._cancelled_tickets.remove(self._serving_ticket)
            self._serving_ticket += 1

    @contextlib.contextmanager
    def _writer_scope(self, *, ticket: int | None = None, allow_closing: bool = False):
        """True FIFO ticket lock serializing all writers & `compact_background()` jobs (same-thread re-entrant)."""
        depth = getattr(self._tls, "write_depth", 0)
        if depth > 0:
            # Already holding a pre-close ticket on this thread: finish cleanly unless fully closed
            if (not allow_closing) and self._closed:
                raise RuntimeError("RecallStore is closed.")
            self._tls.write_depth = depth + 1
            try:
                yield
            finally:
                self._tls.write_depth = depth
            return

        with self._ticket_cond:
            if ticket is None:
                if (not allow_closing) and (self._closed or self._closing):
                    raise RuntimeError("RecallStore is closed.")
                my_t = self._next_ticket
                self._next_ticket += 1
            else:
                my_t = int(ticket)
            try:
                while self._serving_ticket != my_t:
                    self._ticket_cond.wait()
            except BaseException:
                self._cancelled_tickets.add(my_t)
                self._advance_serving_unlocked()
                self._ticket_cond.notify_all()
                raise
            if (not allow_closing) and (self._closed or self._closing):
                self._serving_ticket += 1
                self._advance_serving_unlocked()
                self._ticket_cond.notify_all()
                raise RuntimeError("RecallStore is closed.")

        self._tls.write_depth = 1
        try:
            yield
        finally:
            self._tls.write_depth = 0
            with self._ticket_cond:
                self._serving_ticket += 1
                self._advance_serving_unlocked()
                self._ticket_cond.notify_all()

    def close(self) -> None:
        """Wait for all queued background compactions, zero cached keys, release OS lock, and close handle."""
        on_bg_worker = (
            self._bg_worker_tid is not None
            and threading.get_ident() == self._bg_worker_tid
        )
        if (not on_bg_worker) and getattr(self._tls, "write_depth", 0) > 0:
            raise RuntimeError(
                "Cannot call close() re-entrantly while a write operation is in progress on the same thread."
            )
        if on_bg_worker:
            # Invoked from __del__ inside the background worker itself: avoid self-join deadlock
            with self._ticket_cond:
                self._closing = True
                pool = self._bg_compact_pool
                self._bg_compact_pool = None
                self._ticket_cond.notify_all()
            if pool is not None:
                try:
                    pool.shutdown(wait=False)
                except Exception:
                    pass
            with self._writer_scope(allow_closing=True):
                if self._closed:
                    return
                with self._stats_lock:
                    self._closed = True
                    self._wal_attached = False
                try:
                    zero_bytearray(self._cached_scrypt_key)
                    self._cached_scrypt_key = None
                finally:
                    fd = self._wal_fd
                    lk = self._wal_lock_key
                    self._wal_fd = None
                    self._wal_lock_key = None
                    if fd is not None or lk is not None:
                        try:
                            release_exclusive_lock(fd, lk)
                        finally:
                            if fd is not None:
                                try:
                                    os.close(fd)
                                except OSError:
                                    pass
            return

        with self._close_lock:
            with self._ticket_cond:
                if self._closed and self._bg_compact_pool is None:
                    return
                self._closing = True
                pool = self._bg_compact_pool
                self._bg_compact_pool = None
                close_ticket = self._next_ticket
                self._next_ticket += 1
                self._ticket_cond.notify_all()
            try:
                if pool is not None:
                    try:
                        pool.shutdown(wait=True)
                    except Exception:
                        pass
            finally:
                with self._writer_scope(ticket=close_ticket, allow_closing=True):
                    if self._closed:
                        return
                    with self._stats_lock:
                        self._closed = True
                        self._wal_attached = False
                    try:
                        zero_bytearray(self._cached_scrypt_key)
                        self._cached_scrypt_key = None
                    finally:
                        fd = self._wal_fd
                        lk = self._wal_lock_key
                        self._wal_fd = None
                        self._wal_lock_key = None
                        if fd is not None or lk is not None:
                            try:
                                release_exclusive_lock(fd, lk)
                            finally:
                                if fd is not None:
                                    try:
                                        os.close(fd)
                                    except OSError:
                                        pass

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("RecallStore is closed.")

    def wal_stats(self) -> dict[str, Any]:
        """Return live write-ahead log (WAL) status, frame/byte counters, and GDPR shred state."""
        with self._stats_lock:
            tip = self._wal_tip_hash
            return {
                "wal_active": bool(self._wal_pending_frames > 0),
                "wal_attached": bool(self._wal_attached and not self._closed),
                "wal_pending_frames": int(self._wal_pending_frames),
                "wal_pending_bytes": int(self._wal_pending_bytes),
                "wal_pending_ops": int(self._wal_op_count),
                "wal_uncommitted_ops": int(len(self._pending_wal_ops)),
                "wal_uncompacted_deletes": int(self._wal_uncompacted_deletes),
                "gdpr_erasure_compacted": bool(self._wal_uncompacted_deletes == 0),
                "snapshot_epoch": int(self._snapshot_epoch),
                "tip_hash_hex": tip.hex() if tip is not None else None,
                "file_size": int(self._wal_valid_end_offset),
            }

    def add(
        self,
        items: list[str] | list[tuple[str, str]],
        metadata: list[dict[str, int | bool | str]] | None = None,
    ) -> list[int]:
        with self._writer_scope():
            return self._add_unlocked(items, metadata=metadata)

    def _add_unlocked(
        self,
        items: list[str] | list[tuple[str, str]],
        metadata: list[dict[str, int | bool | str]] | None = None,
    ) -> list[int]:
        self._require_open()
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

        cleaned_meta = self.metadata.validate_batch(len(items), metadata=metadata)
        # Validate UTF-8 encodability BEFORE mutating any plane (guards against lone surrogates).
        for v_s in vals_txt:
            v_s.encode("utf-8")
        if keys_txt is not vals_txt:
            for k_s in keys_txt:
                k_s.encode("utf-8")
        raw_keys = _encode_texts(self.embedder, keys_txt, is_query=False)
        if raw_keys.shape[-1] != self.key_dim:
            raise ValueError(f"Embedder dim ({raw_keys.shape[-1]}) != store key_dim ({self.key_dim}).")

        was_rabitq_none = self.rabitq is None
        was_calibrated = self._conformal_calibrated
        with self._search_lock:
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
            ivf_before = self.rabitq.ivf
            _rabitq_add_batch(self.rabitq, raw_keys, return_anchors=False)
            ivf_rebuilt = self.rabitq.ivf is not ivf_before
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
            with self._stats_lock:
                self.n_records += len(items)

        if self._wal_enabled:
            vec_codec, vec_payload = _encode_rabitq_wal_batch(
                self.rabitq,
                start,
                len(items),
                raw_keys,
                ivf_rebuilt=ivf_rebuilt,
            )
            abtt_init = (
                {"mu": self.rabitq.mu_key.numpy().copy(), "pcs": self.rabitq.pcs_key.numpy().copy()}
                if was_rabitq_none
                else None
            )
            conf_upd = (
                {
                    "tau_hi": float(self.rabitq.tau_hi),
                    "tau_lo": float(self.rabitq.tau_lo),
                    "delta_gap": float(self.rabitq.delta_gap),
                }
                if (self._conformal_calibrated and not was_calibrated)
                else None
            )
            with self._stats_lock:
                self._pending_wal_ops.append(
                    {
                        "op": WAL_OP_ADD,
                        "start_rid": start,
                        "mode": self.mode,
                        "vec_codec": vec_codec,
                        "vec_payload": vec_payload,
                        "vals_txt": list(vals_txt),
                        "keys_txt": list(keys_txt) if keys_txt != vals_txt else None,
                        "meta_rows": cleaned_meta,
                        "abtt_init": abtt_init,
                        "conformal": conf_upd,
                    }
                )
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
        with self._writer_scope():
            self._update_unlocked(record_id, new_content, metadata=metadata)

    def _update_unlocked(
        self,
        record_id: int,
        new_content: str | tuple[str, str],
        metadata: dict[str, int | bool | str] | None = None,
    ) -> None:
        self._require_open()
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
        clean_meta = self.metadata.validate_row_update(rid, metadata=metadata)
        # Validate UTF-8 encodability BEFORE mutating any plane (guards against lone surrogates).
        new_val.encode("utf-8")
        if new_key != new_val:
            new_key.encode("utf-8")
        # Preserve stored question embedding on bare-answer updates in mode="facts" (matching RecallMemory.update)
        should_update_routing = (self.mode == "documents") or isinstance(new_content, (tuple, list))
        new_emb = None
        if should_update_routing:
            # Encode BEFORE mutating vault so embedder errors cannot leave partial state!
            new_emb = _encode_texts(self.embedder, [new_key], is_query=False)
            if new_emb.shape[-1] != self.key_dim:
                raise ValueError(f"Embedder dim ({new_emb.shape[-1]}) != store key_dim ({self.key_dim}).")
        with self._search_lock:
            self.vault.update(rid, new_val)
            if should_update_routing and new_emb is not None:
                self.rabitq.update_row(rid, new_emb)
                if self.kbm25 is not None:
                    self.kbm25.update_row(rid, new_key)
                if self.lexbloom is not None:
                    self.lexbloom.update_row(rid, new_key)
            self.metadata.update_row(rid, metadata=metadata)
            with self._stats_lock:
                self.tombstones.discard(rid)

        if self._wal_enabled:
            if should_update_routing and new_emb is not None:
                vec_codec, vec_payload = _encode_rabitq_wal_row(self.rabitq, rid, new_emb)
            else:
                vec_codec, vec_payload = WAL_VEC_NONE, b""
            with self._stats_lock:
                self._pending_wal_ops.append(
                    {
                        "op": WAL_OP_UPDATE,
                        "rid": rid,
                        "has_routing": bool(should_update_routing),
                        "val_text": new_val,
                        "key_text": new_key if new_key != new_val else None,
                        "vec_codec": vec_codec,
                        "vec_payload": vec_payload,
                        "meta_row": clean_meta if clean_meta else None,
                    }
                )

    def rebuild_ivf(self, nlist: int | None = None, nprobe: int | None = None) -> None:
        """Build or compact the rotated-space IVF-RaBitQ cluster index without renumbering record IDs."""
        with self._writer_scope():
            self._require_open()
            if self.rabitq is not None:
                with self._search_lock:
                    self.rabitq.rebuild_ivf(nlist=nlist, nprobe=nprobe)
                if self._wal_enabled:
                    self._needs_compact = True

    def delete(self, record_id: int, shred: bool | None = None) -> None:
        """Erase `record_id` across all in-memory planes and queue persistence.

        On stores opened with `RecallStore.open()`, `shred=True` (or default `shred_on_delete=True`)
        compacts and physically removes deleted bytes on `commit()`. Pass `shred=False` (or
        `shred_on_delete=False` / `commit(shred_deletes=False)`) to append a sub-millisecond
        encrypted tombstone WAL frame (`gdpr_erasure_compacted=False` until `compact()`).
        """
        with self._writer_scope():
            self._delete_unlocked(record_id, shred=shred)

    def _delete_unlocked(self, record_id: int, shred: bool | None = None) -> None:
        self._require_open()
        rid = int(record_id)
        if rid < 0 or rid >= self.n_records:
            raise IndexError(f"record_id {rid} out of range [0, {self.n_records})")
        if rid in self.tombstones:
            return
        assert self.vault is not None and self.rabitq is not None
        with self._search_lock:
            self.vault.erase(rid)
            self.rabitq.erase_row(rid)
            if self.kbm25 is not None:
                self.kbm25.erase_row(rid)
            if self.lexbloom is not None:
                self.lexbloom.erase_row(rid)
            self.metadata.erase_row(rid)
            with self._stats_lock:
                self.tombstones.add(rid)
        if self._wal_enabled:
            with self._stats_lock:
                self._pending_wal_ops.append(
                    {
                        "op": WAL_OP_DELETE,
                        "rid": rid,
                        "want_shred": shred,
                    }
                )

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
        with self._search_lock:
            return self._search_unlocked(
                query,
                top_k=top_k,
                k_cand=k_cand,
                where=where,
                reranker=reranker,
                rerank_candidates=rerank_candidates,
            )

    def _search_unlocked(
        self,
        query: str,
        *,
        top_k: int = 5,
        k_cand: int = 64,
        where: dict[str, Any] | None = None,
        reranker: FastReranker | None = None,
        rerank_candidates: int = 16,
    ) -> list[SearchHit]:
        self._require_open()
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
        self._require_open()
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
        with self._stats_lock:
            wal_frames = int(self._wal_pending_frames)
            wal_bytes = int(self._wal_pending_bytes)
            wal_uncomp_del = int(self._wal_uncompacted_deletes)
            n_rec = int(self.n_records)
            n_tomb = len(self.tombstones)
        return {
            "backend": "zstd",
            "n_records": n_rec,
            "active_records": n_rec - n_tomb,
            "payload_encrypted_at_rest": enc,
            "keyed_blind_index": bool(self._is_keyed),
            "default_file_encryption": (
                "Per-file + per-bucket AES-256-GCM AEAD + Tier-2 BLAKE2b-256 manifest MAC + hash-chained per-frame AES-256-GCM WAL (passphrase wraps whole file in SRM2ENC v1)"
                if enc
                else "None (zstd compressed only; pass secret_key and/or passphrase to encrypt at rest)"
            ),
            "zero_pickle_safetensors": True,
            "wal_active": bool(wal_frames > 0),
            "wal_pending_frames": wal_frames,
            "wal_pending_bytes": wal_bytes,
            "wal_uncompacted_deletes": wal_uncomp_del,
            "gdpr_erasure_compacted": bool(wal_uncomp_del == 0),
            "threat_model": {
                "protects_against": [
                    "plaintext scraping and raw file-theft reads across both base archive and encrypted SRMW WAL frames (when secret_key or passphrase is set)",
                    "bucket swap, cross-file splicing, cross-compaction epoch replay, selective per-bucket rollback, WAL frame reorder/swap/deletion/downgrade, and header/index tampering (per-file salt + per-bucket AES-256-GCM + Tier-2 BLAKE2b-256 manifest MAC + hash-chained per-frame WAL subkeys with 112-byte AAD and Tier-2+3 inner_t2_mac)",
                    "silent WAL tail truncation or whole-file snapshot rollback when pinning CommitReceipt.tip_hash_hex externally via expected_tip_hash=",
                    "unauthenticated LexBloom dictionary probing (when secret_key is set)",
                    "pickle deserialization RCE and untrusted embedder remote code execution (zero-pickle safetensors v2 + embedder allowlist)",
                ],
                "does_not_protect_against": [
                    "query-access pattern observation (not ORAM)",
                    "approximate pairwise vector geometry and rotated IVF cluster centroids/assignments in Tier 2 (add passphrase for Tier 3)",
                    "frequency and co-occurrence analysis on deterministic keyed KeyedBM25 per-term df/postings, LexBloom bit densities, or hashed string metadata equality in Tier 2 (add passphrase for Tier 3)",
                    "compress-then-encrypt cross-slot length leakage inside shared buckets (use zstd_block_size=1 if mixing untrusted text with secrets)",
                    "uncompacted WAL frame count, ciphertext frame sizes, and commit cadence remain observable on disk until compact() (even in Tier 3)",
                    "tail truncation or whole-file snapshot rollback if CommitReceipt.tip_hash_hex is not pinned externally via expected_tip_hash=",
                    "physical removal of deleted payload bytes from the immutable base snapshot when using shred_on_delete=False or commit(shred_deletes=False) (gdpr_erasure_compacted=False until compact())",
                    "plaintext decompression if saved without both secret_key and passphrase",
                ],
            },
        }

    def _export_srm_v2(
        self,
        *,
        snapshot_epoch_override: int | None = None,
        wal_anchor_override: bytes | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        assert self.vault is not None
        omit_seeds = bool(self._is_keyed)
        tensors: dict[str, np.ndarray] = {}
        rq_meta: dict[str, Any] | None = None
        lex_meta: dict[str, Any] | None = None
        kbm25_meta: dict[str, Any] | None = None

        # Compact any pending KeyedBM25 delta under a brief search lock BEFORE spawning read-only export threads
        if self.kbm25 is not None and (
            self.kbm25._delta_postings
            or self.kbm25._n_superseded > 0
            or self.kbm25._compacted_n != self.kbm25.n_entries
        ):
            with self._search_lock:
                self.kbm25.compact()

        if self.n_records >= 256:
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
                f_vault = pool.submit(self.vault.export_tensors)
                f_rq = pool.submit(self.rabitq.export_tensors, omit_seeds) if self.rabitq is not None else None
                if self.kbm25 is not None:
                    f_lex = pool.submit(self.kbm25.export_tensors, omit_seeds)
                elif self.lexbloom is not None:
                    f_lex = pool.submit(self.lexbloom.export_tensors, omit_seeds)
                else:
                    f_lex = None
                vt, vmeta = f_vault.result()
                tensors.update(vt)
                if f_rq is not None:
                    rq_t, rq_meta = f_rq.result()
                    tensors.update(rq_t)
                if f_lex is not None:
                    if self.kbm25 is not None:
                        kt, kbm25_meta = f_lex.result()
                        tensors.update(kt)
                    else:
                        lt, lex_meta = f_lex.result()
                        tensors.update(lt)
        else:
            vt, vmeta = self.vault.export_tensors()
            tensors.update(vt)
            if self.rabitq is not None:
                rq_t, rq_meta = self.rabitq.export_tensors(omit_seed=omit_seeds)
                tensors.update(rq_t)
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

        ep_val = int(self._snapshot_epoch if snapshot_epoch_override is None else snapshot_epoch_override)
        wal_anchor_val = self._wal_anchor if wal_anchor_override is None else wal_anchor_override
        meta: dict[str, Any] = {
            "version": "1.2.0",
            "snapshot_epoch": ep_val,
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
        if self._ivf_nlist is not None:
            meta["ivf_nlist"] = int(self._ivf_nlist)
        if self._ivf_nprobe is not None:
            meta["ivf_nprobe"] = int(self._ivf_nprobe)
        if self._file_salt is not None:
            meta["file_salt_hex"] = self._file_salt.hex()
        else:
            meta["wal_anchor_hex"] = wal_anchor_val.hex()
        if self._key_check is not None:
            meta["key_check"] = self._key_check
        return tensors, meta

    def compact_background(
        self,
        *,
        passphrase: str | bytes | None = None,
    ) -> concurrent.futures.Future[CommitReceipt]:
        """Run full atomic snapshot compaction on a background worker while `search()` stays non-blocking.

        Returns a `concurrent.futures.Future[CommitReceipt]`. Mutations (`add`, `update`, `delete`,
        `commit`, `save`, `save_bytes`, `close`) strictly synchronize in true FIFO ticket order with
        queued background compactions so `CommitReceipt` and `expected_tip_hash` stay deterministic.
        """
        self._require_open()
        if self._wal_detached:
            raise BlockingIOError(
                "Store WAL handle was detached after a concurrent lock/replace conflict; reopen the store."
            )
        if self._path is None:
            raise RuntimeError("RecallStore is not bound to a file path. Open with RecallStore.open(path) or call save(path).")

        with self._ticket_cond:
            if self._closed or self._closing:
                raise RuntimeError("RecallStore is closed.")
            if self._bg_compact_pool is None:
                self._bg_compact_pool = concurrent.futures.ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="simeron-compact"
                )
            my_ticket = self._next_ticket
            self._next_ticket += 1
            cancelled = [False]

            def _bg_worker(t_id: int = my_ticket, cancel_flag: list[bool] = cancelled) -> CommitReceipt:
                if cancel_flag[0]:
                    raise RuntimeError("Background compaction submission was cancelled.")
                self._bg_worker_tid = threading.get_ident()
                with self._writer_scope(ticket=t_id, allow_closing=True):
                    return self._compact_unlocked(passphrase=passphrase)

            try:
                fut = self._bg_compact_pool.submit(_bg_worker)
            except Exception:
                # Mark orphaned work item cancelled BEFORE rolling back tail ticket so a later pool start skips it
                cancelled[0] = True
                self._next_ticket -= 1
                raise
            return fut

    def compact(
        self,
        *,
        passphrase: str | bytes | None = None,
        _external_before_replace: Callable[[], None] | None = None,
        _allow_passphrase_change: bool = False,
    ) -> CommitReceipt:
        """Atomically rewrite the base `.srm` snapshot (incrementing `snapshot_epoch`), fold all WAL
        frames, physically shred erased bytes, and restore a pure `safetensors` / `SRM2ENC\\x01` file.
        """
        with self._writer_scope():
            return self._compact_unlocked(
                passphrase=passphrase,
                _external_before_replace=_external_before_replace,
                _allow_passphrase_change=_allow_passphrase_change,
            )

    def _compact_unlocked(
        self,
        *,
        passphrase: str | bytes | None = None,
        _external_before_replace: Callable[[], None] | None = None,
        _allow_passphrase_change: bool = False,
    ) -> CommitReceipt:
        self._require_open()
        if self._wal_detached:
            raise BlockingIOError(
                "Store WAL handle was detached after a concurrent lock/replace conflict; reopen the store."
            )
        if self._path is None:
            raise RuntimeError("RecallStore is not bound to a file path. Open with RecallStore.open(path) or call save(path).")
        if self._loaded_srm2enc and self._cached_scrypt_key is None and passphrase is None:
            raise SRMSecurityError(
                "Compacting a Tier-3 SRM2ENC file loaded read-only requires `passphrase=...` "
                "(or open with `RecallStore.open(path, passphrase=...)`)."
            )
        if self._loaded_srm2enc and passphrase is not None and not _allow_passphrase_change:
            if (
                self._cached_scrypt_salt is None
                or self._cached_scrypt_params is None
                or self._scrypt_key_check is None
            ):
                raise SRMSecurityError("Missing Tier-3 scrypt verifier state for passphrase check.")
            sn, sr, sp = self._cached_scrypt_params
            chk_key = bytearray(_derive_aead_key(passphrase, self._cached_scrypt_salt, n=sn, r=sr, p=sp))
            try:
                if not hmac.compare_digest(
                    _compute_scrypt_key_check(chk_key, self._cached_scrypt_salt),
                    self._scrypt_key_check,
                ):
                    raise SRMSecurityError("Wrong passphrase for Tier-3 encrypted .srm file.")
            finally:
                zero_bytearray(chk_key)
        p = self._path
        next_epoch = self._snapshot_epoch + 1
        new_wal_anchor = os.urandom(16) if (not self._is_keyed and self._cached_scrypt_key is None and passphrase is None) else None
        tensors, meta = self._export_srm_v2(
            snapshot_epoch_override=next_epoch,
            wal_anchor_override=new_wal_anchor,
        )

        use_cached_key = self._cached_scrypt_key if passphrase is None else None
        use_cached_salt = self._cached_scrypt_salt if passphrase is None else None
        use_cached_params = self._cached_scrypt_params if passphrase is None else None

        had_fd = self._wal_fd is not None
        closed_for_replace = False
        tmp_fd: int | None = None
        tmp_lock_key: pathlib.Path | None = None
        own_tmp_lock = (not had_fd) and (_external_before_replace is None)

        if had_fd:
            assert self._wal_fd is not None
            st_open = os.fstat(self._wal_fd)
            if st_open.st_size != self._wal_valid_end_offset:
                raise SRMSecurityError(
                    f"Underlying .srm file size changed unexpectedly ({st_open.st_size} != {self._wal_valid_end_offset})."
                )
            if self._wal_inode is not None:
                cur_open_ino = _posix_inode_from_stat(st_open)
                if cur_open_ino is not None and cur_open_ino != self._wal_inode:
                    raise SRMSecurityError(
                        "Underlying .srm file was replaced by another writer (inode changed); reload before compacting."
                    )
                try:
                    st_path_open = os.stat(self._path)
                except FileNotFoundError as exc:
                    raise SRMSecurityError(
                        "Underlying .srm file was unlinked or replaced; reload before committing/compacting."
                    ) from exc
                path_open_ino = _posix_inode_from_stat(st_path_open)
                if path_open_ino is not None and path_open_ino != self._wal_inode:
                    raise SRMSecurityError(
                        "Underlying .srm file was unlinked or replaced; reload before committing/compacting."
                    )

        if own_tmp_lock:
            try:
                tmp_fd = os.open(str(p), os.O_RDWR | _O_BINARY)
            except FileNotFoundError as exc:
                raise SRMSecurityError(
                    "Underlying .srm file was unlinked or replaced; reload before committing/compacting."
                ) from exc
            try:
                tmp_lock_key = acquire_exclusive_lock(tmp_fd, p)
                st_tmp = os.fstat(tmp_fd)
                if st_tmp.st_size != self._wal_valid_end_offset:
                    raise SRMSecurityError(
                        f"Underlying .srm file size changed unexpectedly ({st_tmp.st_size} != {self._wal_valid_end_offset})."
                    )
                cur_ino = _posix_inode_from_stat(st_tmp)
                if self._wal_inode is not None and cur_ino is not None and cur_ino != self._wal_inode:
                    raise SRMSecurityError(
                        "Underlying .srm file was replaced by another writer (inode changed); reload before compacting."
                    )
                if cur_ino is not None:
                    st_path = os.stat(p)
                    if cur_ino != _posix_inode_from_stat(st_path):
                        raise SRMSecurityError(
                            "Underlying .srm file was replaced concurrently; reload before compacting."
                        )
            except Exception:
                release_exclusive_lock(tmp_fd, tmp_lock_key, keep_process_lock=False)
                if tmp_fd is not None:
                    try:
                        os.close(tmp_fd)
                    except OSError:
                        pass
                raise

        def _close_before_replace() -> None:
            nonlocal closed_for_replace, tmp_fd
            if _external_before_replace is not None:
                _external_before_replace()
            if tmp_fd is not None:
                release_exclusive_lock(tmp_fd, tmp_lock_key, keep_process_lock=True)
                os.close(tmp_fd)
                tmp_fd = None
            if self._wal_fd is not None:
                release_exclusive_lock(self._wal_fd, self._wal_lock_key, keep_process_lock=True)
                os.close(self._wal_fd)
                self._wal_fd = None
                closed_for_replace = True

        before_cb = _close_before_replace if (had_fd or own_tmp_lock or _external_before_replace is not None) else None
        info: dict[str, Any] | None = None
        reopen_exc: BaseException | None = None
        reopened_fd: int | None = None
        try:
            info = save_srm_v2(
                p,
                tensors=tensors,
                metadata=meta,
                passphrase=passphrase,
                mac_key=self._tier2_mac_key,
                snapshot_epoch=next_epoch,
                cached_scrypt_key=use_cached_key,
                cached_scrypt_salt=use_cached_salt,
                cached_scrypt_params=use_cached_params,
                before_replace=before_cb,
                return_info=True,
            )
        finally:
            if own_tmp_lock:
                release_exclusive_lock(tmp_fd, tmp_lock_key, keep_process_lock=False)
                if tmp_fd is not None:
                    try:
                        os.close(tmp_fd)
                    except OSError:
                        pass
                    tmp_fd = None
            if closed_for_replace:
                new_fd: int | None = None
                try:
                    new_fd = os.open(str(p), os.O_RDWR | _O_BINARY)
                    reacquire_os_lock(new_fd, p)
                    if sys.platform != "win32":
                        st_new = os.fstat(new_fd)
                        st_cur = os.stat(p)
                        new_ino = (int(st_new.st_dev), int(st_new.st_ino))
                        if new_ino != (int(st_cur.st_dev), int(st_cur.st_ino)):
                            raise BlockingIOError(
                                f"Store file was replaced concurrently during compact() lock re-acquisition: {p}"
                            )
                        expected_ino = info.get("file_inode") if info is not None else self._wal_inode
                        if expected_ino is not None and new_ino != expected_ino:
                            raise BlockingIOError(
                                f"Store file inode changed unexpectedly during compact() lock re-acquisition: {p}"
                            )
                    reopened_fd = new_fd
                    self._wal_fd = new_fd
                except Exception as exc:
                    if new_fd is not None:
                        try:
                            release_exclusive_lock(new_fd, self._wal_lock_key, keep_process_lock=False)
                        finally:
                            try:
                                os.close(new_fd)
                            except OSError:
                                pass
                    else:
                        release_exclusive_lock(None, self._wal_lock_key, keep_process_lock=False)
                    self._wal_fd = None
                    self._wal_lock_key = None
                    reopen_exc = exc

            if reopen_exc is not None:
                self._wal_detached = True
                if info is not None:
                    if info.get("scrypt_key") is not None:
                        if info.get("scrypt_salt") is not None:
                            self._scrypt_key_check = _compute_scrypt_key_check(info["scrypt_key"], info["scrypt_salt"])
                        if info["scrypt_key"] is not self._cached_scrypt_key:
                            zero_bytearray(info["scrypt_key"])
                    if passphrase is not None:
                        self._cached_scrypt_salt = info["scrypt_salt"]
                        self._cached_scrypt_params = info["scrypt_params"]
                        self._loaded_srm2enc = True
                    with self._stats_lock:
                        self._wal_attached = False
                        self._snapshot_epoch = int(info["snapshot_epoch"])
                        if new_wal_anchor is not None:
                            self._wal_anchor = new_wal_anchor
                        self._file_anchor_salt = info["file_anchor_salt"]
                        self._wal_tip_hash = info["base_h0"]
                        self._base_file_bytes = int(info["base_end"])
                        self._wal_valid_end_offset = int(info["file_size"])
                        self._wal_inode = info.get("file_inode")
                        self._wal_pending_frames = 0
                        self._wal_pending_bytes = 0
                        self._wal_op_count = 0
                        self._wal_uncompacted_deletes = 0
                        self._pending_wal_ops.clear()
                        self._needs_format_upgrade = False
                        self._needs_compact = False
                else:
                    with self._stats_lock:
                        self._wal_attached = False
                zero_bytearray(self._cached_scrypt_key)
                self._cached_scrypt_key = None
                raise reopen_exc

        assert info is not None
        if passphrase is not None and info.get("scrypt_key") is not None:
            if info.get("scrypt_salt") is not None:
                self._scrypt_key_check = _compute_scrypt_key_check(info["scrypt_key"], info["scrypt_salt"])
            if had_fd:
                zero_bytearray(self._cached_scrypt_key)
                self._cached_scrypt_key = info["scrypt_key"]
            else:
                zero_bytearray(info["scrypt_key"])
            self._cached_scrypt_salt = info["scrypt_salt"]
            self._cached_scrypt_params = info["scrypt_params"]
            self._loaded_srm2enc = True
        elif info.get("scrypt_key") is not None:
            if info.get("scrypt_salt") is not None:
                self._scrypt_key_check = _compute_scrypt_key_check(info["scrypt_key"], info["scrypt_salt"])
            if info["scrypt_key"] is not self._cached_scrypt_key:
                zero_bytearray(info["scrypt_key"])

        new_ino = (
            _posix_inode_from_stat(os.fstat(reopened_fd))
            if reopened_fd is not None
            else info.get("file_inode")
        )
        with self._stats_lock:
            self._snapshot_epoch = int(info["snapshot_epoch"])
            if new_wal_anchor is not None:
                self._wal_anchor = new_wal_anchor
            self._file_anchor_salt = info["file_anchor_salt"]
            self._wal_tip_hash = info["base_h0"]
            self._base_file_bytes = int(info["base_end"])
            self._wal_valid_end_offset = int(info["file_size"])
            self._wal_inode = new_ino
            self._wal_pending_frames = 0
            self._wal_pending_bytes = 0
            self._wal_op_count = 0
            self._wal_uncompacted_deletes = 0
            self._pending_wal_ops.clear()
            self._needs_format_upgrade = False
            self._needs_compact = False
            if had_fd:
                self._wal_attached = True
            ep_out = self._snapshot_epoch
            tip_hex_out = self._wal_tip_hash.hex()
            sz_out = self._wal_valid_end_offset

        return CommitReceipt(
            snapshot_epoch=ep_out,
            frame_seq=0,
            tip_hash_hex=tip_hex_out,
            file_size=sz_out,
            compacted=True,
        )

    def _commit_with_fd(
        self,
        fd: int,
        *,
        shred_deletes: bool | None = None,
        fsync: bool = True,
        temp_scrypt_key: bytearray | bytes | None = None,
        passphrase_for_compact: str | bytes | None = None,
        external_before_replace: Callable[[], None] | None = None,
    ) -> CommitReceipt:
        st_fd = os.fstat(fd)
        if st_fd.st_size != self._wal_valid_end_offset:
            raise SRMSecurityError(
                f"Underlying .srm file size changed unexpectedly ({st_fd.st_size} != {self._wal_valid_end_offset})."
            )
        if self._wal_inode is not None:
            cur_ino = _posix_inode_from_stat(st_fd)
            if cur_ino is not None and cur_ino != self._wal_inode:
                raise SRMSecurityError(
                    "Underlying .srm file was replaced by another writer (inode changed); reload before committing."
                )
            if self._path is not None:
                try:
                    st_path = os.stat(self._path)
                except FileNotFoundError as exc:
                    raise SRMSecurityError(
                        "Underlying .srm file was unlinked or replaced; reload before committing/compacting."
                    ) from exc
                path_ino = _posix_inode_from_stat(st_path)
                if path_ino is not None and path_ino != self._wal_inode:
                    raise SRMSecurityError(
                        "Underlying .srm file was unlinked or replaced; reload before committing/compacting."
                    )

        if self._needs_format_upgrade or self._needs_compact:
            return self.compact(
                passphrase=passphrase_for_compact,
                _external_before_replace=external_before_replace,
            )

        if not self._pending_wal_ops:
            if shred_deletes is True and self._wal_uncompacted_deletes > 0:
                return self.compact(
                    passphrase=passphrase_for_compact,
                    _external_before_replace=external_before_replace,
                )
            assert self._wal_tip_hash is not None
            return CommitReceipt(
                snapshot_epoch=self._snapshot_epoch,
                frame_seq=self._wal_pending_frames,
                tip_hash_hex=self._wal_tip_hash.hex(),
                file_size=self._wal_valid_end_offset,
                compacted=False,
            )

        pending_deletes = [op for op in self._pending_wal_ops if op["op"] == WAL_OP_DELETE]
        if pending_deletes:
            if shred_deletes is not None:
                want_shred = bool(shred_deletes)
            elif any(op.get("want_shred") is True for op in pending_deletes):
                want_shred = True
            elif all(op.get("want_shred") is False for op in pending_deletes):
                want_shred = False
            else:
                want_shred = bool(self._shred_on_delete)
        else:
            want_shred = bool(shred_deletes is True and self._wal_uncompacted_deletes > 0)

        if want_shred:
            return self.compact(
                passphrase=passphrase_for_compact,
                _external_before_replace=external_before_replace,
            )

        assert self._file_anchor_salt is not None and self._wal_tip_hash is not None
        eff_scrypt_key = temp_scrypt_key if temp_scrypt_key is not None else self._cached_scrypt_key
        wal_enc_k, wal_imk, sec_flags = derive_wal_keys(
            scrypt_key=eff_scrypt_key,
            t2_wal_enc_key=self._wal_t2_enc_key,
            t2_wal_inner_mac_key=self._wal_t2_inner_mac_key,
            file_anchor_salt=self._file_anchor_salt,
            snapshot_epoch=self._snapshot_epoch,
        )
        next_seq = self._wal_pending_frames + 1
        try:
            frame_bytes, next_hash = build_wal_frame(
                ops=self._pending_wal_ops,
                frame_seq=next_seq,
                file_anchor_salt=self._file_anchor_salt,
                snapshot_epoch=self._snapshot_epoch,
                prev_hash=self._wal_tip_hash,
                wal_enc_key=wal_enc_k,
                inner_t2_mac_key=wal_imk,
                base_security_flags=sec_flags,
            )
        except ValueError as exc:
            if "WAL frame size" in str(exc) and "compact instead" in str(exc) and self._auto_compact_ratio > 0.0:
                return self.compact(
                    passphrase=passphrase_for_compact,
                    _external_before_replace=external_before_replace,
                )
            raise

        next_ops = self._wal_op_count + len(self._pending_wal_ops)
        next_wal_bytes = self._wal_pending_bytes + len(frame_bytes)
        bytes_limit = max(262_144, int(self._auto_compact_ratio * self._base_file_bytes))
        if (
            (self._auto_compact_ops > 0 and next_ops >= self._auto_compact_ops)
            or (self._auto_compact_ratio > 0.0 and next_wal_bytes >= bytes_limit)
        ):
            return self.compact(
                passphrase=passphrase_for_compact,
                _external_before_replace=external_before_replace,
            )

        try:
            os.lseek(fd, self._wal_valid_end_offset, os.SEEK_SET)
            write_all_fd(fd, frame_bytes)
            if fsync:
                os.fsync(fd)
        except Exception:
            try:
                os.ftruncate(fd, self._wal_valid_end_offset)
                if fsync:
                    os.fsync(fd)
            except OSError:
                pass
            raise

        with self._stats_lock:
            self._wal_tip_hash = next_hash
            self._wal_valid_end_offset += len(frame_bytes)
            self._wal_pending_frames = next_seq
            self._wal_pending_bytes = next_wal_bytes
            self._wal_op_count = next_ops
            self._wal_uncompacted_deletes += len(pending_deletes)
            self._pending_wal_ops.clear()
            ep_out = self._snapshot_epoch
            seq_out = self._wal_pending_frames
            tip_hex_out = self._wal_tip_hash.hex()
            sz_out = self._wal_valid_end_offset

        return CommitReceipt(
            snapshot_epoch=ep_out,
            frame_seq=seq_out,
            tip_hash_hex=tip_hex_out,
            file_size=sz_out,
            compacted=False,
        )

    def commit(self, *, shred_deletes: bool | None = None, fsync: bool = True) -> CommitReceipt:
        """Append buffered mutations as a single hash-chained encrypted `SRMW` WAL frame (or compact).

        Returns a `CommitReceipt` with `tip_hash_hex` for optional external anti-truncation pinning.
        """
        with self._writer_scope():
            self._require_open()
            if self._wal_detached:
                raise BlockingIOError(
                    "Store WAL handle was detached after a concurrent lock/replace conflict; reopen the store."
                )
            if self._path is None or self._wal_fd is None:
                raise RuntimeError(
                    "RecallStore.commit() requires a store opened with `RecallStore.open(path)`."
                )
            return self._commit_with_fd(self._wal_fd, shred_deletes=shred_deletes, fsync=fsync)

    def save(
        self,
        path: str | pathlib.Path,
        passphrase: str | bytes | None = None,
        *,
        append: bool = False,
        compat_v10: bool = False,
        shred_deletes: bool | None = None,
    ) -> CommitReceipt | None:
        """Save a compacted `.srm` v2 snapshot (`append=False`) or append an encrypted WAL frame (`append=True`)."""
        with self._writer_scope():
            return self._save_unlocked(
                path,
                passphrase=passphrase,
                append=append,
                compat_v10=compat_v10,
                shred_deletes=shred_deletes,
            )

    def _save_unlocked(
        self,
        path: str | pathlib.Path,
        passphrase: str | bytes | None = None,
        *,
        append: bool = False,
        compat_v10: bool = False,
        shred_deletes: bool | None = None,
    ) -> CommitReceipt | None:
        self._require_open()
        p = pathlib.Path(path)

        if append:
            if compat_v10:
                raise ValueError("compat_v10=True cannot be combined with append=True (SRM2ENC v0 does not support WAL).")
            if self._wal_detached:
                raise BlockingIOError(
                    "Store WAL handle was detached after a concurrent lock/replace conflict; reopen the store."
                )
            if self._wal_fd is not None:
                if self._path is None or p.resolve() != self._path.resolve():
                    raise RuntimeError(
                        "Cannot save(..., append=True) to a different path while a store is open via "
                        "RecallStore.open(); close() first or pass append=False."
                    )
                if passphrase is not None:
                    if not self._loaded_srm2enc:
                        raise SRMSecurityError(
                            "Cannot pass `passphrase` when appending to an unencrypted/Tier-2 .srm file."
                        )
                    assert self._cached_scrypt_salt is not None and self._cached_scrypt_params is not None
                    sn, sr, sp = self._cached_scrypt_params
                    chk_key = bytearray(_derive_aead_key(passphrase, self._cached_scrypt_salt, n=sn, r=sr, p=sp))
                    try:
                        if self._scrypt_key_check is None or not hmac.compare_digest(
                            _compute_scrypt_key_check(chk_key, self._cached_scrypt_salt),
                            self._scrypt_key_check,
                        ):
                            raise SRMSecurityError("Wrong passphrase for Tier-3 encrypted .srm file.")
                    finally:
                        zero_bytearray(chk_key)
                return self.commit(shred_deletes=shred_deletes)
            if self._path is not None:
                if (not self._wal_enabled) or p.resolve() != self._path.resolve():
                    raise RuntimeError(
                        "save(..., append=True) requires a store opened via RecallStore.open() or loaded via RecallStore.load() from the same path."
                    )
                if not p.exists():
                    raise SRMSecurityError(
                        f"Underlying .srm file was removed from disk ({p}); reload or call save(..., append=False)."
                    )
            elif not p.exists():
                tensors, meta = self._export_srm_v2()
                info = save_srm_v2(
                    p,
                    tensors=tensors,
                    metadata=meta,
                    passphrase=passphrase,
                    mac_key=self._tier2_mac_key,
                    snapshot_epoch=self._snapshot_epoch,
                    return_info=True,
                )
                assert info is not None
                if info.get("scrypt_key") is not None and info.get("scrypt_salt") is not None:
                    self._scrypt_key_check = _compute_scrypt_key_check(info["scrypt_key"], info["scrypt_salt"])
                else:
                    self._scrypt_key_check = None
                zero_bytearray(info.get("scrypt_key"))
                with self._stats_lock:
                    self._path = p
                    self._wal_enabled = True
                    self._file_anchor_salt = info["file_anchor_salt"]
                    self._wal_tip_hash = info["base_h0"]
                    self._base_file_bytes = int(info["base_end"])
                    self._wal_valid_end_offset = int(info["file_size"])
                    self._wal_inode = info.get("file_inode")
                    self._wal_pending_frames = 0
                    self._wal_pending_bytes = 0
                    self._wal_op_count = 0
                    self._wal_uncompacted_deletes = 0
                    self._pending_wal_ops.clear()
                    self._needs_format_upgrade = False
                    self._needs_compact = False
                    self._loaded_srm2enc = passphrase is not None
                    self._cached_scrypt_salt = info["scrypt_salt"]
                    self._cached_scrypt_params = info["scrypt_params"]
                    ep_new = self._snapshot_epoch
                    tip_new = self._wal_tip_hash.hex()
                    sz_new = self._wal_valid_end_offset
                return CommitReceipt(
                    snapshot_epoch=ep_new,
                    frame_seq=0,
                    tip_hash_hex=tip_new,
                    file_size=sz_new,
                    compacted=True,
                )
            else:
                raise RuntimeError(
                    "save(..., append=True) requires a store opened via RecallStore.open() or loaded via RecallStore.load() from the same path."
                )
            temp_key: bytearray | None = None
            if self._loaded_srm2enc:
                if passphrase is None:
                    raise SRMSecurityError("Appending to a Tier-3 SRM2ENC file requires `passphrase=...` (or use RecallStore.open()).")
                assert self._cached_scrypt_salt is not None and self._cached_scrypt_params is not None
                sn, sr, sp = self._cached_scrypt_params
                temp_key = bytearray(_derive_aead_key(passphrase, self._cached_scrypt_salt, n=sn, r=sr, p=sp))
                if self._scrypt_key_check is None or not hmac.compare_digest(
                    _compute_scrypt_key_check(temp_key, self._cached_scrypt_salt),
                    self._scrypt_key_check,
                ):
                    zero_bytearray(temp_key)
                    raise SRMSecurityError("Wrong passphrase for Tier-3 encrypted .srm file.")
            elif passphrase is not None:
                raise SRMSecurityError("Cannot pass `passphrase` when appending to an unencrypted/Tier-2 .srm file.")
            tmp_fd: int | None = None
            lock_key: pathlib.Path | None = None

            def _close_tmp_before_replace() -> None:
                nonlocal tmp_fd
                if tmp_fd is not None:
                    release_exclusive_lock(tmp_fd, lock_key, keep_process_lock=True)
                    os.close(tmp_fd)
                    tmp_fd = None

            try:
                tmp_fd = os.open(str(p), os.O_RDWR | _O_BINARY)
                lock_key = acquire_exclusive_lock(tmp_fd, p)
                if sys.platform != "win32":
                    st_tfd = os.fstat(tmp_fd)
                    st_cur = os.stat(p)
                    if (st_tfd.st_dev, st_tfd.st_ino) != (st_cur.st_dev, st_cur.st_ino):
                        raise SRMSecurityError(
                            "Underlying .srm file was replaced concurrently; reload before appending."
                        )
                return self._commit_with_fd(
                    tmp_fd,
                    shred_deletes=shred_deletes,
                    fsync=True,
                    temp_scrypt_key=temp_key,
                    passphrase_for_compact=passphrase,
                    external_before_replace=_close_tmp_before_replace,
                )
            finally:
                zero_bytearray(temp_key)
                release_exclusive_lock(tmp_fd, lock_key, keep_process_lock=False)
                if tmp_fd is not None:
                    os.close(tmp_fd)

        # Full compacted save (`append=False`)
        if self._path is not None and p.resolve() == self._path.resolve():
            if self._wal_detached:
                raise BlockingIOError(
                    "Store WAL handle was detached after a concurrent lock/replace conflict; reopen the store."
                )
            if self._wal_fd is not None:
                if compat_v10:
                    raise RuntimeError(
                        "Cannot save(..., compat_v10=True) over an actively open store; "
                        "close() first or save to a different path."
                    )
                self.compact(passphrase=passphrase, _allow_passphrase_change=True)
                return None
            # Overwriting the bound path of a read-only `load()`ed store (`_wal_fd is None`)
            if self._loaded_srm2enc and passphrase is None:
                raise SRMSecurityError(
                    "Refusing to overwrite a Tier-3 encrypted .srm file without a passphrase; "
                    "pass passphrase=... or save to a new path."
                )
            next_epoch = self._snapshot_epoch + 1
            new_wal_anchor = os.urandom(16) if (not self._is_keyed and passphrase is None) else None
            tensors, meta = self._export_srm_v2(
                snapshot_epoch_override=next_epoch,
                wal_anchor_override=new_wal_anchor,
            )
            tmp_fd_ov: int | None = None
            lock_key_ov: pathlib.Path | None = None

            def _close_ov_before_replace() -> None:
                nonlocal tmp_fd_ov
                if tmp_fd_ov is not None:
                    release_exclusive_lock(tmp_fd_ov, lock_key_ov, keep_process_lock=True)
                    os.close(tmp_fd_ov)
                    tmp_fd_ov = None

            try:
                if p.exists():
                    tmp_fd_ov = os.open(str(p), os.O_RDWR | _O_BINARY)
                    lock_key_ov = acquire_exclusive_lock(tmp_fd_ov, p)
                info = save_srm_v2(
                    p,
                    tensors=tensors,
                    metadata=meta,
                    passphrase=passphrase,
                    mac_key=self._tier2_mac_key,
                    snapshot_epoch=next_epoch,
                    compat_v10=compat_v10,
                    before_replace=_close_ov_before_replace if tmp_fd_ov is not None else None,
                    return_info=True,
                )
            finally:
                release_exclusive_lock(tmp_fd_ov, lock_key_ov, keep_process_lock=False)
                if tmp_fd_ov is not None:
                    try:
                        os.close(tmp_fd_ov)
                    except OSError:
                        pass

            assert info is not None
            if info.get("scrypt_key") is not None and info.get("scrypt_salt") is not None:
                self._scrypt_key_check = _compute_scrypt_key_check(info["scrypt_key"], info["scrypt_salt"])
            else:
                self._scrypt_key_check = None
            zero_bytearray(info.get("scrypt_key"))
            with self._stats_lock:
                self._cached_scrypt_salt = info["scrypt_salt"]
                self._cached_scrypt_params = info["scrypt_params"]
                self._loaded_srm2enc = passphrase is not None
                self._snapshot_epoch = int(info["snapshot_epoch"])
                if new_wal_anchor is not None:
                    self._wal_anchor = new_wal_anchor
                self._file_anchor_salt = info["file_anchor_salt"]
                self._wal_tip_hash = info["base_h0"]
                self._base_file_bytes = int(info["base_end"])
                self._wal_valid_end_offset = int(info["file_size"])
                self._wal_inode = info.get("file_inode")
                self._wal_pending_frames = 0
                self._wal_pending_bytes = 0
                self._wal_op_count = 0
                self._wal_uncompacted_deletes = 0
                self._pending_wal_ops.clear()
                self._needs_format_upgrade = bool(compat_v10 and passphrase is not None)
                self._needs_compact = False
            return None

        tensors, meta = self._export_srm_v2()
        tmp_fd_ext: int | None = None
        lock_key_ext: pathlib.Path | None = None

        def _close_ext_before_replace() -> None:
            nonlocal tmp_fd_ext
            if tmp_fd_ext is not None:
                release_exclusive_lock(tmp_fd_ext, lock_key_ext, keep_process_lock=True)
                os.close(tmp_fd_ext)
                tmp_fd_ext = None

        try:
            if p.exists():
                try:
                    tmp_fd_ext = os.open(str(p), os.O_RDWR | _O_BINARY)
                except FileNotFoundError:
                    tmp_fd_ext = None
                if tmp_fd_ext is not None:
                    lock_key_ext = acquire_exclusive_lock(tmp_fd_ext, p)
            save_srm_v2(
                p,
                tensors=tensors,
                metadata=meta,
                passphrase=passphrase,
                mac_key=self._tier2_mac_key,
                snapshot_epoch=self._snapshot_epoch,
                compat_v10=compat_v10,
                before_replace=_close_ext_before_replace if tmp_fd_ext is not None else None,
            )
        finally:
            release_exclusive_lock(tmp_fd_ext, lock_key_ext, keep_process_lock=False)
            if tmp_fd_ext is not None:
                try:
                    os.close(tmp_fd_ext)
                except OSError:
                    pass
        return None

    def save_bytes(self, passphrase: str | bytes | None = None, *, compat_v10: bool = False) -> bytes:
        with self._writer_scope():
            self._require_open()
            tensors, meta = self._export_srm_v2()
            return save_srm_v2_bytes(
                tensors=tensors,
                metadata=meta,
                passphrase=passphrase,
                mac_key=self._tier2_mac_key,
                snapshot_epoch=self._snapshot_epoch,
                compat_v10=compat_v10,
            )

    @classmethod
    def inspect(
        cls,
        path: str | pathlib.Path,
        passphrase: str | bytes | None = None,
        *,
        secret_key: bytes | str | None = None,
        recover_torn_tail: bool = False,
    ) -> dict[str, Any]:
        """Inspect a `.srm` v2 file's header, WAL status, size, embedder, and encryption status without loading any model."""
        p = pathlib.Path(path)
        fmt, tensors, meta, env = load_srm_v2(
            p,
            passphrase=passphrase,
            allow_unsafe_legacy_pickle=False,
            metadata_only=(secret_key is None),
            return_envelope=True,
            recover_torn_tail=recover_torn_tail,
        )
        try:
            if not isinstance(meta, dict):
                raise SRMSecurityError("Invalid .srm metadata root (expected dict).")
            vmeta = meta.get("vault") if isinstance(meta.get("vault"), dict) else {}
            rqmeta = meta.get("rabitq") if isinstance(meta.get("rabitq"), dict) else {}
            base_n_records = int(meta.get("n_records", 0))
            is_keyed = bool(meta.get("keyed", False))
            has_t3 = bool(env.get("srm2enc", False))

            derived: dict[str, Any] | None = None
            tier2_mac_verified = False
            if is_keyed and secret_key is not None:
                fs_hex = meta.get("file_salt_hex")
                try:
                    fs_b = bytes.fromhex(str(fs_hex)) if fs_hex is not None else None
                except ValueError as exc:
                    raise SRMSecurityError("Malformed file_salt_hex in .srm header.") from exc
                derived = derive_secret_params(secret_key, file_salt=fs_b)
                if not verify_key_check_tag(derived["key_check"], meta.get("key_check", "")):
                    raise SRMSecurityError("Invalid secret_key for this .srm checkpoint.")
                if not verify_srm_v2_mac(
                    derived["tier2_mac_key"], tensors, env.get("srm_meta_json"), env.get("srm_mac")
                ):
                    raise SRMSecurityError("Tier-2 manifest MAC verification failed: .srm file was tampered with.")
                tier2_mac_verified = True
            elif (not is_keyed) and secret_key is not None:
                raise SRMSecurityError("This .srm file was saved unkeyed; omit secret_key when inspecting.")

            wal_pending_frames = 0
            wal_pending_bytes = 0
            wal_uncompacted_deletes: int | None = 0
            tip_hash_hex = env["base_h0"].hex()
            eff_n_records = base_n_records
            headers_only = False

            if env.get("has_wal_bytes"):
                if is_keyed:
                    if derived is not None:
                        wal_enc_k, wal_imk, sec_flags = derive_wal_keys(
                            scrypt_key=env.get("scrypt_key"),
                            t2_wal_enc_key=derived["wal_enc_key"],
                            t2_wal_inner_mac_key=derived["wal_inner_mac_key"],
                            file_anchor_salt=env["file_anchor_salt"],
                            snapshot_epoch=int(env["snapshot_epoch"]),
                        )
                        headers_only = False
                    else:
                        sec_flags = WAL_FLAG_ENCRYPTED | WAL_FLAG_TIER2
                        if has_t3:
                            sec_flags |= WAL_FLAG_TIER3 | WAL_FLAG_INNER_T2_MAC
                        wal_enc_k, wal_imk = None, None
                        headers_only = True
                else:
                    wal_enc_k, wal_imk, sec_flags = derive_wal_keys(
                        scrypt_key=env.get("scrypt_key"),
                        t2_wal_enc_key=None,
                        t2_wal_inner_mac_key=None,
                        file_anchor_salt=env["file_anchor_salt"],
                        snapshot_epoch=int(env["snapshot_epoch"]),
                    )
                    headers_only = False

                wal_res = read_wal_frames(
                    p,
                    start_offset=int(env["base_end"]),
                    file_size=int(env["file_size"]),
                    file_anchor_salt=env["file_anchor_salt"],
                    snapshot_epoch=int(env["snapshot_epoch"]),
                    base_h0=env["base_h0"],
                    wal_enc_key=wal_enc_k,
                    inner_t2_mac_key=wal_imk,
                    expected_security_flags=sec_flags,
                    recover_torn_tail=recover_torn_tail,
                    headers_only=headers_only,
                )
                wal_pending_frames = wal_res.frame_count
                wal_pending_bytes = wal_res.wal_bytes
                wal_uncompacted_deletes = wal_res.uncompacted_deletes
                tip_hash_hex = wal_res.tip_hash.hex()
                if not headers_only:
                    for op in wal_res.ops:
                        if op["op"] == WAL_OP_ADD:
                            eff_n_records += int(op["count"])

            gdpr_compacted: bool | None = (
                (wal_uncompacted_deletes == 0) if wal_uncompacted_deletes is not None else None
            )
            n_records_includes_wal = not (headers_only and wal_pending_frames > 0)
            return {
                "file": str(p),
                "size_mib": round(int(env["file_size"]) / 1048576.0, 3),
                "format": fmt,
                "version": meta.get("version"),
                "snapshot_epoch": int(env.get("snapshot_epoch", 1)),
                "backend": meta.get("backend", "1bit"),
                "mode": meta.get("mode"),
                "n_records": eff_n_records,
                "n_records_includes_wal": n_records_includes_wal,
                "embedder_id": meta.get("embedder_id"),
                "key_dim": int(meta.get("key_dim", (meta.get("bank") or {}).get("key_dim", 0))),
                "key_bits": meta.get("key_bits"),
                "has_ivf": bool(rqmeta.get("ivf")),
                "keyed": is_keyed,
                "vault_encrypted": bool(vmeta.get("encrypted", False)),
                "srm2enc_encrypted": has_t3,
                "srm2enc_version": env.get("srm2enc_version"),
                "tier2_authenticated": bool(env.get("srm_mac")),
                "tier2_mac_verified": tier2_mac_verified,
                "wal_active": bool(wal_pending_frames > 0),
                "wal_pending_frames": int(wal_pending_frames),
                "wal_pending_bytes": int(wal_pending_bytes),
                "wal_uncompacted_deletes": wal_uncompacted_deletes,
                "gdpr_erasure_compacted": gdpr_compacted,
                "tip_hash_hex": tip_hash_hex,
                "metadata_cols": list(meta.get("metadata_cols") or []),
            }
        finally:
            zero_bytearray(env.get("scrypt_key"))

    @classmethod
    def _load_impl(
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
        recover_torn_tail: bool = False,
        expected_tip_hash: str | None = None,
        keep_scrypt_key: bool = False,
    ) -> tuple["RecallStore", int]:
        p = pathlib.Path(path)
        fmt, tensors, meta, env = load_srm_v2(
            p,
            passphrase=passphrase,
            allow_unsafe_legacy_pickle=False,
            return_envelope=True,
            recover_torn_tail=recover_torn_tail,
        )
        transferred_scrypt_key = False
        try:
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
            elif secret_key is not None:
                raise SRMSecurityError("This .srm file was saved unkeyed; omit secret_key when loading.")

            # Authenticate Tier-2 manifest MAC & validate full schema BEFORE spawning any QR/worker pool!
            if is_keyed:
                assert derived is not None
                saved_mac = env.get("srm_mac")
                if not verify_srm_v2_mac(
                    derived["tier2_mac_key"], tensors, env.get("srm_meta_json"), saved_mac
                ):
                    raise SRMSecurityError("Tier-2 manifest MAC verification failed: .srm file was tampered with.")

            _validate_srm_v2_payload(tensors, meta)
            if str(meta.get("backend", "1bit")) != "zstd":
                raise ValueError(
                    "RecallStore loads model-agnostic `backend='zstd'` .srm files. "
                    "Use `RecallMemory.load(...)` with the matching Hugging Face LLM for `backend='1bit'` files."
                )

            dev = device or _detect_default_device()
            saved_emb_id = str(meta.get("embedder_id") or "BAAI/bge-large-en-v1.5")
            # Run O(1) embedder allowlist & mismatch checks BEFORE launching QR worker pool
            if embedder is None:
                if (not allow_arbitrary_embedder) and saved_emb_id not in SAFE_EMBEDDER_ALLOWLIST:
                    raise SRMSecurityError(
                        f"Refusing to auto-download untrusted embedder_id {saved_emb_id!r} from .srm header. "
                        "Pass an explicit `embedder=...` object or `allow_arbitrary_embedder=True` if you trust this file."
                    )
            elif strict_embedder_check:
                cur_id = getattr(embedder, "model_id", None)
                if cur_id and saved_emb_id != "custom" and cur_id != saved_emb_id:
                    raise ValueError(f"Embedder mismatch: checkpoint uses {saved_emb_id!r}, got {cur_id!r}.")

            # Authenticate and decode WAL frames BEFORE spawning QR / worker pool (blocks pre-WAL QR DoS!)
            wal_enc_k, wal_imk, wal_sec_flags = derive_wal_keys(
                scrypt_key=env.get("scrypt_key"),
                t2_wal_enc_key=derived["wal_enc_key"] if derived is not None else None,
                t2_wal_inner_mac_key=derived["wal_inner_mac_key"] if derived is not None else None,
                file_anchor_salt=env["file_anchor_salt"],
                snapshot_epoch=int(env["snapshot_epoch"]),
            )
            wal_res = read_wal_frames(
                p,
                start_offset=int(env["base_end"]),
                file_size=int(env["file_size"]),
                file_anchor_salt=env["file_anchor_salt"],
                snapshot_epoch=int(env["snapshot_epoch"]),
                base_h0=env["base_h0"],
                wal_enc_key=wal_enc_k,
                inner_t2_mac_key=wal_imk,
                expected_security_flags=wal_sec_flags,
                recover_torn_tail=recover_torn_tail,
                expected_tip_hash=expected_tip_hash,
            )

            rq_meta = meta.get("rabitq")
            rq_seed = int(derived["rabitq_seed"]) if derived else int((rq_meta or {}).get("seed", 777))
            load_pool = concurrent.futures.ThreadPoolExecutor(max_workers=4, thread_name_prefix="simeron-load")
            q_future: concurrent.futures.Future[tuple[np.ndarray, np.ndarray]] | None = None
            try:
                if rq_meta is not None:
                    q_future = load_pool.submit(_build_haar_rotation, int(rq_meta["d_key"]), int(rq_seed))

                if embedder is None:
                    emb_kw_l: dict[str, Any] = {"device": dev, "truncate_dim": int(meta["key_dim"])}
                    if trust_remote_code:
                        emb_kw_l["trust_remote_code"] = True
                    embedder = UniversalEmbedder(saved_emb_id, **emb_kw_l)

                lex_meta = meta.get("lexbloom")
                kbm25_meta = meta.get("kbm25")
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
                    ivf_nlist=int(meta["ivf_nlist"]) if meta.get("ivf_nlist") is not None else None,
                    ivf_nprobe=int(meta["ivf_nprobe"]) if meta.get("ivf_nprobe") is not None else None,
                    _skip_vault_init=True,
                    _file_salt=file_salt,
                )
                obj._is_keyed = is_keyed
                obj._file_salt = file_salt
                obj._key_check = meta.get("key_check")
                obj._tier2_mac_key = bytes(derived["tier2_mac_key"]) if derived else None
                obj._wal_t2_enc_key = bytes(derived["wal_enc_key"]) if derived else None
                obj._wal_t2_inner_mac_key = bytes(derived["wal_inner_mac_key"]) if derived else None

                wal_add_hint = _safe_wal_add_hint(
                    wal_res.ops, int(meta["n_records"]), int(meta["key_dim"]), rq_meta=rq_meta
                )
                f_vault = load_pool.submit(EncryptedZstdVault.from_tensors, tensors, vmeta, vkey)
                f_lex: concurrent.futures.Future[Any] | None = None
                if kbm25_meta is not None:
                    f_lex = load_pool.submit(KeyedBM25.from_tensors, tensors, kbm25_meta, kbm25_salt, device=dev)
                elif lex_meta is not None and ("lexbloom.bitsliced_zstd" in tensors or "lexbloom.packed" in tensors):
                    f_lex = load_pool.submit(
                        ZeroPlaintextLexBloom.from_tensors,
                        tensors,
                        lex_meta,
                        device=dev,
                        salt_override=lex_salt,
                        n_records=int(meta["n_records"]),
                    )
                f_meta = load_pool.submit(
                    ColumnarMetadataStore.from_tensors,
                    tensors,
                    meta.get("metadata_cols", []),
                    n_records=int(meta["n_records"]),
                    str_salt=meta_salt,
                )

                obj.rabitq = (
                    ConformalRaBitQ.from_tensors(
                        tensors,
                        rq_meta,
                        device=dev,
                        seed_override=rq_seed,
                        Q_future=q_future,
                        extra_capacity=wal_add_hint,
                        ivf_nlist=obj._ivf_nlist,
                        ivf_nprobe=obj._ivf_nprobe,
                    )
                    if rq_meta
                    else None
                )
                obj.vault = f_vault.result()
                if kbm25_meta is not None:
                    assert f_lex is not None
                    obj.kbm25 = f_lex.result()
                    obj.lexbloom = None
                elif lex_meta is not None and ("lexbloom.bitsliced_zstd" in tensors or "lexbloom.packed" in tensors):
                    assert f_lex is not None
                    obj.lexbloom = f_lex.result()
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
                obj.metadata = f_meta.result()
            finally:
                load_pool.shutdown(wait=True)

            # Replay authenticated WAL operations onto the base archive
            if wal_res.ops:
                _replay_wal_ops_zstd(obj, wal_res.ops)

            obj._path = p
            obj._wal_enabled = True
            obj._snapshot_epoch = int(env["snapshot_epoch"])
            obj._file_anchor_salt = env["file_anchor_salt"]
            if not is_keyed:
                obj._wal_anchor = env["file_anchor_salt"]
            obj._wal_tip_hash = wal_res.tip_hash
            obj._base_file_bytes = int(env["base_end"])
            obj._wal_valid_end_offset = int(wal_res.valid_end_offset)
            obj._wal_inode = env.get("file_inode")
            obj._wal_pending_frames = int(wal_res.frame_count)
            obj._wal_pending_bytes = int(wal_res.wal_bytes)
            obj._wal_op_count = int(wal_res.op_count or 0)
            obj._wal_uncompacted_deletes = int(wal_res.uncompacted_deletes or 0)
            obj._loaded_srm2enc = bool(env.get("srm2enc", False))
            obj._cached_scrypt_salt = env.get("scrypt_salt")
            obj._cached_scrypt_params = env.get("scrypt_params")
            if env.get("scrypt_key") is not None and env.get("scrypt_salt") is not None:
                obj._scrypt_key_check = _compute_scrypt_key_check(env["scrypt_key"], env["scrypt_salt"])
            else:
                obj._scrypt_key_check = None
            obj._needs_format_upgrade = env.get("srm2enc_version") == 0
            obj._needs_compact = False
            if keep_scrypt_key and env.get("scrypt_key") is not None:
                obj._cached_scrypt_key = env["scrypt_key"]
                transferred_scrypt_key = True

            return obj, int(wal_res.torn_tail_bytes)
        finally:
            if not transferred_scrypt_key:
                zero_bytearray(env.get("scrypt_key"))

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
        recover_torn_tail: bool = False,
        expected_tip_hash: str | None = None,
    ) -> "RecallStore":
        """Load any `.srm` v2 `backend="zstd"` checkpoint (including WAL-appended files) read-only."""
        obj, _ = cls._load_impl(
            path,
            embedder=embedder,
            device=device,
            secret_key=secret_key,
            passphrase=passphrase,
            strict_embedder_check=strict_embedder_check,
            trust_remote_code=trust_remote_code,
            allow_arbitrary_embedder=allow_arbitrary_embedder,
            recover_torn_tail=recover_torn_tail,
            expected_tip_hash=expected_tip_hash,
            keep_scrypt_key=False,
        )
        return obj

    @classmethod
    def open(
        cls,
        path: str | pathlib.Path,
        *,
        embedder: Any = None,
        embedder_id: str | None = None,
        key_dim: int | None = None,
        mode: str = "documents",
        key_bits: int | None = None,
        device: str | None = None,
        secret_key: bytes | str | None = None,
        passphrase: str | bytes | None = None,
        strict_embedder_check: bool = True,
        trust_remote_code: bool = False,
        allow_arbitrary_embedder: bool = False,
        truncate_dim: int | None = None,
        recover_torn_tail: bool = False,
        expected_tip_hash: str | None = None,
        auto_compact_ops: int = 256,
        auto_compact_ratio: float = 0.25,
        shred_on_delete: bool = True,
        **kwargs: Any,
    ) -> "RecallStore":
        """Open (or create) a `.srm` v2 store with an exclusive writer lock and single-file encrypted WAL.

        Use as a context manager (`with RecallStore.open(path, ...) as store:`) or call `store.close()`
        when finished so cached key material is zeroed and the exclusive file lock is released.
        """
        p = pathlib.Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)

        # Atomic exclusive creation if the file does not exist yet
        created_new = False
        prelocked_existing = False
        fd: int | None = None
        lock_key: pathlib.Path | None = None
        if not p.exists():
            if expected_tip_hash is not None:
                raise SRMSecurityError(
                    "Cannot open a brand-new .srm file with expected_tip_hash set (expected an existing file)."
                )
            import tempfile as _tempfile

            if not _PREFER_CLOSE_BEFORE_LINK:
                # POSIX path: stage into a private 0o600 temp file, initialize & lock BEFORE atomic
                # os.link(tmp, p) so no concurrent caller can ever observe a 0-byte file or win the lock first.
                tmp_fd_c, tmp_name_c = _tempfile.mkstemp(dir=str(p.parent), prefix=f".{p.name}.init.", suffix=".tmp")
                info_new: dict[str, Any] | None = None
                obj_new: RecallStore | None = None
                fd_owned_new = False
                linked_p = False
                try:
                    try:
                        os.chmod(tmp_name_c, 0o600)
                    except OSError:
                        pass
                    lock_key = acquire_exclusive_lock(tmp_fd_c, p)
                    obj_new = cls(
                        embedder=embedder,
                        key_dim=key_dim,
                        mode=mode,
                        key_bits=key_bits,
                        device=device,
                        secret_key=secret_key,
                        embedder_id=embedder_id,
                        truncate_dim=truncate_dim,
                        trust_remote_code=trust_remote_code,
                        **kwargs,
                    )
                    tensors, meta = obj_new._export_srm_v2()
                    dup_fd = os.dup(tmp_fd_c)
                    with os.fdopen(dup_fd, "wb") as f_init:
                        info_new = _stream_save_to_fileobj(
                            f_init,
                            tensors=tensors,
                            metadata=meta,
                            passphrase=passphrase,
                            mac_key=obj_new._tier2_mac_key,
                            snapshot_epoch=obj_new._snapshot_epoch,
                            keep_scrypt_key=True,
                        )
                        f_init.flush()
                        os.fsync(tmp_fd_c)
                    try:
                        os.link(tmp_name_c, str(p))
                        linked_p = True
                    except FileExistsError:
                        # Another process published p first: clean up staging file & fall through to existing-file open
                        zero_bytearray(info_new.get("scrypt_key") if info_new is not None else None)
                        obj_new.close()
                        release_exclusive_lock(tmp_fd_c, lock_key)
                        os.close(tmp_fd_c)
                        try:
                            os.unlink(tmp_name_c)
                        except OSError:
                            pass
                        tmp_fd_c = -1
                        lock_key = None
                        created_new = False
                    except OSError as link_exc:
                        if not _is_unsupported_hardlink_error(link_exc):
                            raise
                        # Non-hardlink filesystems (exFAT/FAT32/some FUSE/SMB): fallback to O_CREAT|O_EXCL
                        # while holding the process-local lock so sibling threads cannot race on a 0-byte file.
                        zero_bytearray(info_new.get("scrypt_key") if info_new is not None else None)
                        obj_new.close()
                        release_exclusive_lock(tmp_fd_c, lock_key, keep_process_lock=True)
                        os.close(tmp_fd_c)
                        try:
                            os.unlink(tmp_name_c)
                        except OSError:
                            pass
                        tmp_fd_c = -1
                        try:
                            fd = os.open(str(p), os.O_RDWR | os.O_CREAT | os.O_EXCL | _O_BINARY, 0o600)
                            created_new = True
                        except FileExistsError:
                            release_exclusive_lock(None, lock_key)
                            lock_key = None
                            created_new = False
                    else:
                        try:
                            os.unlink(tmp_name_c)
                        except OSError:
                            pass
                        _fsync_dir(p.parent)
                        obj_new._path = p
                        obj_new._wal_enabled = True
                        obj_new._file_anchor_salt = info_new["file_anchor_salt"]
                        obj_new._wal_tip_hash = info_new["base_h0"]
                        obj_new._base_file_bytes = int(info_new["base_end"])
                        obj_new._wal_valid_end_offset = int(info_new["file_size"])
                        obj_new._wal_inode = _posix_inode_from_stat(os.fstat(tmp_fd_c))
                        obj_new._wal_pending_frames = 0
                        obj_new._wal_pending_bytes = 0
                        obj_new._wal_op_count = 0
                        obj_new._wal_uncompacted_deletes = 0
                        obj_new._loaded_srm2enc = passphrase is not None
                        obj_new._cached_scrypt_key = info_new["scrypt_key"]
                        obj_new._cached_scrypt_salt = info_new["scrypt_salt"]
                        obj_new._cached_scrypt_params = info_new["scrypt_params"]
                        if info_new.get("scrypt_key") is not None and info_new.get("scrypt_salt") is not None:
                            obj_new._scrypt_key_check = _compute_scrypt_key_check(
                                info_new["scrypt_key"], info_new["scrypt_salt"]
                            )
                        else:
                            obj_new._scrypt_key_check = None
                        obj_new._auto_compact_ops = int(auto_compact_ops)
                        obj_new._auto_compact_ratio = float(auto_compact_ratio)
                        obj_new._shred_on_delete = bool(shred_on_delete)
                        obj_new._wal_fd = tmp_fd_c
                        obj_new._wal_lock_key = lock_key
                        obj_new._wal_attached = True
                        fd_owned_new = True
                        return obj_new
                except Exception:
                    if info_new is not None:
                        zero_bytearray(info_new.get("scrypt_key"))
                    if obj_new is not None:
                        obj_new.close()
                    if not fd_owned_new:
                        if linked_p:
                            try:
                                os.unlink(p)
                            except OSError:
                                pass
                        try:
                            os.unlink(tmp_name_c)
                        except OSError:
                            pass
                        try:
                            if lock_key is not None:
                                release_exclusive_lock(tmp_fd_c if tmp_fd_c >= 0 else None, lock_key)
                        finally:
                            if tmp_fd_c >= 0:
                                try:
                                    os.close(tmp_fd_c)
                                except OSError:
                                    pass
                    raise
            else:
                # Windows path: acquire the in-process lock BEFORE creating anything, stage the complete
                # `.srm` file into a private temp file, close the staging handle so unlink(tmp) never hits
                # ERROR_SHARING_VIOLATION, atomically publish via os.link(tmp, p), then open & lock `p` and
                # verify SHA-256 parity against the bytes we published before reusing `obj_new`.
                lock_key = acquire_process_lock(p)
                tmp_fd_c = -1
                tmp_name_c: str | None = None
                info_new = None
                obj_new = None
                fd_owned_new = False
                os_locked_p = False
                try:
                    tmp_fd_c, tmp_name_c = _tempfile.mkstemp(
                        dir=str(p.parent), prefix=f".{p.name}.init.", suffix=".tmp"
                    )
                    try:
                        os.chmod(tmp_name_c, 0o600)
                    except OSError:
                        pass
                    obj_new = cls(
                        embedder=embedder,
                        key_dim=key_dim,
                        mode=mode,
                        key_bits=key_bits,
                        device=device,
                        secret_key=secret_key,
                        embedder_id=embedder_id,
                        truncate_dim=truncate_dim,
                        trust_remote_code=trust_remote_code,
                        **kwargs,
                    )
                    tensors, meta = obj_new._export_srm_v2()
                    dup_fd = os.dup(tmp_fd_c)
                    with os.fdopen(dup_fd, "wb") as f_init:
                        info_new = _stream_save_to_fileobj(
                            f_init,
                            tensors=tensors,
                            metadata=meta,
                            passphrase=passphrase,
                            mac_key=obj_new._tier2_mac_key,
                            snapshot_epoch=obj_new._snapshot_epoch,
                            keep_scrypt_key=True,
                        )
                        f_init.flush()
                        os.fsync(tmp_fd_c)
                    init_digest = _sha256_fd(tmp_fd_c)
                    os.close(tmp_fd_c)
                    tmp_fd_c = -1

                    try:
                        os.link(tmp_name_c, str(p))
                    except FileExistsError:
                        # Another process published `p` first: discard staging file and open existing `p`.
                        zero_bytearray(info_new.get("scrypt_key") if info_new is not None else None)
                        obj_new.close()
                        obj_new = None
                        info_new = None
                        try:
                            os.unlink(tmp_name_c)
                        except OSError:
                            pass
                        tmp_name_c = None
                        release_exclusive_lock(None, lock_key)
                        lock_key = None
                        created_new = False
                    except OSError as link_exc:
                        if not _is_unsupported_hardlink_error(link_exc):
                            raise
                        # FAT32/exFAT/SMB fallback: keep `lock_key` held across O_CREAT|O_EXCL so sibling
                        # threads cannot observe a 0-byte file.
                        zero_bytearray(info_new.get("scrypt_key") if info_new is not None else None)
                        obj_new.close()
                        obj_new = None
                        info_new = None
                        try:
                            os.unlink(tmp_name_c)
                        except OSError:
                            pass
                        tmp_name_c = None
                        try:
                            fd = os.open(str(p), os.O_RDWR | os.O_CREAT | os.O_EXCL | _O_BINARY, 0o600)
                            created_new = True
                        except FileExistsError:
                            release_exclusive_lock(None, lock_key)
                            lock_key = None
                            created_new = False
                    else:
                        try:
                            os.unlink(tmp_name_c)
                        except OSError:
                            pass
                        tmp_name_c = None
                        _fsync_dir(p.parent)

                        fd = os.open(str(p), os.O_RDWR | _O_BINARY)
                        reacquire_os_lock(fd, p)
                        os_locked_p = True

                        # Verify no external process mutated `p` in the microsecond between os.link and lock.
                        if (
                            os.fstat(fd).st_size == int(info_new["file_size"])
                            and _sha256_fd(fd) == init_digest
                        ):
                            obj_new._path = p
                            obj_new._wal_enabled = True
                            obj_new._file_anchor_salt = info_new["file_anchor_salt"]
                            obj_new._wal_tip_hash = info_new["base_h0"]
                            obj_new._base_file_bytes = int(info_new["base_end"])
                            obj_new._wal_valid_end_offset = int(info_new["file_size"])
                            obj_new._wal_inode = _posix_inode_from_stat(os.fstat(fd))
                            obj_new._wal_pending_frames = 0
                            obj_new._wal_pending_bytes = 0
                            obj_new._wal_op_count = 0
                            obj_new._wal_uncompacted_deletes = 0
                            obj_new._loaded_srm2enc = passphrase is not None
                            obj_new._cached_scrypt_key = info_new["scrypt_key"]
                            obj_new._cached_scrypt_salt = info_new["scrypt_salt"]
                            obj_new._cached_scrypt_params = info_new["scrypt_params"]
                            if info_new.get("scrypt_key") is not None and info_new.get("scrypt_salt") is not None:
                                obj_new._scrypt_key_check = _compute_scrypt_key_check(
                                    info_new["scrypt_key"], info_new["scrypt_salt"]
                                )
                            else:
                                obj_new._scrypt_key_check = None
                            obj_new._auto_compact_ops = int(auto_compact_ops)
                            obj_new._auto_compact_ratio = float(auto_compact_ratio)
                            obj_new._shred_on_delete = bool(shred_on_delete)
                            obj_new._wal_fd = fd
                            obj_new._wal_lock_key = lock_key
                            obj_new._wal_attached = True
                            fd_owned_new = True
                            return obj_new
                        else:
                            # Another OS process opened, committed, and closed `p` before we locked it:
                            # keep our exclusive `fd` + `lock_key` and load the latest committed state.
                            zero_bytearray(info_new.get("scrypt_key"))
                            obj_new.close()
                            obj_new = None
                            info_new = None
                            prelocked_existing = True
                except Exception:
                    if info_new is not None:
                        zero_bytearray(info_new.get("scrypt_key"))
                    if obj_new is not None:
                        obj_new.close()
                    if not fd_owned_new:
                        if tmp_fd_c >= 0:
                            try:
                                os.close(tmp_fd_c)
                            except OSError:
                                pass
                        if tmp_name_c is not None:
                            try:
                                os.unlink(tmp_name_c)
                            except OSError:
                                pass
                        try:
                            if lock_key is not None:
                                release_exclusive_lock(fd if os_locked_p else None, lock_key)
                        finally:
                            if fd is not None:
                                try:
                                    os.close(fd)
                                except OSError:
                                    pass
                    raise

        if created_new:
            assert fd is not None
            info_new = None
            obj_new = None
            fd_owned_new = False
            had_os_lock = False
            try:
                if lock_key is None:
                    lock_key = acquire_exclusive_lock(fd, p)
                else:
                    reacquire_os_lock(fd, p)
                had_os_lock = True
                obj_new = cls(
                    embedder=embedder,
                    key_dim=key_dim,
                    mode=mode,
                    key_bits=key_bits,
                    device=device,
                    secret_key=secret_key,
                    embedder_id=embedder_id,
                    truncate_dim=truncate_dim,
                    trust_remote_code=trust_remote_code,
                    **kwargs,
                )
                tensors, meta = obj_new._export_srm_v2()
                dup_fd = os.dup(fd)
                with os.fdopen(dup_fd, "wb") as f_init:
                    info_new = _stream_save_to_fileobj(
                        f_init,
                        tensors=tensors,
                        metadata=meta,
                        passphrase=passphrase,
                        mac_key=obj_new._tier2_mac_key,
                        snapshot_epoch=obj_new._snapshot_epoch,
                        keep_scrypt_key=True,
                    )
                    f_init.flush()
                    os.fsync(fd)
                _fsync_dir(p.parent)

                obj_new._path = p
                obj_new._wal_enabled = True
                obj_new._file_anchor_salt = info_new["file_anchor_salt"]
                obj_new._wal_tip_hash = info_new["base_h0"]
                obj_new._base_file_bytes = int(info_new["base_end"])
                obj_new._wal_valid_end_offset = int(info_new["file_size"])
                obj_new._wal_inode = _posix_inode_from_stat(os.fstat(fd))
                obj_new._wal_pending_frames = 0
                obj_new._wal_pending_bytes = 0
                obj_new._wal_op_count = 0
                obj_new._wal_uncompacted_deletes = 0
                obj_new._loaded_srm2enc = passphrase is not None
                obj_new._cached_scrypt_key = info_new["scrypt_key"]
                obj_new._cached_scrypt_salt = info_new["scrypt_salt"]
                obj_new._cached_scrypt_params = info_new["scrypt_params"]
                if info_new.get("scrypt_key") is not None and info_new.get("scrypt_salt") is not None:
                    obj_new._scrypt_key_check = _compute_scrypt_key_check(
                        info_new["scrypt_key"], info_new["scrypt_salt"]
                    )
                else:
                    obj_new._scrypt_key_check = None
                obj_new._auto_compact_ops = int(auto_compact_ops)
                obj_new._auto_compact_ratio = float(auto_compact_ratio)
                obj_new._shred_on_delete = bool(shred_on_delete)
                obj_new._wal_fd = fd
                obj_new._wal_lock_key = lock_key
                obj_new._wal_attached = True
                fd_owned_new = True
                return obj_new
            except Exception:
                if info_new is not None:
                    zero_bytearray(info_new.get("scrypt_key"))
                if obj_new is not None:
                    obj_new.close()
                if not fd_owned_new:
                    try:
                        if lock_key is not None:
                            release_exclusive_lock(fd if had_os_lock else None, lock_key)
                    finally:
                        try:
                            os.close(fd)
                        except OSError:
                            pass
                    if had_os_lock:
                        try:
                            os.unlink(p)
                        except OSError:
                            pass
                raise

        # Open existing `.srm` file exclusively (on POSIX, verify path inode matches locked fd)
        if not prelocked_existing:
            for _attempt in range(3):
                fd = os.open(str(p), os.O_RDWR | _O_BINARY)
                lock_key = None
                try:
                    lock_key = acquire_exclusive_lock(fd, p)
                    if sys.platform != "win32":
                        st_fd = os.fstat(fd)
                        st_p = os.stat(p)
                        if (st_fd.st_dev, st_fd.st_ino) != (st_p.st_dev, st_p.st_ino):
                            release_exclusive_lock(fd, lock_key)
                            os.close(fd)
                            fd = None
                            lock_key = None
                            if _attempt == 2:
                                raise BlockingIOError(
                                    f"Store file was concurrently replaced by another writer during open(): {p}"
                                )
                            time.sleep(0.01)
                            continue
                    break
                except Exception:
                    try:
                        if lock_key is not None:
                            release_exclusive_lock(fd, lock_key)
                    finally:
                        if fd is not None:
                            try:
                                os.close(fd)
                            except OSError:
                                pass
                    raise

        assert fd is not None and lock_key is not None
        obj_ex: RecallStore | None = None
        fd_owned_by_obj = False
        try:
            obj_ex, torn_bytes = cls._load_impl(
                p,
                embedder=embedder,
                device=device,
                secret_key=secret_key,
                passphrase=passphrase,
                strict_embedder_check=strict_embedder_check,
                trust_remote_code=trust_remote_code,
                allow_arbitrary_embedder=allow_arbitrary_embedder,
                recover_torn_tail=recover_torn_tail,
                expected_tip_hash=expected_tip_hash,
                keep_scrypt_key=True,
            )
            if recover_torn_tail and torn_bytes > 0:
                os.ftruncate(fd, obj_ex._wal_valid_end_offset)
                os.fsync(fd)
            obj_ex._wal_inode = _posix_inode_from_stat(os.fstat(fd))
            obj_ex._auto_compact_ops = int(auto_compact_ops)
            obj_ex._auto_compact_ratio = float(auto_compact_ratio)
            obj_ex._shred_on_delete = bool(shred_on_delete)
            obj_ex._wal_fd = fd
            obj_ex._wal_lock_key = lock_key
            obj_ex._wal_attached = True
            fd_owned_by_obj = True
            return obj_ex
        except Exception:
            if obj_ex is not None:
                obj_ex.close()
            if not fd_owned_by_obj:
                try:
                    release_exclusive_lock(fd, lock_key)
                finally:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
            raise
