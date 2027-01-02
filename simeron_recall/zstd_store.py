"""Bucketed Zstd + Per-Bucket AES-256-GCM Encrypted Payload Vault (`backend="zstd"`).

Provides a lossless, model-agnostic, zero-accumulator-RAM payload store that pairs cleanly
with `ConformalRaBitQ`, `ZeroPlaintextLexBloom`, `ColumnarMetadataStore`, and frozen-LLM
Self-Reranking inside `.srm` v2 zero-pickle `safetensors` archives:

  - Compresses records in compact fixed-slot buckets (`block_size=32` for documents, `64` for
    facts, or `1` for strict per-record isolation) using `zstandard` (with graceful `zlib`
    fallback if `zstandard` is not installed).
  - When `aead_key` (32 bytes, derived from `secret_key`) is supplied, encrypts every bucket
    with `AES-256-GCM` using a fresh 96-bit random nonce and AAD binding `(bucket_id, version)`
    to block bucket swapping and in-place bucket tampering.
  - Supports O(1) sub-millisecond in-place `update()` and exact cryptographic `erase()` even
    after `RecallMemory.load()` with zero FP32 accumulator RAM and zero neighbor noise.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import io
import os
import struct
import threading
import zlib
from typing import Any

import numpy as np

from ._simd_cpu import get_num_threads
from .serialization import MAX_ZSTD_WINDOW_BYTES, SRMSecurityError, validate_zstd_frames

try:
    import zstandard as _zstd

    HAS_ZSTD = True
except ImportError:
    _zstd = None  # type: ignore[assignment]
    HAS_ZSTD = False

_AAD_PREFIX = b"SRMVAULT2"
_NONCE_LEN = 12
_GCM_TAG_LEN = 16
_MAX_BUCKET_BYTES = 64 * 1024 * 1024
_UNPACK_U32 = struct.Struct("<I").unpack_from
_UNPACK_I32 = struct.Struct("<i").unpack_from


def _get_aesgcm():
    try:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        return AESGCM
    except ImportError as exc:
        raise ImportError(
            "Per-bucket AES-256-GCM encryption requires `cryptography>=41.0.0`. "
            "Install it with `pip install cryptography`."
        ) from exc


def _pack_bucket_slots(slots: list[str | None]) -> bytes:
    """Serialize a bucket of optional UTF-8 strings (`-1` length marks erased/empty slots)."""
    parts = [struct.pack("<I", len(slots))]
    for item in slots:
        if item is None:
            parts.append(struct.pack("<i", -1))
        else:
            b = item.encode("utf-8")
            parts.append(struct.pack("<i", len(b)))
            if b:
                parts.append(b)
    return b"".join(parts)


def _unpack_bucket_slots(raw: bytes, expected_len: int | None = None) -> list[str | None]:
    raw_len = len(raw)
    if raw_len < 4:
        raise SRMSecurityError("Corrupted vault bucket frame (truncated slot count).")
    (n_slots,) = _UNPACK_U32(raw, 0)
    if expected_len is not None and n_slots != expected_len:
        raise SRMSecurityError(f"Vault bucket slot count mismatch: {n_slots} != {expected_len}")
    if n_slots > 65536:
        raise SRMSecurityError(f"Excessive vault bucket slot count: {n_slots}")
    pos = 4
    out: list[str | None] = []
    for _ in range(n_slots):
        if pos + 4 > raw_len:
            raise SRMSecurityError("Corrupted vault bucket frame (truncated slot length).")
        (slen,) = _UNPACK_I32(raw, pos)
        pos += 4
        if slen == -1:
            out.append(None)
        elif slen < 0 or pos + slen > raw_len:
            raise SRMSecurityError("Corrupted vault bucket frame (invalid slot length).")
        else:
            try:
                out.append(raw[pos : pos + slen].decode("utf-8"))
            except UnicodeDecodeError as exc:
                raise SRMSecurityError(f"Corrupted UTF-8 bytes in vault bucket: {exc}") from exc
            pos += slen
    if pos != raw_len:
        raise SRMSecurityError("Corrupted vault bucket frame (trailing garbage bytes).")
    return out


def _unpack_bucket_selected(
    raw: bytes, needed_slots: set[int], expected_len: int | None = None
) -> dict[int, str | None]:
    """Structurally validate an entire bucket frame while UTF-8 decoding ONLY `needed_slots`."""
    raw_len = len(raw)
    if raw_len < 4:
        raise SRMSecurityError("Corrupted vault bucket frame (truncated slot count).")
    (n_slots,) = _UNPACK_U32(raw, 0)
    if expected_len is not None and n_slots != expected_len:
        raise SRMSecurityError(f"Vault bucket slot count mismatch: {n_slots} != {expected_len}")
    if n_slots > 65536:
        raise SRMSecurityError(f"Excessive vault bucket slot count: {n_slots}")
    pos = 4
    out: dict[int, str | None] = {}
    for slot_idx in range(n_slots):
        if pos + 4 > raw_len:
            raise SRMSecurityError("Corrupted vault bucket frame (truncated slot length).")
        (slen,) = _UNPACK_I32(raw, pos)
        pos += 4
        if slen == -1:
            if slot_idx in needed_slots:
                out[slot_idx] = None
        elif slen < 0 or pos + slen > raw_len:
            raise SRMSecurityError("Corrupted vault bucket frame (invalid slot length).")
        else:
            if slot_idx in needed_slots:
                try:
                    out[slot_idx] = raw[pos : pos + slen].decode("utf-8")
                except UnicodeDecodeError as exc:
                    raise SRMSecurityError(f"Corrupted UTF-8 bytes in vault bucket: {exc}") from exc
            pos += slen
    if pos != raw_len:
        raise SRMSecurityError("Corrupted vault bucket frame (trailing garbage bytes).")
    return out


class EncryptedZstdVault:
    """Lossless, model-agnostic, bucketed `zstd` + optional `AES-256-GCM` payload store."""

    def __init__(
        self,
        block_size: int = 32,
        zstd_level: int = 9,
        aead_key: bytes | None = None,
        codec: str | None = None,
        key_mode: str = "per_bucket_v3",
    ):
        if block_size < 1 or block_size > 4096:
            raise ValueError(f"block_size must be in [1, 4096], got {block_size}")
        self.block_size = int(block_size)
        self.zstd_level = int(zstd_level)
        if codec is None:
            self.codec = "zstd" if HAS_ZSTD else "zlib"
        else:
            if codec not in ("zstd", "zlib"):
                raise ValueError(f"Unsupported vault codec: {codec!r}")
            if codec == "zstd" and not HAS_ZSTD:
                raise ImportError(
                    "Loading or creating a zstd vault requires `zstandard>=0.22.0`. "
                    "Install it with `pip install zstandard`."
                )
            self.codec = codec

        if key_mode not in ("per_bucket_v3", "shared_v2"):
            raise SRMSecurityError(f"Unsupported vault key_mode: {key_mode!r}")
        self.key_mode = key_mode

        if aead_key is not None:
            if not isinstance(aead_key, (bytes, bytearray)) or len(aead_key) != 32:
                raise ValueError("aead_key must be exactly 32 bytes for AES-256-GCM.")
            self._aead_key: bytes | None = bytes(aead_key)
            self._aesgcm_cls = _get_aesgcm()
            self._aesgcm = self._aesgcm_cls(self._aead_key)
        else:
            self._aead_key = None
            self._aesgcm_cls = None
            self._aesgcm = None

        self._zstd_tls = threading.local()

        self.buckets: list[bytes] = []
        self.versions: list[int] = []
        self.n_records: int = 0
        self._total_blob_bytes: int = 0

    def _get_cctx(self):
        cctx = getattr(self._zstd_tls, "cctx", None)
        if cctx is None:
            if self.zstd_level >= 20 and hasattr(_zstd, "ZstdCompressionParameters"):
                # Cap window_log at 25 (32 MiB == MAX_ZSTD_WINDOW_BYTES) so level 20-22 stays readable
                cparams = _zstd.ZstdCompressionParameters.from_level(self.zstd_level, window_log=25)
                cctx = _zstd.ZstdCompressor(compression_params=cparams)
            else:
                cctx = _zstd.ZstdCompressor(level=self.zstd_level)
            self._zstd_tls.cctx = cctx
        return cctx

    def _get_dctx(self):
        dctx = getattr(self._zstd_tls, "dctx", None)
        if dctx is None:
            dctx = _zstd.ZstdDecompressor(max_window_size=MAX_ZSTD_WINDOW_BYTES)
            self._zstd_tls.dctx = dctx
        return dctx

    def _cipher_for_bucket(self, bucket_id: int):
        if self._aead_key is None or self._aesgcm_cls is None:
            return None
        if self.key_mode == "shared_v2":
            return self._aesgcm
        bkey = hashlib.blake2b(
            b"simeron-recall:bucket-key:v3" + struct.pack("<Q", int(bucket_id)),
            key=self._aead_key,
            digest_size=32,
        ).digest()
        return self._aesgcm_cls(bkey)

    @property
    def encrypted(self) -> bool:
        return self._aead_key is not None

    def _compress(self, data: bytes) -> bytes:
        if self.codec == "zstd":
            return self._get_cctx().compress(data)
        return zlib.compress(data, level=min(9, max(1, self.zstd_level)))

    def _decompress(self, data: bytes) -> bytes:
        try:
            if self.codec == "zstd":
                validate_zstd_frames(
                    data,
                    _MAX_BUCKET_BYTES,
                    "zstd vault bucket",
                    max_frames=16,
                    max_window_bytes=MAX_ZSTD_WINDOW_BYTES,
                    exact_size=False,
                )
                dctx = self._get_dctx()
                chunks: list[bytes] = []
                total = 0
                limit = _MAX_BUCKET_BYTES + 1
                with dctx.stream_reader(io.BytesIO(data), read_across_frames=True) as reader:
                    while total < limit:
                        ch = reader.read(min(131072, limit - total))
                        if not ch:
                            break
                        chunks.append(ch)
                        total += len(ch)
                if total > _MAX_BUCKET_BYTES:
                    raise SRMSecurityError(f"Vault bucket exceeds {_MAX_BUCKET_BYTES} byte safety limit.")
                return b"".join(chunks)
            dobj = zlib.decompressobj()
            out = dobj.decompress(data, _MAX_BUCKET_BYTES + 1)
            if len(out) > _MAX_BUCKET_BYTES or not dobj.eof or bool(dobj.unused_data):
                raise SRMSecurityError(f"Vault bucket exceeds {_MAX_BUCKET_BYTES} byte safety limit.")
            return out
        except SRMSecurityError:
            raise
        except Exception as exc:
            raise SRMSecurityError(f"Failed to decompress vault bucket ({self.codec}): {exc}") from exc

    def _seal_bucket(
        self,
        bucket_id: int,
        slots: list[str | None],
        version: int,
        *,
        nonce: bytes | None = None,
    ) -> bytes:
        if version < 0 or version >= (1 << 64):
            raise SRMSecurityError(f"Vault bucket {bucket_id} version counter overflow: {version}")
        framed = _pack_bucket_slots(slots)
        comp = self._compress(framed)
        cipher = self._cipher_for_bucket(bucket_id)
        if cipher is None:
            return comp
        use_nonce = nonce if nonce is not None else os.urandom(_NONCE_LEN)
        aad = _AAD_PREFIX + struct.pack("<QQ", bucket_id, version)
        ct = cipher.encrypt(use_nonce, comp, associated_data=aad)
        return use_nonce + ct

    def _open_bucket_raw(self, bucket_id: int) -> tuple[bytes, int | None]:
        blob = self.buckets[bucket_id]
        version = self.versions[bucket_id]
        cipher = self._cipher_for_bucket(bucket_id)
        if cipher is not None:
            if len(blob) < _NONCE_LEN + _GCM_TAG_LEN:
                raise SRMSecurityError(f"Corrupted encrypted vault bucket {bucket_id}.")
            nonce = blob[:_NONCE_LEN]
            ct = blob[_NONCE_LEN:]
            aad = _AAD_PREFIX + struct.pack("<QQ", bucket_id, version)
            try:
                comp = cipher.decrypt(nonce, ct, associated_data=aad)
            except Exception as exc:
                raise SRMSecurityError(
                    f"Vault decryption failed on bucket {bucket_id}: wrong secret_key or tampered .srm file."
                ) from exc
        else:
            comp = blob
        framed = self._decompress(comp)
        expected_len: int | None = None
        if self.n_records > 0:
            if bucket_id < len(self.buckets) - 1:
                expected_len = self.block_size
            else:
                expected_len = ((self.n_records - 1) % self.block_size) + 1
        return framed, expected_len

    def _open_bucket(self, bucket_id: int) -> list[str | None]:
        framed, expected_len = self._open_bucket_raw(bucket_id)
        return _unpack_bucket_slots(framed, expected_len=expected_len)

    def _open_bucket_selected(self, bucket_id: int, needed_slots: set[int]) -> dict[int, str | None]:
        framed, expected_len = self._open_bucket_raw(bucket_id)
        return _unpack_bucket_selected(framed, needed_slots, expected_len=expected_len)

    def _replace_bucket(self, bucket_id: int, slots: list[str | None]) -> None:
        new_ver = self.versions[bucket_id] + 1
        new_blob = self._seal_bucket(bucket_id, slots, version=new_ver)
        self._total_blob_bytes += len(new_blob) - len(self.buckets[bucket_id])
        self.buckets[bucket_id] = new_blob
        self.versions[bucket_id] = new_ver

    def add_batch(self, texts: list[str]) -> None:
        """Append `texts` into fixed-size compressed (and optionally AES-256-GCM encrypted) buckets.

        Parallelizes across up to `min(get_num_threads(), 16)` worker threads in 8-bucket chunks
        when appending `>= 8` new buckets, keeping exact `zstd_level` parity and 0% disk bloat.
        """
        if not texts:
            return
        bs = self.block_size
        pos = 0
        # Fill partial tail bucket first if present
        rem = self.n_records % bs
        if rem != 0:
            tail_bid = len(self.buckets) - 1
            slots = self._open_bucket(tail_bid)
            take = min(bs - rem, len(texts))
            slots.extend(texts[:take])
            self._replace_bucket(tail_bid, slots)
            self.n_records += take
            pos += take

        rem_n = len(texts) - pos
        if rem_n <= 0:
            return

        base_bid = len(self.buckets)
        n_new_buckets = (rem_n + bs - 1) // bs
        workers = min(max(1, int(get_num_threads())), 16)
        encrypted = self._aead_key is not None

        def _seal_range(b_range: range) -> list[bytes]:
            cnt = len(b_range)
            nonces = os.urandom(_NONCE_LEN * cnt) if encrypted else b""
            out_blobs: list[bytes] = []
            for k, idx in enumerate(b_range):
                t0 = pos + idx * bs
                chunk = list(texts[t0 : t0 + bs])
                bid = base_bid + idx
                n_k = nonces[k * _NONCE_LEN : (k + 1) * _NONCE_LEN] if nonces else None
                out_blobs.append(self._seal_bucket(bid, chunk, version=1, nonce=n_k))
            return out_blobs

        if n_new_buckets >= 8 and workers > 1:
            chunk_sz = 8
            ranges = [range(i, min(i + chunk_sz, n_new_buckets)) for i in range(0, n_new_buckets, chunk_sz)]
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, len(ranges))) as pool:
                chunk_results = list(pool.map(_seal_range, ranges))
            for blobs in chunk_results:
                self.buckets.extend(blobs)
                for b in blobs:
                    self._total_blob_bytes += len(b)
            self.versions.extend([1] * n_new_buckets)
            self.n_records += rem_n
        else:
            blobs = _seal_range(range(n_new_buckets))
            self.buckets.extend(blobs)
            self.versions.extend([1] * n_new_buckets)
            for b in blobs:
                self._total_blob_bytes += len(b)
            self.n_records += rem_n

    def get(self, record_id: int) -> str | None:
        rid = int(record_id)
        if rid < 0 or rid >= self.n_records:
            raise IndexError(f"record_id {rid} out of range [0, {self.n_records})")
        bid = rid // self.block_size
        slot = rid % self.block_size
        return self._open_bucket_selected(bid, {slot})[slot]

    def get_batch(self, record_ids: list[int] | np.ndarray) -> list[str]:
        """Batch-decode `record_ids`, opening each touched bucket once and UTF-8 decoding only needed slots."""
        rids = [int(r) for r in record_ids]
        if not rids:
            return []
        bs = self.block_size
        n_rec = self.n_records
        needed_by_bucket: dict[int, set[int]] = {}
        pairs: list[tuple[int, int]] = []
        for rid in rids:
            if rid < 0 or rid >= n_rec:
                raise IndexError(f"record_id {rid} out of range [0, {n_rec})")
            bid = rid // bs
            slot = rid % bs
            pairs.append((bid, slot))
            slot_set = needed_by_bucket.get(bid)
            if slot_set is None:
                needed_by_bucket[bid] = {slot}
            else:
                slot_set.add(slot)
        decoded_by_bucket: dict[int, dict[int, str | None]] = {
            bid: self._open_bucket_selected(bid, slots)
            for bid, slots in needed_by_bucket.items()
        }
        out: list[str] = []
        for bid, slot in pairs:
            val = decoded_by_bucket[bid][slot]
            out.append("" if val is None else val)
        return out

    def update(self, record_id: int, new_text: str) -> None:
        """Exact O(1) in-place update: re-compresses & re-encrypts only record_id's single bucket."""
        rid = int(record_id)
        if rid < 0 or rid >= self.n_records:
            raise IndexError(f"record_id {rid} out of range [0, {self.n_records})")
        bid = rid // self.block_size
        slot = rid % self.block_size
        slots = self._open_bucket(bid)
        slots[slot] = str(new_text)
        self._replace_bucket(bid, slots)

    def erase(self, record_id: int) -> None:
        """Exact cryptographic erasure: removes record_id, re-compresses & re-encrypts its bucket."""
        rid = int(record_id)
        if rid < 0 or rid >= self.n_records:
            raise IndexError(f"record_id {rid} out of range [0, {self.n_records})")
        bid = rid // self.block_size
        slot = rid % self.block_size
        slots = self._open_bucket(bid)
        if slots[slot] is None:
            return
        slots[slot] = None
        self._replace_bucket(bid, slots)

    def memory_bytes(self) -> int:
        # Payload blobs + int64 offsets + uint64 versions
        n_b = len(self.buckets)
        return self._total_blob_bytes + (n_b + 1) * 8 + n_b * 8

    def export_tensors(self) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        n_b = len(self.buckets)
        offsets = np.empty(n_b + 1, dtype=np.int64)
        offsets[0] = 0
        cur = 0
        for i, b in enumerate(self.buckets):
            cur += len(b)
            offsets[i + 1] = cur
        if cur > 0:
            blob = np.empty(cur, dtype=np.uint8)
            mv = memoryview(blob)
            pos = 0
            for b in self.buckets:
                ln = len(b)
                if ln:
                    mv[pos : pos + ln] = b
                    pos += ln
        else:
            blob = np.zeros(0, dtype=np.uint8)
        versions = np.array(self.versions, dtype=np.uint64)
        tensors = {
            "vault.blob": blob,
            "vault.offsets": offsets,
            "vault.versions": versions,
        }
        meta = {
            "codec": self.codec,
            "zstd_level": self.zstd_level,
            "block_size": self.block_size,
            "n_records": self.n_records,
            "n_buckets": n_b,
            "encrypted": self.encrypted,
            "key_mode": self.key_mode if self.encrypted else "none",
        }
        return tensors, meta

    @classmethod
    def from_tensors(
        cls,
        tensors: dict[str, np.ndarray],
        meta: dict[str, Any],
        aead_key: bytes | None = None,
    ) -> "EncryptedZstdVault":
        codec = str(meta["codec"])
        block_size = int(meta["block_size"])
        zstd_level = int(meta.get("zstd_level", 9))
        n_records = int(meta["n_records"])
        n_buckets = int(meta["n_buckets"])
        encrypted = bool(meta.get("encrypted", False))
        if encrypted and aead_key is None:
            raise SRMSecurityError(
                "This zstd vault is encrypted with AES-256-GCM. Pass `secret_key=...` to load()."
            )
        if (not encrypted) and aead_key is not None:
            raise SRMSecurityError(
                "Vault header claims unencrypted, but secret_key was supplied. Refusing cipher downgrade."
            )
        raw_km = str(meta.get("key_mode") or ("shared_v2" if encrypted else "per_bucket_v3"))
        key_mode = "per_bucket_v3" if raw_km == "none" else raw_km

        vault = cls(block_size=block_size, zstd_level=zstd_level, aead_key=aead_key, codec=codec, key_mode=key_mode)
        blob_bytes = np.ascontiguousarray(tensors["vault.blob"], dtype=np.uint8).tobytes()
        offsets = np.asarray(tensors["vault.offsets"], dtype=np.int64)
        versions = np.asarray(tensors["vault.versions"], dtype=np.uint64)

        vault.buckets = [blob_bytes[int(offsets[i]) : int(offsets[i + 1])] for i in range(n_buckets)]
        vault.versions = [int(v) for v in versions.tolist()]
        vault.n_records = n_records
        vault._total_blob_bytes = len(blob_bytes)

        # Verify first bucket decrypts/decompresses cleanly right on load if non-empty
        if n_buckets > 0 and encrypted:
            vault._open_bucket(0)
        return vault
