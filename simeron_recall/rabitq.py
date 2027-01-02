"""Asymmetric Haar-Rotated RaBitQ Quantized Key Index (1-bit / 2-bit / 4-bit) + Unsupervised Conformal Gate.

v0.7.0 hardened:
  - Complete GDPR erasure (`erase_row`) across RAM, GPU/MPS buffers, and immediate FAISS heap clear.
  - Strict `has_s2` conformal margin guard (prevents 1-active-record bypass of `tau_hi` / Tier-2!).
  - Erased-row exclusion inside `calibrate_conformal` and `_score_candidates_rotated`.
  - Pre-uploaded device projection matrices (`_Q_dev`, `_mu_dev`, `_pcs_dev`) for zero first-query stall.
  - Fused Triton 4-bit scan on CUDA, algebraic bitwise 4-bit scan on MPS/CPU (2.5-3x faster, 0 `.long()`).
"""
from __future__ import annotations

import concurrent.futures
import io
import math
import os
import struct
import sys
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from . import _simd_cpu
from .ivf import (
    DEFAULT_IVF_MIN_DOCS,
    IVF_UNASSIGNED,
    IVFRaBitQIndex,
    fit_spherical_kmeans,
    recommended_nlist,
    recommended_nprobe,
)
from .kernels import rabitq4_asymmetric_scan
from .math_ops import apply_abtt_norm, best_cuda_low_dtype
from .serialization import MAX_ZSTD_WINDOW_BYTES, SRMSecurityError, validate_zstd_frames

try:
    import zstandard as _zstd

    _HAS_ZSTD = True
except ImportError:  # pragma: no cover
    _zstd = None  # type: ignore[assignment]
    _HAS_ZSTD = False

_MAX_RABITQ_ZSTD_BYTES = 4 * 1024 * 1024 * 1024  # 4 GiB sanity bound
_MAX_ZSTD_WINDOW_BYTES = MAX_ZSTD_WINDOW_BYTES  # 32 MiB cap (shared across all Zstd loaders)
_EX3_CHUNK_MIN_BYTES = 4 * 1024 * 1024
_MAX_EX3_CHUNKS = 256

WAL_VEC_CODEC_EXRABITQ_4B: int = 1
WAL_VEC_CODEC_EXRABITQ_1B: int = 2
WAL_VEC_CODEC_LEGACY_RABITQ: int = 3


def _build_haar_rotation(d_key: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically build bit-exact Haar orthogonal `(Q_np, Q_T_np)` (`torch.linalg.qr` releases GIL)."""
    g = torch.Generator(device="cpu").manual_seed(int(seed) & 0x7FFFFFFFFFFFFFFF)
    A = torch.randn((int(d_key), int(d_key)), generator=g, dtype=torch.float64)
    Q, R = torch.linalg.qr(A)
    Q = Q * torch.sign(torch.diag(R)).unsqueeze(0)
    Q_np = np.ascontiguousarray(Q.float().numpy(), dtype=np.float32)
    Q_T_np = np.ascontiguousarray(Q_np.T, dtype=np.float32)
    return Q_np, Q_T_np


_validate_zstd_frames = validate_zstd_frames


def _validate_ex3_chunk_meta(
    chunk_rows: Any,
    chunk_bytes: Any,
    *,
    n_ent: int,
    row_bytes: int,
    compressed_nbytes: int,
    label: str = "rabitq.packed_ex3_zstd",
) -> tuple[list[int], list[int]] | None:
    """Strict fail-closed validator for optional chunked `packed_ex3_zstd` metadata."""
    if (chunk_rows is None) != (chunk_bytes is None):
        raise SRMSecurityError(f"Inconsistent chunk metadata for {label}: both ex3_chunk_rows and ex3_chunk_bytes are required.")
    if chunk_rows is None:
        return None
    if (
        not isinstance(chunk_rows, list)
        or not isinstance(chunk_bytes, list)
        or len(chunk_rows) == 0
        or len(chunk_rows) != len(chunk_bytes)
        or len(chunk_rows) > _MAX_EX3_CHUNKS
        or row_bytes <= 0
    ):
        raise SRMSecurityError(f"Invalid chunked zstd metadata for {label}.")
    c_rows: list[int] = []
    c_bytes: list[int] = []
    for rv, bv in zip(chunk_rows, chunk_bytes):
        if isinstance(rv, bool) or not isinstance(rv, int) or rv <= 0:
            raise SRMSecurityError(f"Invalid chunk row count {rv!r} for {label}.")
        if isinstance(bv, bool) or not isinstance(bv, int) or bv <= 0:
            raise SRMSecurityError(f"Invalid chunk byte length {bv!r} for {label}.")
        c_rows.append(rv)
        c_bytes.append(bv)
    if sum(c_rows) != n_ent:
        raise SRMSecurityError(f"Chunked zstd row sum mismatch for {label}: {sum(c_rows)} != {n_ent}.")
    if sum(c_bytes) != compressed_nbytes:
        raise SRMSecurityError(f"Chunked zstd byte sum mismatch for {label}: {sum(c_bytes)} != {compressed_nbytes}.")
    return c_rows, c_bytes


def _zstd_compress_l1(arr: np.ndarray) -> bytes | None:
    if not _HAS_ZSTD:
        return None
    c_arr = np.ascontiguousarray(arr, dtype=np.uint8)
    nbytes = int(c_arr.nbytes)
    if nbytes == 0:
        return None
    mv = memoryview(c_arr).cast("B")
    threads = min(8, max(1, int(_simd_cpu.get_num_threads()))) if nbytes >= (1024 * 1024) else 1
    if threads > 1:
        try:
            comp = _zstd.ZstdCompressor(level=1, threads=threads).compress(mv)
        except Exception:
            comp = _zstd.ZstdCompressor(level=1).compress(mv)
    else:
        comp = _zstd.ZstdCompressor(level=1).compress(mv)
    return comp if len(comp) < nbytes else None


def _zstd_compress_l1_chunked(
    arr: np.ndarray,
) -> tuple[bytes | None, list[int] | None, list[int] | None]:
    """Compress 2D uint8 array as parallel multi-frame Zstd when >= 4 MiB (100% standard multi-frame stream)."""
    if not _HAS_ZSTD:
        return None, None, None
    c_arr = np.ascontiguousarray(arr, dtype=np.uint8)
    nbytes = int(c_arr.nbytes)
    if nbytes == 0:
        return None, None, None
    threads = min(8, max(1, int(_simd_cpu.get_num_threads())))
    if c_arr.ndim == 2 and nbytes >= _EX3_CHUNK_MIN_BYTES and threads > 1 and c_arr.shape[0] >= threads:
        n_rows = int(c_arr.shape[0])
        n_chunks = min(8, threads, n_rows)
        rows_per = (n_rows + n_chunks - 1) // n_chunks
        slices: list[tuple[int, int]] = []
        for i in range(n_chunks):
            s = i * rows_per
            e = min(n_rows, (i + 1) * rows_per)
            if s < e:
                slices.append((s, e))

        def _comp_chunk(se: tuple[int, int]) -> bytes:
            s, e = se
            return _zstd.ZstdCompressor(level=1).compress(memoryview(c_arr[s:e]).cast("B"))

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(slices)) as pool:
            parts = list(pool.map(_comp_chunk, slices))
        total_comp = sum(len(p) for p in parts)
        if total_comp >= nbytes:
            return None, None, None
        chunk_rows = [e - s for s, e in slices]
        chunk_bytes = [len(p) for p in parts]
        return b"".join(parts), chunk_rows, chunk_bytes

    comp = _zstd_compress_l1(c_arr)
    return comp, None, None


def _zstd_decompress_into_mv(
    src_mv: memoryview,
    dst_mv: memoryview,
    expected_bytes: int,
    label: str,
    *,
    read_across_frames: bool,
    prevalidated: bool = False,
) -> None:
    if not prevalidated:
        _validate_zstd_frames(
            src_mv,
            expected_bytes,
            label,
            max_frames=(_MAX_EX3_CHUNKS if read_across_frames else 1),
        )
    if len(src_mv) == 0:
        return
    dctx = _zstd.ZstdDecompressor(max_window_size=_MAX_ZSTD_WINDOW_BYTES)
    total = 0
    try:
        with dctx.stream_reader(src_mv, read_across_frames=read_across_frames) as reader:
            while total < expected_bytes:
                n = reader.readinto(dst_mv[total:expected_bytes])
                if not n:
                    break
                total += n
            if total == expected_bytes:
                extra = reader.read(1)
                if extra:
                    raise SRMSecurityError(
                        f"{label} exceeded expected {expected_bytes} bytes (zip-bomb blocked)."
                    )
    except SRMSecurityError:
        raise
    except Exception as exc:
        raise SRMSecurityError(f"Failed to decompress {label}: {exc}") from exc
    if total != expected_bytes:
        raise SRMSecurityError(f"{label} length mismatch: got {total}, expected {expected_bytes}.")


def _zstd_decompress_into_array(
    raw_u8: np.ndarray,
    dst_u8: np.ndarray,
    expected_bytes: int,
    label: str,
    *,
    chunk_rows: Any = None,
    chunk_bytes: Any = None,
    row_bytes: int = 0,
    prevalidated_jobs: list[tuple[int, int, int, int]] | None = None,
    prevalidated_single: bool = False,
) -> None:
    """Zero-copy Zstd decompression directly into `dst_u8` (supports parallel chunked multi-frame streams)."""
    if not _HAS_ZSTD:
        raise ImportError(
            f"Loading zstd-compressed {label} requires `zstandard>=0.22.0`. Install with `pip install zstandard`."
        )
    if expected_bytes < 0 or expected_bytes > _MAX_RABITQ_ZSTD_BYTES:
        raise SRMSecurityError(f"Invalid expected_bytes={expected_bytes} for {label}")
    if not (isinstance(dst_u8, np.ndarray) and dst_u8.flags.c_contiguous and dst_u8.flags.writeable):
        raise SRMSecurityError(f"Destination array for {label} must be a writeable C-contiguous ndarray.")
    c_raw = np.ascontiguousarray(raw_u8, dtype=np.uint8)
    src_mv = memoryview(c_raw.reshape(-1)).cast("B")
    dst_mv = memoryview(dst_u8.reshape(-1)).cast("B")
    if len(dst_mv) < expected_bytes:
        raise SRMSecurityError(f"Destination buffer too small for {label}: {len(dst_mv)} < {expected_bytes}")

    jobs = prevalidated_jobs
    if jobs is None and (chunk_rows is not None or chunk_bytes is not None):
        if row_bytes <= 0 or (expected_bytes % row_bytes) != 0:
            raise SRMSecurityError(f"Invalid row_bytes={row_bytes} for chunked {label}.")
        validated = _validate_ex3_chunk_meta(
            chunk_rows,
            chunk_bytes,
            n_ent=expected_bytes // row_bytes,
            row_bytes=row_bytes,
            compressed_nbytes=len(src_mv),
            label=label,
        )
        assert validated is not None
        c_rows, c_bytes = validated
        jobs = []
        s_off = 0
        d_off = 0
        for rv, bv in zip(c_rows, c_bytes):
            d_len = rv * row_bytes
            _validate_zstd_frames(src_mv[s_off : s_off + bv], d_len, label, max_frames=1)
            jobs.append((s_off, s_off + bv, d_off, d_off + d_len))
            s_off += bv
            d_off += d_len

    if jobs is not None:
        def _decomp_job(job: tuple[int, int, int, int]) -> None:
            cs, ce, ds, de = job
            _zstd_decompress_into_mv(
                src_mv[cs:ce],
                dst_mv[ds:de],
                de - ds,
                label,
                read_across_frames=False,
                prevalidated=True,
            )

        workers = min(8, len(jobs), max(1, int(_simd_cpu.get_num_threads())))
        if workers > 1 and len(jobs) > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(_decomp_job, jobs))
        else:
            for job in jobs:
                _decomp_job(job)
        return

    _zstd_decompress_into_mv(
        src_mv,
        dst_mv[:expected_bytes],
        expected_bytes,
        label,
        read_across_frames=True,
        prevalidated=prevalidated_single,
    )


def _zstd_decompress_exact(raw_u8: np.ndarray, expected_bytes: int, label: str) -> bytes:
    """Validate Zstd frames BEFORE allocating output memory (zero multi-GiB pre-allocation DoS)."""
    if not _HAS_ZSTD:
        raise ImportError(
            f"Loading zstd-compressed {label} requires `zstandard>=0.22.0`. Install with `pip install zstandard`."
        )
    if isinstance(expected_bytes, bool) or not isinstance(expected_bytes, (int, np.integer)):
        raise SRMSecurityError(f"Invalid expected_bytes type for {label}: {expected_bytes!r}")
    exp = int(expected_bytes)
    if exp < 0 or exp > _MAX_RABITQ_ZSTD_BYTES:
        raise SRMSecurityError(f"Invalid expected_bytes={exp} for {label}")
    c_raw = np.ascontiguousarray(raw_u8, dtype=np.uint8)
    src_mv = memoryview(c_raw.reshape(-1)).cast("B")
    known_sum, all_known = _validate_zstd_frames(src_mv, exp, label, max_frames=_MAX_EX3_CHUNKS)
    if exp == 0:
        return b""
    dctx = _zstd.ZstdDecompressor(max_window_size=_MAX_ZSTD_WINDOW_BYTES)
    if all_known and known_sum == exp and exp <= max(1_048_576, len(src_mv) * 256):
        out = bytearray(exp)
        mv = memoryview(out)
        total = 0
        try:
            with dctx.stream_reader(src_mv, read_across_frames=True) as reader:
                while total < exp:
                    n = reader.readinto(mv[total:exp])
                    if not n:
                        break
                    total += n
                if total == exp and reader.read(1):
                    raise SRMSecurityError(f"{label} exceeded expected {exp} bytes (zip-bomb blocked).")
        except SRMSecurityError:
            raise
        except Exception as exc:
            raise SRMSecurityError(f"Failed to decompress {label}: {exc}") from exc
        if total != exp:
            raise SRMSecurityError(f"{label} length mismatch: got {total}, expected {exp}.")
        return bytes(out)

    chunks: list[bytes] = []
    total = 0
    limit = exp + 1
    try:
        with dctx.stream_reader(src_mv, read_across_frames=True) as reader:
            while total < limit:
                ch = reader.read(min(65536, limit - total))
                if not ch:
                    break
                chunks.append(ch)
                total += len(ch)
    except SRMSecurityError:
        raise
    except Exception as exc:
        raise SRMSecurityError(f"Failed to decompress {label}: {exc}") from exc
    if total > exp:
        raise SRMSecurityError(f"{label} exceeded expected {exp} bytes (zip-bomb blocked).")
    if total != exp:
        raise SRMSecurityError(f"{label} length mismatch: got {total}, expected {exp}.")
    return b"".join(chunks)

# On macOS (especially Apple Silicon), PyTorch and faiss-cpu wheels bundle conflicting libomp.dylib
# runtimes that trigger SIGABRT on IndexBinaryFlat.search(). NumPy's uint64 bitwise_count uses ARM64
# NEON hardware popcount natively with zero OpenMP conflict; set SIMERON_USE_FAISS_DARWIN=1 to override.
if sys.platform == "darwin" and os.environ.get("SIMERON_USE_FAISS_DARWIN") != "1":
    faiss = None  # type: ignore
    HAS_FAISS = False
else:
    try:
        import faiss

        HAS_FAISS = True
    except Exception:
        faiss = None  # type: ignore
        HAS_FAISS = False

_LM2_THR = 0.98159883
_LM2_C0 = 0.45278003
_LM2_C1 = 1.51041761
_Q4_CLIP_SIGMA = 3.5


class ConformalRaBitQ:
    """Asymmetric Haar-Rotated RaBitQ Quantized Key Index (1-bit / 2-bit / 4-bit) paired with
    strictly unsupervised Spherical-Midpoint Conformal Peak-Margin Gating.
    """

    def __init__(
        self,
        mu_key: torch.Tensor,
        pcs_key: torch.Tensor,
        d_key: int = 1024,
        key_bits: int = 1,
        rerank_k: int = 256,
        seed: int = 777,
        device: str = "cpu",
        *,
        ivf_nlist: int | None = None,
        ivf_nprobe: int | None = None,
        ivf_min_docs: int = DEFAULT_IVF_MIN_DOCS,
        residual: bool = False,
        _precomputed_Q: tuple[np.ndarray, np.ndarray] | None = None,
        _defer_Q: bool = False,
    ):
        assert key_bits in (1, 2, 4)
        assert int(d_key) > 0 and int(d_key) % 8 == 0, f"d_key must be a positive multiple of 8, got {d_key}"
        self._mu_key = mu_key.detach().float().cpu().clone().contiguous()
        self._pcs_key = pcs_key.detach().float().cpu().clone().contiguous()
        self._mu_dev: torch.Tensor | None = None
        self._pcs_dev: torch.Tensor | None = None
        self.d_key = int(d_key)
        self.key_bits = int(key_bits)
        self.rerank_k = int(rerank_k)
        self.seed = int(seed)
        self.device = torch.device(device)
        self.inv_sqrt_d = 1.0 / math.sqrt(float(d_key))
        self.sqrt_d = math.sqrt(float(d_key))
        self.lim4 = _Q4_CLIP_SIGMA / self.sqrt_d
        self.residual_format: bool = bool(residual and self.key_bits in (1, 4))

        if _precomputed_Q is not None:
            self.Q_np, self._Q_T_np = _precomputed_Q
        elif _defer_Q:
            self.Q_np = None  # type: ignore[assignment]
            self._Q_T_np = None  # type: ignore[assignment]
        else:
            self.Q_np, self._Q_T_np = _build_haar_rotation(self.d_key, self.seed)
        self._sync_abtt_cache()

        self.packed_sign: np.ndarray | None = None
        self.packed_mag: np.ndarray | None = None
        self.packed_4bit: np.ndarray | None = None
        self.packed_ex3: np.ndarray | None = None
        self.beta_f16: np.ndarray | None = None
        self.f1b_f16: np.ndarray | None = None
        self.f4b_f16: np.ndarray | None = None
        self._buf_cap: int = 0
        self._packed_sign_buf: np.ndarray | None = None
        self._packed_ex3_buf: np.ndarray | None = None
        self._beta_f16_buf: np.ndarray | None = None
        self._f1b_f16_buf: np.ndarray | None = None
        self._f4b_f16_buf: np.ndarray | None = None
        self._erased_mask_buf: np.ndarray = np.zeros(0, dtype=bool)
        self._cpu_sign_plane: np.ndarray | None = None
        self.alpha_f16: np.ndarray | None = None
        self._alpha_f32_cpu: np.ndarray | None = None
        self.erased_mask: np.ndarray = self._erased_mask_buf[:0]
        self._n_erased: int = 0
        self._bin_index = None
        self._bin_index_dirty = False
        self.n_entries = 0

        self.ivf_nlist: int | None = None if ivf_nlist is None else int(ivf_nlist)
        self.ivf_nprobe: int | None = None if ivf_nprobe is None else int(ivf_nprobe)
        self.ivf_min_docs: int = int(ivf_min_docs)
        self.ivf: IVFRaBitQIndex | None = None

        self._Q_dev: torch.Tensor | None = None
        self._packed2_dev: torch.Tensor | None = None
        self._packed4_dev: torch.Tensor | None = None
        self._inv_scale_dev: torch.Tensor | None = None
        self._lut2_byte_dev: torch.Tensor | None = None

        self.tau_hi = 0.65
        self.tau_lo = 0.40
        self.delta_gap = 0.12
        self._popcnt_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
        self._levels4_np = (((np.arange(16, dtype=np.float32) + 0.5) / 8.0 - 1.0) * self.lim4).astype(np.float32)

    @property
    def mu_key(self) -> torch.Tensor:
        return self._mu_key

    @mu_key.setter
    def mu_key(self, value: torch.Tensor) -> None:
        self._mu_key = value.detach().float().cpu().clone().contiguous()
        self._mu_dev = None
        self._sync_abtt_cache()

    @property
    def pcs_key(self) -> torch.Tensor:
        return self._pcs_key

    @pcs_key.setter
    def pcs_key(self, value: torch.Tensor) -> None:
        self._pcs_key = value.detach().float().cpu().clone().contiguous()
        self._pcs_dev = None
        self._sync_abtt_cache()

    def _sync_abtt_cache(self) -> None:
        # Direct contiguous views of owned CPU tensors + version counters so both rebinding
        # and in-place mutations (zero_(), add_(), copy_()) stay 100% synced!
        self._mu_key = self._mu_key.detach().float().cpu().contiguous()
        self._pcs_key = self._pcs_key.detach().float().cpu().contiguous()
        self._mu_np = self._mu_key.numpy()
        self._pcs_np = self._pcs_key.numpy()
        self._mu_ver: int = int(self._mu_key._version)
        self._pcs_ver: int = int(self._pcs_key._version)
        self._has_abtt_flag = bool(
            (self._pcs_np.size > 0 and float(np.max(np.abs(self._pcs_np))) > 1e-9)
            or (self._mu_np.size > 0 and float(np.max(np.abs(self._mu_np))) > 1e-9)
        )

    def _ensure_abtt_synced(self) -> None:
        if int(self._mu_key._version) != self._mu_ver or int(self._pcs_key._version) != self._pcs_ver:
            self._mu_dev = None
            self._pcs_dev = None
            self._sync_abtt_cache()

    def _has_abtt(self) -> bool:
        self._ensure_abtt_synced()
        return self._has_abtt_flag

    def _sync_residual_views(self, n: int) -> None:
        """Bind public residual array attributes to exact `[:n]` contiguous slice views."""
        ni = int(n)
        self.n_entries = ni
        self.erased_mask = self._erased_mask_buf[:ni]
        self.packed_sign = self._packed_sign_buf[:ni] if self._packed_sign_buf is not None else None
        self.beta_f16 = self._beta_f16_buf[:ni] if self._beta_f16_buf is not None else None
        self.f1b_f16 = self._f1b_f16_buf[:ni] if self._f1b_f16_buf is not None else None
        if self.key_bits == 4:
            self.packed_ex3 = self._packed_ex3_buf[:ni] if self._packed_ex3_buf is not None else None
            self.f4b_f16 = self._f4b_f16_buf[:ni] if self._f4b_f16_buf is not None else None
        else:
            self.packed_ex3 = None
            self.f4b_f16 = None

    def _adopt_residual_buffers(
        self,
        sign: np.ndarray,
        beta: np.ndarray,
        f1b: np.ndarray,
        ex3: np.ndarray | None,
        f4b: np.ndarray | None,
        erased: np.ndarray,
        *,
        n_entries: int | None = None,
    ) -> None:
        """Adopt contiguous arrays (optionally pre-sized beyond `n_entries`) as backing buffers and sync views."""
        cap = int(sign.shape[0])
        n = cap if n_entries is None else int(n_entries)
        self._buf_cap = cap
        self._packed_sign_buf = np.ascontiguousarray(sign, dtype=np.uint8)
        self._beta_f16_buf = np.ascontiguousarray(beta, dtype=np.float16)
        self._f1b_f16_buf = np.ascontiguousarray(f1b, dtype=np.float16)
        if self.key_bits == 4:
            assert ex3 is not None and f4b is not None
            self._packed_ex3_buf = np.ascontiguousarray(ex3, dtype=np.uint8)
            self._f4b_f16_buf = np.ascontiguousarray(f4b, dtype=np.float16)
        else:
            self._packed_ex3_buf = None
            self._f4b_f16_buf = None
        self._erased_mask_buf = np.ascontiguousarray(erased, dtype=bool)
        self._sync_residual_views(n)

    def _ensure_residual_capacity(self, min_cap: int, *, exact: bool = False) -> None:
        """Ensure geometric capacity-doubling backing buffers can hold `min_cap` residual rows."""
        req = int(min_cap)
        old_n = self.n_entries
        rb = self.d_key // 8
        ex_rb = rb * 3

        # Detect external replacement or missing backing buffers defensively
        synced = (
            self._packed_sign_buf is not None
            and self._beta_f16_buf is not None
            and self._f1b_f16_buf is not None
            and self._erased_mask_buf.shape[0] >= self._buf_cap
            and (self.key_bits != 4 or (self._packed_ex3_buf is not None and self._f4b_f16_buf is not None))
            and (
                old_n == 0
                or (
                    self.packed_sign is not None
                    and np.shares_memory(self.packed_sign, self._packed_sign_buf)
                    and np.shares_memory(self.erased_mask, self._erased_mask_buf)
                )
            )
        )
        if synced and self._buf_cap >= req:
            return

        cur_cap = self._buf_cap if synced else old_n
        growth_cap = cur_cap + max(16_384, cur_cap // 8) if cur_cap >= 65_536 else cur_cap * 2
        new_cap = req if exact else max(64, req, growth_cap)

        new_ps = np.empty((new_cap, rb), dtype=np.uint8)
        new_b = np.empty(new_cap, dtype=np.float16)
        new_f1 = np.empty(new_cap, dtype=np.float16)
        new_em = np.zeros(new_cap, dtype=bool)
        new_e3 = np.empty((new_cap, ex_rb), dtype=np.uint8) if self.key_bits == 4 else None
        new_f4 = np.empty(new_cap, dtype=np.float16) if self.key_bits == 4 else None

        if old_n > 0:
            assert self.packed_sign is not None and self.beta_f16 is not None and self.f1b_f16 is not None
            new_ps[:old_n] = self.packed_sign[:old_n]
            new_b[:old_n] = self.beta_f16[:old_n]
            new_f1[:old_n] = self.f1b_f16[:old_n]
            new_em[:old_n] = self.erased_mask[:old_n]
            if self.key_bits == 4 and new_e3 is not None and new_f4 is not None:
                assert self.packed_ex3 is not None and self.f4b_f16 is not None
                new_e3[:old_n] = self.packed_ex3[:old_n]
                new_f4[:old_n] = self.f4b_f16[:old_n]

        self._buf_cap = new_cap
        self._packed_sign_buf = new_ps
        self._beta_f16_buf = new_b
        self._f1b_f16_buf = new_f1
        self._packed_ex3_buf = new_e3
        self._f4b_f16_buf = new_f4
        self._erased_mask_buf = new_em
        self._sync_residual_views(old_n)

    def _rotate_unit_with_mask(self, raw_keys: torch.Tensor | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Fast ABTT + L2-normalize + Haar rotation returning `(z_f32[N, D], is_zero_bool[N])`."""
        self._ensure_abtt_synced()
        if isinstance(raw_keys, torch.Tensor):
            rk_np = raw_keys.detach().float().cpu().numpy()
        else:
            rk_np = np.asarray(raw_keys, dtype=np.float32)
        if rk_np.ndim == 1:
            rk_np = rk_np[None, :]
        n_rows = int(rk_np.shape[0])
        if n_rows == 0:
            return np.empty((0, self.d_key), dtype=np.float32), np.zeros(0, dtype=bool)
        if self._has_abtt_flag:
            xc = rk_np - self._mu_np[None, :]
            if self._pcs_np.size > 0:
                xc = xc - (xc @ self._pcs_np.T) @ self._pcs_np
        else:
            xc = rk_np

        if n_rows == 1 and xc.shape[1] == self.d_key:
            x0 = np.ascontiguousarray(xc[0], dtype=np.float32)
            sq = float(np.dot(x0, x0))
            if (not math.isfinite(sq)) or sq < 1e-12:
                return np.zeros((1, self.d_key), dtype=np.float32), np.array([True], dtype=bool)
            u0 = x0 * np.float32(1.0 / math.sqrt(sq))
            if _simd_cpu.HAS_NATIVE_SIMD:
                return _simd_cpu.matvec_f32(self._Q_T_np, u0)[None, :], np.array([False], dtype=bool)
            return (u0[None, :] @ self.Q_np).astype(np.float32, copy=False), np.array([False], dtype=bool)

        norm_fn = getattr(_simd_cpu, "normalize_rows_f32", None)
        if norm_fn is not None and _simd_cpu.HAS_NATIVE_SIMD:
            u, is_z_raw, _ = norm_fn(np.ascontiguousarray(xc, dtype=np.float32), want_sum=0)
            is_zero = np.asarray(is_z_raw, dtype=bool)
        else:
            finite_row = np.isfinite(xc).all(axis=-1)
            if not bool(finite_row.all()):
                xc = np.where(finite_row[:, None], xc, np.float32(0.0))
            norms = np.linalg.norm(xc, axis=-1, keepdims=True)
            is_zero = (~finite_row) | (~np.isfinite(norms[:, 0])) | (norms[:, 0] < 1e-6)
            u = np.where(
                (~is_zero)[:, None],
                xc / np.maximum(norms, np.float32(1e-6)),
                np.float32(0.0),
            ).astype(np.float32, copy=False)
        z = np.ascontiguousarray(u @ self.Q_np, dtype=np.float32)
        return z, is_zero

    def _rotate_unit(self, raw_keys: torch.Tensor) -> np.ndarray:
        z, _ = self._rotate_unit_with_mask(raw_keys)
        return z

    def _ensure_dev_proj(self) -> None:
        self._ensure_abtt_synced()
        if self._Q_dev is None:
            self._Q_dev = torch.from_numpy(self.Q_np).to(self.device)
        if self._mu_dev is None:
            self._mu_dev = self.mu_key.to(self.device)
        if self._pcs_dev is None:
            self._pcs_dev = self.pcs_key.to(self.device)

    def _rotate_unit_dev(self, raw_keys: torch.Tensor) -> torch.Tensor:
        self._ensure_dev_proj()
        if isinstance(raw_keys, torch.Tensor):
            x = raw_keys.detach().to(device=self.device, dtype=torch.float32)
        else:
            x = torch.as_tensor(raw_keys, dtype=torch.float32, device=self.device)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        if self._has_abtt():
            x = x - self._mu_dev
            if self._pcs_dev is not None and self._pcs_dev.numel() > 0:
                x = x - (x @ self._pcs_dev.T) @ self._pcs_dev
        x = F.normalize(x, dim=-1, eps=1e-6)
        return x @ self._Q_dev

    def _scan_dtype(self) -> torch.dtype:
        if self.device.type == "cuda":
            return best_cuda_low_dtype(self.device)
        if self.device.type == "mps":
            return torch.float16
        return torch.float32

    def _extract_sign_plane_from_4bit(self, p4: np.ndarray) -> np.ndarray:
        """Extract exact 1-bit sign plane (`q4 >= 8` iff `z >= 0`) from packed 4-bit nibbles (0 B extra disk)."""
        N = int(p4.shape[0])
        out = np.empty((N, self.d_key // 8), dtype=np.uint8)
        blk = 16384
        for s0 in range(0, N, blk):
            s1 = min(N, s0 + blk)
            ch = p4[s0:s1]
            sb = np.empty((s1 - s0, self.d_key), dtype=np.uint8)
            sb[:, 0::2] = (ch & 0x08) >> 3
            sb[:, 1::2] = (ch & 0x80) >> 7
            out[s0:s1] = np.packbits(sb, axis=-1)
        return np.ascontiguousarray(out)

    def _sync_device_index(self) -> None:
        """Build compact device-resident buffers for fast CUDA / MPS / CPU 2-bit and 4-bit scanning."""
        if self.n_entries == 0:
            self._packed4_dev = None
            self._packed2_dev = None
            self._inv_scale_dev = None
            self._cpu_sign_plane = None
            self._alpha_f32_cpu = None
            return

        if self.alpha_f16 is not None:
            self._alpha_f32_cpu = np.ascontiguousarray(self.alpha_f16, dtype=np.float32)

        if self.device.type in ("cuda", "mps"):
            self._ensure_dev_proj()

        if self.key_bits == 4 and self.packed_4bit is not None and self.alpha_f16 is not None:
            self._packed4_dev = torch.from_numpy(self.packed_4bit).to(self.device).contiguous()
            self._inv_scale_dev = torch.from_numpy(self.alpha_f16.astype(np.float32)).to(self.device).contiguous()
            if self.device.type == "cpu":
                self._cpu_sign_plane = self._extract_sign_plane_from_4bit(self.packed_4bit)
            else:
                self._cpu_sign_plane = None
        elif (
            self.device.type in ("cuda", "mps")
            and self.key_bits == 2
            and self.packed_sign is not None
            and self.packed_mag is not None
            and self.alpha_f16 is not None
        ):
            sdtype = self._scan_dtype()
            b_vals = torch.arange(256, device=self.device, dtype=torch.long)
            lut2 = torch.tensor([-_LM2_C0, -_LM2_C1, _LM2_C0, _LM2_C1], device=self.device, dtype=torch.float32)
            self._lut2_byte_dev = torch.stack(
                [lut2[(b_vals >> 0) & 3], lut2[(b_vals >> 2) & 3], lut2[(b_vals >> 4) & 3], lut2[(b_vals >> 6) & 3]],
                dim=1,
            ).to(sdtype).contiguous()
            N = self.n_entries
            p2_list, inv_list = [], []
            for s0 in range(0, N, 16384):
                s1 = min(N, s0 + 16384)
                sb = np.unpackbits(self.packed_sign[s0:s1], axis=-1)[:, : self.d_key]
                mb = np.unpackbits(self.packed_mag[s0:s1], axis=-1)[:, : self.d_key]
                c2 = ((sb << 1) | mb).astype(np.uint8)
                p2 = c2[:, 0::4] | (c2[:, 1::4] << 2) | (c2[:, 2::4] << 4) | (c2[:, 3::4] << 6)
                p2_list.append(torch.from_numpy(np.ascontiguousarray(p2)).to(self.device))
                c_vec = (sb.astype(np.float32) * 2.0 - 1.0) * np.where(mb > 0, _LM2_C1, _LM2_C0).astype(np.float32)
                norms = np.linalg.norm(c_vec, axis=-1).clip(min=1e-6)
                alphas = self.alpha_f16[s0:s1].astype(np.float32)
                inv_sc = np.where(alphas >= 60000.0, 0.0, 1.0 / (norms * np.clip(alphas, 1e-4, None)))
                inv_list.append(torch.from_numpy(inv_sc.astype(np.float32)).to(self.device))
            self._packed2_dev = torch.cat(p2_list, dim=0).contiguous()
            self._inv_scale_dev = torch.cat(inv_list, dim=0).contiguous()

    def _quantize_chunk(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray, np.ndarray]:
        z_norm = np.linalg.norm(z, axis=-1)
        is_zero = (~np.isfinite(z_norm)) | (~np.isfinite(z).all(axis=-1)) | (z_norm < 1e-6)
        if is_zero.any():
            z = np.where(is_zero[:, None], np.float32(0.0), z)
        sb = (z >= 0.0).astype(np.uint8)
        sgn = sb.astype(np.float32) * 2.0 - 1.0
        u_c = sgn * self.inv_sqrt_d
        if self.key_bits == 1:
            ps = np.ascontiguousarray(np.packbits(sb, axis=-1))
            raw_a = np.sum(z * u_c, axis=-1).clip(min=1e-4)
            a16 = np.where(is_zero, 65504.0, raw_a).astype(np.float16)
            return u_c, ps, None, a16, np.empty(0, dtype=np.uint8)
        if self.key_bits == 2:
            ps = np.ascontiguousarray(np.packbits(sb, axis=-1))
            mb = (np.abs(z) * self.sqrt_d >= _LM2_THR).astype(np.uint8)
            pm = np.ascontiguousarray(np.packbits(mb, axis=-1))
            c_vec = sgn * np.where(mb > 0, _LM2_C1, _LM2_C0).astype(np.float32)
            c_hat = c_vec / np.linalg.norm(c_vec, axis=-1, keepdims=True).clip(min=1e-6)
            raw_a = np.sum(z * c_hat, axis=-1).clip(min=1e-4)
            a16 = np.where(is_zero, 65504.0, raw_a).astype(np.float16)
            return u_c, ps, pm, a16, np.empty(0, dtype=np.uint8)
        q4 = np.clip(np.floor((z / self.lim4 + 1.0) * 8.0), 0, 15).astype(np.uint8)
        p4 = np.ascontiguousarray(q4[:, 0::2] | (q4[:, 1::2] << 4))
        c4 = self._levels4_np[q4]
        c4_norm = np.linalg.norm(c4, axis=-1).clip(min=1e-6)
        alpha4 = np.sum(z * (c4 / c4_norm[:, None]), axis=-1).clip(min=1e-4)
        inv_sc = np.where(is_zero, 0.0, np.minimum(1.0 / (c4_norm * alpha4), 65500.0))
        return u_c, None, None, inv_sc.astype(np.float16), p4

    def _quantize_residual_fused(
        self,
        z_ch: np.ndarray,
        c_f32: np.ndarray | None,
        dc_ch: np.ndarray | None,
        is_zero: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray, np.ndarray | None]:
        """Fused residual subtraction + ExRaBitQ quantize (C99 4-way SIMD with exact NumPy fallback)."""
        m = int(z_ch.shape[0])
        res_quant_fn = getattr(_simd_cpu, "exrabitq_residual_quantize_batch", None)
        if res_quant_fn is not None:
            z_in = z_ch
            if is_zero is not None and is_zero.any():
                z_in = np.where(is_zero[:, None], np.float32(0.0), z_ch)
            ps_c, ex3_c, beta_c, f1_c, f4_c = res_quant_fn(
                z_in, c_f32, dc_ch, key_bits=self.key_bits, search_mode=1
            )
            return (
                ps_c,
                ex3_c if self.key_bits == 4 else None,
                beta_c,
                f1_c,
                f4_c if self.key_bits == 4 else None,
            )

        # Pure-NumPy / legacy C99 fallback when exrabitq_residual_quantize_batch is unavailable
        if is_zero is None:
            z_norms = np.linalg.norm(z_ch, axis=-1)
            is_z = (~np.isfinite(z_norms)) | (~np.isfinite(z_ch).all(axis=-1)) | (z_norms < 1e-6)
        else:
            is_z = is_zero
        z_clean = np.where(is_z[:, None], np.float32(0.0), z_ch) if is_z.any() else z_ch
        beta_ch = np.zeros(m, dtype=np.float32)
        if c_f32 is not None and dc_ch is not None and c_f32.shape[0] > 0:
            k_c = int(c_f32.shape[0])
            has_c = (dc_ch < k_c) & (~is_z)
            if has_c.any():
                r_ch = z_clean.copy()
                c_sel = c_f32[dc_ch[has_c]]
                b_val = np.einsum("ij,ij->i", z_clean[has_c], c_sel)
                beta_ch[has_c] = b_val
                r_ch[has_c] = z_clean[has_c] - b_val[:, None] * c_sel
            else:
                r_ch = z_clean
        else:
            r_ch = z_clean
        ps_c, ex3_c, f1_c, f4_c = _simd_cpu.exrabitq4_quantize_batch(r_ch, key_bits=self.key_bits)
        beta_f16 = np.clip(beta_ch, -65504.0, 65504.0).astype(np.float16)
        return (
            ps_c,
            ex3_c if self.key_bits == 4 else None,
            beta_f16,
            f1_c,
            f4_c if self.key_bits == 4 else None,
        )

    def _add_batch_residual(
        self,
        raw_keys: torch.Tensor,
        batch_size: int = 65536,
        *,
        return_anchors: bool = False,
    ) -> torch.Tensor:
        """Orthogonal Residual IVF-ExRaBitQ (1b or 1b+3b) batch ingest with bounded streaming RAM."""
        N = int(raw_keys.shape[0])
        if N == 0:
            return torch.empty((0, self.d_key), dtype=torch.float32)

        old_n = self.n_entries

        # Bulk first ingest with N >= 16: fit orthogonal centroid(s) (nlist=1 mean or IVF k-means)
        if old_n == 0 and N >= 16:
            if self.ivf_nlist == 0:
                k = 1
            elif self.ivf_nlist is not None and self.ivf_nlist > 0:
                k = min(int(self.ivf_nlist), max(1, N // 4))
            elif N >= self.ivf_min_docs:
                k = recommended_nlist(N)
            else:
                k = 1
            p = 1 if k == 1 else (
                min(k, int(self.ivf_nprobe)) if self.ivf_nprobe is not None else recommended_nprobe(k)
            )

            z_all: np.ndarray | None = None
            z_all_zero: np.ndarray | None = None

            if N <= 200_000:
                z_all, z_all_zero = self._rotate_unit_with_mask(raw_keys)
                if k == 1:
                    valid_z = ~z_all_zero
                    c_mean = z_all[valid_z].mean(axis=0, dtype=np.float64) if bool(valid_z.any()) else np.zeros(self.d_key, dtype=np.float64)
                    c_norm = float(np.linalg.norm(c_mean))
                    c0 = (c_mean / c_norm).astype(np.float32) if (math.isfinite(c_norm) and c_norm > 1e-6) else np.zeros(self.d_key, dtype=np.float32)
                    centroids_f16 = np.ascontiguousarray(c0[None, :].astype(np.float16))
                    doc_clusters = (
                        np.where(z_all_zero, IVF_UNASSIGNED, 0).astype(np.uint16)
                        if (math.isfinite(c_norm) and c_norm > 1e-6)
                        else np.full(N, IVF_UNASSIGNED, dtype=np.uint16)
                    )
                else:
                    centroids_f16, doc_clusters = fit_spherical_kmeans(
                        z=z_all,
                        nlist=k,
                        d_key=self.d_key,
                        erased_mask=z_all_zero if z_all_zero.any() else None,
                        n_iter=10,
                        seed=self.seed,
                        device=str(self.device) if self.device.type == "cuda" else "cpu",
                        z_is_unit_clean=True,
                        return_assignments=True,
                    )
            else:
                if k == 1:
                    # Linear mode: compute unit sum in C99 read-only pass (want_sum=2) -> ZERO 2nd corpus rotation!
                    self._ensure_abtt_synced()
                    norm_fn = getattr(_simd_cpu, "normalize_rows_f32", None)
                    use_c_sum = norm_fn is not None and _simd_cpu.HAS_NATIVE_SIMD
                    c_acc = np.zeros(self.d_key, dtype=np.float64)
                    for s in range(0, N, batch_size):
                        e = min(N, s + batch_size)
                        ch = raw_keys[s:e]
                        xc = ch.detach().float().cpu().numpy() if isinstance(ch, torch.Tensor) else np.asarray(ch, dtype=np.float32)
                        if self._has_abtt_flag:
                            xc = xc - self._mu_np[None, :]
                            if self._pcs_np.size > 0:
                                xc = xc - (xc @ self._pcs_np.T) @ self._pcs_np
                        if use_c_sum and norm_fn is not None:
                            _, _, s_f64 = norm_fn(np.ascontiguousarray(xc, dtype=np.float32), want_sum=2)
                            c_acc += s_f64
                        else:
                            finite_r = np.isfinite(xc).all(axis=-1)
                            xc_c = np.where(finite_r[:, None], xc, np.float32(0.0)) if not bool(finite_r.all()) else xc
                            norms = np.linalg.norm(xc_c, axis=-1, keepdims=True)
                            ok = finite_r & np.isfinite(norms[:, 0]) & (norms[:, 0] >= 1e-6)
                            if ok.any():
                                c_acc += (xc_c[ok] / norms[ok]).sum(axis=0, dtype=np.float64)
                    c_rot = c_acc @ self.Q_np.astype(np.float64)
                    c_norm = float(np.linalg.norm(c_rot))
                    c0 = (c_rot / c_norm).astype(np.float32) if (math.isfinite(c_norm) and c_norm > 1e-6) else np.zeros(self.d_key, dtype=np.float32)
                    centroids_f16 = np.ascontiguousarray(c0[None, :].astype(np.float16))
                    doc_clusters = np.zeros(N, dtype=np.uint16) if (math.isfinite(c_norm) and c_norm > 1e-6) else np.full(N, IVF_UNASSIGNED, dtype=np.uint16)
                else:
                    # Streaming N > 200K: sorted t_ids gather + return_assignments=False (eliminates wasted 262K assign pass!)
                    rng_t = np.random.default_rng(self.seed & 0x7FFFFFFFFFFFFFFF)
                    t_cap = min(N, max(65536, k * 256))
                    t_ids = np.sort(rng_t.choice(N, size=t_cap, replace=False))
                    tr_slice = raw_keys[torch.from_numpy(t_ids)] if isinstance(raw_keys, torch.Tensor) else raw_keys[t_ids]
                    z_train, z_tr_zero = self._rotate_unit_with_mask(tr_slice)
                    del tr_slice
                    centroids_f16, _ = fit_spherical_kmeans(
                        z=z_train,
                        nlist=k,
                        d_key=self.d_key,
                        erased_mask=z_tr_zero if z_tr_zero.any() else None,
                        n_iter=10,
                        seed=self.seed,
                        device=str(self.device) if self.device.type == "cuda" else "cpu",
                        z_is_unit_clean=True,
                        return_assignments=False,
                    )
                    del z_train, z_tr_zero
                    doc_clusters = np.empty(N, dtype=np.uint16)

            c_f32 = np.ascontiguousarray(centroids_f16.astype(np.float32), dtype=np.float32)
            dead_c = np.linalg.norm(c_f32, axis=-1) < 1e-6
            has_dead = bool(dead_c.any())
            dead_arg = dead_c if has_dead else None
            argmax_fn = getattr(_simd_cpu, "argmax_rows_f32", None)

            assign_chunk = 4096
            c_f32_tT = None
            sims_buf_t = None
            sims_buf_np = None
            if z_all is None and k > 1 and not bool(dead_c.all()):
                c_f32_tT = torch.from_numpy(c_f32).T.contiguous()
                sims_buf_t = torch.empty((min(assign_chunk, batch_size), k), dtype=torch.float32)
                sims_buf_np = sims_buf_t.numpy()

            self._ensure_residual_capacity(N, exact=True)
            assert self._packed_sign_buf is not None and self._beta_f16_buf is not None and self._f1b_f16_buf is not None

            for s in range(0, N, batch_size):
                e = min(N, s + batch_size)
                m = e - s
                if z_all is not None and z_all_zero is not None:
                    z_ch = z_all[s:e]
                    is_zero = z_all_zero[s:e]
                else:
                    z_ch, is_zero = self._rotate_unit_with_mask(raw_keys[s:e])

                if z_all is None and k > 1:
                    if bool(dead_c.all()):
                        dc_ch = np.full(m, IVF_UNASSIGNED, dtype=np.uint16)
                    else:
                        assert c_f32_tT is not None and sims_buf_t is not None and sims_buf_np is not None
                        dc_ch = np.empty(m, dtype=np.uint16)
                        for c0 in range(0, m, assign_chunk):
                            c1 = min(m, c0 + assign_chunk)
                            cm = c1 - c0
                            torch.mm(torch.from_numpy(z_ch[c0:c1]), c_f32_tT, out=sims_buf_t[:cm])
                            sims_np = sims_buf_np[:cm]
                            if argmax_fn is not None:
                                dc_blk, _ = argmax_fn(sims_np, dead_mask=dead_arg)
                            else:
                                if has_dead:
                                    sims_np[:, dead_c] = -np.inf
                                dc_blk = np.argmax(sims_np, axis=1).astype(np.uint16)
                            dc_ch[c0:c1] = dc_blk
                        if is_zero.any():
                            dc_ch[is_zero] = IVF_UNASSIGNED
                    doc_clusters[s:e] = dc_ch
                else:
                    dc_ch = doc_clusters[s:e]
                    if is_zero.any():
                        dc_ch = dc_ch.copy()
                        dc_ch[is_zero] = IVF_UNASSIGNED
                        doc_clusters[s:e] = dc_ch

                ps_c, ex3_c, beta_c, f1_c, f4_c = self._quantize_residual_fused(z_ch, c_f32, dc_ch, is_zero=is_zero)
                self._packed_sign_buf[s:e] = ps_c
                self._beta_f16_buf[s:e] = beta_c
                self._f1b_f16_buf[s:e] = f1_c
                if self.key_bits == 4 and self._packed_ex3_buf is not None and self._f4b_f16_buf is not None:
                    assert ex3_c is not None and f4_c is not None
                    self._packed_ex3_buf[s:e] = ex3_c
                    self._f4b_f16_buf[s:e] = f4_c

            self._erased_mask_buf[:N] = False
            self._n_erased = 0
            self._sync_residual_views(N)

            self.ivf = IVFRaBitQIndex(
                d_key=self.d_key,
                centroids_f16=centroids_f16,
                doc_clusters=doc_clusters,
                nprobe=p,
                seed=self.seed,
                device="cpu",
            )
            assert self.packed_sign is not None
            self.ivf.rebuild_csr(
                self.packed_sign,
                erased_mask=self.erased_mask,
                beta_f16=self.beta_f16,
                f1b_f16=self.f1b_f16,
                Q_T_np=self._Q_T_np,
                keep_ivf_sign_plane=False,
            )
            if not return_anchors:
                return torch.empty((0, self.d_key), dtype=torch.float32)
            bits_0 = np.unpackbits(self.packed_sign, axis=-1)[:, : self.d_key]
            return torch.from_numpy((bits_0.astype(np.float32) * 2.0 - 1.0) * self.inv_sqrt_d)

        # Small initial batch (N < 16) or incremental streaming append: O(1) amortized geometric backing buffers!
        new_n = old_n + N
        self._ensure_residual_capacity(new_n, exact=False)
        assert self._packed_sign_buf is not None and self._beta_f16_buf is not None and self._f1b_f16_buf is not None

        for s in range(0, N, batch_size):
            e = min(N, s + batch_size)
            z_ch, is_zero = self._rotate_unit_with_mask(raw_keys[s:e])
            ps_c, ex3_c, _beta_c, f1_c, f4_c = self._quantize_residual_fused(z_ch, None, None, is_zero=is_zero)
            dst0 = old_n + s
            dst1 = old_n + e
            self._packed_sign_buf[dst0:dst1] = ps_c
            self._beta_f16_buf[dst0:dst1] = np.float16(0.0)
            self._f1b_f16_buf[dst0:dst1] = f1_c
            self._erased_mask_buf[dst0:dst1] = False
            if self.key_bits == 4 and self._packed_ex3_buf is not None and self._f4b_f16_buf is not None:
                assert ex3_c is not None and f4_c is not None
                self._packed_ex3_buf[dst0:dst1] = ex3_c
                self._f4b_f16_buf[dst0:dst1] = f4_c

        self._sync_residual_views(new_n)

        if self.ivf is not None:
            # Keep delta rows unassigned (cid=0xFFFF) matching beta=0.0 for exact FastScan + ExRaBitQ parity
            self.ivf.append_delta(list(range(old_n, new_n)))
            if len(self.ivf.delta_ids) > max(8192, self.n_entries // 4):
                self.rebuild_ivf()
        elif (self.n_entries - self._n_erased) >= 16:
            # Small initial batch (<16) crossed the IVF threshold after incremental appends: build centroid/IVF now!
            self.rebuild_ivf()

        if not return_anchors:
            return torch.empty((0, self.d_key), dtype=torch.float32)
        assert self.packed_sign is not None
        bits_n = np.unpackbits(self.packed_sign[old_n:new_n], axis=-1)[:, : self.d_key]
        return torch.from_numpy((bits_n.astype(np.float32) * 2.0 - 1.0) * self.inv_sqrt_d)

    def add_batch(
        self,
        raw_keys: torch.Tensor,
        batch_size: int = 65536,
        *,
        return_anchors: bool | None = None,
    ) -> torch.Tensor:
        want_anchors = (not self.residual_format) if return_anchors is None else bool(return_anchors)
        if self.residual_format:
            return self._add_batch_residual(raw_keys, batch_size=batch_size, return_anchors=want_anchors)
        N = raw_keys.shape[0]
        if N == 0:
            return torch.empty((0, self.d_key), dtype=torch.float32)
        u_canon_out = torch.empty((N, self.d_key), dtype=torch.float32) if want_anchors else torch.empty((0, self.d_key), dtype=torch.float32)
        s_chunks, m_chunks, q4_chunks, a_chunks = [], [], [], []
        for s in range(0, N, batch_size):
            e = min(N, s + batch_size)
            z = self._rotate_unit(raw_keys[s:e])
            u_c, ps, pm, a16, p4 = self._quantize_chunk(z)
            if want_anchors:
                u_canon_out[s:e] = torch.from_numpy(u_c)
            a_chunks.append(a16)
            if self.key_bits == 4:
                q4_chunks.append(p4)
            else:
                assert ps is not None
                s_chunks.append(ps)
                if self.key_bits == 2 and pm is not None:
                    m_chunks.append(pm)

        old_n = self.n_entries
        new_a = np.concatenate(a_chunks, axis=0)
        new_erased = np.zeros(N, dtype=bool)
        self.erased_mask = np.concatenate([self.erased_mask, new_erased]) if self.n_entries > 0 else new_erased

        new_q4: np.ndarray | None = None
        new_s: np.ndarray | None = None
        new_m: np.ndarray | None = None
        if self.key_bits == 4:
            new_q4 = np.concatenate(q4_chunks, axis=0)
            if self.packed_4bit is None:
                self.packed_4bit = np.ascontiguousarray(new_q4)
                self.alpha_f16 = np.ascontiguousarray(new_a)
            else:
                assert self.alpha_f16 is not None
                self.packed_4bit = np.ascontiguousarray(np.concatenate([self.packed_4bit, new_q4], axis=0))
                self.alpha_f16 = np.ascontiguousarray(np.concatenate([self.alpha_f16, new_a], axis=0))
            self.n_entries = int(self.packed_4bit.shape[0])
        else:
            new_s = np.concatenate(s_chunks, axis=0)
            if self.key_bits == 2 and m_chunks:
                new_m = np.concatenate(m_chunks, axis=0)
            if self.packed_sign is None:
                self.packed_sign = np.ascontiguousarray(new_s)
                self.alpha_f16 = np.ascontiguousarray(new_a)
                if self.key_bits == 2 and new_m is not None:
                    self.packed_mag = np.ascontiguousarray(new_m)
            else:
                assert self.alpha_f16 is not None
                self.packed_sign = np.ascontiguousarray(np.concatenate([self.packed_sign, new_s], axis=0))
                self.alpha_f16 = np.ascontiguousarray(np.concatenate([self.alpha_f16, new_a], axis=0))
                if self.key_bits == 2 and self.packed_mag is not None and new_m is not None:
                    self.packed_mag = np.ascontiguousarray(np.concatenate([self.packed_mag, new_m], axis=0))
            self.n_entries = int(self.packed_sign.shape[0])

        self.rebuild_index()

        # Maintain or auto-build IVF-RaBitQ coarse clusters when active on CPU (or explicitly configured).
        if self.ivf is not None:
            new_ids = list(range(old_n, self.n_entries))
            self.ivf.append_delta(
                new_ids,
                new_4bit_rows=new_q4 if self.key_bits == 4 else None,
                new_sign_rows=new_s if self.key_bits != 4 else None,
                new_mag_rows=new_m if self.key_bits == 2 else None,
            )
            if len(self.ivf.delta_ids) > max(8192, self.n_entries // 4):
                self.rebuild_ivf()
        elif self._should_auto_build_ivf():
            self.build_ivf(nlist=self.ivf_nlist if (self.ivf_nlist and self.ivf_nlist > 0) else None, nprobe=self.ivf_nprobe)

        return u_canon_out

    def _should_auto_build_ivf(self) -> bool:
        if self.ivf_nlist == 0:
            return False
        n_act = self.n_entries - self._n_erased
        if self.ivf_nlist is not None and self.ivf_nlist > 0:
            return n_act >= max(16, self.ivf_nlist)
        return self.device.type == "cpu" and n_act >= self.ivf_min_docs

    def build_ivf(
        self,
        nlist: int | None = None,
        nprobe: int | None = None,
        n_iter: int = 10,
    ) -> IVFRaBitQIndex:
        """Build (or rebuild) the compact rotated-space IVF-RaBitQ coarse cluster index."""
        n_act = self.n_entries - self._n_erased if self.n_entries > 0 else 0
        if n_act < 16:
            raise ValueError(f"IVF-RaBitQ requires at least 16 active documents, got {n_act}")
        if self.residual_format:
            k_req = recommended_nlist(n_act) if nlist is None else int(nlist)
            if not (1 <= k_req <= 65534):
                raise ValueError(f"nlist must be in [1, 65534], got {k_req}")
            res = self.rebuild_ivf(nlist=k_req, nprobe=nprobe, n_iter=n_iter)
            if res is None:
                raise ValueError("IVF-RaBitQ requires at least 16 active documents.")
            return res
        k = recommended_nlist(self.n_entries) if nlist is None else int(nlist)
        p = (self.ivf_nprobe if self.ivf_nprobe is not None else recommended_nprobe(k)) if nprobe is None else int(nprobe)
        sign_plane = self._sign_plane_for_hamming()
        if sign_plane is None and self.key_bits == 4 and self.packed_4bit is not None:
            sign_plane = self._extract_sign_plane_from_4bit(self.packed_4bit)
        self.ivf = IVFRaBitQIndex.build(
            packed_sign=self.packed_sign if self.key_bits != 4 else None,
            packed_4bit=self.packed_4bit if self.key_bits == 4 else None,
            packed_mag=self.packed_mag if self.key_bits == 2 else None,
            sign_plane_u8=sign_plane,
            erased_mask=self.erased_mask,
            d_key=self.d_key,
            nlist=k,
            nprobe=p,
            n_iter=n_iter,
            seed=self.seed,
            device=str(self.device) if self.device.type == "cuda" else "cpu",
        )
        return self.ivf

    def rebuild_ivf(self, nlist: int | None = None, nprobe: int | None = None, n_iter: int = 10) -> IVFRaBitQIndex | None:
        """Compact IVF clusters from active (`~erased_mask`) rows without renumbering global record IDs."""
        n_act = self.n_entries - self._n_erased if self.n_entries > 0 else 0
        if self.n_entries == 0:
            self.ivf = None
            return None
        if self.residual_format:
            assert self.packed_sign is not None and self.beta_f16 is not None and self.f1b_f16 is not None
            if n_act < 16:
                # Reconstruct surviving residual vectors into beta=0 uncentered form BEFORE dropping centroids!
                if self.ivf is not None and n_act > 0:
                    z_rec = self._reconstruct_residual_z()
                    if self._n_erased > 0:
                        z_rec[self.erased_mask] = 0.0
                    ps_n, ex3_n, _b_n, f1_n, f4_n = self._quantize_residual_fused(z_rec, None, None, is_zero=self.erased_mask if self._n_erased > 0 else None)
                    self._adopt_residual_buffers(
                        ps_n,
                        np.zeros(self.n_entries, dtype=np.float16),
                        f1_n,
                        ex3_n,
                        f4_n,
                        self.erased_mask.copy(),
                    )
                self.ivf = None
                return None

            prev_k = self.ivf.nlist if self.ivf is not None else None
            prev_p = self.ivf.nprobe if self.ivf is not None else None
            if nlist is not None:
                target_k = min(max(1, int(nlist)), max(1, n_act // 4))
            elif self.ivf_nlist == 0:
                target_k = 1
            elif self.ivf_nlist is not None and self.ivf_nlist > 0:
                target_k = min(int(self.ivf_nlist), max(1, n_act // 4))
            elif prev_k is not None and prev_k > 1:
                target_k = min(prev_k, max(1, n_act // 4))
            elif n_act >= self.ivf_min_docs:
                target_k = recommended_nlist(n_act)
            else:
                target_k = 1

            # CSR-only fast path is valid ONLY when no delta rows need assignment and cluster count is unchanged
            if self.ivf is not None and self.ivf.n_delta == 0 and self.ivf.nlist == target_k:
                if nprobe is not None:
                    self.ivf.nprobe = min(self.ivf.nlist, max(1, int(nprobe)))
                self.ivf.rebuild_csr(
                    self.packed_sign,
                    erased_mask=self.erased_mask,
                    beta_f16=self.beta_f16,
                    f1b_f16=self.f1b_f16,
                    Q_T_np=self._Q_T_np,
                    keep_ivf_sign_plane=False,
                )
                return self.ivf

            # Full re-clustering from reconstructed rotated unit vectors (compacts delta_ids & rescales nlist)
            z_rec = self._reconstruct_residual_z()
            k = target_k
            if k == 1:
                p = 1
            elif nprobe is not None:
                p = min(k, max(1, int(nprobe)))
            elif self.ivf_nprobe is not None:
                p = min(k, max(1, int(self.ivf_nprobe)))
            elif prev_k is not None and prev_k > 1 and prev_p is not None:
                p = min(k, max(1, int(prev_p)))
            else:
                p = recommended_nprobe(k)
            if k == 1:
                act_z = z_rec[~self.erased_mask]
                cm = act_z.mean(axis=0, dtype=np.float64)
                cn = float(np.linalg.norm(cm))
                c0 = (cm / cn).astype(np.float32) if cn > 1e-6 else np.zeros(self.d_key, dtype=np.float32)
                c16 = np.ascontiguousarray(c0[None, :].astype(np.float16))
                dc = np.where(self.erased_mask | (cn <= 1e-6), IVF_UNASSIGNED, 0).astype(np.uint16)
            else:
                c16, dc = fit_spherical_kmeans(
                    z=z_rec,
                    nlist=k,
                    d_key=self.d_key,
                    erased_mask=self.erased_mask,
                    n_iter=n_iter,
                    seed=self.seed,
                    device=str(self.device) if self.device.type == "cuda" else "cpu",
                )
            c32 = np.ascontiguousarray(c16.astype(np.float32), dtype=np.float32)
            ps_n, ex3_n, beta_n, f1_n, f4_n = self._quantize_residual_fused(
                z_rec, c32, dc, is_zero=self.erased_mask if self._n_erased > 0 else None
            )
            self._adopt_residual_buffers(ps_n, beta_n, f1_n, ex3_n, f4_n, self.erased_mask.copy())
            self.ivf = IVFRaBitQIndex(
                d_key=self.d_key,
                centroids_f16=c16,
                doc_clusters=dc,
                nprobe=p,
                seed=self.seed,
                device="cpu",
            )
            self.ivf.rebuild_csr(
                self.packed_sign,
                erased_mask=self.erased_mask,
                beta_f16=self.beta_f16,
                f1b_f16=self.f1b_f16,
                Q_T_np=self._Q_T_np,
                keep_ivf_sign_plane=False,
            )
            return self.ivf
        if n_act < 16:
            self.ivf = None
            return None
        prev_k = self.ivf.nlist if self.ivf is not None else None
        prev_p = self.ivf.nprobe if self.ivf is not None else None
        k = nlist if nlist is not None else (self.ivf_nlist if (self.ivf_nlist and self.ivf_nlist > 0) else (prev_k or recommended_nlist(n_act)))
        k = min(k, max(1, n_act // 4))
        p = nprobe if nprobe is not None else (self.ivf_nprobe if self.ivf_nprobe is not None else (prev_p if prev_p is not None else recommended_nprobe(k)))
        p = min(p, k)
        return self.build_ivf(nlist=k, nprobe=p, n_iter=n_iter)

    def _reconstruct_residual_z(self) -> np.ndarray:
        """Reconstruct approximate unit rotated vectors from residual codes for re-clustering."""
        assert self.packed_sign is not None and self.beta_f16 is not None and self.f1b_f16 is not None
        N = self.n_entries
        out = np.zeros((N, self.d_key), dtype=np.float32)
        rb = self.d_key // 8
        ex4_vals = np.array(
            [-0.5, -1.5, -2.5, -3.5, -4.5, -5.5, -6.5, -7.5,
              0.5,  1.5,  2.5,  3.5,  4.5,  5.5,  6.5,  7.5],
            dtype=np.float32,
        )
        dc = self.ivf.doc_clusters if self.ivf is not None else np.full(N, IVF_UNASSIGNED, dtype=np.uint16)
        c32 = self.ivf.centroids_f32 if self.ivf is not None else np.empty((0, self.d_key), dtype=np.float32)
        nlist = int(c32.shape[0])
        for s0 in range(0, N, 16384):
            s1 = min(N, s0 + 16384)
            bits = np.unpackbits(self.packed_sign[s0:s1], axis=-1, bitorder="big")[:, : self.d_key]
            dc_c = dc[s0:s1]
            has_c = dc_c < nlist
            betas = self.beta_f16[s0:s1].astype(np.float32)
            # True residual norm ||r|| = sqrt(max(0, 1 - beta^2)) for assigned rows, 1.0 for unassigned rows
            r_true_norm = np.where(has_c, np.sqrt(np.maximum(0.0, 1.0 - betas * betas)), 1.0).astype(np.float32)
            if self.key_bits == 4 and self.packed_ex3 is not None and self.f4b_f16 is not None:
                p3 = self.packed_ex3[s0:s1].reshape(s1 - s0, rb, 3)
                b0, b1, b2 = p3[:, :, 0], p3[:, :, 1], p3[:, :, 2]
                q8 = np.empty((s1 - s0, rb, 8), dtype=np.uint8)
                q8[:, :, 0] = b0 & 7
                q8[:, :, 1] = (b0 >> 3) & 7
                q8[:, :, 2] = ((b0 >> 6) & 3) | ((b1 & 1) << 2)
                q8[:, :, 3] = (b1 >> 1) & 7
                q8[:, :, 4] = (b1 >> 4) & 7
                q8[:, :, 5] = ((b1 >> 7) & 1) | ((b2 & 3) << 1)
                q8[:, :, 6] = (b2 >> 2) & 7
                q8[:, :, 7] = (b2 >> 5) & 7
                r_dir = ex4_vals[(bits << 3) | q8.reshape(s1 - s0, self.d_key)]
                r_dir_n = np.linalg.norm(r_dir, axis=-1, keepdims=True)
                has_res = self.f4b_f16[s0:s1].astype(np.float32) > 0.0
                r_approx = np.where(
                    (has_res[:, None]) & (r_dir_n > 1e-6),
                    (r_dir / np.maximum(r_dir_n, 1e-6)) * r_true_norm[:, None],
                    0.0,
                ).astype(np.float32)
            else:
                r_dir = bits.astype(np.float32) * 2.0 - 1.0
                has_res = self.f1b_f16[s0:s1].astype(np.float32) > 0.0
                r_approx = np.where(
                    has_res[:, None],
                    r_dir * (r_true_norm[:, None] * self.inv_sqrt_d),
                    0.0,
                ).astype(np.float32)
            if has_c.any():
                r_approx[has_c] += betas[has_c, None] * c32[dc_c[has_c]]
            norms = np.linalg.norm(r_approx, axis=-1, keepdims=True)
            out[s0:s1] = np.where(norms > 1e-6, r_approx / np.maximum(norms, 1e-6), 0.0)
        if self._n_erased > 0:
            out[self.erased_mask] = 0.0
        return out

    @torch.no_grad()
    def update_row(self, idx: int, new_raw_key: torch.Tensor) -> None:
        if idx < 0 or idx >= self.n_entries:
            raise IndexError(f"RaBitQ record_id {idx} out of range [0, {self.n_entries})")
        if self.residual_format:
            assert self.packed_sign is not None and self.beta_f16 is not None and self.f1b_f16 is not None
            z, is_z = self._rotate_unit_with_mask(new_raw_key.reshape(1, -1))
            ps, ex3, _b, f1, f4 = self._quantize_residual_fused(z, None, None, is_zero=is_z)
            if bool(self.erased_mask[idx]):
                self.erased_mask[idx] = False
                self._n_erased = max(0, self._n_erased - 1)
            self.packed_sign[idx] = ps[0]
            self.beta_f16[idx] = np.float16(0.0)
            self.f1b_f16[idx] = f1[0]
            if self.key_bits == 4 and self.packed_ex3 is not None and self.f4b_f16 is not None:
                assert ex3 is not None and f4 is not None
                self.packed_ex3[idx] = ex3[0]
                self.f4b_f16[idx] = f4[0]
            if self.ivf is not None:
                # Zero old CSR/FastScan slot (strided zero-alloc) & emptied centroid; route via delta (cid=0xFFFF, beta=0)
                self.ivf.update_row(idx)
            return
        assert self.alpha_f16 is not None
        z = self._rotate_unit(new_raw_key.reshape(1, -1))
        _, ps, pm, a16, p4 = self._quantize_chunk(z)
        if bool(self.erased_mask[idx]):
            self.erased_mask[idx] = False
            self._n_erased = max(0, self._n_erased - 1)

        if self.key_bits == 4:
            assert self.packed_4bit is not None
            self.packed_4bit[idx] = p4[0]
            self.alpha_f16[idx] = a16[0]
            if self._alpha_f32_cpu is not None:
                self._alpha_f32_cpu[idx] = float(a16[0])
            if self._cpu_sign_plane is not None:
                self._cpu_sign_plane[idx] = self._extract_sign_plane_from_4bit(p4)[0]
                self._bin_index = None
                self._bin_index_dirty = True
            if self._packed4_dev is not None and self._inv_scale_dev is not None:
                self._packed4_dev[idx].copy_(torch.from_numpy(p4[0]).to(self.device))
                self._inv_scale_dev[idx] = float(a16[0])
        elif self.key_bits == 2:
            assert self.packed_sign is not None and self.packed_mag is not None and ps is not None and pm is not None
            self.packed_sign[idx] = ps[0]
            self.packed_mag[idx] = pm[0]
            self.alpha_f16[idx] = a16[0]
            if self._alpha_f32_cpu is not None:
                self._alpha_f32_cpu[idx] = float(a16[0])
            self._bin_index = None
            self._bin_index_dirty = True
            if self._packed2_dev is not None and self._inv_scale_dev is not None:
                sb = np.unpackbits(ps, axis=-1)[:, : self.d_key]
                mb = np.unpackbits(pm, axis=-1)[:, : self.d_key]
                c2 = ((sb << 1) | mb).astype(np.uint8)
                p2 = c2[:, 0::4] | (c2[:, 1::4] << 2) | (c2[:, 2::4] << 4) | (c2[:, 3::4] << 6)
                c_vec = (sb.astype(np.float32) * 2.0 - 1.0) * np.where(mb > 0, _LM2_C1, _LM2_C0).astype(np.float32)
                norm = float(np.linalg.norm(c_vec, axis=-1).clip(min=1e-6)[0])
                a_f = float(a16[0])
                inv_sc = 0.0 if a_f >= 60000.0 else (1.0 / (norm * max(a_f, 1e-4)))
                self._packed2_dev[idx].copy_(torch.from_numpy(np.ascontiguousarray(p2[0])).to(self.device))
                self._inv_scale_dev[idx] = inv_sc
        else:
            assert self.packed_sign is not None and ps is not None
            self.packed_sign[idx] = ps[0]
            self.alpha_f16[idx] = a16[0]
            if self._alpha_f32_cpu is not None:
                self._alpha_f32_cpu[idx] = float(a16[0])
            self._bin_index = None
            self._bin_index_dirty = True

        if self.ivf is not None:
            self.ivf.update_row(idx, new_z_row=z[0])

    @torch.no_grad()
    def erase_row(self, idx: int) -> None:
        """Complete GDPR erasure of row `idx`'s semantic vector from CPU arrays, GPU/MPS buffers, and FAISS heap."""
        if idx < 0 or idx >= self.n_entries:
            raise IndexError(f"RaBitQ record_id {idx} out of range [0, {self.n_entries})")
        if not bool(self.erased_mask[idx]):
            self.erased_mask[idx] = True
            self._n_erased += 1

        if self.residual_format:
            assert self.packed_sign is not None and self.beta_f16 is not None and self.f1b_f16 is not None
            self.packed_sign[idx].fill(0)
            self.beta_f16[idx] = np.float16(0.0)
            self.f1b_f16[idx] = np.float16(0.0)
            if self.key_bits == 4 and self.packed_ex3 is not None and self.f4b_f16 is not None:
                self.packed_ex3[idx].fill(0)
                self.f4b_f16[idx] = np.float16(0.0)
        else:
            assert self.alpha_f16 is not None
            if self.key_bits == 4:
                assert self.packed_4bit is not None
                self.packed_4bit[idx].fill(0)
                self.alpha_f16[idx] = np.float16(0.0)
                if self._alpha_f32_cpu is not None:
                    self._alpha_f32_cpu[idx] = 0.0
                if self._cpu_sign_plane is not None:
                    self._cpu_sign_plane[idx].fill(0)
                    self._bin_index = None
                    self._bin_index_dirty = True
                if self._packed4_dev is not None and self._inv_scale_dev is not None:
                    self._packed4_dev[idx].zero_()
                    self._inv_scale_dev[idx] = 0.0
            else:
                assert self.packed_sign is not None
                self.packed_sign[idx].fill(0)
                self.alpha_f16[idx] = np.float16(65504.0)
                if self._alpha_f32_cpu is not None:
                    self._alpha_f32_cpu[idx] = 65504.0
                if self.key_bits == 2 and self.packed_mag is not None:
                    self.packed_mag[idx].fill(0)
                    if self._packed2_dev is not None and self._inv_scale_dev is not None:
                        self._packed2_dev[idx].zero_()
                        self._inv_scale_dev[idx] = 0.0
                self._bin_index = None
                self._bin_index_dirty = True

        all_erased = bool(self.n_entries > 0 and self._n_erased >= self.n_entries and self.erased_mask.all())
        if self.ivf is not None:
            self.ivf.erase_row(idx, all_erased=all_erased)
            if all_erased:
                self.ivf = None

        if all_erased:
            self.mu_key.zero_()
            self.pcs_key.zero_()
            self._mu_np.fill(0.0)
            self._pcs_np.fill(0.0)
            self._has_abtt_flag = False
            if self._mu_dev is not None:
                self._mu_dev.zero_()
            if self._pcs_dev is not None:
                self._pcs_dev.zero_()

    # ------------------------------------------------------------------
    # WAL Quantized Vector Persistence & Zero-Embedder Replay Helpers
    # ------------------------------------------------------------------

    def _expected_wal_codec(self) -> int:
        if self.residual_format:
            return WAL_VEC_CODEC_EXRABITQ_4B if self.key_bits == 4 else WAL_VEC_CODEC_EXRABITQ_1B
        return WAL_VEC_CODEC_LEGACY_RABITQ

    def _expected_wal_blob_size(self, vec_codec: int) -> int:
        rb = self.d_key // 8
        if vec_codec == WAL_VEC_CODEC_EXRABITQ_4B:
            return 9 + 4 * rb
        if vec_codec == WAL_VEC_CODEC_EXRABITQ_1B:
            return 7 + rb
        if vec_codec == WAL_VEC_CODEC_LEGACY_RABITQ:
            if self.key_bits == 4:
                return 6 + 4 * rb
            if self.key_bits == 2:
                return 6 + 2 * rb
            return 6 + rb
        raise ValueError(f"Unsupported WAL vec_codec={vec_codec}")

    def export_row_wal(self, rid: int) -> tuple[int, bytes]:
        """Serialize quantized row `rid` for WAL append/update replay without re-embedding.

        Returns `(vec_codec, blob)`:
          - `1` (`EXRABITQ_4B`):   `<BH` (flags, cid) + beta_f16 + f1b_f16 + f4b_f16 + sign[D/8] + ex3[3*D/8]
          - `2` (`EXRABITQ_1B`):   `<BH` (flags, cid) + beta_f16 + f1b_f16 + sign[D/8]
          - `3` (`LEGACY_RABITQ`): `<BBH` (flags, key_bits, cid) + alpha_f16 + packed payload
        """
        i = int(rid)
        if i < 0 or i >= self.n_entries:
            raise IndexError(f"RaBitQ record_id {i} out of range [0, {self.n_entries})")
        is_er = bool(self.erased_mask[i])
        flags = 1 if is_er else 0
        cid = IVF_UNASSIGNED if (is_er or self.ivf is None) else int(self.ivf.doc_clusters[i])
        f16_le = np.dtype("<f2")

        if self.residual_format:
            assert self.packed_sign is not None and self.beta_f16 is not None and self.f1b_f16 is not None
            b_bytes = self.beta_f16[i : i + 1].astype(f16_le, copy=False).tobytes()
            f1_bytes = self.f1b_f16[i : i + 1].astype(f16_le, copy=False).tobytes()
            s_bytes = self.packed_sign[i].tobytes()
            if self.key_bits == 4:
                assert self.packed_ex3 is not None and self.f4b_f16 is not None
                f4_bytes = self.f4b_f16[i : i + 1].astype(f16_le, copy=False).tobytes()
                e3_bytes = self.packed_ex3[i].tobytes()
                return (
                    WAL_VEC_CODEC_EXRABITQ_4B,
                    struct.pack("<BH", flags, cid) + b_bytes + f1_bytes + f4_bytes + s_bytes + e3_bytes,
                )
            return (
                WAL_VEC_CODEC_EXRABITQ_1B,
                struct.pack("<BH", flags, cid) + b_bytes + f1_bytes + s_bytes,
            )

        assert self.alpha_f16 is not None
        a_bytes = self.alpha_f16[i : i + 1].astype(f16_le, copy=False).tobytes()
        hdr = struct.pack("<BBH", flags, self.key_bits, cid) + a_bytes
        if self.key_bits == 4:
            assert self.packed_4bit is not None
            payload = self.packed_4bit[i].tobytes()
        elif self.key_bits == 2:
            assert self.packed_sign is not None and self.packed_mag is not None
            payload = self.packed_sign[i].tobytes() + self.packed_mag[i].tobytes()
        else:
            assert self.packed_sign is not None
            payload = self.packed_sign[i].tobytes()
        return WAL_VEC_CODEC_LEGACY_RABITQ, hdr + payload

    def _decode_wal_blob(self, vec_codec: int, blob: bytes) -> dict[str, Any]:
        exp_codec = self._expected_wal_codec()
        if int(vec_codec) != exp_codec:
            raise ValueError(
                f"WAL vec_codec mismatch: got {vec_codec}, expected {exp_codec} "
                f"(residual={self.residual_format}, key_bits={self.key_bits})"
            )
        if not isinstance(blob, (bytes, bytearray, memoryview)):
            raise TypeError(f"WAL blob must be bytes-like, got {type(blob).__name__}")
        raw = bytes(blob)
        exp_sz = self._expected_wal_blob_size(exp_codec)
        if len(raw) != exp_sz:
            raise ValueError(f"Invalid WAL blob size {len(raw)} != expected {exp_sz} for codec {exp_codec}")

        rb = self.d_key // 8
        f16_le = np.dtype("<f2")
        if exp_codec == WAL_VEC_CODEC_EXRABITQ_4B:
            flags, cid = struct.unpack_from("<BH", raw, 0)
            if flags & ~1:
                raise ValueError(f"Unsupported flags=0x{flags:02x} in EXRABITQ_4B WAL blob")
            beta = np.frombuffer(raw, dtype=f16_le, count=1, offset=3)[0].astype(np.float16)
            f1b = np.frombuffer(raw, dtype=f16_le, count=1, offset=5)[0].astype(np.float16)
            f4b = np.frombuffer(raw, dtype=f16_le, count=1, offset=7)[0].astype(np.float16)
            if not (math.isfinite(float(beta)) and math.isfinite(float(f1b)) and math.isfinite(float(f4b))):
                raise ValueError("Non-finite float16 scale in EXRABITQ_4B WAL blob")
            sign = np.frombuffer(raw, dtype=np.uint8, count=rb, offset=9)
            ex3 = np.frombuffer(raw, dtype=np.uint8, count=3 * rb, offset=9 + rb)
            return {
                "erased": bool(flags & 1),
                "cid": int(cid),
                "beta": beta,
                "f1b": f1b,
                "f4b": f4b,
                "sign": sign,
                "ex3": ex3,
            }
        if exp_codec == WAL_VEC_CODEC_EXRABITQ_1B:
            flags, cid = struct.unpack_from("<BH", raw, 0)
            if flags & ~1:
                raise ValueError(f"Unsupported flags=0x{flags:02x} in EXRABITQ_1B WAL blob")
            beta = np.frombuffer(raw, dtype=f16_le, count=1, offset=3)[0].astype(np.float16)
            f1b = np.frombuffer(raw, dtype=f16_le, count=1, offset=5)[0].astype(np.float16)
            if not (math.isfinite(float(beta)) and math.isfinite(float(f1b))):
                raise ValueError("Non-finite float16 scale in EXRABITQ_1B WAL blob")
            sign = np.frombuffer(raw, dtype=np.uint8, count=rb, offset=7)
            return {
                "erased": bool(flags & 1),
                "cid": int(cid),
                "beta": beta,
                "f1b": f1b,
                "sign": sign,
            }

        flags, kb_b, cid = struct.unpack_from("<BBH", raw, 0)
        if flags & ~1:
            raise ValueError(f"Unsupported flags=0x{flags:02x} in LEGACY_RABITQ WAL blob")
        if int(kb_b) != self.key_bits:
            raise ValueError(f"LEGACY_RABITQ WAL blob key_bits={kb_b} != index key_bits={self.key_bits}")
        alpha = np.frombuffer(raw, dtype=f16_le, count=1, offset=4)[0].astype(np.float16)
        if not math.isfinite(float(alpha)):
            raise ValueError("Non-finite alpha_f16 in LEGACY_RABITQ WAL blob")
        out: dict[str, Any] = {"erased": bool(flags & 1), "cid": int(cid), "alpha": alpha}
        if self.key_bits == 4:
            out["p4"] = np.frombuffer(raw, dtype=np.uint8, count=4 * rb, offset=6)
        elif self.key_bits == 2:
            out["sign"] = np.frombuffer(raw, dtype=np.uint8, count=rb, offset=6)
            out["mag"] = np.frombuffer(raw, dtype=np.uint8, count=rb, offset=6 + rb)
        else:
            out["sign"] = np.frombuffer(raw, dtype=np.uint8, count=rb, offset=6)
        return out

    def _validate_residual_wal_row(self, d: dict[str, Any]) -> None:
        """Fail-closed validation of a decoded residual WAL row against live IVF centroid state."""
        if d["erased"]:
            return
        cid = int(d["cid"])
        beta = float(d["beta"])
        if cid == IVF_UNASSIGNED:
            if abs(beta) > 1e-6:
                raise ValueError(
                    f"Residual WAL row has cid=IVF_UNASSIGNED (0xFFFF) with non-zero beta={beta}"
                )
            return
        if self.ivf is None:
            raise ValueError(
                f"Residual WAL row references cluster cid={cid}, but index has no IVF centroids (ivf=None)"
            )
        if cid < 0 or cid >= self.ivf.nlist:
            raise ValueError(
                f"Residual WAL row cluster cid={cid} out of range for nlist={self.ivf.nlist}"
            )
        if bool(self.ivf.dead_cluster_mask[cid]):
            raise ValueError(
                f"Residual WAL row references dead/zeroed cluster cid={cid}"
            )

    def append_quantized_wal_batch(
        self,
        vec_codec: int,
        blobs: list[bytes] | bytes,
        *,
        expected_count: int | None = None,
        allow_erased: bool = True,
    ) -> None:
        """Append pre-quantized WAL blobs bit-exactly with ZERO embedder calls and ZERO re-clustering."""
        if isinstance(blobs, (bytes, bytearray, memoryview)):
            raw_all = bytes(blobs)
            if not raw_all:
                if expected_count is not None and int(expected_count) != 0:
                    raise ValueError(f"Empty WAL payload for expected_count={expected_count}")
                return
            exp_sz = self._expected_wal_blob_size(int(vec_codec))
            if (len(raw_all) % exp_sz) != 0:
                raise ValueError(
                    f"Concatenated WAL payload length {len(raw_all)} not divisible by row size {exp_sz} for codec {vec_codec}"
                )
            n_rows = len(raw_all) // exp_sz
            if expected_count is not None and n_rows != int(expected_count):
                raise ValueError(
                    f"Concatenated WAL payload row count {n_rows} != expected_count {expected_count} for codec {vec_codec}"
                )
            blob_list: list[bytes] = [raw_all[i : i + exp_sz] for i in range(0, len(raw_all), exp_sz)]
        else:
            blob_list = list(blobs)
            if expected_count is not None and len(blob_list) != int(expected_count):
                raise ValueError(
                    f"WAL blob list length {len(blob_list)} != expected_count {expected_count}"
                )
        m = len(blob_list)
        if m == 0:
            return
        # Validate and decode ALL blobs before mutating any state (atomic fail-closed replay)
        decoded = [self._decode_wal_blob(vec_codec, b) for b in blob_list]
        if not allow_erased:
            for d in decoded:
                if d["erased"]:
                    raise ValueError("Erased flag (flags & 1) is not permitted in WAL ADD/UPDATE blobs.")
        if self.residual_format:
            for d in decoded:
                self._validate_residual_wal_row(d)
        old_n = self.n_entries
        new_n = old_n + m
        cids = [d["cid"] for d in decoded]
        er_flags = [d["erased"] for d in decoded]

        if self.residual_format:
            self._ensure_residual_capacity(new_n, exact=False)
            assert self._packed_sign_buf is not None and self._beta_f16_buf is not None and self._f1b_f16_buf is not None
            added_erased = 0
            for off, d in enumerate(decoded):
                dst = old_n + off
                if d["erased"]:
                    self._packed_sign_buf[dst].fill(0)
                    self._beta_f16_buf[dst] = np.float16(0.0)
                    self._f1b_f16_buf[dst] = np.float16(0.0)
                    self._erased_mask_buf[dst] = True
                    if self.key_bits == 4 and self._packed_ex3_buf is not None and self._f4b_f16_buf is not None:
                        self._packed_ex3_buf[dst].fill(0)
                        self._f4b_f16_buf[dst] = np.float16(0.0)
                    added_erased += 1
                else:
                    self._packed_sign_buf[dst] = d["sign"]
                    self._beta_f16_buf[dst] = d["beta"]
                    self._f1b_f16_buf[dst] = d["f1b"]
                    self._erased_mask_buf[dst] = False
                    if self.key_bits == 4 and self._packed_ex3_buf is not None and self._f4b_f16_buf is not None:
                        self._packed_ex3_buf[dst] = d["ex3"]
                        self._f4b_f16_buf[dst] = d["f4b"]
            self._n_erased += added_erased
            self._sync_residual_views(new_n)
            if self.ivf is not None:
                self.ivf.append_wal_rows(cids, er_flags)
                if any((not er) and (cid != IVF_UNASSIGNED) for cid, er in zip(cids, er_flags)):
                    assert self.packed_sign is not None
                    self.ivf.rebuild_csr(
                        self.packed_sign,
                        erased_mask=self.erased_mask,
                        beta_f16=self.beta_f16,
                        f1b_f16=self.f1b_f16,
                        Q_T_np=self._Q_T_np,
                        keep_ivf_sign_plane=False,
                    )
                if len(self.ivf.delta_ids) > max(8192, self.n_entries // 4):
                    self.rebuild_ivf()
            return

        # Legacy RaBitQ (1-bit / 2-bit / 4-bit)
        rb = self.d_key // 8
        new_a = np.empty(m, dtype=np.float16)
        new_er = np.zeros(m, dtype=bool)
        if self.key_bits == 4:
            new_p4 = np.zeros((m, 4 * rb), dtype=np.uint8)
            for off, d in enumerate(decoded):
                new_er[off] = d["erased"]
                if d["erased"]:
                    new_a[off] = np.float16(0.0)
                else:
                    new_a[off] = d["alpha"]
                    new_p4[off] = d["p4"]
            self.packed_4bit = (
                np.ascontiguousarray(new_p4)
                if self.packed_4bit is None
                else np.ascontiguousarray(np.concatenate([self.packed_4bit, new_p4], axis=0))
            )
            self.alpha_f16 = (
                np.ascontiguousarray(new_a)
                if self.alpha_f16 is None
                else np.ascontiguousarray(np.concatenate([self.alpha_f16, new_a], axis=0))
            )
        else:
            new_s = np.zeros((m, rb), dtype=np.uint8)
            new_m = np.zeros((m, rb), dtype=np.uint8) if self.key_bits == 2 else None
            for off, d in enumerate(decoded):
                new_er[off] = d["erased"]
                if d["erased"]:
                    new_a[off] = np.float16(65504.0)
                else:
                    new_a[off] = d["alpha"]
                    new_s[off] = d["sign"]
                    if self.key_bits == 2 and new_m is not None:
                        new_m[off] = d["mag"]
            self.packed_sign = (
                np.ascontiguousarray(new_s)
                if self.packed_sign is None
                else np.ascontiguousarray(np.concatenate([self.packed_sign, new_s], axis=0))
            )
            self.alpha_f16 = (
                np.ascontiguousarray(new_a)
                if self.alpha_f16 is None
                else np.ascontiguousarray(np.concatenate([self.alpha_f16, new_a], axis=0))
            )
            if self.key_bits == 2 and new_m is not None:
                self.packed_mag = (
                    np.ascontiguousarray(new_m)
                    if self.packed_mag is None
                    else np.ascontiguousarray(np.concatenate([self.packed_mag, new_m], axis=0))
                )
        self.erased_mask = np.concatenate([self.erased_mask, new_er]) if old_n > 0 else new_er
        self._n_erased += int(np.count_nonzero(new_er))
        self.n_entries = new_n
        self.rebuild_index()
        if self.ivf is not None:
            self.ivf.append_wal_rows(cids, er_flags)
            if len(self.ivf.delta_ids) > max(8192, self.n_entries // 4):
                self.rebuild_ivf()
        elif self._should_auto_build_ivf() and (self.n_entries - self._n_erased) >= 16:
            self.build_ivf(
                nlist=self.ivf_nlist if (self.ivf_nlist and self.ivf_nlist > 0) else None,
                nprobe=self.ivf_nprobe,
            )

    @torch.no_grad()
    def update_row_wal(self, rid: int, vec_codec: int, blob: bytes, *, allow_erased: bool = True) -> None:
        """Overwrite row `rid` from a pre-quantized WAL blob bit-exactly with ZERO embedder calls."""
        i = int(rid)
        if i < 0 or i >= self.n_entries:
            raise IndexError(f"RaBitQ record_id {i} out of range [0, {self.n_entries})")
        d = self._decode_wal_blob(vec_codec, blob)
        if (not allow_erased) and d["erased"]:
            raise ValueError("Erased flag (flags & 1) is not permitted in WAL ADD/UPDATE blobs.")
        if self.residual_format:
            self._validate_residual_wal_row(d)
        if d["erased"]:
            self.erase_row(i)
            return

        if bool(self.erased_mask[i]):
            self.erased_mask[i] = False
            self._n_erased = max(0, self._n_erased - 1)

        if self.residual_format:
            assert self.packed_sign is not None and self.beta_f16 is not None and self.f1b_f16 is not None
            self.packed_sign[i] = d["sign"]
            self.beta_f16[i] = d["beta"]
            self.f1b_f16[i] = d["f1b"]
            if self.key_bits == 4 and self.packed_ex3 is not None and self.f4b_f16 is not None:
                self.packed_ex3[i] = d["ex3"]
                self.f4b_f16[i] = d["f4b"]
            if self.ivf is not None:
                cid = int(d["cid"])
                self.ivf.update_wal_row(i, cid)
                if cid != IVF_UNASSIGNED:
                    self.ivf.rebuild_csr(
                        self.packed_sign,
                        erased_mask=self.erased_mask,
                        beta_f16=self.beta_f16,
                        f1b_f16=self.f1b_f16,
                        Q_T_np=self._Q_T_np,
                        keep_ivf_sign_plane=False,
                    )
            return

        assert self.alpha_f16 is not None
        a16 = d["alpha"]
        if self.key_bits == 4:
            assert self.packed_4bit is not None
            p4_row = np.array(d["p4"], dtype=np.uint8, copy=True, order="C")
            self.packed_4bit[i] = p4_row
            self.alpha_f16[i] = a16
            if self._alpha_f32_cpu is not None:
                self._alpha_f32_cpu[i] = float(a16)
            if self._cpu_sign_plane is not None:
                self._cpu_sign_plane[i] = self._extract_sign_plane_from_4bit(p4_row[None, :])[0]
                self._bin_index = None
                self._bin_index_dirty = True
            if self._packed4_dev is not None and self._inv_scale_dev is not None:
                self._packed4_dev[i].copy_(torch.from_numpy(p4_row).to(self.device))
                self._inv_scale_dev[i] = float(a16)
        elif self.key_bits == 2:
            assert self.packed_sign is not None and self.packed_mag is not None
            ps_row = np.array(d["sign"], dtype=np.uint8, copy=True, order="C")
            pm_row = np.array(d["mag"], dtype=np.uint8, copy=True, order="C")
            self.packed_sign[i] = ps_row
            self.packed_mag[i] = pm_row
            self.alpha_f16[i] = a16
            if self._alpha_f32_cpu is not None:
                self._alpha_f32_cpu[i] = float(a16)
            self._bin_index = None
            self._bin_index_dirty = True
            if self._packed2_dev is not None and self._inv_scale_dev is not None:
                sb = np.unpackbits(ps_row[None, :], axis=-1)[:, : self.d_key]
                mb = np.unpackbits(pm_row[None, :], axis=-1)[:, : self.d_key]
                c2 = ((sb << 1) | mb).astype(np.uint8)
                p2 = c2[:, 0::4] | (c2[:, 1::4] << 2) | (c2[:, 2::4] << 4) | (c2[:, 3::4] << 6)
                c_vec = (sb.astype(np.float32) * 2.0 - 1.0) * np.where(mb > 0, _LM2_C1, _LM2_C0).astype(np.float32)
                norm = float(np.linalg.norm(c_vec, axis=-1).clip(min=1e-6)[0])
                a_f = float(a16)
                inv_sc = 0.0 if a_f >= 60000.0 else (1.0 / (norm * max(a_f, 1e-4)))
                self._packed2_dev[i].copy_(torch.from_numpy(np.array(p2[0], dtype=np.uint8, copy=True, order="C")).to(self.device))
                self._inv_scale_dev[i] = inv_sc
        else:
            assert self.packed_sign is not None
            self.packed_sign[i] = d["sign"]
            self.alpha_f16[i] = a16
            if self._alpha_f32_cpu is not None:
                self._alpha_f32_cpu[i] = float(a16)
            self._bin_index = None
            self._bin_index_dirty = True

        if self.ivf is not None:
            self.ivf.update_wal_row(i, d["cid"])

    def _sign_plane_for_hamming(self) -> np.ndarray | None:
        if self.key_bits in (1, 2):
            return self.packed_sign
        if self.device.type == "cpu" and self.key_bits == 4:
            return self._cpu_sign_plane
        return None

    def _ensure_bin_index(self) -> None:
        if self.n_entries == 0 or _simd_cpu.HAS_NATIVE_SIMD:
            self._bin_index = None
            self._bin_index_dirty = False
            return
        sign_src = self._sign_plane_for_hamming()
        if sign_src is not None and HAS_FAISS:
            if self._bin_index is None or self._bin_index_dirty or self._bin_index.ntotal != self.n_entries:
                idx = faiss.IndexBinaryFlat(self.d_key)
                idx.add(sign_src)
                self._bin_index = idx
                self._bin_index_dirty = False
        else:
            self._bin_index = None
            self._bin_index_dirty = False

    def rebuild_index(self) -> None:
        self._bin_index_dirty = True
        self._sync_device_index()
        self._ensure_bin_index()

    def memory_bytes(self) -> int:
        ivf_b = self.ivf.disk_bytes() if self.ivf is not None else 0
        if self.residual_format:
            if self.packed_sign is None or self.beta_f16 is None or self.f1b_f16 is None:
                return ivf_b
            tot = int(self.packed_sign.nbytes + self.beta_f16.nbytes + self.f1b_f16.nbytes) + ivf_b
            if self.key_bits == 4 and self.packed_ex3 is not None and self.f4b_f16 is not None:
                tot += int(self.packed_ex3.nbytes + self.f4b_f16.nbytes)
            return tot
        if self.alpha_f16 is None:
            return 0
        if self.key_bits == 4 and self.packed_4bit is not None:
            return int(self.packed_4bit.nbytes + self.alpha_f16.nbytes) + ivf_b
        if self.packed_sign is None:
            return ivf_b
        tot = int(self.packed_sign.nbytes) + int(self.alpha_f16.nbytes) + ivf_b
        if self.key_bits == 2 and self.packed_mag is not None:
            tot += int(self.packed_mag.nbytes)
        return tot

    def get_canonical_anchors(self, idxs: np.ndarray) -> torch.Tensor:
        shape = idxs.shape
        flat = np.clip(idxs.reshape(-1), 0, max(0, self.n_entries - 1))
        if (not self.residual_format) and self.key_bits == 4:
            assert self.packed_4bit is not None
            p = self.packed_4bit[flat]
            lo = (p & 15) >= 8
            hi = (p >> 4) >= 8
            sgn = np.empty((flat.shape[0], self.d_key), dtype=np.float32)
            sgn[:, 0::2] = np.where(lo, 1.0, -1.0)
            sgn[:, 1::2] = np.where(hi, 1.0, -1.0)
            return torch.from_numpy((sgn * self.inv_sqrt_d).reshape(*shape, self.d_key))
        assert self.packed_sign is not None
        bits = np.unpackbits(self.packed_sign[flat], axis=-1)[:, : self.d_key]
        u = ((bits.astype(np.float32) * 2.0 - 1.0) * self.inv_sqrt_d).reshape(*shape, self.d_key)
        return torch.from_numpy(u)

    def _combine_active_mask(
        self,
        active_mask: np.ndarray | torch.Tensor | None = None,
        tombstones: set[int] | None = None,
    ) -> np.ndarray | None:
        has_erased = self._n_erased > 0
        if active_mask is None and not tombstones and not has_erased:
            return None
        if active_mask is not None:
            m = (
                active_mask.detach().cpu().numpy().astype(bool).copy()
                if isinstance(active_mask, torch.Tensor)
                else np.asarray(active_mask, dtype=bool).copy()
            )
            if m.shape != (self.n_entries,):
                raise ValueError(f"active_mask shape {m.shape} != ({self.n_entries},)")
        else:
            m = np.ones(self.n_entries, dtype=bool)
        if has_erased:
            m &= ~self.erased_mask
        if tombstones:
            for tid in tombstones:
                if 0 <= tid < self.n_entries:
                    m[tid] = False
        return m

    def _score_candidates_rotated(
        self, z_q: np.ndarray, cand_idxs: np.ndarray, *, return_anchors: bool = True
    ) -> tuple[np.ndarray, np.ndarray]:
        B, K = cand_idxs.shape
        if self.residual_format:
            assert self.packed_sign is not None and self.beta_f16 is not None and self.f1b_f16 is not None
            fres = self.f4b_f16 if (self.key_bits == 4 and self.f4b_f16 is not None) else self.f1b_f16
            ex3 = self.packed_ex3 if self.key_bits == 4 else None
            dc = (
                self.ivf.doc_clusters
                if self.ivf is not None
                else np.full(self.n_entries, IVF_UNASSIGNED, dtype=np.uint16)
            )
            cents = (
                self.ivf.centroids_f32
                if self.ivf is not None
                else np.empty((0, self.d_key), dtype=np.float32)
            )
            em = self.erased_mask if self._n_erased > 0 else None
            out_sc = np.empty((B, K), dtype=np.float32)
            for qi in range(B):
                out_sc[qi] = _simd_cpu.exrabitq_score_candidates(
                    self.packed_sign, ex3, self.beta_f16, fres, dc, cents, z_q[qi], cand_idxs[qi], erased_mask=em
                )
            if return_anchors:
                safe = np.clip(cand_idxs.reshape(-1), 0, max(0, self.n_entries - 1))
                bits = np.unpackbits(self.packed_sign[safe], axis=-1)[:, : self.d_key]
                u_canon = ((bits.astype(np.float32) * 2.0 - 1.0) * self.inv_sqrt_d).reshape(B, K, self.d_key)
            else:
                u_canon = np.empty((0, 0, 0), dtype=np.float32)
            return out_sc, u_canon

        assert self.alpha_f16 is not None
        valid = (cand_idxs >= 0) & (cand_idxs < self.n_entries)
        safe = np.where(valid, cand_idxs, 0)
        if self._n_erased > 0 and self.erased_mask.size == self.n_entries:
            valid = valid & (~self.erased_mask[safe])
        flat = safe.reshape(-1)

        if self.key_bits == 4:
            assert self.packed_4bit is not None
            if _simd_cpu.HAS_NATIVE_SIMD:
                alpha_f32 = (
                    self._alpha_f32_cpu
                    if self._alpha_f32_cpu is not None and self._alpha_f32_cpu.shape[0] == self.n_entries
                    else self.alpha_f16.astype(np.float32)
                )
                em = self.erased_mask if (self.erased_mask.size == self.n_entries and self.erased_mask.any()) else None
                out_sc = np.empty((B, K), dtype=np.float32)
                for qi in range(B):
                    out_sc[qi] = _simd_cpu.rabitq4_score_candidates(
                        self.packed_4bit, alpha_f32, z_q[qi], cand_idxs[qi], self.lim4, erased_mask=em
                    )
                if return_anchors:
                    p = self.packed_4bit[flat]
                    q_lo = p & 15
                    q_hi = p >> 4
                    sgn = np.empty((flat.shape[0], self.d_key), dtype=np.float32)
                    sgn[:, 0::2] = np.where(q_lo >= 8, 1.0, -1.0)
                    sgn[:, 1::2] = np.where(q_hi >= 8, 1.0, -1.0)
                    u_canon = (sgn * self.inv_sqrt_d).reshape(B, K, self.d_key)
                else:
                    u_canon = np.empty((0, 0, 0), dtype=np.float32)
                return out_sc, u_canon

            p = self.packed_4bit[flat]
            q_lo = p & 15
            q_hi = p >> 4
            # Algebraic linear 4-bit dot product: levels4[q] = (lim4/8)*q - (15/16)*lim4 (exact, zero LUT/interleave!)
            scale_q = np.float32(self.lim4 / 8.0)
            bias_q = np.float32(0.9375 * self.lim4)
            inv_sc = self.alpha_f16[safe].astype(np.float32)
            if B == 1:
                zq0 = z_q[0]
                dot_q = (
                    q_lo.astype(np.float32) @ zq0[0::2]
                    + q_hi.astype(np.float32) @ zq0[1::2]
                )
                s_sem = ((dot_q * scale_q - bias_q * np.float32(zq0.sum())) * inv_sc[0])[None, :]
            else:
                q_lo_b = q_lo.reshape(B, K, -1).astype(np.float32)
                q_hi_b = q_hi.reshape(B, K, -1).astype(np.float32)
                dot_q = (
                    np.einsum("bkd,bd->bk", q_lo_b, z_q[:, 0::2])
                    + np.einsum("bkd,bd->bk", q_hi_b, z_q[:, 1::2])
                )
                s_sem = (dot_q * scale_q - bias_q * z_q.sum(axis=-1, keepdims=True)) * inv_sc
            if return_anchors:
                sgn = np.empty((flat.shape[0], self.d_key), dtype=np.float32)
                sgn[:, 0::2] = np.where(q_lo >= 8, 1.0, -1.0)
                sgn[:, 1::2] = np.where(q_hi >= 8, 1.0, -1.0)
                u_canon = (sgn * self.inv_sqrt_d).reshape(B, K, self.d_key)
            else:
                u_canon = np.empty((0, 0, 0), dtype=np.float32)
            return np.where(valid, s_sem, -1e9).astype(np.float32), u_canon

        assert self.packed_sign is not None
        if self.key_bits == 1 and (not return_anchors) and _simd_cpu.HAS_NATIVE_SIMD:
            alpha_f32 = (
                self._alpha_f32_cpu
                if self._alpha_f32_cpu is not None and self._alpha_f32_cpu.shape[0] == self.n_entries
                else self.alpha_f16.astype(np.float32)
            )
            em = self.erased_mask if (self.erased_mask.size == self.n_entries and self.erased_mask.any()) else None
            out_sc = np.empty((B, K), dtype=np.float32)
            for qi in range(B):
                out_sc[qi] = _simd_cpu.rabitq1_score_candidates(
                    self.packed_sign, alpha_f32, z_q[qi], cand_idxs[qi], erased_mask=em
                )
            return out_sc, np.empty((0, 0, 0), dtype=np.float32)

        s_bits = np.unpackbits(self.packed_sign[flat], axis=-1)[:, : self.d_key]
        sgn = s_bits.astype(np.float32) * 2.0 - 1.0
        u_canon = (sgn * self.inv_sqrt_d).reshape(B, K, self.d_key)
        if self.key_bits == 1:
            c_hat = u_canon
        else:
            assert self.packed_mag is not None
            m_bits = np.unpackbits(self.packed_mag[flat], axis=-1)[:, : self.d_key]
            c_vec = sgn * np.where(m_bits > 0, _LM2_C1, _LM2_C0).astype(np.float32)
            c_hat = (c_vec / np.linalg.norm(c_vec, axis=-1, keepdims=True).clip(min=1e-6)).reshape(B, K, self.d_key)
        alphas = self.alpha_f16[safe].astype(np.float32)
        s_sem = np.where(alphas >= 60000.0, 0.0, np.einsum("bd,bkd->bk", z_q, c_hat) / np.clip(alphas, 1e-4, None))
        return np.where(valid, s_sem, -1e9).astype(np.float32), u_canon

    def score_candidates(
        self,
        raw_keys: torch.Tensor,
        cand_idxs: np.ndarray,
        z_q: np.ndarray | None = None,
        *,
        return_anchors: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        zq = self._rotate_unit(raw_keys) if z_q is None else z_q
        return self._score_candidates_rotated(zq, cand_idxs, return_anchors=return_anchors)

    def _hamming_dists_np(self, db_u8: np.ndarray, q_u8_1d: np.ndarray) -> np.ndarray:
        """Hardware-accelerated uint64 popcount Hamming distance (~8x faster than byte LUT)."""
        if hasattr(np, "bitwise_count"):
            if db_u8.shape[1] % 8 == 0 and db_u8.flags.c_contiguous:
                db64 = db_u8.view(np.uint64)
                q64 = np.ascontiguousarray(q_u8_1d).view(np.uint64)
                return np.bitwise_count(np.bitwise_xor(db64, q64[None, :])).sum(axis=-1, dtype=np.uint16)
            return np.bitwise_count(np.bitwise_xor(db_u8, q_u8_1d[None, :])).sum(axis=-1, dtype=np.uint16)
        return self._popcnt_lut[np.bitwise_xor(db_u8, q_u8_1d[None, :])].sum(axis=-1)

    def _coarse_hamming(
        self,
        q_packed: np.ndarray,
        k_cand: int,
        active_mask: np.ndarray | None = None,
        *,
        z_q: np.ndarray | None = None,
        exact: bool = False,
    ) -> np.ndarray:
        sign_src = self._sign_plane_for_hamming()
        assert sign_src is not None
        B = q_packed.shape[0]
        k_use = min(int(k_cand), self.n_entries)
        if k_use <= 0:
            return np.full((B, max(0, int(k_cand))), -1, dtype=np.int64)

        # Path 1: IVF-RaBitQ coarse cluster slices + native C SIMD (or NumPy fallback) on CPU
        use_ivf = (
            (not exact)
            and self.device.type == "cpu"
            and self.ivf is not None
            and self.ivf.ivf_sign_plane is not None
            and self.ivf.doc_ids is not None
            and z_q is not None
        )
        n_active_mask: int | None = None
        if active_mask is not None:
            n_active_mask = int(np.count_nonzero(active_mask))
            if n_active_mask == 0:
                return np.full((B, k_cand), -1, dtype=np.int64)
            if n_active_mask <= 4096:
                use_ivf = False

        if use_ivf and self.ivf is not None:
            assert self.ivf.ivf_sign_plane is not None and self.ivf.doc_ids is not None
            out = np.full((B, k_cand), -1, dtype=np.int64)
            delta_cache_db: np.ndarray | None = None
            delta_cache_len = -1
            for qi in range(B):
                starts, ends, delta_i32 = self.ivf.get_probe_slices(z_q[qi])
                do_fb = False
                if active_mask is not None:
                    do_fb, _ = self.ivf.should_fallback_exact(
                        starts, ends, delta_i32, k_cand=k_use, active_mask=active_mask, n_active=n_active_mask
                    )
                if do_fb:
                    _, idxs_q = _simd_cpu.hamming_scan_topk(sign_src, q_packed[qi], k_use, active_mask=active_mask)
                else:
                    if delta_i32.size > 0:
                        if delta_cache_db is None or delta_cache_len != int(delta_i32.size):
                            delta_cache_db = np.ascontiguousarray(sign_src[delta_i32], dtype=np.uint8)
                            delta_cache_len = int(delta_i32.size)
                        d_db = delta_cache_db
                        d_ids = delta_i32
                    else:
                        d_db = None
                        d_ids = None
                    _, idxs_q = _simd_cpu.hamming_scan_slices_topk(
                        self.ivf.ivf_sign_plane,
                        self.ivf.doc_ids,
                        starts,
                        ends,
                        q_packed[qi],
                        k_use,
                        delta_db_u8=d_db,
                        delta_doc_ids_i32=d_ids,
                        active_mask=active_mask,
                    )
                take = min(k_cand, int(idxs_q.shape[0]))
                if take > 0:
                    out[qi, :take] = idxs_q[:take]
            return out

        # Path 2: Native zero-allocation C SIMD full Hamming scan (AVX-512 / AVX2 / ARM64 NEON)
        if _simd_cpu.HAS_NATIVE_SIMD:
            out = np.full((B, k_cand), -1, dtype=np.int64)
            for qi in range(B):
                _, idxs_q = _simd_cpu.hamming_scan_topk(sign_src, q_packed[qi], k_use, active_mask=active_mask)
                take = min(k_cand, int(idxs_q.shape[0]))
                if take > 0:
                    out[qi, :take] = idxs_q[:take]
            return out

        # Path 3: Fallback when C SIMD extension is disabled (FAISS binary flat or NumPy bitwise_count)
        self._ensure_bin_index()
        if active_mask is None and self._bin_index is not None:
            _, idxs = self._bin_index.search(q_packed, k_cand)
            return idxs.astype(np.int64)

        if active_mask is not None and self._bin_index is not None:
            n_active = n_active_mask if n_active_mask is not None else int(active_mask.sum())
            if n_active >= int(0.4 * self.n_entries):
                k_try = min(self.n_entries, max(k_cand * 3, k_cand + 64))
                _, raw_idxs = self._bin_index.search(q_packed, k_try)
                out = np.full((B, k_cand), -1, dtype=np.int64)
                all_filled = True
                k_need = min(k_cand, n_active)
                for qi in range(B):
                    kept = [int(i) for i in raw_idxs[qi] if 0 <= int(i) < self.n_entries and bool(active_mask[int(i)])]
                    if len(kept) < k_need:
                        all_filled = False
                        break
                    out[qi, :k_need] = kept[:k_need]
                if all_filled:
                    return out

        if active_mask is not None:
            act_ids = np.flatnonzero(active_mask)
            if len(act_ids) == 0:
                return np.full((B, k_cand), -1, dtype=np.int64)
            sub_packed = np.ascontiguousarray(sign_src[act_ids])
            k_take = min(k_cand, len(act_ids))
            out = np.full((B, k_cand), -1, dtype=np.int64)
            for qi in range(B):
                dists = self._hamming_dists_np(sub_packed, q_packed[qi])
                if k_take < len(act_ids):
                    part = np.argpartition(dists, k_take)[:k_take]
                    chosen = part[np.argsort(dists[part])]
                else:
                    chosen = np.argsort(dists)[:k_take]
                out[qi, :k_take] = act_ids[chosen]
            return out

        k_take = min(k_cand, self.n_entries)
        out = np.full((B, k_cand), -1, dtype=np.int64)
        for qi in range(B):
            dists = self._hamming_dists_np(sign_src, q_packed[qi])
            if k_take < self.n_entries:
                part = np.argpartition(dists, k_take)[:k_take]
                out[qi, :k_take] = part[np.argsort(dists[part])]
            else:
                out[qi, :k_take] = np.argsort(dists)[:k_take]
        return out

    @torch.no_grad()
    def search_asymmetric(
        self,
        raw_keys: torch.Tensor,
        topk: int = 2,
        z_q: np.ndarray | None = None,
        active_mask: np.ndarray | torch.Tensor | None = None,
        *,
        exact: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        assert self.n_entries > 0
        if z_q is not None:
            z_q = np.asarray(z_q, dtype=np.float32)
            if z_q.ndim == 1:
                z_q = z_q[None, :]
            elif z_q.ndim != 2:
                raise ValueError(f"z_q must be 1D or 2D, got shape {z_q.shape}")
            B = int(z_q.shape[0])
        else:
            if isinstance(raw_keys, torch.Tensor):
                if raw_keys.ndim == 1:
                    raw_keys = raw_keys.unsqueeze(0)
                elif raw_keys.ndim != 2:
                    raise ValueError(f"raw_keys must be 1D or 2D, got shape {tuple(raw_keys.shape)}")
                B = int(raw_keys.shape[0])
            else:
                rk = np.asarray(raw_keys, dtype=np.float32)
                if rk.ndim == 1:
                    rk = rk[None, :]
                elif rk.ndim != 2:
                    raise ValueError(f"raw_keys must be 1D or 2D, got shape {rk.shape}")
                raw_keys = rk  # type: ignore[assignment]
                B = int(rk.shape[0])
        k_out = min(topk, self.n_entries)
        eff_mask = self._combine_active_mask(active_mask=active_mask)
        if eff_mask is not None and not eff_mask.any():
            return np.full((B, k_out), -1e9, dtype=np.float32), np.full((B, k_out), -1, dtype=np.int64)

        # Orthogonal Residual IVF-ExRaBitQ (1b or 1b+3b) + 32-vector FastScan path
        if self.residual_format:
            assert self.packed_sign is not None and self.beta_f16 is not None and self.f1b_f16 is not None
            zq = self._rotate_unit(raw_keys) if z_q is None else z_q
            n_act_mask = int(np.count_nonzero(eff_mask)) if eff_mask is not None else self.n_entries
            use_fastscan = (
                (not exact)
                and self.ivf is not None
                and self.ivf.fastscan_blocks is not None
                and self.ivf.cluster_blk_starts is not None
                and self.ivf.offsets is not None
                and self.ivf.doc_ids is not None
                and self.ivf.ivf_beta_f16 is not None
                and self.ivf.ivf_f1b_f16 is not None
                and self.n_entries > 512
                and (eff_mask is None or n_act_mask > 2048)
            )
            out_s = np.full((B, k_out), -1e9, dtype=np.float32)
            out_i = np.full((B, k_out), -1, dtype=np.int64)
            k_cand = min(self.n_entries, max(256, topk * 8, self.rerank_k))

            if use_fastscan and self.ivf is not None:
                assert (
                    self.ivf.fastscan_blocks is not None
                    and self.ivf.cluster_blk_starts is not None
                    and self.ivf.offsets is not None
                    and self.ivf.doc_ids is not None
                    and self.ivf.ivf_beta_f16 is not None
                    and self.ivf.ivf_f1b_f16 is not None
                )
                delta_i32 = (
                    np.ascontiguousarray(self.ivf.delta_ids, dtype=np.int32)
                    if self.ivf.delta_ids
                    else np.empty(0, dtype=np.int32)
                )
                d_sign = np.ascontiguousarray(self.packed_sign[delta_i32], dtype=np.uint8) if delta_i32.size > 0 else None
                d_beta = np.ascontiguousarray(self.beta_f16[delta_i32], dtype=np.float16) if delta_i32.size > 0 else None
                d_f1b = np.ascontiguousarray(self.f1b_f16[delta_i32], dtype=np.float16) if delta_i32.size > 0 else None

                for qi in range(B):
                    if self.ivf.nlist == 1:
                        cids = np.array([0], dtype=np.int32) if not bool(self.ivf.dead_cluster_mask[0]) else np.empty(0, dtype=np.int32)
                        cdots = np.array([float(self.ivf.centroids_f32[0] @ zq[qi])], dtype=np.float32) if cids.size else np.empty(0, dtype=np.float32)
                    else:
                        cids_64 = self.ivf.probe_clusters(zq[qi])
                        cids = cids_64.astype(np.int32, copy=False)
                        cdots = (self.ivf.centroids_f32[cids] @ zq[qi]).astype(np.float32) if cids.size else np.empty(0, dtype=np.float32)
                    starts = self.ivf.offsets[cids] if cids.size else np.empty(0, dtype=np.int64)
                    ends = self.ivf.offsets[cids + 1] if cids.size else np.empty(0, dtype=np.int64)
                    do_fb = False
                    if eff_mask is not None:
                        do_fb, _ = self.ivf.should_fallback_exact(
                            starts, ends, delta_i32, k_cand=k_cand, active_mask=eff_mask, n_active=n_act_mask
                        )
                    if do_fb:
                        act_ids = np.flatnonzero(eff_mask).astype(np.int64)
                        sc_all, _ = self._score_candidates_rotated(zq[qi : qi + 1], act_ids[None, :], return_anchors=False)
                        sc_row = sc_all[0]
                        cand_row = act_ids
                    else:
                        bstarts = self.ivf.cluster_blk_starts[cids] if cids.size else np.empty(0, dtype=np.int64)
                        _, cand_row = _simd_cpu.fastscan_ivf_residual_topk(
                            self.ivf.fastscan_blocks,
                            bstarts,
                            starts,
                            ends,
                            cids,
                            cdots,
                            self.ivf.doc_ids,
                            self.ivf.ivf_beta_f16,
                            self.ivf.ivf_f1b_f16,
                            self.ivf.centroids_f32,
                            zq[qi],
                            k_cand,
                            delta_sign_u8=d_sign,
                            delta_beta_f16=d_beta,
                            delta_f1b_f16=d_f1b,
                            delta_ids_i32=delta_i32 if delta_i32.size > 0 else None,
                            active_mask=eff_mask,
                        )
                        if cand_row.size == 0:
                            continue
                        sc_all, _ = self._score_candidates_rotated(zq[qi : qi + 1], cand_row[None, :], return_anchors=False)
                        sc_row = sc_all[0]
                    k_take = min(k_out, int(cand_row.shape[0]))
                    if k_take > 0:
                        ord_q = np.lexsort((cand_row, -sc_row))[:k_take]
                        out_s[qi, :k_take] = sc_row[ord_q]
                        out_i[qi, :k_take] = cand_row[ord_q]
            else:
                act_ids = np.flatnonzero(eff_mask).astype(np.int64) if eff_mask is not None else np.arange(self.n_entries, dtype=np.int64)
                if act_ids.size > 0:
                    cands_b = np.broadcast_to(act_ids[None, :], (B, act_ids.shape[0])).copy()
                    sc_b, _ = self._score_candidates_rotated(zq, cands_b, return_anchors=False)
                    k_take = min(k_out, int(act_ids.shape[0]))
                    for qi in range(B):
                        ord_q = np.lexsort((act_ids, -sc_b[qi]))[:k_take]
                        out_s[qi, :k_take] = sc_b[qi, ord_q]
                        out_i[qi, :k_take] = act_ids[ord_q]

            bad = (~np.isfinite(out_s)) | (out_s <= -1e8)
            out_i = np.where(bad, -1, out_i)
            out_s = np.where(bad, -1e9, out_s)
            return out_s, out_i

        # Small-N CPU legacy 4-bit: route directly to C SIMD exact scan (avoids PyTorch 0.4ms overhead!)
        if (
            self.device.type == "cpu"
            and self.key_bits == 4
            and _simd_cpu.HAS_NATIVE_SIMD
            and self.n_entries <= 4096
            and self.packed_4bit is not None
        ):
            zq = self._rotate_unit(raw_keys) if z_q is None else z_q
            act_ids = np.flatnonzero(eff_mask).astype(np.int64) if eff_mask is not None else np.arange(self.n_entries, dtype=np.int64)
            cands_b = np.broadcast_to(act_ids[None, :], (B, act_ids.shape[0])).copy()
            sims_cand, _ = self._score_candidates_rotated(zq, cands_b, return_anchors=False)
            k_take = min(k_out, int(act_ids.shape[0]))
            out_s = np.full((B, k_out), -1e9, dtype=np.float32)
            out_i = np.full((B, k_out), -1, dtype=np.int64)
            for qi in range(B):
                ord_q = np.lexsort((act_ids, -sims_cand[qi]))[:k_take]
                out_s[qi, :k_take] = sims_cand[qi, ord_q]
                out_i[qi, :k_take] = act_ids[ord_q]
            bad = (~np.isfinite(out_s)) | (out_s <= -1e8)
            out_i = np.where(bad, -1, out_i)
            out_s = np.where(bad, -1e9, out_s)
            return out_s, out_i

        # Fast 2-stage CPU 4-bit RaBitQ (sign-plane Hamming top-2048 -> exact 4-bit SGEMV, 0 B extra disk!)
        if (
            self.device.type == "cpu"
            and self.key_bits == 4
            and not exact
            and (self.n_entries > 4096 or self.ivf is not None)
            and self._cpu_sign_plane is not None
        ):
            zq = self._rotate_unit(raw_keys) if z_q is None else z_q
            k_cand = min(self.n_entries, max(2048, topk * 16, self.rerank_k))
            if eff_mask is not None:
                act_ids = np.flatnonzero(eff_mask)
                if len(act_ids) <= k_cand:
                    cand_idxs = np.broadcast_to(act_ids[None, :], (B, len(act_ids))).copy()
                else:
                    q_packed = np.ascontiguousarray(np.packbits((zq >= 0.0).astype(np.uint8), axis=-1))
                    cand_idxs = self._coarse_hamming(q_packed, k_cand, active_mask=eff_mask, z_q=zq, exact=False)
            else:
                q_packed = np.ascontiguousarray(np.packbits((zq >= 0.0).astype(np.uint8), axis=-1))
                cand_idxs = self._coarse_hamming(q_packed, k_cand, active_mask=None, z_q=zq, exact=False)
            sims_cand, _ = self._score_candidates_rotated(zq, cand_idxs, return_anchors=False)
            k_take = min(k_out, cand_idxs.shape[1])
            out_s = np.full((B, k_out), -1e9, dtype=np.float32)
            out_i = np.full((B, k_out), -1, dtype=np.int64)
            for qi in range(B):
                sc_row = sims_cand[qi]
                if k_take < sc_row.shape[0]:
                    part = np.argpartition(-sc_row, k_take - 1)[:k_take]
                    ord_q = part[np.argsort(-sc_row[part])]
                else:
                    ord_q = np.argsort(-sc_row)[:k_take]
                out_s[qi, :k_take] = sc_row[ord_q]
                out_i[qi, :k_take] = cand_idxs[qi, ord_q]
            bad = (~np.isfinite(out_s)) | (out_s <= -1e8)
            out_i = np.where(bad, -1, out_i)
            out_s = np.where(bad, -1e9, out_s)
            return out_s, out_i

        if self.key_bits == 4 and self._packed4_dev is not None and self._inv_scale_dev is not None:
            zq_t = torch.from_numpy(z_q).to(self.device) if z_q is not None else self._rotate_unit_dev(raw_keys)
            mask_t = torch.from_numpy(eff_mask).to(self.device) if eff_mask is not None else None
            scores = rabitq4_asymmetric_scan(zq_t, self._packed4_dev, self._inv_scale_dev, self.lim4, active_mask=mask_t)
            vals, idxs = torch.topk(scores, k=k_out, dim=-1, largest=True)
            v_np = vals.cpu().numpy().astype(np.float32)
            i_np = idxs.cpu().numpy().astype(np.int64)
            bad = (~np.isfinite(v_np)) | (v_np <= -1e8)
            i_np = np.where(bad, -1, i_np)
            v_np = np.where(bad, -1e9, v_np)
            return v_np, i_np

        if (
            self.device.type in ("cuda", "mps")
            and self.key_bits == 2
            and self._packed2_dev is not None
            and self._lut2_byte_dev is not None
            and self._inv_scale_dev is not None
        ):
            sdtype = self._scan_dtype()
            zq_g = torch.from_numpy(z_q).to(self.device) if z_q is not None else self._rotate_unit_dev(raw_keys)
            zb = zq_g.to(sdtype)
            scores = torch.empty((B, self.n_entries), device=self.device, dtype=torch.float32)
            chunk_n = 25000 if self.device.type == "cuda" else 16384
            for s0 in range(0, self.n_entries, chunk_n):
                s1 = min(self.n_entries, s0 + chunk_n)
                unp = self._lut2_byte_dev[self._packed2_dev[s0:s1].long()].reshape(s1 - s0, self.d_key)
                scores[:, s0:s1] = (zb @ unp.T).float() * self._inv_scale_dev[s0:s1].unsqueeze(0)
            if eff_mask is not None:
                m_t = torch.from_numpy(eff_mask).to(self.device)
                scores.masked_fill_(~m_t.unsqueeze(0), -1e9)
            vals, idxs = torch.topk(scores, k=k_out, dim=-1, largest=True)
            v_np = vals.cpu().numpy().astype(np.float32)
            i_np = idxs.cpu().numpy().astype(np.int64)
            bad = (~np.isfinite(v_np)) | (v_np <= -1e8)
            i_np = np.where(bad, -1, i_np)
            v_np = np.where(bad, -1e9, v_np)
            return v_np, i_np

        zq = self._rotate_unit(raw_keys) if z_q is None else z_q
        q_packed = np.ascontiguousarray(np.packbits((zq >= 0.0).astype(np.uint8), axis=-1))
        k_cand = min(max(self.rerank_k, topk), self.n_entries)
        cand_idxs = self._coarse_hamming(q_packed, k_cand, active_mask=eff_mask, z_q=zq, exact=exact)
        sims_cand, _ = self._score_candidates_rotated(zq, cand_idxs, return_anchors=False)
        order = np.argsort(-sims_cand, axis=-1)[:, :k_out]
        row_i = np.arange(cand_idxs.shape[0])[:, None]
        out_s = sims_cand[row_i, order].astype(np.float32)
        out_i = cand_idxs[row_i, order].astype(np.int64)
        bad = (~np.isfinite(out_s)) | (out_s <= -1e8)
        out_i = np.where(bad, -1, out_i)
        out_s = np.where(bad, -1e9, out_s)
        return out_s, out_i

    def calibrate_conformal(
        self,
        raw_keys_all: torch.Tensor,
        seed: int = 42,
        q_hi: float = 0.99,
        q_gap: float = 0.98,
        start_id: int = 0,
    ) -> dict[str, float]:
        """Strictly unsupervised spherical-midpoint conformal peak-margin calibration over active rows."""
        start = int(start_id)
        batch_n = int(raw_keys_all.shape[0])
        end = min(self.n_entries, start + batch_n)
        if start < 0 or end - start < 8:
            return {"tau_hi": self.tau_hi, "tau_lo": self.tau_lo, "delta_gap": self.delta_gap}
        local_active = np.flatnonzero(~self.erased_mask[start:end])
        n_act = len(local_active)
        if n_act < 8:
            return {"tau_hi": self.tau_hi, "tau_lo": self.tau_lo, "delta_gap": self.delta_gap}

        rng = np.random.default_rng(seed)
        m = min(1000, n_act)
        pos_a = rng.choice(n_act, size=m, replace=False)
        pos_b = rng.choice(n_act, size=m, replace=False)
        same = pos_a == pos_b
        pos_b[same] = (pos_b[same] + 1) % n_act
        loc_a = local_active[pos_a]
        loc_b = local_active[pos_b]

        k_mid = raw_keys_all[loc_a].float() + raw_keys_all[loc_b].float()
        sims_l, idxs_l = [], []
        k_top = min(6, n_act)
        for q0 in range(0, m, 128):
            s_c, i_c = self.search_asymmetric(k_mid[q0 : q0 + 128], topk=k_top, exact=True)
            sims_l.append(s_c)
            idxs_l.append(i_c)
        sims = np.concatenate(sims_l, axis=0)
        idxs = np.concatenate(idxs_l, axis=0)

        d1_l, gap_l = [], []
        for r in range(m):
            a_i, b_i = start + int(loc_a[r]), start + int(loc_b[r])
            vals = [float(sims[r, c]) for c in range(sims.shape[1]) if int(idxs[r, c]) not in (a_i, b_i, -1)]
            if len(vals) >= 2:
                d1_l.append(vals[0])
                gap_l.append(vals[0] - vals[1])
        if d1_l:
            self.tau_hi = float(np.quantile(d1_l, q_hi))
            self.tau_lo = float(np.median(d1_l))
            self.delta_gap = float(np.quantile(gap_l, q_gap))
        return {
            "tau_hi": round(self.tau_hi, 4),
            "tau_lo": round(self.tau_lo, 4),
            "delta_gap": round(self.delta_gap, 4),
        }

    def query_gated(
        self,
        raw_keys: torch.Tensor,
        tombstones: set[int] | None = None,
        active_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, torch.Tensor, np.ndarray, np.ndarray]:
        eff_mask = self._combine_active_mask(active_mask=active_mask, tombstones=tombstones)
        k_search = min(2, self.n_entries)
        use_exact = self.ivf is not None and self.n_entries <= 200_000
        sims, idxs = self.search_asymmetric(raw_keys, topk=k_search, active_mask=eff_mask, exact=use_exact)
        B = sims.shape[0]
        if self.ivf is not None and not use_exact and B > 0:
            # Guard against IVF missing s2 and inflating s1 - s2 in the margin band [tau_lo, tau_hi)
            borderline = [
                qi for qi in range(B)
                if idxs.shape[1] >= 1 and int(idxs[qi, 0]) >= 0
                and self.tau_lo <= float(sims[qi, 0]) < self.tau_hi
            ]
            if borderline:
                s_ex, i_ex = self.search_asymmetric(raw_keys[borderline], topk=k_search, active_mask=eff_mask, exact=True)
                for loc_i, qi in enumerate(borderline):
                    sims[qi] = s_ex[loc_i]
                    idxs[qi] = i_ex[loc_i]
        bidx = np.full(B, -1, dtype=np.int64)
        s1 = np.full(B, -1e9, dtype=np.float32)
        s2 = np.full(B, -1e9, dtype=np.float32)
        has_s2 = np.zeros(B, dtype=bool)
        for qi in range(B):
            if idxs.shape[1] >= 1 and int(idxs[qi, 0]) >= 0:
                s1[qi] = float(sims[qi, 0])
                bidx[qi] = int(idxs[qi, 0])
            if idxs.shape[1] >= 2 and int(idxs[qi, 1]) >= 0:
                s2[qi] = float(sims[qi, 1])
                has_s2[qi] = True
        valid = bidx >= 0
        # Margin clause requires a real 2nd active candidate (`has_s2`) so 1-row stores never bypass tau_hi!
        hits = valid & ((s1 >= self.tau_hi) | ((s1 >= self.tau_lo) & has_s2 & ((s1 - s2) >= self.delta_gap)))
        safe_bidx = np.where(valid, bidx, 0)
        u_top = self.get_canonical_anchors(safe_bidx)
        return hits, u_top, s1, bidx

    def query_two_tier(
        self,
        raw_keys: torch.Tensor,
        tier2_topk: int = 3,
        tombstones: set[int] | None = None,
        active_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, torch.Tensor, np.ndarray]:
        eff_mask = self._combine_active_mask(active_mask=active_mask, tombstones=tombstones)
        k_out = min(max(2, tier2_topk), self.n_entries)
        use_exact = self.ivf is not None and self.n_entries <= 200_000
        sims, idxs = self.search_asymmetric(raw_keys, topk=k_out, active_mask=eff_mask, exact=use_exact)
        B = sims.shape[0]
        if self.ivf is not None and not use_exact and B > 0:
            borderline = [
                qi for qi in range(B)
                if idxs.shape[1] >= 1 and int(idxs[qi, 0]) >= 0
                and self.tau_lo <= float(sims[qi, 0]) < self.tau_hi
            ]
            if borderline:
                s_ex, i_ex = self.search_asymmetric(raw_keys[borderline], topk=k_out, active_mask=eff_mask, exact=True)
                for loc_i, qi in enumerate(borderline):
                    sims[qi] = s_ex[loc_i]
                    idxs[qi] = i_ex[loc_i]
        top_idxs = np.full((B, k_out), -1, dtype=np.int64)
        s1 = np.full(B, -1e9, dtype=np.float32)
        s2 = np.full(B, -1e9, dtype=np.float32)
        has_s2 = np.zeros(B, dtype=bool)
        for qi in range(B):
            kept = [(float(sc), int(di)) for sc, di in zip(sims[qi], idxs[qi]) if int(di) >= 0]
            if kept:
                s1[qi] = kept[0][0]
            if len(kept) >= 2:
                s2[qi] = kept[1][0]
                has_s2[qi] = True
            for r in range(min(k_out, len(kept))):
                top_idxs[qi, r] = kept[r][1]
        has_any = top_idxs[:, 0] >= 0
        tier1 = has_any & ((s1 >= self.tau_hi) | ((s1 >= self.tau_lo) & has_s2 & ((s1 - s2) >= self.delta_gap)))
        tier2 = has_any & (~tier1) & (s1 >= self.tau_lo)
        safe_top = np.where(top_idxs >= 0, top_idxs, 0)
        u_topk = self.get_canonical_anchors(safe_top)
        return tier1, tier2, u_topk, top_idxs

    def state_dict(self) -> dict[str, Any]:
        return {
            "mu_key": self.mu_key,
            "pcs_key": self.pcs_key,
            "d_key": self.d_key,
            "key_bits": self.key_bits,
            "rerank_k": self.rerank_k,
            "seed": self.seed,
            "packed_sign": self.packed_sign,
            "packed_mag": self.packed_mag,
            "packed_4bit": self.packed_4bit,
            "alpha_f16": self.alpha_f16,
            "erased_mask": self.erased_mask,
            "tau_hi": self.tau_hi,
            "tau_lo": self.tau_lo,
            "delta_gap": self.delta_gap,
        }

    def export_tensors(
        self, omit_seed: bool = False, *, compress: bool = True
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        tensors: dict[str, np.ndarray] = {
            "rabitq.mu_key": self.mu_key.numpy().astype(np.float32),
            "rabitq.pcs_key": self.pcs_key.numpy().astype(np.float32),
        }
        meta: dict[str, Any] = {
            "d_key": self.d_key,
            "key_bits": self.key_bits,
            "rerank_k": self.rerank_k,
            "tau_hi": self.tau_hi,
            "tau_lo": self.tau_lo,
            "delta_gap": self.delta_gap,
        }
        if self.residual_format:
            meta["format"] = "exrabitq"
            n_ent = self.n_entries
            if self.packed_sign is not None:
                tensors["rabitq.packed_sign"] = np.ascontiguousarray(self.packed_sign[:n_ent])
            if self.beta_f16 is not None:
                tensors["rabitq.beta_f16"] = np.ascontiguousarray(self.beta_f16[:n_ent])
            if self.f1b_f16 is not None:
                tensors["rabitq.f1b_f16"] = np.ascontiguousarray(self.f1b_f16[:n_ent])
            if self.key_bits == 4 and self.packed_ex3 is not None and self.f4b_f16 is not None:
                ex3_view = self.packed_ex3[:n_ent]
                tensors["rabitq.f4b_f16"] = np.ascontiguousarray(self.f4b_f16[:n_ent])
                if compress and n_ent >= 256:
                    comp_ex3, c_rows, c_bytes = _zstd_compress_l1_chunked(ex3_view)
                else:
                    comp_ex3, c_rows, c_bytes = None, None, None
                if comp_ex3 is not None:
                    tensors["rabitq.packed_ex3_zstd"] = np.frombuffer(comp_ex3, dtype=np.uint8).copy()
                    if c_rows is not None and c_bytes is not None:
                        meta["ex3_chunk_rows"] = c_rows
                        meta["ex3_chunk_bytes"] = c_bytes
                else:
                    tensors["rabitq.packed_ex3"] = np.ascontiguousarray(ex3_view)
        else:
            if self.packed_sign is not None:
                tensors["rabitq.packed_sign"] = np.ascontiguousarray(self.packed_sign)
            if self.packed_mag is not None:
                tensors["rabitq.packed_mag"] = np.ascontiguousarray(self.packed_mag)
            if self.packed_4bit is not None:
                tensors["rabitq.packed_4bit"] = np.ascontiguousarray(self.packed_4bit)
            if self.alpha_f16 is not None:
                tensors["rabitq.alpha_f16"] = np.ascontiguousarray(self.alpha_f16)
        if self._n_erased > 0 and self.erased_mask.size > 0 and self.erased_mask.any():
            tensors["rabitq.erased_mask"] = np.ascontiguousarray(self.erased_mask.astype(np.uint8))
        if not omit_seed:
            meta["seed"] = self.seed
        if self.ivf is not None:
            ivf_t, ivf_m = self.ivf.export_tensors(omit_seed=omit_seed)
            tensors.update(ivf_t)
            meta["ivf"] = ivf_m
        return tensors, meta

    @classmethod
    def from_tensors(
        cls,
        tensors: dict[str, np.ndarray],
        meta: dict[str, Any],
        device: str = "cpu",
        seed_override: int | None = None,
        *,
        Q_future: concurrent.futures.Future[tuple[np.ndarray, np.ndarray]] | None = None,
        extra_capacity: int = 0,
        ivf_nlist: int | None = None,
        ivf_nprobe: int | None = None,
    ) -> "ConformalRaBitQ":
        mu_np = np.ascontiguousarray(tensors["rabitq.mu_key"], dtype=np.float32)
        pcs_np = np.ascontiguousarray(tensors["rabitq.pcs_key"], dtype=np.float32)
        if not np.isfinite(mu_np).all() or not np.isfinite(pcs_np).all():
            raise ValueError("Non-finite values in rabitq.mu_key / rabitq.pcs_key")
        raw_seed = seed_override if seed_override is not None else meta["seed"]
        if isinstance(raw_seed, bool) or isinstance(meta["d_key"], bool) or isinstance(meta["key_bits"], bool) or isinstance(meta["rerank_k"], bool):
            raise SRMSecurityError("Invalid bool integer field in rabitq metadata.")
        seed = int(raw_seed)
        fmt_str = str(meta.get("format", ""))
        if fmt_str not in ("", "exrabitq"):
            raise SRMSecurityError(f"Unsupported rabitq format: {fmt_str!r}")
        is_res = fmt_str == "exrabitq"
        kb_m = int(meta["key_bits"])
        dk_m = int(meta["d_key"])
        if is_res and kb_m not in (1, 4):
            raise SRMSecurityError(f"exrabitq only supports key_bits in (1, 4), got {kb_m}")
        # Always defer Haar QR until AFTER all tensor, chunk, Zstd, and erased_mask checks succeed
        obj = cls(
            mu_key=torch.from_numpy(mu_np),
            pcs_key=torch.from_numpy(pcs_np),
            d_key=dk_m,
            key_bits=kb_m,
            rerank_k=int(meta["rerank_k"]),
            seed=seed,
            device=device,
            ivf_nlist=ivf_nlist,
            ivf_nprobe=ivf_nprobe,
            residual=is_res,
            _defer_Q=True,
        )
        obj.tau_hi = float(meta["tau_hi"])
        obj.tau_lo = float(meta["tau_lo"])
        obj.delta_gap = float(meta["delta_gap"])
        if not all(math.isfinite(x) for x in (obj.tau_hi, obj.tau_lo, obj.delta_gap)):
            raise ValueError("Non-finite conformal thresholds in rabitq metadata")

        extra_cap = max(0, int(extra_capacity))
        res_bufs: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, int] | None = None
        if is_res:
            for req_k in ("rabitq.packed_sign", "rabitq.beta_f16", "rabitq.f1b_f16"):
                if req_k not in tensors:
                    raise SRMSecurityError(f"Missing required exrabitq tensor: {req_k!r}")
            ps_raw = tensors["rabitq.packed_sign"]
            bf_raw = tensors["rabitq.beta_f16"]
            f1_raw = tensors["rabitq.f1b_f16"]
            rb_m = dk_m // 8
            if ps_raw.ndim != 2 or ps_raw.dtype != np.uint8 or ps_raw.shape[1] != rb_m:
                raise SRMSecurityError(f"Invalid rabitq.packed_sign shape/dtype: {ps_raw.shape} {ps_raw.dtype}")
            n_ent = int(ps_raw.shape[0])
            if bf_raw.ndim != 1 or bf_raw.dtype != np.float16 or bf_raw.shape[0] != n_ent:
                raise SRMSecurityError(f"Invalid rabitq.beta_f16 shape/dtype: {bf_raw.shape} {bf_raw.dtype}")
            if f1_raw.ndim != 1 or f1_raw.dtype != np.float16 or f1_raw.shape[0] != n_ent:
                raise SRMSecurityError(f"Invalid rabitq.f1b_f16 shape/dtype: {f1_raw.shape} {f1_raw.dtype}")
            if not np.isfinite(bf_raw.astype(np.float32)).all():
                raise SRMSecurityError("Non-finite values in rabitq.beta_f16")
            if not np.isfinite(f1_raw.astype(np.float32)).all():
                raise SRMSecurityError("Non-finite values in rabitq.f1b_f16")

            # Validate ALL 4-bit bounds, chunk metadata, and zstd frame headers BEFORE allocating any buffer!
            alloc_cap = n_ent + extra_cap
            ex_row_bytes = rb_m * 3
            f4_raw: np.ndarray | None = None
            has_z = False
            ex3_z: np.ndarray | None = None
            ex3_r: np.ndarray | None = None
            preval_jobs: list[tuple[int, int, int, int]] | None = None
            preval_single = False
            exp_ex3 = n_ent * ex_row_bytes
            if obj.key_bits == 4:
                if "rabitq.f4b_f16" not in tensors:
                    raise SRMSecurityError("Missing required rabitq.f4b_f16 for 4-bit exrabitq.")
                f4_raw = tensors["rabitq.f4b_f16"]
                if f4_raw.ndim != 1 or f4_raw.dtype != np.float16 or f4_raw.shape[0] != n_ent:
                    raise SRMSecurityError(f"Invalid rabitq.f4b_f16 shape/dtype: {f4_raw.shape} {f4_raw.dtype}")
                if not np.isfinite(f4_raw.astype(np.float32)).all():
                    raise SRMSecurityError("Non-finite values in rabitq.f4b_f16")
                has_z = "rabitq.packed_ex3_zstd" in tensors
                has_r = "rabitq.packed_ex3" in tensors
                if has_z == has_r:
                    raise SRMSecurityError("exrabitq 4-bit requires exactly one of packed_ex3_zstd or packed_ex3.")
                if exp_ex3 > _MAX_RABITQ_ZSTD_BYTES or (alloc_cap * ex_row_bytes) > _MAX_RABITQ_ZSTD_BYTES:
                    raise SRMSecurityError(
                        f"exrabitq 4-bit allocation ({alloc_cap} rows x {ex_row_bytes} B) exceeds safety cap {_MAX_RABITQ_ZSTD_BYTES}."
                    )
                if has_z:
                    raw_ex3_z = tensors["rabitq.packed_ex3_zstd"]
                    if not isinstance(raw_ex3_z, np.ndarray) or raw_ex3_z.ndim != 1 or raw_ex3_z.dtype != np.uint8:
                        raise SRMSecurityError("Invalid rabitq.packed_ex3_zstd shape/dtype.")
                    ex3_z = np.ascontiguousarray(raw_ex3_z, dtype=np.uint8)
                    if not _HAS_ZSTD:
                        raise ImportError(
                            "Loading zstd-compressed rabitq.packed_ex3_zstd requires `zstandard>=0.22.0`. Install with `pip install zstandard`."
                        )
                    src_mv_pre = memoryview(ex3_z.reshape(-1)).cast("B")
                    validated_c = _validate_ex3_chunk_meta(
                        meta.get("ex3_chunk_rows"),
                        meta.get("ex3_chunk_bytes"),
                        n_ent=n_ent,
                        row_bytes=ex_row_bytes,
                        compressed_nbytes=len(src_mv_pre),
                        label="rabitq.packed_ex3_zstd",
                    )
                    if validated_c is not None:
                        c_rows, c_bytes = validated_c
                        preval_jobs = []
                        s_off = 0
                        d_off = 0
                        for rv, bv in zip(c_rows, c_bytes):
                            d_len = rv * ex_row_bytes
                            _validate_zstd_frames(
                                src_mv_pre[s_off : s_off + bv], d_len, "rabitq.packed_ex3_zstd", max_frames=1
                            )
                            preval_jobs.append((s_off, s_off + bv, d_off, d_off + d_len))
                            s_off += bv
                            d_off += d_len
                    else:
                        _validate_zstd_frames(
                            src_mv_pre, exp_ex3, "rabitq.packed_ex3_zstd", max_frames=_MAX_EX3_CHUNKS
                        )
                        preval_single = True
                else:
                    if meta.get("ex3_chunk_rows") is not None or meta.get("ex3_chunk_bytes") is not None:
                        raise SRMSecurityError("Uncompressed rabitq.packed_ex3 must not carry ex3_chunk_* metadata.")
                    ex3_r = tensors["rabitq.packed_ex3"]
                    if ex3_r.ndim != 2 or ex3_r.dtype != np.uint8 or ex3_r.shape != (n_ent, ex_row_bytes):
                        raise SRMSecurityError(f"Invalid rabitq.packed_ex3 shape/dtype: {ex3_r.shape} {ex3_r.dtype}")
            elif (alloc_cap * (rb_m + 5)) > _MAX_RABITQ_ZSTD_BYTES:
                raise SRMSecurityError(f"exrabitq 1-bit allocation exceeds safety cap {_MAX_RABITQ_ZSTD_BYTES}.")

            # Validate erased_mask BEFORE allocating large residual arrays (checks raw bytes for both uint8 & bool_)
            if "rabitq.erased_mask" in tensors:
                er_chk = tensors["rabitq.erased_mask"]
                if (
                    not isinstance(er_chk, np.ndarray)
                    or er_chk.ndim != 1
                    or er_chk.shape != (n_ent,)
                    or er_chk.dtype not in (np.uint8, np.bool_)
                    or (er_chk.size > 0 and bool(np.any(er_chk.view(np.uint8) > 1)))
                ):
                    raise SRMSecurityError(
                        f"Invalid rabitq.erased_mask: expected 1D bool/uint8 binary array of len {n_ent}."
                    )

            if extra_cap > 0:
                ps_buf = np.empty((alloc_cap, rb_m), dtype=np.uint8)
                ps_buf[:n_ent] = ps_raw
                bf_buf = np.empty(alloc_cap, dtype=np.float16)
                bf_buf[:n_ent] = bf_raw
                f1_buf = np.empty(alloc_cap, dtype=np.float16)
                f1_buf[:n_ent] = f1_raw
            else:
                ps_buf = np.ascontiguousarray(ps_raw, dtype=np.uint8)
                bf_buf = np.ascontiguousarray(bf_raw, dtype=np.float16)
                f1_buf = np.ascontiguousarray(f1_raw, dtype=np.float16)
            obj.n_entries = n_ent
            ex3_buf: np.ndarray | None = None
            f4_buf: np.ndarray | None = None
            if obj.key_bits == 4:
                assert f4_raw is not None
                if extra_cap > 0:
                    f4_buf = np.empty(alloc_cap, dtype=np.float16)
                    f4_buf[:n_ent] = f4_raw
                else:
                    f4_buf = np.ascontiguousarray(f4_raw, dtype=np.float16)
                if has_z:
                    assert ex3_z is not None
                    ex3_buf = np.empty((alloc_cap, ex_row_bytes), dtype=np.uint8)
                    _zstd_decompress_into_array(
                        ex3_z,
                        ex3_buf,
                        exp_ex3,
                        "rabitq.packed_ex3_zstd",
                        prevalidated_jobs=preval_jobs,
                        prevalidated_single=preval_single,
                    )
                else:
                    assert ex3_r is not None
                    if extra_cap > 0:
                        ex3_buf = np.empty((alloc_cap, ex_row_bytes), dtype=np.uint8)
                        ex3_buf[:n_ent] = ex3_r
                    else:
                        ex3_buf = np.ascontiguousarray(ex3_r, dtype=np.uint8)
            res_bufs = (ps_buf, bf_buf, f1_buf, ex3_buf, f4_buf, n_ent)
        else:
            # Validate erased_mask BEFORE copying legacy arrays
            p4_raw = tensors.get("rabitq.packed_4bit")
            ps_leg_raw = tensors.get("rabitq.packed_sign")
            n_leg = (
                int(p4_raw.shape[0])
                if (obj.key_bits == 4 and p4_raw is not None)
                else (0 if ps_leg_raw is None else int(ps_leg_raw.shape[0]))
            )
            if "rabitq.erased_mask" in tensors:
                er_leg = tensors["rabitq.erased_mask"]
                if (
                    not isinstance(er_leg, np.ndarray)
                    or er_leg.ndim != 1
                    or er_leg.shape != (n_leg,)
                    or er_leg.dtype not in (np.uint8, np.bool_)
                    or (er_leg.size > 0 and bool(np.any(er_leg.view(np.uint8) > 1)))
                ):
                    raise SRMSecurityError(
                        f"Invalid rabitq.erased_mask: expected 1D bool/uint8 binary array of len {n_leg}."
                    )
            obj.packed_sign = np.ascontiguousarray(ps_leg_raw) if ps_leg_raw is not None else None
            obj.packed_mag = np.ascontiguousarray(tensors["rabitq.packed_mag"]) if "rabitq.packed_mag" in tensors else None
            obj.packed_4bit = np.ascontiguousarray(p4_raw) if p4_raw is not None else None
            obj.alpha_f16 = np.ascontiguousarray(tensors["rabitq.alpha_f16"]) if "rabitq.alpha_f16" in tensors else None
            if obj.alpha_f16 is not None and not np.isfinite(obj.alpha_f16.astype(np.float32)).all():
                raise ValueError("Non-finite values in rabitq.alpha_f16")
            obj.n_entries = n_leg

        # Validate erased_mask strictly for both residual and legacy modes (including raw bytes of bool_)
        if "rabitq.erased_mask" in tensors:
            er_raw = tensors["rabitq.erased_mask"]
            if (
                not isinstance(er_raw, np.ndarray)
                or er_raw.ndim != 1
                or er_raw.shape != (obj.n_entries,)
                or er_raw.dtype not in (np.uint8, np.bool_)
                or (er_raw.size > 0 and bool(np.any(er_raw.view(np.uint8) > 1)))
            ):
                raise SRMSecurityError(
                    f"Invalid rabitq.erased_mask: expected 1D bool/uint8 binary array of len {obj.n_entries}."
                )
            er_valid = np.ascontiguousarray(er_raw, dtype=bool)
            n_erased_valid = int(np.count_nonzero(er_valid))
        else:
            er_valid = None
            n_erased_valid = 0

        # Resolve or compute Haar QR matrix strictly AFTER all validation & decompression succeed
        if Q_future is not None:
            q_np, q_t_np = Q_future.result()
            if (
                not isinstance(q_np, np.ndarray)
                or not isinstance(q_t_np, np.ndarray)
                or q_np.shape != (dk_m, dk_m)
                or q_t_np.shape != (dk_m, dk_m)
                or q_np.dtype != np.float32
                or q_t_np.dtype != np.float32
            ):
                raise SRMSecurityError(f"Invalid precomputed Haar rotation shape/dtype for d_key={dk_m}.")
            obj.Q_np, obj._Q_T_np = q_np, q_t_np
        else:
            obj.Q_np, obj._Q_T_np = _build_haar_rotation(dk_m, seed)

        if is_res:
            assert res_bufs is not None
            ps_buf, bf_buf, f1_buf, ex3_buf, f4_buf, n_ent = res_bufs
            alloc_cap = int(ps_buf.shape[0])
            er_buf = np.zeros(alloc_cap, dtype=bool)
            if er_valid is not None:
                er_buf[:n_ent] = er_valid
            obj._n_erased = n_erased_valid
            obj._adopt_residual_buffers(ps_buf, bf_buf, f1_buf, ex3_buf, f4_buf, er_buf, n_entries=n_ent)
        else:
            obj.erased_mask = er_valid if er_valid is not None else np.zeros(obj.n_entries, dtype=bool)
            obj._n_erased = n_erased_valid
            obj.rebuild_index()

        has_ivf_t = ("rabitq.ivf_centroids_f16" in tensors) or ("rabitq.ivf_doc_clusters" in tensors)
        if has_ivf_t or ("ivf" in meta and meta["ivf"] is not None):
            ivf_meta = meta.get("ivf")
            if not isinstance(ivf_meta, dict):
                raise ValueError("Missing or invalid rabitq.ivf metadata alongside IVF tensors.")
            if is_res:
                obj.ivf = IVFRaBitQIndex.from_tensors(
                    tensors,
                    ivf_meta,
                    d_key=obj.d_key,
                    n_docs=obj.n_entries,
                    device="cpu",
                    seed_override=seed,
                    sign_plane_u8=obj.packed_sign,
                    erased_mask=obj.erased_mask,
                    beta_f16=obj.beta_f16,
                    f1b_f16=obj.f1b_f16,
                    Q_T_np=obj._Q_T_np,
                    keep_ivf_sign_plane=False,
                )
            else:
                sp_for_csr = obj._sign_plane_for_hamming() if obj.device.type == "cpu" else None
                obj.ivf = IVFRaBitQIndex.from_tensors(
                    tensors,
                    ivf_meta,
                    d_key=obj.d_key,
                    n_docs=obj.n_entries,
                    device="cpu",
                    seed_override=seed,
                    sign_plane_u8=sp_for_csr,
                    erased_mask=obj.erased_mask,
                )
        return obj

    @classmethod
    def from_state_dict(cls, sd: dict[str, Any], device: str = "cpu") -> "ConformalRaBitQ":
        obj = cls(
            mu_key=sd["mu_key"],
            pcs_key=sd["pcs_key"],
            d_key=int(sd["d_key"]),
            key_bits=int(sd["key_bits"]),
            rerank_k=int(sd["rerank_k"]),
            seed=int(sd["seed"]),
            device=device,
        )
        obj.packed_sign = sd.get("packed_sign")
        obj.packed_mag = sd.get("packed_mag")
        obj.packed_4bit = sd.get("packed_4bit")
        obj.alpha_f16 = sd["alpha_f16"]
        obj.tau_hi = float(sd["tau_hi"])
        obj.tau_lo = float(sd["tau_lo"])
        obj.delta_gap = float(sd["delta_gap"])
        if obj.key_bits == 4 and obj.packed_4bit is not None:
            obj.n_entries = int(obj.packed_4bit.shape[0])
        else:
            obj.n_entries = 0 if obj.packed_sign is None else int(obj.packed_sign.shape[0])
        em = sd.get("erased_mask")
        obj.erased_mask = np.asarray(em, dtype=bool) if em is not None else np.zeros(obj.n_entries, dtype=bool)
        obj._n_erased = int(np.count_nonzero(obj.erased_mask))
        obj.rebuild_index()
        return obj
