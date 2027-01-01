"""Compact, GDPR-safe, mutation-friendly IVF-RaBitQ Coarse Cluster Index.

Provides O(N / (nlist / nprobe)) coarse inverted-file routing strictly in Haar-rotated
`z = u @ Q` unit-vector space for `ConformalRaBitQ` without HNSW pointer bloat
(< 3% extra `.srm` disk overhead).

Layout & security guarantees:
  - Persisted `.srm` v2 tensors:
      * `rabitq.ivf_centroids_f16`: `float16[K, D]` unit centroids in rotated `z`-space (`1 <= K <= 65534`)
      * `rabitq.ivf_doc_clusters`:  `uint16[N]` cluster assignment (`0..K-1`, sentinel `0xFFFF` = erased/unassigned)
  - Deterministic BLAKE2b-seeded k-means RNG (`b"simeron-recall:ivf-kmeans:v1" + pack("<Q", seed)`),
    with zero seed emission in metadata when `omit_seed=True` (Tier-2 keyed vaults).
  - Contiguous CSR RAM layout rebuilt in < 10 ms on load:
      * `offsets: int64[K + 1]`
      * `doc_ids: int32[M]`
      * `ivf_sign_plane: uint8[M, D // 8]` (cache-linear copy sorted by cluster ID)
      * `doc_to_pos: int32[N]` (O(1) slot lookup for in-place `update_row` / `erase_row`)
      * `cluster_active_counts: int64[K]` (per-cluster live document counts)
      * `delta_ids: list[int]` (deduplicated live appended / updated rows scanned unconditionally)
  - Complete GDPR erasure (`erase_row` / `update_row`):
      * Zeroes `ivf_sign_plane[pos]` in-place, marks `doc_ids[pos] = -1`, removes erased rows from
        `delta_ids`, sets `doc_clusters[idx] = 0xFFFF` on erasure, decrements `cluster_active_counts[old_c]`,
        immediately zeroes `centroids_f16[old_c]` & `centroids_f32[old_c]` whenever any cluster's active
        count reaches `0` (preventing 1-doc cluster centroid leaks), masks dead/zeroed centroids to `-inf`
        during both probing and nearest-centroid assignment, and scrubs all centroids when `all_erased=True`.
"""
from __future__ import annotations

import hashlib
import math
import struct
from typing import Any

import numpy as np
import torch

from . import _simd_cpu
from .serialization import SRMSecurityError

DEFAULT_IVF_MIN_DOCS: int = 100000
IVF_UNASSIGNED: int = 0xFFFF  # 65535
_MAX_NLIST: int = 65534
_DEFAULT_CHUNK_SIZE: int = 16384

_LM2_C0: float = 0.45278003
_LM2_C1: float = 1.51041761
_POPCNT_LUT: np.ndarray = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def recommended_nlist(n_docs: int) -> int:
    """Return a clean power-of-2 cluster count (~sqrt(N), clamped to [16, 4096] and <= N // 4)."""
    n = int(n_docs)
    if n <= 0:
        raise ValueError(f"n_docs must be positive, got {n_docs}")
    raw = int(min(4096, max(16, 1 << round(math.log2(max(16.0, math.sqrt(float(n))))))))
    cap = max(1, n // 4)
    return max(1, min(raw, cap))


def recommended_nprobe(nlist: int) -> int:
    """Return default probe count (~8% of clusters, min 16, clamped to <= nlist)."""
    k = int(nlist)
    if k <= 0:
        raise ValueError(f"nlist must be positive, got {nlist}")
    return min(k, max(16, int(round(k * 0.08))))


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, (int, np.integer)) and not isinstance(val, bool)


def _derive_kmeans_rng(seed: int) -> np.random.Generator:
    """Derive deterministic k-means RNG via domain-separated BLAKE2b."""
    digest = hashlib.blake2b(
        b"simeron-recall:ivf-kmeans:v1" + struct.pack("<Q", int(seed) & 0xFFFFFFFFFFFFFFFF),
        digest_size=16,
    ).digest()
    return np.random.default_rng(int.from_bytes(digest, "little"))


def _normalize_rows_f32(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return L2-normalized float32 rows and boolean mask of rows with near-zero or non-finite norm."""
    x_c = np.ascontiguousarray(x, dtype=np.float32)
    norm_fn = getattr(_simd_cpu, "normalize_rows_f32", None)
    if norm_fn is not None and _simd_cpu.HAS_NATIVE_SIMD and x_c.ndim == 2:
        out, is_z, _ = norm_fn(x_c, want_sum=0)
        return out, np.asarray(is_z, dtype=bool)
    finite_row = np.isfinite(x_c).all(axis=-1)
    x_clean = np.where(finite_row[:, None], x_c, np.float32(0.0)) if not bool(finite_row.all()) else x_c
    norms = np.linalg.norm(x_clean, axis=-1, keepdims=True)
    is_zero = (~finite_row) | (~np.isfinite(norms[:, 0])) | (norms[:, 0] < 1e-6)
    safe_norms = np.where(is_zero[:, None], np.float32(1.0), norms)
    out = (x_clean / safe_norms).astype(np.float32, copy=False)
    if is_zero.any():
        out = out.copy()
        out[is_zero] = 0.0
    return np.ascontiguousarray(out, dtype=np.float32), is_zero


def _extract_sign_plane_from_4bit(p4: np.ndarray, d_key: int, chunk_size: int = _DEFAULT_CHUNK_SIZE) -> np.ndarray:
    """Extract exact 1-bit sign plane (`q4 >= 8` iff `z >= 0`) from packed 4-bit nibbles."""
    n = int(p4.shape[0])
    out = np.empty((n, d_key // 8), dtype=np.uint8)
    for s0 in range(0, n, chunk_size):
        s1 = min(n, s0 + chunk_size)
        ch = p4[s0:s1]
        sb = np.empty((s1 - s0, d_key), dtype=np.uint8)
        sb[:, 0::2] = (ch & 0x08) >> 3
        sb[:, 1::2] = (ch & 0x80) >> 7
        out[s0:s1] = np.packbits(sb, axis=-1)
    return np.ascontiguousarray(out, dtype=np.uint8)


def _pack_sign_plane_from_z(z: np.ndarray | torch.Tensor, chunk_size: int = _DEFAULT_CHUNK_SIZE) -> np.ndarray:
    """Pack `z >= 0` into `uint8[N, D // 8]` in bounded-RAM chunks."""
    n, d_key = int(z.shape[0]), int(z.shape[1])
    out = np.empty((n, d_key // 8), dtype=np.uint8)
    for s0 in range(0, n, chunk_size):
        s1 = min(n, s0 + chunk_size)
        ch = z[s0:s1]
        arr = ch.detach().cpu().numpy() if isinstance(ch, torch.Tensor) else np.asarray(ch)
        out[s0:s1] = np.packbits((arr >= 0.0).astype(np.uint8), axis=-1)
    return np.ascontiguousarray(out, dtype=np.uint8)


def _reconstruct_unit_rows(
    indices: np.ndarray | slice,
    *,
    d_key: int,
    z: np.ndarray | torch.Tensor | None = None,
    packed_sign: np.ndarray | None = None,
    packed_4bit: np.ndarray | None = None,
    packed_mag: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct unit rotated float32 vectors for `indices` without materializing the full corpus."""
    if z is not None:
        if isinstance(z, torch.Tensor) and isinstance(indices, np.ndarray):
            ch = z[torch.from_numpy(indices)]
        else:
            ch = z[indices]
        arr = (
            ch.detach().cpu().numpy().astype(np.float32, copy=False)
            if isinstance(ch, torch.Tensor)
            else np.asarray(ch, dtype=np.float32)
        )
        return _normalize_rows_f32(arr)

    if packed_4bit is not None:
        p = np.asarray(packed_4bit[indices], dtype=np.uint8)
        m = int(p.shape[0])
        # levels4[q] is proportional to (q - 7.5); scale cancels on L2 unit normalization
        q_lo = (p & 0x0F).astype(np.float32) - 7.5
        q_hi = (p >> 4).astype(np.float32) - 7.5
        arr = np.empty((m, d_key), dtype=np.float32)
        arr[:, 0::2] = q_lo
        arr[:, 1::2] = q_hi
        return _normalize_rows_f32(arr)

    if packed_sign is not None:
        ps = np.asarray(packed_sign[indices], dtype=np.uint8)
        sb = np.unpackbits(ps, axis=-1)[:, :d_key]
        sgn = sb.astype(np.float32) * 2.0 - 1.0
        if packed_mag is not None:
            pm = np.asarray(packed_mag[indices], dtype=np.uint8)
            mb = np.unpackbits(pm, axis=-1)[:, :d_key]
            arr = sgn * np.where(mb > 0, _LM2_C1, _LM2_C0).astype(np.float32)
            return _normalize_rows_f32(arr)
        inv_sqrt_d = np.float32(1.0 / math.sqrt(float(d_key)))
        arr = np.ascontiguousarray(sgn * inv_sqrt_d, dtype=np.float32)
        return arr, np.zeros(arr.shape[0], dtype=bool)

    raise ValueError("Provide at least one of `z`, `packed_4bit`, or `packed_sign`.")


def _infer_shape(
    *,
    d_key: int | None,
    z: np.ndarray | torch.Tensor | None,
    packed_sign: np.ndarray | None,
    packed_4bit: np.ndarray | None,
) -> tuple[int, int]:
    if z is not None:
        if z.ndim != 2:
            raise ValueError(f"z must be 2D [N, D], got shape {tuple(z.shape)}")
        n, d = int(z.shape[0]), int(z.shape[1])
    elif packed_4bit is not None:
        if packed_4bit.ndim != 2:
            raise ValueError(f"packed_4bit must be 2D [N, D//2], got shape {packed_4bit.shape}")
        n, d = int(packed_4bit.shape[0]), int(packed_4bit.shape[1]) * 2
    elif packed_sign is not None:
        if packed_sign.ndim != 2:
            raise ValueError(f"packed_sign must be 2D [N, D//8], got shape {packed_sign.shape}")
        n, d = int(packed_sign.shape[0]), int(packed_sign.shape[1]) * 8
    else:
        raise ValueError("Provide at least one of `z`, `packed_4bit`, or `packed_sign`.")

    if d_key is not None and int(d_key) != d:
        raise ValueError(f"d_key mismatch: explicit d_key={d_key} != inferred {d}")
    if d <= 0 or (d % 8) != 0:
        raise ValueError(f"d_key must be a positive multiple of 8, got {d}")
    return n, d


def _hamming_u8(db_u8: np.ndarray, q_u8_1d: np.ndarray) -> np.ndarray:
    """Hardware-accelerated uint64 popcount Hamming distance for contiguous `[M, B]` vs `[B]`."""
    if db_u8.shape[0] == 0:
        return np.empty(0, dtype=np.int32)
    q_c = np.ascontiguousarray(q_u8_1d, dtype=np.uint8)
    if hasattr(np, "bitwise_count"):
        if db_u8.shape[1] % 8 == 0 and db_u8.flags.c_contiguous:
            db64 = db_u8.view(np.uint64)
            q64 = q_c.view(np.uint64)
            return np.bitwise_count(np.bitwise_xor(db64, q64[None, :])).sum(axis=-1, dtype=np.int32)
        return np.bitwise_count(np.bitwise_xor(db_u8, q_c[None, :])).sum(axis=-1, dtype=np.int32)
    return _POPCNT_LUT[np.bitwise_xor(db_u8, q_c[None, :])].sum(axis=-1, dtype=np.int32)


def _kmeans_pp_seed_spherical(
    pool_f32: np.ndarray,
    nlist: int,
    rng: np.random.Generator,
    *,
    target_rounds: int = 32,
) -> np.ndarray:
    """Deterministic batched 32-round spherical k-means++ seeding (`cumsum + searchsorted`) over unit vectors."""
    p_n, d = pool_f32.shape
    centroids = np.empty((nlist, d), dtype=np.float32)

    if p_n <= nlist:
        centroids[:p_n] = pool_f32
        if p_n < nlist:
            extra = nlist - p_n
            src = pool_f32[rng.integers(0, p_n, size=extra)]
            noise = rng.standard_normal((extra, d)).astype(np.float32) * 0.05
            c_extra, _ = _normalize_rows_f32(src + noise)
            centroids[p_n:] = c_extra
        return centroids

    first_idx = int(rng.integers(0, p_n))
    centroids[0] = pool_f32[first_idx]
    chosen_mask = np.zeros(p_n, dtype=bool)
    chosen_mask[first_idx] = True

    # Squared chordal distance on unit sphere: ||x - c||^2 = 2 * (1 - x·c)
    max_sim = pool_f32 @ centroids[0]
    rounds = max(1, int(target_rounds))
    step = 1 if nlist <= rounds else max(1, (nlist + rounds - 1) // rounds)

    filled = 1
    while filled < nlist:
        take = min(step, nlist - filled)
        weights = np.clip(1.0 - max_sim, 0.0, 2.0)
        weights[chosen_mask] = 0.0
        w_sum = float(weights.sum(dtype=np.float64))
        if w_sum > 1e-12 and math.isfinite(w_sum):
            cdf = np.cumsum(weights, dtype=np.float64)
            cdf /= cdf[-1]
            picks_l: list[int] = []
            seen: set[int] = set()
            for _ in range(3):
                need = take - len(picks_l)
                if need <= 0:
                    break
                cand = np.minimum(
                    np.searchsorted(cdf, rng.random(need * 2), side="right"),
                    p_n - 1,
                )
                for idx in cand.tolist():
                    if not chosen_mask[idx] and idx not in seen:
                        seen.add(idx)
                        picks_l.append(idx)
                        if len(picks_l) == take:
                            break
            if len(picks_l) < take:
                avail = np.flatnonzero(~chosen_mask)
                rem_need = take - len(picks_l)
                if seen:
                    avail = avail[~np.isin(avail, np.fromiter(seen, dtype=np.int64))]
                extra_picks = rng.choice(avail, size=rem_need, replace=False)
                picks_l.extend(int(i) for i in extra_picks.tolist())
            picks = np.asarray(picks_l[:take], dtype=np.int64)
        else:
            avail = np.flatnonzero(~chosen_mask)
            picks = rng.choice(avail, size=take, replace=False)

        new_c = pool_f32[picks]
        centroids[filled : filled + take] = new_c
        chosen_mask[picks] = True
        filled += take
        if filled < nlist:
            if take == 1:
                sims = pool_f32 @ new_c[0]
            else:
                sims = (pool_f32 @ new_c.T).max(axis=1)
            np.maximum(max_sim, sims, out=max_sim)

    return centroids


@torch.no_grad()
def fit_spherical_kmeans(
    z: np.ndarray | torch.Tensor | None = None,
    *,
    nlist: int,
    d_key: int | None = None,
    packed_sign: np.ndarray | None = None,
    packed_4bit: np.ndarray | None = None,
    packed_mag: np.ndarray | None = None,
    erased_mask: np.ndarray | None = None,
    n_iter: int = 10,
    seed: int = 777,
    device: str = "cpu",
    chunk_size: int = _DEFAULT_CHUNK_SIZE,
    z_is_unit_clean: bool = False,
    return_assignments: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit Spherical K-Means in Haar-rotated unit `z`-space (or chunk-reconstructed from packed codes).

    Returns:
      - `centroids_f16`: contiguous `float16[nlist, D]` unit centroids. Empty clusters are zeroed
        when `return_assignments=True` (after full-corpus assignment); callers passing
        `return_assignments=False` must zero any empty clusters during their own assignment/CSR build.
      - `doc_clusters`: contiguous `uint16[N]` cluster IDs (`0..nlist-1`, `0xFFFF` for erased/zero rows),
        or empty `uint16[0]` when `return_assignments=False`.
    """
    n_docs, d = _infer_shape(d_key=d_key, z=z, packed_sign=packed_sign, packed_4bit=packed_4bit)
    if not _is_strict_int(nlist) or int(nlist) <= 0 or int(nlist) > _MAX_NLIST:
        raise ValueError(f"nlist must be in [1, {_MAX_NLIST}], got {nlist}")
    k = int(nlist)
    if n_docs == 0:
        raise ValueError("Cannot run spherical k-means on 0 documents.")
    if n_iter <= 0:
        raise ValueError(f"n_iter must be positive, got {n_iter}")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    if erased_mask is not None:
        em = np.asarray(erased_mask, dtype=bool)
        if em.shape != (n_docs,):
            raise ValueError(f"erased_mask shape {em.shape} != ({n_docs},)")
        active_ids = np.flatnonzero(~em)
    else:
        em = None
        active_ids = np.arange(n_docs, dtype=np.int64)

    n_active = int(active_ids.shape[0])
    if n_active == 0:
        return (
            np.zeros((k, d), dtype=np.float16),
            np.full(n_docs, IVF_UNASSIGNED, dtype=np.uint16) if return_assignments else np.empty(0, dtype=np.uint16),
        )

    rng = _derive_kmeans_rng(seed)
    use_cuda = torch.device(device).type == "cuda" and torch.cuda.is_available()
    dev = torch.device(device) if use_cuda else torch.device("cpu")

    z_clean_np: np.ndarray | None = None
    if z is not None and z_is_unit_clean:
        if isinstance(z, torch.Tensor):
            z_clean_np = np.ascontiguousarray(z.detach().cpu().numpy(), dtype=np.float32)
        else:
            z_clean_np = np.ascontiguousarray(z, dtype=np.float32)

    # Subsample up to min(N_active, max(65536, nlist * 256)) points with sorted IDs for L2/TLB-friendly gather
    train_cap = min(n_active, max(65536, k * 256))
    if train_cap < n_active:
        train_ids = np.sort(rng.choice(active_ids, size=train_cap, replace=False))
    else:
        train_ids = active_ids

    # Deterministic 32-round k-means++ seeding over a bounded seed pool
    seed_pool_n = min(int(train_ids.shape[0]), max(4096, min(16384, k * 16)))
    if seed_pool_n < int(train_ids.shape[0]):
        seed_ids = np.sort(rng.choice(train_ids, size=seed_pool_n, replace=False))
    else:
        seed_ids = train_ids

    if z_clean_np is not None:
        seed_vecs = np.ascontiguousarray(z_clean_np[seed_ids], dtype=np.float32)
    else:
        seed_vecs, seed_zero = _reconstruct_unit_rows(
            seed_ids,
            d_key=d,
            z=z,
            packed_sign=packed_sign,
            packed_4bit=packed_4bit,
            packed_mag=packed_mag,
        )
        if seed_zero.any():
            seed_vecs = seed_vecs[~seed_zero]
    if seed_vecs.shape[0] == 0:
        return (
            np.zeros((k, d), dtype=np.float16),
            np.full(n_docs, IVF_UNASSIGNED, dtype=np.uint16) if return_assignments else np.empty(0, dtype=np.uint16),
        )

    centroids_f32 = _kmeans_pp_seed_spherical(seed_vecs, k, rng, target_rounds=32)

    # Reuse already-contiguous z_clean_np directly with zero copy when training on all active rows
    if z_clean_np is not None and train_cap == n_active and em is None:
        x_train: np.ndarray | None = z_clean_np
        n_train = int(x_train.shape[0])
    elif z_clean_np is not None and (int(train_ids.shape[0]) * d * 4) <= (1024 * 1024 * 1024):
        x_train = np.ascontiguousarray(z_clean_np[train_ids], dtype=np.float32)
        n_train = int(x_train.shape[0])
    elif (int(train_ids.shape[0]) * d * 4) <= (256 * 1024 * 1024):
        train_chunks: list[np.ndarray] = []
        for s0 in range(0, int(train_ids.shape[0]), chunk_size):
            s1 = min(int(train_ids.shape[0]), s0 + chunk_size)
            ch_v, ch_z = _reconstruct_unit_rows(
                train_ids[s0:s1],
                d_key=d,
                z=z,
                packed_sign=packed_sign,
                packed_4bit=packed_4bit,
                packed_mag=packed_mag,
            )
            if ch_z.any():
                ch_v = ch_v[~ch_z]
            if ch_v.shape[0] > 0:
                train_chunks.append(ch_v)
        if not train_chunks:
            return (
                np.zeros((k, d), dtype=np.float16),
                np.full(n_docs, IVF_UNASSIGNED, dtype=np.uint16) if return_assignments else np.empty(0, dtype=np.uint16),
            )
        x_train = np.ascontiguousarray(np.concatenate(train_chunks, axis=0), dtype=np.float32)
        n_train = int(x_train.shape[0])
    else:
        x_train = None
        n_train = int(train_ids.shape[0])

    # Fast vectorized Spherical K-Means iterations (unbiased IID mini-batching + preallocated scratch buffers)
    batch_per_iter = min(n_train, max(65536, min(131072, k * 64)))
    use_minibatch = batch_per_iter < n_train
    mb_counts = np.zeros(k, dtype=np.float64)
    km_chunk = min(int(chunk_size), 4096)

    km_scatter_fn = getattr(_simd_cpu, "kmeans_argmax_scatter", None)
    argmax_fn = getattr(_simd_cpu, "argmax_rows_f32", None)
    use_c_scatter = (not use_cuda) and (km_scatter_fn is not None)

    sums_np = np.empty((k, d), dtype=np.float32)
    counts_np = np.empty(k, dtype=np.int64)
    sims_buf_t = None if use_cuda else torch.empty((km_chunk, k), dtype=torch.float32)
    sims_buf_np = None if sims_buf_t is None else sims_buf_t.numpy()
    need_x_buf = (use_minibatch and x_train is not None) or (x_train is None and z_clean_np is not None)
    x_buf = np.empty((km_chunk, d), dtype=np.float32) if need_x_buf else None

    for _it in range(int(n_iter)):
        if use_cuda:
            c_t = torch.from_numpy(centroids_f32).to(dev)
            sums_t = torch.zeros((k, d), dtype=torch.float32, device=dev)
            counts_t = torch.zeros(k, dtype=torch.int64, device=dev)
            c_tT = None
        else:
            sums_np.fill(0.0)
            counts_np.fill(0)
            sums_t = torch.from_numpy(sums_np)
            counts_t = None
            c_t = None
            c_tT = torch.from_numpy(centroids_f32).T.contiguous()

        worst_vecs: list[np.ndarray] = []
        worst_sims: list[np.ndarray] = []

        if use_minibatch:
            iter_sel = rng.choice(n_train, size=batch_per_iter, replace=False)
            iter_sel.sort()
        else:
            iter_sel = None

        total_rows = batch_per_iter if use_minibatch else n_train
        for b0 in range(0, total_rows, km_chunk):
            b1 = min(total_rows, b0 + km_chunk)
            if x_train is not None:
                if iter_sel is not None:
                    assert x_buf is not None
                    x_ch = np.take(x_train, iter_sel[b0:b1], axis=0, out=x_buf[: b1 - b0])
                else:
                    x_ch = x_train[b0:b1]
            else:
                idx_ch = train_ids[iter_sel[b0:b1]] if iter_sel is not None else train_ids[b0:b1]
                if z_clean_np is not None:
                    assert x_buf is not None
                    x_ch = np.take(z_clean_np, idx_ch, axis=0, out=x_buf[: idx_ch.shape[0]])
                else:
                    x_ch, ch_zero = _reconstruct_unit_rows(
                        idx_ch,
                        d_key=d,
                        z=z,
                        packed_sign=packed_sign,
                        packed_4bit=packed_4bit,
                        packed_mag=packed_mag,
                    )
                    if ch_zero.any():
                        x_ch = np.ascontiguousarray(x_ch[~ch_zero], dtype=np.float32)
            m = int(x_ch.shape[0])
            if m == 0:
                continue

            if use_cuda and c_t is not None and counts_t is not None:
                x_t = torch.from_numpy(x_ch).to(dev)
                sims_t = x_t @ c_t.T
                best_s_t, assign_t = sims_t.max(dim=1)
                sums_t.index_add_(0, assign_t, x_t)
                counts_t.index_add_(0, assign_t, torch.ones_like(assign_t, dtype=torch.int64))
                keep_w = min(64, m)
                w_vals, w_idx = torch.topk(best_s_t, k=keep_w, largest=False)
                worst_sims.append(w_vals.cpu().numpy())
                worst_vecs.append(x_t[w_idx].cpu().numpy())
            else:
                assert sims_buf_t is not None and sims_buf_np is not None and c_tT is not None
                torch.mm(torch.from_numpy(x_ch), c_tT, out=sims_buf_t[:m])
                sims_np = sims_buf_np[:m]
                if use_c_scatter and km_scatter_fn is not None:
                    _, best_s_np = km_scatter_fn(sims_np, x_ch, sums_np, counts_np)
                else:
                    assign_np = np.argmax(sims_np, axis=1).astype(np.int64)
                    best_s_np = sims_np[np.arange(m), assign_np]
                    sums_t.index_add_(0, torch.from_numpy(assign_np), torch.from_numpy(x_ch))
                    counts_np += np.bincount(assign_np, minlength=k)
                keep_w = min(64, m)
                w_idx = np.argpartition(best_s_np, keep_w - 1)[:keep_w] if keep_w < m else np.arange(m)
                worst_sims.append(best_s_np[w_idx].copy())
                worst_vecs.append(x_ch[w_idx].copy())

        if use_cuda and counts_t is not None:
            sums_cur = sums_t.cpu().numpy()
            counts_cur = counts_t.cpu().numpy()
        else:
            sums_cur = sums_np
            counts_cur = counts_np
        non_empty = counts_cur > 0

        if use_minibatch:
            if non_empty.any():
                ne_idx = np.flatnonzero(non_empty)
                b_means_norm, deg_b = _normalize_rows_f32(sums_cur[ne_idx])
                mb_counts[ne_idx] += counts_cur[ne_idx]
                eta = (counts_cur[ne_idx] / np.maximum(mb_counts[ne_idx], 1.0)).astype(np.float32)[:, None]
                blended = (1.0 - eta) * centroids_f32[ne_idx] + eta * b_means_norm
                new_c, deg = _normalize_rows_f32(blended)
                good = (~deg) & (~deg_b)
                if good.any():
                    centroids_f32[ne_idx[good]] = new_c[good]
                if (~good).any():
                    counts_cur[ne_idx[~good]] = 0
        else:
            if non_empty.any():
                new_c, deg = _normalize_rows_f32(sums_cur[non_empty])
                ne_idx = np.flatnonzero(non_empty)
                good = ~deg
                if good.any():
                    centroids_f32[ne_idx[good]] = new_c[good]
                if deg.any():
                    counts_cur[ne_idx[deg]] = 0

        # Re-seed any empty cluster from the worst-covered active points so clusters stay well-utilized
        empty_idx = np.flatnonzero(counts_cur == 0)
        if empty_idx.size > 0 and worst_vecs:
            all_ws = np.concatenate(worst_sims, axis=0)
            all_wv = np.concatenate(worst_vecs, axis=0)
            ord_w = np.argsort(all_ws)
            for j, cid in enumerate(empty_idx):
                pick = all_wv[ord_w[j % ord_w.shape[0]]]
                if j >= ord_w.shape[0]:
                    pick = pick + rng.standard_normal(d).astype(np.float32) * 0.02
                c_rep, _ = _normalize_rows_f32(pick[None, :])
                centroids_f32[cid] = c_rep[0]
            mb_counts[empty_idx] = 0.0

    # Freeze persisted float16 centroids
    centroids_f16 = np.ascontiguousarray(centroids_f32.astype(np.float16), dtype=np.float16)
    if not return_assignments:
        return centroids_f16, np.empty(0, dtype=np.uint16)

    # Assign ALL N docs in chunks against those exact float16 centroids
    centroids_assign = np.ascontiguousarray(centroids_f16.astype(np.float32), dtype=np.float32)
    doc_clusters = np.empty(n_docs, dtype=np.uint16)

    c_assign_t = torch.from_numpy(centroids_assign).to(dev) if use_cuda else None
    c_assign_tT = None if use_cuda else torch.from_numpy(centroids_assign).T.contiguous()
    for s0 in range(0, n_docs, km_chunk):
        s1 = min(n_docs, s0 + km_chunk)
        m = s1 - s0
        if z_clean_np is not None:
            x_ch = z_clean_np[s0:s1]
            ch_zero = None
        else:
            x_ch, ch_zero = _reconstruct_unit_rows(
                slice(s0, s1),
                d_key=d,
                z=z,
                packed_sign=packed_sign,
                packed_4bit=packed_4bit,
                packed_mag=packed_mag,
            )
        if use_cuda and c_assign_t is not None:
            x_t = torch.from_numpy(x_ch).to(dev)
            assign_ch = (x_t @ c_assign_t.T).argmax(dim=1).cpu().numpy().astype(np.uint16)
        else:
            assert sims_buf_t is not None and sims_buf_np is not None and c_assign_tT is not None
            torch.mm(torch.from_numpy(x_ch), c_assign_tT, out=sims_buf_t[:m])
            sims_np = sims_buf_np[:m]
            if argmax_fn is not None:
                assign_ch, _ = argmax_fn(sims_np, dead_mask=None)
            else:
                assign_ch = np.argmax(sims_np, axis=1).astype(np.uint16)
        if ch_zero is not None and ch_zero.any():
            assign_ch = assign_ch.copy()
            assign_ch[ch_zero] = IVF_UNASSIGNED
        if em is not None:
            em_s = em[s0:s1]
            if em_s.any():
                assign_ch = assign_ch.copy()
                assign_ch[em_s] = IVF_UNASSIGNED
        doc_clusters[s0:s1] = assign_ch

    # Zero any cluster that ended up with 0 assigned active docs (zero residual centroid leak)
    assigned_valid = doc_clusters[doc_clusters < k]
    final_counts = np.bincount(assigned_valid, minlength=k)
    empty_final = final_counts == 0
    if empty_final.any():
        centroids_f16[empty_final] = np.float16(0.0)

    return centroids_f16, np.ascontiguousarray(doc_clusters, dtype=np.uint16)


class IVFRaBitQIndex:
    """Compact, GDPR-safe, mutation-friendly coarse inverted-file cluster index for `ConformalRaBitQ`."""

    def __init__(
        self,
        d_key: int,
        centroids_f16: np.ndarray,
        doc_clusters: np.ndarray,
        *,
        nprobe: int | None = None,
        seed: int = 777,
        device: str = "cpu",
    ) -> None:
        if not _is_strict_int(d_key) or int(d_key) <= 0 or (int(d_key) % 8) != 0:
            raise ValueError(f"d_key must be a positive multiple of 8, got {d_key}")
        self.d_key: int = int(d_key)

        c16 = np.array(centroids_f16, dtype=np.float16, copy=True, order="C")
        if c16.ndim != 2 or c16.shape[1] != self.d_key:
            raise ValueError(f"centroids_f16 shape {c16.shape} incompatible with d_key={self.d_key}")
        k = int(c16.shape[0])
        if k <= 0 or k > _MAX_NLIST:
            raise ValueError(f"nlist must be in [1, {_MAX_NLIST}], got {k}")
        c32 = np.ascontiguousarray(c16.astype(np.float32), dtype=np.float32)
        if not np.isfinite(c32).all():
            raise ValueError("Non-finite values in IVF centroids_f16")

        dc = np.array(doc_clusters, dtype=np.uint16, copy=True, order="C")
        if dc.ndim != 1:
            raise ValueError(f"doc_clusters must be 1D, got shape {dc.shape}")
        if dc.size > 0 and bool(((dc >= k) & (dc != IVF_UNASSIGNED)).any()):
            raise ValueError(f"doc_clusters contains out-of-range cluster IDs for nlist={k}")

        self.nlist: int = k
        if nprobe is None:
            self.nprobe: int = recommended_nprobe(k)
        else:
            if not _is_strict_int(nprobe) or int(nprobe) <= 0:
                raise ValueError(f"nprobe must be a positive integer, got {nprobe}")
            self.nprobe = min(k, int(nprobe))
        self.seed: int = int(seed)
        self.device: str = str(device)

        self.centroids_f16: np.ndarray = c16
        self.centroids_f32: np.ndarray = c32
        self._dead_mask: np.ndarray = np.linalg.norm(self.centroids_f32, axis=-1) < 1e-6

        # Capacity-backed 1D views for O(1) amortized incremental appends while keeping exact shape (N,)
        n_docs = int(dc.shape[0])
        cap = max(64, n_docs)
        self._n_docs: int = n_docs
        self._doc_clusters_buf: np.ndarray = np.full(cap, IVF_UNASSIGNED, dtype=np.uint16)
        if n_docs > 0:
            self._doc_clusters_buf[:n_docs] = dc
        self.doc_clusters: np.ndarray = self._doc_clusters_buf[:n_docs]

        # Per-cluster active doc counts (synchronized across build, CSR rebuild, append, update, erase)
        valid_dc = self.doc_clusters[self.doc_clusters < k]
        self.cluster_active_counts: np.ndarray = np.bincount(valid_dc, minlength=k).astype(np.int64)

        # Contiguous CSR RAM layout (populated by `rebuild_csr`)
        self.offsets: np.ndarray | None = None
        self.doc_ids: np.ndarray | None = None
        self.ivf_sign_plane: np.ndarray | None = None
        self.fastscan_blocks: np.ndarray | None = None
        self.cluster_blk_starts: np.ndarray | None = None
        self.ivf_beta_f16: np.ndarray | None = None
        self.ivf_f1b_f16: np.ndarray | None = None
        self.centroids_raw_f32: np.ndarray | None = None
        self._Q_T_np: np.ndarray | None = None
        self._doc_to_pos_buf: np.ndarray = np.full(cap, -1, dtype=np.int32)
        self.doc_to_pos: np.ndarray = self._doc_to_pos_buf[:n_docs]

        self.delta_ids: list[int] = []
        self._delta_pos: dict[int, int] = {}
        self._delta_i32_cache: np.ndarray | None = None
        self.last_n_scanned: int = 0
        self.last_n_probed_active: int = 0
        self.last_used_exact_fallback: bool = False

    @staticmethod
    def should_activate(n_docs: int, min_docs: int = DEFAULT_IVF_MIN_DOCS) -> bool:
        """Return True when corpus size meets the auto-activation threshold."""
        return int(n_docs) >= int(min_docs)

    @property
    def n_docs(self) -> int:
        return self._n_docs

    @property
    def n_assigned(self) -> int:
        return int(np.count_nonzero(self.doc_clusters < self.nlist))

    @property
    def n_delta(self) -> int:
        return len(self.delta_ids)

    @property
    def dead_cluster_mask(self) -> np.ndarray:
        """Boolean mask `[K]` where True indicates a dead/zeroed centroid (masked to `-inf`)."""
        return self._dead_mask

    @property
    def live_cluster_count(self) -> int:
        return int(np.count_nonzero(~self._dead_mask))

    @property
    def needs_rebuild(self) -> bool:
        """Advisory flag when delta buffer exceeds max(4096, N // 8)."""
        return len(self.delta_ids) > max(4096, self._n_docs // 8)

    def _ensure_capacity(self, new_n: int) -> None:
        if new_n <= self._doc_clusters_buf.shape[0]:
            return
        new_cap = max(new_n, self._doc_clusters_buf.shape[0] * 2)
        new_dc = np.full(new_cap, IVF_UNASSIGNED, dtype=np.uint16)
        new_dc[: self._n_docs] = self._doc_clusters_buf[: self._n_docs]
        self._doc_clusters_buf = new_dc

        new_d2p = np.full(new_cap, -1, dtype=np.int32)
        new_d2p[: self._n_docs] = self._doc_to_pos_buf[: self._n_docs]
        self._doc_to_pos_buf = new_d2p

        self.doc_clusters = self._doc_clusters_buf[: self._n_docs]
        self.doc_to_pos = self._doc_to_pos_buf[: self._n_docs]

    def _kill_cluster(self, cid: int) -> None:
        """Immediately zero an emptied cluster's centroids so no deleted doc's embedding can linger."""
        self.centroids_f16[cid].fill(0)
        self.centroids_f32[cid].fill(0.0)
        if self.centroids_raw_f32 is not None:
            self.centroids_raw_f32[cid].fill(0.0)
        self._dead_mask[cid] = True

    def _decrement_cluster(self, cid: int) -> None:
        if 0 <= cid < self.nlist:
            new_cnt = int(self.cluster_active_counts[cid]) - 1
            if new_cnt <= 0:
                self.cluster_active_counts[cid] = 0
                self._kill_cluster(cid)
            else:
                self.cluster_active_counts[cid] = new_cnt

    def assign_nearest_centroids(
        self,
        *,
        z: np.ndarray | torch.Tensor | None = None,
        packed_sign: np.ndarray | None = None,
        packed_4bit: np.ndarray | None = None,
        packed_mag: np.ndarray | None = None,
        chunk_size: int = _DEFAULT_CHUNK_SIZE,
    ) -> np.ndarray:
        """Assign each rotated vector to its nearest non-dead centroid (masking dead centroids to `-inf`)."""
        if z is not None:
            if isinstance(z, torch.Tensor):
                n_rows = 1 if z.ndim == 1 else int(z.shape[0])
                z_2d: np.ndarray | torch.Tensor | None = z.reshape(1, self.d_key) if z.ndim == 1 else z
            else:
                arr = np.asarray(z, dtype=np.float32)
                n_rows = 1 if arr.ndim == 1 else int(arr.shape[0])
                z_2d = arr.reshape(1, self.d_key) if arr.ndim == 1 else arr
            p4_2d = None
            ps_2d = None
            pm_2d = None
        elif packed_4bit is not None:
            arr4 = np.asarray(packed_4bit, dtype=np.uint8)
            p4_2d = arr4.reshape(1, self.d_key // 2) if arr4.ndim == 1 else arr4
            n_rows = int(p4_2d.shape[0])
            z_2d = None
            ps_2d = None
            pm_2d = None
        elif packed_sign is not None:
            arrs = np.asarray(packed_sign, dtype=np.uint8)
            ps_2d = arrs.reshape(1, self.d_key // 8) if arrs.ndim == 1 else arrs
            n_rows = int(ps_2d.shape[0])
            pm_2d = None
            if packed_mag is not None:
                arrm = np.asarray(packed_mag, dtype=np.uint8)
                pm_2d = arrm.reshape(1, self.d_key // 8) if arrm.ndim == 1 else arrm
            z_2d = None
            p4_2d = None
        else:
            raise ValueError("Provide at least one of `z`, `packed_4bit`, or `packed_sign`.")

        if n_rows == 0:
            return np.empty(0, dtype=np.uint16)
        if bool(self._dead_mask.all()):
            return np.full(n_rows, IVF_UNASSIGNED, dtype=np.uint16)

        out = np.empty(n_rows, dtype=np.uint16)
        has_dead = bool(self._dead_mask.any())
        dead_arg = self._dead_mask if has_dead else None
        argmax_fn = getattr(_simd_cpu, "argmax_rows_f32", None)
        eff_chunk = min(int(chunk_size), 4096)
        c_tT = torch.from_numpy(self.centroids_f32).T.contiguous()
        sims_buf_t = torch.empty((min(eff_chunk, n_rows), self.nlist), dtype=torch.float32)
        sims_buf_np = sims_buf_t.numpy()
        for s0 in range(0, n_rows, eff_chunk):
            s1 = min(n_rows, s0 + eff_chunk)
            m = s1 - s0
            x_ch, is_zero = _reconstruct_unit_rows(
                slice(s0, s1),
                d_key=self.d_key,
                z=z_2d,
                packed_sign=ps_2d,
                packed_4bit=p4_2d,
                packed_mag=pm_2d,
            )
            torch.mm(torch.from_numpy(x_ch), c_tT, out=sims_buf_t[:m])
            sims = sims_buf_np[:m]
            if argmax_fn is not None:
                best, _ = argmax_fn(sims, dead_mask=dead_arg)
            else:
                if has_dead:
                    sims[:, self._dead_mask] = -np.inf
                best = np.argmax(sims, axis=1).astype(np.uint16)
            if is_zero.any():
                best = best.copy()
                best[is_zero] = IVF_UNASSIGNED
            out[s0:s1] = best
        return out

    @classmethod
    def build(
        cls,
        *,
        z: np.ndarray | torch.Tensor | None = None,
        packed_sign: np.ndarray | None = None,
        packed_4bit: np.ndarray | None = None,
        packed_mag: np.ndarray | None = None,
        sign_plane_u8: np.ndarray | None = None,
        erased_mask: np.ndarray | None = None,
        d_key: int | None = None,
        nlist: int | None = None,
        nprobe: int | None = None,
        n_iter: int = 10,
        seed: int = 777,
        device: str = "cpu",
        chunk_size: int = _DEFAULT_CHUNK_SIZE,
    ) -> "IVFRaBitQIndex":
        """Train spherical k-means clusters in rotated `z`-space and build the contiguous CSR RAM layout."""
        n_docs, d = _infer_shape(d_key=d_key, z=z, packed_sign=packed_sign, packed_4bit=packed_4bit)
        if n_docs == 0:
            raise ValueError("Cannot build IVFRaBitQIndex on 0 documents.")

        k = recommended_nlist(n_docs) if nlist is None else int(nlist)
        if k <= 0 or k > _MAX_NLIST:
            raise ValueError(f"nlist must be in [1, {_MAX_NLIST}], got {k}")
        if k > n_docs:
            raise ValueError(f"nlist ({k}) cannot exceed n_docs ({n_docs})")

        centroids_f16, doc_clusters = fit_spherical_kmeans(
            z=z,
            nlist=k,
            d_key=d,
            packed_sign=packed_sign,
            packed_4bit=packed_4bit,
            packed_mag=packed_mag,
            erased_mask=erased_mask,
            n_iter=n_iter,
            seed=seed,
            device=device,
            chunk_size=chunk_size,
        )
        obj = cls(
            d_key=d,
            centroids_f16=centroids_f16,
            doc_clusters=doc_clusters,
            nprobe=nprobe,
            seed=seed,
            device=device,
        )

        # Build CSR automatically using the provided or derived sign plane
        if sign_plane_u8 is not None:
            sp = sign_plane_u8
        elif packed_sign is not None:
            sp = packed_sign
        elif packed_4bit is not None:
            sp = _extract_sign_plane_from_4bit(packed_4bit, d, chunk_size=chunk_size)
        else:
            assert z is not None
            sp = _pack_sign_plane_from_z(z, chunk_size=chunk_size)

        obj.rebuild_csr(sp, erased_mask=erased_mask)
        return obj

    def rebuild_csr(
        self,
        sign_plane_u8: np.ndarray,
        erased_mask: np.ndarray | None = None,
        *,
        beta_f16: np.ndarray | None = None,
        f1b_f16: np.ndarray | None = None,
        Q_T_np: np.ndarray | None = None,
        keep_ivf_sign_plane: bool = True,
    ) -> None:
        """Build contiguous cluster-sorted CSR RAM layout (and optional 32-vec FastScan blocks) in < 10 ms."""
        sp = np.asarray(sign_plane_u8, dtype=np.uint8)
        expected_bytes = self.d_key // 8
        if sp.ndim != 2 or sp.shape != (self._n_docs, expected_bytes):
            raise ValueError(
                f"sign_plane_u8 shape {sp.shape} != expected ({self._n_docs}, {expected_bytes})"
            )

        if erased_mask is None:
            active = np.ones(self._n_docs, dtype=bool)
        else:
            em = np.asarray(erased_mask, dtype=bool)
            if em.shape != (self._n_docs,):
                raise ValueError(f"erased_mask shape {em.shape} != ({self._n_docs},)")
            active = ~em
            if em.any():
                self.doc_clusters[em] = IVF_UNASSIGNED

        dc = self.doc_clusters
        if dc.size > 0 and bool(((dc >= self.nlist) & (dc != IVF_UNASSIGNED)).any()):
            raise ValueError(f"doc_clusters contains out-of-range cluster IDs for nlist={self.nlist}")

        assigned_active = active & (dc < self.nlist)
        if assigned_active.any() and bool(self._dead_mask.any()):
            on_dead = assigned_active.copy()
            on_dead[assigned_active] = self._dead_mask[dc[assigned_active]]
            if on_dead.any():
                self.doc_clusters[on_dead] = IVF_UNASSIGNED
                assigned_active &= ~on_dead

        delta_active = active & (dc == IVF_UNASSIGNED)
        fs_csr_fn = getattr(_simd_cpu, "fastscan_build_ivf_csr", None)
        use_fast_csr = (
            fs_csr_fn is not None
            and beta_f16 is not None
            and f1b_f16 is not None
            and (not keep_ivf_sign_plane)
        )

        if use_fast_csr and fs_csr_fn is not None:
            sp_c = np.ascontiguousarray(sp, dtype=np.uint8)
            b16 = np.ascontiguousarray(beta_f16, dtype=np.float16).reshape(-1)
            f16 = np.ascontiguousarray(f1b_f16, dtype=np.float16).reshape(-1)
            dc_c = np.ascontiguousarray(dc, dtype=np.uint16)
            offsets, blk_starts, doc_ids, ivf_beta, ivf_f1b, d2p, fs_all = fs_csr_fn(
                sp_c, b16, f16, dc_c, self.nlist
            )
            counts = np.diff(offsets).astype(np.int64)
            self._doc_to_pos_buf[: self._n_docs] = d2p
            self.doc_to_pos = self._doc_to_pos_buf[: self._n_docs]

            self.cluster_active_counts = counts
            empty_c = counts == 0
            if empty_c.any():
                self.centroids_f16[empty_c] = np.float16(0.0)
                self.centroids_f32[empty_c] = 0.0
                self._dead_mask[empty_c] = True

            if Q_T_np is not None:
                self._Q_T_np = np.ascontiguousarray(Q_T_np, dtype=np.float32)
            if self._Q_T_np is not None:
                c_raw = np.ascontiguousarray(self.centroids_f32 @ self._Q_T_np, dtype=np.float32)
                if empty_c.any():
                    c_raw[empty_c] = 0.0
                self.centroids_raw_f32 = c_raw

            self.offsets = offsets
            self.doc_ids = doc_ids
            self.ivf_beta_f16 = ivf_beta
            self.ivf_f1b_f16 = ivf_f1b
            self.fastscan_blocks = fs_all
            self.cluster_blk_starts = blk_starts
            self.ivf_sign_plane = None
        else:
            assigned_ids = np.flatnonzero(assigned_active).astype(np.int32)
            offsets = np.zeros(self.nlist + 1, dtype=np.int64)
            self._doc_to_pos_buf[: self._n_docs] = -1
            self.doc_to_pos = self._doc_to_pos_buf[: self._n_docs]

            if assigned_ids.size > 0:
                if assigned_ids.size == self._n_docs:
                    assigned_c = dc
                    order = np.argsort(assigned_c, kind="stable")
                    doc_ids = np.ascontiguousarray(order, dtype=np.int32)
                else:
                    assigned_c = dc[assigned_ids]
                    order = np.argsort(assigned_c, kind="stable")
                    doc_ids = np.ascontiguousarray(assigned_ids[order], dtype=np.int32)
                counts = np.bincount(assigned_c, minlength=self.nlist).astype(np.int64)
                np.cumsum(counts, out=offsets[1:])
                ivf_sign_plane = np.ascontiguousarray(sp[doc_ids], dtype=np.uint8)
                self.doc_to_pos[doc_ids] = np.arange(doc_ids.size, dtype=np.int32)
            else:
                counts = np.zeros(self.nlist, dtype=np.int64)
                doc_ids = np.empty(0, dtype=np.int32)
                ivf_sign_plane = np.empty((0, expected_bytes), dtype=np.uint8)

            self.cluster_active_counts = counts
            empty_c = counts == 0
            if empty_c.any():
                self.centroids_f16[empty_c] = np.float16(0.0)
                self.centroids_f32[empty_c] = 0.0
                self._dead_mask[empty_c] = True

            if Q_T_np is not None:
                self._Q_T_np = np.ascontiguousarray(Q_T_np, dtype=np.float32)
            if self._Q_T_np is not None:
                c_raw = np.ascontiguousarray(self.centroids_f32 @ self._Q_T_np, dtype=np.float32)
                if empty_c.any():
                    c_raw[empty_c] = 0.0
                self.centroids_raw_f32 = c_raw

            self.offsets = offsets
            self.doc_ids = doc_ids

            if beta_f16 is not None and f1b_f16 is not None:
                b16 = np.asarray(beta_f16, dtype=np.float16).reshape(-1)
                f16 = np.asarray(f1b_f16, dtype=np.float16).reshape(-1)
                self.ivf_beta_f16 = np.ascontiguousarray(b16[doc_ids], dtype=np.float16) if doc_ids.size > 0 else np.empty(0, dtype=np.float16)
                self.ivf_f1b_f16 = np.ascontiguousarray(f16[doc_ids], dtype=np.float16) if doc_ids.size > 0 else np.empty(0, dtype=np.float16)
                blk_counts = (counts + 31) // 32
                blk_starts = np.zeros(self.nlist, dtype=np.int64)
                if self.nlist > 1:
                    np.cumsum(blk_counts[:-1], out=blk_starts[1:])
                total_blks = int(blk_counts.sum())
                blk_stride = expected_bytes * 32
                fs_all = np.empty(total_blks * blk_stride, dtype=np.uint8)
                for c in range(self.nlist):
                    s0 = int(offsets[c])
                    s1 = int(offsets[c + 1])
                    if s0 >= s1:
                        continue
                    packed_c = _simd_cpu.fastscan_pack_blocks(ivf_sign_plane[s0:s1])
                    b0 = int(blk_starts[c]) * blk_stride
                    fs_all[b0 : b0 + packed_c.size] = packed_c
                self.fastscan_blocks = fs_all
                self.cluster_blk_starts = blk_starts
                self.ivf_sign_plane = ivf_sign_plane if keep_ivf_sign_plane else None
            else:
                self.fastscan_blocks = None
                self.cluster_blk_starts = None
                self.ivf_beta_f16 = None
                self.ivf_f1b_f16 = None
                self.ivf_sign_plane = ivf_sign_plane

        delta_arr = np.ascontiguousarray(np.flatnonzero(delta_active), dtype=np.int32)
        self.delta_ids = delta_arr.tolist()
        self._delta_pos = {doc_id: i for i, doc_id in enumerate(self.delta_ids)}
        self._delta_i32_cache = delta_arr

    def _clear_fastscan_slot(self, pos: int) -> None:
        if self.fastscan_blocks is None or self.cluster_blk_starts is None or self.offsets is None:
            return
        cid = int(np.searchsorted(self.offsets[1:], pos, side="right"))
        if cid >= self.nlist:
            return
        local = pos - int(self.offsets[cid])
        if local < 0:
            return
        blk_idx = int(self.cluster_blk_starts[cid]) + (local >> 5)
        lane = local & 31
        n_groups = self.d_key >> 2
        blk_off = blk_idx * n_groups * 16
        end_off = blk_off + n_groups * 16
        if lane < 16:
            # Clear low nibble of byte `lane` across all n_groups in this 32-vec block (zero allocation)
            self.fastscan_blocks[blk_off + lane : end_off : 16] &= np.uint8(0xF0)
        else:
            # Clear high nibble of byte `lane - 16` across all n_groups in this 32-vec block (zero allocation)
            self.fastscan_blocks[blk_off + (lane - 16) : end_off : 16] &= np.uint8(0x0F)

    def _clear_csr_slot(self, idx: int) -> None:
        pos = int(self.doc_to_pos[idx])
        if pos >= 0:
            if self.ivf_sign_plane is not None:
                self.ivf_sign_plane[pos].fill(0)
            if self.fastscan_blocks is not None:
                self._clear_fastscan_slot(pos)
            if self.ivf_beta_f16 is not None:
                self.ivf_beta_f16[pos] = np.float16(0.0)
            if self.ivf_f1b_f16 is not None:
                self.ivf_f1b_f16[pos] = np.float16(0.0)
            if self.doc_ids is not None:
                self.doc_ids[pos] = -1
            self.doc_to_pos[idx] = -1

    def _add_delta_id(self, idx: int) -> None:
        if idx not in self._delta_pos:
            self._delta_pos[idx] = len(self.delta_ids)
            self.delta_ids.append(idx)
            self._delta_i32_cache = None

    def _remove_delta_id(self, idx: int) -> None:
        pos_d = self._delta_pos.pop(idx, None)
        if pos_d is not None:
            last = self.delta_ids.pop()
            if pos_d < len(self.delta_ids):
                self.delta_ids[pos_d] = last
                self._delta_pos[last] = pos_d
            self._delta_i32_cache = None

    def append_delta(
        self,
        new_doc_ids: list[int] | np.ndarray,
        *,
        new_z: np.ndarray | torch.Tensor | None = None,
        new_sign_rows: np.ndarray | None = None,
        new_4bit_rows: np.ndarray | None = None,
        new_mag_rows: np.ndarray | None = None,
        chunk_size: int = _DEFAULT_CHUNK_SIZE,
    ) -> None:
        """Append newly inserted doc IDs in O(1) amortized time, keeping `doc_clusters` synced to length `N`.

        When rotated vectors (`new_z`, `new_4bit_rows`, or `new_sign_rows`) are provided and live centroids
        exist, assigns each new row's nearest non-dead centroid into `doc_clusters` so `save()` persists
        valid assignments directly, while also routing the row via `delta_ids` for immediate live search.
        """
        ids = [int(i) for i in new_doc_ids]
        if not ids:
            return
        min_id = min(ids)
        if min_id < 0:
            raise ValueError(f"new_doc_ids must be non-negative, got {min_id}")

        assigned_c: np.ndarray | None = None
        if new_z is not None or new_4bit_rows is not None or new_sign_rows is not None:
            assigned_c = self.assign_nearest_centroids(
                z=new_z,
                packed_sign=new_sign_rows,
                packed_4bit=new_4bit_rows,
                packed_mag=new_mag_rows,
                chunk_size=chunk_size,
            )
            if assigned_c.shape != (len(ids),):
                raise ValueError(
                    f"Provided vectors count ({assigned_c.shape[0]}) != len(new_doc_ids) ({len(ids)})"
                )

        max_id = max(ids)
        old_n = self._n_docs
        if max_id >= old_n:
            new_n = max_id + 1
            self._ensure_capacity(new_n)
            self._doc_clusters_buf[old_n:new_n] = IVF_UNASSIGNED
            self._doc_to_pos_buf[old_n:new_n] = -1
            self._n_docs = new_n
            self.doc_clusters = self._doc_clusters_buf[:new_n]
            self.doc_to_pos = self._doc_to_pos_buf[:new_n]

        for pos_i, idx in enumerate(ids):
            if idx < old_n:
                self._clear_csr_slot(idx)
            old_c = int(self.doc_clusters[idx])
            if old_c < self.nlist:
                self._decrement_cluster(old_c)

            if assigned_c is not None:
                new_c = int(assigned_c[pos_i])
                if new_c < self.nlist and not bool(self._dead_mask[new_c]):
                    self.doc_clusters[idx] = np.uint16(new_c)
                    self.cluster_active_counts[new_c] += 1
                else:
                    self.doc_clusters[idx] = IVF_UNASSIGNED
            else:
                self.doc_clusters[idx] = IVF_UNASSIGNED
            self._add_delta_id(idx)

    def update_row(
        self,
        idx: int,
        new_sign_row: np.ndarray | None = None,
        new_z_row: np.ndarray | None = None,
        new_4bit_row: np.ndarray | None = None,
        new_mag_row: np.ndarray | None = None,
    ) -> None:
        """Invalidate old CSR slot (zeroing stale bytes + emptied centroid) and route `idx` through `delta_ids`.

        Handles both live updates and resurrection of previously erased rows cleanly. When a replacement
        vector (`new_z_row`, `new_4bit_row`, or `new_sign_row`) is supplied and non-dead centroids exist,
        `doc_clusters[idx]` is immediately updated to its nearest non-dead centroid.
        """
        i = int(idx)
        if i < 0 or i >= self._n_docs:
            raise IndexError(f"IVF doc_id {i} out of range [0, {self._n_docs})")

        # Clear old CSR slot and decrement old cluster BEFORE computing new cluster (prevents leaking old 1-doc centroid)
        self._clear_csr_slot(i)
        old_c = int(self.doc_clusters[i])
        self.doc_clusters[i] = IVF_UNASSIGNED
        if old_c < self.nlist:
            self._decrement_cluster(old_c)

        if (
            (new_z_row is not None or new_4bit_row is not None or new_sign_row is not None)
            and not bool(self._dead_mask.all())
        ):
            new_c = int(
                self.assign_nearest_centroids(
                    z=new_z_row,
                    packed_sign=new_sign_row,
                    packed_4bit=new_4bit_row,
                    packed_mag=new_mag_row,
                )[0]
            )
            if new_c < self.nlist and not bool(self._dead_mask[new_c]):
                self.doc_clusters[i] = np.uint16(new_c)
                self.cluster_active_counts[new_c] += 1

        self._add_delta_id(i)

    def append_wal_rows(self, new_cids: list[int], erased_flags: list[bool]) -> None:
        """Append pre-quantized WAL rows in O(len(new_cids)) amortized time without re-embedding."""
        m = len(new_cids)
        if m == 0:
            return
        if len(erased_flags) != m:
            raise ValueError(f"erased_flags length ({len(erased_flags)}) != new_cids length ({m})")
        old_n = self._n_docs
        new_n = old_n + m
        self._ensure_capacity(new_n)
        self._doc_clusters_buf[old_n:new_n] = IVF_UNASSIGNED
        self._doc_to_pos_buf[old_n:new_n] = -1
        self._n_docs = new_n
        self.doc_clusters = self._doc_clusters_buf[:new_n]
        self.doc_to_pos = self._doc_to_pos_buf[:new_n]

        for off, (cid, is_er) in enumerate(zip(new_cids, erased_flags)):
            rid = old_n + off
            if is_er:
                self.doc_clusters[rid] = IVF_UNASSIGNED
                continue
            if 0 <= cid < self.nlist and not bool(self._dead_mask[cid]):
                self.doc_clusters[rid] = np.uint16(cid)
                self.cluster_active_counts[cid] += 1
            else:
                self.doc_clusters[rid] = IVF_UNASSIGNED
            self._add_delta_id(rid)

    def update_wal_row(self, idx: int, new_cid: int) -> None:
        """Replay a live WAL update for row `idx`, clearing any old CSR/FastScan slot cleanly."""
        i = int(idx)
        if i < 0 or i >= self._n_docs:
            raise IndexError(f"IVF doc_id {i} out of range [0, {self._n_docs})")
        nc = int(new_cid)
        self._clear_csr_slot(i)
        old_c = int(self.doc_clusters[i])
        if 0 <= old_c < self.nlist and old_c == nc and not bool(self._dead_mask[old_c]):
            # Same live cluster: keep active count & centroid intact; only CSR slot cleared and routed to delta.
            self.doc_clusters[i] = np.uint16(nc)
        else:
            self.doc_clusters[i] = IVF_UNASSIGNED
            if 0 <= old_c < self.nlist:
                self._decrement_cluster(old_c)
            if 0 <= nc < self.nlist and not bool(self._dead_mask[nc]):
                self.doc_clusters[i] = np.uint16(nc)
                self.cluster_active_counts[nc] += 1
        self._add_delta_id(i)

    def erase_row(self, idx: int, all_erased: bool = False) -> None:
        """Complete GDPR erasure of `idx`: zero CSR slot, remove from delta, zero emptied centroid, scrub all if `all_erased`."""
        i = int(idx)
        if i < 0 or i >= self._n_docs:
            raise IndexError(f"IVF doc_id {i} out of range [0, {self._n_docs})")

        self._clear_csr_slot(i)
        self._remove_delta_id(i)
        old_c = int(self.doc_clusters[i])
        self.doc_clusters[i] = IVF_UNASSIGNED
        if old_c < self.nlist:
            self._decrement_cluster(old_c)

        if all_erased:
            self.centroids_f16.fill(0)
            self.centroids_f32.fill(0.0)
            if self.centroids_raw_f32 is not None:
                self.centroids_raw_f32.fill(0.0)
            self.cluster_active_counts.fill(0)
            self._dead_mask.fill(True)
            self.doc_clusters.fill(IVF_UNASSIGNED)
            self.doc_to_pos.fill(-1)
            if self.ivf_sign_plane is not None:
                self.ivf_sign_plane.fill(0)
            if self.fastscan_blocks is not None:
                self.fastscan_blocks.fill(0)
            if self.ivf_beta_f16 is not None:
                self.ivf_beta_f16.fill(0)
            if self.ivf_f1b_f16 is not None:
                self.ivf_f1b_f16.fill(0)
            if self.doc_ids is not None:
                self.doc_ids.fill(-1)
            self.delta_ids.clear()
            self._delta_pos.clear()
            self._delta_i32_cache = None

    def probe_clusters(self, z_q: np.ndarray | torch.Tensor, nprobe: int | None = None) -> np.ndarray:
        """Score `z_q @ centroids_f32.T` (with dead centroids masked to `-inf`) and return top-`nprobe` live cluster IDs.

        Accepts 1D `[D]` (returns `[P_live]`) or 2D `[B, D]` (returns `[B, P_live]`), where
        `P_live = min(nprobe, live_cluster_count)`.
        """
        if isinstance(z_q, torch.Tensor):
            zq = z_q.detach().float().cpu().numpy()
        else:
            zq = np.asarray(z_q, dtype=np.float32)
        is_1d = zq.ndim == 1
        if is_1d:
            if zq.shape[0] != self.d_key:
                raise ValueError(f"z_q dim {zq.shape[0]} != d_key {self.d_key}")
            zq_2d = zq[None, :]
        elif zq.ndim == 2:
            if zq.shape[1] != self.d_key:
                raise ValueError(f"z_q dim {zq.shape[1]} != d_key {self.d_key}")
            zq_2d = zq
        else:
            raise ValueError(f"z_q must be 1D or 2D, got shape {zq.shape}")

        p = self.nprobe if nprobe is None else int(nprobe)
        if p <= 0:
            raise ValueError(f"nprobe must be positive, got {p}")

        b = int(zq_2d.shape[0])
        n_live = int(np.count_nonzero(~self._dead_mask))
        if n_live == 0:
            return np.empty(0, dtype=np.int64) if is_1d else np.empty((b, 0), dtype=np.int64)

        p_eff = min(p, n_live)
        has_dead = bool(self._dead_mask.any())
        if _simd_cpu.HAS_NATIVE_SIMD and (is_1d or b <= 8):
            dm = self._dead_mask if has_dead else None
            if is_1d:
                _, top_1d = _simd_cpu.matvec_topk_f32(self.centroids_f32, zq, p_eff, dead_mask=dm)
                return top_1d
            out_2d = np.empty((b, p_eff), dtype=np.int64)
            for qi in range(b):
                _, top_q = _simd_cpu.matvec_topk_f32(self.centroids_f32, zq_2d[qi], p_eff, dead_mask=dm)
                out_2d[qi] = top_q
            return out_2d

        if has_dead:
            live_ids = np.flatnonzero(~self._dead_mask).astype(np.int64)
            live_sims = zq_2d @ self.centroids_f32[live_ids].T  # [B, n_live]
        else:
            live_ids = np.arange(self.nlist, dtype=np.int64)
            live_sims = zq_2d @ self.centroids_f32.T           # [B, K]
        live_sims = np.where(np.isnan(live_sims), -np.inf, live_sims)

        top = np.empty((b, p_eff), dtype=np.int64)
        for qi in range(b):
            order_q = np.lexsort((live_ids, -live_sims[qi]))[:p_eff]
            top[qi] = live_ids[order_q]

        return top[0] if is_1d else top

    def get_probe_slices(
        self,
        z_q_1d: np.ndarray,
        nprobe: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(slice_starts: int64[P], slice_ends: int64[P], delta_ids_i32: int32[L])` for SIMD scanning."""
        if self.offsets is None:
            raise RuntimeError("CSR layout has not been built; call rebuild_csr(sign_plane_u8, erased_mask) first.")
        zq = np.asarray(z_q_1d, dtype=np.float32)
        if zq.ndim == 2 and zq.shape[0] == 1:
            zq = zq[0]
        if zq.ndim != 1 or zq.shape[0] != self.d_key:
            raise ValueError(f"z_q_1d must have shape ({self.d_key},), got {zq.shape}")

        clusters = self.probe_clusters(zq, nprobe=nprobe)
        if clusters.size > 0:
            starts = np.ascontiguousarray(self.offsets[clusters], dtype=np.int64)
            ends = np.ascontiguousarray(self.offsets[clusters + 1], dtype=np.int64)
        else:
            starts = np.empty(0, dtype=np.int64)
            ends = np.empty(0, dtype=np.int64)

        if self._delta_i32_cache is None:
            self._delta_i32_cache = (
                np.ascontiguousarray(self.delta_ids, dtype=np.int32)
                if self.delta_ids
                else np.empty(0, dtype=np.int32)
            )
        return starts, ends, self._delta_i32_cache

    def count_probed_active(
        self,
        slice_starts: np.ndarray,
        slice_ends: np.ndarray,
        delta_ids: np.ndarray,
        active_mask: np.ndarray | None = None,
    ) -> int:
        """Count active (non-tombstoned, mask-passing) candidates inside probed CSR slices + `delta_ids`."""
        if self.doc_ids is None:
            raise RuntimeError("CSR layout has not been built; call rebuild_csr(sign_plane_u8, erased_mask) first.")
        mask: np.ndarray | None = None
        if active_mask is not None:
            mask = np.asarray(active_mask, dtype=bool)
            if mask.shape != (self._n_docs,):
                raise ValueError(f"active_mask shape {mask.shape} != ({self._n_docs},)")

        total = 0
        for s, e in zip(slice_starts.tolist(), slice_ends.tolist()):
            if e <= s:
                continue
            sl_ids = self.doc_ids[s:e]
            valid = sl_ids >= 0
            if mask is not None:
                safe = np.where(valid, sl_ids, 0)
                valid &= mask[safe]
            total += int(np.count_nonzero(valid))

        if delta_ids.size > 0:
            if mask is not None:
                total += int(np.count_nonzero(mask[delta_ids]))
            else:
                total += int(delta_ids.size)
        return total

    def should_fallback_exact(
        self,
        slice_starts: np.ndarray,
        slice_ends: np.ndarray,
        delta_ids: np.ndarray,
        k_cand: int,
        active_mask: np.ndarray | None = None,
        n_active: int | None = None,
    ) -> tuple[bool, int]:
        """Return `(needs_exact_fallback, n_probed_active)` for skewed `active_mask` fallback gating.

        Triggers fallback whenever `n_probed_active < min(k_cand, n_active)`.
        """
        n_probed = self.count_probed_active(slice_starts, slice_ends, delta_ids, active_mask=active_mask)
        if n_active is not None:
            n_act = int(n_active)
        elif active_mask is not None:
            n_act = int(np.count_nonzero(np.asarray(active_mask, dtype=bool)))
        else:
            # Count total live docs across CSR + delta
            csr_live = int(np.count_nonzero(self.doc_ids >= 0)) if self.doc_ids is not None else 0
            n_act = csr_live + len(self.delta_ids)
        needed = min(max(0, int(k_cand)), max(0, n_act))
        return (n_probed < needed), n_probed

    def scan_hamming_numpy(
        self,
        z_q_1d: np.ndarray,
        q_packed_1d: np.ndarray,
        sign_plane_full: np.ndarray,
        k_cand: int,
        nprobe: int | None = None,
        active_mask: np.ndarray | None = None,
        *,
        fallback_exact_on_skew: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Standalone NumPy Hamming top-`k_cand` scan over probed CSR slices + `delta_ids`.

        When `active_mask` is provided and `fallback_exact_on_skew=True`, automatically falls back to
        exact masked Hamming scan if `n_probed_active < min(k_cand, n_active)`.

        Returns `(cand_idxs: int64[k_cand], cand_dists: int32[k_cand])` sorted ascending by Hamming distance.
        Unfilled slots are padded with `(-1, d_key + 1)`.
        """
        if self.offsets is None or self.doc_ids is None or self.ivf_sign_plane is None:
            raise RuntimeError("CSR layout has not been built; call rebuild_csr(sign_plane_u8, erased_mask) first.")
        k_c = int(k_cand)
        if k_c < 0:
            raise ValueError(f"k_cand must be non-negative, got {k_cand}")
        if k_c == 0:
            self.last_n_scanned = 0
            self.last_n_probed_active = 0
            self.last_used_exact_fallback = False
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int32)

        q_u8 = np.asarray(q_packed_1d, dtype=np.uint8)
        if q_u8.ndim == 2 and q_u8.shape[0] == 1:
            q_u8 = q_u8[0]
        if q_u8.ndim != 1 or q_u8.shape[0] != (self.d_key // 8):
            raise ValueError(f"q_packed_1d must have shape ({self.d_key // 8},), got {q_u8.shape}")

        sentinel_dist = np.int32(self.d_key + 1)
        out_idxs = np.full(k_c, -1, dtype=np.int64)
        out_dists = np.full(k_c, sentinel_dist, dtype=np.int32)

        mask: np.ndarray | None = None
        n_active_mask: int | None = None
        if active_mask is not None:
            mask = np.asarray(active_mask, dtype=bool)
            if mask.shape != (self._n_docs,):
                raise ValueError(f"active_mask shape {mask.shape} != ({self._n_docs},)")
            n_active_mask = int(np.count_nonzero(mask))
            if n_active_mask == 0:
                self.last_n_scanned = 0
                self.last_n_probed_active = 0
                self.last_used_exact_fallback = False
                return out_idxs, out_dists

        starts, ends, delta_i32 = self.get_probe_slices(z_q_1d, nprobe=nprobe)
        self.last_used_exact_fallback = False

        # Skewed active_mask check BEFORE scanning CSR slices
        if mask is not None and fallback_exact_on_skew:
            do_fallback, n_probed_act = self.should_fallback_exact(
                starts, ends, delta_i32, k_cand=k_c, active_mask=mask, n_active=n_active_mask
            )
            self.last_n_probed_active = n_probed_act
            if do_fallback:
                sp_full = np.asarray(sign_plane_full, dtype=np.uint8)
                if sp_full.ndim != 2 or sp_full.shape[1] != (self.d_key // 8) or sp_full.shape[0] < self._n_docs:
                    raise ValueError(
                        f"sign_plane_full shape {sp_full.shape} incompatible with "
                        f"n_docs={self._n_docs}, d_key={self.d_key}"
                    )
                # Exclude rows erased inside IVF (doc_to_pos == -1 and not in delta_ids)
                live_ivf = (self.doc_to_pos >= 0)
                if delta_i32.size > 0:
                    live_ivf = live_ivf.copy()
                    live_ivf[delta_i32] = True
                act_ids = np.flatnonzero(mask & live_ivf).astype(np.int64)
                self.last_used_exact_fallback = True
                self.last_n_scanned = int(act_ids.size)
                if act_ids.size == 0:
                    return out_idxs, out_dists
                act_bits = np.ascontiguousarray(sp_full[act_ids], dtype=np.uint8)
                act_dists = _hamming_u8(act_bits, q_u8)
                take = min(k_c, int(act_ids.size))
                keys = (act_dists.astype(np.uint64) << np.uint64(48)) | (
                    act_ids.astype(np.uint64) & np.uint64(0xFFFFFFFFFFFF)
                )
                if take < int(act_ids.size):
                    part = np.argpartition(keys, take - 1)[:take]
                    ord_k = part[np.argsort(keys[part])]
                else:
                    ord_k = np.argsort(keys)
                out_idxs[:take] = act_ids[ord_k]
                out_dists[:take] = act_dists[ord_k]
                return out_idxs, out_dists

        id_parts: list[np.ndarray] = []
        dist_parts: list[np.ndarray] = []
        scanned = 0

        for s, e in zip(starts.tolist(), ends.tolist()):
            if e <= s:
                continue
            scanned += e - s
            sl_ids = self.doc_ids[s:e]
            sl_bits = self.ivf_sign_plane[s:e]
            valid = sl_ids >= 0
            if mask is not None:
                safe = np.where(valid, sl_ids, 0)
                valid &= mask[safe]
            if not valid.any():
                continue
            if valid.all():
                id_parts.append(sl_ids)
                dist_parts.append(_hamming_u8(sl_bits, q_u8))
            else:
                dists = _hamming_u8(sl_bits, q_u8)
                id_parts.append(sl_ids[valid])
                dist_parts.append(dists[valid])

        if delta_i32.size > 0:
            sp_full = np.asarray(sign_plane_full, dtype=np.uint8)
            if sp_full.ndim != 2 or sp_full.shape[1] != (self.d_key // 8) or sp_full.shape[0] < self._n_docs:
                raise ValueError(
                    f"sign_plane_full shape {sp_full.shape} incompatible with "
                    f"n_docs={self._n_docs}, d_key={self.d_key}"
                )
            scanned += int(delta_i32.size)
            d_ids = delta_i32[mask[delta_i32]] if mask is not None else delta_i32
            if d_ids.size > 0:
                d_bits = np.ascontiguousarray(sp_full[d_ids], dtype=np.uint8)
                id_parts.append(d_ids)
                dist_parts.append(_hamming_u8(d_bits, q_u8))

        self.last_n_scanned = scanned
        if not id_parts:
            self.last_n_probed_active = 0
            return out_idxs, out_dists

        all_ids = np.concatenate(id_parts, axis=0)
        all_dists = np.concatenate(dist_parts, axis=0)
        n_found = int(all_ids.shape[0])
        self.last_n_probed_active = n_found
        take = min(k_c, n_found)

        keys = (all_dists.astype(np.uint64) << np.uint64(48)) | (
            all_ids.astype(np.uint64) & np.uint64(0xFFFFFFFFFFFF)
        )
        if take < n_found:
            part = np.argpartition(keys, take - 1)[:take]
            ord_k = part[np.argsort(keys[part])]
        else:
            ord_k = np.argsort(keys)
        out_idxs[:take] = all_ids[ord_k].astype(np.int64, copy=False)
        out_dists[:take] = all_dists[ord_k]

        return out_idxs, out_dists

    def disk_bytes(self) -> int:
        """Exact extra `.srm` disk footprint in bytes (`centroids_f16` + optional `doc_clusters`)."""
        if self.nlist == 1 and self._n_docs > 0 and bool((self.doc_clusters == 0).all()):
            return int(self.centroids_f16.nbytes)
        return int(self.centroids_f16.nbytes + self.doc_clusters.nbytes)

    def ram_bytes(self) -> int:
        """Total RAM footprint in bytes across centroids, doc_clusters, and CSR/FastScan buffers."""
        total = (
            int(self.centroids_f16.nbytes)
            + int(self.centroids_f32.nbytes)
            + int(self._doc_clusters_buf.nbytes)
            + int(self._doc_to_pos_buf.nbytes)
            + int(self.cluster_active_counts.nbytes)
            + int(self._dead_mask.nbytes)
        )
        if self.centroids_raw_f32 is not None:
            total += int(self.centroids_raw_f32.nbytes)
        if self.offsets is not None:
            total += int(self.offsets.nbytes)
        if self.doc_ids is not None:
            total += int(self.doc_ids.nbytes)
        if self.ivf_sign_plane is not None:
            total += int(self.ivf_sign_plane.nbytes)
        if self.fastscan_blocks is not None:
            total += int(self.fastscan_blocks.nbytes)
        if self.cluster_blk_starts is not None:
            total += int(self.cluster_blk_starts.nbytes)
        if self.ivf_beta_f16 is not None:
            total += int(self.ivf_beta_f16.nbytes)
        if self.ivf_f1b_f16 is not None:
            total += int(self.ivf_f1b_f16.nbytes)
        return total

    def export_tensors(self, omit_seed: bool = False) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Export `.srm` v2 safetensors arrays and metadata dict (omitting seed when `omit_seed=True`)."""
        tensors: dict[str, np.ndarray] = {
            "rabitq.ivf_centroids_f16": np.ascontiguousarray(self.centroids_f16, dtype=np.float16),
        }
        all_zero = bool(self.nlist == 1 and self._n_docs > 0 and (self.doc_clusters == 0).all())
        if not all_zero:
            tensors["rabitq.ivf_doc_clusters"] = np.ascontiguousarray(self.doc_clusters, dtype=np.uint16)
        meta: dict[str, Any] = {
            "nlist": int(self.nlist),
            "nprobe": int(self.nprobe),
        }
        if all_zero:
            meta["all_cluster_zero"] = True
        if not omit_seed:
            meta["seed"] = int(self.seed)
        return tensors, meta

    @classmethod
    def from_tensors(
        cls,
        tensors: dict[str, np.ndarray],
        meta: dict[str, Any],
        *,
        d_key: int | None = None,
        n_docs: int | None = None,
        device: str = "cpu",
        seed_override: int | None = None,
        sign_plane_u8: np.ndarray | None = None,
        erased_mask: np.ndarray | None = None,
        beta_f16: np.ndarray | None = None,
        f1b_f16: np.ndarray | None = None,
        Q_T_np: np.ndarray | None = None,
        keep_ivf_sign_plane: bool = True,
    ) -> "IVFRaBitQIndex":
        """Reconstruct `IVFRaBitQIndex` from `.srm` v2 tensors with strict fail-closed validation."""
        if not isinstance(meta, dict):
            raise SRMSecurityError("IVF metadata must be a dict.")
        all_zero = bool(meta.get("all_cluster_zero", False))
        if "rabitq.ivf_centroids_f16" not in tensors:
            raise SRMSecurityError("Missing required IVF tensor 'rabitq.ivf_centroids_f16'.")
        if ("rabitq.ivf_doc_clusters" not in tensors) and not (all_zero and n_docs is not None):
            raise SRMSecurityError("Missing required IVF tensor 'rabitq.ivf_doc_clusters'.")

        raw_nlist = meta.get("nlist")
        raw_nprobe = meta.get("nprobe")
        if not _is_strict_int(raw_nlist) or int(raw_nlist) <= 0 or int(raw_nlist) > _MAX_NLIST:
            raise SRMSecurityError(f"Invalid IVF metadata nlist={raw_nlist!r} (must be in [1, {_MAX_NLIST}])")
        nlist = int(raw_nlist)
        if all_zero and nlist != 1:
            raise SRMSecurityError(f"all_cluster_zero=True requires nlist=1, got nlist={nlist}")

        if not _is_strict_int(raw_nprobe) or int(raw_nprobe) <= 0 or int(raw_nprobe) > nlist:
            raise SRMSecurityError(f"Invalid IVF metadata nprobe={raw_nprobe!r} for nlist={nlist}")
        nprobe = int(raw_nprobe)

        if seed_override is not None:
            if not _is_strict_int(seed_override):
                raise SRMSecurityError(f"Invalid seed_override={seed_override!r}")
            seed = int(seed_override)
        else:
            raw_seed = meta.get("seed")
            if not _is_strict_int(raw_seed):
                raise SRMSecurityError(
                    "Missing or invalid IVF metadata 'seed' (pass seed_override for keyed Tier-2 vaults)."
                )
            seed = int(raw_seed)

        c_raw = tensors["rabitq.ivf_centroids_f16"]
        if not isinstance(c_raw, np.ndarray) or c_raw.dtype != np.float16 or c_raw.ndim != 2:
            raise SRMSecurityError(
                f"Invalid rabitq.ivf_centroids_f16 dtype/ndim: "
                f"dtype={getattr(c_raw, 'dtype', None)}, shape={getattr(c_raw, 'shape', None)}"
            )
        if int(c_raw.shape[0]) != nlist:
            raise SRMSecurityError(
                f"rabitq.ivf_centroids_f16 rows ({c_raw.shape[0]}) != metadata nlist ({nlist})"
            )
        d = int(c_raw.shape[1])
        if d <= 0 or (d % 8) != 0:
            raise SRMSecurityError(f"Invalid rabitq.ivf_centroids_f16 dimension d={d}")
        if d_key is not None and d != int(d_key):
            raise SRMSecurityError(f"IVF centroid dim ({d}) != expected d_key ({d_key})")
        if not np.isfinite(c_raw.astype(np.float32)).all():
            raise SRMSecurityError("Non-finite values in rabitq.ivf_centroids_f16")

        if "rabitq.ivf_doc_clusters" in tensors:
            dc_raw = tensors["rabitq.ivf_doc_clusters"]
            if not isinstance(dc_raw, np.ndarray) or dc_raw.dtype != np.uint16 or dc_raw.ndim != 1:
                raise SRMSecurityError(
                    f"Invalid rabitq.ivf_doc_clusters dtype/ndim: "
                    f"dtype={getattr(dc_raw, 'dtype', None)}, shape={getattr(dc_raw, 'shape', None)}"
                )
            if n_docs is not None and int(dc_raw.shape[0]) != int(n_docs):
                raise SRMSecurityError(
                    f"rabitq.ivf_doc_clusters length ({dc_raw.shape[0]}) != expected n_docs ({n_docs})"
                )
            if dc_raw.size > 0 and bool(((dc_raw >= nlist) & (dc_raw != IVF_UNASSIGNED)).any()):
                raise SRMSecurityError(
                    f"rabitq.ivf_doc_clusters contains out-of-bounds cluster IDs for nlist={nlist}"
                )
        else:
            assert n_docs is not None
            dc_raw = np.zeros(int(n_docs), dtype=np.uint16)

        obj = cls(
            d_key=d,
            centroids_f16=c_raw,
            doc_clusters=dc_raw,
            nprobe=nprobe,
            seed=seed,
            device=device,
        )
        if sign_plane_u8 is not None:
            obj.rebuild_csr(
                sign_plane_u8,
                erased_mask=erased_mask,
                beta_f16=beta_f16,
                f1b_f16=f1b_f16,
                Q_T_np=Q_T_np,
                keep_ivf_sign_plane=keep_ivf_sign_plane,
            )
        else:
            if Q_T_np is not None:
                obj._Q_T_np = np.ascontiguousarray(Q_T_np, dtype=np.float32)
                obj.centroids_raw_f32 = np.ascontiguousarray(obj.centroids_f32 @ obj._Q_T_np, dtype=np.float32)
            em: np.ndarray | None = None
            if erased_mask is not None:
                em = np.asarray(erased_mask, dtype=bool).reshape(-1)
                if em.shape != (obj._n_docs,):
                    raise ValueError(f"erased_mask shape {em.shape} != ({obj._n_docs},)")
                if em.any():
                    obj.doc_clusters[em] = IVF_UNASSIGNED
            valid_c = obj.doc_clusters[obj.doc_clusters < obj.nlist]
            counts = np.bincount(valid_c, minlength=obj.nlist).astype(np.int64)
            obj.cluster_active_counts = counts
            dead_now = counts == 0
            if dead_now.any():
                obj.centroids_f16[dead_now] = np.float16(0.0)
                obj.centroids_f32[dead_now] = np.float32(0.0)
                if obj.centroids_raw_f32 is not None:
                    obj.centroids_raw_f32[dead_now] = np.float32(0.0)
            obj._dead_mask = dead_now | (np.linalg.norm(obj.centroids_f32, axis=-1) < 1e-6)
            unassigned = obj.doc_clusters == IVF_UNASSIGNED
            if em is not None:
                unassigned = unassigned & (~em)
            obj.delta_ids = [int(i) for i in np.flatnonzero(unassigned).tolist()]
            obj._delta_pos = {did: idx for idx, did in enumerate(obj.delta_ids)}
            obj._delta_i32_cache = None
        return obj
