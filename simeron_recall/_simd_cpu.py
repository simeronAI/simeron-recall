"""Typed Python wrapper over native multi-threaded C99 SIMD kernels (`simeron_recall._fast_cpu`)
with 100% mathematically equivalent pure-NumPy fallbacks.
"""
from __future__ import annotations

import math
import os
from typing import Iterable, Sequence

import numpy as np

_DISABLE_EXT = (
    os.environ.get("SIMERON_NO_C_EXT", "").strip().lower() in ("1", "true", "yes")
    or os.environ.get("SIMERON_DISABLE_NATIVE_EXT", "").strip().lower() in ("1", "true", "yes")
)
if _DISABLE_EXT:
    _fast_cpu = None
    HAS_NATIVE_SIMD: bool = False
    SIMD_BACKEND: str = "numpy"
else:
    try:
        from . import _fast_cpu  # type: ignore[attr-defined]

        HAS_NATIVE_SIMD = True
        SIMD_BACKEND = str(_fast_cpu.simd_backend())
    except Exception:  # pragma: no cover - fallback when C extension is unavailable
        _fast_cpu = None
        HAS_NATIVE_SIMD = False
        SIMD_BACKEND = "numpy"

_POPCNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
_FALLBACK_NUM_THREADS: int = 1


def get_num_threads() -> int:
    """Return the active target thread count used by native C SIMD kernels."""
    if _fast_cpu is None:
        return _FALLBACK_NUM_THREADS
    return int(_fast_cpu.get_num_threads())


def set_num_threads(n: int) -> int:
    """Set target worker thread count (`1..32`) for native C SIMD kernels."""
    global _FALLBACK_NUM_THREADS
    ni = int(n)
    if ni < 1 or ni > 32:
        raise ValueError(f"num_threads must be in [1, 32], got {n}")
    if _fast_cpu is None:
        _FALLBACK_NUM_THREADS = ni
        return ni
    return int(_fast_cpu.set_num_threads(ni))


def _hamming_dists_np(db_u8: np.ndarray, q_u8_1d: np.ndarray) -> np.ndarray:
    """Exact uint16 Hamming distances between rows of `db_u8` and 1D `q_u8_1d`."""
    if db_u8.shape[0] == 0:
        return np.empty(0, dtype=np.uint16)
    if db_u8.shape[1] == 0:
        return np.zeros(db_u8.shape[0], dtype=np.uint16)
    if hasattr(np, "bitwise_count"):
        if db_u8.shape[1] % 8 == 0 and db_u8.flags.c_contiguous:
            db64 = db_u8.view(np.uint64)
            q64 = np.ascontiguousarray(q_u8_1d, dtype=np.uint8).view(np.uint64)
            d = np.bitwise_count(np.bitwise_xor(db64, q64[None, :])).sum(axis=-1, dtype=np.uint32)
        else:
            d = np.bitwise_count(np.bitwise_xor(db_u8, q_u8_1d[None, :])).sum(axis=-1, dtype=np.uint32)
    else:
        d = _POPCNT_LUT[np.bitwise_xor(db_u8, q_u8_1d[None, :])].sum(axis=-1, dtype=np.uint32)
    return np.minimum(d, 65535).astype(np.uint16)


def _topk_hamming_pairs_np(
    dists: np.ndarray, idxs: np.ndarray, k_cand: int
) -> tuple[np.ndarray, np.ndarray]:
    """Select smallest `k_cand` `(dist, idx)` pairs sorted ascending by `(dist, idx)`."""
    n = int(dists.shape[0])
    if n == 0 or k_cand <= 0:
        return np.empty(0, dtype=np.uint16), np.empty(0, dtype=np.int64)
    k_take = min(int(k_cand), n)
    keys = (dists.astype(np.uint64) << np.uint64(48)) | (idxs.astype(np.uint64) & np.uint64(0xFFFFFFFFFFFF))
    if k_take < n:
        part = np.argpartition(keys, k_take - 1)[:k_take]
        order = part[np.argsort(keys[part])]
    else:
        order = np.argsort(keys)
    return dists[order].astype(np.uint16, copy=True), idxs[order].astype(np.int64, copy=True)


def _numpy_hamming_scan_topk(
    db_u8: np.ndarray,
    q_u8: np.ndarray,
    k_cand: int,
    active_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    db = np.ascontiguousarray(db_u8, dtype=np.uint8)
    q = np.ascontiguousarray(q_u8, dtype=np.uint8).reshape(-1)
    n_rows = int(db.shape[0])
    if n_rows == 0 or k_cand <= 0:
        return np.empty(0, dtype=np.uint16), np.empty(0, dtype=np.int64)
    if active_mask is not None:
        m = np.asarray(active_mask, dtype=bool).reshape(-1)
        act_ids = np.flatnonzero(m).astype(np.int64)
        if act_ids.size == 0:
            return np.empty(0, dtype=np.uint16), np.empty(0, dtype=np.int64)
        sub_db = np.ascontiguousarray(db[act_ids])
        dists = _hamming_dists_np(sub_db, q)
        return _topk_hamming_pairs_np(dists, act_ids, k_cand)
    dists = _hamming_dists_np(db, q)
    idxs = np.arange(n_rows, dtype=np.int64)
    return _topk_hamming_pairs_np(dists, idxs, k_cand)


def _numpy_hamming_scan_slices_topk(
    ivf_db_u8: np.ndarray,
    ivf_doc_ids_i32: np.ndarray,
    slice_starts_i64: np.ndarray,
    slice_ends_i64: np.ndarray,
    q_u8: np.ndarray,
    k_cand: int,
    delta_db_u8: np.ndarray | None = None,
    delta_doc_ids_i32: np.ndarray | None = None,
    active_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    ivf_db = np.ascontiguousarray(ivf_db_u8, dtype=np.uint8)
    ivf_ids = np.ascontiguousarray(ivf_doc_ids_i32, dtype=np.int32).reshape(-1)
    starts = np.ascontiguousarray(slice_starts_i64, dtype=np.int64).reshape(-1)
    ends = np.ascontiguousarray(slice_ends_i64, dtype=np.int64).reshape(-1)
    q = np.ascontiguousarray(q_u8, dtype=np.uint8).reshape(-1)
    mask_b = np.asarray(active_mask, dtype=bool).reshape(-1) if active_mask is not None else None

    if k_cand <= 0:
        return np.empty(0, dtype=np.uint16), np.empty(0, dtype=np.int64)

    dist_parts: list[np.ndarray] = []
    id_parts: list[np.ndarray] = []

    for s0, s1 in zip(starts.tolist(), ends.tolist()):
        if s0 >= s1:
            continue
        ids_s = ivf_ids[s0:s1].astype(np.int64)
        valid = ids_s >= 0
        if mask_b is not None:
            in_bounds = valid & (ids_s < mask_b.shape[0])
            safe = np.where(in_bounds, ids_s, 0)
            valid = in_bounds & mask_b[safe]
        if not np.any(valid):
            continue
        if np.all(valid):
            rows_s = ivf_db[s0:s1]
            kept_ids = ids_s
        else:
            rows_s = np.ascontiguousarray(ivf_db[s0:s1][valid])
            kept_ids = ids_s[valid]
        dist_parts.append(_hamming_dists_np(rows_s, q))
        id_parts.append(kept_ids)

    if delta_db_u8 is not None and delta_doc_ids_i32 is not None and delta_db_u8.shape[0] > 0:
        d_db = np.ascontiguousarray(delta_db_u8, dtype=np.uint8)
        d_ids = np.ascontiguousarray(delta_doc_ids_i32, dtype=np.int32).reshape(-1).astype(np.int64)
        valid = d_ids >= 0
        if mask_b is not None:
            in_bounds = valid & (d_ids < mask_b.shape[0])
            safe = np.where(in_bounds, d_ids, 0)
            valid = in_bounds & mask_b[safe]
        if np.any(valid):
            rows_d = d_db if np.all(valid) else np.ascontiguousarray(d_db[valid])
            dist_parts.append(_hamming_dists_np(rows_d, q))
            id_parts.append(d_ids[valid])

    if not dist_parts:
        return np.empty(0, dtype=np.uint16), np.empty(0, dtype=np.int64)

    all_dists = np.concatenate(dist_parts) if len(dist_parts) > 1 else dist_parts[0]
    all_ids = np.concatenate(id_parts) if len(id_parts) > 1 else id_parts[0]
    return _topk_hamming_pairs_np(all_dists, all_ids, k_cand)


def _numpy_rabitq4_score_candidates(
    packed4_u8: np.ndarray,
    alpha_f32: np.ndarray,
    zq_f32: np.ndarray,
    cand_idxs_i64: np.ndarray,
    lim4: float,
    erased_mask: np.ndarray | None = None,
) -> np.ndarray:
    p4 = np.ascontiguousarray(packed4_u8, dtype=np.uint8)
    alpha = np.ascontiguousarray(alpha_f32, dtype=np.float32).reshape(-1)
    zq = np.ascontiguousarray(zq_f32, dtype=np.float32).reshape(-1)
    cands = np.ascontiguousarray(cand_idxs_i64, dtype=np.int64).reshape(-1)
    n_rows = int(p4.shape[0])
    n_cand = int(cands.shape[0])
    if n_cand == 0:
        return np.empty(0, dtype=np.float32)
    if n_rows == 0:
        return np.full(n_cand, -1e9, dtype=np.float32)

    valid = (cands >= 0) & (cands < n_rows)
    safe = np.where(valid, cands, 0)
    if erased_mask is not None:
        em = np.asarray(erased_mask, dtype=bool).reshape(-1)
        valid = valid & (~em[safe])

    p = p4[safe]
    q_lo = (p & 15).astype(np.float32)
    q_hi = (p >> 4).astype(np.float32)
    scale_q = np.float32(lim4 / 8.0)
    bias_q = np.float32(0.9375 * lim4)
    dot_q = q_lo @ zq[0::2] + q_hi @ zq[1::2]
    s_sem = (dot_q * scale_q - bias_q * np.float32(zq.sum())) * alpha[safe]
    return np.where(valid, s_sem, -1e9).astype(np.float32)


def _numpy_rabitq1_score_candidates(
    packed_sign_u8: np.ndarray,
    alpha_f32: np.ndarray,
    zq_f32: np.ndarray,
    cand_idxs_i64: np.ndarray,
    erased_mask: np.ndarray | None = None,
) -> np.ndarray:
    ps = np.ascontiguousarray(packed_sign_u8, dtype=np.uint8)
    alpha = np.ascontiguousarray(alpha_f32, dtype=np.float32).reshape(-1)
    zq = np.ascontiguousarray(zq_f32, dtype=np.float32).reshape(-1)
    cands = np.ascontiguousarray(cand_idxs_i64, dtype=np.int64).reshape(-1)
    n_rows = int(ps.shape[0])
    n_cand = int(cands.shape[0])
    if n_cand == 0:
        return np.empty(0, dtype=np.float32)
    if n_rows == 0:
        return np.full(n_cand, -1e9, dtype=np.float32)

    d_key = int(ps.shape[1]) * 8
    valid = (cands >= 0) & (cands < n_rows)
    safe = np.where(valid, cands, 0)
    if erased_mask is not None:
        em = np.asarray(erased_mask, dtype=bool).reshape(-1)
        valid = valid & (~em[safe])

    bits = np.unpackbits(ps[safe], axis=-1)[:, :d_key]
    sgn = bits.astype(np.float32) * 2.0 - 1.0
    inv_sqrt_d = np.float32(1.0 / math.sqrt(float(d_key))) if d_key > 0 else np.float32(0.0)
    dot = (sgn @ zq[:d_key]) * inv_sqrt_d
    a = alpha[safe]
    sc = np.where(a >= 60000.0, 0.0, dot / np.clip(a, 1e-4, None))
    return np.where(valid, sc, -1e9).astype(np.float32)


def _numpy_lexbloom_bitsliced_scan(
    bs_u64: np.ndarray,
    n_entries: int,
    tok_bits_i32: np.ndarray | Sequence[Sequence[int]],
    boosts_f32: np.ndarray,
    topk: int = 64,
    active_mask_u64: np.ndarray | None = None,
    active_mask_u8: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bs = np.ascontiguousarray(bs_u64, dtype=np.uint64)
    tb = np.ascontiguousarray(tok_bits_i32, dtype=np.int32).reshape(-1, 4)
    boosts = np.ascontiguousarray(boosts_f32, dtype=np.float32).reshape(-1)
    boosts = np.where(np.isfinite(boosts) & (boosts > 0.0), boosts, np.float32(0.0)).astype(np.float32)
    n_tokens = int(tb.shape[0])
    n_ent = int(n_entries)

    if n_ent == 0:
        raw_idf = (np.float32(0.1) * boosts).astype(np.float32)
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32), raw_idf

    n_words_u = (n_ent + 63) // 64
    rem_bits = n_ent & 63
    last_mask = np.uint64((1 << rem_bits) - 1) if rem_bits else np.uint64(0xFFFFFFFFFFFFFFFF)

    mask_u64 = (
        np.ascontiguousarray(active_mask_u64, dtype=np.uint64).reshape(-1)[:n_words_u]
        if active_mask_u64 is not None
        else None
    )
    mask_u8 = (
        np.asarray(active_mask_u8, dtype=bool).reshape(-1)[:n_ent]
        if active_mask_u8 is not None
        else None
    )

    hit_words: list[np.ndarray] = []
    df = np.empty(n_tokens, dtype=np.float64)
    for t in range(n_tokens):
        b0, b1, b2, b3 = int(tb[t, 0]), int(tb[t, 1]), int(tb[t, 2]), int(tb[t, 3])
        hw = (bs[b0, :n_words_u] & bs[b1, :n_words_u] & bs[b2, :n_words_u] & bs[b3, :n_words_u]).copy()
        hw[-1] &= last_mask
        if hasattr(np, "bitwise_count"):
            df[t] = float(np.bitwise_count(hw).sum())
        else:
            df[t] = float(_POPCNT_LUT[hw.view(np.uint8)].sum())
        if mask_u64 is not None:
            hw &= mask_u64
        hit_words.append(hw)

    log_n1 = math.log(float(n_ent) + 1.0)
    raw_idf = (np.maximum(log_n1 - np.log(df + 1.0), 0.1).astype(np.float32) * boosts).astype(np.float32)
    raw_idf = np.where(np.isfinite(raw_idf) & (raw_idf > 0.0), raw_idf, np.float32(0.0)).astype(np.float32)
    denom = float(raw_idf.sum(dtype=np.float64)) + 1e-6
    nw = np.where(
        (raw_idf > 0.0) & math.isfinite(denom) & (denom > 0.0),
        (raw_idf.astype(np.float64) / denom).astype(np.float32),
        np.float32(0.0),
    ).astype(np.float32)
    nw = np.where(np.isfinite(nw) & (nw > 0.0), nw, np.float32(0.0)).astype(np.float32)

    if topk <= 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32), raw_idf

    scores = np.zeros(n_ent, dtype=np.float32)
    for t, hw in enumerate(hit_words):
        w_t = float(nw[t])
        if not (w_t > 0.0 and math.isfinite(w_t)):
            continue
        nz = np.flatnonzero(hw)
        if nz.size == 0:
            continue
        u8 = np.ascontiguousarray(hw[nz], dtype="<u8").view(np.uint8)
        bits = np.unpackbits(u8, bitorder="little")
        loc = np.flatnonzero(bits)
        if loc.size > 0:
            rids = (nz[loc >> 6] << 6) + (loc & 63)
            rids = rids[rids < n_ent]
            if mask_u8 is not None:
                rids = rids[mask_u8[rids]]
            scores[rids] += np.float32(w_t)

    act_mask: np.ndarray | None = None
    if mask_u64 is not None:
        u8_m = np.ascontiguousarray(mask_u64, dtype="<u8").view(np.uint8)
        act_mask = np.unpackbits(u8_m, bitorder="little")[:n_ent].astype(bool)
    if mask_u8 is not None:
        act_mask = mask_u8 if act_mask is None else (act_mask & mask_u8)

    if act_mask is not None:
        act_ids = np.flatnonzero(act_mask).astype(np.int64)
        if act_ids.size == 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32), raw_idf
        act_scores = scores[act_ids]
        order = np.lexsort((act_ids, -act_scores))
        k_use = min(int(topk), int(act_ids.size))
        chosen = order[:k_use]
        return act_ids[chosen].astype(np.int64, copy=True), act_scores[chosen].astype(np.float32, copy=True), raw_idf

    all_ids = np.arange(n_ent, dtype=np.int64)
    order = np.lexsort((all_ids, -scores))
    k_use = min(int(topk), n_ent)
    chosen = order[:k_use]
    return all_ids[chosen].astype(np.int64, copy=True), scores[chosen].astype(np.float32, copy=True), raw_idf


def _numpy_lexbloom_score_candidates_split(
    bs_u64: np.ndarray,
    n_entries: int,
    tok_bits_i32: np.ndarray | Sequence[Sequence[int]],
    raw_idf_f32: np.ndarray,
    code_mask_u8: np.ndarray,
    cand_idxs_i64: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, bool]:
    bs = np.ascontiguousarray(bs_u64, dtype=np.uint64)
    tb = np.ascontiguousarray(tok_bits_i32, dtype=np.int32).reshape(-1, 4)
    idf = np.ascontiguousarray(raw_idf_f32, dtype=np.float32).reshape(-1)
    idf = np.where(np.isfinite(idf) & (idf > 0.0), idf, np.float32(0.0)).astype(np.float32)
    cm = np.asarray(code_mask_u8, dtype=bool).reshape(-1)
    cands = np.ascontiguousarray(cand_idxs_i64, dtype=np.int64).reshape(-1)
    n_cand = int(cands.shape[0])
    out_w = np.zeros(n_cand, dtype=np.float32)
    out_c = np.zeros(n_cand, dtype=np.float32)
    if n_cand == 0 or tb.shape[0] == 0 or n_entries == 0:
        return out_w, out_c, False

    w_word = np.where(~cm, idf, 0.0).astype(np.float32)
    w_word_sum = float(w_word.sum(dtype=np.float64))
    w_code = np.where(cm, idf, 0.0).astype(np.float32)
    w_code_sum = float(w_code.sum(dtype=np.float64))
    has_code = w_code_sum > 1e-6

    valid = (cands >= 0) & (cands < int(n_entries))
    safe = np.where(valid, cands, 0)
    w_idx = safe >> 6
    b_sh = (safe & 63).astype(np.uint64)

    for t in range(int(tb.shape[0])):
        ww = (float(w_word[t]) / w_word_sum) if (w_word_sum > 1e-6 and float(w_word[t]) > 0.0) else 0.0
        wc = (float(w_code[t]) / w_code_sum) if (w_code_sum > 1e-6 and float(w_code[t]) > 0.0) else 0.0
        if ww == 0.0 and wc == 0.0:
            continue
        b0, b1, b2, b3 = int(tb[t, 0]), int(tb[t, 1]), int(tb[t, 2]), int(tb[t, 3])
        hw_u = bs[b0, w_idx] & bs[b1, w_idx] & bs[b2, w_idx] & bs[b3, w_idx]
        pres = (((hw_u >> b_sh) & np.uint64(1)) != 0) & valid
        if ww > 0.0:
            out_w += pres.astype(np.float32) * np.float32(ww)
        if wc > 0.0:
            out_c += pres.astype(np.float32) * np.float32(wc)
    return out_w, out_c, has_code


def _numpy_matvec_f32(mat_f32: np.ndarray, vec_f32: np.ndarray) -> np.ndarray:
    m = np.ascontiguousarray(mat_f32, dtype=np.float32)
    v = np.ascontiguousarray(vec_f32, dtype=np.float32).reshape(-1)
    if m.shape[0] == 0:
        return np.empty(0, dtype=np.float32)
    return np.ascontiguousarray(m @ v, dtype=np.float32)


def _numpy_matvec_topk_f32(
    mat_f32: np.ndarray,
    vec_f32: np.ndarray,
    topk: int,
    dead_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    m = np.ascontiguousarray(mat_f32, dtype=np.float32)
    v = np.ascontiguousarray(vec_f32, dtype=np.float32).reshape(-1)
    n_rows = int(m.shape[0])
    if n_rows == 0 or topk <= 0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.int64)
    sims = (m @ v).astype(np.float32, copy=False)
    sims = np.where(np.isnan(sims), -np.inf, sims)
    if dead_mask is not None:
        dm = np.asarray(dead_mask, dtype=bool).reshape(-1)
        live_ids = np.flatnonzero(~dm).astype(np.int64)
        if live_ids.size == 0:
            return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.int64)
        live_s = sims[live_ids]
        order = np.lexsort((live_ids, -live_s))
        k_use = min(int(topk), int(live_ids.size))
        chosen = order[:k_use]
        return live_s[chosen].astype(np.float32, copy=True), live_ids[chosen].astype(np.int64, copy=True)
    all_ids = np.arange(n_rows, dtype=np.int64)
    order = np.lexsort((all_ids, -sims))
    k_use = min(int(topk), n_rows)
    chosen = order[:k_use]
    return sims[chosen].astype(np.float32, copy=True), all_ids[chosen].astype(np.int64, copy=True)


def hamming_scan_topk(
    db_u8: np.ndarray,
    q_u8: np.ndarray,
    k_cand: int,
    active_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Hamming distance scan returning `(dists_u16, idxs_i64)` sorted ascending by `(dist, idx)`."""
    k_i = int(k_cand)
    if k_i < 0:
        raise ValueError(f"k_cand must be non-negative, got {k_cand}")
    db = np.ascontiguousarray(db_u8, dtype=np.uint8)
    if db.ndim != 2:
        raise ValueError(f"db_u8 must be 2D, got shape {db.shape}")
    q = np.ascontiguousarray(q_u8, dtype=np.uint8).reshape(-1)
    n_rows = int(db.shape[0])
    row_bytes = int(db.shape[1])
    if int(q.shape[0]) != row_bytes:
        raise ValueError(f"q_u8 length {q.shape[0]} != row_bytes {row_bytes}")
    mask_u8 = np.ascontiguousarray(active_mask, dtype=bool).reshape(-1) if active_mask is not None else None
    if mask_u8 is not None and int(mask_u8.shape[0]) != n_rows:
        raise ValueError(f"active_mask length {mask_u8.shape[0]} != n_rows {n_rows}")
    if _fast_cpu is None:
        return _numpy_hamming_scan_topk(db, q, k_i, active_mask=mask_u8)
    d_bytes, i_bytes = _fast_cpu.hamming_scan_topk(db, n_rows, row_bytes, q, k_i, mask_u8)
    return (
        np.frombuffer(d_bytes, dtype=np.uint16).copy(),
        np.frombuffer(i_bytes, dtype=np.int64).copy(),
    )


def hamming_scan_slices_topk(
    ivf_db_u8: np.ndarray,
    ivf_doc_ids_i32: np.ndarray,
    slice_starts_i64: np.ndarray,
    slice_ends_i64: np.ndarray,
    q_u8: np.ndarray,
    k_cand: int,
    delta_db_u8: np.ndarray | None = None,
    delta_doc_ids_i32: np.ndarray | None = None,
    active_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Hamming scan over IVF cluster slices `[start, end)` plus optional delta rows."""
    k_i = int(k_cand)
    if k_i < 0:
        raise ValueError(f"k_cand must be non-negative, got {k_cand}")
    ivf_db = np.ascontiguousarray(ivf_db_u8, dtype=np.uint8)
    ivf_ids = np.ascontiguousarray(ivf_doc_ids_i32, dtype=np.int32).reshape(-1)
    starts = np.ascontiguousarray(slice_starts_i64, dtype=np.int64).reshape(-1)
    ends = np.ascontiguousarray(slice_ends_i64, dtype=np.int64).reshape(-1)
    q = np.ascontiguousarray(q_u8, dtype=np.uint8).reshape(-1)
    n_slices = int(starts.shape[0])
    if int(ends.shape[0]) != n_slices:
        raise ValueError(f"slice_ends length {ends.shape[0]} != slice_starts length {n_slices}")
    row_bytes = int(q.shape[0])
    if ivf_db.ndim == 2 and ivf_db.shape[0] > 0 and int(ivf_db.shape[1]) != row_bytes:
        raise ValueError(f"ivf_db_u8 row width {ivf_db.shape[1]} != q_u8 length {row_bytes}")
    max_ivf = int(ivf_ids.shape[0])
    if ivf_db.ndim == 2 and row_bytes > 0:
        max_ivf = min(max_ivf, int(ivf_db.shape[0]))
    if n_slices > 0 and bool(((starts < 0) | (ends < starts) | (ends > max_ivf)).any()):
        raise ValueError(f"Invalid slice bounds for IVF table length {max_ivf}")

    if delta_db_u8 is not None and delta_doc_ids_i32 is not None and delta_db_u8.shape[0] > 0:
        d_db = np.ascontiguousarray(delta_db_u8, dtype=np.uint8)
        d_ids = np.ascontiguousarray(delta_doc_ids_i32, dtype=np.int32).reshape(-1)
        if d_db.ndim == 2 and int(d_db.shape[1]) != row_bytes:
            raise ValueError(f"delta_db_u8 row width {d_db.shape[1]} != q_u8 length {row_bytes}")
        n_delta = int(d_db.shape[0])
        if int(d_ids.shape[0]) < n_delta:
            raise ValueError(f"delta_doc_ids length {d_ids.shape[0]} < n_delta {n_delta}")
    else:
        d_db = None
        d_ids = None
        n_delta = 0

    mask_u8 = np.ascontiguousarray(active_mask, dtype=bool).reshape(-1) if active_mask is not None else None
    if _fast_cpu is None:
        return _numpy_hamming_scan_slices_topk(
            ivf_db,
            ivf_ids,
            starts,
            ends,
            q,
            k_i,
            delta_db_u8=d_db,
            delta_doc_ids_i32=d_ids,
            active_mask=mask_u8,
        )
    d_bytes, i_bytes = _fast_cpu.hamming_scan_slices_topk(
        ivf_db,
        ivf_ids,
        starts,
        ends,
        n_slices,
        row_bytes,
        q,
        k_i,
        d_db,
        d_ids,
        n_delta,
        mask_u8,
    )
    return (
        np.frombuffer(d_bytes, dtype=np.uint16).copy(),
        np.frombuffer(i_bytes, dtype=np.int64).copy(),
    )


def rabitq4_score_candidates(
    packed4_u8: np.ndarray,
    alpha_f32: np.ndarray,
    zq_f32: np.ndarray,
    cand_idxs_i64: np.ndarray,
    lim4: float,
    erased_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Zero-allocation exact 4-bit asymmetric RaBitQ scorer for candidate row IDs."""
    p4 = np.ascontiguousarray(packed4_u8, dtype=np.uint8)
    if p4.ndim != 2:
        raise ValueError(f"packed4_u8 must be 2D, got shape {p4.shape}")
    alpha = np.ascontiguousarray(alpha_f32, dtype=np.float32).reshape(-1)
    zq = np.ascontiguousarray(zq_f32, dtype=np.float32).reshape(-1)
    cands = np.ascontiguousarray(cand_idxs_i64, dtype=np.int64).reshape(-1)
    n_rows = int(p4.shape[0])
    d_half = int(p4.shape[1])
    if int(alpha.shape[0]) < n_rows:
        raise ValueError(f"alpha_f32 length {alpha.shape[0]} < n_rows {n_rows}")
    if int(zq.shape[0]) != 2 * d_half:
        raise ValueError(f"zq_f32 length {zq.shape[0]} != 2 * d_half ({2 * d_half})")
    n_cand = int(cands.shape[0])
    erased_u8 = np.ascontiguousarray(erased_mask, dtype=bool).reshape(-1) if erased_mask is not None else None
    if erased_u8 is not None and int(erased_u8.shape[0]) != n_rows:
        raise ValueError(f"erased_mask length {erased_u8.shape[0]} != n_rows {n_rows}")
    if _fast_cpu is None:
        return _numpy_rabitq4_score_candidates(
            p4, alpha, zq, cands, float(lim4), erased_mask=erased_u8
        )
    out_bytes = _fast_cpu.rabitq4_score_candidates(
        p4, n_rows, d_half, alpha, zq, cands, n_cand, float(lim4), erased_u8
    )
    return np.frombuffer(out_bytes, dtype=np.float32).copy()


def rabitq1_score_candidates(
    packed_sign_u8: np.ndarray,
    alpha_f32: np.ndarray,
    zq_f32: np.ndarray,
    cand_idxs_i64: np.ndarray,
    erased_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Exact 1-bit asymmetric RaBitQ candidate scorer using L1 nibble LUTs."""
    ps = np.ascontiguousarray(packed_sign_u8, dtype=np.uint8)
    if ps.ndim != 2:
        raise ValueError(f"packed_sign_u8 must be 2D, got shape {ps.shape}")
    alpha = np.ascontiguousarray(alpha_f32, dtype=np.float32).reshape(-1)
    zq = np.ascontiguousarray(zq_f32, dtype=np.float32).reshape(-1)
    cands = np.ascontiguousarray(cand_idxs_i64, dtype=np.int64).reshape(-1)
    n_rows = int(ps.shape[0])
    row_bytes = int(ps.shape[1])
    if int(alpha.shape[0]) < n_rows:
        raise ValueError(f"alpha_f32 length {alpha.shape[0]} < n_rows {n_rows}")
    if int(zq.shape[0]) != row_bytes * 8:
        raise ValueError(f"zq_f32 length {zq.shape[0]} != row_bytes * 8 ({row_bytes * 8})")
    n_cand = int(cands.shape[0])
    erased_u8 = np.ascontiguousarray(erased_mask, dtype=bool).reshape(-1) if erased_mask is not None else None
    if erased_u8 is not None and int(erased_u8.shape[0]) != n_rows:
        raise ValueError(f"erased_mask length {erased_u8.shape[0]} != n_rows {n_rows}")
    if _fast_cpu is None:
        return _numpy_rabitq1_score_candidates(
            ps, alpha, zq, cands, erased_mask=erased_u8
        )
    out_bytes = _fast_cpu.rabitq1_score_candidates(
        ps, n_rows, row_bytes, alpha, zq, cands, n_cand, erased_u8
    )
    return np.frombuffer(out_bytes, dtype=np.float32).copy()


def lexbloom_bitsliced_scan(
    bs_u64: np.ndarray,
    n_entries: int,
    tok_bits_i32: np.ndarray | Sequence[Sequence[int]],
    boosts_f32: np.ndarray,
    topk: int = 64,
    active_mask_u64: np.ndarray | None = None,
    active_mask_u8: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact bit-sliced uint64 LexBloom scan returning `(top_idxs_i64, top_scores_f32, raw_idf_f32)`."""
    n_ent = int(n_entries)
    k_i = int(topk)
    if n_ent < 0 or k_i < 0:
        raise ValueError(f"n_entries ({n_entries}) and topk ({topk}) must be non-negative")
    bs = np.ascontiguousarray(bs_u64, dtype=np.uint64)
    tb = np.ascontiguousarray(tok_bits_i32, dtype=np.int32).reshape(-1)
    if tb.size % 4 != 0:
        raise ValueError(f"tok_bits_i32 length must be a multiple of 4, got {tb.size}")
    boosts = np.ascontiguousarray(boosts_f32, dtype=np.float32).reshape(-1)
    n_bits = int(bs.shape[0]) if bs.ndim >= 1 else 0
    n_words = int(bs.shape[1]) if bs.ndim == 2 else 0
    if n_ent > 0 and n_words < (n_ent + 63) // 64:
        raise ValueError(f"n_words ({n_words}) too small for n_entries ({n_ent})")
    n_tokens = int(tb.size // 4)
    if boosts.shape[0] != n_tokens:
        raise ValueError(f"boosts_f32 length {boosts.shape[0]} != n_tokens {n_tokens}")
    if tb.size > 0 and bool(((tb < 0) | (tb >= n_bits)).any()):
        raise ValueError(f"tok_bits_i32 contains out-of-range bit index for n_bits={n_bits}")
    m64 = np.ascontiguousarray(active_mask_u64, dtype=np.uint64).reshape(-1) if active_mask_u64 is not None else None
    m8 = np.ascontiguousarray(active_mask_u8, dtype=bool).reshape(-1) if active_mask_u8 is not None else None
    if m64 is not None and n_ent > 0 and int(m64.shape[0]) < (n_ent + 63) // 64:
        raise ValueError(f"active_mask_u64 length {m64.shape[0]} too small for n_entries={n_ent}")
    if m8 is not None and int(m8.shape[0]) < n_ent:
        raise ValueError(f"active_mask_u8 length {m8.shape[0]} < n_entries={n_ent}")
    if _fast_cpu is None:
        return _numpy_lexbloom_bitsliced_scan(
            bs,
            n_ent,
            tb,
            boosts,
            topk=k_i,
            active_mask_u64=m64,
            active_mask_u8=m8,
        )
    i_bytes, s_bytes, idf_bytes = _fast_cpu.lexbloom_bitsliced_scan(
        bs, n_bits, n_words, n_ent, tb, boosts, n_tokens, m64, m8, k_i
    )
    return (
        np.frombuffer(i_bytes, dtype=np.int64).copy(),
        np.frombuffer(s_bytes, dtype=np.float32).copy(),
        np.frombuffer(idf_bytes, dtype=np.float32).copy(),
    )


def lexbloom_score_candidates_split(
    bs_u64: np.ndarray,
    n_entries: int,
    tok_bits_i32: np.ndarray | Sequence[Sequence[int]],
    raw_idf_f32: np.ndarray,
    code_mask_u8: np.ndarray,
    cand_idxs_i64: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Exact split `(s_word, s_code, has_code)` candidate scoring over bit-sliced LexBloom."""
    n_ent = int(n_entries)
    if n_ent < 0:
        raise ValueError(f"n_entries must be non-negative, got {n_entries}")
    bs = np.ascontiguousarray(bs_u64, dtype=np.uint64)
    tb = np.ascontiguousarray(tok_bits_i32, dtype=np.int32).reshape(-1)
    if tb.size % 4 != 0:
        raise ValueError(f"tok_bits_i32 length must be a multiple of 4, got {tb.size}")
    idf = np.ascontiguousarray(raw_idf_f32, dtype=np.float32).reshape(-1)
    cm = np.ascontiguousarray(code_mask_u8, dtype=bool).reshape(-1)
    cands = np.ascontiguousarray(cand_idxs_i64, dtype=np.int64).reshape(-1)
    n_bits = int(bs.shape[0]) if bs.ndim >= 1 else 0
    n_words = int(bs.shape[1]) if bs.ndim == 2 else 0
    if n_ent > 0 and n_words < (n_ent + 63) // 64:
        raise ValueError(f"n_words ({n_words}) too small for n_entries ({n_ent})")
    n_tokens = int(tb.size // 4)
    if idf.shape[0] != n_tokens or cm.shape[0] != n_tokens:
        raise ValueError(f"raw_idf ({idf.shape[0]}) / code_mask ({cm.shape[0]}) length != n_tokens ({n_tokens})")
    if tb.size > 0 and bool(((tb < 0) | (tb >= n_bits)).any()):
        raise ValueError(f"tok_bits_i32 contains out-of-range bit index for n_bits={n_bits}")
    if _fast_cpu is None:
        return _numpy_lexbloom_score_candidates_split(
            bs, n_ent, tb, idf, cm, cands
        )
    sw_b, sc_b, has_code = _fast_cpu.lexbloom_score_candidates_split(
        bs, n_bits, n_words, n_ent, tb, idf, cm, n_tokens, cands, int(cands.shape[0])
    )
    return (
        np.frombuffer(sw_b, dtype=np.float32).copy(),
        np.frombuffer(sc_b, dtype=np.float32).copy(),
        bool(has_code),
    )


def matvec_f32(mat_f32: np.ndarray, vec_f32: np.ndarray) -> np.ndarray:
    """Multi-threaded SIMD float32 matrix-vector product `mat_f32 @ vec_f32`."""
    m = np.ascontiguousarray(mat_f32, dtype=np.float32)
    if m.ndim != 2:
        raise ValueError(f"mat_f32 must be 2D, got shape {m.shape}")
    v = np.ascontiguousarray(vec_f32, dtype=np.float32).reshape(-1)
    n_rows = int(m.shape[0])
    dim = int(m.shape[1])
    if int(v.shape[0]) != dim:
        raise ValueError(f"vec_f32 length {v.shape[0]} != mat_f32 dim {dim}")
    if _fast_cpu is None:
        return _numpy_matvec_f32(m, v)
    out_b = _fast_cpu.matvec_f32(m, n_rows, dim, v)
    return np.frombuffer(out_b, dtype=np.float32).copy()


def matvec_topk_f32(
    mat_f32: np.ndarray,
    vec_f32: np.ndarray,
    topk: int,
    dead_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Multi-threaded SIMD float32 `mat_f32 @ vec_f32` top-`topk` returning `(scores_f32, idxs_i64)`."""
    k_i = int(topk)
    if k_i < 0:
        raise ValueError(f"topk must be non-negative, got {topk}")
    m = np.ascontiguousarray(mat_f32, dtype=np.float32)
    if m.ndim != 2:
        raise ValueError(f"mat_f32 must be 2D, got shape {m.shape}")
    v = np.ascontiguousarray(vec_f32, dtype=np.float32).reshape(-1)
    n_rows = int(m.shape[0])
    dim = int(m.shape[1])
    if int(v.shape[0]) != dim:
        raise ValueError(f"vec_f32 length {v.shape[0]} != mat_f32 dim {dim}")
    dm = np.ascontiguousarray(dead_mask, dtype=bool).reshape(-1) if dead_mask is not None else None
    if dm is not None and int(dm.shape[0]) != n_rows:
        raise ValueError(f"dead_mask length {dm.shape[0]} != n_rows {n_rows}")
    if _fast_cpu is None:
        return _numpy_matvec_topk_f32(m, v, k_i, dead_mask=dm)
    s_b, i_b = _fast_cpu.matvec_topk_f32(m, n_rows, dim, v, k_i, dm)
    return (
        np.frombuffer(s_b, dtype=np.float32).copy(),
        np.frombuffer(i_b, dtype=np.int64).copy(),
    )


# -------------------------------------------------------------------------
# Hybrid & Residual Kernels: Orthogonal Residual ExRaBitQ, FastScan, KeyedBM25-BMW, Dual-Plane
# -------------------------------------------------------------------------

_EX4_VALS_NP = np.array(
    [-0.5, -1.5, -2.5, -3.5, -4.5, -5.5, -6.5, -7.5,
      0.5,  1.5,  2.5,  3.5,  4.5,  5.5,  6.5,  7.5],
    dtype=np.float32,
)


def _numpy_exrabitq4_quantize_batch(
    r_f32: np.ndarray, key_bits: int = 4
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r = np.ascontiguousarray(r_f32, dtype=np.float32)
    r = np.where(np.isfinite(r), r, np.float32(0.0)).astype(np.float32, copy=False)
    n_rows, dim = int(r.shape[0]), int(r.shape[1])
    rb = dim // 8
    ex_rb = rb * 3 if key_bits == 4 else 0
    sign_out = np.zeros((n_rows, rb), dtype=np.uint8)
    ex3_out = np.zeros((n_rows, ex_rb), dtype=np.uint8)
    f1b_out = np.zeros(n_rows, dtype=np.float16)
    f4b_out = np.zeros(n_rows if key_bits == 4 else 0, dtype=np.float16)
    if n_rows == 0 or dim == 0:
        return sign_out, ex3_out, f1b_out, f4b_out

    r64 = r.astype(np.float64)
    r_norm = np.linalg.norm(r64, axis=-1)
    valid = (r_norm > 1e-7) & np.isfinite(r_norm)
    sqrt_d = math.sqrt(float(dim))

    if np.any(valid):
        rv = r[valid]
        sign_out[valid] = np.packbits((rv >= 0.0).astype(np.uint8), axis=-1, bitorder="big")
        abs_sum = np.abs(r64[valid]).sum(axis=-1)
        dot_1b = (abs_sum / r_norm[valid]) / sqrt_d
        f1b = np.where(dot_1b > 1e-7, r_norm[valid] / np.maximum(dot_1b, 1e-12), 0.0)
        f1b_out[valid] = np.clip(f1b, -65504.0, 65504.0).astype(np.float16)

    if key_bits != 4 or not np.any(valid):
        return sign_out, ex3_out, f1b_out, f4b_out

    # Vectorized optimal-t* search matching C99 sr_quant_row_exrq
    v_idxs = np.flatnonzero(valid)
    abs_v = np.abs(r64[v_idxs])
    inv_norm = 1.0 / r_norm[v_idxs]
    best_cos = np.full(v_idxs.shape[0], -1.0, dtype=np.float64)
    best_t = np.full(v_idxs.shape[0], 2.6 * sqrt_d, dtype=np.float64)

    for m in range(16):
        t_raw = (1.8 + 0.16 * float(m)) * sqrt_d
        q = np.minimum(7, (abs_v * (t_raw * inv_norm)[:, None]).astype(np.int64))
        c = q.astype(np.float64) + 0.5
        num = (abs_v * c).sum(axis=-1)
        den = (c * c).sum(axis=-1)
        cs = np.where(den > 0.0, num / np.sqrt(np.maximum(den, 1e-30)), 0.0)
        better = cs > best_cos
        best_cos = np.where(better, cs, best_cos)
        best_t = np.where(better, t_raw, best_t)

    step = 0.08 * sqrt_d
    for _ in range(4):
        for direction in (-1.0, 1.0):
            cand_t = best_t + direction * step
            ok = cand_t > 0.5 * sqrt_d
            t_eff = np.where(ok, cand_t, best_t) * inv_norm
            q = np.minimum(7, (abs_v * t_eff[:, None]).astype(np.int64))
            c = q.astype(np.float64) + 0.5
            num = (abs_v * c).sum(axis=-1)
            den = (c * c).sum(axis=-1)
            cs = np.where(den > 0.0, num / np.sqrt(np.maximum(den, 1e-30)), 0.0)
            better = ok & (cs > best_cos)
            best_cos = np.where(better, cs, best_cos)
            best_t = np.where(better, cand_t, best_t)
        step *= 0.5

    q_opt = np.clip((abs_v * (best_t * inv_norm)[:, None]).astype(np.int64), 0, 7).astype(np.uint8)
    dot_4b_raw = ((abs_v * inv_norm[:, None]) * (q_opt.astype(np.float64) + 0.5)).sum(axis=-1)
    dot_4b_scaled = dot_4b_raw / sqrt_d
    f4b = np.where(dot_4b_scaled > 1e-7, r_norm[v_idxs] / np.maximum(dot_4b_scaled, 1e-12), 0.0)
    f4b_out[v_idxs] = np.clip(f4b, -65504.0, 65504.0).astype(np.float16)

    q8 = q_opt.reshape(v_idxs.shape[0], rb, 8)
    packed3 = np.empty((v_idxs.shape[0], rb, 3), dtype=np.uint8)
    packed3[:, :, 0] = q8[:, :, 0] | (q8[:, :, 1] << 3) | ((q8[:, :, 2] & 3) << 6)
    packed3[:, :, 1] = (q8[:, :, 2] >> 2) | (q8[:, :, 3] << 1) | (q8[:, :, 4] << 4) | ((q8[:, :, 5] & 1) << 7)
    packed3[:, :, 2] = (q8[:, :, 5] >> 1) | (q8[:, :, 6] << 2) | (q8[:, :, 7] << 5)
    ex3_out[v_idxs] = packed3.reshape(v_idxs.shape[0], ex_rb)
    return sign_out, ex3_out, f1b_out, f4b_out


def exrabitq4_quantize_batch(
    r_f32: np.ndarray, key_bits: int = 4
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Quantize residual float32 vectors into 1-bit sign + optional 3-bit ExRaBitQ optimal-t* codes.

    Returns `(packed_sign_u8[N, D/8], packed_ex3_u8[N, 3*D/8 or 0], f1b_f16[N], f4b_f16[N or 0])`.
    """
    r = np.ascontiguousarray(r_f32, dtype=np.float32)
    if r.ndim != 2:
        raise ValueError(f"r_f32 must be 2D, got shape {r.shape}")
    n_rows, dim = int(r.shape[0]), int(r.shape[1])
    kb = int(key_bits)
    if dim % 8 != 0 or kb not in (1, 4):
        raise ValueError(f"dim ({dim}) must be divisible by 8 and key_bits ({kb}) in {{1, 4}}")
    if _fast_cpu is None:
        return _numpy_exrabitq4_quantize_batch(r, key_bits=kb)
    sb, eb, f1b, f4b = _fast_cpu.exrabitq4_quantize_batch(r, n_rows, dim, kb)
    rb = dim // 8
    ex_rb = rb * 3 if kb == 4 else 0
    return (
        np.frombuffer(sb, dtype=np.uint8).copy().reshape(n_rows, rb),
        np.frombuffer(eb, dtype=np.uint8).copy().reshape(n_rows, ex_rb),
        np.frombuffer(f1b, dtype=np.float16).copy(),
        np.frombuffer(f4b, dtype=np.float16).copy(),
    )


def _numpy_fastscan_pack_blocks(packed_sign_u8: np.ndarray) -> np.ndarray:
    ps = np.ascontiguousarray(packed_sign_u8, dtype=np.uint8)
    n_rows, row_bytes = int(ps.shape[0]), int(ps.shape[1])
    n_blocks = (n_rows + 31) // 32
    if n_blocks == 0 or row_bytes == 0:
        return np.empty(0, dtype=np.uint8)
    pad = n_blocks * 32 - n_rows
    if pad > 0:
        ps_pad = np.vstack([ps, np.zeros((pad, row_bytes), dtype=np.uint8)])
    else:
        ps_pad = ps
    ps_blk = ps_pad.reshape(n_blocks, 2, 16, row_bytes)
    b0 = ps_blk[:, 0, :, :]  # (B, 16, rb)
    b1 = ps_blk[:, 1, :, :]  # (B, 16, rb)
    g_hi = ((b0 >> 4) & 0x0F) | (b1 & 0xF0)       # (B, 16, rb)
    g_lo = (b0 & 0x0F) | ((b1 & 0x0F) << 4)       # (B, 16, rb)
    # Transpose to (B, rb, 2, 16) -> (B * rb * 32)
    out = np.empty((n_blocks, row_bytes, 2, 16), dtype=np.uint8)
    out[:, :, 0, :] = np.swapaxes(g_hi, 1, 2)
    out[:, :, 1, :] = np.swapaxes(g_lo, 1, 2)
    return np.ascontiguousarray(out.reshape(-1), dtype=np.uint8)


def fastscan_pack_blocks(packed_sign_u8: np.ndarray) -> np.ndarray:
    """Pack `(N, row_bytes)` 1-bit sign codes into 32-vector interleaved nibble FastScan blocks."""
    ps = np.ascontiguousarray(packed_sign_u8, dtype=np.uint8)
    if ps.ndim != 2:
        raise ValueError(f"packed_sign_u8 must be 2D, got shape {ps.shape}")
    n_rows, row_bytes = int(ps.shape[0]), int(ps.shape[1])
    if _fast_cpu is None:
        return _numpy_fastscan_pack_blocks(ps)
    out_b = _fast_cpu.fastscan_pack_blocks(ps, n_rows, row_bytes)
    return np.frombuffer(out_b, dtype=np.uint8).copy()


def _numpy_fastscan_build_lut(zq_perp: np.ndarray) -> tuple[np.ndarray, float, float]:
    dim = int(zq_perp.shape[0])
    max_abs = float(np.max(np.abs(zq_perp))) if dim > 0 else 0.0
    n_groups = dim // 4
    if not (max_abs > 1e-12 and math.isfinite(max_abs)):
        return np.zeros((n_groups, 16), dtype=np.uint8), 0.0, 0.0
    inv_step = 7.5 / max_abs
    q = np.clip(np.floor((zq_perp + max_abs) * inv_step + 0.5), 0, 15).astype(np.uint8).reshape(n_groups, 4)
    nq = (15 - q).astype(np.uint8)
    lut = np.empty((n_groups, 16), dtype=np.uint8)
    for m in range(16):
        lut[:, m] = (
            (q[:, 0] if (m & 8) else nq[:, 0])
            + (q[:, 1] if (m & 4) else nq[:, 1])
            + (q[:, 2] if (m & 2) else nq[:, 2])
            + (q[:, 3] if (m & 1) else nq[:, 3])
        )
    scale_fs = (max_abs / 7.5) / math.sqrt(float(dim))
    bias_fs = 7.5 * float(dim)
    return lut, scale_fs, bias_fs


def _numpy_fastscan_ivf_residual_topk(
    fs_blocks_u8: np.ndarray,
    blk_starts_i64: np.ndarray,
    doc_starts_i64: np.ndarray,
    doc_ends_i64: np.ndarray,
    cluster_ids_i32: np.ndarray,
    cluster_dots_f32: np.ndarray,
    ivf_ids_i32: np.ndarray,
    ivf_beta_f16: np.ndarray,
    ivf_f1b_f16: np.ndarray,
    centroids_f32: np.ndarray,
    zq_f32: np.ndarray,
    k_cand: int,
    delta_sign_u8: np.ndarray | None = None,
    delta_beta_f16: np.ndarray | None = None,
    delta_f1b_f16: np.ndarray | None = None,
    delta_ids_i32: np.ndarray | None = None,
    active_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    del delta_beta_f16
    zq = np.where(np.isfinite(zq_f32), zq_f32, np.float32(0.0)).astype(np.float32, copy=False).reshape(-1)
    dim = int(zq.shape[0])
    n_probe = int(blk_starts_i64.shape[0])
    if k_cand <= 0 or dim == 0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.int64)
    n_groups = dim // 4
    blk_stride = n_groups * 16
    nlist = int(centroids_f32.shape[0])
    mask_b = np.asarray(active_mask, dtype=bool).reshape(-1) if active_mask is not None else None

    score_parts: list[np.ndarray] = []
    id_parts: list[np.ndarray] = []

    for p in range(n_probe):
        r0 = int(doc_starts_i64[p])
        r1 = int(doc_ends_i64[p])
        if r0 >= r1:
            continue
        cid = int(cluster_ids_i32[p])
        qc = float(cluster_dots_f32[p]) if math.isfinite(float(cluster_dots_f32[p])) else 0.0
        if 0 <= cid < nlist:
            zq_perp = zq - np.float32(qc) * centroids_f32[cid]
        else:
            zq_perp = zq
            qc = 0.0
        lut, scale_fs, bias_fs = _numpy_fastscan_build_lut(zq_perp)
        n_rows_c = r1 - r0
        n_blks = (n_rows_c + 31) // 32
        b_base = int(blk_starts_i64[p])
        blks = fs_blocks_u8[b_base * blk_stride : (b_base + n_blks) * blk_stride].reshape(n_blks, n_groups, 16)
        g_idx = np.arange(n_groups, dtype=np.int64)[None, :, None]
        acc_lo = lut[g_idx, blks & 0x0F].sum(axis=1, dtype=np.uint32)  # (n_blks, 16)
        acc_hi = lut[g_idx, blks >> 4].sum(axis=1, dtype=np.uint32)    # (n_blks, 16)
        acc = np.concatenate([acc_lo, acc_hi], axis=1).reshape(-1)[:n_rows_c].astype(np.float32)

        dids = ivf_ids_i32[r0:r1].astype(np.int64)
        valid = dids >= 0
        if mask_b is not None:
            in_b = valid & (dids < mask_b.shape[0])
            safe = np.where(in_b, dids, 0)
            valid = in_b & mask_b[safe]
        if not np.any(valid):
            continue
        beta = ivf_beta_f16[r0:r1].astype(np.float32)
        f1b = ivf_f1b_f16[r0:r1].astype(np.float32)
        sc = beta * np.float32(qc) + f1b * np.float32(scale_fs) * (acc - np.float32(bias_fs))
        sc = np.where(np.isfinite(sc), sc, np.float32(-1e9)).astype(np.float32)
        score_parts.append(sc[valid])
        id_parts.append(dids[valid])

    if delta_sign_u8 is not None and delta_f1b_f16 is not None and delta_ids_i32 is not None and delta_sign_u8.shape[0] > 0:
        dids = delta_ids_i32.astype(np.int64).reshape(-1)
        valid = dids >= 0
        if mask_b is not None:
            in_b = valid & (dids < mask_b.shape[0])
            safe = np.where(in_b, dids, 0)
            valid = in_b & mask_b[safe]
        if np.any(valid):
            bits = np.unpackbits(delta_sign_u8[valid], axis=-1, bitorder="big")[:, :dim]
            sgn = bits.astype(np.float32) * 2.0 - 1.0
            dot = (sgn @ zq) / np.float32(math.sqrt(float(dim)))
            f1b = delta_f1b_f16[valid].astype(np.float32)
            sc = f1b * dot
            sc = np.where(np.isfinite(sc), sc, np.float32(-1e9)).astype(np.float32)
            score_parts.append(sc)
            id_parts.append(dids[valid])

    if not score_parts:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.int64)
    all_s = np.concatenate(score_parts) if len(score_parts) > 1 else score_parts[0]
    all_i = np.concatenate(id_parts) if len(id_parts) > 1 else id_parts[0]
    order = np.lexsort((all_i, -all_s))
    take = min(int(k_cand), int(order.shape[0]))
    top = order[:take]
    return all_s[top].astype(np.float32, copy=True), all_i[top].astype(np.int64, copy=True)


def fastscan_ivf_residual_topk(
    fs_blocks_u8: np.ndarray,
    blk_starts_i64: np.ndarray,
    doc_starts_i64: np.ndarray,
    doc_ends_i64: np.ndarray,
    cluster_ids_i32: np.ndarray,
    cluster_dots_f32: np.ndarray,
    ivf_ids_i32: np.ndarray,
    ivf_beta_f16: np.ndarray,
    ivf_f1b_f16: np.ndarray,
    centroids_f32: np.ndarray,
    zq_f32: np.ndarray,
    k_cand: int,
    delta_sign_u8: np.ndarray | None = None,
    delta_beta_f16: np.ndarray | None = None,
    delta_f1b_f16: np.ndarray | None = None,
    delta_ids_i32: np.ndarray | None = None,
    active_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Multi-threaded SIMD 4-bit-query x 1-bit-DB FastScan IVF residual top-`k_cand`."""
    fs = np.ascontiguousarray(fs_blocks_u8, dtype=np.uint8).reshape(-1)
    bs = np.ascontiguousarray(blk_starts_i64, dtype=np.int64).reshape(-1)
    ds = np.ascontiguousarray(doc_starts_i64, dtype=np.int64).reshape(-1)
    de = np.ascontiguousarray(doc_ends_i64, dtype=np.int64).reshape(-1)
    ci = np.ascontiguousarray(cluster_ids_i32, dtype=np.int32).reshape(-1)
    cd = np.ascontiguousarray(cluster_dots_f32, dtype=np.float32).reshape(-1)
    iids = np.ascontiguousarray(ivf_ids_i32, dtype=np.int32).reshape(-1)
    ibeta = np.ascontiguousarray(ivf_beta_f16, dtype=np.float16).reshape(-1)
    if1b = np.ascontiguousarray(ivf_f1b_f16, dtype=np.float16).reshape(-1)
    cents = np.ascontiguousarray(centroids_f32, dtype=np.float32)
    zq = np.ascontiguousarray(zq_f32, dtype=np.float32).reshape(-1)
    n_probe = int(bs.shape[0])
    nlist = int(cents.shape[0]) if cents.ndim == 2 else 0
    dim = int(zq.shape[0])
    k_i = int(k_cand)
    n_delta = int(delta_ids_i32.shape[0]) if (delta_ids_i32 is not None and delta_sign_u8 is not None) else 0
    dsign = np.ascontiguousarray(delta_sign_u8, dtype=np.uint8) if n_delta > 0 else None
    dbeta = np.ascontiguousarray(delta_beta_f16, dtype=np.float16).reshape(-1) if (n_delta > 0 and delta_beta_f16 is not None) else None
    df1b = np.ascontiguousarray(delta_f1b_f16, dtype=np.float16).reshape(-1) if (n_delta > 0 and delta_f1b_f16 is not None) else None
    dids = np.ascontiguousarray(delta_ids_i32, dtype=np.int32).reshape(-1) if n_delta > 0 else None
    mask_u8 = np.ascontiguousarray(active_mask, dtype=bool).reshape(-1) if active_mask is not None else None

    if _fast_cpu is None:
        return _numpy_fastscan_ivf_residual_topk(
            fs, bs, ds, de, ci, cd, iids, ibeta, if1b, cents, zq, k_i,
            delta_sign_u8=dsign, delta_beta_f16=dbeta, delta_f1b_f16=df1b,
            delta_ids_i32=dids, active_mask=mask_u8,
        )
    s_b, i_b = _fast_cpu.fastscan_ivf_residual_topk(
        fs, bs, ds, de, ci, cd, n_probe, iids, ibeta, if1b,
        cents, nlist, zq, dim, k_i, dsign, dbeta, df1b, dids, n_delta, mask_u8,
    )
    return (
        np.frombuffer(s_b, dtype=np.float32).copy(),
        np.frombuffer(i_b, dtype=np.int64).copy(),
    )


def _numpy_exrabitq_score_candidates(
    packed_sign_u8: np.ndarray,
    packed_ex3_u8: np.ndarray | None,
    beta_f16: np.ndarray,
    f_rescale_f16: np.ndarray,
    doc_clusters_u16: np.ndarray,
    centroids_f32: np.ndarray,
    zq_f32: np.ndarray,
    cand_idxs_i64: np.ndarray,
    erased_mask: np.ndarray | None = None,
) -> np.ndarray:
    cands = np.ascontiguousarray(cand_idxs_i64, dtype=np.int64).reshape(-1)
    n_cand = int(cands.shape[0])
    n_rows = int(packed_sign_u8.shape[0])
    dim = int(zq_f32.shape[0])
    if n_cand == 0:
        return np.empty(0, dtype=np.float32)
    if n_rows == 0 or dim == 0:
        return np.full(n_cand, -1e9, dtype=np.float32)

    zq = np.where(np.isfinite(zq_f32), zq_f32, np.float32(0.0)).astype(np.float32, copy=False).reshape(-1)
    nlist = int(centroids_f32.shape[0]) if centroids_f32.ndim == 2 else 0
    q_dot_c = (centroids_f32 @ zq).astype(np.float32) if nlist > 0 else np.empty(0, dtype=np.float32)
    q_dot_c = np.where(np.isfinite(q_dot_c), q_dot_c, np.float32(0.0)).astype(np.float32, copy=False)

    valid = (cands >= 0) & (cands < n_rows)
    safe = np.where(valid, cands, 0)
    if erased_mask is not None:
        em = np.asarray(erased_mask, dtype=bool).reshape(-1)
        valid = valid & (~em[safe])

    cids = doc_clusters_u16[safe].astype(np.int64)
    has_c = (cids != 0xFFFF) & (cids < nlist) & (nlist > 0)
    safe_c = np.where(has_c, cids, 0)
    qc = (
        np.where(has_c, q_dot_c[safe_c], np.float32(0.0)).astype(np.float32)
        if nlist > 0
        else np.zeros(n_cand, dtype=np.float32)
    )
    zq_eff = np.broadcast_to(zq[None, :], (n_cand, dim)).copy()
    if np.any(has_c):
        zq_eff[has_c] -= qc[has_c, None] * centroids_f32[safe_c[has_c]]

    ps = packed_sign_u8[safe]
    bits = np.unpackbits(ps, axis=-1, bitorder="big")[:, :dim]
    inv_sqrt_d = np.float32(1.0 / math.sqrt(float(dim)))

    if packed_ex3_u8 is not None:
        rb = dim // 8
        p3 = packed_ex3_u8[safe].reshape(n_cand, rb, 3)
        b0, b1, b2 = p3[:, :, 0], p3[:, :, 1], p3[:, :, 2]
        q8 = np.empty((n_cand, rb, 8), dtype=np.uint8)
        q8[:, :, 0] = b0 & 7
        q8[:, :, 1] = (b0 >> 3) & 7
        q8[:, :, 2] = ((b0 >> 6) & 3) | ((b1 & 1) << 2)
        q8[:, :, 3] = (b1 >> 1) & 7
        q8[:, :, 4] = (b1 >> 4) & 7
        q8[:, :, 5] = ((b1 >> 7) & 1) | ((b2 & 3) << 1)
        q8[:, :, 6] = (b2 >> 2) & 7
        q8[:, :, 7] = (b2 >> 5) & 7
        cx = _EX4_VALS_NP[(bits << 3) | q8.reshape(n_cand, dim)]
        dot = (zq_eff * cx).sum(axis=-1, dtype=np.float32) * inv_sqrt_d
    else:
        sgn = bits.astype(np.float32) * 2.0 - 1.0
        dot = (zq_eff * sgn).sum(axis=-1, dtype=np.float32) * inv_sqrt_d

    beta = beta_f16[safe].astype(np.float32)
    fres = f_rescale_f16[safe].astype(np.float32)
    sc = beta * qc + np.where(np.isfinite(fres) & (fres != 0.0), fres * dot, np.float32(0.0))
    sc = np.where(valid & np.isfinite(sc), sc, np.float32(-1e9)).astype(np.float32)
    return sc


def exrabitq_score_candidates(
    packed_sign_u8: np.ndarray,
    packed_ex3_u8: np.ndarray | None,
    beta_f16: np.ndarray,
    f_rescale_f16: np.ndarray,
    doc_clusters_u16: np.ndarray,
    centroids_f32: np.ndarray,
    zq_f32: np.ndarray,
    cand_idxs_i64: np.ndarray,
    erased_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Orthogonal residual 1-bit or 4-bit (1b+3b) ExRaBitQ exact candidate scorer."""
    ps = np.ascontiguousarray(packed_sign_u8, dtype=np.uint8)
    ex3 = np.ascontiguousarray(packed_ex3_u8, dtype=np.uint8) if packed_ex3_u8 is not None else None
    beta = np.ascontiguousarray(beta_f16, dtype=np.float16).reshape(-1)
    fres = np.ascontiguousarray(f_rescale_f16, dtype=np.float16).reshape(-1)
    dc = np.ascontiguousarray(doc_clusters_u16, dtype=np.uint16).reshape(-1)
    cents = np.ascontiguousarray(centroids_f32, dtype=np.float32)
    zq = np.ascontiguousarray(zq_f32, dtype=np.float32).reshape(-1)
    cands = np.ascontiguousarray(cand_idxs_i64, dtype=np.int64).reshape(-1)
    em = np.ascontiguousarray(erased_mask, dtype=bool).reshape(-1) if erased_mask is not None else None
    nlist = int(cents.shape[0]) if cents.ndim == 2 else 0
    n_rows = int(ps.shape[0])
    dim = int(zq.shape[0])
    n_cand = int(cands.shape[0])
    if _fast_cpu is None:
        return _numpy_exrabitq_score_candidates(
            ps, ex3, beta, fres, dc, cents, zq, cands, erased_mask=em
        )
    out_b = _fast_cpu.exrabitq_score_candidates(
        ps, ex3, beta, fres, dc, cents, nlist, n_rows, dim, zq, cands, n_cand, em
    )
    return np.frombuffer(out_b, dtype=np.float32).copy()


def _py_decode_kbm25_term(
    postings: np.ndarray, off0: int, off1: int
) -> tuple[list[int], list[int]]:
    buf = memoryview(postings)
    pos = off0
    dids: list[int] = []
    tfs: list[int] = []
    while pos + 8 <= off1:
        _max_d, _q8, n_docs, pay_len = int.from_bytes(buf[pos : pos + 4], "little"), buf[pos + 4], buf[pos + 5], int.from_bytes(buf[pos + 6 : pos + 8], "little")
        p_cur = pos + 8
        p_end = p_cur + pay_len
        if n_docs == 0 or p_end > off1:
            break
        prev = -1
        for _ in range(n_docs):
            val = 0
            shift = 0
            while p_cur < p_end and shift < 63:
                b = buf[p_cur]
                p_cur += 1
                val |= (b & 0x7F) << shift
                if (b & 0x80) == 0:
                    break
                shift += 7
            delta = val >> 1
            if val & 1:
                if p_cur >= p_end:
                    break
                tf = buf[p_cur] or 1
                p_cur += 1
            else:
                tf = 1
            doc = prev + 1 + delta
            prev = doc
            dids.append(doc)
            tfs.append(tf)
        pos = p_end
    return dids, tfs


def _bm25_idf_exact_py(df: int, n_live: int) -> float:
    if n_live <= 0:
        return 0.0
    if df <= 0:
        v = math.log(1.0 + (float(n_live) - 0.5) / 1.5)
        return v if (v > 0.0 and math.isfinite(v)) else 0.0
    df_c = min(int(df), int(n_live))
    v = math.log((float(n_live) - float(df_c) + 0.5) / (float(df_c) + 0.5) + 1.0)
    return v if (v > 0.0 and math.isfinite(v)) else 0.0


def _numpy_kbm25_bmw_search(
    term_hashes_u64: np.ndarray,
    term_offsets_u64: np.ndarray,
    term_df_u32: np.ndarray,
    postings_u8: np.ndarray,
    dl_u16: np.ndarray,
    n_live: int,
    avgdl: float,
    q_hashes_u64: np.ndarray,
    q_weights_f32: np.ndarray,
    topk: int,
    active_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_q = int(q_hashes_u64.shape[0])
    n_terms = int(term_hashes_u64.shape[0])
    n_docs = int(dl_u16.shape[0])
    q_idfs = np.zeros(n_q, dtype=np.float32)
    if n_q == 0 or n_docs == 0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.int64), q_idfs
    if n_terms == 0 or topk <= 0:
        if n_live > 0:
            for i in range(n_q):
                w = float(q_weights_f32[i])
                if w > 0.0 and math.isfinite(w):
                    hv = int(q_hashes_u64[i])
                    pos = int(np.searchsorted(term_hashes_u64, np.uint64(hv))) if n_terms > 0 else 0
                    df_i = int(term_df_u32[pos]) if (n_terms > 0 and pos < n_terms and int(term_hashes_u64[pos]) == hv) else 0
                    q_idfs[i] = np.float32(_bm25_idf_exact_py(df_i, int(n_live)))
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.int64), q_idfs

    inv_avgdl = 1.0 / avgdl if avgdl > 1e-6 else 1.0
    mask_b = np.asarray(active_mask, dtype=bool).reshape(-1) if active_mask is not None else None
    acc: dict[int, float] = {}
    for i in range(n_q):
        w = float(q_weights_f32[i])
        if not (w > 0.0 and math.isfinite(w)):
            continue
        hv = int(q_hashes_u64[i])
        pos = int(np.searchsorted(term_hashes_u64, np.uint64(hv)))
        if pos >= n_terms or int(term_hashes_u64[pos]) != hv:
            q_idfs[i] = np.float32(_bm25_idf_exact_py(0, int(n_live)))
            continue
        df = int(term_df_u32[pos])
        idf = _bm25_idf_exact_py(df, int(n_live))
        q_idfs[i] = np.float32(idf)
        if df == 0 or not (idf > 0.0):
            continue
        off0 = int(term_offsets_u64[pos])
        off1 = int(term_offsets_u64[pos + 1])
        dids, tfs = _py_decode_kbm25_term(postings_u8, off0, off1)
        idf_w = idf * w * 2.2
        for d, tf in zip(dids, tfs):
            if d < 0 or d >= n_docs:
                continue
            dl = int(dl_u16[d])
            if dl == 0:
                continue
            if mask_b is not None and (d >= mask_b.shape[0] or not bool(mask_b[d])):
                continue
            norm_k = 1.2 * (0.25 + 0.75 * float(dl) * inv_avgdl)
            acc[d] = acc.get(d, 0.0) + idf_w * (float(tf) / (float(tf) + norm_k))

    if not acc:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.int64), q_idfs
    items = sorted(((float(np.float32(sc)), d) for d, sc in acc.items() if sc > 0.0), key=lambda x: (-x[0], x[1]))[: int(topk)]
    return (
        np.asarray([x[0] for x in items], dtype=np.float32),
        np.asarray([x[1] for x in items], dtype=np.int64),
        q_idfs,
    )


def kbm25_bmw_search(
    term_hashes_u64: np.ndarray,
    term_offsets_u64: np.ndarray,
    term_df_u32: np.ndarray,
    postings_u8: np.ndarray,
    dl_u16: np.ndarray,
    n_live: int,
    avgdl: float,
    q_hashes_u64: np.ndarray,
    q_weights_f32: np.ndarray,
    topk: int = 64,
    active_mask: np.ndarray | None = None,
    build_avgdl: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Block-Max WAND BM25 search returning `(scores_f32, doc_ids_i64, q_idfs_f32)`."""
    th = np.ascontiguousarray(term_hashes_u64, dtype=np.uint64).reshape(-1)
    to = np.ascontiguousarray(term_offsets_u64, dtype=np.uint64).reshape(-1)
    tdf = np.ascontiguousarray(term_df_u32, dtype=np.uint32).reshape(-1)
    post = np.ascontiguousarray(postings_u8, dtype=np.uint8).reshape(-1)
    dl = np.ascontiguousarray(dl_u16, dtype=np.uint16).reshape(-1)
    qh = np.ascontiguousarray(q_hashes_u64, dtype=np.uint64).reshape(-1)
    qw = np.ascontiguousarray(q_weights_f32, dtype=np.float32).reshape(-1)
    mask_u8 = np.ascontiguousarray(active_mask, dtype=bool).reshape(-1) if active_mask is not None else None
    if _fast_cpu is None:
        return _numpy_kbm25_bmw_search(
            th, to, tdf, post, dl, int(n_live), float(avgdl), qh, qw, int(topk), active_mask=mask_u8
        )
    s_b, i_b, idf_b = _fast_cpu.kbm25_bmw_search(
        th, to, tdf, int(th.shape[0]), post, dl, int(dl.shape[0]), int(n_live), float(avgdl),
        qh, qw, int(qh.shape[0]), int(topk), mask_u8, float(build_avgdl),
    )
    return (
        np.frombuffer(s_b, dtype=np.float32).copy(),
        np.frombuffer(i_b, dtype=np.int64).copy(),
        np.frombuffer(idf_b, dtype=np.float32).copy(),
    )


def _numpy_kbm25_score_candidates(
    term_hashes_u64: np.ndarray,
    term_offsets_u64: np.ndarray,
    term_df_u32: np.ndarray,
    postings_u8: np.ndarray,
    dl_u16: np.ndarray,
    n_live: int,
    avgdl: float,
    q_hashes_u64: np.ndarray,
    q_weights_f32: np.ndarray,
    cand_ids_i64: np.ndarray,
) -> np.ndarray:
    n_cand = int(cand_ids_i64.shape[0])
    n_q = int(q_hashes_u64.shape[0])
    n_terms = int(term_hashes_u64.shape[0])
    n_docs = int(dl_u16.shape[0])
    out = np.zeros(n_cand, dtype=np.float32)
    if n_cand == 0 or n_q == 0 or n_terms == 0 or n_docs == 0:
        return out
    pos_map: dict[int, list[int]] = {}
    for idx, d_raw in enumerate(cand_ids_i64.tolist()):
        d = int(d_raw)
        if 0 <= d < n_docs and int(dl_u16[d]) > 0:
            pos_map.setdefault(d, []).append(idx)
    if not pos_map:
        return out

    if int(n_live) <= 0:
        return out
    inv_avgdl = 1.0 / avgdl if avgdl > 1e-6 else 1.0
    for i in range(n_q):
        w = float(q_weights_f32[i])
        if not (w > 0.0 and math.isfinite(w)):
            continue
        hv = int(q_hashes_u64[i])
        pos = int(np.searchsorted(term_hashes_u64, np.uint64(hv)))
        if pos >= n_terms or int(term_hashes_u64[pos]) != hv:
            continue
        df = int(term_df_u32[pos])
        if df == 0:
            continue
        idf = _bm25_idf_exact_py(df, int(n_live))
        if not (idf > 0.0):
            continue
        dids, tfs = _py_decode_kbm25_term(postings_u8, int(term_offsets_u64[pos]), int(term_offsets_u64[pos + 1]))
        idf_w = idf * w * 2.2
        for d, tf in zip(dids, tfs):
            plist = pos_map.get(d)
            if plist is not None:
                norm_k = 1.2 * (0.25 + 0.75 * float(int(dl_u16[d])) * inv_avgdl)
                add = np.float32(idf_w * (float(tf) / (float(tf) + norm_k)))
                for p in plist:
                    out[p] += add
    return out


def kbm25_score_candidates(
    term_hashes_u64: np.ndarray,
    term_offsets_u64: np.ndarray,
    term_df_u32: np.ndarray,
    postings_u8: np.ndarray,
    dl_u16: np.ndarray,
    n_live: int,
    avgdl: float,
    q_hashes_u64: np.ndarray,
    q_weights_f32: np.ndarray,
    cand_ids_i64: np.ndarray,
) -> np.ndarray:
    """Exact O(1)-block-skip KeyedBM25 candidate scorer returning `scores_f32[n_cand]`."""
    th = np.ascontiguousarray(term_hashes_u64, dtype=np.uint64).reshape(-1)
    to = np.ascontiguousarray(term_offsets_u64, dtype=np.uint64).reshape(-1)
    tdf = np.ascontiguousarray(term_df_u32, dtype=np.uint32).reshape(-1)
    post = np.ascontiguousarray(postings_u8, dtype=np.uint8).reshape(-1)
    dl = np.ascontiguousarray(dl_u16, dtype=np.uint16).reshape(-1)
    qh = np.ascontiguousarray(q_hashes_u64, dtype=np.uint64).reshape(-1)
    qw = np.ascontiguousarray(q_weights_f32, dtype=np.float32).reshape(-1)
    cands = np.ascontiguousarray(cand_ids_i64, dtype=np.int64).reshape(-1)
    if _fast_cpu is None:
        return _numpy_kbm25_score_candidates(
            th, to, tdf, post, dl, int(n_live), float(avgdl), qh, qw, cands
        )
    out_b = _fast_cpu.kbm25_score_candidates(
        th, to, tdf, int(th.shape[0]), post, dl, int(dl.shape[0]), int(n_live), float(avgdl),
        qh, qw, int(qh.shape[0]), cands, int(cands.shape[0]),
    )
    return np.frombuffer(out_b, dtype=np.float32).copy()


def dual_plane_search_cpu(
    q_raw_f32: np.ndarray,
    Q_f32: np.ndarray,
    centroids_raw_f32: np.ndarray,
    centroids_rot_f32: np.ndarray,
    nprobe: int,
    fs_blocks_u8: np.ndarray,
    cluster_blk_starts_i64: np.ndarray,
    cluster_doc_starts_i64: np.ndarray,
    cluster_doc_ends_i64: np.ndarray,
    ivf_ids_i32: np.ndarray,
    ivf_beta_f16: np.ndarray,
    ivf_f1b_f16: np.ndarray,
    packed_sign_u8: np.ndarray,
    packed_ex3_u8: np.ndarray | None,
    doc_beta_f16: np.ndarray,
    doc_fres_f16: np.ndarray,
    doc_clusters_u16: np.ndarray,
    *,
    delta_sign_u8: np.ndarray | None = None,
    delta_f1b_f16: np.ndarray | None = None,
    delta_ids_i32: np.ndarray | None = None,
    term_hashes_u64: np.ndarray | None = None,
    term_offsets_u64: np.ndarray | None = None,
    term_df_u32: np.ndarray | None = None,
    postings_u8: np.ndarray | None = None,
    dl_u16: np.ndarray | None = None,
    n_live: int = 0,
    avgdl: float = 1.0,
    build_avgdl: float = 1.0,
    q_hashes_u64: np.ndarray | None = None,
    q_weights_f32: np.ndarray | None = None,
    k_vec_cand: int = 160,
    k_lex_cand: int = 64,
    active_mask: np.ndarray | None = None,
    erased_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fused 1-wakeup C99 dual-plane search: `(union_ids_i64, sem_scores_f32, bm25_scores_f32, q_idfs_f32)`."""
    q_raw = np.ascontiguousarray(q_raw_f32, dtype=np.float32).reshape(-1)
    Q = np.ascontiguousarray(Q_f32, dtype=np.float32)
    c_raw = np.ascontiguousarray(centroids_raw_f32, dtype=np.float32)
    c_rot = np.ascontiguousarray(centroids_rot_f32, dtype=np.float32)
    dim = int(q_raw.shape[0])
    nlist = int(c_raw.shape[0]) if c_raw.ndim == 2 else 0
    fs = np.ascontiguousarray(fs_blocks_u8, dtype=np.uint8).reshape(-1)
    cbs = np.ascontiguousarray(cluster_blk_starts_i64, dtype=np.int64).reshape(-1)
    cds = np.ascontiguousarray(cluster_doc_starts_i64, dtype=np.int64).reshape(-1)
    cde = np.ascontiguousarray(cluster_doc_ends_i64, dtype=np.int64).reshape(-1)
    iids = np.ascontiguousarray(ivf_ids_i32, dtype=np.int32).reshape(-1)
    ibeta = np.ascontiguousarray(ivf_beta_f16, dtype=np.float16).reshape(-1)
    if1b = np.ascontiguousarray(ivf_f1b_f16, dtype=np.float16).reshape(-1)
    ps = np.ascontiguousarray(packed_sign_u8, dtype=np.uint8)
    ex3 = np.ascontiguousarray(packed_ex3_u8, dtype=np.uint8) if packed_ex3_u8 is not None else None
    dbeta = np.ascontiguousarray(doc_beta_f16, dtype=np.float16).reshape(-1)
    dfres = np.ascontiguousarray(doc_fres_f16, dtype=np.float16).reshape(-1)
    dclus = np.ascontiguousarray(doc_clusters_u16, dtype=np.uint16).reshape(-1)
    n_docs = int(ps.shape[0])

    n_delta = int(delta_ids_i32.shape[0]) if (delta_ids_i32 is not None and delta_sign_u8 is not None) else 0
    dls = np.ascontiguousarray(delta_sign_u8, dtype=np.uint8) if n_delta > 0 else None
    dlf = np.ascontiguousarray(delta_f1b_f16, dtype=np.float16).reshape(-1) if (n_delta > 0 and delta_f1b_f16 is not None) else None
    dli = np.ascontiguousarray(delta_ids_i32, dtype=np.int32).reshape(-1) if n_delta > 0 else None

    use_bm25 = (
        term_hashes_u64 is not None
        and term_offsets_u64 is not None
        and term_df_u32 is not None
        and postings_u8 is not None
        and dl_u16 is not None
        and q_hashes_u64 is not None
        and q_weights_f32 is not None
        and int(q_hashes_u64.size) > 0
    )
    th = np.ascontiguousarray(term_hashes_u64, dtype=np.uint64).reshape(-1) if use_bm25 else None
    to = np.ascontiguousarray(term_offsets_u64, dtype=np.uint64).reshape(-1) if use_bm25 else None
    tdf = np.ascontiguousarray(term_df_u32, dtype=np.uint32).reshape(-1) if use_bm25 else None
    post = np.ascontiguousarray(postings_u8, dtype=np.uint8).reshape(-1) if use_bm25 else None
    dl = np.ascontiguousarray(dl_u16, dtype=np.uint16).reshape(-1) if use_bm25 else None
    qh = np.ascontiguousarray(q_hashes_u64, dtype=np.uint64).reshape(-1) if use_bm25 else None
    qw = np.ascontiguousarray(q_weights_f32, dtype=np.float32).reshape(-1) if use_bm25 else None
    n_terms = int(th.shape[0]) if th is not None else 0
    n_q = int(qh.shape[0]) if qh is not None else 0
    am = np.ascontiguousarray(active_mask, dtype=bool).reshape(-1) if active_mask is not None else None
    em = np.ascontiguousarray(erased_mask, dtype=bool).reshape(-1) if erased_mask is not None else None

    if _fast_cpu is None:
        zq = _numpy_matvec_f32(Q, q_raw)
        q_dot_c = _numpy_matvec_f32(c_raw, q_raw) if nlist > 0 else np.empty(0, dtype=np.float32)
        live_c = (
            np.isfinite(c_raw).all(axis=1)
            & np.isfinite(c_rot).all(axis=1)
            & (np.linalg.norm(np.where(np.isfinite(c_raw), c_raw, 0.0), axis=1) > 1e-6)
            if nlist > 0
            else np.empty(0, dtype=bool)
        )
        non_empty = np.flatnonzero((cde > cds) & live_c)
        if non_empty.size > 0 and nprobe > 0:
            dots_ne = q_dot_c[non_empty]
            ord_ne = np.lexsort((non_empty, -dots_ne))[: min(int(nprobe), int(non_empty.size))]
            sel = non_empty[ord_ne]
            _, vec_ids = _numpy_fastscan_ivf_residual_topk(
                fs, cbs[sel], cds[sel], cde[sel], sel.astype(np.int32), q_dot_c[sel],
                iids, ibeta, if1b, c_rot, zq, int(k_vec_cand),
                delta_sign_u8=dls, delta_f1b_f16=dlf, delta_ids_i32=dli, active_mask=am,
            )
        elif n_delta > 0 and k_vec_cand > 0:
            _, vec_ids = _numpy_fastscan_ivf_residual_topk(
                fs, np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32),
                iids, ibeta, if1b, c_rot, zq, int(k_vec_cand),
                delta_sign_u8=dls, delta_f1b_f16=dlf, delta_ids_i32=dli, active_mask=am,
            )
        else:
            vec_ids = np.empty(0, dtype=np.int64)

        if use_bm25 and k_lex_cand > 0:
            assert th is not None and to is not None and tdf is not None and post is not None and dl is not None and qh is not None and qw is not None
            _, lex_ids, q_idfs = _numpy_kbm25_bmw_search(
                th, to, tdf, post, dl, int(n_live), float(avgdl), qh, qw, int(k_lex_cand), active_mask=am
            )
        else:
            lex_ids = np.empty(0, dtype=np.int64)
            q_idfs = np.zeros(n_q, dtype=np.float32)
            if use_bm25 and th is not None and tdf is not None and qh is not None and qw is not None:
                for i in range(n_q):
                    w = float(qw[i])
                    if not (w > 0.0 and math.isfinite(w)):
                        continue
                    hv = int(qh[i])
                    pos = int(np.searchsorted(th, np.uint64(hv)))
                    df_i = int(tdf[pos]) if (pos < n_terms and int(th[pos]) == hv) else 0
                    q_idfs[i] = np.float32(_bm25_idf_exact_py(df_i, int(n_live)))

        union_ids = np.unique(np.concatenate([vec_ids, lex_ids])).astype(np.int64) if (vec_ids.size + lex_ids.size) > 0 else np.empty(0, dtype=np.int64)
        if union_ids.size == 0:
            return union_ids, np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32), q_idfs
        sem_sc = _numpy_exrabitq_score_candidates(
            ps, ex3, dbeta, dfres, dclus, c_rot, zq, union_ids, erased_mask=em
        )
        if use_bm25:
            assert th is not None and to is not None and tdf is not None and post is not None and dl is not None and qh is not None and qw is not None
            bm25_sc = _numpy_kbm25_score_candidates(
                th, to, tdf, post, dl, int(n_live), float(avgdl), qh, qw, union_ids
            )
        else:
            bm25_sc = np.zeros(union_ids.shape[0], dtype=np.float32)
        return union_ids, sem_sc, bm25_sc, q_idfs

    u_b, s_b, b_b, idf_b = _fast_cpu.dual_plane_search_cpu(
        q_raw, Q, c_raw, c_rot, nlist, int(nprobe), dim,
        fs, cbs, cds, cde, iids, ibeta, if1b,
        ps, ex3, dbeta, dfres, dclus, n_docs,
        dls, dlf, dli, n_delta,
        th, to, tdf, n_terms, post, dl, int(n_live), float(avgdl), float(build_avgdl),
        qh, qw, n_q, int(k_vec_cand), int(k_lex_cand), am, em,
    )
    return (
        np.frombuffer(u_b, dtype=np.int64).copy(),
        np.frombuffer(s_b, dtype=np.float32).copy(),
        np.frombuffer(b_b, dtype=np.float32).copy(),
        np.frombuffer(idf_b, dtype=np.float32).copy(),
    )


def kbm25_build_batch(
    texts: Sequence[object],
    key_salt: bytes | bytearray | memoryview,
    k1: float = 1.2,
    b: float = 0.75,
    max_doc_tokens: int = 4096,
    fold_u16: np.ndarray | None = None,
    flags_u8: np.ndarray | None = None,
    fallback_fn: object | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Multi-threaded C99 KeyedBM25 batch build returning compacted 128-doc BMW arrays."""
    if _fast_cpu is None:
        raise RuntimeError("Native C99 extension _fast_cpu is not available.")
    fold_c = np.ascontiguousarray(fold_u16, dtype=np.uint16).reshape(-1) if fold_u16 is not None else None
    flags_c = np.ascontiguousarray(flags_u8, dtype=np.uint8).reshape(-1) if flags_u8 is not None else None
    th_b, to_b, df_b, po_b, dl_b, total_dl = _fast_cpu.kbm25_build_batch(
        texts,
        bytes(key_salt),
        float(k1),
        float(b),
        int(max_doc_tokens),
        fold_c,
        flags_c,
        fallback_fn,
    )
    return (
        np.frombuffer(th_b, dtype=np.uint64).copy(),
        np.frombuffer(to_b, dtype=np.uint64).copy(),
        np.frombuffer(df_b, dtype=np.uint32).copy(),
        np.frombuffer(po_b, dtype=np.uint8).copy(),
        np.frombuffer(dl_b, dtype=np.uint16).copy(),
        int(total_dl),
    )


def kbm25_tokenize_batch(
    texts: Sequence[object],
    key_salt: bytes | bytearray | memoryview,
    max_doc_tokens: int = 4096,
    start_rid: int = 0,
    fold_u16: np.ndarray | None = None,
    flags_u8: np.ndarray | None = None,
    fallback_fn: object | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Multi-threaded C99 KeyedBM25 incremental batch tokenizer and BLAKE2b-64 hasher."""
    if _fast_cpu is None:
        raise RuntimeError("Native C99 extension _fast_cpu is not available.")
    fold_c = np.ascontiguousarray(fold_u16, dtype=np.uint16).reshape(-1) if fold_u16 is not None else None
    flags_c = np.ascontiguousarray(flags_u8, dtype=np.uint8).reshape(-1) if flags_u8 is not None else None
    ph_b, pd_b, pt_b, dl_b, added_dl = _fast_cpu.kbm25_tokenize_batch(
        texts,
        bytes(key_salt),
        int(max_doc_tokens),
        int(start_rid),
        fold_c,
        flags_c,
        fallback_fn,
    )
    return (
        np.frombuffer(ph_b, dtype=np.uint64).copy(),
        np.frombuffer(pd_b, dtype=np.uint32).copy(),
        np.frombuffer(pt_b, dtype=np.uint8).copy(),
        np.frombuffer(dl_b, dtype=np.uint16).copy(),
        int(added_dl),
    )


def kbm25_compact_merge(
    term_hashes_u64: np.ndarray,
    term_offsets_u64: np.ndarray,
    term_df_u32: np.ndarray,
    postings_u8: np.ndarray,
    n_terms: int,
    dl_u16: np.ndarray,
    n_docs: int,
    k1: float,
    b: float,
    avgdl: float,
    superseded_mask: np.ndarray | None = None,
    erased_mask: np.ndarray | None = None,
    delta_hashes_u64: np.ndarray | None = None,
    delta_doc_ids_u32: np.ndarray | None = None,
    delta_tfs_u8: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Multi-threaded C99 streaming 2-way BMW compaction merge."""
    if _fast_cpu is None:
        raise RuntimeError("Native C99 extension _fast_cpu is not available.")
    th = np.ascontiguousarray(term_hashes_u64, dtype=np.uint64).reshape(-1)
    to = np.ascontiguousarray(term_offsets_u64, dtype=np.uint64).reshape(-1)
    tdf = np.ascontiguousarray(term_df_u32, dtype=np.uint32).reshape(-1)
    po = np.ascontiguousarray(postings_u8, dtype=np.uint8).reshape(-1)
    dl = np.ascontiguousarray(dl_u16, dtype=np.uint16).reshape(-1)
    sup = np.ascontiguousarray(superseded_mask, dtype=np.uint8).reshape(-1) if superseded_mask is not None else None
    er = np.ascontiguousarray(erased_mask, dtype=np.uint8).reshape(-1) if erased_mask is not None else None
    dh = np.ascontiguousarray(delta_hashes_u64, dtype=np.uint64).reshape(-1) if delta_hashes_u64 is not None else None
    dd = np.ascontiguousarray(delta_doc_ids_u32, dtype=np.uint32).reshape(-1) if delta_doc_ids_u32 is not None else None
    dt = np.ascontiguousarray(delta_tfs_u8, dtype=np.uint8).reshape(-1) if delta_tfs_u8 is not None else None
    nth_b, nto_b, ndf_b, npo_b = _fast_cpu.kbm25_compact_merge(
        th, to, tdf, po, int(n_terms), dl, int(n_docs), float(k1), float(b), float(avgdl),
        sup, er, dh, dd, dt,
    )
    return (
        np.frombuffer(nth_b, dtype=np.uint64).copy(),
        np.frombuffer(nto_b, dtype=np.uint64).copy(),
        np.frombuffer(ndf_b, dtype=np.uint32).copy(),
        np.frombuffer(npo_b, dtype=np.uint8).copy(),
    )


def lexbloom_encode_batch(
    texts: Iterable[object],
    salt: bytes | bytearray | memoryview,
    n_bits: int = 1024,
    max_tokens: int = 96,
    fold_u16: np.ndarray | None = None,
    flags_u8: np.ndarray | None = None,
    fallback_fn: object | None = None,
) -> np.ndarray:
    """Multi-threaded C99 LexBloom tokenizer and keyed BLAKE2b-128 bit-filter encoder."""
    if _fast_cpu is None:
        raise RuntimeError("Native C99 extension _fast_cpu is not available.")
    fold_c = np.ascontiguousarray(fold_u16, dtype=np.uint16).reshape(-1) if fold_u16 is not None else None
    flags_c = np.ascontiguousarray(flags_u8, dtype=np.uint8).reshape(-1) if flags_u8 is not None else None
    raw = _fast_cpu.lexbloom_encode_batch(
        texts,
        bytes(salt),
        int(n_bits),
        int(max_tokens),
        fold_c,
        flags_c,
        fallback_fn,
    )
    n_bytes = int(n_bits) // 8
    n_docs = len(raw) // n_bytes
    return np.frombuffer(raw, dtype=np.uint8).copy().reshape(n_docs, n_bytes)


def _numpy_normalize_rows_f32(
    x_f32: np.ndarray, want_sum: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_c = np.ascontiguousarray(x_f32, dtype=np.float32)
    if x_c.ndim != 2:
        raise ValueError(f"normalize_rows_f32 expects a 2D array, got shape {x_c.shape}")
    n_rows, dim = int(x_c.shape[0]), int(x_c.shape[1])
    if want_sum not in (0, 1, 2):
        raise ValueError(f"want_sum must be in {{0, 1, 2}}, got {want_sum}")
    if n_rows == 0:
        u_out = np.empty((0, dim), dtype=np.float32)
        z_out = np.empty(0, dtype=bool)
        s_out = np.zeros(dim, dtype=np.float64) if want_sum != 0 else np.empty(0, dtype=np.float64)
        return u_out, z_out, s_out
    finite_row = np.isfinite(x_c).all(axis=-1)
    x_clean = np.where(finite_row[:, None], x_c, np.float32(0.0)) if not bool(finite_row.all()) else x_c
    norms = np.linalg.norm(x_clean, axis=-1, keepdims=True)
    is_zero = (~finite_row) | (~np.isfinite(norms[:, 0])) | (norms[:, 0] < 1e-6)
    safe_norms = np.where(is_zero[:, None], np.float32(1.0), norms)
    u = (x_clean / safe_norms).astype(np.float32, copy=True)
    if bool(is_zero.any()):
        u[is_zero] = np.float32(0.0)
    if want_sum == 0:
        return u, is_zero.astype(bool, copy=True), np.empty(0, dtype=np.float64)
    s_f64 = u[~is_zero].astype(np.float64).sum(axis=0) if bool((~is_zero).any()) else np.zeros(dim, dtype=np.float64)
    if want_sum == 2:
        return np.empty((0, dim), dtype=np.float32), is_zero.astype(bool, copy=True), np.ascontiguousarray(s_f64, dtype=np.float64)
    return u, is_zero.astype(bool, copy=True), np.ascontiguousarray(s_f64, dtype=np.float64)


def normalize_rows_f32(
    x_f32: np.ndarray, want_sum: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Single-pass MT SIMD L2 normalization, finite/zero detection, and optional float64 unit sum."""
    x_c = np.ascontiguousarray(x_f32, dtype=np.float32)
    if x_c.ndim != 2:
        raise ValueError(f"normalize_rows_f32 expects a 2D array, got shape {x_c.shape}")
    ws = int(want_sum)
    if ws not in (0, 1, 2):
        raise ValueError(f"want_sum must be in {{0, 1, 2}}, got {ws}")
    if _fast_cpu is None:
        return _numpy_normalize_rows_f32(x_c, want_sum=ws)
    n_rows, dim = int(x_c.shape[0]), int(x_c.shape[1])
    u_b, z_b, s_b = _fast_cpu.normalize_rows_f32(x_c, n_rows, dim, ws)
    u_arr = (
        np.empty((0, dim), dtype=np.float32)
        if ws == 2
        else np.frombuffer(u_b, dtype=np.float32).copy().reshape(n_rows, dim)
    )
    z_arr = np.frombuffer(z_b, dtype=np.uint8).astype(bool, copy=True)
    s_arr = (
        np.empty(0, dtype=np.float64)
        if ws == 0
        else np.frombuffer(s_b, dtype=np.float64).copy()
    )
    return u_arr, z_arr, s_arr


def _numpy_exrabitq_residual_quantize_batch(
    z_f32: np.ndarray,
    centroids_f32: np.ndarray | None = None,
    doc_clusters_u16: np.ndarray | None = None,
    *,
    key_bits: int = 4,
    search_mode: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    z_c = np.ascontiguousarray(z_f32, dtype=np.float32)
    if z_c.ndim != 2:
        raise ValueError(f"z_f32 must be 2D, got shape {z_c.shape}")
    n_rows, dim = int(z_c.shape[0]), int(z_c.shape[1])
    if (dim % 8) != 0:
        raise ValueError(f"dim must be a multiple of 8, got {dim}")
    kb = int(key_bits)
    if kb not in (1, 4):
        raise ValueError(f"key_bits must be 1 or 4, got {kb}")
    sm = int(search_mode)
    if sm not in (0, 1):
        raise ValueError(f"search_mode must be 0 or 1, got {sm}")
    c_c: np.ndarray | None = None
    nlist = 0
    if centroids_f32 is not None:
        c_c = np.ascontiguousarray(centroids_f32, dtype=np.float32)
        if c_c.ndim != 2 or int(c_c.shape[1]) != dim:
            raise ValueError(f"centroids_f32 must be 2D with width dim={dim}, got shape {c_c.shape}")
        nlist = int(c_c.shape[0])
        if nlist < 0 or nlist > 65534:
            raise ValueError(f"nlist must be in [0, 65534], got {nlist}")
    dc_c: np.ndarray | None = None
    if doc_clusters_u16 is not None:
        dc_c = np.ascontiguousarray(doc_clusters_u16, dtype=np.uint16).reshape(-1)
        if int(dc_c.shape[0]) != n_rows:
            raise ValueError(f"doc_clusters_u16 length {dc_c.shape[0]} != n_rows {n_rows}")

    rb = dim // 8
    if n_rows == 0:
        return (
            np.empty((0, rb), dtype=np.uint8),
            np.empty((0, 3 * rb if kb == 4 else 0), dtype=np.uint8),
            np.empty(0, dtype=np.float16),
            np.empty(0, dtype=np.float16),
            np.empty(0, dtype=np.float16),
        )
    finite_z = np.isfinite(z_c).all(axis=-1)
    z_clean = np.where(finite_z[:, None], z_c, np.float32(0.0)) if not bool(finite_z.all()) else z_c
    z_norm = np.linalg.norm(z_clean, axis=-1)
    bad = (~finite_z) | (~np.isfinite(z_norm)) | (z_norm < 1e-6)
    if bool(bad.any()):
        z_clean = z_clean.copy()
        z_clean[bad] = np.float32(0.0)

    beta = np.zeros(n_rows, dtype=np.float32)
    r = z_clean.copy()
    if c_c is not None and dc_c is not None and nlist > 0:
        valid = (~bad) & (dc_c < nlist)
        if bool(valid.any()):
            c_rows = c_c[dc_c[valid]]
            b_v = np.sum(z_clean[valid] * c_rows, axis=-1, dtype=np.float32)
            bad_b = ~np.isfinite(b_v)
            b_v_safe = np.where(bad_b, np.float32(0.0), b_v)
            r_v = z_clean[valid] - b_v_safe[:, None] * c_rows
            bad_r = bad_b | (~np.isfinite(r_v).all(axis=-1))
            if bool(bad_r.any()):
                r_v = np.where(bad_r[:, None], np.float32(0.0), r_v)
            beta[valid] = b_v_safe
            r[valid] = r_v
    ps, ex3, f1, f4 = _numpy_exrabitq4_quantize_batch(r, key_bits=kb)
    ex3_out = ex3 if kb == 4 else np.empty((n_rows, 0), dtype=np.uint8)
    f4_out = f4 if kb == 4 else np.empty(0, dtype=np.float16)
    return ps, ex3_out, np.clip(beta, -65504.0, 65504.0).astype(np.float16), f1, f4_out


def exrabitq_residual_quantize_batch(
    z_f32: np.ndarray,
    centroids_f32: np.ndarray | None = None,
    doc_clusters_u16: np.ndarray | None = None,
    *,
    key_bits: int = 4,
    search_mode: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fused MT SIMD residual subtraction, sign packing, and 4-way SIMD ExRaBitQ quantizer."""
    z_c = np.ascontiguousarray(z_f32, dtype=np.float32)
    if z_c.ndim != 2:
        raise ValueError(f"z_f32 must be 2D, got shape {z_c.shape}")
    n_rows, dim = int(z_c.shape[0]), int(z_c.shape[1])
    if (dim % 8) != 0:
        raise ValueError(f"dim must be a multiple of 8, got {dim}")
    kb = int(key_bits)
    if kb not in (1, 4):
        raise ValueError(f"key_bits must be 1 or 4, got {kb}")
    sm = int(search_mode)
    if sm not in (0, 1):
        raise ValueError(f"search_mode must be 0 or 1, got {sm}")
    c_c: np.ndarray | None = None
    nlist = 0
    if centroids_f32 is not None:
        c_c = np.ascontiguousarray(centroids_f32, dtype=np.float32)
        if c_c.ndim != 2 or int(c_c.shape[1]) != dim:
            raise ValueError(f"centroids_f32 must be 2D with width dim={dim}, got shape {c_c.shape}")
        nlist = int(c_c.shape[0])
        if nlist < 0 or nlist > 65534:
            raise ValueError(f"nlist must be in [0, 65534], got {nlist}")
    dc_c: np.ndarray | None = None
    if doc_clusters_u16 is not None:
        dc_c = np.ascontiguousarray(doc_clusters_u16, dtype=np.uint16).reshape(-1)
        if int(dc_c.shape[0]) != n_rows:
            raise ValueError(f"doc_clusters_u16 length {dc_c.shape[0]} != n_rows {n_rows}")

    if _fast_cpu is None:
        return _numpy_exrabitq_residual_quantize_batch(
            z_c, c_c, dc_c, key_bits=kb, search_mode=sm
        )
    s_b, e_b, b_b, f1_b, f4_b = _fast_cpu.exrabitq_residual_quantize_batch(
        z_c, c_c, dc_c, n_rows, dim, nlist, kb, sm
    )
    rb = dim // 8
    ps = np.frombuffer(s_b, dtype=np.uint8).copy().reshape(n_rows, rb)
    ex3 = (
        np.frombuffer(e_b, dtype=np.uint8).copy().reshape(n_rows, 3 * rb)
        if kb == 4
        else np.empty((n_rows, 0), dtype=np.uint8)
    )
    beta = np.frombuffer(b_b, dtype=np.float16).copy()
    f1 = np.frombuffer(f1_b, dtype=np.float16).copy()
    f4 = np.frombuffer(f4_b, dtype=np.float16).copy() if kb == 4 else np.empty(0, dtype=np.float16)
    return ps, ex3, beta, f1, f4


def _numpy_argmax_rows_f32(
    sims_f32: np.ndarray, dead_mask: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    s_c = np.ascontiguousarray(sims_f32, dtype=np.float32)
    if s_c.ndim != 2:
        raise ValueError(f"argmax_rows_f32 expects a 2D array, got shape {s_c.shape}")
    n_rows, n_cols = int(s_c.shape[0]), int(s_c.shape[1])
    if n_cols < 0 or n_cols > 65534:
        raise ValueError(f"n_cols must be in [0, 65534], got {n_cols}")
    if n_rows > 0 and n_cols == 0:
        raise ValueError("n_cols must be positive when n_rows > 0")
    dm: np.ndarray | None = None
    if dead_mask is not None:
        dm = np.asarray(dead_mask, dtype=bool).reshape(-1)
        if int(dm.shape[0]) != n_cols:
            raise ValueError(f"dead_mask length {dm.shape[0]} != n_cols {n_cols}")
    if n_rows == 0:
        return np.empty(0, dtype=np.uint16), np.empty(0, dtype=np.float32)
    if dm is not None:
        live_cols = np.flatnonzero(~dm)
        if live_cols.size == 0:
            return np.full(n_rows, 65535, dtype=np.uint16), np.full(n_rows, -np.inf, dtype=np.float32)
        default_col = int(live_cols[0])
        work = np.where(np.isnan(s_c) | dm[None, :], np.float32(-np.inf), s_c)
    else:
        default_col = 0
        work = np.where(np.isnan(s_c), np.float32(-np.inf), s_c)
    best_idx = np.argmax(work, axis=1).astype(np.uint16)
    best_val = work[np.arange(n_rows), best_idx].astype(np.float32, copy=True)
    all_ninf = np.isneginf(best_val)
    if bool(all_ninf.any()):
        best_idx[all_ninf] = np.uint16(default_col)
    return best_idx, best_val


def argmax_rows_f32(
    sims_f32: np.ndarray, dead_mask: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Multi-threaded SIMD float32 row argmax with optional inline dead-cluster mask."""
    s_c = np.ascontiguousarray(sims_f32, dtype=np.float32)
    if s_c.ndim != 2:
        raise ValueError(f"argmax_rows_f32 expects a 2D array, got shape {s_c.shape}")
    n_rows, n_cols = int(s_c.shape[0]), int(s_c.shape[1])
    if n_cols < 0 or n_cols > 65534:
        raise ValueError(f"n_cols must be in [0, 65534], got {n_cols}")
    if n_rows > 0 and n_cols == 0:
        raise ValueError("n_cols must be positive when n_rows > 0")
    d_c: np.ndarray | None = None
    if dead_mask is not None:
        d_c = np.ascontiguousarray(np.asarray(dead_mask, dtype=bool), dtype=np.uint8).reshape(-1)
        if int(d_c.shape[0]) != n_cols:
            raise ValueError(f"dead_mask length {d_c.shape[0]} != n_cols {n_cols}")
    if _fast_cpu is None:
        return _numpy_argmax_rows_f32(s_c, dead_mask=d_c)
    a_b, bs_b = _fast_cpu.argmax_rows_f32(s_c, n_rows, n_cols, d_c)
    return (
        np.frombuffer(a_b, dtype=np.uint16).copy(),
        np.frombuffer(bs_b, dtype=np.float32).copy(),
    )


def _numpy_kmeans_argmax_scatter(
    sims_f32: np.ndarray,
    x_f32: np.ndarray,
    sums_f32: np.ndarray,
    counts_i64: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    s_c = np.ascontiguousarray(sims_f32, dtype=np.float32)
    x_c = np.ascontiguousarray(x_f32, dtype=np.float32)
    if s_c.ndim != 2 or x_c.ndim != 2 or s_c.shape[0] != x_c.shape[0]:
        raise ValueError(f"Incompatible shapes sims={s_c.shape}, x={x_c.shape}")
    n_rows, n_cols = int(s_c.shape[0]), int(s_c.shape[1])
    if n_cols < 0 or n_cols > 65534:
        raise ValueError(f"n_cols must be in [0, 65534], got {n_cols}")
    if n_rows > 0 and n_cols == 0:
        raise ValueError("n_cols must be positive when n_rows > 0")
    assign, best_sim = _numpy_argmax_rows_f32(s_c, dead_mask=None)
    if n_rows > 0:
        a_i64 = assign.astype(np.int64)
        np.add.at(sums_f32, a_i64, x_c)
        counts_i64 += np.bincount(a_i64, minlength=n_cols).astype(np.int64)
    return assign, best_sim


def kmeans_argmax_scatter(
    sims_f32: np.ndarray,
    x_f32: np.ndarray,
    sums_f32: np.ndarray,
    counts_i64: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """MT SIMD argmax + O(N) counting sort + deterministic in-place cluster scatter-add."""
    s_c = np.ascontiguousarray(sims_f32, dtype=np.float32)
    x_c = np.ascontiguousarray(x_f32, dtype=np.float32)
    if s_c.ndim != 2 or x_c.ndim != 2 or s_c.shape[0] != x_c.shape[0]:
        raise ValueError(f"Incompatible shapes sims={s_c.shape}, x={x_c.shape}")
    n_rows, n_cols = int(s_c.shape[0]), int(s_c.shape[1])
    if n_cols < 0 or n_cols > 65534:
        raise ValueError(f"n_cols must be in [0, 65534], got {n_cols}")
    if n_rows > 0 and n_cols == 0:
        raise ValueError("n_cols must be positive when n_rows > 0")
    dim = int(x_c.shape[1])
    if (
        not isinstance(sums_f32, np.ndarray)
        or sums_f32.dtype != np.float32
        or sums_f32.shape != (n_cols, dim)
        or not sums_f32.flags.c_contiguous
        or not sums_f32.flags.writeable
    ):
        raise ValueError("sums_f32 must be a writable C-contiguous float32 array of shape (n_cols, dim)")
    if (
        not isinstance(counts_i64, np.ndarray)
        or counts_i64.dtype != np.int64
        or counts_i64.shape != (n_cols,)
        or not counts_i64.flags.c_contiguous
        or not counts_i64.flags.writeable
    ):
        raise ValueError("counts_i64 must be a writable C-contiguous int64 array of shape (n_cols,)")
    if _fast_cpu is None:
        return _numpy_kmeans_argmax_scatter(s_c, x_c, sums_f32, counts_i64)
    a_b, bs_b = _fast_cpu.kmeans_argmax_scatter(s_c, x_c, sums_f32, counts_i64, n_rows, n_cols, dim)
    return (
        np.frombuffer(a_b, dtype=np.uint16).copy(),
        np.frombuffer(bs_b, dtype=np.float32).copy(),
    )


def _numpy_fastscan_build_ivf_csr(
    sign_plane_u8: np.ndarray,
    beta_f16: np.ndarray,
    f1b_f16: np.ndarray,
    doc_clusters_u16: np.ndarray,
    nlist: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    sp = np.ascontiguousarray(sign_plane_u8, dtype=np.uint8)
    if sp.ndim != 2:
        raise ValueError(f"sign_plane_u8 must be 2D, got shape {sp.shape}")
    b16 = np.ascontiguousarray(beta_f16, dtype=np.float16).reshape(-1)
    f16 = np.ascontiguousarray(f1b_f16, dtype=np.float16).reshape(-1)
    dc = np.ascontiguousarray(doc_clusters_u16, dtype=np.uint16).reshape(-1)
    n_docs, row_bytes = int(sp.shape[0]), int(sp.shape[1])
    k = int(nlist)
    if k < 0 or k > 65534:
        raise ValueError(f"nlist must be in [0, 65534], got {k}")
    if int(b16.shape[0]) != n_docs or int(f16.shape[0]) != n_docs or int(dc.shape[0]) != n_docs:
        raise ValueError(
            f"beta_f16 ({b16.shape[0]}), f1b_f16 ({f16.shape[0]}), and doc_clusters_u16 ({dc.shape[0]}) "
            f"lengths must equal n_docs ({n_docs})"
        )
    assigned = np.flatnonzero(dc < k).astype(np.int32)
    if assigned.size > 0:
        order = np.argsort(dc[assigned], kind="stable")
        doc_ids = np.ascontiguousarray(assigned[order], dtype=np.int32)
        counts = np.bincount(dc[doc_ids], minlength=k).astype(np.int64)
    else:
        doc_ids = np.empty(0, dtype=np.int32)
        counts = np.zeros(k, dtype=np.int64)
    offsets = np.zeros(k + 1, dtype=np.int64)
    if k > 0:
        np.cumsum(counts, out=offsets[1:])
    blk_counts = (counts + 31) // 32
    blk_starts = np.zeros(k, dtype=np.int64)
    if k > 1:
        np.cumsum(blk_counts[:-1], out=blk_starts[1:])
    d2p = np.full(n_docs, -1, dtype=np.int32)
    if doc_ids.size > 0:
        d2p[doc_ids] = np.arange(doc_ids.size, dtype=np.int32)
    ivf_beta = np.ascontiguousarray(b16[doc_ids], dtype=np.float16) if doc_ids.size > 0 else np.empty(0, dtype=np.float16)
    ivf_f1b = np.ascontiguousarray(f16[doc_ids], dtype=np.float16) if doc_ids.size > 0 else np.empty(0, dtype=np.float16)
    blk_stride = row_bytes * 32
    total_blks = int(blk_counts.sum())
    fs_all = np.empty(total_blks * blk_stride, dtype=np.uint8)
    if doc_ids.size > 0:
        sp_sorted = sp[doc_ids]
        for cid in range(k):
            r0, r1 = int(offsets[cid]), int(offsets[cid + 1])
            if r0 < r1:
                packed = _numpy_fastscan_pack_blocks(sp_sorted[r0:r1])
                b0 = int(blk_starts[cid]) * blk_stride
                fs_all[b0 : b0 + packed.size] = packed
    return offsets, blk_starts, doc_ids, ivf_beta, ivf_f1b, d2p, fs_all


def fastscan_build_ivf_csr(
    sign_plane_u8: np.ndarray,
    beta_f16: np.ndarray,
    f1b_f16: np.ndarray,
    doc_clusters_u16: np.ndarray,
    nlist: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """O(N) stable counting sort and balanced MT 32-vector FastScan IVF CSR builder."""
    sp = np.ascontiguousarray(sign_plane_u8, dtype=np.uint8)
    if sp.ndim != 2:
        raise ValueError(f"sign_plane_u8 must be 2D, got shape {sp.shape}")
    n_docs, row_bytes = int(sp.shape[0]), int(sp.shape[1])
    b16 = np.ascontiguousarray(beta_f16, dtype=np.float16).reshape(-1)
    f16 = np.ascontiguousarray(f1b_f16, dtype=np.float16).reshape(-1)
    dc = np.ascontiguousarray(doc_clusters_u16, dtype=np.uint16).reshape(-1)
    k = int(nlist)
    if k < 0 or k > 65534:
        raise ValueError(f"nlist must be in [0, 65534], got {k}")
    if int(b16.shape[0]) != n_docs or int(f16.shape[0]) != n_docs or int(dc.shape[0]) != n_docs:
        raise ValueError(
            f"beta_f16 ({b16.shape[0]}), f1b_f16 ({f16.shape[0]}), and doc_clusters_u16 ({dc.shape[0]}) "
            f"lengths must equal n_docs ({n_docs})"
        )
    if _fast_cpu is None:
        return _numpy_fastscan_build_ivf_csr(sp, b16, f16, dc, k)
    off_o, bs_o, dids_o, ib_o, if1_o, d2p_o, fs_o = _fast_cpu.fastscan_build_ivf_csr(
        sp, b16, f16, dc, n_docs, row_bytes, k
    )
    return (
        np.frombuffer(off_o, dtype=np.int64).copy(),
        np.frombuffer(bs_o, dtype=np.int64).copy(),
        np.frombuffer(dids_o, dtype=np.int32).copy(),
        np.frombuffer(ib_o, dtype=np.float16).copy(),
        np.frombuffer(if1_o, dtype=np.float16).copy(),
        np.frombuffer(d2p_o, dtype=np.int32).copy(),
        np.frombuffer(fs_o, dtype=np.uint8).copy(),
    )


__all__ = [
    "HAS_NATIVE_SIMD",
    "SIMD_BACKEND",
    "get_num_threads",
    "set_num_threads",
    "hamming_scan_topk",
    "hamming_scan_slices_topk",
    "rabitq4_score_candidates",
    "rabitq1_score_candidates",
    "lexbloom_bitsliced_scan",
    "lexbloom_score_candidates_split",
    "matvec_f32",
    "matvec_topk_f32",
    "exrabitq4_quantize_batch",
    "fastscan_pack_blocks",
    "fastscan_ivf_residual_topk",
    "exrabitq_score_candidates",
    "kbm25_bmw_search",
    "kbm25_score_candidates",
    "dual_plane_search_cpu",
    "kbm25_build_batch",
    "kbm25_tokenize_batch",
    "kbm25_compact_merge",
    "lexbloom_encode_batch",
    "normalize_rows_f32",
    "exrabitq_residual_quantize_batch",
    "argmax_rows_f32",
    "kmeans_argmax_scatter",
    "fastscan_build_ivf_csr",
]
