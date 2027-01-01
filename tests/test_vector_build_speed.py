"""Unit & parity tests for Simeron Recall v1.1.0 C99 vector build speedups & WAL vector helpers:
  1. 100% bit-exact `fastscan_build_ivf_csr` parity vs NumPy (`nlist=1` & multi-cluster + empty + unassigned)
  2. `kmeans_argmax_scatter` `1T == 4T == 8T` bit-exact determinism & NumPy math parity
  3. `argmax_rows_f32` inline `dead_mask`, tie-breaking, NaN/-inf, and all-dead handling
  4. `normalize_rows_f32` single-pass L2 norm + NaN/Inf/zero detection + `want_sum={0,1,2}`
  5. `exrabitq_residual_quantize_batch` 1-bit bit-exact sign parity + 4-bit score MAE (< 1e-3) + 0 NaN/Inf bugs
  6. `export_row_wal` + `append_quantized_wal_batch` + `update_row_wal` round-trip bit-exact parity (all 3 codecs)
  7. `add_batch(1)` O(1) geometric capacity growth + `export_tensors()` exact shapes + strided FastScan clear
  8. Multi-threaded zero-copy `_zstd_compress_l1` decompression exact parity
"""
from __future__ import annotations

import math
import struct

import numpy as np
import pytest
import torch

from simeron_recall import ConformalRaBitQ, _simd_cpu
from simeron_recall.ivf import IVF_UNASSIGNED, IVFRaBitQIndex, fit_spherical_kmeans
from simeron_recall.rabitq import (
    WAL_VEC_CODEC_EXRABITQ_1B,
    WAL_VEC_CODEC_EXRABITQ_4B,
    WAL_VEC_CODEC_LEGACY_RABITQ,
    _HAS_ZSTD,
    _zstd_compress_l1,
    _zstd_decompress_exact,
)


def _require_simd_fn(name: str):
    fn = getattr(_simd_cpu, name, None)
    if fn is None:
        pytest.skip(f"_simd_cpu.{name} not wired yet")
    return fn


def _make_clustered_unit_vecs(
    n_docs: int, dim: int, n_modes: int = 32, seed: int = 2027
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mean_dir = rng.standard_normal(dim).astype(np.float32)
    mean_dir /= np.linalg.norm(mean_dir)
    modes = rng.standard_normal((n_modes, dim)).astype(np.float32)
    modes /= np.linalg.norm(modes, axis=-1, keepdims=True)
    modes = 0.55 * mean_dir[None, :] + 0.835 * modes
    modes /= np.linalg.norm(modes, axis=-1, keepdims=True)
    assign = rng.integers(0, n_modes, size=n_docs)
    x = modes[assign] + rng.standard_normal((n_docs, dim)).astype(np.float32) * 0.25
    x /= np.linalg.norm(x, axis=-1, keepdims=True)
    return np.ascontiguousarray(x, dtype=np.float32)


def test_fastscan_build_ivf_csr_bit_exact_vs_numpy() -> None:
    """100% bit-exact `fastscan_build_ivf_csr` parity vs NumPy for `nlist=1` and multi-cluster with empty/unassigned."""
    fn = _require_simd_fn("fastscan_build_ivf_csr")
    rng = np.random.default_rng(4101)

    for nlist in (1, 16):
        n_docs = 2500
        row_bytes = 16  # d_key = 128
        sp = rng.integers(0, 256, size=(n_docs, row_bytes), dtype=np.uint8)
        beta = rng.uniform(-1.0, 1.0, size=n_docs).astype(np.float16)
        f1b = rng.uniform(0.0, 2.5, size=n_docs).astype(np.float16)
        dc = rng.integers(0, nlist, size=n_docs, dtype=np.uint16)
        if nlist > 1:
            dc[dc == 3] = 0  # Force an empty cluster
        dc[::17] = IVF_UNASSIGNED  # Unassigned / erased rows

        # Pure-NumPy oracle
        assigned = np.flatnonzero(dc < nlist).astype(np.int32)
        order = np.argsort(dc[assigned], kind="stable")
        doc_ids_ref = assigned[order]
        counts_ref = np.bincount(dc[assigned], minlength=nlist).astype(np.int64)
        offsets_ref = np.zeros(nlist + 1, dtype=np.int64)
        np.cumsum(counts_ref, out=offsets_ref[1:])
        blk_counts = (counts_ref + 31) // 32
        blk_starts_ref = np.zeros(nlist, dtype=np.int64)
        if nlist > 1:
            np.cumsum(blk_counts[:-1], out=blk_starts_ref[1:])
        d2p_ref = np.full(n_docs, -1, dtype=np.int32)
        d2p_ref[doc_ids_ref] = np.arange(doc_ids_ref.size, dtype=np.int32)
        ib_ref = beta[doc_ids_ref]
        if1_ref = f1b[doc_ids_ref]
        blk_stride = row_bytes * 32
        fs_ref = np.empty(int(blk_counts.sum()) * blk_stride, dtype=np.uint8)
        sp_sorted = sp[doc_ids_ref]
        for cid in range(nlist):
            r0, r1 = int(offsets_ref[cid]), int(offsets_ref[cid + 1])
            if r0 < r1:
                packed = _simd_cpu._numpy_fastscan_pack_blocks(sp_sorted[r0:r1])
                b0 = int(blk_starts_ref[cid]) * blk_stride
                fs_ref[b0 : b0 + packed.size] = packed

        prev_t = _simd_cpu.get_num_threads()
        try:
            for nt in (1, 4, 8):
                _simd_cpu.set_num_threads(nt)
                offs, bstarts, dids, ib, if1, d2p, fs = fn(sp, beta, f1b, dc, nlist)
                np.testing.assert_array_equal(offs, offsets_ref)
                np.testing.assert_array_equal(bstarts, blk_starts_ref)
                np.testing.assert_array_equal(dids, doc_ids_ref)
                np.testing.assert_array_equal(ib, ib_ref)
                np.testing.assert_array_equal(if1, if1_ref)
                np.testing.assert_array_equal(d2p, d2p_ref)
                np.testing.assert_array_equal(fs, fs_ref)
        finally:
            _simd_cpu.set_num_threads(prev_t)


def test_kmeans_argmax_scatter_1t_4t_8t_bit_exact_determinism() -> None:
    """`kmeans_argmax_scatter` must be 100% bit-exact across 1T, 4T, and 8T and match NumPy."""
    fn = _require_simd_fn("kmeans_argmax_scatter")
    rng = np.random.default_rng(4102)
    n_rows, n_cols, dim = 2048, 64, 128
    x = rng.standard_normal((n_rows, dim)).astype(np.float32)
    cents = rng.standard_normal((n_cols, dim)).astype(np.float32)
    sims = np.ascontiguousarray(x @ cents.T, dtype=np.float32)
    # Inject an exact tie to verify lowest-index tie-breaking
    sims[42, 11] = 99.5
    sims[42, 37] = 99.5

    prev_t = _simd_cpu.get_num_threads()
    results = {}
    try:
        for nt in (1, 4, 8):
            _simd_cpu.set_num_threads(nt)
            sums = np.zeros((n_cols, dim), dtype=np.float32)
            counts = np.zeros(n_cols, dtype=np.int64)
            assign, best_sim = fn(sims, x, sums, counts)
            results[nt] = (assign.copy(), best_sim.copy(), sums.copy(), counts.copy())
    finally:
        _simd_cpu.set_num_threads(prev_t)

    # Bit-exact 1T == 4T == 8T
    for nt in (4, 8):
        np.testing.assert_array_equal(results[1][0], results[nt][0])
        np.testing.assert_array_equal(results[1][1], results[nt][1])
        np.testing.assert_array_equal(results[1][2], results[nt][2])
        np.testing.assert_array_equal(results[1][3], results[nt][3])

    assign_1, best_1, sums_1, counts_1 = results[1]
    assert int(assign_1[42]) == 11 and float(best_1[42]) == 99.5
    a_ref = np.argmax(sims, axis=1).astype(np.uint16)
    np.testing.assert_array_equal(assign_1, a_ref)
    np.testing.assert_allclose(best_1, sims[np.arange(n_rows), a_ref], rtol=0, atol=0)
    assert int(counts_1.sum()) == n_rows
    for cid in range(n_cols):
        rows = x[a_ref == cid]
        assert int(counts_1[cid]) == len(rows)
        if len(rows) > 0:
            np.testing.assert_allclose(sums_1[cid], rows.sum(axis=0), rtol=1e-5, atol=1e-5)


def test_argmax_rows_f32_dead_mask_and_edge_cases() -> None:
    """`argmax_rows_f32` matches NumPy with inline dead_mask, ties, NaN, -inf, and all-dead."""
    fn = _require_simd_fn("argmax_rows_f32")
    rng = np.random.default_rng(4103)
    sims = rng.standard_normal((1024, 131)).astype(np.float32)
    sims[10, 5] = 10.0
    sims[10, 20] = 10.0
    sims[11, :] = -np.inf
    sims[12, :] = np.nan

    dead = np.zeros(131, dtype=bool)
    dead[[0, 1, 5, 130]] = True
    sims_dead_ref = sims.copy()
    sims_dead_ref[:, dead] = -np.inf

    ok = [i for i in range(1024) if i not in (11, 12)]
    a0, b0 = fn(sims, dead_mask=None)
    assert int(a0[10]) == 5 and float(b0[10]) == 10.0
    assert int(a0[11]) == 0 and np.isneginf(b0[11])
    assert int(a0[12]) == 0 and np.isneginf(b0[12])
    np.testing.assert_array_equal(a0[ok], np.argmax(sims[ok], axis=1).astype(np.uint16))

    ad, bd = fn(sims, dead_mask=dead)
    assert int(ad[10]) == 20 and float(bd[10]) == 10.0
    assert int(ad[11]) == 2 and int(ad[12]) == 2  # First live column
    np.testing.assert_array_equal(ad[ok], np.argmax(sims_dead_ref[ok], axis=1).astype(np.uint16))

    all_dead = np.ones(131, dtype=bool)
    ax, bx = fn(sims[:16], dead_mask=all_dead)
    assert np.all(ax == IVF_UNASSIGNED)
    assert np.all(np.isneginf(bx))


def test_normalize_rows_f32_modes_and_nan_safety() -> None:
    """`normalize_rows_f32` handles NaN/Inf/zero rows and `want_sum` in {0, 1, 2} cleanly."""
    fn = _require_simd_fn("normalize_rows_f32")
    rng = np.random.default_rng(4104)
    for dim in (8, 13, 128, 768):
        x = rng.standard_normal((900, dim)).astype(np.float32)
        x[5] = 0.0
        x[17, 3] = np.nan
        x[33, 2] = np.inf
        x[99] = 1e-9

        u0, z0, s0 = fn(x, want_sum=0)
        u1, z1, s1 = fn(x, want_sum=1)
        u2, z2, s2 = fn(x, want_sum=2)
        np.testing.assert_array_equal(u0, u1)
        np.testing.assert_array_equal(z0, z1)
        np.testing.assert_array_equal(z0, z2)
        assert s0.size == 0 and u2.size == 0
        z_b = np.asarray(z1, dtype=bool)
        assert bool(z_b[5]) and bool(z_b[17]) and bool(z_b[33]) and bool(z_b[99])
        assert np.all(u1[z_b] == 0.0)
        np.testing.assert_allclose(np.linalg.norm(u1[~z_b], axis=-1), 1.0, atol=1e-5)
        ref_sum = u1[~z_b].astype(np.float64).sum(axis=0)
        np.testing.assert_allclose(s1, ref_sum, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(s2, ref_sum, rtol=1e-11, atol=1e-11)


def test_exrabitq_residual_quantize_batch_parity_and_zero_nan_bugs() -> None:
    """1-bit bit-exact sign parity, 4-bit score MAE < 1e-3, and zero NaN/Inf bugs."""
    fn = _require_simd_fn("exrabitq_residual_quantize_batch")
    rng = np.random.default_rng(4105)
    n_rows, dim, nlist = 800, 128, 16
    z = rng.standard_normal((n_rows, dim)).astype(np.float32)
    z /= np.linalg.norm(z, axis=-1, keepdims=True)
    cents = rng.standard_normal((nlist, dim)).astype(np.float32)
    cents /= np.linalg.norm(cents, axis=-1, keepdims=True)
    dc = (np.arange(n_rows) % nlist).astype(np.uint16)
    dc[55] = IVF_UNASSIGNED  # Unassigned row
    # Edge cases: zero vector, NaN, Inf, exact centroid match (r=0, beta=1)
    z[17] = 0.0
    z[29, 4] = np.nan
    z[41, 7] = np.inf
    z[63] = cents[dc[63]]

    # 1-bit linear mode (centroids=None): 100% bit-exact sign parity vs NumPy
    z_clean_ref = z.copy()
    z_clean_ref[[17, 29, 41]] = 0.0
    ps_lin_ref, _, f1_lin_ref, _ = _simd_cpu._numpy_exrabitq4_quantize_batch(z_clean_ref, key_bits=1)
    ps_lin_c, ex3_lin_c, beta_lin_c, f1_lin_c, f4_lin_c = fn(z, None, None, key_bits=1, search_mode=1)
    np.testing.assert_array_equal(ps_lin_c, ps_lin_ref)
    assert ex3_lin_c.shape == (n_rows, 0) and f4_lin_c.size == 0
    assert np.all(beta_lin_c == 0.0)
    assert np.isfinite(f1_lin_c.astype(np.float32)).all()
    for bad_i in (17, 29, 41):
        assert float(f1_lin_c[bad_i]) == 0.0 and int(ps_lin_c[bad_i].sum()) == 0
    np.testing.assert_allclose(f1_lin_c.astype(np.float32), f1_lin_ref.astype(np.float32), rtol=1e-2, atol=1e-3)

    # 4-bit residual mode (mode=0 & mode=1): score MAE < 1e-3 vs NumPy oracle
    r_ref = z_clean_ref.copy()
    beta_ref = np.zeros(n_rows, dtype=np.float32)
    for i in range(n_rows):
        if i not in (17, 29, 41) and dc[i] < nlist:
            beta_ref[i] = float(z[i] @ cents[dc[i]])
            r_ref[i] = z[i] - beta_ref[i] * cents[dc[i]]
    ps_np, ex3_np, _, f4_np = _simd_cpu._numpy_exrabitq4_quantize_batch(r_ref, key_bits=4)
    zq = rng.standard_normal(dim).astype(np.float32)
    zq /= np.linalg.norm(zq)
    cands = np.arange(n_rows, dtype=np.int64)
    sc4_ref = _simd_cpu._numpy_exrabitq_score_candidates(
        ps_np, ex3_np, beta_ref.astype(np.float16), f4_np, dc, cents, zq, cands
    )

    for mode in (0, 1):
        ps_c, ex3_c, beta_c, f1_c, f4_c = fn(z, cents, dc, key_bits=4, search_mode=mode)
        assert np.isfinite(beta_c.astype(np.float32)).all()
        assert np.isfinite(f1_c.astype(np.float32)).all()
        assert np.isfinite(f4_c.astype(np.float32)).all()
        for bad_i in (17, 29, 41):
            assert float(beta_c[bad_i]) == 0.0 and float(f1_c[bad_i]) == 0.0 and float(f4_c[bad_i]) == 0.0
            assert int(ps_c[bad_i].sum()) == 0 and int(ex3_c[bad_i].sum()) == 0
        # Exact centroid match retains beta ~ 1.0 and zero residual
        assert abs(float(beta_c[63]) - 1.0) < 1e-2 and float(f4_c[63]) == 0.0
        sc4_c = _simd_cpu._numpy_exrabitq_score_candidates(ps_c, ex3_c, beta_c, f4_c, dc, cents, zq, cands)
        mae = float(np.mean(np.abs(sc4_c - sc4_ref)))
        assert mae < 1e-3, f"search_mode={mode} 4-bit score MAE too high: {mae:.6f}"


@pytest.mark.parametrize(
    "residual,key_bits,expected_codec",
    [
        (True, 4, WAL_VEC_CODEC_EXRABITQ_4B),
        (True, 1, WAL_VEC_CODEC_EXRABITQ_1B),
        (False, 4, WAL_VEC_CODEC_LEGACY_RABITQ),
        (False, 2, WAL_VEC_CODEC_LEGACY_RABITQ),
        (False, 1, WAL_VEC_CODEC_LEGACY_RABITQ),
    ],
)
def test_wal_helpers_roundtrip_bit_exact_all_codecs(
    residual: bool, key_bits: int, expected_codec: int
) -> None:
    """`export_row_wal` + `append_quantized_wal_batch` + `update_row_wal` bit-exact parity across all 3 codecs."""
    dim = 128
    base_n = 120
    extra_n = 24
    vecs = _make_clustered_unit_vecs(base_n + extra_n + 10, dim, n_modes=16, seed=4106)
    mu0 = torch.zeros(dim, dtype=torch.float32)
    pcs0 = torch.zeros((0, dim), dtype=torch.float32)

    rq_src = ConformalRaBitQ(
        mu0, pcs0, d_key=dim, key_bits=key_bits, seed=777, device="cpu", ivf_nlist=8, ivf_nprobe=4, residual=residual
    )
    rq_src.add_batch(torch.from_numpy(vecs[:base_n]))

    # Snapshot base state into rq_dst (simulating loading the base .srm checkpoint)
    t_base, m_base = rq_src.export_tensors(omit_seed=False)
    rq_dst = ConformalRaBitQ.from_tensors(t_base, m_base, device="cpu")

    # Apply live mutations on rq_src: append extra_n rows, update 2 rows, erase 2 rows (1 base, 1 appended)
    rq_src.add_batch(torch.from_numpy(vecs[base_n : base_n + extra_n]))
    rq_src.update_row(5, torch.from_numpy(vecs[base_n + extra_n]))
    rq_src.update_row(base_n + 3, torch.from_numpy(vecs[base_n + extra_n + 1]))
    rq_src.erase_row(12)
    rq_src.erase_row(base_n + 7)

    # Export appended rows from rq_src and replay onto rq_dst with ZERO embedder calls
    append_blobs: list[bytes] = []
    for rid in range(base_n, base_n + extra_n):
        codec, blob = rq_src.export_row_wal(rid)
        assert codec == expected_codec
        append_blobs.append(blob)

    # Replay first half as list[bytes] and second half as concatenated bytes
    mid = extra_n // 2
    rq_dst.append_quantized_wal_batch(expected_codec, append_blobs[:mid])
    rq_dst.append_quantized_wal_batch(expected_codec, b"".join(append_blobs[mid:]))

    # Replay updates (live update + erased row update via update_row_wal)
    for rid in (5, 12):
        c_u, b_u = rq_src.export_row_wal(rid)
        assert c_u == expected_codec
        rq_dst.update_row_wal(rid, c_u, b_u)

    # Verify 100% bit-exact quantized arrays, masks, and search scores!
    assert rq_dst.n_entries == rq_src.n_entries == base_n + extra_n
    np.testing.assert_array_equal(rq_dst.erased_mask, rq_src.erased_mask)
    assert rq_dst._n_erased == rq_src._n_erased == 2

    if residual:
        assert rq_src.packed_sign is not None and rq_dst.packed_sign is not None
        assert rq_src.beta_f16 is not None and rq_dst.beta_f16 is not None
        assert rq_src.f1b_f16 is not None and rq_dst.f1b_f16 is not None
        np.testing.assert_array_equal(rq_dst.packed_sign, rq_src.packed_sign)
        np.testing.assert_array_equal(rq_dst.beta_f16, rq_src.beta_f16)
        np.testing.assert_array_equal(rq_dst.f1b_f16, rq_src.f1b_f16)
        if key_bits == 4:
            assert rq_src.packed_ex3 is not None and rq_dst.packed_ex3 is not None
            assert rq_src.f4b_f16 is not None and rq_dst.f4b_f16 is not None
            np.testing.assert_array_equal(rq_dst.packed_ex3, rq_src.packed_ex3)
            np.testing.assert_array_equal(rq_dst.f4b_f16, rq_src.f4b_f16)
    else:
        assert rq_src.alpha_f16 is not None and rq_dst.alpha_f16 is not None
        np.testing.assert_array_equal(rq_dst.alpha_f16, rq_src.alpha_f16)
        if key_bits == 4:
            assert rq_src.packed_4bit is not None and rq_dst.packed_4bit is not None
            np.testing.assert_array_equal(rq_dst.packed_4bit, rq_src.packed_4bit)
        else:
            assert rq_src.packed_sign is not None and rq_dst.packed_sign is not None
            np.testing.assert_array_equal(rq_dst.packed_sign, rq_src.packed_sign)
            if key_bits == 2:
                assert rq_src.packed_mag is not None and rq_dst.packed_mag is not None
                np.testing.assert_array_equal(rq_dst.packed_mag, rq_src.packed_mag)

    if rq_src.ivf is not None and rq_dst.ivf is not None:
        np.testing.assert_array_equal(rq_dst.ivf.doc_clusters, rq_src.ivf.doc_clusters)
        assert set(rq_dst.ivf.delta_ids) == set(rq_src.ivf.delta_ids)

    # Exact score parity on all rows (including updated, appended, and erased)
    q = torch.from_numpy(vecs[base_n + extra_n : base_n + extra_n + 4])
    all_idx = np.broadcast_to(np.arange(rq_src.n_entries, dtype=np.int64)[None, :], (4, rq_src.n_entries))
    sc_src, _ = rq_src.score_candidates(q, all_idx, return_anchors=False)
    sc_dst, _ = rq_dst.score_candidates(q, all_idx, return_anchors=False)
    np.testing.assert_array_equal(sc_dst, sc_src)

    # Resurrect erased row 12 via update_row_wal and verify active again
    rq_src.update_row(12, torch.from_numpy(vecs[base_n + extra_n + 2]))
    c_res, b_res = rq_src.export_row_wal(12)
    rq_dst.update_row_wal(12, c_res, b_res)
    assert not bool(rq_dst.erased_mask[12])
    assert rq_dst._n_erased == 1

    # Fail-closed atomic validation: wrong codec / truncated blob must raise ValueError without mutating state
    n_before = rq_dst.n_entries
    wrong_codec = WAL_VEC_CODEC_LEGACY_RABITQ if expected_codec != WAL_VEC_CODEC_LEGACY_RABITQ else WAL_VEC_CODEC_EXRABITQ_4B
    with pytest.raises(ValueError):
        rq_dst.append_quantized_wal_batch(wrong_codec, [append_blobs[0]])
    with pytest.raises(ValueError):
        rq_dst.append_quantized_wal_batch(expected_codec, [append_blobs[0], b"short"])
    assert rq_dst.n_entries == n_before


def test_add_batch_1_o1_buffer_growth_and_exact_export_shapes() -> None:
    """`add_batch(1)` uses geometric capacity doubling while `export_tensors()` never leaks oversized buffers."""
    dim = 128
    vecs = _make_clustered_unit_vecs(300, dim, n_modes=12, seed=4107)
    mu0 = torch.zeros(dim, dtype=torch.float32)
    pcs0 = torch.zeros((0, dim), dtype=torch.float32)

    for kb in (4, 1):
        rq = ConformalRaBitQ(
            mu0, pcs0, d_key=dim, key_bits=kb, seed=777, device="cpu", ivf_nlist=8, ivf_nprobe=4, residual=True
        )
        # Default return_anchors=False for residual_format=True avoids 3GB unpackbits allocation
        ret_default = rq.add_batch(torch.from_numpy(vecs[:100]))
        assert ret_default.shape == (0, dim)
        assert rq._buf_cap == 100

        # Explicit return_anchors=True still returns exact canonical anchors
        ret_anc = rq.add_batch(torch.from_numpy(vecs[100:101]), return_anchors=True)
        assert ret_anc.shape == (1, dim)
        cap_after_first_grow = rq._buf_cap
        assert cap_after_first_grow >= 200  # Doubled!
        buf_id = id(rq._packed_sign_buf)

        # Appending 80 more single docs stays O(1) in-place with ZERO buffer reallocation!
        for i in range(101, 181):
            r1 = rq.add_batch(torch.from_numpy(vecs[i : i + 1]))
            assert r1.shape == (0, dim)
            assert rq.n_entries == i + 1
            assert rq.packed_sign is not None and rq.packed_sign.shape == (i + 1, dim // 8)
            assert rq.beta_f16 is not None and rq.beta_f16.shape == (i + 1,)
            assert rq.f1b_f16 is not None and rq.f1b_f16.shape == (i + 1,)
            assert rq.erased_mask.shape == (i + 1,)
            if kb == 4:
                assert rq.packed_ex3 is not None and rq.packed_ex3.shape == (i + 1, (dim // 8) * 3)
                assert rq.f4b_f16 is not None and rq.f4b_f16.shape == (i + 1,)
        assert id(rq._packed_sign_buf) == buf_id, "Backing buffer should not reallocate before hitting capacity!"
        assert rq._buf_cap > rq.n_entries

        # Fast 1-row update_row clears old FastScan slot cleanly via zero-alloc strided slice
        old_pos = int(rq.ivf.doc_to_pos[10]) if rq.ivf is not None else -1
        rq.update_row(10, torch.from_numpy(vecs[250]))
        if rq.ivf is not None and old_pos >= 0:
            assert int(rq.ivf.doc_to_pos[10]) == -1
            assert int(rq.ivf.doc_ids[old_pos]) == -1
            assert 10 in rq.ivf.delta_ids

        # export_tensors() MUST emit exact n_entries shapes (never oversized _buf_cap!)
        tensors, meta = rq.export_tensors(omit_seed=False)
        n_exp = rq.n_entries
        assert tensors["rabitq.packed_sign"].shape == (n_exp, dim // 8)
        assert tensors["rabitq.beta_f16"].shape == (n_exp,)
        assert tensors["rabitq.f1b_f16"].shape == (n_exp,)
        if kb == 4:
            assert tensors["rabitq.f4b_f16"].shape == (n_exp,)
            if "rabitq.packed_ex3" in tensors:
                assert tensors["rabitq.packed_ex3"].shape == (n_exp, (dim // 8) * 3)
        if "rabitq.ivf_doc_clusters" in tensors:
            assert tensors["rabitq.ivf_doc_clusters"].shape == (n_exp,)

        # Reload cleanly and verify exact top-1 retrieval for updated & incrementally appended docs
        rq_re = ConformalRaBitQ.from_tensors(tensors, meta, device="cpu")
        assert rq_re.n_entries == n_exp
        _, idx_u = rq_re.search_asymmetric(torch.from_numpy(vecs[250:251]), topk=1)
        assert int(idx_u[0, 0]) == 10
        _, idx_a = rq_re.search_asymmetric(torch.from_numpy(vecs[175:176]), topk=1)
        assert int(idx_a[0, 0]) == 175

    # Legacy residual=False still defaults return_anchors=True (preserving RecallMemory 1-bit bank!)
    rq_leg = ConformalRaBitQ(mu0, pcs0, d_key=dim, key_bits=4, seed=777, device="cpu", residual=False)
    anc_leg = rq_leg.add_batch(torch.from_numpy(vecs[:32]))
    assert anc_leg.shape == (32, dim)
    anc_leg_off = rq_leg.add_batch(torch.from_numpy(vecs[32:40]), return_anchors=False)
    assert anc_leg_off.shape == (0, dim)


def test_fit_spherical_kmeans_unit_clean_and_return_assignments_false() -> None:
    """`fit_spherical_kmeans` with `z_is_unit_clean=True` & `return_assignments=False` works cleanly."""
    z = _make_clustered_unit_vecs(1200, 128, n_modes=16, seed=4108)
    c16_a, dc_a = fit_spherical_kmeans(z=z, nlist=16, d_key=128, n_iter=10, seed=77, z_is_unit_clean=True, return_assignments=True)
    c16_b, dc_b = fit_spherical_kmeans(z=z, nlist=16, d_key=128, n_iter=10, seed=77, z_is_unit_clean=True, return_assignments=False)
    assert c16_a.shape == (16, 128) and c16_a.dtype == np.float16
    assert dc_a.shape == (1200,) and dc_a.dtype == np.uint16
    assert c16_b.shape == (16, 128) and dc_b.shape == (0,)
    # Centroids trained identically before empty-cluster finalization
    np.testing.assert_array_equal(c16_a[np.bincount(dc_a, minlength=16) > 0], c16_b[np.bincount(dc_a, minlength=16) > 0])


@pytest.mark.skipif(not _HAS_ZSTD, reason="zstandard not installed")
def test_zstd_compress_l1_multithreaded_exact_parity() -> None:
    """Multi-threaded zero-copy `_zstd_compress_l1` (both <1 MiB & >=2 MiB) decompresses bit-exactly."""
    import zstandard as zstd

    rng = np.random.default_rng(4109)
    # 1. Small (< 1 MiB, single-threaded path)
    small = rng.integers(0, 16, size=(4096, 48), dtype=np.uint8)  # 192 KiB compressible
    c_small = _zstd_compress_l1(small)
    assert c_small is not None and len(c_small) < small.nbytes
    assert _zstd_decompress_exact(np.frombuffer(c_small, dtype=np.uint8), small.nbytes, "small") == small.tobytes()

    # 2. Large (>= 2 MiB, multi-threaded memoryview path)
    large = rng.integers(0, 16, size=(8192, 288), dtype=np.uint8)  # 2.25 MiB structured ex3-like data
    prev_t = _simd_cpu.get_num_threads()
    try:
        for nt in (1, 4):
            _simd_cpu.set_num_threads(nt)
            c_large = _zstd_compress_l1(large)
            assert c_large is not None and len(c_large) < large.nbytes
            fp = zstd.get_frame_parameters(c_large)
            assert int(fp.content_size) == large.nbytes
            dec = _zstd_decompress_exact(np.frombuffer(c_large, dtype=np.uint8), large.nbytes, "large")
            assert dec == large.tobytes()
    finally:
        _simd_cpu.set_num_threads(prev_t)


def test_fit_spherical_kmeans_topic_sorted_minibatch_parity() -> None:
    """Unbiased IID mini-batching prevents topic-sorted cluster collapse (`batch_per_iter < n_train`)."""
    n_docs, dim, nlist = 131_072, 64, 512
    train_cap = min(n_docs, max(65536, nlist * 256))
    batch_per_iter = min(train_cap, max(65536, min(131072, nlist * 64)))
    assert batch_per_iter < train_cap, "Test must exercise the mini-batch path (batch_per_iter < n_train)"

    rng = np.random.default_rng(4110)
    # Build 512 well-separated spherical topic centers arranged contiguously in corpus order
    centers = rng.standard_normal((nlist, dim)).astype(np.float32)
    centers /= np.linalg.norm(centers, axis=-1, keepdims=True)
    per_topic = n_docs // nlist
    topic_ids = np.repeat(np.arange(nlist, dtype=np.int64), per_topic)
    z_sorted = centers[topic_ids] + rng.standard_normal((n_docs, dim)).astype(np.float32) * (0.45 / math.sqrt(dim))
    z_sorted /= np.linalg.norm(z_sorted, axis=-1, keepdims=True)
    z_sorted = np.ascontiguousarray(z_sorted, dtype=np.float32)

    perm = rng.permutation(n_docs)
    z_shuf = np.ascontiguousarray(z_sorted[perm], dtype=np.float32)

    c_sorted, dc_sorted = fit_spherical_kmeans(
        z=z_sorted, nlist=nlist, d_key=dim, n_iter=10, seed=42, z_is_unit_clean=True, return_assignments=True
    )
    c_shuf, dc_shuf = fit_spherical_kmeans(
        z=z_shuf, nlist=nlist, d_key=dim, n_iter=10, seed=42, z_is_unit_clean=True, return_assignments=True
    )

    c_sorted_f32 = c_sorted.astype(np.float32)
    c_shuf_f32 = c_shuf.astype(np.float32)
    live_sorted = int(np.count_nonzero(np.linalg.norm(c_sorted_f32, axis=-1) > 1e-3))
    live_shuf = int(np.count_nonzero(np.linalg.norm(c_shuf_f32, axis=-1) > 1e-3))
    assert live_sorted >= int(0.95 * nlist), f"Topic-sorted mini-batch collapsed clusters: {live_sorted}/{nlist}"
    assert live_shuf >= int(0.95 * nlist), f"Shuffled mini-batch collapsed clusters: {live_shuf}/{nlist}"

    mean_cos_sorted = float(np.einsum("ij,ij->i", z_sorted, c_sorted_f32[dc_sorted]).mean())
    mean_cos_shuf = float(np.einsum("ij,ij->i", z_shuf, c_shuf_f32[dc_shuf]).mean())
    assert mean_cos_sorted > 0.85, f"Topic-sorted mean_cos too low: {mean_cos_sorted:.4f}"
    assert abs(mean_cos_sorted - mean_cos_shuf) < 0.015, (
        f"Topic-sorted vs shuffled mean_cos gap too large: {mean_cos_sorted:.4f} vs {mean_cos_shuf:.4f}"
    )

    # Verify IVF probe Recall@10 parity on 64 queries at nprobe=16
    q_idx = rng.choice(n_docs, size=64, replace=False)
    queries = z_sorted[q_idx] + rng.standard_normal((64, dim)).astype(np.float32) * (0.25 / math.sqrt(dim))
    queries /= np.linalg.norm(queries, axis=-1, keepdims=True)
    nprobe = 16

    def _ivf_recall10(z_mat: np.ndarray, c_f32: np.ndarray, dc: np.ndarray) -> float:
        hits = 0
        for qi in range(queries.shape[0]):
            q = queries[qi]
            exact_sims = z_mat @ q
            gt10 = set(np.argpartition(-exact_sims, 10)[:10].tolist())
            probe_c = np.argpartition(-(c_f32 @ q), nprobe)[:nprobe]
            cand_mask = np.isin(dc, probe_c)
            cand_ids = np.flatnonzero(cand_mask)
            if cand_ids.size <= 10:
                ivf10 = set(cand_ids.tolist())
            else:
                cs = exact_sims[cand_ids]
                top_local = np.argpartition(-cs, 10)[:10]
                ivf10 = set(cand_ids[top_local].tolist())
            hits += len(gt10 & ivf10)
        return hits / (queries.shape[0] * 10)

    r10_sorted = _ivf_recall10(z_sorted, c_sorted_f32, dc_sorted)
    r10_shuf = _ivf_recall10(z_shuf, c_shuf_f32, dc_shuf)
    assert r10_sorted >= 0.90, f"Topic-sorted R@10 too low: {r10_sorted:.4f}"
    assert abs(r10_sorted - r10_shuf) < 0.025, (
        f"Topic-sorted vs shuffled R@10 regression: {r10_sorted:.4f} vs {r10_shuf:.4f}"
    )


@pytest.mark.parametrize("key_bits", [4, 1])
def test_update_row_wal_1doc_cluster_stays_alive(key_bits: int) -> None:
    """Self-replaying the sole surviving doc in a 1-doc cluster via `update_row_wal` must not kill its centroid."""
    dim = 64
    vecs = _make_clustered_unit_vecs(96, dim, n_modes=8, seed=4111)
    mu0 = torch.zeros(dim, dtype=torch.float32)
    pcs0 = torch.zeros((0, dim), dtype=torch.float32)

    rq = ConformalRaBitQ(
        mu0, pcs0, d_key=dim, key_bits=key_bits, seed=777, device="cpu", ivf_nlist=8, ivf_nprobe=4, residual=True
    )
    rq.add_batch(torch.from_numpy(vecs))
    assert rq.ivf is not None

    # Isolate a single doc inside a live cluster by erasing every sibling in that cluster
    live_cids = np.flatnonzero(~rq.ivf.dead_cluster_mask)
    assert live_cids.size > 0
    cid = int(live_cids[0])
    members = np.flatnonzero(rq.ivf.doc_clusters == cid).tolist()
    assert len(members) >= 1
    sole_rid = members[0]
    for sib in members[1:]:
        rq.erase_row(sib)

    assert int(rq.ivf.cluster_active_counts[cid]) == 1
    assert not bool(rq.ivf.dead_cluster_mask[cid])
    c_before = rq.ivf.centroids_f32[cid].copy()
    assert abs(float(np.linalg.norm(c_before)) - 1.0) < 1e-2

    # Self-replay sole_rid via update_row_wal
    codec, blob = rq.export_row_wal(sole_rid)
    rq.update_row_wal(sole_rid, codec, blob)

    assert not bool(rq.ivf.dead_cluster_mask[cid]), "1-doc cluster was self-destroyed on update_row_wal!"
    assert int(rq.ivf.cluster_active_counts[cid]) == 1
    assert int(rq.ivf.doc_clusters[sole_rid]) == cid
    assert abs(float(np.linalg.norm(rq.ivf.centroids_f32[cid])) - 1.0) < 1e-2
    np.testing.assert_allclose(rq.ivf.centroids_f32[cid], c_before, atol=1e-6)
    assert int(rq.ivf.doc_to_pos[sole_rid]) >= 0
    assert sole_rid not in rq.ivf.delta_ids

    sims, idxs = rq.search_asymmetric(torch.from_numpy(vecs[sole_rid : sole_rid + 1]), topk=1)
    assert int(idxs[0, 0]) == sole_rid
    min_self_sim = 0.95 if key_bits == 4 else 0.70
    assert float(sims[0, 0]) >= min_self_sim, f"Self-similarity collapsed: {float(sims[0, 0]):.4f}"


def test_wal_blob_fail_closed_validation() -> None:
    """Reject unknown flags, dead/OOB/missing-IVF centroids, and unassigned non-zero beta with zero state mutation."""
    dim = 64
    vecs = _make_clustered_unit_vecs(96, dim, n_modes=8, seed=4112)
    mu0 = torch.zeros(dim, dtype=torch.float32)
    pcs0 = torch.zeros((0, dim), dtype=torch.float32)

    # 1. Unknown flags rejected across all 3 codecs (EXRABITQ_4B, EXRABITQ_1B, LEGACY_RABITQ)
    for residual, kb in ((True, 4), (True, 1), (False, 4), (False, 2), (False, 1)):
        rq_f = ConformalRaBitQ(
            mu0, pcs0, d_key=dim, key_bits=kb, seed=777, device="cpu", ivf_nlist=8, ivf_nprobe=4, residual=residual
        )
        rq_f.add_batch(torch.from_numpy(vecs[:48]))
        codec, good_blob = rq_f.export_row_wal(0)
        for bad_flag in (0x02, 0x03, 0x80, 0xFF):
            bad_blob = bytes([bad_flag]) + good_blob[1:]
            with pytest.raises(ValueError, match="Unsupported flags"):
                rq_f._decode_wal_blob(codec, bad_blob)
            n_before = rq_f.n_entries
            with pytest.raises(ValueError, match="Unsupported flags"):
                rq_f.append_quantized_wal_batch(codec, [bad_blob])
            assert rq_f.n_entries == n_before
            with pytest.raises(ValueError, match="Unsupported flags"):
                rq_f.update_row_wal(0, codec, bad_blob)

    # 2. Dead cluster, OOB cluster, and unassigned non-zero beta fail closed atomically on residual index
    rq = ConformalRaBitQ(
        mu0, pcs0, d_key=dim, key_bits=4, seed=777, device="cpu", ivf_nlist=8, ivf_nprobe=4, residual=True
    )
    rq.add_batch(torch.from_numpy(vecs[:80]))
    assert rq.ivf is not None

    live_cids = np.flatnonzero(~rq.ivf.dead_cluster_mask)
    assert live_cids.size >= 2
    dead_cid = int(live_cids[0])
    live_cid = int(live_cids[1])
    live_rid = int(np.flatnonzero(rq.ivf.doc_clusters == live_cid)[0])

    # Export a valid clustered blob from dead_cid BEFORE killing dead_cid
    dead_members = np.flatnonzero(rq.ivf.doc_clusters == dead_cid).tolist()
    codec, dead_cid_blob = rq.export_row_wal(dead_members[0])
    for m_rid in dead_members:
        rq.erase_row(m_rid)
    assert bool(rq.ivf.dead_cluster_mask[dead_cid])

    # Also build a valid unassigned blob (beta=0) to test atomic batch rollback
    rq.add_batch(torch.from_numpy(vecs[80:81]))
    _, good_unassigned_blob = rq.export_row_wal(80)

    def _patch_residual_hdr(blob: bytes, *, flags: int = 0, cid: int, beta: float | None = None) -> bytes:
        b = bytearray(blob)
        struct.pack_into("<BH", b, 0, flags, cid)
        if beta is not None:
            b[3:5] = np.array([beta], dtype=np.dtype("<f2")).tobytes()
        return bytes(b)

    oob_blob = _patch_residual_hdr(good_unassigned_blob, cid=rq.ivf.nlist)
    oob_blob2 = _patch_residual_hdr(good_unassigned_blob, cid=rq.ivf.nlist + 5)
    unassigned_nonzero_beta_blob = _patch_residual_hdr(good_unassigned_blob, cid=IVF_UNASSIGNED, beta=0.25)

    snap_n = rq.n_entries
    snap_er = rq._n_erased
    snap_sign = rq.packed_sign.copy()
    snap_beta = rq.beta_f16.copy()
    snap_dc = rq.ivf.doc_clusters.copy()
    snap_cnts = rq.ivf.cluster_active_counts.copy()

    for bad_blob in (dead_cid_blob, oob_blob, oob_blob2, unassigned_nonzero_beta_blob):
        with pytest.raises(ValueError):
            rq.append_quantized_wal_batch(codec, [good_unassigned_blob, bad_blob])
        assert rq.n_entries == snap_n
        assert rq._n_erased == snap_er
        np.testing.assert_array_equal(rq.packed_sign, snap_sign)
        np.testing.assert_array_equal(rq.beta_f16, snap_beta)
        np.testing.assert_array_equal(rq.ivf.doc_clusters, snap_dc)
        np.testing.assert_array_equal(rq.ivf.cluster_active_counts, snap_cnts)

        with pytest.raises(ValueError):
            rq.update_row_wal(live_rid, codec, bad_blob)
        assert rq.n_entries == snap_n
        assert rq._n_erased == snap_er
        np.testing.assert_array_equal(rq.packed_sign, snap_sign)
        np.testing.assert_array_equal(rq.beta_f16, snap_beta)
        np.testing.assert_array_equal(rq.ivf.doc_clusters, snap_dc)
        np.testing.assert_array_equal(rq.ivf.cluster_active_counts, snap_cnts)

    # 3. Clustered residual blob rejected when self.ivf is None (small <16 residual index)
    rq_no_ivf = ConformalRaBitQ(mu0, pcs0, d_key=dim, key_bits=4, seed=777, device="cpu", residual=True)
    rq_no_ivf.add_batch(torch.from_numpy(vecs[:8]))
    assert rq_no_ivf.ivf is None
    c_no, b_no = rq_no_ivf.export_row_wal(0)
    bad_clustered_no_ivf = _patch_residual_hdr(b_no, cid=0, beta=0.5)
    with pytest.raises(ValueError):
        rq_no_ivf.append_quantized_wal_batch(c_no, [bad_clustered_no_ivf])
    assert rq_no_ivf.n_entries == 8
    with pytest.raises(ValueError):
        rq_no_ivf.update_row_wal(0, c_no, bad_clustered_no_ivf)

    # 4. Legacy append_quantized_wal_batch auto-builds IVF cleanly once threshold is crossed
    rq_leg_src = ConformalRaBitQ(mu0, pcs0, d_key=dim, key_bits=4, seed=777, device="cpu", ivf_nlist=4, residual=False)
    rq_leg_src.add_batch(torch.from_numpy(vecs[:24]))
    rq_leg_dst = ConformalRaBitQ(mu0, pcs0, d_key=dim, key_bits=4, seed=777, device="cpu", ivf_nlist=4, residual=False)
    rq_leg_dst.add_batch(torch.from_numpy(vecs[:8]))
    assert rq_leg_dst.ivf is None
    leg_blobs = [rq_leg_src.export_row_wal(i)[1] for i in range(8, 24)]
    rq_leg_dst.append_quantized_wal_batch(WAL_VEC_CODEC_LEGACY_RABITQ, leg_blobs)
    assert rq_leg_dst.n_entries == 24
    assert rq_leg_dst.ivf is not None and rq_leg_dst.ivf.nlist == 4


@pytest.mark.parametrize("key_bits", [4, 1])
def test_clustered_residual_wal_fastscan_recall(key_bits: int) -> None:
    """Replaying clustered residual base rows via `update_row_wal` / `append_quantized_wal_batch` preserves >=98% FastScan R@10."""
    n_base, dim, nlist, nprobe = 2000, 64, 16, 8
    rng = np.random.default_rng(4113)
    modes = rng.standard_normal((nlist, dim)).astype(np.float32)
    modes /= np.linalg.norm(modes, axis=-1, keepdims=True)
    assign = rng.integers(0, nlist, size=n_base)
    vecs = modes[assign] + rng.standard_normal((n_base, dim)).astype(np.float32) * (0.60 / math.sqrt(dim))
    vecs /= np.linalg.norm(vecs, axis=-1, keepdims=True)
    vecs = np.ascontiguousarray(vecs, dtype=np.float32)
    mu0 = torch.zeros(dim, dtype=torch.float32)
    pcs0 = torch.zeros((0, dim), dtype=torch.float32)

    rq = ConformalRaBitQ(
        mu0, pcs0, d_key=dim, key_bits=key_bits, seed=777, device="cpu", ivf_nlist=nlist, ivf_nprobe=nprobe, residual=True
    )
    rq.add_batch(torch.from_numpy(vecs))
    assert rq.ivf is not None and rq.n_entries == n_base > 512

    # Select 30 clustered base rows with strong centroid projection (beta > 0.3)
    clustered_rids = [
        i for i in range(n_base)
        if int(rq.ivf.doc_clusters[i]) < nlist and abs(float(rq.beta_f16[i])) > 0.3
    ][:30]
    assert len(clustered_rids) == 30

    q_t = torch.from_numpy(vecs[clustered_rids])
    _, idx_fast_before = rq.search_asymmetric(q_t, topk=10, exact=False)

    # Replay all 30 clustered rows via update_row_wal
    replayed_blobs: list[bytes] = []
    codec = WAL_VEC_CODEC_EXRABITQ_4B if key_bits == 4 else WAL_VEC_CODEC_EXRABITQ_1B
    for rid in clustered_rids:
        c_row, blob = rq.export_row_wal(rid)
        assert c_row == codec
        replayed_blobs.append(blob)
        rq.update_row_wal(rid, codec, blob)

    # All 30 clustered rows must sit in CSR FastScan cluster blocks (NOT stranded in unclustered delta_ids!)
    for rid in clustered_rids:
        assert int(rq.ivf.doc_to_pos[rid]) >= 0
        assert rid not in rq.ivf.delta_ids

    # Query with the 30 replayed clustered rows' vectors: FastScan (exact=False) must match exact=True >= 98% R@10
    _, idx_exact = rq.search_asymmetric(q_t, topk=10, exact=True)
    _, idx_fast = rq.search_asymmetric(q_t, topk=10, exact=False)
    np.testing.assert_array_equal(idx_fast, idx_fast_before)

    hits = 0
    top1_hits = 0
    for qi, rid in enumerate(clustered_rids):
        if int(idx_fast[qi, 0]) == rid:
            top1_hits += 1
        hits += len(set(idx_exact[qi].tolist()) & set(idx_fast[qi].tolist()))
    r10 = hits / (len(clustered_rids) * 10)
    assert top1_hits == len(clustered_rids), f"FastScan missed replayed clustered rows at top-1: {top1_hits}/30"
    assert r10 >= 0.98, f"FastScan R@10 on replayed clustered residual WAL rows dropped to {r10:.4f}"

    # Also verify append_quantized_wal_batch with clustered residual blobs places them in CSR FastScan blocks
    rq.append_quantized_wal_batch(codec, replayed_blobs[:5])
    assert rq.n_entries == n_base + 5
    for new_rid in range(n_base, n_base + 5):
        assert int(rq.ivf.doc_to_pos[new_rid]) >= 0
        assert new_rid not in rq.ivf.delta_ids
    _, idx_after = rq.search_asymmetric(q_t[:5], topk=2, exact=False)
    for qi in range(5):
        top2 = set(idx_after[qi].tolist())
        assert (n_base + qi) in top2, f"Appended clustered WAL row {n_base + qi} missed by FastScan: {top2}"
