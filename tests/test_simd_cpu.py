"""Parity, edge-case, safety, and micro-benchmark tests for simeron_recall._simd_cpu."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
import subprocess
import sys
import time

import numpy as np
import pytest
import torch

from simeron_recall import _simd_cpu
from simeron_recall.lexbloom import ZeroPlaintextLexBloom
from simeron_recall.rabitq import ConformalRaBitQ


def test_native_simd_loaded_and_backend_valid():
    assert _simd_cpu.SIMD_BACKEND in ("avx512", "avx2", "neon", "c_scalar", "numpy")
    assert _simd_cpu.HAS_NATIVE_SIMD is True, f"Expected compiled C extension, got backend={_simd_cpu.SIMD_BACKEND}"


@pytest.mark.parametrize("d_key", [64, 128, 384, 768, 1024])
@pytest.mark.parametrize("n_rows", [0, 1, 7, 63, 64, 65, 5000])
def test_hamming_scan_topk_parity(d_key: int, n_rows: int):
    rng = np.random.default_rng(1000 + d_key + n_rows)
    row_bytes = d_key // 8
    db = rng.integers(0, 256, size=(n_rows, row_bytes), dtype=np.uint8)
    q = rng.integers(0, 256, size=(row_bytes,), dtype=np.uint8)

    for k_cand in (0, 1, 16, 128):
        d_c, i_c = _simd_cpu.hamming_scan_topk(db, q, k_cand)
        d_np, i_np = _simd_cpu._numpy_hamming_scan_topk(db, q, k_cand)
        np.testing.assert_array_equal(d_c, d_np)
        np.testing.assert_array_equal(i_c, i_np)
        assert d_c.dtype == np.uint16
        assert i_c.dtype == np.int64
        assert d_c.shape == (min(k_cand, n_rows),)

    if n_rows > 0:
        # Sparse active mask + all-False mask
        mask = rng.random(n_rows) < 0.35
        d_c, i_c = _simd_cpu.hamming_scan_topk(db, q, 64, active_mask=mask)
        d_np, i_np = _simd_cpu._numpy_hamming_scan_topk(db, q, 64, active_mask=mask)
        np.testing.assert_array_equal(d_c, d_np)
        np.testing.assert_array_equal(i_c, i_np)
        assert np.all(mask[i_c])

        empty_mask = np.zeros(n_rows, dtype=bool)
        d_e, i_e = _simd_cpu.hamming_scan_topk(db, q, 32, active_mask=empty_mask)
        assert d_e.size == 0 and i_e.size == 0


def test_hamming_scan_tie_breaking_and_odd_row_bytes():
    # Identical rows guarantee heavy ties -> must break strictly ascending by idx
    db = np.full((200, 19), 0xAA, dtype=np.uint8)
    db[150] = 0x55
    db[5] = 0xAB  # dist 1 from 0xAA
    db[3] = 0xAB  # dist 1 from 0xAA (lower idx)
    q = np.full((19,), 0xAA, dtype=np.uint8)
    d_c, i_c = _simd_cpu.hamming_scan_topk(db, q, 10)
    d_np, i_np = _simd_cpu._numpy_hamming_scan_topk(db, q, 10)
    np.testing.assert_array_equal(d_c, d_np)
    np.testing.assert_array_equal(i_c, i_np)
    # Rows 0,1,2,4,6,7,8,9,10,11 have dist 0 (rows 3 and 5 have dist 1)
    assert np.all(d_c == 0)
    np.testing.assert_array_equal(i_c, np.array([0, 1, 2, 4, 6, 7, 8, 9, 10, 11], dtype=np.int64))


@pytest.mark.parametrize("d_key", [64, 768, 1024])
@pytest.mark.parametrize("n_rows", [0, 1, 7, 63, 64, 65, 5000])
def test_hamming_scan_slices_topk_parity(d_key: int, n_rows: int):
    rng = np.random.default_rng(2000 + d_key + n_rows)
    row_bytes = d_key // 8
    full_db = rng.integers(0, 256, size=(n_rows, row_bytes), dtype=np.uint8)
    q = rng.integers(0, 256, size=(row_bytes,), dtype=np.uint8)

    # Permute rows into IVF clusters + delta buffer
    perm = rng.permutation(n_rows).astype(np.int32)
    n_delta = min(n_rows, max(0, n_rows // 10))
    n_ivf = n_rows - n_delta

    ivf_ids = perm[:n_ivf]
    ivf_db = np.ascontiguousarray(full_db[ivf_ids]) if n_ivf > 0 else np.zeros((0, row_bytes), dtype=np.uint8)
    delta_ids = perm[n_ivf:]
    delta_db = np.ascontiguousarray(full_db[delta_ids]) if n_delta > 0 else np.zeros((0, row_bytes), dtype=np.uint8)

    # Partition IVF into several slices (including empty slices)
    cuts = sorted(set([0, n_ivf] + [int(x) for x in rng.integers(0, max(1, n_ivf + 1), size=6)]))
    starts_all = np.asarray(cuts[:-1], dtype=np.int64)
    ends_all = np.asarray(cuts[1:], dtype=np.int64)

    # Full coverage slices + delta must match full brute-force hamming_scan_topk!
    d_sl, i_sl = _simd_cpu.hamming_scan_slices_topk(
        ivf_db, ivf_ids, starts_all, ends_all, q, 64,
        delta_db_u8=delta_db if n_delta > 0 else None,
        delta_doc_ids_i32=delta_ids if n_delta > 0 else None,
    )
    d_ref, i_ref = _simd_cpu.hamming_scan_topk(full_db, q, 64)
    np.testing.assert_array_equal(d_sl, d_ref)
    np.testing.assert_array_equal(i_sl, i_ref)

    # Subset of slices + empty slice + active_mask vs NumPy fallback
    if starts_all.size > 0:
        pick = np.arange(0, starts_all.size, 2)
        s_sub = np.concatenate([starts_all[pick], np.array([0], dtype=np.int64)])
        e_sub = np.concatenate([ends_all[pick], np.array([0], dtype=np.int64)])
    else:
        s_sub = np.zeros(0, dtype=np.int64)
        e_sub = np.zeros(0, dtype=np.int64)

    mask = (rng.random(n_rows) < 0.6) if n_rows > 0 else np.zeros(0, dtype=bool)
    d_c, i_c = _simd_cpu.hamming_scan_slices_topk(
        ivf_db, ivf_ids, s_sub, e_sub, q, 48,
        delta_db_u8=delta_db if n_delta > 0 else None,
        delta_doc_ids_i32=delta_ids if n_delta > 0 else None,
        active_mask=mask if n_rows > 0 else None,
    )
    d_np, i_np = _simd_cpu._numpy_hamming_scan_slices_topk(
        ivf_db, ivf_ids, s_sub, e_sub, q, 48,
        delta_db_u8=delta_db if n_delta > 0 else None,
        delta_doc_ids_i32=delta_ids if n_delta > 0 else None,
        active_mask=mask if n_rows > 0 else None,
    )
    np.testing.assert_array_equal(d_c, d_np)
    np.testing.assert_array_equal(i_c, i_np)
    if i_c.size > 0:
        assert np.all(mask[i_c])


def test_hamming_slices_delta_only_and_negative_ids():
    rng = np.random.default_rng(42)
    ivf_db = np.zeros((0, 96), dtype=np.uint8)
    ivf_ids = np.zeros(0, dtype=np.int32)
    starts = np.zeros(0, dtype=np.int64)
    ends = np.zeros(0, dtype=np.int64)
    delta_db = rng.integers(0, 256, size=(10, 96), dtype=np.uint8)
    delta_ids = np.array([-1, 0, 5, 2, -1, 9, 4, 1, 7, 3], dtype=np.int32)
    q = rng.integers(0, 256, size=(96,), dtype=np.uint8)
    mask = np.array([1, 1, 0, 1, 1, 1, 0, 1, 0, 1], dtype=np.uint8)

    d_c, i_c = _simd_cpu.hamming_scan_slices_topk(
        ivf_db, ivf_ids, starts, ends, q, 10,
        delta_db_u8=delta_db, delta_doc_ids_i32=delta_ids, active_mask=mask,
    )
    d_np, i_np = _simd_cpu._numpy_hamming_scan_slices_topk(
        ivf_db, ivf_ids, starts, ends, q, 10,
        delta_db_u8=delta_db, delta_doc_ids_i32=delta_ids, active_mask=mask,
    )
    np.testing.assert_array_equal(d_c, d_np)
    np.testing.assert_array_equal(i_c, i_np)
    assert -1 not in i_c and 2 not in i_c


@pytest.mark.parametrize("d_key", [64, 128, 768, 1024])
@pytest.mark.parametrize("n_rows", [1, 7, 63, 64, 65, 5000])
def test_rabitq4_score_candidates_parity_with_conformal_rabitq(d_key: int, n_rows: int):
    torch.manual_seed(3000 + d_key + n_rows)
    rng = np.random.default_rng(3000 + d_key + n_rows)

    keys = torch.randn(n_rows, d_key, dtype=torch.float32)
    mu = torch.zeros(d_key, dtype=torch.float32)
    pcs = torch.zeros((0, d_key), dtype=torch.float32)
    idx = ConformalRaBitQ(mu, pcs, d_key=d_key, key_bits=4, device="cpu")
    idx.add_batch(keys)

    # Erase a subset of rows
    n_erase = min(n_rows, max(1, n_rows // 10))
    erase_ids = rng.choice(n_rows, size=n_erase, replace=False)
    for eid in erase_ids.tolist():
        idx.erase_row(eid)

    q_raw = torch.randn(1, d_key, dtype=torch.float32)
    zq = idx._rotate_unit(q_raw)  # [1, d_key]

    k_cand = min(n_rows, 128)
    valid_cands = rng.integers(0, n_rows, size=(k_cand,), dtype=np.int64)
    cands = np.concatenate([valid_cands, np.array([-1, n_rows, n_rows + 5], dtype=np.int64)])

    # Reference 1: ConformalRaBitQ._score_candidates_rotated
    ref_scores, _ = idx._score_candidates_rotated(zq, cands[None, :], return_anchors=False)
    ref_scores = ref_scores[0]

    # Reference 2: pure-NumPy wrapper fallback
    assert idx.packed_4bit is not None and idx.alpha_f16 is not None
    alpha_f32 = idx.alpha_f16.astype(np.float32)
    np_scores = _simd_cpu._numpy_rabitq4_score_candidates(
        idx.packed_4bit, alpha_f32, zq[0], cands, idx.lim4, erased_mask=idx.erased_mask
    )

    # Native C SIMD kernel
    c_scores = _simd_cpu.rabitq4_score_candidates(
        idx.packed_4bit, alpha_f32, zq[0], cands, idx.lim4, erased_mask=idx.erased_mask
    )

    assert c_scores.dtype == np.float32
    assert c_scores.shape == cands.shape

    # Out-of-bounds and erased rows must be exactly -1e9f
    erased_or_oob = (cands < 0) | (cands >= n_rows)
    safe = np.where(erased_or_oob, 0, cands)
    erased_or_oob = erased_or_oob | idx.erased_mask[safe]
    np.testing.assert_array_equal(c_scores[erased_or_oob], np.full(int(erased_or_oob.sum()), -1e9, dtype=np.float32))

    active_pos = ~erased_or_oob
    if np.any(active_pos):
        max_err_ref = float(np.max(np.abs(c_scores[active_pos] - ref_scores[active_pos])))
        max_err_np = float(np.max(np.abs(c_scores[active_pos] - np_scores[active_pos])))
        assert max_err_ref < 1e-5, f"max_err vs ConformalRaBitQ = {max_err_ref}"
        assert max_err_np < 1e-5, f"max_err vs NumPy fallback = {max_err_np}"


def test_rabitq4_edge_cases_empty_and_large_dim():
    # n_rows == 0 and n_cand > 0 -> all -1e9
    p4_empty = np.zeros((0, 64), dtype=np.uint8)
    alpha_empty = np.zeros((0,), dtype=np.float32)
    zq = np.ones((128,), dtype=np.float32)
    cands = np.array([0, -1, 5], dtype=np.int64)
    sc = _simd_cpu.rabitq4_score_candidates(p4_empty, alpha_empty, zq, cands, 0.3)
    np.testing.assert_array_equal(sc, np.full(3, -1e9, dtype=np.float32))

    # n_cand == 0 -> empty float32
    sc0 = _simd_cpu.rabitq4_score_candidates(p4_empty, alpha_empty, zq, np.zeros(0, dtype=np.int64), 0.3)
    assert sc0.shape == (0,) and sc0.dtype == np.float32

    # d_half > 2048 exercises heap-allocated zq_split path in C
    rng = np.random.default_rng(99)
    d_half = 2304
    p4_big = rng.integers(0, 256, size=(12, d_half), dtype=np.uint8)
    alpha_big = rng.uniform(0.5, 2.0, size=(12,)).astype(np.float32)
    zq_big = rng.normal(size=(2 * d_half,)).astype(np.float32)
    zq_big /= np.linalg.norm(zq_big)
    cands_big = np.arange(12, dtype=np.int64)
    sc_c = _simd_cpu.rabitq4_score_candidates(p4_big, alpha_big, zq_big, cands_big, 3.5 / np.sqrt(2 * d_half))
    sc_np = _simd_cpu._numpy_rabitq4_score_candidates(p4_big, alpha_big, zq_big, cands_big, 3.5 / np.sqrt(2 * d_half))
    assert float(np.max(np.abs(sc_c - sc_np))) < 1e-5


@pytest.mark.parametrize("n_entries", [1, 7, 63, 64, 65, 128, 5000])
def test_lexbloom_bitsliced_scan_parity_with_lexbloom(n_entries: int):
    rng = np.random.default_rng(4000 + n_entries)
    vocab = [
        "invoice", "ledger", "payment", "vat", "aade", "mydata", "alpha", "beta",
        "gamma", "delta", "epsilon", "theta", "INV-2026-0042", "SKU-9918",
        "contract", "audit", "balance", "tax", "credit", "debit", "eu-central-1",
        "postgresql", "rabitq", "lexbloom", "simeron", "memory",
    ]
    docs = [
        " ".join(rng.choice(vocab, size=int(rng.integers(3, 8)), replace=False).tolist())
        + (f" DOC-{i}" if i % 17 == 0 else "")
        for i in range(n_entries)
    ]
    lb = ZeroPlaintextLexBloom(n_bits=1024, device="cpu")
    lb.add_batch(docs)
    assert lb._bitsliced_u64 is not None

    queries = [
        "invoice INV-2026-0042 ledger tax",
        "rabitq lexbloom simeron memory DOC-0",
        "completely_unseen_xyz_token_999",
    ]
    mask_cases: list[np.ndarray | None] = [
        None,
        rng.random(n_entries) < 0.55,
        np.zeros(n_entries, dtype=bool),
    ]

    for mask_np in mask_cases:
        mask_u64 = lb._pack_mask_u64(mask_np)
        for q in queries:
            prep = lb._prep_query_cpu(q)
            assert prep is not None
            bits_l, boosts, _ = prep
            tok_bits = np.asarray(bits_l, dtype=np.int32).reshape(-1)
            k_req = 32

            # Reference: ZeroPlaintextLexBloom._scan_bitsliced_cpu
            ref_scores, ref_idf, _ = lb._scan_bitsliced_cpu(bits_l, boosts, mask_np=mask_np, mask_u64=mask_u64)

            # Native C SIMD kernel
            c_idx, c_sc, c_idf = _simd_cpu.lexbloom_bitsliced_scan(
                lb._bitsliced_u64, n_entries, tok_bits, boosts, topk=k_req,
                active_mask_u64=mask_u64, active_mask_u8=mask_np,
            )
            # Pure-NumPy wrapper fallback
            np_idx, np_sc, np_idf = _simd_cpu._numpy_lexbloom_bitsliced_scan(
                lb._bitsliced_u64, n_entries, tok_bits, boosts, topk=k_req,
                active_mask_u64=mask_u64, active_mask_u8=mask_np,
            )

            assert float(np.max(np.abs(c_idf - ref_idf))) < 1e-5
            assert float(np.max(np.abs(c_idf - np_idf))) < 1e-5
            np.testing.assert_array_equal(c_idx, np_idx)
            if c_sc.size > 0:
                assert float(np.max(np.abs(c_sc - np_sc))) < 1e-5
                assert float(np.max(np.abs(c_sc - ref_scores[c_idx]))) < 1e-5

            # Verify exact top-k set optimality against full reference scores
            n_active = int(mask_np.sum()) if mask_np is not None else n_entries
            expected_len = min(k_req, n_active)
            assert c_idx.shape == (expected_len,)
            assert c_sc.shape == (expected_len,)
            if expected_len > 0:
                # Non-increasing scores
                assert np.all(c_sc[:-1] >= c_sc[1:] - 1e-7)
                if mask_np is not None:
                    assert np.all(mask_np[c_idx])
                # Every returned score >= max score outside returned set
                active_all = np.ones(n_entries, dtype=bool) if mask_np is None else mask_np.copy()
                active_all[c_idx] = False
                if np.any(active_all):
                    assert float(c_sc[-1]) >= float(ref_scores[active_all].max()) - 1e-5


def test_lexbloom_edge_cases_and_dirty_padding_bits():
    # n_entries == 0
    bs_empty = np.zeros((256, 0), dtype=np.uint64)
    tb = np.array([1, 2, 3, 4], dtype=np.int32)
    boosts = np.array([1.8], dtype=np.float32)
    ti, ts, ridf = _simd_cpu.lexbloom_bitsliced_scan(bs_empty, 0, tb, boosts, topk=10)
    assert ti.size == 0 and ts.size == 0
    np.testing.assert_allclose(ridf, np.array([0.18], dtype=np.float32), atol=1e-6)

    # n_entries == 65 with DIRTY bits in padding bits 65..127 of word 1!
    n_entries = 65
    bs = np.zeros((256, 2), dtype=np.uint64)
    # Set bit for doc 0 and doc 64, AND dirty bits 65..127 in word 1
    for b in (10, 20, 30, 40):
        bs[b, 0] = np.uint64(1)  # doc 0
        bs[b, 1] = np.uint64(1) | (np.uint64(0xFFFFFFFFFFFFFFFE))  # doc 64 + dirty padding
    tb = np.array([10, 20, 30, 40], dtype=np.int32)
    boosts = np.array([1.0], dtype=np.float32)

    ti_c, ts_c, idf_c = _simd_cpu.lexbloom_bitsliced_scan(bs, n_entries, tb, boosts, topk=10)
    ti_np, ts_np, idf_np = _simd_cpu._numpy_lexbloom_bitsliced_scan(bs, n_entries, tb, boosts, topk=10)
    np.testing.assert_array_equal(ti_c, ti_np)
    np.testing.assert_allclose(ts_c, ts_np, atol=1e-6)
    np.testing.assert_allclose(idf_c, idf_np, atol=1e-6)
    # Exact df must be 2 (docs 0 and 64), NOT 65!
    expected_idf = np.float32(max(np.log(66.0) - np.log(3.0), 0.1))
    np.testing.assert_allclose(idf_c, np.array([expected_idf], dtype=np.float32), atol=1e-5)
    assert set(ti_c[:2].tolist()) == {0, 64}
    assert np.all(ti_c < n_entries)

    # Mask u8 only (no u64) and Mask u64 only (no u8)
    m_u8 = np.ones(n_entries, dtype=np.uint8)
    m_u8[0] = 0
    m_u64 = np.array([~np.uint64(1), np.uint64(1)], dtype=np.uint64)
    ti_u8, ts_u8, _ = _simd_cpu.lexbloom_bitsliced_scan(bs, n_entries, tb, boosts, topk=5, active_mask_u8=m_u8)
    ti_u64, ts_u64, _ = _simd_cpu.lexbloom_bitsliced_scan(bs, n_entries, tb, boosts, topk=5, active_mask_u64=m_u64)
    np.testing.assert_array_equal(ti_u8, ti_u64)
    np.testing.assert_allclose(ts_u8, ts_u64, atol=1e-6)
    assert 0 not in ti_u8 and ti_u8[0] == 64

    # n_tokens == 0
    ti0, ts0, idf0 = _simd_cpu.lexbloom_bitsliced_scan(
        bs, n_entries, np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float32), topk=5
    )
    np.testing.assert_array_equal(ti0, np.array([0, 1, 2, 3, 4], dtype=np.int64))
    np.testing.assert_array_equal(ts0, np.zeros(5, dtype=np.float32))
    assert idf0.size == 0


def test_c_extension_bounds_validation():
    from simeron_recall import _fast_cpu

    # Out-of-range bit index in lexbloom_bitsliced_scan
    bs = np.zeros((256, 2), dtype=np.uint64)
    with pytest.raises(ValueError):
        _fast_cpu.lexbloom_bitsliced_scan(
            bs, 256, 2, 65, np.array([0, 1, 2, 256], dtype=np.int32),
            np.array([1.0], dtype=np.float32), 1, None, None, 10,
        )
    with pytest.raises(ValueError):
        _fast_cpu.lexbloom_bitsliced_scan(
            bs, 256, 2, 65, np.array([-1, 1, 2, 3], dtype=np.int32),
            np.array([1.0], dtype=np.float32), 1, None, None, 10,
        )

    # Out-of-bounds slice range in hamming_scan_slices_topk
    ivf_db = np.zeros((10, 16), dtype=np.uint8)
    ivf_ids = np.arange(10, dtype=np.int32)
    q = np.zeros(16, dtype=np.uint8)
    with pytest.raises(ValueError):
        _fast_cpu.hamming_scan_slices_topk(
            ivf_db, ivf_ids, np.array([0], dtype=np.int64), np.array([11], dtype=np.int64),
            1, 16, q, 5, None, None, 0, None,
        )

    # Truncated buffer in hamming_scan_topk
    with pytest.raises(ValueError):
        _fast_cpu.hamming_scan_topk(np.zeros(10, dtype=np.uint8), 10, 16, q, 5, None)

    # Truncated buffer in rabitq4_score_candidates
    with pytest.raises(ValueError):
        _fast_cpu.rabitq4_score_candidates(
            np.zeros((2, 8), dtype=np.uint8), 2, 8,
            np.ones(1, dtype=np.float32),  # too short!
            np.ones(16, dtype=np.float32),
            np.array([0], dtype=np.int64), 1, 0.5, None,
        )


def test_env_escape_hatch_simeron_no_c_ext():
    env = os.environ.copy()
    env["SIMERON_NO_C_EXT"] = "1"
    code = (
        "import numpy as np; from simeron_recall import _simd_cpu; "
        "assert _simd_cpu.HAS_NATIVE_SIMD is False; "
        "assert _simd_cpu.SIMD_BACKEND == 'numpy'; "
        "db = np.zeros((16, 16), dtype=np.uint8); q = np.zeros(16, dtype=np.uint8); "
        "d, i = _simd_cpu.hamming_scan_topk(db, q, 4); "
        "assert d.shape == (4,) and i.tolist() == [0, 1, 2, 3]; "
        "print('ESCAPE_HATCH_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert "ESCAPE_HATCH_OK" in proc.stdout


def test_multithreaded_gil_release_determinism():
    rng = np.random.default_rng(777)
    n_rows = 4096
    db = rng.integers(0, 256, size=(n_rows, 128), dtype=np.uint8)
    q = rng.integers(0, 256, size=(128,), dtype=np.uint8)
    p4 = rng.integers(0, 256, size=(n_rows, 512), dtype=np.uint8)
    alpha = rng.uniform(0.5, 2.0, size=(n_rows,)).astype(np.float32)
    zq = rng.normal(size=(1024,)).astype(np.float32)
    cands = rng.integers(0, n_rows, size=(256,), dtype=np.int64)

    ref_d, ref_i = _simd_cpu.hamming_scan_topk(db, q, 64)
    ref_sc = _simd_cpu.rabitq4_score_candidates(p4, alpha, zq, cands, 3.5 / 32.0)

    def _worker(_):
        d, i = _simd_cpu.hamming_scan_topk(db, q, 64)
        sc = _simd_cpu.rabitq4_score_candidates(p4, alpha, zq, cands, 3.5 / 32.0)
        np.testing.assert_array_equal(d, ref_d)
        np.testing.assert_array_equal(i, ref_i)
        np.testing.assert_array_equal(sc, ref_sc)
        return True

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert all(pool.map(_worker, range(16)))


def test_microbenchmark_50k_d1024():
    """Micro-benchmark all 4 kernels at N=50,000, d=1024 (native C SIMD vs pure-NumPy fallback)."""
    rng = np.random.default_rng(2026)
    N = 50_000
    d_key = 1024
    row_bytes = d_key // 8
    d_half = d_key // 2
    k_cand = 2048

    db = rng.integers(0, 256, size=(N, row_bytes), dtype=np.uint8)
    q = rng.integers(0, 256, size=(row_bytes,), dtype=np.uint8)

    # IVF slices: 128 clusters, scan 12 slices (~4,700 rows) + 256 delta rows
    ivf_ids = np.arange(N, dtype=np.int32)
    starts = np.arange(0, 12 * 390, 390, dtype=np.int64)
    ends = starts + 390
    delta_db = rng.integers(0, 256, size=(256, row_bytes), dtype=np.uint8)
    delta_ids = np.arange(N - 256, N, dtype=np.int32)

    # RaBitQ4 candidates (2048)
    p4 = rng.integers(0, 256, size=(N, d_half), dtype=np.uint8)
    alpha = rng.uniform(0.5, 2.0, size=(N,)).astype(np.float32)
    zq = rng.normal(size=(d_key,)).astype(np.float32)
    zq /= np.linalg.norm(zq)
    lim4 = 3.5 / np.sqrt(float(d_key))

    # LexBloom bit-sliced (N=50,000, 1024 bits, ~15% bit density -> ~0.05% 4-bit hit rate)
    n_words = (N + 63) // 64
    # Generate sparse realistic bit-sliced Bloom table (~15% fill per bit)
    raw_bits = (rng.random((1024, n_words * 64)) < 0.15).astype(np.uint8)
    bs_u64 = np.ascontiguousarray(np.packbits(raw_bits, axis=1, bitorder="little")).view("<u8").astype(np.uint64)
    tok_bits = rng.integers(0, 1024, size=(16, 4), dtype=np.int32)
    boosts = np.ones(16, dtype=np.float32)

    def _bench(fn, n_warm: int = 3, n_rep: int = 15) -> float:
        for _ in range(n_warm):
            fn()
        times = []
        for _ in range(n_rep):
            t0 = time.perf_counter()
            fn()
            times.append((time.perf_counter() - t0) * 1000.0)
        return float(np.median(times))

    # Verify parity on the 50k workload too
    d_c, i_c = _simd_cpu.hamming_scan_topk(db, q, k_cand)
    d_np, i_np = _simd_cpu._numpy_hamming_scan_topk(db, q, k_cand)
    np.testing.assert_array_equal(d_c, d_np)
    np.testing.assert_array_equal(i_c, i_np)

    t_ham_c = _bench(lambda: _simd_cpu.hamming_scan_topk(db, q, k_cand))
    t_ham_np = _bench(lambda: _simd_cpu._numpy_hamming_scan_topk(db, q, k_cand))

    t_sl_c = _bench(lambda: _simd_cpu.hamming_scan_slices_topk(db, ivf_ids, starts, ends, q, 256, delta_db, delta_ids))
    t_sl_np = _bench(lambda: _simd_cpu._numpy_hamming_scan_slices_topk(db, ivf_ids, starts, ends, q, 256, delta_db, delta_ids))

    t_r4_c = _bench(lambda: _simd_cpu.rabitq4_score_candidates(p4, alpha, zq, i_c, lim4))
    t_r4_np = _bench(lambda: _simd_cpu._numpy_rabitq4_score_candidates(p4, alpha, zq, i_c, lim4))

    t_lb_c = _bench(lambda: _simd_cpu.lexbloom_bitsliced_scan(bs_u64, N, tok_bits, boosts, topk=64))
    t_lb_np = _bench(lambda: _simd_cpu._numpy_lexbloom_bitsliced_scan(bs_u64, N, tok_bits, boosts, topk=64))

    print(f"\n[SIMD Micro-Benchmark N={N:,}, d={d_key}, backend={_simd_cpu.SIMD_BACKEND}, threads={_simd_cpu.get_num_threads()}]")
    print(f"  hamming_scan_topk (k={k_cand}):      C={t_ham_c:.3f} ms | NumPy={t_ham_np:.3f} ms | speedup={t_ham_np / max(t_ham_c, 1e-6):.2f}x")
    print(f"  hamming_scan_slices_topk (~5k rows): C={t_sl_c:.3f} ms | NumPy={t_sl_np:.3f} ms | speedup={t_sl_np / max(t_sl_c, 1e-6):.2f}x")
    print(f"  rabitq4_score_candidates (k={k_cand}): C={t_r4_c:.3f} ms | NumPy={t_r4_np:.3f} ms | speedup={t_r4_np / max(t_r4_c, 1e-6):.2f}x")
    print(f"  lexbloom_bitsliced_scan (16 toks):   C={t_lb_c:.3f} ms | NumPy={t_lb_np:.3f} ms | speedup={t_lb_np / max(t_lb_c, 1e-6):.2f}x")


def test_thread_count_api_and_multithread_parity():
    prev_t = _simd_cpu.get_num_threads()
    assert 1 <= prev_t <= 32
    with pytest.raises(ValueError):
        _simd_cpu.set_num_threads(0)
    with pytest.raises(ValueError):
        _simd_cpu.set_num_threads(-3)
    with pytest.raises(ValueError):
        _simd_cpu.set_num_threads(33)

    rng = np.random.default_rng(20261231)
    n_rows = 12_503  # odd count, > 4096 to force multi-threaded paths
    d_key = 1024
    row_bytes = d_key // 8
    d_half = d_key // 2

    db = rng.integers(0, 256, size=(n_rows, row_bytes), dtype=np.uint8)
    q = rng.integers(0, 256, size=(row_bytes,), dtype=np.uint8)
    mask = rng.random(n_rows) < 0.7

    # Skewed IVF slices (one huge cluster + many tiny clusters + empty slices + delta)
    perm = rng.permutation(n_rows).astype(np.int32)
    n_delta = 317
    n_ivf = n_rows - n_delta
    ivf_ids = perm[:n_ivf]
    ivf_db = np.ascontiguousarray(db[ivf_ids])
    delta_ids = perm[n_ivf:]
    delta_db = np.ascontiguousarray(db[delta_ids])
    starts = np.array([0, 0, 1, 5000, 5000, 5005, 8100], dtype=np.int64)
    ends = np.array([0, 1, 5000, 5000, 5005, 8100, n_ivf], dtype=np.int64)

    p4 = rng.integers(0, 256, size=(n_rows, d_half), dtype=np.uint8)
    alpha4 = rng.uniform(0.5, 2.0, size=(n_rows,)).astype(np.float32)
    alpha1 = rng.uniform(0.2, 1.5, size=(n_rows,)).astype(np.float32)
    alpha1[7] = 65504.0  # erased / zero-norm sentinel
    alpha1[13] = 0.0     # tiny clamp sentinel
    erased = rng.random(n_rows) < 0.05
    zq = rng.normal(size=(d_key,)).astype(np.float32)
    zq /= np.linalg.norm(zq)
    cands = np.concatenate([rng.integers(0, n_rows, size=(600,), dtype=np.int64), np.array([-1, 7, 13, n_rows], dtype=np.int64)])

    # Bit-sliced LexBloom with > 2 chunks (n_entries=12503 -> 196 words -> 4 chunks) + dirty tail bits!
    n_words = (n_rows + 63) // 64
    raw_bits = (rng.random((256, n_words * 64)) < 0.14).astype(np.uint8)
    raw_bits[:, n_rows:] = 1  # dirty padding bits beyond n_rows!
    bs_u64 = np.ascontiguousarray(np.packbits(raw_bits, axis=1, bitorder="little")).view("<u8").astype(np.uint64)
    tok_bits_multi = rng.integers(0, 256, size=(10, 4), dtype=np.int32)
    boosts_multi = rng.uniform(0.8, 2.5, size=(10,)).astype(np.float32)
    code_mask = (rng.random(10) < 0.3).astype(np.uint8)
    tok_bits_one = tok_bits_multi[:1].copy()
    boosts_one = boosts_multi[:1].copy()
    # Sparse token (0 hits -> tests zero-row top-up with O(k_use) memory)
    bs_sparse = np.zeros((256, n_words), dtype=np.uint64)
    for b in (3, 7, 11, 15):
        bs_sparse[b, 0] |= np.uint64(1 << 5)
        bs_sparse[b, n_words - 1] |= np.uint64(1 << 1)
    tb_sparse = np.array([[3, 7, 11, 15]], dtype=np.int32)

    # matvec & matvec_topk
    mat = rng.normal(size=(512, 512)).astype(np.float32)
    vec = rng.normal(size=(512,)).astype(np.float32)
    dead = rng.random(512) < 0.15

    # Pure-NumPy references
    ref_hd, ref_hi = _simd_cpu._numpy_hamming_scan_topk(db, q, 128, active_mask=mask)
    ref_sd, ref_si = _simd_cpu._numpy_hamming_scan_slices_topk(
        ivf_db, ivf_ids, starts, ends, q, 128, delta_db_u8=delta_db, delta_doc_ids_i32=delta_ids, active_mask=mask
    )
    ref_r4 = _simd_cpu._numpy_rabitq4_score_candidates(p4, alpha4, zq, cands, 3.5 / np.sqrt(d_key), erased_mask=erased)
    ref_r1 = _simd_cpu._numpy_rabitq1_score_candidates(db, alpha1, zq, cands, erased_mask=erased)
    ref_li, ref_ls, ref_lidf = _simd_cpu._numpy_lexbloom_bitsliced_scan(
        bs_u64, n_rows, tok_bits_multi, boosts_multi, topk=64, active_mask_u8=mask
    )
    ref_li1, ref_ls1, ref_lidf1 = _simd_cpu._numpy_lexbloom_bitsliced_scan(
        bs_u64, n_rows, tok_bits_one, boosts_one, topk=32, active_mask_u8=mask
    )
    ref_sp_i, ref_sp_s, ref_sp_idf = _simd_cpu._numpy_lexbloom_bitsliced_scan(
        bs_sparse, n_rows, tb_sparse, np.array([1.5], dtype=np.float32), topk=20, active_mask_u8=mask
    )
    ref_sw, ref_sc, ref_hc = _simd_cpu._numpy_lexbloom_score_candidates_split(
        bs_u64, n_rows, tok_bits_multi, ref_lidf, code_mask, cands
    )
    ref_mv = _simd_cpu._numpy_matvec_f32(mat, vec)
    ref_mvs, ref_mvi = _simd_cpu._numpy_matvec_topk_f32(mat, vec, 48, dead_mask=dead)

    try:
        for nt in (1, 2, 4, 8):
            assert _simd_cpu.set_num_threads(nt) == nt
            assert _simd_cpu.get_num_threads() == nt

            hd, hi = _simd_cpu.hamming_scan_topk(db, q, 128, active_mask=mask)
            np.testing.assert_array_equal(hd, ref_hd)
            np.testing.assert_array_equal(hi, ref_hi)

            sd, si = _simd_cpu.hamming_scan_slices_topk(
                ivf_db, ivf_ids, starts, ends, q, 128,
                delta_db_u8=delta_db, delta_doc_ids_i32=delta_ids, active_mask=mask,
            )
            np.testing.assert_array_equal(sd, ref_sd)
            np.testing.assert_array_equal(si, ref_si)

            r4 = _simd_cpu.rabitq4_score_candidates(p4, alpha4, zq, cands, 3.5 / np.sqrt(d_key), erased_mask=erased)
            np.testing.assert_allclose(r4, ref_r4, atol=1e-5, rtol=1e-5)

            r1 = _simd_cpu.rabitq1_score_candidates(db, alpha1, zq, cands, erased_mask=erased)
            np.testing.assert_allclose(r1, ref_r1, atol=1e-5, rtol=1e-5)

            li, ls, lidf = _simd_cpu.lexbloom_bitsliced_scan(
                bs_u64, n_rows, tok_bits_multi, boosts_multi, topk=64, active_mask_u8=mask
            )
            np.testing.assert_array_equal(li, ref_li)
            np.testing.assert_allclose(ls, ref_ls, atol=1e-6)
            np.testing.assert_allclose(lidf, ref_lidf, atol=1e-6)

            li1, ls1, lidf1 = _simd_cpu.lexbloom_bitsliced_scan(
                bs_u64, n_rows, tok_bits_one, boosts_one, topk=32, active_mask_u8=mask
            )
            np.testing.assert_array_equal(li1, ref_li1)
            np.testing.assert_allclose(ls1, ref_ls1, atol=1e-6)
            np.testing.assert_allclose(lidf1, ref_lidf1, atol=1e-6)

            sp_i, sp_s, sp_idf = _simd_cpu.lexbloom_bitsliced_scan(
                bs_sparse, n_rows, tb_sparse, np.array([1.5], dtype=np.float32), topk=20, active_mask_u8=mask
            )
            np.testing.assert_array_equal(sp_i, ref_sp_i)
            np.testing.assert_allclose(sp_s, ref_sp_s, atol=1e-6)
            np.testing.assert_allclose(sp_idf, ref_sp_idf, atol=1e-6)

            sw, sc, hc = _simd_cpu.lexbloom_score_candidates_split(
                bs_u64, n_rows, tok_bits_multi, ref_lidf, code_mask, cands
            )
            assert hc == ref_hc
            np.testing.assert_allclose(sw, ref_sw, atol=1e-6)
            np.testing.assert_allclose(sc, ref_sc, atol=1e-6)

            mv = _simd_cpu.matvec_f32(mat, vec)
            np.testing.assert_allclose(mv, ref_mv, atol=1e-4, rtol=1e-5)

            mvs, mvi = _simd_cpu.matvec_topk_f32(mat, vec, 48, dead_mask=dead)
            np.testing.assert_array_equal(mvi, ref_mvi)
            np.testing.assert_allclose(mvs, ref_mvs, atol=1e-4, rtol=1e-5)
    finally:
        _simd_cpu.set_num_threads(prev_t)


def test_concurrent_python_callers_with_pool_contention():
    """Verify zero deadlock/race when 8 Python threads hammer parallel C kernels simultaneously."""
    rng = np.random.default_rng(9001)
    n_rows = 10_000
    db = rng.integers(0, 256, size=(n_rows, 128), dtype=np.uint8)
    q = rng.integers(0, 256, size=(128,), dtype=np.uint8)
    p4 = rng.integers(0, 256, size=(n_rows, 512), dtype=np.uint8)
    alpha = rng.uniform(0.5, 2.0, size=(n_rows,)).astype(np.float32)
    zq = rng.normal(size=(1024,)).astype(np.float32)
    cands = rng.integers(0, n_rows, size=(512,), dtype=np.int64)
    mat = rng.normal(size=(512, 512)).astype(np.float32)
    vec = rng.normal(size=(512,)).astype(np.float32)
    n_words = (n_rows + 63) // 64
    raw_bits = (rng.random((128, n_words * 64)) < 0.12).astype(np.uint8)
    bs_u64 = np.ascontiguousarray(np.packbits(raw_bits, axis=1, bitorder="little")).view("<u8").astype(np.uint64)
    tb = rng.integers(0, 128, size=(8, 4), dtype=np.int32)
    boosts = np.ones(8, dtype=np.float32)

    ref_d, ref_i = _simd_cpu.hamming_scan_topk(db, q, 64)
    ref_r4 = _simd_cpu.rabitq4_score_candidates(p4, alpha, zq, cands, 3.5 / 32.0)
    ref_r1 = _simd_cpu.rabitq1_score_candidates(db, alpha, zq, cands)
    ref_li, ref_ls, _ = _simd_cpu.lexbloom_bitsliced_scan(bs_u64, n_rows, tb, boosts, topk=32)
    ref_mvs, ref_mvi = _simd_cpu.matvec_topk_f32(mat, vec, 32)

    prev_t = _simd_cpu.get_num_threads()
    _simd_cpu.set_num_threads(4)
    try:
        def _worker(wi: int):
            for rep in range(6):
                if (wi + rep) % 7 == 0:
                    _simd_cpu.set_num_threads(2 if (rep % 2 == 0) else 6)
                d, i = _simd_cpu.hamming_scan_topk(db, q, 64)
                r4 = _simd_cpu.rabitq4_score_candidates(p4, alpha, zq, cands, 3.5 / 32.0)
                r1 = _simd_cpu.rabitq1_score_candidates(db, alpha, zq, cands)
                li, ls, _ = _simd_cpu.lexbloom_bitsliced_scan(bs_u64, n_rows, tb, boosts, topk=32)
                mvs, mvi = _simd_cpu.matvec_topk_f32(mat, vec, 32)
                np.testing.assert_array_equal(d, ref_d)
                np.testing.assert_array_equal(i, ref_i)
                np.testing.assert_array_equal(r4, ref_r4)
                np.testing.assert_array_equal(r1, ref_r1)
                np.testing.assert_array_equal(li, ref_li)
                np.testing.assert_array_equal(ls, ref_ls)
                np.testing.assert_array_equal(mvi, ref_mvi)
                np.testing.assert_array_equal(mvs, ref_mvs)
            return True

        with ThreadPoolExecutor(max_workers=8) as pool:
            assert all(pool.map(_worker, range(8)))
    finally:
        _simd_cpu.set_num_threads(prev_t)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="POSIX fork() not available on this platform")
def test_posix_fork_safety():
    """Verify pthread_atfork resets pool cleanly in forked child with zero hangs."""
    code = (
        "import os, numpy as np\n"
        "from simeron_recall import _simd_cpu\n"
        "_simd_cpu.set_num_threads(4)\n"
        "rng = np.random.default_rng(123)\n"
        "db = rng.integers(0, 256, size=(8192, 128), dtype=np.uint8)\n"
        "q = rng.integers(0, 256, size=(128,), dtype=np.uint8)\n"
        "d0, i0 = _simd_cpu.hamming_scan_topk(db, q, 32)\n"
        "pid = os.fork()\n"
        "if pid == 0:\n"
        "    d1, i1 = _simd_cpu.hamming_scan_topk(db, q, 32)\n"
        "    assert np.array_equal(d0, d1) and np.array_equal(i0, i1)\n"
        "    os._exit(0)\n"
        "_, status = os.waitpid(pid, 0)\n"
        "assert status == 0\n"
        "d2, i2 = _simd_cpu.hamming_scan_topk(db, q, 32)\n"
        "assert np.array_equal(d0, d2) and np.array_equal(i0, i2)\n"
        "print('FORK_SAFE_OK')\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30, check=True)
    assert "FORK_SAFE_OK" in proc.stdout


def test_r1_zero_dim_overflow_guards_and_unaligned_buffers():
    """Regression for R1-C1/C4/C5: row_bytes=0, dim=0, unaligned memoryviews, and bad shapes."""
    from simeron_recall import _fast_cpu

    # 1. Zero-width row_bytes / dim must NEVER allocate O(n_rows) or accept huge n_rows blindly
    d_b, i_b = _fast_cpu.hamming_scan_topk(b"", 5000, 0, b"", 16, None)
    assert len(d_b) == 16 * 2 and len(i_b) == 16 * 8
    d_arr = np.frombuffer(d_b, dtype=np.uint16)
    i_arr = np.frombuffer(i_b, dtype=np.int64)
    np.testing.assert_array_equal(d_arr, np.zeros(16, dtype=np.uint16))
    np.testing.assert_array_equal(i_arr, np.arange(16, dtype=np.int64))

    # Zero-width slices
    ivf_ids = np.arange(20, dtype=np.int32)
    starts = np.array([0, 10], dtype=np.int64)
    ends = np.array([10, 20], dtype=np.int64)
    sd_b, si_b = _fast_cpu.hamming_scan_slices_topk(
        b"", ivf_ids, starts, ends, 2, 0, b"", 8, None, None, 0, None
    )
    np.testing.assert_array_equal(np.frombuffer(sd_b, dtype=np.uint16), np.zeros(8, dtype=np.uint16))
    np.testing.assert_array_equal(np.frombuffer(si_b, dtype=np.int64), np.arange(8, dtype=np.int64))

    # Zero-dim matvec and matvec_topk
    mv_b = _fast_cpu.matvec_f32(b"", 64, 0, b"")
    np.testing.assert_array_equal(np.frombuffer(mv_b, dtype=np.float32), np.zeros(64, dtype=np.float32))
    mvs_b, mvi_b = _fast_cpu.matvec_topk_f32(b"", 64, 0, b"", 10, None)
    np.testing.assert_array_equal(np.frombuffer(mvs_b, dtype=np.float32), np.zeros(10, dtype=np.float32))
    np.testing.assert_array_equal(np.frombuffer(mvi_b, dtype=np.int64), np.arange(10, dtype=np.int64))

    # 2. Unaligned memoryview slices (1-byte offset) must work without SIGBUS or UB
    rng = np.random.default_rng(42)
    mat = rng.normal(size=(32, 48)).astype(np.float32)
    vec = rng.normal(size=(48,)).astype(np.float32)
    raw_mat = bytearray(1 + mat.nbytes)
    raw_mat[1:] = mat.tobytes()
    raw_vec = bytearray(1 + vec.nbytes)
    raw_vec[1:] = vec.tobytes()
    unaligned_mat = memoryview(raw_mat)[1:]
    unaligned_vec = memoryview(raw_vec)[1:]

    out_mv = np.frombuffer(_fast_cpu.matvec_f32(unaligned_mat, 32, 48, unaligned_vec), dtype=np.float32)
    np.testing.assert_allclose(out_mv, mat @ vec, atol=1e-4, rtol=1e-5)

    out_s, out_i = _fast_cpu.matvec_topk_f32(unaligned_mat, 32, 48, unaligned_vec, 8, None)
    ref_s, ref_i = _simd_cpu._numpy_matvec_topk_f32(mat, vec, 8)
    np.testing.assert_array_equal(np.frombuffer(out_i, dtype=np.int64), ref_i)
    np.testing.assert_allclose(np.frombuffer(out_s, dtype=np.float32), ref_s, atol=1e-4, rtol=1e-5)

    # 3. Strict shape validation in _simd_cpu wrappers (no silent tail truncation)
    with pytest.raises(ValueError):
        _simd_cpu.hamming_scan_topk(np.zeros((10, 16), dtype=np.uint8), np.zeros(16, dtype=np.uint8), 5, active_mask=np.ones(8, dtype=bool))
    with pytest.raises(ValueError):
        _simd_cpu.matvec_f32(np.zeros((8, 16), dtype=np.float32), np.zeros(12, dtype=np.float32))
    with pytest.raises(ValueError):
        _simd_cpu.matvec_topk_f32(np.zeros((8, 16), dtype=np.float32), np.zeros(16, dtype=np.float32), 4, dead_mask=np.zeros(5, dtype=bool))


def test_r1_bool_mask_normalization_prevents_256_wrap():
    """Regression for R1-H3: int32([0, 0, 0, 256]) must evaluate truthy, never wrap to uint8(0)."""
    rng = np.random.default_rng(77)
    n_rows = 16
    db = rng.integers(0, 256, size=(n_rows, 16), dtype=np.uint8)
    q = rng.integers(0, 256, size=(16,), dtype=np.uint8)
    p4 = rng.integers(0, 256, size=(n_rows, 64), dtype=np.uint8)
    alpha = np.ones(n_rows, dtype=np.float32)
    zq = rng.normal(size=(128,)).astype(np.float32)
    cands = np.arange(n_rows, dtype=np.int64)

    # Row 3 has value 256 (truthy in Python/NumPy, but uint8(256) == 0!)
    int_mask = np.zeros(n_rows, dtype=np.int32)
    int_mask[3] = 256

    d, i = _simd_cpu.hamming_scan_topk(db, q, 4, active_mask=int_mask)
    assert i.tolist() == [3]

    # Erased mask with 256 at row 3 MUST erase row 3 (-1e9 sentinel)
    r4 = _simd_cpu.rabitq4_score_candidates(p4, alpha, zq, cands, 3.5 / np.sqrt(128.0), erased_mask=int_mask)
    assert r4[3] == np.float32(-1e9) and r4[0] > -1e8
    r1 = _simd_cpu.rabitq1_score_candidates(db, alpha, zq, cands, erased_mask=int_mask)
    assert r1[3] == np.float32(-1e9) and r1[0] > -1e8

    # Dead mask with 256 at row 3 MUST exclude cluster 3
    mat = np.eye(n_rows, dtype=np.float32)
    vec = np.zeros(n_rows, dtype=np.float32)
    vec[3] = 100.0
    mvs, mvi = _simd_cpu.matvec_topk_f32(mat, vec, 4, dead_mask=int_mask)
    assert 3 not in mvi.tolist()


def test_r1_rabitq_bf16_autograd_and_ivf_nan_dead_mask():
    """Regression for R1-H1/H2/H5: bfloat16 & requires_grad in ConformalRaBitQ, NaN+dead_mask in IVF."""
    import torch
    from simeron_recall.rabitq import ConformalRaBitQ
    from simeron_recall.ivf import IVFRaBitQIndex

    torch.manual_seed(7)
    mu = torch.randn(128) * 0.2
    pcs = torch.randn(2, 128) * 0.1
    rq4 = ConformalRaBitQ(mu, pcs, d_key=128, key_bits=4, seed=11)
    rq1 = ConformalRaBitQ(mu, pcs, d_key=128, key_bits=1, seed=11)

    keys_bf16 = torch.randn(32, 128, dtype=torch.bfloat16)
    rq4.add_batch(keys_bf16)
    rq1.add_batch(keys_bf16)

    q_bf16 = torch.randn(1, 128, dtype=torch.bfloat16)
    q_grad = torch.randn(1, 128, dtype=torch.float32, requires_grad=True)

    # bfloat16 and requires_grad must both work cleanly without crashing in search_asymmetric & score_candidates
    s4_bf16, i4_bf16 = rq4.search_asymmetric(q_bf16, topk=4)
    assert s4_bf16.shape == (1, 4) and i4_bf16.shape == (1, 4)
    s1_grad, i1_grad = rq1.search_asymmetric(q_grad, topk=4)
    assert s1_grad.shape == (1, 4) and i1_grad.shape == (1, 4)
    sc4, _ = rq4.score_candidates(q_bf16, np.array([[0, 1, 2]], dtype=np.int64))
    sc1, _ = rq1.score_candidates(q_grad, np.array([[0, 1, 2]], dtype=np.int64))
    assert sc4.shape == (1, 3) and sc1.shape == (1, 3)

    # Rebinding mu_key must automatically resync cached numpy copy
    before = rq4._rotate_unit(q_grad.detach())
    rq4.mu_key = rq4.mu_key + 10.0
    after = rq4._rotate_unit(q_grad.detach())
    assert not np.allclose(before, after)

    # Also verify _ensure_dev_proj respects mu_key rebind
    rq4._ensure_dev_proj()
    rq4.mu_key = torch.zeros(128)
    assert rq4._mu_dev is None and float(np.max(np.abs(rq4._mu_np))) == 0.0

    # IVF probe_clusters with NaN/Inf queries and dead clusters must NEVER return dead clusters
    nlist, d = 16, 32
    centroids = torch.randn(nlist, d)
    centroids = centroids / centroids.norm(dim=-1, keepdim=True)
    live_ids = [1, 4, 7, 11, 14]
    dead_set = set(range(nlist)) - set(live_ids)
    # Zero out dead centroids (exactly how GDPR empty-cluster zeroing works)
    centroids_np = centroids.numpy().astype(np.float16)
    for cid in dead_set:
        centroids_np[cid] = 0.0
    doc_clusters = np.array([c for c in live_ids for _ in range(3)], dtype=np.uint16)
    ivf = IVFRaBitQIndex(
        d_key=d,
        centroids_f16=centroids_np,
        doc_clusters=doc_clusters,
        nprobe=3,
        seed=5,
    )

    # Test 1D NaN query, 2D B=3 (C path), and 2D B=10 (NumPy path)
    q_nan_1d = torch.full((d,), float("nan"))
    q_nan_3 = torch.full((3, d), float("nan"))
    q_nan_10 = torch.full((10, d), float("nan"))
    for q_in in (q_nan_1d, q_nan_3, q_nan_10):
        probed = ivf.probe_clusters(q_in, nprobe=3)
        for cid in probed.reshape(-1).tolist():
            assert cid not in dead_set, f"Dead cluster {cid} returned on NaN query!"


def test_r1_lexbloom_large_65k_nan_boosts_and_env_clamp():
    """Regression for R1-M3/M4/M5/env: >=65536 single-token MT, >256 hits, NaN/neg boosts, huge SIMERON_NUM_THREADS."""
    rng = np.random.default_rng(202601)
    n_rows = 66_000  # n_words = 1032 >= 1024 -> forces multi-threaded Pass 1 on single token!
    n_words = (n_rows + 63) // 64
    bs_u64 = np.zeros((32, n_words), dtype=np.uint64)
    # Plant ~400 positive hits across all words (forces n_pos > 256 and >1 chunk)
    hit_docs = np.linspace(0, n_rows - 1, 400, dtype=np.int64)
    for d in hit_docs:
        w = int(d >> 6)
        b = np.uint64(1 << int(d & 63))
        for bit in (1, 5, 9, 13):
            bs_u64[bit, w] |= b
    # Also set dirty tail bits beyond n_rows
    bs_u64[:, n_words - 1] |= np.uint64(~((1 << (n_rows & 63)) - 1) & 0xFFFFFFFFFFFFFFFF)

    tb_one = np.array([[1, 5, 9, 13]], dtype=np.int32)
    # Test normal + NaN + negative + +Inf boosts
    tb_weird = np.array([[1, 5, 9, 13], [2, 6, 10, 14], [1, 5, 9, 13], [1, 5, 9, 13]], dtype=np.int32)
    boosts_weird = np.array([1.2, float("nan"), -5.0, float("inf")], dtype=np.float32)

    prev_t = _simd_cpu.get_num_threads()
    _simd_cpu.set_num_threads(4)
    try:
        li_c, ls_c, lidf_c = _simd_cpu.lexbloom_bitsliced_scan(bs_u64, n_rows, tb_one, np.array([1.5], dtype=np.float32), topk=500)
        li_n, ls_n, lidf_n = _simd_cpu._numpy_lexbloom_bitsliced_scan(bs_u64, n_rows, tb_one, np.array([1.5], dtype=np.float32), topk=500)
        np.testing.assert_array_equal(li_c, li_n)
        np.testing.assert_allclose(ls_c, ls_n, atol=1e-6)
        np.testing.assert_allclose(lidf_c, lidf_n, atol=1e-6)

        wi_c, ws_c, widf_c = _simd_cpu.lexbloom_bitsliced_scan(bs_u64, n_rows, tb_weird, boosts_weird, topk=32)
        wi_n, ws_n, widf_n = _simd_cpu._numpy_lexbloom_bitsliced_scan(bs_u64, n_rows, tb_weird, boosts_weird, topk=32)
        np.testing.assert_array_equal(wi_c, wi_n)
        np.testing.assert_allclose(ws_c, ws_n, atol=1e-6)
        np.testing.assert_allclose(widf_c, widf_n, atol=1e-6)

        # NaN/neg raw_idf in split candidate scoring must match NumPy
        raw_idf_weird = np.array([1.0, float("nan"), -2.0, float("inf")], dtype=np.float32)
        code_mask = np.array([1, 0, 1, 0], dtype=np.uint8)
        cands = np.concatenate([hit_docs[:32], np.array([-1, 0, n_rows], dtype=np.int64)])
        sw_c, sc_c, hc_c = _simd_cpu.lexbloom_score_candidates_split(bs_u64, n_rows, tb_weird, raw_idf_weird, code_mask, cands)
        sw_n, sc_n, hc_n = _simd_cpu._numpy_lexbloom_score_candidates_split(bs_u64, n_rows, tb_weird, raw_idf_weird, code_mask, cands)
        assert hc_c == hc_n
        np.testing.assert_allclose(sw_c, sw_n, atol=1e-6)
        np.testing.assert_allclose(sc_c, sc_n, atol=1e-6)
    finally:
        _simd_cpu.set_num_threads(prev_t)

    # SIMERON_NUM_THREADS=4294967296 must clamp to 32 (not wrap to 0 -> default)
    env = dict(os.environ)
    env["SIMERON_NUM_THREADS"] = "4294967296"
    proc = subprocess.run(
        [sys.executable, "-c", "from simeron_recall import _simd_cpu; print(_simd_cpu.get_num_threads())"],
        capture_output=True, text=True, env=env, timeout=20, check=True,
    )
    assert int(proc.stdout.strip()) == 32


def test_r2_audit_regressions():
    """Regressions for Round 2 audit findings:
    - C mutable bytearray cand_buf snapshotting & -0.0f raw_idf sign-bit
    - ConformalRaBitQ in-place mu_key.add_(), 1D search_asymmetric, NaN add_batch, _coarse_hamming k>N
    - ZeroPlaintextLexBloom erase_row standalone mask, active_mask shape check, score_candidates_split OOB, NaN fusion
    - IVFRaBitQIndex.from_tensors(sign_plane_u8=None, erased_mask=...) & probe_clusters bf16
    - Nested POSIX fork() after pool usage (verifies sr_pool_reinit_if_forked)
    """
    import torch
    from simeron_recall import _fast_cpu
    from simeron_recall.rabitq import ConformalRaBitQ
    from simeron_recall.lexbloom import ZeroPlaintextLexBloom, fuse_dual_plane_scores
    from simeron_recall.ivf import IVFRaBitQIndex, IVF_UNASSIGNED

    # 1. -0.0f boost sign bit in C lexbloom_bitsliced_scan must yield +0.0f
    bs = np.zeros((16, 1), dtype=np.uint64)
    tb = np.array([[0, 1, 2, 3]], dtype=np.int32)
    _, _, idf_c = _simd_cpu.lexbloom_bitsliced_scan(bs, 8, tb, np.array([-0.0], dtype=np.float32), topk=4)
    assert not np.signbit(idf_c[0])

    # 2. Writable bytearray cand_idxs in _fast_cpu (exercises GIL snapshot path)
    rng = np.random.default_rng(202602)
    p4 = rng.integers(0, 256, size=(32, 32), dtype=np.uint8)
    alpha = np.ones(32, dtype=np.float32)
    zq = rng.normal(size=(64,)).astype(np.float32)
    cands_arr = np.arange(16, dtype=np.int64)
    cands_ba = bytearray(cands_arr.tobytes())
    out_ba = np.frombuffer(
        _fast_cpu.rabitq4_score_candidates(p4, 32, 32, alpha, zq, cands_ba, 16, 3.5 / 8.0, None),
        dtype=np.float32,
    )
    out_ro = _simd_cpu.rabitq4_score_candidates(p4, alpha, zq, cands_arr, 3.5 / 8.0)
    np.testing.assert_allclose(out_ba, out_ro, atol=1e-6)

    # 3. ConformalRaBitQ: in-place mu_key.add_(), 1D raw_keys, NaN add_batch, _coarse_hamming k>N
    torch.manual_seed(13)
    rq = ConformalRaBitQ(torch.zeros(64), torch.zeros((0, 64)), d_key=64, key_bits=4)
    x = torch.randn(10, 64)
    before = rq._rotate_unit(x)
    rq.mu_key.add_(5.0)
    after = rq._rotate_unit(x)
    assert not np.allclose(before, after)
    assert rq._has_abtt()

    x_nan = torch.randn(12, 64)
    x_nan[3, 0] = float("nan")
    rq.add_batch(x_nan)
    assert np.isfinite(rq.alpha_f16).all(), "NaN embedding poisoned alpha_f16!"

    # 1D query must produce shape (1, k) and never crash or broadcast to (D, k)
    s1d, i1d = rq.search_asymmetric(torch.randn(64), topk=4)
    assert s1d.shape == (1, 4) and i1d.shape == (1, 4)

    # 4. ZeroPlaintextLexBloom: standalone erase_row, mask shape validation, score_candidates_split OOB, NaN fusion
    lex = ZeroPlaintextLexBloom(256)
    sw_e, sc_e, hc_e = lex.score_candidates_split(["hello"], np.array([[-1]], dtype=np.int64))
    assert sw_e.shape == (1, 1) and float(sw_e[0, 0]) == 0.0 and not bool(hc_e[0])

    lex.add_batch(["alpha beta", "gamma delta", "alpha zeta"])
    lex.erase_row(0)
    _, ids_er = lex.search_batch(["alpha"], topk=3)
    assert 0 not in ids_er[0].tolist(), f"Erased row 0 leaked into standalone LexBloom search: {ids_er}"
    with pytest.raises(ValueError):
        lex.search_batch(["alpha"], topk=2, active_mask=np.ones(2, dtype=bool))
    sw_oob, sc_oob, _ = lex.score_candidates_split(["alpha"], np.array([[0, 2, 999]], dtype=np.int64))
    assert sw_oob.shape == (1, 3) and float(sw_oob[0, 2]) == 0.0

    fused = fuse_dual_plane_scores(
        np.array([float("nan"), 0.5, 0.4, 0.3], dtype=np.float32),
        np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        np.zeros(4, dtype=np.float32),
        False,
        n_query_tokens=2,
    )
    assert np.isfinite(fused).all(), f"NaN poisoned fuse_dual_plane_scores: {fused}"

    # 5. IVFRaBitQIndex.from_tensors(sign_plane_u8=None, erased_mask=...) & bf16 probe_clusters
    c16 = np.eye(4, 16, dtype=np.float16)
    dc = np.array([0, 1, 2, IVF_UNASSIGNED], dtype=np.uint16)
    ivf_src = IVFRaBitQIndex(d_key=16, centroids_f16=c16, doc_clusters=dc, nprobe=2)
    t_dict, meta = ivf_src.export_tensors()
    em = np.array([True, False, False, False], dtype=bool)
    ivf_loaded = IVFRaBitQIndex.from_tensors(t_dict, meta, sign_plane_u8=None, erased_mask=em)
    assert bool(ivf_loaded._dead_mask[0]), "Emptied cluster 0 centroid was not scrubbed on sign_plane_u8=None load"
    assert ivf_loaded.delta_ids == [3], f"Unassigned active doc 3 missing from delta_ids: {ivf_loaded.delta_ids}"
    probed_bf16 = ivf_loaded.probe_clusters(torch.randn(16, dtype=torch.bfloat16), nprobe=2)
    assert 0 not in probed_bf16.tolist()

    # 6. Nested POSIX fork() safety (parent -> child -> grandchild + pool usage in each)
    if hasattr(os, "fork"):
        code = (
            "import os, numpy as np\n"
            "from simeron_recall import _simd_cpu\n"
            "_simd_cpu.set_num_threads(4)\n"
            "rng = np.random.default_rng(77)\n"
            "db = rng.integers(0, 256, size=(6000, 64), dtype=np.uint8)\n"
            "q = rng.integers(0, 256, size=(64,), dtype=np.uint8)\n"
            "d0, i0 = _simd_cpu.hamming_scan_topk(db, q, 16)\n"
            "p1 = os.fork()\n"
            "if p1 == 0:\n"
            "    # Nested fork BEFORE using pool in child, then use pool in BOTH child & grandchild\n"
            "    p2 = os.fork()\n"
            "    if p2 == 0:\n"
            "        d2, i2 = _simd_cpu.hamming_scan_topk(db, q, 16)\n"
            "        assert np.array_equal(d0, d2) and np.array_equal(i0, i2)\n"
            "        os._exit(0)\n"
            "    _, st2 = os.waitpid(p2, 0)\n"
            "    assert st2 == 0\n"
            "    d1, i1 = _simd_cpu.hamming_scan_topk(db, q, 16)\n"
            "    assert np.array_equal(d0, d1) and np.array_equal(i0, i1)\n"
            "    os._exit(0)\n"
            "_, st1 = os.waitpid(p1, 0)\n"
            "assert st1 == 0\n"
            "print('NESTED_FORK_OK')\n"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30, check=True)
        assert "NESTED_FORK_OK" in proc.stdout


