"""Comprehensive tests for Simeron Recall v1.0.0 hybrid & residual engine:
  - Pillar 1: KeyedBM25-BMW + QSG-CC end-to-end inside RecallStore
  - Pillar 2: Lossless zstd-1 packed_ex3, zstd-9 bitsliced LexBloom, omitted all-zero doc_clusters & meta.active, anti-zip-bomb guards
  - Pillar 3: Orthogonal Residual IVF-ExRaBitQ (1b & 1b+3b) + 32-vec FastScan + 2-pass Histogram Hamming + fused 1-wakeup C99 dual_plane_search_cpu
"""
from __future__ import annotations

import pathlib
import struct

import numpy as np
import pytest
import torch

from simeron_recall import (
    ConformalRaBitQ,
    KeyedBM25,
    RecallStore,
    SRMSecurityError,
    ZeroPlaintextLexBloom,
    _simd_cpu,
)


class _ClusteredHashEmbedder:
    """Deterministic anisotropic clustered embedder for testing residual quantization & fused C99 search."""

    model_id = "custom"

    def __init__(self, dim: int = 128, seed: int = 2027) -> None:
        self.dim = dim
        rng = np.random.default_rng(seed)
        self._mean = rng.standard_normal(dim).astype(np.float32)
        self._mean /= np.linalg.norm(self._mean)
        self._proj = rng.standard_normal((256, dim)).astype(np.float32)

    def _embed_one(self, text: str) -> np.ndarray:
        import hashlib
        v = 0.75 * self._mean.copy()  # Strong anisotropy mimicking real Qwen3/BGE cones
        for tok in text.lower().split():
            h = int.from_bytes(hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest(), "little")
            v += 0.18 * self._proj[h % 256]
            v += 0.04 * self._proj[(h >> 8) % 256]
        n = float(np.linalg.norm(v))
        return v / max(n, 1e-6)

    def encode_documents(self, texts: list[str]) -> torch.Tensor:
        return torch.from_numpy(np.stack([self._embed_one(t) for t in texts], axis=0))

    def encode_queries(self, texts: list[str]) -> torch.Tensor:
        return self.encode_documents(texts)

    def __call__(self, texts: list[str]) -> torch.Tensor:
        return self.encode_documents(texts)


def test_histogram_hamming_exact_parity_dense_and_slices() -> None:
    """Verify exact 2-pass L1 Histogram Select matches NumPy oracle bit-for-bit at k >= 256, N >= 4096."""
    rng = np.random.default_rng(1101)
    n_rows = 6000
    row_bytes = 128
    db = rng.integers(0, 256, size=(n_rows, row_bytes), dtype=np.uint8)
    q = rng.integers(0, 256, size=(row_bytes,), dtype=np.uint8)
    mask = rng.random(n_rows) > 0.2

    for nt in (1, 4):
        prev = _simd_cpu.get_num_threads()
        _simd_cpu.set_num_threads(nt)
        try:
            d_c, i_c = _simd_cpu.hamming_scan_topk(db, q, 512, active_mask=mask)
            d_n, i_n = _simd_cpu._numpy_hamming_scan_topk(db, q, 512, active_mask=mask)
            np.testing.assert_array_equal(d_c, d_n)
            np.testing.assert_array_equal(i_c, i_n)

            # Also verify slices + delta path with histogram select
            perm = rng.permutation(n_rows).astype(np.int32)
            ivf_db = np.ascontiguousarray(db[perm[:5500]])
            ivf_ids = np.ascontiguousarray(perm[:5500])
            delta_db = np.ascontiguousarray(db[perm[5500:]])
            delta_ids = np.ascontiguousarray(perm[5500:])
            starts = np.array([0, 1400, 3100], dtype=np.int64)
            ends = np.array([1200, 2900, 5400], dtype=np.int64)

            sd_c, si_c = _simd_cpu.hamming_scan_slices_topk(
                ivf_db, ivf_ids, starts, ends, q, 512,
                delta_db_u8=delta_db, delta_doc_ids_i32=delta_ids, active_mask=mask,
            )
            sd_n, si_n = _simd_cpu._numpy_hamming_scan_slices_topk(
                ivf_db, ivf_ids, starts, ends, q, 512,
                delta_db_u8=delta_db, delta_doc_ids_i32=delta_ids, active_mask=mask,
            )
            np.testing.assert_array_equal(sd_c, sd_n)
            np.testing.assert_array_equal(si_c, si_n)
        finally:
            _simd_cpu.set_num_threads(prev)


def test_exrabitq_quantize_fastscan_and_score_c_vs_numpy_parity() -> None:
    """Verify bit-exact / float-parity across exrabitq4_quantize_batch, fastscan_pack_blocks, fastscan_ivf_residual_topk, and exrabitq_score_candidates."""
    rng = np.random.default_rng(1102)
    n_rows, dim = 600, 128
    r = rng.standard_normal((n_rows, dim)).astype(np.float32)
    r[17] = 0.0  # zero residual edge case

    for kb in (1, 4):
        ps_c, ex3_c, f1_c, f4_c = _simd_cpu.exrabitq4_quantize_batch(r, key_bits=kb)
        ps_n, ex3_n, f1_n, f4_n = _simd_cpu._numpy_exrabitq4_quantize_batch(r, key_bits=kb)
        np.testing.assert_array_equal(ps_c, ps_n)
        np.testing.assert_array_equal(ex3_c, ex3_n)
        np.testing.assert_allclose(f1_c.astype(np.float32), f1_n.astype(np.float32), rtol=1e-2, atol=1e-3)
        if kb == 4:
            np.testing.assert_allclose(f4_c.astype(np.float32), f4_n.astype(np.float32), rtol=1e-2, atol=1e-3)

    # FastScan block packer bit-exact parity
    fs_c = _simd_cpu.fastscan_pack_blocks(ps_c)
    fs_n = _simd_cpu._numpy_fastscan_pack_blocks(ps_c)
    np.testing.assert_array_equal(fs_c, fs_n)

    # FastScan IVF residual top-k parity (both nlist=1 block-parallel & multi-cluster)
    cents = rng.standard_normal((4, dim)).astype(np.float32)
    cents /= np.linalg.norm(cents, axis=-1, keepdims=True)
    beta = rng.uniform(0.2, 0.9, size=n_rows).astype(np.float16)
    zq = rng.standard_normal(dim).astype(np.float32)
    zq /= np.linalg.norm(zq)
    doc_ids = np.arange(n_rows, dtype=np.int32)
    mask = rng.random(n_rows) > 0.15

    # Single-cluster FastScan parity
    s1_c, i1_c = _simd_cpu.fastscan_ivf_residual_topk(
        fs_c, np.array([0], dtype=np.int64), np.array([0], dtype=np.int64), np.array([n_rows], dtype=np.int64),
        np.array([0], dtype=np.int32), np.array([float(cents[0] @ zq)], dtype=np.float32),
        doc_ids, beta, f1_c, cents, zq, 64, active_mask=mask,
    )
    s1_n, i1_n = _simd_cpu._numpy_fastscan_ivf_residual_topk(
        fs_c, np.array([0], dtype=np.int64), np.array([0], dtype=np.int64), np.array([n_rows], dtype=np.int64),
        np.array([0], dtype=np.int32), np.array([float(cents[0] @ zq)], dtype=np.float32),
        doc_ids, beta, f1_c, cents, zq, 64, active_mask=mask,
    )
    np.testing.assert_array_equal(i1_c, i1_n)
    np.testing.assert_allclose(s1_c, s1_n, atol=1e-5, rtol=1e-5)

    # ExRaBitQ 1b and 1b+3b candidate scorer parity
    cands = np.array([-1, 0, 17, 55, 199, 599, n_rows + 5], dtype=np.int64)
    dc = (np.arange(n_rows) % 4).astype(np.uint16)
    dc[55] = 0xFFFF
    erased = np.zeros(n_rows, dtype=bool)
    erased[199] = True

    sc4_c = _simd_cpu.exrabitq_score_candidates(ps_c, ex3_c, beta, f4_c, dc, cents, zq, cands, erased_mask=erased)
    sc4_n = _simd_cpu._numpy_exrabitq_score_candidates(ps_c, ex3_c, beta, f4_c, dc, cents, zq, cands, erased_mask=erased)
    np.testing.assert_allclose(sc4_c, sc4_n, atol=1e-5, rtol=1e-5)
    assert sc4_c[0] <= -1e8 and sc4_c[4] <= -1e8 and sc4_c[-1] <= -1e8

    sc1_c = _simd_cpu.exrabitq_score_candidates(ps_c, None, beta, f1_c, dc, cents, zq, cands, erased_mask=erased)
    sc1_n = _simd_cpu._numpy_exrabitq_score_candidates(ps_c, None, beta, f1_c, dc, cents, zq, cands, erased_mask=erased)
    np.testing.assert_allclose(sc1_c, sc1_n, atol=1e-5, rtol=1e-5)


def test_orthogonal_residual_beats_uncentered_on_anisotropic_vectors() -> None:
    """Orthogonal residual ExRaBitQ (1b & 4b) should significantly improve recall and MAE on anisotropic cones."""
    rng = np.random.default_rng(1103)
    n_docs, dim = 1024, 256
    mean_dir = rng.standard_normal(dim).astype(np.float32)
    mean_dir /= np.linalg.norm(mean_dir)
    # Strong cone (cosine ~0.85 to corpus mean in 256D: ||6.5*mean||=6.5 vs ||0.25*N(0,I_256)||=4.0)
    raw = 6.5 * mean_dir[None, :] + rng.standard_normal((n_docs, dim)).astype(np.float32) * 0.25
    raw /= np.linalg.norm(raw, axis=-1, keepdims=True)
    queries = 6.5 * mean_dir[None, :] + rng.standard_normal((32, dim)).astype(np.float32) * 0.25
    queries /= np.linalg.norm(queries, axis=-1, keepdims=True)
    true_s = queries @ raw.T
    gt_top10 = np.argsort(-true_s, axis=-1)[:, :10]

    mu0 = torch.zeros(dim, dtype=torch.float32)
    pcs0 = torch.zeros((0, dim), dtype=torch.float32)
    raw_t = torch.from_numpy(raw)
    q_t = torch.from_numpy(queries)
    all_idx = np.broadcast_to(np.arange(n_docs, dtype=np.int64)[None, :], (32, n_docs))

    for kb in (1, 4):
        rq_old = ConformalRaBitQ(mu0, pcs0, d_key=dim, key_bits=kb, seed=777, device="cpu", residual=False)
        rq_old.add_batch(raw_t)
        _, i_old = rq_old.search_asymmetric(q_t, topk=10)
        sc_old, _ = rq_old.score_candidates(q_t, all_idx, return_anchors=False)
        mae_old = float(np.mean(np.abs(sc_old - true_s)))

        rq_new = ConformalRaBitQ(mu0, pcs0, d_key=dim, key_bits=kb, seed=777, device="cpu", residual=True)
        rq_new.add_batch(raw_t)
        _, i_new = rq_new.search_asymmetric(q_t, topk=10)
        sc_new, _ = rq_new.score_candidates(q_t, all_idx, return_anchors=False)
        mae_new = float(np.mean(np.abs(sc_new - true_s)))

        rec_old = float(np.mean([len(set(gt_top10[q]) & set(i_old[q])) / 10.0 for q in range(32)]))
        rec_new = float(np.mean([len(set(gt_top10[q]) & set(i_new[q])) / 10.0 for q in range(32)]))
        assert mae_new < mae_old * 0.65, f"key_bits={kb}: residual MAE ({mae_new:.5f}) should beat uncentered ({mae_old:.5f}) by >35%"
        assert rec_new >= rec_old + (0.20 if kb == 1 else 0.05), (
            f"key_bits={kb}: residual recall@10 ({rec_new:.3f}) should beat uncentered ({rec_old:.3f})"
        )
        if kb == 4:
            assert rec_new >= 0.85, f"4-bit residual ExRaBitQ recall@10 too low: {rec_new:.3f}"


def test_hybrid_recallstore_e2e_fused_c_gdpr_encryption_and_crossload(tmp_path: pathlib.Path) -> None:
    """Full v1.0 RecallStore E2E: fused 1-wakeup C99 search, exact codes, mutations, GDPR scrub, Tier-2/3 encryption, RecallMemory crossload."""
    emb = _ClusteredHashEmbedder(dim=128)
    n_docs = 700  # > 512 so fused 1-wakeup C99 dual_plane_search_cpu activates!
    docs = [
        f"General technical note {i} discussing distributed storage latency and caching strategies."
        for i in range(n_docs)
    ]
    docs[42] = "European Commission Directive-2024/14 regulates autonomous battery recycling thresholds."
    docs[317] = "Telemetry beacon VX-90482-Q reported thermal anomaly in sector gamma."
    docs[512] = "Quantum error correction using surface codes reduces logical qubit failure rates."
    meta_rows = [{"tenant": i % 3, "tag": "alpha" if i % 2 == 0 else "beta"} for i in range(n_docs)]

    secret = "0123456789abcdef0123456789abcdef"  # >= 32 bytes
    for kb in (1, 4):
        store = RecallStore(
            embedder=emb,
            key_dim=128,
            mode="documents",
            key_bits=kb,
            secret_key=secret,
            device="cpu",
            ivf_nlist=16,
            ivf_nprobe=8,
        )
        store.add(docs, metadata=meta_rows)
        assert store.kbm25 is not None and store.lexbloom is None
        assert store.rabitq is not None and store.rabitq.residual_format is True
        assert store.rabitq.ivf is not None and store.rabitq.ivf.fastscan_blocks is not None
        assert store.rabitq.ivf.centroids_raw_f32 is not None

        # 1. Standard query hits fused 1-wakeup C99 dual_plane_search_cpu!
        hits_q = store.search("quantum error correction surface codes logical qubit", top_k=5)
        assert hits_q and hits_q[0].record_id == 512

        # 2. Exact code queries (`Directive-2024/14` & `VX-90482-Q`)
        hits_c1 = store.search("What does Directive-2024/14 regulate?", top_k=5)
        assert hits_c1 and hits_c1[0].record_id == 42
        hits_c2 = store.search("Find beacon VX-90482-Q anomaly", top_k=5)
        assert hits_c2 and hits_c2[0].record_id == 317

        # 3. Metadata filter
        hits_f = store.search("quantum error correction surface codes", top_k=5, where={"tenant": 512 % 3, "tag": "alpha"})
        assert hits_f and hits_f[0].record_id == 512

        # 4. Save Tier-2 + verify ZERO plaintext leakage (0/20) + zstd compression active!
        p_t2 = tmp_path / f"hybrid_k{kb}_t2.srm"
        store.save(p_t2)
        raw_bytes = p_t2.read_bytes()
        for needle in (b"Directive-2024/14", b"VX-90482-Q", b"autonomous battery", b"surface codes", b"thermal anomaly"):
            assert needle not in raw_bytes, f"Plaintext leak detected for {needle!r}!"

        # 5. Reload Tier-2 and verify exact search parity
        reloaded = RecallStore.load(p_t2, embedder=emb, device="cpu", secret_key=secret)
        assert reloaded.kbm25 is not None and reloaded.rabitq is not None and reloaded.rabitq.residual_format is True
        h_re = reloaded.search("quantum error correction surface codes logical qubit", top_k=5)
        assert h_re and h_re[0].record_id == 512
        h_re_c = reloaded.search("Find beacon VX-90482-Q anomaly", top_k=5)
        assert h_re_c and h_re_c[0].record_id == 317

        # 6. Update + GDPR Delete + full RAM scrubbing check
        reloaded.update(512, "Photonic neural interconnects achieve femtojoule switching energy.")
        assert reloaded.search("Photonic neural interconnects femtojoule", top_k=3)[0].record_id == 512

        reloaded.delete(317)
        assert reloaded.rabitq.packed_sign is not None
        assert int(reloaded.rabitq.packed_sign[317].sum()) == 0
        assert float(reloaded.rabitq.beta_f16[317]) == 0.0
        assert float(reloaded.rabitq.f1b_f16[317]) == 0.0
        if kb == 4:
            assert reloaded.rabitq.packed_ex3 is not None
            assert int(reloaded.rabitq.packed_ex3[317].sum()) == 0
            assert float(reloaded.rabitq.f4b_f16[317]) == 0.0
        assert int(reloaded.kbm25.dl_u16[317]) == 0
        post_del = reloaded.search("VX-90482-Q thermal anomaly", top_k=5)
        assert all(h.record_id != 317 for h in post_del)

        # 7. Save Tier-3 passphrase + reload after mutation + compaction
        p_t3 = tmp_path / f"hybrid_k{kb}_t3.srm"
        reloaded.save(p_t3, passphrase="hybrid-strong-passphrase-2027")
        re3 = RecallStore.load(p_t3, embedder=emb, device="cpu", secret_key=secret, passphrase="hybrid-strong-passphrase-2027")
        assert re3.search("Photonic neural interconnects femtojoule", top_k=3)[0].record_id == 512
        assert all(h.record_id != 317 for h in re3.search("VX-90482-Q thermal anomaly", top_k=5))


def test_hybrid_zstd_zip_bomb_and_all_cluster_zero_storage(tmp_path: pathlib.Path) -> None:
    """Verify nlist=1 omits doc_clusters cleanly and crafted zstd packed_ex3 bombs raise SRMSecurityError."""
    emb = _ClusteredHashEmbedder(dim=128)
    docs = [f"Compact corpus document {i} about renewable microgrids and energy storage." for i in range(300)]
    store = RecallStore(embedder=emb, key_dim=128, mode="documents", key_bits=4, device="cpu")
    store.add(docs)
    assert store.rabitq is not None and store.rabitq.ivf is not None and store.rabitq.ivf.nlist == 1

    tensors, meta = store.rabitq.export_tensors(omit_seed=False)
    assert meta["format"] == "exrabitq"
    assert meta["ivf"]["all_cluster_zero"] is True
    assert "rabitq.ivf_doc_clusters" not in tensors
    assert "rabitq.packed_ex3_zstd" in tensors

    # Corrupt zstd frame header -> must fail closed with SRMSecurityError
    bad_t = dict(tensors)
    bad_t["rabitq.packed_ex3_zstd"] = np.frombuffer(b"\x28\xb5\x2f\xfd\xff\xff\xff\xff", dtype=np.uint8)
    with pytest.raises(SRMSecurityError):
        ConformalRaBitQ.from_tensors(bad_t, meta, device="cpu")

    # Crafted zip-bomb frame claiming huge decompressed output -> must raise SRMSecurityError
    import zstandard as zstd

    bomb = zstd.ZstdCompressor(level=1).compress(b"\x00" * (300 * 48 + 4096))
    bomb_t = dict(tensors)
    bomb_t["rabitq.packed_ex3_zstd"] = np.frombuffer(bomb, dtype=np.uint8)
    with pytest.raises(SRMSecurityError):
        ConformalRaBitQ.from_tensors(bomb_t, meta, device="cpu")

    # Also test lexical_mode="bloom" uses compressed bitsliced_zstd and reloads cleanly
    st_bloom = RecallStore(embedder=emb, key_dim=128, mode="documents", key_bits=4, lexical_mode="bloom", device="cpu")
    st_bloom.add(docs)
    p_bl = tmp_path / "hybrid_bloom.srm"
    st_bloom.save(p_bl)
    re_bl = RecallStore.load(p_bl, embedder=emb, device="cpu")
    assert re_bl.lexbloom is not None and re_bl.kbm25 is None
    assert re_bl.search("renewable microgrids energy storage", top_k=3)


def test_hybrid_r1_audit_regressions(tmp_path: pathlib.Path) -> None:
    """Regression suite covering every Round 1 hostile audit finding (C/Python/GDPR/security)."""
    emb = _ClusteredHashEmbedder(dim=128)

    # 1. rebuild_ivf() with n_act < 16 must reconstruct residual vectors to beta=0 before dropping centroids!
    rng = np.random.default_rng(202701)
    mean_d = rng.standard_normal(128).astype(np.float32)
    mean_d /= np.linalg.norm(mean_d)
    raw = 4.0 * mean_d[None, :] + rng.standard_normal((20, 128)).astype(np.float32) * 0.25
    raw /= np.linalg.norm(raw, axis=-1, keepdims=True)
    for kb in (1, 4):
        rq = ConformalRaBitQ(torch.zeros(128), torch.zeros((0, 128)), d_key=128, key_bits=kb, seed=77, device="cpu", residual=True)
        rq.add_batch(torch.from_numpy(raw))
        for i in range(15, 20):
            rq.erase_row(i)
        assert rq.rebuild_ivf() is None
        assert rq.ivf is None
        s0, i0 = rq.search_asymmetric(torch.from_numpy(raw[0:1]), topk=1)
        assert int(i0[0, 0]) == 0 and float(s0[0, 0]) > 0.75

    # 2. build_ivf() and rebuild_ivf() on residual stores compact delta_ids cleanly!
    st_inc = RecallStore(embedder=emb, key_dim=128, mode="documents", key_bits=4, device="cpu", ivf_nlist=8, ivf_nprobe=4)
    st_inc.add([f"Small initial batch doc {i} astronomy telescopes" for i in range(10)])
    assert st_inc.rabitq is not None and st_inc.rabitq.ivf is None
    st_inc.add([f"Incremental batch doc {i} quantum optics" for i in range(10, 220)])
    assert st_inc.rabitq.ivf is not None  # auto-built once crossing >=16 active docs!
    st_inc.add([f"Delta batch doc {i} photonics waveguide" for i in range(220, 420)])
    assert st_inc.rabitq.ivf.n_delta == 200
    st_inc.rebuild_ivf()
    assert st_inc.rabitq.ivf is not None and st_inc.rabitq.ivf.n_delta == 0
    rq_b = st_inc.rabitq.build_ivf(nlist=12, nprobe=4)
    assert rq_b.nlist == 12 and rq_b.n_delta == 0

    # 3. Fused vs unfused OOV query term IDF parity & exact top-5 agreement!
    docs_oov = [f"alpha beta gamma delta doc{i} " + ("commonword " * (1 + (i % 7))) for i in range(600)]
    st_oov = RecallStore(embedder=emb, key_dim=128, mode="documents", key_bits=4, device="cpu", ivf_nlist=8, ivf_nprobe=8)
    st_oov.add(docs_oov)
    q_oov = "nonexistentalpha nonexistentbeta commonword"
    hits_fused = st_oov.search(q_oov, top_k=5)
    # Force unfused via active_mask on small subset? Better: compare via SIMERON_NO_C_EXT-like direct unfused call
    prev_k1 = st_oov.kbm25.k1
    st_oov.kbm25.k1 = 1.200000001  # bypasses can_fused_c exact float equality while matching math
    try:
        hits_unfused = st_oov.search(q_oov, top_k=5)
    finally:
        st_oov.kbm25.k1 = prev_k1
    assert set(h.record_id for h in hits_fused) == set(h.record_id for h in hits_unfused)
    np.testing.assert_allclose(
        [h.score for h in hits_fused],
        [h.score for h in hits_unfused],
        rtol=1e-5,
        atol=1e-5,
    )

    # 4. Dead cluster masking in dual_plane_search_cpu (killed centroid must never steal nprobe slot!)
    st_dead = RecallStore(embedder=emb, key_dim=128, mode="documents", key_bits=4, device="cpu", ivf_nlist=2, ivf_nprobe=1)
    st_dead.add(docs_oov)
    assert st_dead.rabitq is not None and st_dead.rabitq.ivf is not None
    # Empty the smaller cluster via delete so _kill_cluster zeroes its centroid
    ivf_d = st_dead.rabitq.ivf
    c0_n = int(ivf_d.offsets[1] - ivf_d.offsets[0])
    c1_n = int(ivf_d.offsets[2] - ivf_d.offsets[1])
    kill_c = 1 if c1_n <= c0_n else 0
    kill_ids = ivf_d.doc_ids[int(ivf_d.offsets[kill_c]) : int(ivf_d.offsets[kill_c + 1])].tolist()
    for kid in kill_ids:
        if kid >= 0:
            st_dead.delete(int(kid))
    assert bool(ivf_d.dead_cluster_mask[kill_c])
    hits_live = st_dead.search("alpha beta gamma delta", top_k=5)
    assert len(hits_live) == 5

    # 5. Empty v1.0 checkpoint preserves residual_quantization=True on reload!
    st_empty = RecallStore(embedder=emb, key_dim=128, mode="documents", key_bits=4, device="cpu")
    p_emp = tmp_path / "hybrid_empty.srm"
    st_empty.save(p_emp)
    re_emp = RecallStore.load(p_emp, embedder=emb, device="cpu")
    assert re_emp.residual_quantization is True
    assert re_emp.kbm25 is not None

    # 6. KeyedBM25 empty doc (dl==0) + erased doc preserves exact n_live across save/load + mutations!
    kb_idx = KeyedBM25(key_salt=b"r1-erased-mask-test")
    kb_idx.add_batch(["alpha beta", "", "gamma delta", "epsilon zeta"])
    kb_idx.erase_row(0)
    kt, km = kb_idx.export_tensors()
    kb_re = KeyedBM25.from_tensors(kt, km, key_salt=b"r1-erased-mask-test")
    assert kb_re.n_live == 3
    kb_re.erase_row(1)
    assert kb_re.n_live == 2
    kb_re.update_row(1, "repopulated live text")
    assert kb_re.n_live == 3

    # 7. Crafted exrabitq with key_bits=2 must fail closed with SRMSecurityError!
    rq_t, rq_m = st_oov.rabitq.export_tensors(omit_seed=False)
    bad_m = dict(rq_m, key_bits=2)
    with pytest.raises(SRMSecurityError):
        ConformalRaBitQ.from_tensors(rq_t, bad_m, device="cpu")

    # 8. C99 integer overflow & dim==0 & nprobe==0 edge-case hardening
    if _simd_cpu._fast_cpu is not None:
        fc = _simd_cpu._fast_cpu
        with pytest.raises(OverflowError):
            fc.kbm25_bmw_search(b"", b"\x00" * 8, b"", 1 << 61, b"", b"", 1, 1, 1.0, b"", b"", 0, 1)
        with pytest.raises(OverflowError):
            fc.kbm25_score_candidates(b"", b"\x00" * 8, b"", 0, b"", b"", 1, 1, 1.0, b"", b"", 0, b"", 1 << 62)
        with pytest.raises(OverflowError):
            fc.fastscan_ivf_residual_topk(b"", b"", b"", b"", b"", b"", 1 << 61, b"", b"", b"", b"", 0, b"\x00" * 32, 8, 1)
        # dim == 0 exrabitq_score_candidates returns -1e9f (zero uninitialized read!)
        sc0 = _simd_cpu.exrabitq_score_candidates(
            np.empty((2, 0), dtype=np.uint8), None,
            np.zeros(2, dtype=np.float16), np.zeros(2, dtype=np.float16),
            np.zeros(2, dtype=np.uint16), np.empty((1, 0), dtype=np.float32),
            np.empty(0, dtype=np.float32), np.array([0, 1], dtype=np.int64),
        )
        assert np.all(sc0 <= -1e8)


def test_hybrid_r2_audit_regressions(tmp_path: pathlib.Path) -> None:
    """Regression suite covering every Round 2 hostile audit finding."""
    rng = np.random.default_rng(202702)
    X500 = rng.standard_normal((500, 128)).astype(np.float32)
    X500 /= np.linalg.norm(X500, axis=-1, keepdims=True)

    # 1. Empty residual rebuild_ivf returns None cleanly (no AssertionError)
    rq_emp = ConformalRaBitQ(torch.zeros(128), torch.zeros((0, 128)), d_key=128, key_bits=4, device="cpu", residual=True)
    assert rq_emp.rebuild_ivf() is None

    # 2. rebuild_ivf() preserves multi-cluster nlist/nprobe after save/load; build_ivf(nlist=None) uses recommended_nlist!
    rq = ConformalRaBitQ(torch.zeros(128), torch.zeros((0, 128)), d_key=128, key_bits=4, seed=77, device="cpu", ivf_nlist=16, ivf_nprobe=4, residual=True)
    rq.add_batch(torch.from_numpy(X500))
    t, m = rq.export_tensors(omit_seed=False)
    rq2 = ConformalRaBitQ.from_tensors(t, m, device="cpu")
    rq2.rebuild_ivf()
    assert rq2.ivf is not None and rq2.ivf.nlist == 16 and rq2.ivf.nprobe == 4

    rq_b = ConformalRaBitQ(torch.zeros(128), torch.zeros((0, 128)), d_key=128, key_bits=4, seed=77, device="cpu", residual=True)
    rq_b.add_batch(torch.from_numpy(X500))
    assert rq_b.ivf is not None and rq_b.ivf.nlist == 1
    rq_b.build_ivf()
    assert rq_b.ivf is not None and rq_b.ivf.nlist > 1

    # 3. Single NaN row does not poison k=1 centroid or crash k=8!
    X_nan = X500[:100].copy()
    X_nan[50] = np.nan
    for nl in (None, 8):
        rq_n = ConformalRaBitQ(torch.zeros(128), torch.zeros((0, 128)), d_key=128, key_bits=4, seed=77, device="cpu", ivf_nlist=nl, residual=True)
        rq_n.add_batch(torch.from_numpy(X_nan))
        assert rq_n.ivf is not None
        assert not bool(rq_n.ivf.dead_cluster_mask.all())
        assert np.isfinite(rq_n.ivf.centroids_f32).all()

    # 4. 512 < N <= 2048 fused vs unfused exact parity (use_fastscan unshadowed)
    emb = _ClusteredHashEmbedder(dim=128)
    docs_1k = [f"alpha beta gamma topic{i % 19} item{i}" for i in range(900)]
    st_1k = RecallStore(embedder=emb, key_dim=128, mode="documents", key_bits=4, device="cpu", ivf_nlist=16, ivf_nprobe=2)
    st_1k.add(docs_1k)
    hf = st_1k.search("unseenquery topic7 nonexistentword", top_k=5)
    st_1k.kbm25.k1 = 1.200000001
    try:
        hu = st_1k.search("unseenquery topic7 nonexistentword", top_k=5)
    finally:
        st_1k.kbm25.k1 = 1.2
    assert set(h.record_id for h in hf) == set(h.record_id for h in hu)
    np.testing.assert_allclose([h.score for h in hf], [h.score for h in hu], rtol=1e-5, atol=1e-5)

    # 5. kbm25_bmw_search topk==0 returns exact in-vocab df IDF (not OOV!)
    kb = KeyedBM25(key_salt=b"r2-topk0-salt")
    kb.add_batch(["alpha beta"] * 80 + ["gamma delta"] * 20)
    w_h, _, _, _ = kb.prepare_query("alpha nonexistentxyz")
    qw = np.ones(w_h.shape[0], dtype=np.float32)
    _, _, idf1 = _simd_cpu.kbm25_bmw_search(kb.term_hashes, kb.term_offsets, kb.term_df, kb.postings, kb.dl_u16, kb.n_live, kb.avgdl, w_h, qw, topk=1)
    _, _, idf0 = _simd_cpu.kbm25_bmw_search(kb.term_hashes, kb.term_offsets, kb.term_df, kb.postings, kb.dl_u16, kb.n_live, kb.avgdl, w_h, qw, topk=0)
    np.testing.assert_allclose(idf0, idf1, rtol=1e-6, atol=1e-6)

    # 6. Crafted kbm25.erased_mask with non-zero dl_u16 must fail closed with SRMSecurityError!
    kt, km = kb.export_tensors()
    bad_em = np.zeros(100, dtype=np.uint8)
    bad_em[0] = 1
    kt_bad = dict(kt)
    kt_bad["kbm25.erased_mask"] = bad_em
    km_bad = dict(km, n_live=99)
    with pytest.raises(SRMSecurityError):
        KeyedBM25.from_tensors(kt_bad, km_bad, key_salt=b"r2-topk0-salt")
