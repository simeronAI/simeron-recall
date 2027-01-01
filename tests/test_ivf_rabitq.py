"""Tests for `simeron_recall.ivf` (`IVFRaBitQIndex` & `fit_spherical_kmeans`)."""
from __future__ import annotations

import pathlib
import time

import numpy as np
import pytest
import torch

from simeron_recall.ivf import (
    DEFAULT_IVF_MIN_DOCS,
    IVF_UNASSIGNED,
    IVFRaBitQIndex,
    fit_spherical_kmeans,
    recommended_nlist,
    recommended_nprobe,
)
from simeron_recall.rabitq import ConformalRaBitQ
from simeron_recall.serialization import SRMSecurityError, load_srm_v2, save_srm_v2


def _make_clustered_unit_data(
    n_docs: int = 8000,
    n_queries: int = 120,
    d_key: int = 1024,
    n_topics: int = 96,
    noise_std: float = 0.018,
    query_noise_std: float = 0.022,
    seed: int = 1234,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate realistic clustered unit vectors on S^{D-1} rotated by an orthogonal Haar matrix."""
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((n_topics, d_key)).astype(np.float32)
    centers /= np.linalg.norm(centers, axis=-1, keepdims=True)

    doc_topics = rng.integers(0, n_topics, size=n_docs)
    docs = centers[doc_topics] + rng.standard_normal((n_docs, d_key)).astype(np.float32) * noise_std
    docs /= np.linalg.norm(docs, axis=-1, keepdims=True)

    q_src = rng.choice(n_docs, size=n_queries, replace=False)
    queries = docs[q_src] + rng.standard_normal((n_queries, d_key)).astype(np.float32) * query_noise_std
    queries /= np.linalg.norm(queries, axis=-1, keepdims=True)

    # Apply Haar-random orthogonal rotation Q (matching ConformalRaBitQ's z = u @ Q space)
    g = torch.Generator(device="cpu").manual_seed(777)
    A = torch.randn((d_key, d_key), generator=g, dtype=torch.float64)
    Q, R = torch.linalg.qr(A)
    Q = (Q * torch.sign(torch.diag(R)).unsqueeze(0)).float().numpy()

    z_docs = np.ascontiguousarray(docs @ Q, dtype=np.float32)
    z_queries = np.ascontiguousarray(queries @ Q, dtype=np.float32)
    return z_docs, z_queries


_POPCNT_LUT_U8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _exact_hamming_topk(sign_plane: np.ndarray, q_packed: np.ndarray, k: int) -> np.ndarray:
    """Deterministic brute-force Hamming top-k with identical (dist, doc_id) tie-breaking."""
    if hasattr(np, "bitwise_count"):
        db64 = np.ascontiguousarray(sign_plane, dtype=np.uint8).view(np.uint64)
        q64 = np.ascontiguousarray(q_packed, dtype=np.uint8).view(np.uint64)
        dists = np.bitwise_count(np.bitwise_xor(db64, q64[None, :])).sum(axis=-1, dtype=np.int32)
    else:
        x = np.bitwise_xor(np.ascontiguousarray(sign_plane, dtype=np.uint8), np.ascontiguousarray(q_packed, dtype=np.uint8)[None, :])
        dists = _POPCNT_LUT_U8[x].sum(axis=-1, dtype=np.int32)
    k_eff = min(k, len(dists))
    return np.lexsort((np.arange(len(dists), dtype=np.int64), dists))[:k_eff].astype(np.int64)


def test_recommended_nlist_nprobe_and_activation_threshold() -> None:
    assert DEFAULT_IVF_MIN_DOCS == 100000
    assert not IVFRaBitQIndex.should_activate(0)
    assert not IVFRaBitQIndex.should_activate(99999)
    assert IVFRaBitQIndex.should_activate(100_000)
    assert IVFRaBitQIndex.should_activate(171_000)

    assert recommended_nlist(64) == 16
    assert recommended_nlist(32) == 8  # clamped to <= N // 4
    assert recommended_nlist(50_000) == 256
    assert recommended_nlist(65_536) == 256
    assert recommended_nlist(100_000) == 256
    assert recommended_nlist(171_000) == 512
    assert recommended_nlist(256_000) == 512
    assert recommended_nlist(1_000_000) == 1024
    assert recommended_nlist(4_000_000) == 2048
    assert recommended_nlist(10_000_000) == 4096

    assert recommended_nprobe(8) == 8
    assert recommended_nprobe(16) == 16
    assert recommended_nprobe(64) == 16
    assert recommended_nprobe(256) == 20
    assert recommended_nprobe(512) == 41
    assert recommended_nprobe(1024) == 82
    assert recommended_nprobe(4096) == 328

    with pytest.raises(ValueError):
        recommended_nlist(0)
    with pytest.raises(ValueError):
        recommended_nprobe(0)


def test_clustering_recall_and_scan_budget_1024d() -> None:
    """Verify >= 98% recall@10 vs exact brute-force Hamming + cosine with < 25% rows scanned."""
    n_docs, n_queries, d_key, k_clusters = 8000, 120, 1024, 64
    z_docs, z_queries = _make_clustered_unit_data(
        n_docs=n_docs, n_queries=n_queries, d_key=d_key, n_topics=96, seed=2026
    )
    sign_plane = np.ascontiguousarray(np.packbits((z_docs >= 0.0).astype(np.uint8), axis=-1))
    q_packed_all = np.ascontiguousarray(np.packbits((z_queries >= 0.0).astype(np.uint8), axis=-1))

    ivf = IVFRaBitQIndex.build(
        z=z_docs,
        sign_plane_u8=sign_plane,
        nlist=k_clusters,
        nprobe=12,
        n_iter=10,
        seed=777,
    )

    # CSR structural invariants & fast rebuild check
    t0 = time.perf_counter()
    ivf.rebuild_csr(sign_plane)
    csr_ms = (time.perf_counter() - t0) * 1000.0
    assert csr_ms < 50.0  # typically ~1-2 ms at 8K
    assert ivf.offsets is not None and ivf.doc_ids is not None and ivf.ivf_sign_plane is not None
    assert ivf.offsets.dtype == np.int64 and ivf.offsets.shape == (k_clusters + 1,)
    assert int(ivf.offsets[0]) == 0 and int(ivf.offsets[-1]) == n_docs
    assert ivf.doc_ids.dtype == np.int32 and ivf.doc_ids.shape == (n_docs,)
    assert ivf.ivf_sign_plane.dtype == np.uint8 and ivf.ivf_sign_plane.shape == (n_docs, d_key // 8)
    assert ivf.delta_ids == []
    assert int(ivf.cluster_active_counts.sum()) == n_docs

    for c in range(k_clusters):
        s, e = int(ivf.offsets[c]), int(ivf.offsets[c + 1])
        assert int(ivf.cluster_active_counts[c]) == (e - s)
        if e > s:
            c_docs = ivf.doc_ids[s:e]
            assert np.all(ivf.doc_clusters[c_docs] == c)
            assert np.array_equal(ivf.ivf_sign_plane[s:e], sign_plane[c_docs])
            assert np.array_equal(ivf.doc_to_pos[c_docs], np.arange(s, e, dtype=np.int32))

    cos_all = z_queries @ z_docs.T
    gt_cos_top10 = np.argsort(-cos_all, axis=1)[:, :10]

    for nprobe in (8, 12, 14):
        rec_ham_direct = []
        rec_ham_rerank = []
        rec_cos_rerank = []
        scanned_fracs = []

        for qi in range(n_queries):
            zq = z_queries[qi]
            qp = q_packed_all[qi]

            starts, ends, delta_i32 = ivf.get_probe_slices(zq, nprobe=nprobe)
            assert starts.dtype == np.int64 and starts.shape == (min(nprobe, ivf.live_cluster_count),)
            assert ends.dtype == np.int64 and ends.shape == starts.shape
            assert delta_i32.dtype == np.int32 and delta_i32.shape == (0,)

            exact_h10 = _exact_hamming_topk(sign_plane, qp, 10)
            ivf_cands, ivf_dists = ivf.scan_hamming_numpy(zq, qp, sign_plane, k_cand=256, nprobe=nprobe)
            assert np.all(ivf_dists[:-1] <= ivf_dists[1:])
            scanned_fracs.append(ivf.last_n_scanned / float(n_docs))

            ivf_h10 = ivf_cands[:10]
            rec_ham_direct.append(len(set(ivf_h10.tolist()) & set(exact_h10.tolist())) / 10.0)
            rec_ham_rerank.append(len(set(ivf_cands.tolist()) & set(exact_h10.tolist())) / 10.0)

            valid_c = ivf_cands[ivf_cands >= 0]
            c_scores = z_docs[valid_c] @ zq
            top10_reranked = valid_c[np.argsort(-c_scores)[:10]]
            rec_cos_rerank.append(len(set(top10_reranked.tolist()) & set(gt_cos_top10[qi].tolist())) / 10.0)

        mean_scan = float(np.mean(scanned_fracs))
        mean_rec_ham = float(np.mean(rec_ham_direct))
        mean_rec_ham_c = float(np.mean(rec_ham_rerank))
        mean_rec_cos = float(np.mean(rec_cos_rerank))

        assert mean_scan < 0.25, f"nprobe={nprobe} scanned {mean_scan:.3%} >= 25%"
        if nprobe >= 12:
            assert mean_rec_ham >= 0.98, f"nprobe={nprobe} direct Hamming recall@10={mean_rec_ham:.4f} < 0.98"
            assert mean_rec_ham_c >= 0.99, f"nprobe={nprobe} Hamming-cand recall@10={mean_rec_ham_c:.4f} < 0.99"
            assert mean_rec_cos >= 0.98, f"nprobe={nprobe} cosine recall@10={mean_rec_cos:.4f} < 0.98"


def test_build_from_packed_sign_and_packed_4bit_chunked() -> None:
    """Verify chunked clustering directly from packed 1-bit sign or packed 4-bit codes (zero raw float32 z)."""
    n_docs, n_queries, d_key, k_clusters = 8000, 80, 1024, 64
    z_docs, z_queries = _make_clustered_unit_data(
        n_docs=n_docs, n_queries=n_queries, d_key=d_key, n_topics=96, seed=4242
    )
    mu = torch.zeros(d_key, dtype=torch.float32)
    pcs = torch.empty((0, d_key), dtype=torch.float32)
    raw_t = torch.from_numpy(z_docs)

    rq1 = ConformalRaBitQ(mu, pcs, d_key=d_key, key_bits=1, seed=11)
    rq1.add_batch(raw_t)
    assert rq1.packed_sign is not None

    rq4 = ConformalRaBitQ(mu, pcs, d_key=d_key, key_bits=4, seed=11)
    rq4.add_batch(raw_t)
    assert rq4.packed_4bit is not None and rq4._cpu_sign_plane is not None

    zq_rot = rq1._rotate_unit(torch.from_numpy(z_queries))
    qp_all = np.ascontiguousarray(np.packbits((zq_rot >= 0.0).astype(np.uint8), axis=-1))

    # 1. Reconstructed purely from packed_sign
    ivf_1bit = IVFRaBitQIndex.build(
        packed_sign=rq1.packed_sign, nlist=k_clusters, nprobe=12, seed=777, chunk_size=16384
    )
    assert ivf_1bit.d_key == d_key and ivf_1bit.n_docs == n_docs
    rec1, scan1 = [], []
    for qi in range(n_queries):
        exact10 = _exact_hamming_topk(rq1.packed_sign, qp_all[qi], 10)
        cands, _ = ivf_1bit.scan_hamming_numpy(zq_rot[qi], qp_all[qi], rq1.packed_sign, k_cand=256, nprobe=12)
        rec1.append(len(set(cands[:10].tolist()) & set(exact10.tolist())) / 10.0)
        scan1.append(ivf_1bit.last_n_scanned / float(n_docs))
    assert float(np.mean(scan1)) < 0.25
    assert float(np.mean(rec1)) >= 0.98

    # 2. Reconstructed purely from packed_4bit + chunk-size invariance check
    ivf_4bit = IVFRaBitQIndex.build(
        packed_4bit=rq4.packed_4bit, nlist=k_clusters, nprobe=12, seed=777, chunk_size=16384
    )
    ivf_4bit_small_ch = IVFRaBitQIndex.build(
        packed_4bit=rq4.packed_4bit, nlist=k_clusters, nprobe=12, seed=777, chunk_size=1024
    )
    assert np.array_equal(ivf_4bit.centroids_f16, ivf_4bit_small_ch.centroids_f16)
    assert np.array_equal(ivf_4bit.doc_clusters, ivf_4bit_small_ch.doc_clusters)

    rec4, scan4 = [], []
    for qi in range(n_queries):
        exact10 = _exact_hamming_topk(rq4._cpu_sign_plane, qp_all[qi], 10)
        cands, _ = ivf_4bit.scan_hamming_numpy(zq_rot[qi], qp_all[qi], rq4._cpu_sign_plane, k_cand=256, nprobe=12)
        rec4.append(len(set(cands[:10].tolist()) & set(exact10.tolist())) / 10.0)
        scan4.append(ivf_4bit.last_n_scanned / float(n_docs))
    assert float(np.mean(scan4)) < 0.25
    assert float(np.mean(rec4)) >= 0.98


def test_blake2b_determinism_and_batched_probe_clusters() -> None:
    z_docs, z_queries = _make_clustered_unit_data(n_docs=512, n_queries=16, d_key=128, n_topics=16, seed=99)
    c1, a1 = fit_spherical_kmeans(z_docs, nlist=16, seed=31415)
    c2, a2 = fit_spherical_kmeans(z_docs, nlist=16, seed=31415)
    c3, _ = fit_spherical_kmeans(z_docs, nlist=16, seed=31416)
    assert np.array_equal(c1, c2)
    assert np.array_equal(a1, a2)
    assert not np.array_equal(c1, c3)

    ivf = IVFRaBitQIndex.build(z=z_docs, nlist=16, nprobe=4, seed=31415)
    batch_probes = ivf.probe_clusters(z_queries, nprobe=4)
    assert batch_probes.shape == (16, 4)
    for qi in range(16):
        single = ivf.probe_clusters(z_queries[qi], nprobe=4)
        assert np.array_equal(batch_probes[qi], single)
        dots = z_queries[qi] @ ivf.centroids_f32[single].T
        assert np.all(dots[:-1] >= dots[1:] - 1e-6)


def test_singleton_cluster_zeroing_and_dead_centroid_inf_masking() -> None:
    """P0 GDPR test: emptying a 1-doc cluster immediately zeroes its FP16/FP32 centroid & masks it to -inf."""
    d_key = 128
    # Construct 4 orthogonal positive-quadrant centroids; cluster 3 holds ONLY doc 99!
    centroids = np.zeros((4, d_key), dtype=np.float16)
    centroids[0, 0] = np.float16(1.0)
    centroids[1, 1] = np.float16(1.0)
    centroids[2, 2] = np.float16(1.0)
    centroids[3, 3] = np.float16(1.0)  # singleton sensitive doc's exact embedding

    n_docs = 100
    doc_clusters = np.zeros(n_docs, dtype=np.uint16)
    doc_clusters[0:33] = 0
    doc_clusters[33:66] = 1
    doc_clusters[66:99] = 2
    doc_clusters[99] = 3  # sole occupant of cluster 3!

    z_docs = np.zeros((n_docs, d_key), dtype=np.float32)
    z_docs[0:33, 0] = 1.0
    z_docs[33:66, 1] = 1.0
    z_docs[66:99, 2] = 1.0
    z_docs[99, 3] = 1.0
    sign_plane = np.ascontiguousarray(np.packbits((z_docs >= 0.0).astype(np.uint8), axis=-1))

    ivf = IVFRaBitQIndex(d_key=d_key, centroids_f16=centroids, doc_clusters=doc_clusters, nprobe=4)
    ivf.rebuild_csr(sign_plane)
    assert ivf.cluster_active_counts.tolist() == [33, 33, 33, 1]
    assert not bool(ivf.dead_cluster_mask[3])

    # Erase doc 99 (sole doc in cluster 3): cluster 3 centroid MUST be zeroed immediately!
    solo_pos = int(ivf.doc_to_pos[99])
    assert solo_pos >= 0
    ivf.erase_row(99)

    assert int(ivf.cluster_active_counts[3]) == 0
    assert bool(ivf.dead_cluster_mask[3])
    assert not ivf.centroids_f16[3].any()
    assert not ivf.centroids_f32[3].any()
    assert not ivf.ivf_sign_plane[solo_pos].any()
    assert int(ivf.doc_clusters[99]) == IVF_UNASSIGNED
    assert ivf.live_cluster_count == 3

    # Construct a query with NEGATIVE dot product against ALL 3 remaining live centroids!
    # Without -inf masking, dead zeroed cluster 3 (dot = 0.0) would beat all negative live dots!
    z_neg = np.zeros(d_key, dtype=np.float32)
    z_neg[0] = -0.5
    z_neg[1] = -0.6
    z_neg[2] = -0.4
    z_neg[4] = 0.5
    z_neg /= np.linalg.norm(z_neg)

    probed = ivf.probe_clusters(z_neg, nprobe=4)
    assert probed.shape == (3,)  # only the 3 live clusters returned
    assert 3 not in probed.tolist()

    assigned = ivf.assign_nearest_centroids(z=z_neg)
    assert int(assigned[0]) != 3 and int(assigned[0]) in (0, 1, 2)

    # Now test update_row emptying a singleton cluster: build a fresh index where doc 99 is sole doc in cluster 3
    ivf2 = IVFRaBitQIndex(d_key=d_key, centroids_f16=centroids, doc_clusters=doc_clusters, nprobe=4)
    ivf2.rebuild_csr(sign_plane)
    new_z_for_99 = z_neg.copy()
    new_sign_for_99 = np.ascontiguousarray(np.packbits((new_z_for_99 >= 0.0).astype(np.uint8)))
    ivf2.update_row(99, new_sign_row=new_sign_for_99, new_z_row=new_z_for_99)
    # Cluster 3 was emptied BEFORE re-assigning doc 99 -> zeroed & marked dead, doc 99 moved to a live cluster!
    assert int(ivf2.cluster_active_counts[3]) == 0
    assert bool(ivf2.dead_cluster_mask[3])
    assert not ivf2.centroids_f16[3].any()
    assert not ivf2.centroids_f32[3].any()
    assert int(ivf2.doc_clusters[99]) in (0, 1, 2)
    assert int(ivf2.cluster_active_counts[int(ivf2.doc_clusters[99])]) == 34
    assert 99 in ivf2.delta_ids


def test_live_append_update_resurrection_and_gdpr_erasure() -> None:
    """Verify O(1) append_delta, doc_clusters length-N sync, resurrection, and complete GDPR erase_row."""
    d_key = 256
    n_init = 512
    rng = np.random.default_rng(77)
    z_init, _ = _make_clustered_unit_data(n_docs=n_init, n_queries=8, d_key=d_key, n_topics=16, seed=77)
    sign_plane = np.ascontiguousarray(np.packbits((z_init >= 0.0).astype(np.uint8), axis=-1))

    ivf = IVFRaBitQIndex.build(z=z_init, sign_plane_u8=sign_plane, nlist=16, nprobe=2, seed=777)
    assert ivf.n_docs == n_init
    assert ivf.ivf_sign_plane is not None and ivf.doc_ids is not None

    # 1. append_delta with rotated vectors -> assigns nearest non-dead centroid + routes via delta_ids
    new_vecs = rng.standard_normal((10, d_key)).astype(np.float32)
    new_vecs /= np.linalg.norm(new_vecs, axis=-1, keepdims=True)
    new_signs = np.ascontiguousarray(np.packbits((new_vecs >= 0.0).astype(np.uint8), axis=-1))
    sign_plane = np.ascontiguousarray(np.concatenate([sign_plane, new_signs], axis=0))

    ivf.append_delta(list(range(n_init, n_init + 6)), new_z=new_vecs[:6])
    for j, extra_id in enumerate(range(n_init + 6, n_init + 10), start=6):
        ivf.append_delta([extra_id], new_z=new_vecs[j : j + 1])
    # Duplicate append must deduplicate delta_ids and preserve exact active counts
    ivf.append_delta([n_init], new_z=new_vecs[0:1])

    assert ivf.n_docs == n_init + 10
    assert ivf.doc_clusters.shape == (n_init + 10,)
    assert ivf.doc_to_pos.shape == (n_init + 10,)
    assert np.all(ivf.doc_clusters[n_init:] < ivf.nlist)
    assert np.all(ivf.doc_to_pos[n_init:] == -1)
    assert set(ivf.delta_ids) == set(range(n_init, n_init + 10))
    assert len(ivf.delta_ids) == 10
    assert int(ivf.cluster_active_counts.sum()) == n_init + 10

    target_new = n_init + 9
    cands, dists = ivf.scan_hamming_numpy(new_vecs[9], new_signs[9], sign_plane, k_cand=5, nprobe=1)
    assert int(cands[0]) == target_new and int(dists[0]) == 0

    # 2. update_row on a CSR-resident doc: old slot zeroed, doc_clusters updated to nearest live centroid
    upd_id = 42
    old_pos = int(ivf.doc_to_pos[upd_id])
    assert old_pos >= 0
    assert ivf.ivf_sign_plane[old_pos].any()
    old_z = z_init[upd_id].copy()
    old_sign = sign_plane[upd_id].copy()

    flipped_z = -old_z
    flipped_sign = np.ascontiguousarray(np.packbits((flipped_z >= 0.0).astype(np.uint8)))
    sign_plane[upd_id] = flipped_sign
    ivf.update_row(upd_id, new_sign_row=flipped_sign, new_z_row=flipped_z)

    assert not ivf.ivf_sign_plane[old_pos].any()
    assert int(ivf.doc_ids[old_pos]) == -1
    assert int(ivf.doc_to_pos[upd_id]) == -1
    assert int(ivf.doc_clusters[upd_id]) < ivf.nlist
    assert upd_id in ivf.delta_ids

    c_new, d_new = ivf.scan_hamming_numpy(flipped_z, flipped_sign, sign_plane, k_cand=5, nprobe=1)
    assert int(c_new[0]) == upd_id and int(d_new[0]) == 0
    c_old, d_old = ivf.scan_hamming_numpy(old_z, old_sign, sign_plane, k_cand=5, nprobe=16)
    if upd_id in c_old:
        loc = int(np.where(c_old == upd_id)[0][0])
        assert int(d_old[loc]) == d_key

    # 3. Erase CSR-resident row, verify 0xFFFF sentinel & zero stale bytes, then RESURRECT it cleanly!
    csr_victim = 100
    victim_pos = int(ivf.doc_to_pos[csr_victim])
    assert victim_pos >= 0
    assert ivf.ivf_sign_plane[victim_pos].any()
    victim_z = z_init[csr_victim].copy()
    victim_sign = sign_plane[csr_victim].copy()

    ivf.erase_row(csr_victim)
    ivf.erase_row(csr_victim)  # idempotent
    assert not ivf.ivf_sign_plane[victim_pos].any()
    assert int(ivf.doc_ids[victim_pos]) == -1
    assert int(ivf.doc_to_pos[csr_victim]) == -1
    assert int(ivf.doc_clusters[csr_victim]) == IVF_UNASSIGNED
    assert csr_victim not in ivf.delta_ids
    c_vic, _ = ivf.scan_hamming_numpy(victim_z, victim_sign, sign_plane, k_cand=20, nprobe=16)
    assert csr_victim not in c_vic

    # Resurrection of erased row via update_row
    res_z = rng.standard_normal(d_key).astype(np.float32)
    res_z /= np.linalg.norm(res_z)
    res_sign = np.ascontiguousarray(np.packbits((res_z >= 0.0).astype(np.uint8)))
    sign_plane[csr_victim] = res_sign
    ivf.update_row(csr_victim, new_sign_row=res_sign, new_z_row=res_z)
    assert int(ivf.doc_clusters[csr_victim]) < ivf.nlist
    assert csr_victim in ivf.delta_ids
    c_res, d_res = ivf.scan_hamming_numpy(res_z, res_sign, sign_plane, k_cand=5, nprobe=1)
    assert int(c_res[0]) == csr_victim and int(d_res[0]) == 0

    # Erase delta-resident row
    ivf.erase_row(target_new)
    assert target_new not in ivf.delta_ids
    assert int(ivf.doc_clusters[target_new]) == IVF_UNASSIGNED
    c_dvic, _ = ivf.scan_hamming_numpy(new_vecs[9], new_signs[9], sign_plane, k_cand=20, nprobe=16)
    assert target_new not in c_dvic

    # 4. Complete GDPR erasure across all rows (all_erased=True -> zero residual centroids & buffers!)
    for idx in range(ivf.n_docs):
        ivf.erase_row(idx, all_erased=(idx == ivf.n_docs - 1))
    assert not ivf.centroids_f16.any()
    assert not ivf.centroids_f32.any()
    assert not ivf.ivf_sign_plane.any()
    assert np.all(ivf.doc_ids == -1)
    assert np.all(ivf.doc_clusters == IVF_UNASSIGNED)
    assert np.all(ivf.cluster_active_counts == 0)
    assert np.all(ivf.dead_cluster_mask)
    assert ivf.delta_ids == []

    c_empty, d_empty = ivf.scan_hamming_numpy(victim_z, victim_sign, sign_plane, k_cand=5, nprobe=4)
    assert np.all(c_empty == -1)
    assert np.all(d_empty == d_key + 1)

    with pytest.raises(IndexError):
        ivf.erase_row(ivf.n_docs)
    with pytest.raises(IndexError):
        ivf.update_row(-1)


def test_skewed_active_mask_fallback_helper_and_exact_recall() -> None:
    """P0 skewed-filter test: fallback triggers when n_probed_active < min(k_cand, n_active)."""
    n_docs, d_key, k_clusters = 1024, 256, 32
    z_docs, z_queries = _make_clustered_unit_data(n_docs=n_docs, n_queries=4, d_key=d_key, n_topics=32, seed=321)
    sign_plane = np.ascontiguousarray(np.packbits((z_docs >= 0.0).astype(np.uint8), axis=-1))

    ivf = IVFRaBitQIndex.build(z=z_docs, sign_plane_u8=sign_plane, nlist=k_clusters, nprobe=2, seed=777)
    zq = z_queries[0]
    qp = np.ascontiguousarray(np.packbits((zq >= 0.0).astype(np.uint8)))

    # Pick a distant cluster NOT in top-2 probed clusters for zq
    top2 = set(ivf.probe_clusters(zq, nprobe=2).tolist())
    far_cluster = next(c for c in range(k_clusters) if c not in top2 and int(ivf.cluster_active_counts[c]) >= 5)
    far_docs = np.flatnonzero(ivf.doc_clusters == far_cluster)[:5]

    skewed_mask = np.zeros(n_docs, dtype=bool)
    skewed_mask[far_docs] = True

    starts, ends, delta_i32 = ivf.get_probe_slices(zq, nprobe=2)
    needs_fb, n_probed = ivf.should_fallback_exact(
        starts, ends, delta_i32, k_cand=10, active_mask=skewed_mask, n_active=5
    )
    assert n_probed == 0
    assert needs_fb is True

    # Automatic fallback inside scan_hamming_numpy must recover ALL 5 docs with exact distances!
    cands, dists = ivf.scan_hamming_numpy(zq, qp, sign_plane, k_cand=10, nprobe=2, active_mask=skewed_mask)
    assert ivf.last_used_exact_fallback is True
    assert set(cands[:5].tolist()) == set(far_docs.tolist())
    assert np.all(cands[5:] == -1)
    assert np.all(dists[:5] <= d_key)

    # Broad mask (all docs active, nprobe=8 >= enough docs for k_cand=10) must NOT trigger fallback
    broad_mask = np.ones(n_docs, dtype=bool)
    needs_fb_broad, n_probed_broad = ivf.should_fallback_exact(
        *ivf.get_probe_slices(zq, nprobe=8), k_cand=10, active_mask=broad_mask, n_active=n_docs
    )
    assert n_probed_broad >= 10
    assert needs_fb_broad is False
    ivf.scan_hamming_numpy(zq, qp, sign_plane, k_cand=10, nprobe=8, active_mask=broad_mask)
    assert ivf.last_used_exact_fallback is False


def test_build_respects_erased_mask() -> None:
    z_docs, _ = _make_clustered_unit_data(n_docs=256, n_queries=4, d_key=128, n_topics=8, seed=55)
    sign_plane = np.ascontiguousarray(np.packbits((z_docs >= 0.0).astype(np.uint8), axis=-1))
    erased = np.zeros(256, dtype=bool)
    erased[:50] = True

    ivf = IVFRaBitQIndex.build(z=z_docs, sign_plane_u8=sign_plane, erased_mask=erased, nlist=8, nprobe=4, seed=123)
    assert np.all(ivf.doc_clusters[:50] == IVF_UNASSIGNED)
    assert np.all(ivf.doc_to_pos[:50] == -1)
    assert ivf.delta_ids == []
    assert ivf.doc_ids is not None and int(ivf.doc_ids.shape[0]) == 206
    assert not np.any(ivf.doc_ids < 50)

    all_erased = np.ones(256, dtype=bool)
    ivf_empty = IVFRaBitQIndex.build(
        z=z_docs, sign_plane_u8=sign_plane, erased_mask=all_erased, nlist=8, nprobe=4, seed=123
    )
    assert not ivf_empty.centroids_f16.any()
    assert np.all(ivf_empty.doc_clusters == IVF_UNASSIGNED)
    assert ivf_empty.doc_ids is not None and ivf_empty.doc_ids.size == 0


def test_serialization_roundtrip_omit_seed_and_fail_closed(tmp_path: pathlib.Path) -> None:
    """Verify export_tensors / from_tensors + .srm v2 safetensors roundtrip, omit_seed, and fail-closed guards."""
    n_docs, d_key, k_clusters = 512, 256, 16
    z_docs, z_queries = _make_clustered_unit_data(n_docs=n_docs, n_queries=10, d_key=d_key, n_topics=16, seed=88)
    sign_plane = np.ascontiguousarray(np.packbits((z_docs >= 0.0).astype(np.uint8), axis=-1))
    erased = np.zeros(n_docs, dtype=bool)
    erased[5] = True
    erased[17] = True

    ivf = IVFRaBitQIndex.build(
        z=z_docs, sign_plane_u8=sign_plane, erased_mask=erased, nlist=k_clusters, nprobe=4, seed=909
    )
    # Append a live doc WITH rotated z (assigned to nearest centroid) + update row 10 WITHOUT vector (delta fallback)
    extra_z = z_queries[0:1]
    extra_sign = np.ascontiguousarray(np.packbits((extra_z >= 0.0).astype(np.uint8), axis=-1))
    sign_plane = np.ascontiguousarray(np.concatenate([sign_plane, extra_sign], axis=0))
    erased = np.concatenate([erased, np.array([False], dtype=bool)])
    ivf.append_delta([n_docs], new_z=extra_z)
    ivf.update_row(10)

    assert ivf.doc_clusters.shape == (n_docs + 1,)
    assert int(ivf.doc_clusters[n_docs]) < k_clusters
    assert int(ivf.doc_clusters[10]) == IVF_UNASSIGNED
    assert int(ivf.doc_clusters[5]) == IVF_UNASSIGNED

    # 1. Standard roundtrip through real .srm v2 safetensors file
    tensors, ivf_meta = ivf.export_tensors(omit_seed=False)
    assert set(tensors.keys()) == {"rabitq.ivf_centroids_f16", "rabitq.ivf_doc_clusters"}
    assert tensors["rabitq.ivf_centroids_f16"].dtype == np.float16
    assert tensors["rabitq.ivf_doc_clusters"].dtype == np.uint16
    assert ivf_meta == {"nlist": k_clusters, "nprobe": 4, "seed": 909}

    srm_path = tmp_path / "test_ivf.srm"
    save_srm_v2(srm_path, tensors, {"ivf": ivf_meta})
    fmt, loaded_tensors, loaded_meta = load_srm_v2(srm_path)
    assert fmt == "v2"

    ivf_reloaded = IVFRaBitQIndex.from_tensors(
        loaded_tensors,
        loaded_meta["ivf"],
        d_key=d_key,
        n_docs=n_docs + 1,
        sign_plane_u8=sign_plane,
        erased_mask=erased,
    )
    assert np.array_equal(ivf_reloaded.centroids_f16, ivf.centroids_f16)
    assert np.array_equal(ivf_reloaded.doc_clusters, ivf.doc_clusters)
    assert ivf_reloaded.nlist == ivf.nlist
    assert ivf_reloaded.nprobe == ivf.nprobe
    assert ivf_reloaded.seed == ivf.seed
    # After reload, n_docs moved directly into its assigned CSR slice; row 10 stays in delta_ids; 5 & 17 remain erased!
    assert ivf_reloaded.delta_ids == [10]
    assert int(ivf_reloaded.doc_to_pos[n_docs]) >= 0
    assert int(ivf_reloaded.doc_to_pos[5]) == -1 and int(ivf_reloaded.doc_to_pos[17]) == -1

    # Querying extra_z finds doc n_docs immediately in reloaded CSR!
    qp0 = np.ascontiguousarray(np.packbits((z_queries[0] >= 0.0).astype(np.uint8)))
    i_rel, d_rel = ivf_reloaded.scan_hamming_numpy(z_queries[0], qp0, sign_plane, k_cand=5, nprobe=4)
    assert int(i_rel[0]) == n_docs and int(d_rel[0]) == 0

    # 2. Tier-2 keyed vault mode: omit_seed=True must emit ZERO seed keys
    t_keyed, m_keyed = ivf.export_tensors(omit_seed=True)
    assert "seed" not in m_keyed
    assert not any("seed" in k.lower() for k in m_keyed)
    with pytest.raises(SRMSecurityError):
        IVFRaBitQIndex.from_tensors(t_keyed, m_keyed, d_key=d_key)
    ivf_keyed = IVFRaBitQIndex.from_tensors(
        t_keyed,
        m_keyed,
        d_key=d_key,
        n_docs=n_docs + 1,
        seed_override=424242,
        sign_plane_u8=sign_plane,
        erased_mask=erased,
    )
    assert ivf_keyed.seed == 424242

    # 3. Fail-closed checks on malformed tensors & metadata (including 1 <= K <= 65534)
    with pytest.raises(SRMSecurityError):
        IVFRaBitQIndex.from_tensors({"rabitq.ivf_centroids_f16": tensors["rabitq.ivf_centroids_f16"]}, ivf_meta)
    with pytest.raises(SRMSecurityError):
        IVFRaBitQIndex.from_tensors({"rabitq.ivf_doc_clusters": tensors["rabitq.ivf_doc_clusters"]}, ivf_meta)

    for bad_val in (np.float16(np.nan), np.float16(np.inf), np.float16(-np.inf)):
        bad_c = tensors["rabitq.ivf_centroids_f16"].copy()
        bad_c[0, 0] = bad_val
        with pytest.raises(SRMSecurityError):
            IVFRaBitQIndex.from_tensors(
                {"rabitq.ivf_centroids_f16": bad_c, "rabitq.ivf_doc_clusters": tensors["rabitq.ivf_doc_clusters"]},
                ivf_meta,
            )

    for bad_cid in (k_clusters, k_clusters + 1, 65534):
        bad_dc = tensors["rabitq.ivf_doc_clusters"].copy()
        bad_dc[0] = np.uint16(bad_cid)
        with pytest.raises(SRMSecurityError):
            IVFRaBitQIndex.from_tensors(
                {"rabitq.ivf_centroids_f16": tensors["rabitq.ivf_centroids_f16"], "rabitq.ivf_doc_clusters": bad_dc},
                ivf_meta,
            )

    with pytest.raises(SRMSecurityError):
        IVFRaBitQIndex.from_tensors(
            {
                "rabitq.ivf_centroids_f16": tensors["rabitq.ivf_centroids_f16"].astype(np.float32),
                "rabitq.ivf_doc_clusters": tensors["rabitq.ivf_doc_clusters"],
            },
            ivf_meta,
        )
    with pytest.raises(SRMSecurityError):
        IVFRaBitQIndex.from_tensors(
            {
                "rabitq.ivf_centroids_f16": tensors["rabitq.ivf_centroids_f16"],
                "rabitq.ivf_doc_clusters": tensors["rabitq.ivf_doc_clusters"].astype(np.int32),
            },
            ivf_meta,
        )

    # K = 0 and K = 65535 strictly rejected (1 <= K <= 65534)
    with pytest.raises(SRMSecurityError):
        IVFRaBitQIndex.from_tensors(tensors, {**ivf_meta, "nlist": 0})
    with pytest.raises(SRMSecurityError):
        IVFRaBitQIndex.from_tensors(tensors, {**ivf_meta, "nlist": 65535})
    with pytest.raises(SRMSecurityError):
        IVFRaBitQIndex.from_tensors(tensors, {**ivf_meta, "nlist": k_clusters + 1})
    with pytest.raises(SRMSecurityError):
        IVFRaBitQIndex.from_tensors(tensors, {**ivf_meta, "nprobe": k_clusters + 1})
    with pytest.raises(SRMSecurityError):
        IVFRaBitQIndex.from_tensors(tensors, {**ivf_meta, "nlist": True})
    with pytest.raises(SRMSecurityError):
        IVFRaBitQIndex.from_tensors(tensors, ivf_meta, d_key=d_key + 8)
    with pytest.raises(SRMSecurityError):
        IVFRaBitQIndex.from_tensors(tensors, ivf_meta, n_docs=n_docs)


def test_disk_overhead_under_3_percent_at_100k() -> None:
    """Verify IVF `.srm` disk overhead is < 3% at N=100,000, D=1024, K=256."""
    n_docs = 100_000
    d_key = 1024
    k_clusters = recommended_nlist(n_docs)
    assert k_clusters == 256

    centroids_f16 = np.zeros((k_clusters, d_key), dtype=np.float16)
    centroids_f16[:, 0] = np.float16(1.0)
    doc_clusters = (np.arange(n_docs, dtype=np.uint32) % k_clusters).astype(np.uint16)

    ivf = IVFRaBitQIndex(d_key=d_key, centroids_f16=centroids_f16, doc_clusters=doc_clusters)
    expected_bytes = k_clusters * d_key * 2 + n_docs * 2  # 524,288 + 200,000 = 724,288 B
    assert ivf.disk_bytes() == expected_bytes
    assert ivf.disk_bytes() == 724_288

    rabitq_4bit_bytes = n_docs * (d_key // 2 + 2)  # 51,400,000 B
    rabitq_2bit_bytes = n_docs * (d_key // 4 + 2)  # 25,800,000 B
    overhead_4bit = ivf.disk_bytes() / rabitq_4bit_bytes
    overhead_2bit = ivf.disk_bytes() / rabitq_2bit_bytes
    assert overhead_4bit < 0.03, f"4-bit overhead {overhead_4bit:.4%} >= 3%"
    assert overhead_2bit < 0.03, f"2-bit overhead {overhead_2bit:.4%} >= 3%"


def test_simd_cpu_slices_bit_exact_parity() -> None:
    """Verify get_probe_slices feeds directly into _simd_cpu.hamming_scan_slices_topk with bit-exact parity."""
    from simeron_recall._simd_cpu import hamming_scan_slices_topk

    n_docs, n_queries, d_key, k_clusters = 2048, 30, 512, 32
    z_docs, z_queries = _make_clustered_unit_data(
        n_docs=n_docs, n_queries=n_queries, d_key=d_key, n_topics=32, seed=2027
    )
    sign_plane = np.ascontiguousarray(np.packbits((z_docs >= 0.0).astype(np.uint8), axis=-1))
    qp_all = np.ascontiguousarray(np.packbits((z_queries >= 0.0).astype(np.uint8), axis=-1))

    ivf = IVFRaBitQIndex.build(z=z_docs, sign_plane_u8=sign_plane, nlist=k_clusters, nprobe=8, seed=777)
    assert ivf.ivf_sign_plane is not None and ivf.doc_ids is not None

    # Exercise delta append, update, erase, and active_mask simultaneously
    extra_z = z_queries[0:3]
    extra_sp = np.ascontiguousarray(np.packbits((extra_z >= 0.0).astype(np.uint8), axis=-1))
    sign_plane = np.ascontiguousarray(np.concatenate([sign_plane, extra_sp], axis=0))
    ivf.append_delta([n_docs, n_docs + 1, n_docs + 2], new_z=extra_z)
    ivf.erase_row(10)
    flipped_z = -z_docs[20]
    flipped_sp = np.ascontiguousarray(np.packbits((flipped_z >= 0.0).astype(np.uint8)))
    sign_plane[20] = flipped_sp
    ivf.update_row(20, new_sign_row=flipped_sp, new_z_row=flipped_z)

    rng = np.random.default_rng(7)
    mask = rng.random(ivf.n_docs) > 0.2
    mask[10] = False

    for qi in range(n_queries):
        zq, qp = z_queries[qi], qp_all[qi]
        starts, ends, delta_i32 = ivf.get_probe_slices(zq, nprobe=8)
        delta_db = np.ascontiguousarray(sign_plane[delta_i32]) if delta_i32.size > 0 else None
        d_simd, i_simd = hamming_scan_slices_topk(
            ivf.ivf_sign_plane,
            ivf.doc_ids,
            starts,
            ends,
            qp,
            64,
            delta_db_u8=delta_db,
            delta_doc_ids_i32=delta_i32 if delta_i32.size > 0 else None,
            active_mask=mask,
        )
        i_np, d_np = ivf.scan_hamming_numpy(
            zq, qp, sign_plane, k_cand=64, nprobe=8, active_mask=mask, fallback_exact_on_skew=False
        )
        n_got = len(i_simd)
        assert np.array_equal(i_simd, i_np[:n_got])
        assert np.array_equal(d_simd.astype(np.int32), d_np[:n_got])

