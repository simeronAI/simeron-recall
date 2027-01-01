"""End-to-end integration, security, and backward-compatibility tests for SIMD CPU kernels + IVF-RaBitQ."""
from __future__ import annotations

import json
import os
import hashlib
import pathlib
import subprocess
import sys

import numpy as np
import pytest
import torch

from simeron_recall import (
    HAS_NATIVE_SIMD,
    SIMD_BACKEND,
    ConformalRaBitQ,
    IVFRaBitQIndex,
    RecallStore,
    SRMSecurityError,
)
from simeron_recall.memory import _validate_srm_v2_payload
from simeron_recall.serialization import load_srm_v2, save_srm_v2


class _DeterministicTestEmbedder:
    """Fast deterministic 128-dim cluster-structured embedder for end-to-end RecallStore IVF tests."""

    def __init__(self, dim: int = 128, n_topics: int = 16, seed: int = 42):
        self.dim = dim
        self.model_id = "test-deterministic-128d"
        rng = np.random.default_rng(seed)
        topics = rng.standard_normal((n_topics, dim)).astype(np.float32)
        topics /= np.linalg.norm(topics, axis=-1, keepdims=True)
        self._topics = topics

    def _encode_one(self, text: str) -> np.ndarray:
        digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
        h = int.from_bytes(digest, "little")
        t_idx = h % len(self._topics)
        rng = np.random.default_rng((h & 0xFFFFFFFF) + 1)
        v = self._topics[t_idx] + 0.15 * rng.standard_normal(self.dim).astype(np.float32)
        v /= max(float(np.linalg.norm(v)), 1e-6)
        return v

    def __call__(self, texts: list[str]) -> torch.Tensor:
        return torch.from_numpy(np.stack([self._encode_one(t) for t in texts], axis=0))


def test_recall_store_ivf_full_lifecycle_keyed_and_encrypted(tmp_path: pathlib.Path) -> None:
    """Full lifecycle: add -> IVF auto-build -> Tier-2 keyed save/load -> update twice (0 dups) ->
    delete + centroid scrub -> resurrect -> skewed where filter -> Tier-3 passphrase save/load -> tamper MAC!
    """
    emb = _DeterministicTestEmbedder(dim=128)
    secret = "k" * 64
    store = RecallStore(
        embedder=emb,
        key_dim=128,
        mode="documents",
        key_bits=4,
        device="cpu",
        secret_key=secret,
        ivf_nlist=16,
        ivf_nprobe=4,
    )

    docs = [f"Topic-{i % 16} AlphaDoc-{i} token_{i} quarterly report value {i * 7}" for i in range(256)]
    metas = [{"tenant": "vip" if i < 12 else "general", "year": 2020 + (i % 7)} for i in range(256)]
    ids = store.add(docs, metadata=metas)
    assert len(ids) == 256
    assert store.rabitq is not None and store.rabitq.ivf is not None
    assert store.rabitq.ivf.nlist == 16

    # Search finds exact doc cleanly with IVF + SIMD
    hits = store.search("AlphaDoc-42 token_42 quarterly report", top_k=5)
    assert any(h.record_id == 42 for h in hits)

    # Skewed metadata filter fallback (only 12 VIP docs out of 256)
    vip_hits = store.search("AlphaDoc-5 token_5 quarterly report", top_k=5, where={"tenant": "vip"})
    assert len(vip_hits) == 5
    assert all(h.record_id < 12 for h in vip_hits)
    assert any(h.record_id == 5 for h in vip_hits)

    # Save Tier 2 keyed archive: verify omit_seed=True (no ivf.seed leak) and inspect has_ivf=True
    t2_path = tmp_path / "vault_t2_ivf.srm"
    store.save(t2_path)
    info = RecallStore.inspect(t2_path)
    assert info["has_ivf"] is True
    assert info["tier2_authenticated"] is True

    _, tensors_raw, meta_raw, _ = load_srm_v2(t2_path, return_envelope=True)
    assert "seed" not in meta_raw["rabitq"]
    assert "seed" not in meta_raw["rabitq"]["ivf"]
    assert "rabitq.ivf_centroids_f16" in tensors_raw
    assert "rabitq.ivf_doc_clusters" in tensors_raw

    # Tamper 1 byte of rabitq.ivf_centroids_f16 -> Tier-2 MAC MUST reject!
    tampered_path = tmp_path / "tampered_ivf.srm"
    bad_t = dict(tensors_raw)
    c_mod = bad_t["rabitq.ivf_centroids_f16"].copy()
    c_mod[0, 0] = np.float16(float(c_mod[0, 0]) + 1.0)
    bad_t["rabitq.ivf_centroids_f16"] = c_mod
    save_srm_v2(tampered_path, tensors=bad_t, metadata=meta_raw, mac_key=None)
    with pytest.raises(SRMSecurityError):
        RecallStore.load(tampered_path, embedder=emb, device="cpu", secret_key=secret)

    # Reload cleanly and perform double-update (0 duplicates), delete, and resurrection
    loaded = RecallStore.load(t2_path, embedder=emb, device="cpu", secret_key=secret)
    assert loaded.rabitq is not None and loaded.rabitq.ivf is not None
    loaded.update(10, "Topic-3 RevisedDoc-10 unique_rev_alpha")
    loaded.update(10, "Topic-9 FinalDoc-10 unique_rev_omega")
    rev_hits = loaded.search("FinalDoc-10 unique_rev_omega", top_k=10)
    rids = [h.record_id for h in rev_hits]
    assert len(rids) == len(set(rids)), f"Duplicate record_ids after double update: {rids}"
    assert 10 in rids

    # Delete and verify erasure + resurrection
    loaded.delete(10)
    assert int(loaded.rabitq.ivf.doc_clusters[10]) == 0xFFFF
    del_hits = loaded.search("FinalDoc-10 unique_rev_omega", top_k=10)
    assert all(h.record_id != 10 for h in del_hits)

    loaded.update(10, "Topic-11 ResurrectedDoc-10 phoenix_token")
    res_hits = loaded.search("ResurrectedDoc-10 phoenix_token", top_k=5)
    assert any(h.record_id == 10 for h in res_hits)

    # Append new batch after reload -> delta synced -> Tier-3 passphrase roundtrip
    more_ids = loaded.add([f"ExtraBatch-{j} zebra_{j}" for j in range(10)])
    assert len(more_ids) == 10
    assert loaded.rabitq.ivf.doc_clusters.shape[0] == 266
    t3_path = tmp_path / "vault_t3_ivf.srm"
    loaded.save(t3_path, passphrase="strong-test-passphrase-2026")
    loaded3 = RecallStore.load(t3_path, embedder=emb, device="cpu", secret_key=secret, passphrase="strong-test-passphrase-2026")
    assert loaded3.n_records == 266
    assert loaded3.rabitq is not None and loaded3.rabitq.ivf is not None
    ex_hits = loaded3.search("ExtraBatch-7 zebra_7", top_k=5)
    assert any(h.record_id == 263 for h in ex_hits)

    # Verify security_report mentions IVF centroids in Tier-2 non-protections
    rep = loaded3.security_report()
    assert any("IVF" in s for s in rep["threat_model"]["does_not_protect_against"])


def test_validate_srm_v2_rejects_malformed_ivf(tmp_path: pathlib.Path) -> None:
    emb = _DeterministicTestEmbedder(dim=128)
    store = RecallStore(embedder=emb, key_dim=128, mode="documents", key_bits=4, device="cpu", ivf_nlist=16, ivf_nprobe=4)
    store.add([f"Doc {i} text" for i in range(64)])
    p = tmp_path / "valid.srm"
    store.save(p)
    _, tensors, meta, _ = load_srm_v2(p, return_envelope=True)

    # 1. Half-present IVF tensors (missing doc_clusters)
    t_half = {k: v for k, v in tensors.items() if k != "rabitq.ivf_doc_clusters"}
    with pytest.raises(SRMSecurityError):
        _validate_srm_v2_payload(t_half, meta)

    # 2. NaN centroid
    t_nan = dict(tensors)
    c_nan = t_nan["rabitq.ivf_centroids_f16"].copy()
    c_nan[0, 0] = np.float16(np.nan)
    t_nan["rabitq.ivf_centroids_f16"] = c_nan
    with pytest.raises(SRMSecurityError):
        _validate_srm_v2_payload(t_nan, meta)

    # 3. OOB cluster ID
    t_oob = dict(tensors)
    d_oob = t_oob["rabitq.ivf_doc_clusters"].copy()
    d_oob[0] = np.uint16(16)  # >= nlist=16 and != 0xFFFF
    t_oob["rabitq.ivf_doc_clusters"] = d_oob
    with pytest.raises(SRMSecurityError):
        _validate_srm_v2_payload(t_oob, meta)

    # 4. Invalid nprobe=0
    m_badp = json.loads(json.dumps(meta))
    m_badp["rabitq"]["ivf"]["nprobe"] = 0
    with pytest.raises(SRMSecurityError):
        _validate_srm_v2_payload(tensors, m_badp)

    # 5. Bool nlist
    m_bool = json.loads(json.dumps(meta))
    m_bool["rabitq"]["ivf"]["nlist"] = True
    with pytest.raises(SRMSecurityError):
        _validate_srm_v2_payload(tensors, m_bool)


def test_backward_compat_shipped_srm_loads_without_ivf() -> None:
    """Shipped pre-built `.srm` files (without IVF tensors) MUST load cleanly with ivf=None and fast SIMD scan."""
    srm_p = pathlib.Path(__file__).resolve().parents[1] / "artifacts_ready" / "squad_1k_zstd.srm"
    if not srm_p.exists():
        pytest.skip("artifacts_ready/squad_1k_zstd.srm not present")
    info = RecallStore.inspect(srm_p)
    assert info["has_ivf"] is False
    assert info["n_records"] == 1000

    _, tensors, meta, _ = load_srm_v2(srm_p, return_envelope=True)
    rq = ConformalRaBitQ.from_tensors(tensors, meta["rabitq"], device="cpu")
    assert rq.ivf is None
    q = torch.randn(1, rq.d_key)
    s_simd, i_simd = rq.search_asymmetric(q, topk=5)
    s_exact, i_exact = rq.search_asymmetric(q, topk=5, exact=True)
    np.testing.assert_array_equal(i_simd, i_exact)
    np.testing.assert_allclose(s_simd, s_exact, atol=1e-5)


def test_conformal_gating_with_ivf_matches_exact() -> None:
    rng = np.random.default_rng(7)
    raw = torch.from_numpy(rng.standard_normal((256, 128)).astype(np.float32))
    rq_ivf = ConformalRaBitQ(torch.zeros(128), torch.zeros((0, 128)), d_key=128, key_bits=1, seed=777, device="cpu", ivf_nlist=16, ivf_nprobe=4)
    rq_ivf.add_batch(raw)
    cal_ivf = rq_ivf.calibrate_conformal(raw, seed=42)

    rq_ex = ConformalRaBitQ(torch.zeros(128), torch.zeros((0, 128)), d_key=128, key_bits=1, seed=777, device="cpu", ivf_nlist=0)
    rq_ex.add_batch(raw)
    cal_ex = rq_ex.calibrate_conformal(raw, seed=42)
    assert cal_ivf == cal_ex

    hits_i, _, s1_i, bidx_i = rq_ivf.query_gated(raw[:16])
    hits_e, _, s1_e, bidx_e = rq_ex.query_gated(raw[:16])
    np.testing.assert_array_equal(hits_i, hits_e)
    np.testing.assert_array_equal(bidx_i, bidx_e)
    np.testing.assert_allclose(s1_i, s1_e, atol=1e-5)


def test_simd_and_numpy_fallback_end_to_end_parity() -> None:
    """Confirm `SIMERON_NO_C_EXT=1` fallback produces identical RecallStore search hits to native SIMD."""
    assert isinstance(HAS_NATIVE_SIMD, bool) and isinstance(SIMD_BACKEND, str)
    code = """
import torch
from simeron_recall import ConformalRaBitQ, ZeroPlaintextLexBloom, HAS_NATIVE_SIMD, SIMD_BACKEND
g = torch.Generator().manual_seed(123)
docs = [f"passage {i} alpha_{i % 17} beta_{i}" for i in range(200)]
vecs = torch.randn((200, 128), generator=g)
q = vecs[37:38]
rq = ConformalRaBitQ(torch.zeros(128), torch.zeros((0, 128)), d_key=128, key_bits=4, seed=777, device="cpu", ivf_nlist=16, ivf_nprobe=4)
rq.add_batch(vecs)
s, idx = rq.search_asymmetric(q, topk=5)
lb = ZeroPlaintextLexBloom(n_bits=1024, device="cpu")
lb.add_batch(docs)
ls, li = lb.search_batch(["passage 37 beta_37"], topk=5)
print(int(idx[0, 0]), round(float(s[0, 0]), 4), int(li[0, 0]), round(float(ls[0, 0]), 4), HAS_NATIVE_SIMD, SIMD_BACKEND)
"""
    env_simd = dict(os.environ)
    env_simd.pop("SIMERON_NO_C_EXT", None)
    r_simd = subprocess.check_output([sys.executable, "-c", code], env=env_simd, text=True).strip().split()
    env_np = dict(os.environ, SIMERON_NO_C_EXT="1")
    r_np = subprocess.check_output([sys.executable, "-c", code], env=env_np, text=True).strip().split()
    assert r_simd[:4] == r_np[:4], f"SIMD {r_simd} != NumPy {r_np}"
    assert r_np[4] == "False" and r_np[5] == "numpy"


def test_recall_store_facts_bare_update_preserves_question_routing() -> None:
    """Bare-string answer update in mode='facts', two_tier=False must preserve the RaBitQ question key."""
    emb = _DeterministicTestEmbedder(dim=128, n_topics=8, seed=19)
    st = RecallStore(embedder=emb, mode="facts", two_tier=False, key_bits=4, device="cpu")
    st.add([
        ("Who discovered penicillin?", "Alexander Fleming"),
        ("What is the capital of Greece?", "Athens"),
        ("What is the boiling point of water?", "100 C"),
    ])
    st.update(1, "City of Athens (updated)")
    hits = st.search("What is the capital of Greece?", top_k=1)
    assert len(hits) == 1 and hits[0].record_id == 1
    assert "City of Athens (updated)" in hits[0].text

