"""Gate G3 + G4 Verification Suite: Encrypted Single-File WAL (`SRMW`), Streaming `SRM2ENC\\x01`,
Parallel `EncryptedZstdVault`, Backward Compatibility, Cryptographic Attack Suite, Torn-Tail
Crash Recovery, GDPR Physical Shredding, and Pure `safetensors.safe_open` Parity.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import struct
import subprocess
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.numpy import save as st_save_bytes

from simeron_recall import (
    EncryptedZstdVault,
    RecallMemory,
    RecallStore,
    SRMSecurityError,
    get_num_threads,
    set_num_threads,
)
from simeron_recall.serialization import (
    CommitReceipt,
    WAL_FLAG_ENCRYPTED,
    WAL_FLAG_INNER_T2_MAC,
    WAL_FLAG_TIER2,
    WAL_FLAG_TIER3,
    WAL_HDR_FMT,
    WAL_HDR_LEN,
    WAL_MAGIC,
    WAL_OP_ADD,
    WAL_VEC_RAW_F16,
    WAL_VERSION,
    _ENC_HDR_FMT_V1,
    _ENC_HDR_LEN_V1,
    _ENC_MAGIC_V0,
    _ENC_MAGIC_V1,
    _derive_aead_key,
    build_wal_aad,
    build_wal_frame,
    compute_wal_h0,
    derive_wal_keys,
    load_srm_v2,
    save_srm_v2,
)


# ---------------------------------------------------------------------------
# Lightweight deterministic test fixtures (zero external model downloads)
# ---------------------------------------------------------------------------
def _make_tok_embedder(dim: int = 64):
    def _fn(texts: list[str]) -> torch.Tensor:
        rows = []
        for t in texts:
            acc = torch.zeros(dim, dtype=torch.float32)
            toks = t.lower().replace(",", " ").replace(".", " ").replace("?", " ").split()
            if not toks:
                toks = ["empty"]
            for tok in toks:
                seed = int.from_bytes(hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest(), "little") % (2**31 - 1)
                g = torch.Generator().manual_seed(seed)
                acc += torch.randn(dim, generator=g)
            rows.append(F.normalize(acc, dim=-1))
        return torch.stack(rows, dim=0)

    _fn.model_id = "toy/wal-embedder"  # type: ignore[attr-defined]
    _fn.dim = dim  # type: ignore[attr-defined]
    return _fn


class _MiniTok:
    eos_token_id = 0
    pad_token_id = 0
    unk_token_id = 99
    chat_template = None

    def __init__(self) -> None:
        self._w2i = {"<eos>": 0, "Yes": 1, "No": 2, "|": 3, "<unk>": 99}
        self._i2w = {v: k for k, v in self._w2i.items()}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids = []
        for tok in text.strip().split():
            if tok not in self._w2i:
                idx = len(self._w2i) + 10
                while idx in self._i2w:
                    idx += 1
                self._w2i[tok] = idx
                self._i2w[idx] = tok
            ids.append(self._w2i[tok])
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        out = []
        for i in ids:
            ii = int(i)
            if skip_special_tokens and ii in (0, 99):
                continue
            out.append(self._i2w.get(ii, ""))
        return " ".join(out)

    def convert_tokens_to_ids(self, sp: str) -> int:
        return self._w2i.get(sp, self.unk_token_id)

    def __call__(self, text: str, return_tensors: str = "pt"):
        t = torch.tensor([self.encode(text) or [1]], dtype=torch.long)

        class _Enc(dict):
            def to(self, dev):
                return _Enc({k: v.to(dev) for k, v in self.items()})

        return _Enc({"input_ids": t, "attention_mask": torch.ones_like(t)})


class _MiniLLM(torch.nn.Module):
    def __init__(self, vocab: int = 256, d: int = 32) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(7)
        self.emb = torch.nn.Embedding(vocab, d)
        with torch.no_grad():
            self.emb.weight.copy_(torch.randn((vocab, d), generator=g))

    def get_input_embeddings(self):
        return self.emb

    def generate(self, input_ids=None, inputs_embeds=None, attention_mask=None, max_new_tokens=8, **kwargs):
        dev = inputs_embeds.device if inputs_embeds is not None else input_ids.device
        if inputs_embeds is not None:
            return torch.tensor([[1, 0]], dtype=torch.long, device=dev)
        return torch.cat([input_ids, torch.tensor([[2, 0]], dtype=torch.long, device=dev)], dim=1)


SEC_KEY = "a1b2c3d4e5f60718293a4b5c6d7e8f90"
PASSPHRASE = "correct-horse-battery-staple-2027"


# ---------------------------------------------------------------------------
# 1. Parallel EncryptedZstdVault Exact Size Parity + Zero-Copy Streaming Save
# ---------------------------------------------------------------------------
def test_parallel_zstd_vault_exact_size_parity_and_streaming_multichunk(tmp_path: pathlib.Path) -> None:
    """Verify multi-threaded `EncryptedZstdVault.add_batch()` produces 0.000% disk bloat & exact parity,
    and zero-copy streaming save/load handles >4 MiB multi-chunk payloads across Tier 1, 2, and 3.
    """
    texts = [
        f"Record #{i:04d}: Directive-{2020 + (i % 7)}/{i:03d} sets reserve ratio to {10 + (i % 40)}% for entity-{i % 29}."
        for i in range(640)
    ]
    prev_t = get_num_threads()
    try:
        # Unencrypted zstd level=9: 1 thread vs 8 threads -> bit-for-bit identical blob!
        set_num_threads(1)
        v1 = EncryptedZstdVault(block_size=16, zstd_level=9, aead_key=None)
        v1.add_batch(texts)
        t1, m1 = v1.export_tensors()

        set_num_threads(8)
        v8 = EncryptedZstdVault(block_size=16, zstd_level=9, aead_key=None)
        v8.add_batch(texts)
        t8, m8 = v8.export_tensors()

        assert len(v8.buckets) == 40
        assert np.array_equal(t1["vault.blob"], t8["vault.blob"])
        assert np.array_equal(t1["vault.offsets"], t8["vault.offsets"])
        assert m1 == m8
        assert v8.get_batch(list(range(len(texts)))) == texts

        # Encrypted zstd level=9: exact byte-length parity (0.000% bloat!) and full round-trip
        key = hashlib.sha256(b"parallel-vault-parity-key").digest()
        set_num_threads(1)
        ve1 = EncryptedZstdVault(block_size=16, zstd_level=9, aead_key=key)
        ve1.add_batch(texts)
        te1, _ = ve1.export_tensors()

        set_num_threads(8)
        ve8 = EncryptedZstdVault(block_size=16, zstd_level=9, aead_key=key)
        ve8.add_batch(texts)
        te8, me8 = ve8.export_tensors()

        assert te1["vault.blob"].shape == te8["vault.blob"].shape
        assert np.array_equal(te1["vault.offsets"], te8["vault.offsets"])
        re_ve8 = EncryptedZstdVault.from_tensors(te8, me8, aead_key=key)
        assert re_ve8.get_batch(list(range(len(texts)))) == texts
        # Incremental partial tail + parallel chunk fill
        ve8.add_batch(["tail-a", "tail-b"] + [f"extra-{j}" for j in range(160)])
        assert ve8.n_records == 640 + 162
        assert ve8.get(640) == "tail-a" and ve8.get(641) == "tail-b" and ve8.get(801) == "extra-159"
    finally:
        set_num_threads(prev_t)

    # Zero-copy streaming save/load across >4 MiB chunk boundary (Tier 1, Tier 2, Tier 3)
    rng = np.random.default_rng(42)
    big_u8 = rng.integers(0, 256, size=(5 * 1024 * 1024 + 137,), dtype=np.uint8)
    big_f16 = rng.standard_normal((128, 64)).astype(np.float16)
    tensors = {"big.u8": big_u8, "big.f16": big_f16, "empty.u8": np.zeros(0, dtype=np.uint8)}
    meta = {"mode": "documents", "backend": "zstd", "n_records": 0, "snapshot_epoch": 1}

    p_t1 = tmp_path / "stream_t1.srm"
    save_srm_v2(p_t1, tensors, meta)
    # Must be 100% pure safetensors readable by Hugging Face safe_open!
    with safe_open(str(p_t1), framework="numpy", device="cpu") as sf:
        assert np.array_equal(sf.get_tensor("big.u8"), big_u8)
        assert np.array_equal(sf.get_tensor("big.f16"), big_f16)
        assert sf.get_tensor("empty.u8").shape == (0,)

    p_t3 = tmp_path / "stream_t3.srm"
    save_srm_v2(p_t3, tensors, meta, passphrase=PASSPHRASE)
    raw_t3 = p_t3.read_bytes()
    assert raw_t3.startswith(_ENC_MAGIC_V1)
    fmt, loaded_t, loaded_m = load_srm_v2(p_t3, passphrase=PASSPHRASE)
    assert fmt == "v2" and loaded_m["snapshot_epoch"] == 1
    assert np.array_equal(loaded_t["big.u8"], big_u8)
    assert np.array_equal(loaded_t["big.f16"], big_f16)
    assert loaded_t["empty.u8"].shape == (0,)


# ---------------------------------------------------------------------------
# 2. v1.0.0 Backward Compatibility (`SRM2ENC\x00` + Legacy Unencrypted) & Auto-Upgrade
# ---------------------------------------------------------------------------
def test_v100_backward_compat_and_auto_upgrade(tmp_path: pathlib.Path) -> None:
    """Verify v1.0.0 `SRM2ENC\\x00` (48B header) and unencrypted archives load cleanly and auto-upgrade on open()+commit()."""
    emb = _make_tok_embedder(64)
    tok = _MiniTok()
    llm = _MiniLLM()

    # 1. Legacy v1.0.0 SRM2ENC\x00 (48-byte header) via compat_v10=True
    p_v10_enc = tmp_path / "legacy_v10_enc.srm"
    st = RecallStore(embedder=emb, key_dim=64, device="cpu", secret_key=SEC_KEY)
    st.add(["Legacy encrypted clause alpha Directive-2024/10", "Legacy encrypted clause beta Directive-2024/20"])
    st.save(p_v10_enc, passphrase=PASSPHRASE, compat_v10=True)
    assert p_v10_enc.read_bytes().startswith(_ENC_MAGIC_V0)

    info_v10 = RecallStore.inspect(p_v10_enc, passphrase=PASSPHRASE)
    assert info_v10["srm2enc_encrypted"] is True and info_v10["srm2enc_version"] == 0
    assert info_v10["wal_active"] is False

    # Loadable in both RecallStore and RecallMemory
    rel_st = RecallStore.load(p_v10_enc, embedder=emb, device="cpu", secret_key=SEC_KEY, passphrase=PASSPHRASE)
    assert rel_st.n_records == 2 and "Directive-2024/10" in rel_st.search("Directive-2024/10", top_k=1)[0].text
    rel_mem = RecallMemory.load(p_v10_enc, model=llm, tokenizer=tok, embedder=emb, device="cpu", secret_key=SEC_KEY, passphrase=PASSPHRASE)
    assert rel_mem.n_records == 2

    # Open + commit auto-upgrades SRM2ENC\x00 -> SRM2ENC\x01, and subsequent commit appends fast WAL frame!
    with RecallStore.open(p_v10_enc, embedder=emb, device="cpu", secret_key=SEC_KEY, passphrase=PASSPHRASE) as opened:
        opened.add(["Upgraded v1.1 clause gamma Directive-2026/30"])
        r1 = opened.commit()
        assert r1.compacted is True and r1.frame_seq == 0
        assert p_v10_enc.read_bytes().startswith(_ENC_MAGIC_V1)

        opened.add(["Fast WAL delta clause delta Directive-2026/40"])
        r2 = opened.commit()
        assert r2.compacted is False and r2.frame_seq == 1
        assert opened.wal_stats()["wal_active"] is True

    re_upg = RecallStore.load(
        p_v10_enc, embedder=emb, device="cpu", secret_key=SEC_KEY, passphrase=PASSPHRASE, expected_tip_hash=r2.tip_hash_hex
    )
    assert re_upg.n_records == 4
    assert "Directive-2026/40" in re_upg.search("Directive-2026/40", top_k=1)[0].text

    # 2. Legacy v1.0.0 unencrypted Tier-1 archive (no snapshot_epoch / no wal_anchor_hex in srm_meta_json)
    p_v10_t1 = tmp_path / "legacy_v10_t1.srm"
    st_t1 = RecallStore(embedder=emb, key_dim=64, device="cpu")
    st_t1.add(["Public v1.0 doc zero", "Public v1.0 doc one"])
    t_raw, m_raw = st_t1._export_srm_v2()
    m_raw["version"] = "1.0.0"
    m_raw.pop("snapshot_epoch", None)
    m_raw.pop("wal_anchor_hex", None)
    p_v10_t1.write_bytes(st_save_bytes(t_raw, metadata={"srm_format": "2.0", "srm_meta_json": json.dumps(m_raw, separators=(",", ":"))}))

    with RecallStore.open(p_v10_t1, embedder=emb, device="cpu") as o_t1:
        o_t1.add(["Appended WAL doc two"])
        rec = o_t1.commit()
        assert rec.compacted is False and rec.frame_seq == 1
    re_t1 = RecallStore.load(p_v10_t1, embedder=emb, device="cpu", expected_tip_hash=rec.tip_hash_hex)
    assert re_t1.n_records == 3 and re_t1.vault.get(2) == "Appended WAL doc two"  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# 3. Single-Doc Commit Round-Trip Parity Across All 4 Security Tiers, Facts, Empty Base, RecallMemory
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "tier_name,sec_key,passphrase",
    [
        ("tier1_plain", None, None),
        ("tier2_keyed", SEC_KEY, None),
        ("tier3_pass", None, PASSPHRASE),
        ("tier23_both", SEC_KEY, PASSPHRASE),
    ],
)
def test_wal_roundtrip_all_tiers_add_update_delete_meta_and_crossload(
    tmp_path: pathlib.Path,
    tier_name: str,
    sec_key: str | None,
    passphrase: str | None,
) -> None:
    """Full lifecycle: empty base + WAL, single-doc ADD/UPDATE/DELETE, metadata filters,
    cached scrypt key zeroing on close(), RecallMemory cross-load, inspect(), and pure safetensors after compact().
    """
    emb = _make_tok_embedder(64)
    tok = _MiniTok()
    llm = _MiniLLM()
    p = tmp_path / f"{tier_name}.srm"

    # Open brand-new non-existent file (empty base + WAL!)
    store = RecallStore.open(
        p,
        embedder=emb,
        key_dim=64,
        device="cpu",
        secret_key=sec_key,
        passphrase=passphrase,
        shred_on_delete=False,
    )
    key_buf_ref = store._cached_scrypt_key
    if passphrase is not None:
        assert key_buf_ref is not None and len(key_buf_ref) == 32 and any(b != 0 for b in key_buf_ref)

    # Frame 1: single-doc ADD with string + int metadata
    ids0 = store.add(["Alpha clause Directive-2024/11 threshold 10000 EUR"], metadata=[{"tenant": "acme", "year": 2024}])
    assert ids0 == [0]
    r1 = store.commit()
    assert isinstance(r1, CommitReceipt) and r1.compacted is False and r1.frame_seq == 1

    # Frame 2: second single-doc ADD
    ids1 = store.add(["Beta clause Directive-2025/22 threshold 20000 EUR"], metadata=[{"tenant": "beta", "year": 2025}])
    assert ids1 == [1]
    r2 = store.commit()
    assert r2.compacted is False and r2.frame_seq == 2

    # Frame 3: UPDATE doc 0 (new text + updated metadata)
    store.update(0, "Alpha clause AMENDED Directive-2026/99 threshold 99000 EUR", metadata={"tenant": "acme", "year": 2026})
    r3 = store.commit()
    assert r3.compacted is False and r3.frame_seq == 3

    # Frame 4: fast tombstone DELETE doc 1 (shred_on_delete=False)
    store.delete(1)
    r4 = store.commit()
    assert r4.compacted is False and r4.frame_seq == 4
    ws = store.wal_stats()
    assert ws["wal_active"] is True and ws["wal_pending_frames"] == 4
    assert ws["wal_uncompacted_deletes"] == 1 and ws["gdpr_erasure_compacted"] is False
    sr = store.security_report()
    assert sr["wal_active"] is True and sr["gdpr_erasure_compacted"] is False

    store.close()
    # Cached scrypt key MUST be zeroed in-place on close()!
    if key_buf_ref is not None:
        assert all(b == 0 for b in key_buf_ref)
    with pytest.raises(RuntimeError, match="closed"):
        store.commit()

    # Inspect on WAL-appended file (with credentials)
    info = RecallStore.inspect(p, passphrase=passphrase, secret_key=sec_key)
    assert info["wal_active"] is True and info["wal_pending_frames"] == 4
    assert info["wal_pending_bytes"] > 0 and info["wal_uncompacted_deletes"] == 1
    assert info["gdpr_erasure_compacted"] is False and info["n_records"] == 2
    assert info["tip_hash_hex"] == r4.tip_hash_hex

    # Also inspect Tier-2/Tier-2+3 WITHOUT secret_key (header-only scan must not fail!)
    if sec_key is not None:
        info_nokey = RecallStore.inspect(p, passphrase=passphrase)
        assert info_nokey["wal_active"] is True and info_nokey["wal_pending_frames"] == 4
        assert info_nokey["gdpr_erasure_compacted"] is None

    # Reload via RecallStore.load() with pinned expected_tip_hash
    reloaded = RecallStore.load(
        p, embedder=emb, device="cpu", secret_key=sec_key, passphrase=passphrase, expected_tip_hash=r4.tip_hash_hex
    )
    assert reloaded.n_records == 2 and 1 in reloaded.tombstones
    assert reloaded.wal_stats()["wal_uncompacted_deletes"] == 1
    assert reloaded.wal_stats()["gdpr_erasure_compacted"] is False
    hits = reloaded.search("Directive-2026/99", top_k=3, where={"tenant": "acme", "year": {">=": 2026}})
    assert len(hits) == 1 and hits[0].record_id == 0 and "99000 EUR" in hits[0].text
    assert reloaded.search("Directive-2025/22", top_k=3, where={"tenant": "beta"}) == []

    # Cross-load the WAL-appended file seamlessly into RecallMemory!
    mem = RecallMemory.load(
        p,
        model=llm,
        tokenizer=tok,
        embedder=emb,
        device="cpu",
        secret_key=sec_key,
        passphrase=passphrase,
        expected_tip_hash=r4.tip_hash_hex,
    )
    assert mem.n_records == 2 and 1 in mem.tombstones
    assert mem.vault is not None and "99000 EUR" in (mem.vault.get(0) or "")
    assert mem.vault.get(1) is None

    # Compact and verify pure safetensors on Tier 1/2 and clean state on all tiers
    with RecallStore.open(p, embedder=emb, device="cpu", secret_key=sec_key, passphrase=passphrase) as s2:
        rc = s2.compact()
        assert rc.compacted is True and rc.frame_seq == 0 and rc.snapshot_epoch == 2
        assert s2.wal_stats()["wal_active"] is False
        assert s2.wal_stats()["gdpr_erasure_compacted"] is True

    if passphrase is None:
        # Pure Hugging Face safetensors.safe_open() verification on compacted Tier 1 & Tier 2!
        with safe_open(str(p), framework="numpy", device="cpu") as sf:
            assert "vault.blob" in sf.keys()
            assert "srm_meta_json" in (sf.metadata() or {})
    else:
        assert p.read_bytes().startswith(_ENC_MAGIC_V1)


def test_wal_facts_mode_bare_answer_update_and_save_append(tmp_path: pathlib.Path) -> None:
    """Verify `mode='facts'` empty base + WAL ABTT/conformal parity, bare-answer update preserving question
    embedding & `|` suffix, `save(..., append=True)`, and auto-compact threshold triggers.
    """
    emb = _make_tok_embedder(64)
    p = tmp_path / "facts_wal.srm"

    facts = [(f"What is project code {i}?", f"CODE-{i}") for i in range(12)]
    with RecallStore.open(p, embedder=emb, key_dim=64, mode="facts", device="cpu", secret_key=SEC_KEY) as st:
        st.add(facts)
        r1 = st.commit()
        assert r1.compacted is False and r1.frame_seq == 1
        tau_hi_orig = st.rabitq.tau_hi  # type: ignore[union-attr]
        rq_row3_before = st.rabitq.packed_sign[3].copy()  # type: ignore[index]

        # Bare-answer update MUST preserve question embedding and `| Question` suffix!
        st.update(3, "UPDATED-CODE-3")
        r2 = st.commit()
        assert r2.compacted is False and r2.frame_seq == 2
        assert np.array_equal(st.rabitq.packed_sign[3], rq_row3_before)  # type: ignore[index]

    re_f = RecallStore.load(p, embedder=emb, device="cpu", secret_key=SEC_KEY, expected_tip_hash=r2.tip_hash_hex)
    assert re_f.n_records == 12
    assert re_f.rabitq is not None and abs(re_f.rabitq.tau_hi - tau_hi_orig) < 1e-5
    assert np.array_equal(re_f.rabitq.packed_sign[3], rq_row3_before)  # type: ignore[index]
    assert re_f.vault is not None and re_f.vault.get(3) == "UPDATED-CODE-3 | What is project code 3?"

    # Test save(..., append=True) from a loaded store
    re_f.add([("What is project code 12?", "CODE-12")])
    r3 = re_f.save(p, append=True)
    assert r3 is not None and r3.compacted is False and r3.frame_seq == 3
    re_f2 = RecallStore.load(p, embedder=emb, device="cpu", secret_key=SEC_KEY, expected_tip_hash=r3.tip_hash_hex)
    assert re_f2.n_records == 13 and re_f2.vault.get(12) == "CODE-12 | What is project code 12?"  # type: ignore[union-attr]

    # Auto-compact trigger on auto_compact_ops
    p_ac = tmp_path / "auto_compact.srm"
    with RecallStore.open(p_ac, embedder=emb, key_dim=64, device="cpu", auto_compact_ops=3) as st_ac:
        st_ac.add(["doc a"])
        assert st_ac.commit().compacted is False
        st_ac.add(["doc b"])
        assert st_ac.commit().compacted is False
        st_ac.add(["doc c"])
        rec_ac = st_ac.commit()
        assert rec_ac.compacted is True and rec_ac.frame_seq == 0 and rec_ac.snapshot_epoch == 2
        assert st_ac.wal_stats()["wal_active"] is False


# ---------------------------------------------------------------------------
# 4. 0/20 Plaintext Leak Probe on Tier-2 WAL and Tier-3 WAL Raw Bytes
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "label,sec_key,passphrase",
    [
        ("tier2_wal", SEC_KEY, None),
        ("tier3_wal", None, PASSPHRASE),
        ("tier23_wal", SEC_KEY, PASSPHRASE),
    ],
)
def test_zero_of_twenty_plaintext_leak_probe_wal(
    tmp_path: pathlib.Path,
    label: str,
    sec_key: str | None,
    passphrase: str | None,
) -> None:
    """Scan raw `.srm` file bytes (base + encrypted WAL frames) for 20 secret canaries: MUST find 0/20!"""
    emb = _make_tok_embedder(64)
    p = tmp_path / f"leak_probe_{label}.srm"
    canaries = [f"TOPSECRET-CANARY-{i:02d}-{hashlib.sha256(str(i).encode()).hexdigest()[:10]}" for i in range(20)]

    # Base snapshot holds 10 canaries, WAL frames hold 10 more (adds + updates + string metadata)
    base_store = RecallStore(embedder=emb, key_dim=64, device="cpu", secret_key=sec_key)
    base_store.add(
        [f"Base passage with secret {canaries[i]}" for i in range(10)],
        metadata=[{"tenant": canaries[i], "year": 2025} for i in range(10)],
    )
    base_store.save(p, passphrase=passphrase)

    with RecallStore.open(p, embedder=emb, device="cpu", secret_key=sec_key, passphrase=passphrase) as st:
        for i in range(10, 16):
            st.add([f"WAL added passage with secret {canaries[i]}"], metadata=[{"tenant": canaries[i], "year": 2026}])
            r = st.commit()
            assert r.compacted is False
        for idx, i in enumerate(range(16, 20)):
            st.update(idx, f"WAL updated passage with secret {canaries[i]}", metadata={"tenant": canaries[i], "year": 2027})
            r = st.commit()
            assert r.compacted is False

    raw = p.read_bytes()
    leaks = [c for c in canaries if c.encode("utf-8") in raw]
    assert len(leaks) == 0, f"Plaintext leak detected in {label}: {leaks}"


# ---------------------------------------------------------------------------
# 5. Cryptographic Attack Suite (12 Distinct Hostile Attacks)
# ---------------------------------------------------------------------------
def _locate_wal_frames(raw: bytes, base_end: int) -> list[tuple[int, int]]:
    """Return `[(start, end), ...]` byte ranges of every WAL frame starting at `base_end`."""
    frames: list[tuple[int, int]] = []
    pos = base_end
    while pos < len(raw):
        magic, ver, flags, reserved, seq, fsalt, nonce, blen = struct.unpack_from(WAL_HDR_FMT, raw, pos)
        assert magic == WAL_MAGIC
        tag_len = 16 if (flags & WAL_FLAG_ENCRYPTED) else 32
        inner_len = 32 if (flags & WAL_FLAG_INNER_T2_MAC) else 0
        end = pos + WAL_HDR_LEN + blen + tag_len + inner_len
        frames.append((pos, end))
        pos = end
    return frames


def test_crypto_attack_suite_tamper_swap_delete_splice_epoch_downgrade_forgery_oom_tip_lock(
    tmp_path: pathlib.Path,
) -> None:
    """Comprehensive fail-closed cryptographic attack suite across Tier 2, Tier 3, and Tier 2+3 WAL."""
    emb = _make_tok_embedder(64)
    tok = _MiniTok()
    llm = _MiniLLM()

    # Build a Tier-2+3 store with base + 3 WAL frames
    p_a = tmp_path / "file_a.srm"
    with RecallStore.open(p_a, embedder=emb, key_dim=64, device="cpu", secret_key=SEC_KEY, passphrase=PASSPHRASE) as sa:
        sa.add(["Base doc A0"])
        sa.compact()  # epoch 2 base
        base_end_a = sa._base_file_bytes

        sa.add(["WAL doc A1"])
        r1 = sa.commit()
        sa.add(["WAL doc A2"])
        r2 = sa.commit()
        sa.add(["WAL doc A3"])
        r3 = sa.commit()

    raw_a = p_a.read_bytes()
    frames_a = _locate_wal_frames(raw_a, base_end_a)
    assert len(frames_a) == 3

    def _expect_fail(bad_bytes: bytes, label: str, *, expected_tip: str | None = None) -> None:
        bp = tmp_path / f"attack_{label}.srm"
        bp.write_bytes(bad_bytes)
        with pytest.raises(SRMSecurityError):
            RecallStore.load(
                bp, embedder=emb, device="cpu", secret_key=SEC_KEY, passphrase=PASSPHRASE, expected_tip_hash=expected_tip
            )

    f0_s, f0_e = frames_a[0]
    f1_s, f1_e = frames_a[1]
    f2_s, f2_e = frames_a[2]

    # 1. 1-bit flip in header (flags, seq, frame_salt, nonce, reserved)
    for name, rel_off in [("flags", 5), ("reserved", 6), ("seq", 8), ("fsalt", 16), ("nonce", 32)]:
        b = bytearray(raw_a)
        b[f0_s + rel_off] ^= 0x01
        _expect_fail(bytes(b), f"hdr_flip_{name}")

    # 2. 1-bit flip in WAL frame body
    b = bytearray(raw_a)
    b[f1_s + WAL_HDR_LEN] ^= 0x01
    _expect_fail(bytes(b), "body_flip")

    # 3. 1-bit flip in WAL frame GCM tag AND in trailing inner_t2_mac
    b = bytearray(raw_a)
    b[f1_e - 33] ^= 0x01  # last byte of 16B GCM tag
    _expect_fail(bytes(b), "gcm_tag_flip")

    b = bytearray(raw_a)
    b[f1_e - 1] ^= 0x01  # last byte of 32B inner_t2_mac
    _expect_fail(bytes(b), "inner_mac_flip")

    # 4. Frame swap (swap frame 1 and frame 2)
    swapped = raw_a[:f0_s] + raw_a[f1_s:f1_e] + raw_a[f0_s:f0_e] + raw_a[f2_s:f2_e]
    _expect_fail(swapped, "frame_swap")

    # 5. Middle deletion (drop frame 2, keep frame 1 and frame 3)
    mid_del = raw_a[:f1_s] + raw_a[f2_s:f2_e]
    _expect_fail(mid_del, "middle_delete")

    # 6. Cross-file splice: File B with IDENTICAL secret_key & passphrase -> splice frame 1 of B onto base of A!
    p_b = tmp_path / "file_b.srm"
    with RecallStore.open(p_b, embedder=emb, key_dim=64, device="cpu", secret_key=SEC_KEY, passphrase=PASSPHRASE) as sb:
        sb.add(["Base doc B0"])
        sb.compact()
        base_end_b = sb._base_file_bytes
        sb.add(["WAL doc B1"])
        sb.commit()
    raw_b = p_b.read_bytes()
    fb0_s, fb0_e = _locate_wal_frames(raw_b, base_end_b)[0]
    spliced = raw_a[:base_end_a] + raw_b[fb0_s:fb0_e]
    _expect_fail(spliced, "cross_file_splice")

    # 7. Cross-compaction epoch replay: compact A to epoch 3, replay epoch-2 frame 1 onto epoch-3 base!
    p_ep = tmp_path / "epoch_replay.srm"
    p_ep.write_bytes(raw_a)
    with RecallStore.open(p_ep, embedder=emb, device="cpu", secret_key=SEC_KEY, passphrase=PASSPHRASE) as sep:
        rc = sep.compact()
        assert rc.snapshot_epoch == 3
    ep3_base = p_ep.read_bytes()
    _expect_fail(ep3_base + raw_a[f0_s:f0_e], "cross_epoch_replay")

    # 8. Tier-2 and Tier-3 downgrade to unencrypted WAL flag (valid Tier-1 frame appended to Tier-2 / Tier-3!)
    p_t2 = tmp_path / "downgrade_t2.srm"
    with RecallStore.open(p_t2, embedder=emb, key_dim=64, device="cpu", secret_key=SEC_KEY) as st2:
        st2.add(["Keyed base"])
        st2.compact()
        h0_t2 = st2._wal_tip_hash
        anc_t2 = st2._file_anchor_salt
        ep_t2 = st2._snapshot_epoch
    assert h0_t2 is not None and anc_t2 is not None
    plain_frame, _ = build_wal_frame(
        ops=[{"op": WAL_OP_ADD, "start_rid": 1, "mode": "documents", "vec_codec": WAL_VEC_RAW_F16, "vec_payload": np.zeros((1, 64), dtype="<f2").tobytes(), "vals_txt": ["Injected plaintext"]}],
        frame_seq=1,
        file_anchor_salt=anc_t2,
        snapshot_epoch=ep_t2,
        prev_hash=h0_t2,
        wal_enc_key=None,
        inner_t2_mac_key=None,
        base_security_flags=0,
    )
    p_t2_down = tmp_path / "downgrade_t2_attack.srm"
    p_t2_down.write_bytes(p_t2.read_bytes() + plain_frame)
    with pytest.raises(SRMSecurityError, match="downgraded|mismatched"):
        RecallStore.load(p_t2_down, embedder=emb, device="cpu", secret_key=SEC_KEY)

    # Also test Tier-3 downgrade to unencrypted frame!
    hdr_a = raw_a[:_ENC_HDR_LEN_V1]
    _, salt_a, _, sn, sr, sp, base_ct_len_a, epoch_a = struct.unpack(_ENC_HDR_FMT_V1, hdr_a)
    base_tag_a = raw_a[_ENC_HDR_LEN_V1 + base_ct_len_a - 16 : _ENC_HDR_LEN_V1 + base_ct_len_a]
    h0_a = compute_wal_h0(salt_a, epoch_a, base_ct_len_a, base_tag_a)
    plain_frame_t3, _ = build_wal_frame(
        ops=[{"op": WAL_OP_ADD, "start_rid": 1, "mode": "documents", "vec_codec": WAL_VEC_RAW_F16, "vec_payload": np.zeros((1, 64), dtype="<f2").tobytes(), "vals_txt": ["Injected"]}],
        frame_seq=1,
        file_anchor_salt=salt_a,
        snapshot_epoch=epoch_a,
        prev_hash=h0_a,
        wal_enc_key=None,
        inner_t2_mac_key=None,
        base_security_flags=0,
    )
    _expect_fail(raw_a[:base_end_a] + plain_frame_t3, "tier3_downgrade_plain")

    # 9. Tier-3 passphrase WITHOUT secret_key forgery (`inner_t2_mac`)!
    # Attacker knows PASSPHRASE (derives real scrypt_key) but does NOT know SEC_KEY.
    scrypt_key_attacker = _derive_aead_key(PASSPHRASE, salt_a, n=sn, r=sr, p=sp)
    t3_only_wk, _, _ = derive_wal_keys(
        scrypt_key=scrypt_key_attacker,
        t2_wal_enc_key=None,
        t2_wal_inner_mac_key=None,
        file_anchor_salt=salt_a,
        snapshot_epoch=epoch_a,
    )
    # 9a: Forged Tier-3 frame omitting WAL_FLAG_INNER_T2_MAC
    forged_no_inner, _ = build_wal_frame(
        ops=[{"op": WAL_OP_ADD, "start_rid": 1, "mode": "documents", "vec_codec": WAL_VEC_RAW_F16, "vec_payload": np.zeros((1, 64), dtype="<f2").tobytes(), "vals_txt": ["Forged without secret_key"]}],
        frame_seq=1,
        file_anchor_salt=salt_a,
        snapshot_epoch=epoch_a,
        prev_hash=h0_a,
        wal_enc_key=t3_only_wk,
        inner_t2_mac_key=None,
        base_security_flags=WAL_FLAG_ENCRYPTED | WAL_FLAG_TIER3,
    )
    _expect_fail(raw_a[:base_end_a] + forged_no_inner, "tier3_forgery_no_inner_mac")

    # 9b: Forged Tier-3 frame setting WAL_FLAG_INNER_T2_MAC with guessed 32B MAC
    forged_bad_inner, _ = build_wal_frame(
        ops=[{"op": WAL_OP_ADD, "start_rid": 1, "mode": "documents", "vec_codec": WAL_VEC_RAW_F16, "vec_payload": np.zeros((1, 64), dtype="<f2").tobytes(), "vals_txt": ["Forged bad inner mac"]}],
        frame_seq=1,
        file_anchor_salt=salt_a,
        snapshot_epoch=epoch_a,
        prev_hash=h0_a,
        wal_enc_key=t3_only_wk,
        inner_t2_mac_key=b"\x99" * 32,  # Wrong key!
        base_security_flags=WAL_FLAG_ENCRYPTED | WAL_FLAG_TIER2 | WAL_FLAG_TIER3 | WAL_FLAG_INNER_T2_MAC,
    )
    _expect_fail(raw_a[:base_end_a] + forged_bad_inner, "tier3_forgery_bad_inner_mac")
    # Also rejected by RecallMemory.load()!
    p_forg_mem = tmp_path / "attack_tier3_forgery_bad_inner_mac.srm"
    with pytest.raises(SRMSecurityError, match="inner MAC"):
        RecallMemory.load(p_forg_mem, model=llm, tokenizer=tok, embedder=emb, device="cpu", secret_key=SEC_KEY, passphrase=PASSPHRASE)

    # 10. OOM body_len=0xFFFFFFFF bomb (rejected BEFORE allocation, even with recover_torn_tail=True!)
    oom_hdr = struct.pack(
        WAL_HDR_FMT,
        WAL_MAGIC,
        WAL_VERSION,
        WAL_FLAG_ENCRYPTED | WAL_FLAG_TIER2 | WAL_FLAG_TIER3 | WAL_FLAG_INNER_T2_MAC,
        0,
        1,
        b"\x11" * 16,
        b"\x22" * 12,
        0xFFFFFFFF,
    )
    p_oom = tmp_path / "attack_oom_bomb.srm"
    p_oom.write_bytes(raw_a[:base_end_a] + oom_hdr + b"\x00" * 64)
    for rec_flag in (False, True):
        with pytest.raises(SRMSecurityError, match="exceeds safety limit"):
            RecallStore.load(
                p_oom, embedder=emb, device="cpu", secret_key=SEC_KEY, passphrase=PASSPHRASE, recover_torn_tail=rec_flag
            )

    # 11. expected_tip_hash truncation detection (cleanly truncating frame 3 or all WAL frames back to base!)
    _expect_fail(raw_a[:r2.file_size], "trunc_to_r2", expected_tip=r3.tip_hash_hex)
    _expect_fail(raw_a[:base_end_a], "trunc_to_base", expected_tip=r3.tip_hash_hex)
    with pytest.raises(SRMSecurityError, match="tip hash"):
        RecallMemory.load(
            tmp_path / "attack_trunc_to_r2.srm",
            model=llm,
            tokenizer=tok,
            embedder=emb,
            device="cpu",
            secret_key=SEC_KEY,
            passphrase=PASSPHRASE,
            expected_tip_hash=r3.tip_hash_hex,
        )

    # 11b. Trailing non-SRMW bytes after Tier-1/2 safetensors fail closed!
    p_junk = tmp_path / "trailing_junk_t2.srm"
    p_junk.write_bytes(p_t2.read_bytes() + b"JUNK_BYTES_NOT_WAL")
    with pytest.raises(SRMSecurityError, match="SRMW"):
        RecallStore.load(p_junk, embedder=emb, device="cpu", secret_key=SEC_KEY)

    # 12. Concurrent dual-writer exclusive lock contention (same-process AND cross-process subprocess!)
    p_lock = tmp_path / "lock_test.srm"
    with RecallStore.open(p_lock, embedder=emb, key_dim=64, device="cpu") as holder:
        holder.add(["Held by writer 1"])
        holder.commit()

        # Same-process second writer MUST fail with BlockingIOError
        with pytest.raises(BlockingIOError):
            RecallStore.open(p_lock, embedder=emb, key_dim=64, device="cpu")

        # Cross-process second writer MUST ALSO fail with BlockingIOError
        probe_code = (
            "import sys\n"
            "import torch\n"
            "from simeron_recall import RecallStore\n"
            "e = lambda xs: torch.ones((len(xs), 64))\n"
            "e.dim = 64\n"
            "e.model_id = 'toy/wal-embedder'\n"
            "try:\n"
            "    RecallStore.open(sys.argv[1], embedder=e, key_dim=64, device='cpu')\n"
            "    sys.exit(0)\n"
            "except BlockingIOError:\n"
            "    sys.exit(42)\n"
        )
        proc = subprocess.run([sys.executable, "-c", probe_code, str(p_lock)], capture_output=True, text=True)
        assert proc.returncode == 42, f"Expected cross-process BlockingIOError (exit 42), got {proc.returncode}: {proc.stderr}"

    # After context exit / close(), a new writer opens cleanly!
    with RecallStore.open(p_lock, embedder=emb, key_dim=64, device="cpu") as writer2:
        writer2.add(["Added by writer 2 after release"])
        writer2.commit()
        assert writer2.n_records == 2


# ---------------------------------------------------------------------------
# 6. Torn-WAL Crash Simulation (Partial Header / Body / Tag / Extra Garbage Byte + Middle Corruption)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "label,sec_key,passphrase",
    [
        ("tier1", None, None),
        ("tier2", SEC_KEY, None),
        ("tier3", SEC_KEY, PASSPHRASE),
    ],
)
def test_torn_wal_crash_recovery_and_middle_corruption_fail_closed(
    tmp_path: pathlib.Path,
    label: str,
    sec_key: str | None,
    passphrase: str | None,
) -> None:
    """Simulate crashes across partial header, partial body, partial tag, and extra garbage byte:
    - `recover_torn_tail=False` (default) MUST fail closed (`SRMSecurityError`)
    - `recover_torn_tail=True` MUST restore exact `0..k-1` state and accept clean new commits
    - Middle-frame corruption AND base corruption MUST ALWAYS raise `SRMSecurityError` even with `recover_torn_tail=True`!
    """
    emb = _make_tok_embedder(64)
    p = tmp_path / f"torn_src_{label}.srm"

    with RecallStore.open(p, embedder=emb, key_dim=64, device="cpu", secret_key=sec_key, passphrase=passphrase) as st:
        st.add(["Base record zero"])
        st.compact()
        base_end = st._base_file_bytes

        st.add(["Frame 1 record alpha"])
        r1 = st.commit()
        st.add(["Frame 2 record beta"])
        r2 = st.commit()
        st.add(["Frame 3 record gamma to be torn"])
        r3 = st.commit()

    raw_full = p.read_bytes()
    frames = _locate_wal_frames(raw_full, base_end)
    assert len(frames) == 3
    f0_s, f0_e = frames[0]
    f1_s, f1_e = frames[1]
    f2_s, f2_e = frames[2]
    assert f1_e == r2.file_size and f2_e == r3.file_size

    torn_cases = [
        ("partial_hdr_1b", raw_full[: f2_s + 1]),
        ("partial_hdr_20b", raw_full[: f2_s + 20]),
        ("partial_body", raw_full[: f2_s + WAL_HDR_LEN + 5]),
        ("partial_tag", raw_full[: f2_e - 4]),
    ]

    for cname, torn_bytes in torn_cases:
        tp = tmp_path / f"torn_{label}_{cname}.srm"
        tp.write_bytes(torn_bytes)

        # Default recover_torn_tail=False MUST fail closed!
        with pytest.raises(SRMSecurityError):
            RecallStore.load(tp, embedder=emb, device="cpu", secret_key=sec_key, passphrase=passphrase)
        with pytest.raises(SRMSecurityError):
            RecallStore.open(tp, embedder=emb, device="cpu", secret_key=sec_key, passphrase=passphrase)

        # Read-only load(recover_torn_tail=True) recovers exact frames 1..2 without modifying file!
        ro = RecallStore.load(
            tp, embedder=emb, device="cpu", secret_key=sec_key, passphrase=passphrase, recover_torn_tail=True
        )
        assert ro.n_records == 3
        assert ro.vault is not None and ro.vault.get(0) == "Base record zero"
        assert ro.vault.get(1) == "Frame 1 record alpha"
        assert ro.vault.get(2) == "Frame 2 record beta"
        assert ro.wal_stats()["tip_hash_hex"] == r2.tip_hash_hex
        assert tp.stat().st_size == len(torn_bytes)  # read-only load did NOT touch disk

        # Writable open(recover_torn_tail=True) truncates torn tail and permits clean new commits!
        with RecallStore.open(
            tp, embedder=emb, device="cpu", secret_key=sec_key, passphrase=passphrase, recover_torn_tail=True
        ) as rw:
            assert rw.n_records == 3
            assert tp.stat().st_size == f1_e  # torn tail cleaned on open
            rw.add(["Clean recovery replacement frame 3"])
            r3_new = rw.commit()
            assert r3_new.compacted is False and r3_new.frame_seq == 3

        # Reload cleanly with strict default recover_torn_tail=False!
        final_st = RecallStore.load(
            tp,
            embedder=emb,
            device="cpu",
            secret_key=sec_key,
            passphrase=passphrase,
            expected_tip_hash=r3_new.tip_hash_hex,
        )
        assert final_st.n_records == 4
        assert final_st.vault is not None and final_st.vault.get(3) == "Clean recovery replacement frame 3"

    # Non-SRMW trailing garbage bytes AND corrupted truncated headers MUST ALWAYS raise SRMSecurityError
    # EVEN WITH recover_torn_tail=True!
    bad_hdr_seq = bytearray(raw_full[: f2_s + WAL_HDR_LEN + 4])
    struct.pack_into("<Q", bad_hdr_seq, f2_s + 8, 99)  # wrong frame_seq on truncated tail
    bad_hdr_flags = bytearray(raw_full[: f2_s + WAL_HDR_LEN + 4])
    bad_hdr_flags[f2_s + 5] ^= WAL_FLAG_ENCRYPTED  # mismatched security tier on truncated tail
    for gname, gbytes in [
        ("extra_garbage_byte", raw_full[:f1_e] + b"\xab"),
        ("trailing_non_srmw_junk", raw_full[:f1_e] + b"JUNK_NOT_WAL"),
        ("truncated_wrong_seq", bytes(bad_hdr_seq)),
        ("truncated_wrong_sec_flags", bytes(bad_hdr_flags)),
    ]:
        p_g = tmp_path / f"reject_torn_{label}_{gname}.srm"
        p_g.write_bytes(gbytes)
        with pytest.raises(SRMSecurityError):
            RecallStore.load(
                p_g, embedder=emb, device="cpu", secret_key=sec_key, passphrase=passphrase, recover_torn_tail=True
            )

    # Middle-frame corruption MUST ALWAYS raise SRMSecurityError EVEN WITH recover_torn_tail=True!
    bad_mid = bytearray(raw_full)
    bad_mid[f1_s + WAL_HDR_LEN] ^= 0xFF
    p_mid = tmp_path / f"mid_corrupt_{label}.srm"
    p_mid.write_bytes(bytes(bad_mid))
    with pytest.raises(SRMSecurityError):
        RecallStore.load(
            p_mid, embedder=emb, device="cpu", secret_key=sec_key, passphrase=passphrase, recover_torn_tail=True
        )

    # Base corruption (truncated base) MUST ALWAYS raise SRMSecurityError EVEN WITH recover_torn_tail=True!
    p_base_trunc = tmp_path / f"base_trunc_{label}.srm"
    p_base_trunc.write_bytes(raw_full[: base_end - 8])
    with pytest.raises(SRMSecurityError):
        RecallStore.load(
            p_base_trunc, embedder=emb, device="cpu", secret_key=sec_key, passphrase=passphrase, recover_torn_tail=True
        )


# ---------------------------------------------------------------------------
# 7. GDPR Physical Shred Test
# ---------------------------------------------------------------------------
def test_gdpr_physical_shred_default_and_deferred_tombstone(tmp_path: pathlib.Path) -> None:
    """Verify:
    - Default `shred_on_delete=True`: `delete()` + `commit()` compacts and leaves 0 deleted canary bytes anywhere on disk
      (including inside decompressed safetensors vault buckets!).
    - `shred_on_delete=False` / `commit(shred_deletes=False)`: appends fast tombstone and honestly reports
      `gdpr_erasure_compacted=False`, `wal_uncompacted_deletes > 0`, until `compact()` or `commit(shred_deletes=True)`.
    """
    import zstandard as zstd

    emb = _make_tok_embedder(64)
    canary = "GDPR-SHRED-CANARY-UNIQUE-9944118877"

    # 1. Test deferred tombstone vs physical shred on Tier 1 (where we can also decompress every vault bucket raw!)
    p1 = tmp_path / "gdpr_t1.srm"
    with RecallStore.open(p1, embedder=emb, key_dim=64, device="cpu", zstd_block_size=1, shred_on_delete=False) as st:
        st.add(["Public doc keep zero", f"Sensitive PII doc {canary} must be shredded", "Public doc keep two"])
        st.compact()

        # Fast tombstone delete (shred_deletes=False)
        st.delete(1)
        r_tomb = st.commit(shred_deletes=False)
        assert r_tomb.compacted is False and r_tomb.frame_seq == 1
        assert st.wal_stats()["gdpr_erasure_compacted"] is False
        assert st.wal_stats()["wal_uncompacted_deletes"] == 1
        assert st.security_report()["gdpr_erasure_compacted"] is False

    # Reloaded store MUST ALSO honestly report gdpr_erasure_compacted=False until compact()!
    re1 = RecallStore.load(p1, embedder=emb, device="cpu")
    assert re1.wal_stats()["gdpr_erasure_compacted"] is False
    assert re1.wal_stats()["wal_uncompacted_deletes"] == 1
    assert RecallStore.inspect(p1)["gdpr_erasure_compacted"] is False

    # Now shred via commit(shred_deletes=True)
    with RecallStore.open(p1, embedder=emb, device="cpu", shred_on_delete=False) as st2:
        r_shred = st2.commit(shred_deletes=True)
        assert r_shred.compacted is True and r_shred.frame_seq == 0
        assert st2.wal_stats()["gdpr_erasure_compacted"] is True
        assert st2.wal_stats()["wal_uncompacted_deletes"] == 0
        assert st2.security_report()["gdpr_erasure_compacted"] is True

    # Raw file scan AND raw safetensors bucket decompression scan MUST find 0 canary bytes!
    raw_shred = p1.read_bytes()
    assert canary.encode("utf-8") not in raw_shred
    dctx = zstd.ZstdDecompressor()
    with safe_open(str(p1), framework="numpy", device="cpu") as sf:
        blob = sf.get_tensor("vault.blob").tobytes()
        offs = sf.get_tensor("vault.offsets").tolist()
        for bi in range(len(offs) - 1):
            decomp = dctx.decompress(blob[offs[bi] : offs[bi + 1]])
            assert canary.encode("utf-8") not in decomp

    # 2. Test default shred_on_delete=True on Tier 2+3: delete() + commit() auto-compacts and shreds physically!
    p23 = tmp_path / "gdpr_t23.srm"
    with RecallStore.open(p23, embedder=emb, key_dim=64, device="cpu", secret_key=SEC_KEY, passphrase=PASSPHRASE) as st3:
        st3.add(["Keep doc A", f"Delete doc B {canary}"])
        r_add = st3.commit()
        assert r_add.compacted is False
        st3.delete(1)
        r_del = st3.commit()
        assert r_del.compacted is True and r_del.frame_seq == 0
        assert st3.wal_stats()["gdpr_erasure_compacted"] is True
        assert st3.wal_stats()["wal_uncompacted_deletes"] == 0

    assert canary.encode("utf-8") not in p23.read_bytes()
    re23 = RecallStore.load(p23, embedder=emb, device="cpu", secret_key=SEC_KEY, passphrase=PASSPHRASE)
    assert re23.vault is not None and re23.vault.get(1) is None and re23.vault.get(0) == "Keep doc A"
    assert re23.security_report()["gdpr_erasure_compacted"] is True

    # 3. Verify delete(rid, shred=False) overrides shred_on_delete=True, and delete(rid, shred=True) overrides shred_on_delete=False!
    p_ovr = tmp_path / "gdpr_override.srm"
    with RecallStore.open(p_ovr, embedder=emb, key_dim=64, device="cpu", shred_on_delete=True) as st_o:
        st_o.add(["Keep 0", "Tombstone 1", "Shred 2"])
        st_o.commit()
        st_o.delete(1, shred=False)
        r_ov1 = st_o.commit()
        assert r_ov1.compacted is False and st_o.wal_stats()["gdpr_erasure_compacted"] is False

    with RecallStore.open(p_ovr, embedder=emb, device="cpu", shred_on_delete=False) as st_o2:
        st_o2.delete(2, shred=True)
        r_ov2 = st_o2.commit()
        assert r_ov2.compacted is True and st_o2.wal_stats()["gdpr_erasure_compacted"] is True


def test_tier3_readonly_compact_guard_save_append_and_cached_scrypt_speed(tmp_path: pathlib.Path) -> None:
    """Verify:
    - Read-only `RecallStore.load()` on Tier-3 refuses `compact()` or `save(..., append=True)` without passphrase
      (never silently strips Tier-3 encryption!), and succeeds cleanly when passphrase is provided.
    - Cached `scrypt` key avoids re-running 64 MiB scrypt on incremental Tier-3 `commit()`.
    - `RecallMemory.load_pretrained()` validates WAL MACs BEFORE downloading any HF model.
    """
    import time

    emb = _make_tok_embedder(64)
    p = tmp_path / "t3_guard.srm"
    with RecallStore.open(p, embedder=emb, key_dim=64, device="cpu", secret_key=SEC_KEY, passphrase=PASSPHRASE) as st:
        st.add(["Base doc 0"])
        st.commit()
        t0 = time.perf_counter()
        for i in range(5):
            st.add([f"Fast Tier-3 WAL doc {i + 1}"])
            r = st.commit()
            assert r.compacted is False
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        # 5 Tier-3 commits with cached scrypt key must finish well under 500 ms (no 5x scrypt stalls!)
        assert elapsed_ms < 500.0, f"Cached scrypt Tier-3 WAL commits unexpectedly slow: {elapsed_ms:.1f} ms"

    ro = RecallStore.load(p, embedder=emb, device="cpu", secret_key=SEC_KEY, passphrase=PASSPHRASE)
    assert ro._cached_scrypt_key is None  # read-only load zeroes scrypt key immediately!
    with pytest.raises(SRMSecurityError, match="passphrase"):
        ro.compact()
    ro.add(["Loaded append doc"])
    with pytest.raises(SRMSecurityError, match="passphrase"):
        ro.save(p, append=True)
    r_app = ro.save(p, passphrase=PASSPHRASE, append=True)
    assert r_app is not None and r_app.compacted is False and r_app.frame_seq == 7

    # Tamper last byte of WAL -> RecallMemory.load_pretrained MUST fail BEFORE attempting any HF download!
    bad = bytearray(p.read_bytes())
    bad[-1] ^= 0x01
    p_bad = tmp_path / "t3_bad_wal_pretrained.srm"
    p_bad.write_bytes(bytes(bad))
    with pytest.raises(SRMSecurityError):
        RecallMemory.load_pretrained(
            p_bad,
            "nonexistent/must-not-download-llm",
            secret_key=SEC_KEY,
            passphrase=PASSPHRASE,
            device="cpu",
        )


@pytest.mark.parametrize(
    "cfg_name,key_bits,residual,expected_codec",
    [
        ("exrabitq_4b", 4, True, 1),
        ("exrabitq_1b", 1, True, 2),
        ("legacy_4b", 4, False, 3),
        ("legacy_2b", 2, False, 3),
        ("legacy_1b", 1, False, 3),
    ],
)
def test_prequantized_wal_codecs_1_2_3_bit_exact_parity(
    tmp_path: pathlib.Path,
    cfg_name: str,
    key_bits: int,
    residual: bool,
    expected_codec: int,
) -> None:
    """Verify live integration with `ConformalRaBitQ.export_row_wal` / `append_quantized_wal_batch` / `update_row_wal`
    across codecs 1, 2, and 3 yields bit-exact quantized array parity after WAL reload.
    """
    emb = _make_tok_embedder(64)
    p = tmp_path / f"preq_{cfg_name}.srm"

    base_docs = [f"Base corpus document {i} discussing regulation REG-{1000 + i}/2025." for i in range(20)]
    st0 = RecallStore(
        embedder=emb,
        key_dim=64,
        key_bits=key_bits,
        residual_quantization=residual,
        device="cpu",
        secret_key=SEC_KEY,
    )
    st0.add(base_docs)
    st0.save(p)

    with RecallStore.open(p, embedder=emb, device="cpu", secret_key=SEC_KEY) as st:
        st.add(["Incremental WAL doc 20 REG-9020/2026", "Incremental WAL doc 21 REG-9021/2026"])
        assert st._pending_wal_ops[-1]["vec_codec"] == expected_codec
        r1 = st.commit()
        assert r1.compacted is False and r1.frame_seq == 1

        st.update(5, "Amended base doc 5 REG-5555/2026")
        assert st._pending_wal_ops[-1]["vec_codec"] == expected_codec
        r2 = st.commit()
        assert r2.compacted is False and r2.frame_seq == 2

        # Snapshot in-memory quantized buffers before closing
        rq_orig = st.rabitq
        assert rq_orig is not None
        snap_sign = None if rq_orig.packed_sign is None else rq_orig.packed_sign.copy()
        snap_ex3 = None if rq_orig.packed_ex3 is None else rq_orig.packed_ex3.copy()
        snap_p4 = None if rq_orig.packed_4bit is None else rq_orig.packed_4bit.copy()
        snap_mag = None if rq_orig.packed_mag is None else rq_orig.packed_mag.copy()
        snap_beta = None if rq_orig.beta_f16 is None else rq_orig.beta_f16.copy()
        snap_f1b = None if rq_orig.f1b_f16 is None else rq_orig.f1b_f16.copy()
        snap_f4b = None if rq_orig.f4b_f16 is None else rq_orig.f4b_f16.copy()
        snap_alpha = None if rq_orig.alpha_f16 is None else rq_orig.alpha_f16.copy()

    re = RecallStore.load(p, embedder=emb, device="cpu", secret_key=SEC_KEY, expected_tip_hash=r2.tip_hash_hex)
    rq_re = re.rabitq
    assert rq_re is not None and re.n_records == 22
    if snap_sign is not None:
        assert np.array_equal(rq_re.packed_sign, snap_sign)
    if snap_ex3 is not None:
        assert np.array_equal(rq_re.packed_ex3, snap_ex3)
    if snap_p4 is not None:
        assert np.array_equal(rq_re.packed_4bit, snap_p4)
    if snap_mag is not None:
        assert np.array_equal(rq_re.packed_mag, snap_mag)
    if snap_beta is not None:
        assert np.array_equal(rq_re.beta_f16, snap_beta)
    if snap_f1b is not None:
        assert np.array_equal(rq_re.f1b_f16, snap_f1b)
    if snap_f4b is not None:
        assert np.array_equal(rq_re.f4b_f16, snap_f4b)
    if snap_alpha is not None:
        assert np.array_equal(rq_re.alpha_f16, snap_alpha)
    assert "REG-9021/2026" in re.search("REG-9021/2026", top_k=1)[0].text
    assert "REG-5555/2026" in re.search("REG-5555/2026", top_k=1)[0].text


# ---------------------------------------------------------------------------
# 8. Round-1 Security & Crash-Safety Hardening Regression Suite
# ---------------------------------------------------------------------------
def test_wrong_passphrase_save_append_leaves_tier3_file_untouched(tmp_path: pathlib.Path) -> None:
    """Wrong passphrase on `load()` + `save(..., append=True)` MUST fail closed with `SRMSecurityError`
    BEFORE opening or mutating the Tier-3 file, leaving the file byte-for-byte untouched and valid.
    """
    emb = _make_tok_embedder(64)
    p = tmp_path / "t3_wrong_pass_append.srm"
    with RecallStore.open(p, embedder=emb, key_dim=64, device="cpu", secret_key=SEC_KEY, passphrase=PASSPHRASE) as st:
        st.add(["Original Tier-3 record alpha"])
        r1 = st.commit()

    orig_bytes = p.read_bytes()

    ro = RecallStore.load(p, embedder=emb, device="cpu", secret_key=SEC_KEY, passphrase=PASSPHRASE)
    ro.add(["Should never be appended with wrong passphrase"])
    with pytest.raises(SRMSecurityError, match="Wrong passphrase"):
        ro.save(p, passphrase="definitely-wrong-passphrase", append=True)

    # File on disk must be byte-for-byte untouched and still load cleanly with pinned tip hash!
    assert p.read_bytes() == orig_bytes
    re = RecallStore.load(
        p, embedder=emb, device="cpu", secret_key=SEC_KEY, passphrase=PASSPHRASE, expected_tip_hash=r1.tip_hash_hex
    )
    assert re.n_records == 1 and re.vault is not None and re.vault.get(0) == "Original Tier-3 record alpha"

    # Also verify wrong passphrase passed to save(..., append=True) on an actively open Tier-3 store!
    with RecallStore.open(p, embedder=emb, device="cpu", secret_key=SEC_KEY, passphrase=PASSPHRASE) as st2:
        st2.add(["Open store doc"])
        with pytest.raises(SRMSecurityError, match="Wrong passphrase"):
            st2.save(p, passphrase="definitely-wrong-passphrase", append=True)
        assert p.read_bytes() == orig_bytes


def test_open_store_save_guards_different_path_append_and_compat_v10(tmp_path: pathlib.Path) -> None:
    """On an actively open store, `save(p2, append=True)` and `save(p1, compat_v10=True)` MUST raise `RuntimeError`."""
    emb = _make_tok_embedder(64)
    p1 = tmp_path / "open_p1.srm"
    p2 = tmp_path / "open_p2.srm"

    with RecallStore.open(p1, embedder=emb, key_dim=64, device="cpu", passphrase=PASSPHRASE) as st:
        st.add(["Doc on p1"])
        r1 = st.commit()

        with pytest.raises(RuntimeError, match="different path"):
            st.save(p2, passphrase=PASSPHRASE, append=True)
        assert not p2.exists()

        with pytest.raises(RuntimeError, match="compat_v10=True"):
            st.save(p1, passphrase=PASSPHRASE, append=False, compat_v10=True)

        # Store handle & file on disk remain completely valid after refused calls!
        st.add(["Second doc on p1"])
        r2 = st.commit()
        assert r2.frame_seq == 2 and r2.tip_hash_hex != r1.tip_hash_hex

    re = RecallStore.load(p1, embedder=emb, device="cpu", passphrase=PASSPHRASE, expected_tip_hash=r2.tip_hash_hex)
    assert re.n_records == 2


def test_loaded_tier3_save_append_false_refuses_stripping_encryption_and_refreshes_metadata(
    tmp_path: pathlib.Path,
) -> None:
    """`load()` + `save(p, append=False, passphrase=None)` on a Tier-3 file MUST raise `SRMSecurityError`,
    while passing `passphrase=...` overwrites safely, refreshes WAL metadata, and clears pending ops.
    """
    emb = _make_tok_embedder(64)
    p = tmp_path / "t3_strip_guard.srm"
    p_export = tmp_path / "t3_export_plain.srm"

    with RecallStore.open(p, embedder=emb, key_dim=64, device="cpu", secret_key=SEC_KEY, passphrase=PASSPHRASE) as st:
        st.add(["Secret doc 0"])
        st.commit()

    orig_bytes = p.read_bytes()
    ro = RecallStore.load(p, embedder=emb, device="cpu", secret_key=SEC_KEY, passphrase=PASSPHRASE)
    ro.add(["Secret doc 1"])

    # Overwriting same path without passphrase MUST fail closed!
    with pytest.raises(SRMSecurityError, match="Refusing to overwrite a Tier-3"):
        ro.save(p, passphrase=None, append=False)
    assert p.read_bytes() == orig_bytes

    # Saving to a NEW path without passphrase is still permitted (explicit export)
    ro.save(p_export, passphrase=None, append=False)
    assert p_export.exists() and not p_export.read_bytes().startswith(_ENC_MAGIC_V1)

    # Overwriting same path WITH passphrase succeeds, bumps epoch, clears WAL state, and allows subsequent append!
    ro.save(p, passphrase=PASSPHRASE, append=False)
    assert p.read_bytes().startswith(_ENC_MAGIC_V1)
    assert ro.wal_stats()["wal_pending_frames"] == 0
    assert ro.wal_stats()["wal_uncommitted_ops"] == 0
    assert ro.wal_stats()["snapshot_epoch"] == 2

    ro.add(["Secret doc 2 via WAL after full save"])
    r_after = ro.save(p, passphrase=PASSPHRASE, append=True)
    assert r_after is not None and r_after.frame_seq == 1 and r_after.snapshot_epoch == 2
    re = RecallStore.load(
        p, embedder=emb, device="cpu", secret_key=SEC_KEY, passphrase=PASSPHRASE, expected_tip_hash=r_after.tip_hash_hex
    )
    assert re.n_records == 3 and re.vault is not None and re.vault.get(2) == "Secret doc 2 via WAL after full save"


def test_mid_write_failure_rollback_unwedges_store_and_restores_exact_offset(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Simulated `ENOSPC` mid-write failure MUST truncate back to exact `_wal_valid_end_offset`
    so neither disk nor live store is wedged and a retry commit succeeds cleanly.
    """
    import errno
    import simeron_recall.store as store_mod

    emb = _make_tok_embedder(64)
    p = tmp_path / "enospc_rollback.srm"

    with RecallStore.open(p, embedder=emb, key_dim=64, device="cpu", secret_key=SEC_KEY) as st:
        st.add(["Base committed doc 0"])
        r1 = st.commit()
        good_end = st._wal_valid_end_offset
        assert p.stat().st_size == good_end

        st.add(["Doc 1 hitting simulated ENOSPC mid-write"])

        real_write_all = store_mod.write_all_fd

        def _failing_partial_write(fd: int, data: bytes | bytearray | memoryview) -> None:
            # Write half the frame to simulate a torn write, then fail with ENOSPC!
            os.write(fd, bytes(data[: max(1, len(data) // 2)]))
            raise OSError(errno.ENOSPC, "No space left on device")

        monkeypatch.setattr(store_mod, "write_all_fd", _failing_partial_write)
        with pytest.raises(OSError) as exc_info:
            st.commit()
        assert exc_info.value.errno == errno.ENOSPC

        # File size MUST be rolled back to exact pre-write offset and store metadata unchanged!
        assert p.stat().st_size == good_end
        assert st._wal_valid_end_offset == good_end
        assert st.wal_stats()["wal_pending_frames"] == 1
        assert st.wal_stats()["wal_uncommitted_ops"] == 1

        # Restore normal writer and retry commit -> succeeds cleanly without wedging!
        monkeypatch.setattr(store_mod, "write_all_fd", real_write_all)
        r2 = st.commit()
        assert r2.compacted is False and r2.frame_seq == 2

    re = RecallStore.load(p, embedder=emb, device="cpu", secret_key=SEC_KEY, expected_tip_hash=r2.tip_hash_hex)
    assert re.n_records == 2 and re.vault is not None and "ENOSPC" in (re.vault.get(1) or "")


def test_tier1_inplace_tensor_tamper_breaks_expected_tip_hash_and_wal_chain(tmp_path: pathlib.Path) -> None:
    """Flipping ANY byte inside Tier-1 base tensor payload MUST break `expected_tip_hash`
    (on compacted files) AND break WAL chain authentication (on WAL-appended files).
    """
    emb = _make_tok_embedder(64)
    p = tmp_path / "t1_tensor_tamper.srm"

    with RecallStore.open(p, embedder=emb, key_dim=64, device="cpu") as st:
        st.add(["Tier-1 doc zero for full-archive digest test", "Tier-1 doc one"])
        rc = st.compact()
        base_end = st._base_file_bytes
        assert rc.compacted is True

    raw_compacted = p.read_bytes()
    hdr_len = struct.unpack("<Q", raw_compacted[:8])[0]
    hdr_json = json.loads(raw_compacted[8 : 8 + hdr_len].decode("utf-8"))
    # Pick a byte inside `rabitq.packed_sign` (bit-flipping packed_sign stays valid safetensors uint8!)
    sign_off_s, sign_off_e = hdr_json["rabitq.packed_sign"]["data_offsets"]
    assert sign_off_e > sign_off_s
    tamper_pos = 8 + hdr_len + sign_off_s

    tampered = bytearray(raw_compacted)
    tampered[tamper_pos] ^= 0x01
    p_tamp = tmp_path / "t1_compacted_tampered.srm"
    p_tamp.write_bytes(bytes(tampered))

    # Pinned expected_tip_hash MUST catch in-place Tier-1 tensor tamper!
    with pytest.raises(SRMSecurityError, match="tip hash"):
        RecallStore.load(p_tamp, embedder=emb, device="cpu", expected_tip_hash=rc.tip_hash_hex)

    # Now append a Tier-1 WAL frame, flip the base tensor byte, and verify WAL authentication catches it even WITHOUT expected_tip_hash!
    with RecallStore.open(p, embedder=emb, device="cpu") as st2:
        st2.add(["Tier-1 WAL doc two"])
        r_wal = st2.commit()
        assert r_wal.frame_seq == 1
        assert st2._base_file_bytes == base_end

    raw_wal = p.read_bytes()
    tampered_wal = bytearray(raw_wal)
    tampered_wal[tamper_pos] ^= 0x01
    p_tamp_wal = tmp_path / "t1_wal_base_tampered.srm"
    p_tamp_wal.write_bytes(bytes(tampered_wal))
    with pytest.raises(SRMSecurityError, match="integrity checksum|tip hash"):
        RecallStore.load(p_tamp_wal, embedder=emb, device="cpu")


def test_non_contiguous_safetensors_data_offsets_gap_rejected(tmp_path: pathlib.Path) -> None:
    """Safetensors archive with an unauthenticated gap between `data_offsets` MUST fail closed with `SRMSecurityError`."""
    meta = {"mode": "documents", "backend": "zstd", "n_records": 0}
    hdr_dict = {
        "__metadata__": {"srm_format": "2.0", "srm_meta_json": json.dumps(meta, separators=(",", ":"))},
        "a": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]},
        # 4-byte unauthenticated gap [4, 8] smuggled between tensor `a` and tensor `b`!
        "b": {"dtype": "U8", "shape": [4], "data_offsets": [8, 12]},
    }
    hdr_bytes = json.dumps(hdr_dict, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    if pad:
        hdr_bytes += b" " * pad
    raw = struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"AAAA" + b"SMUG" + b"BBBB"
    p_gap = tmp_path / "gap_smuggle.srm"
    p_gap.write_bytes(raw)

    with pytest.raises(SRMSecurityError, match="Non-contiguous"):
        load_srm_v2(p_gap)


def test_rebuild_ivf_commit_persists_new_ivf_and_closed_store_guards(tmp_path: pathlib.Path) -> None:
    """`rebuild_ivf()` + `commit()` MUST compact and persist the rebuilt IVF; closed stores MUST reject
    `search()`, `ask()`, and `rebuild_ivf()` with `RuntimeError`.
    """
    emb = _make_tok_embedder(64)
    p = tmp_path / "rebuild_ivf_wal.srm"
    docs = [f"Regulation item {i} code REG-{2000 + i} governing sector {i % 5}." for i in range(40)]

    store = RecallStore.open(p, embedder=emb, key_dim=64, device="cpu", secret_key=SEC_KEY)
    store.add(docs)
    r1 = store.commit()
    assert r1.compacted is False

    # Rebuild IVF explicitly with nlist=4, nprobe=2 -> next commit() MUST compact & persist new IVF!
    store.rebuild_ivf(nlist=4, nprobe=2)
    assert store.rabitq is not None and store.rabitq.ivf is not None
    assert store.rabitq.ivf.nlist == 4 and store.rabitq.ivf.nprobe == 2
    r2 = store.commit()
    assert r2.compacted is True and r2.frame_seq == 0 and r2.snapshot_epoch == 2

    store.close()
    # Closed store MUST refuse search(), ask(), and rebuild_ivf()!
    with pytest.raises(RuntimeError, match="closed"):
        store.search("REG-2010", top_k=3)
    with pytest.raises(RuntimeError, match="closed"):
        store.ask("REG-2010", generator=lambda s, u: "ok")
    with pytest.raises(RuntimeError, match="closed"):
        store.rebuild_ivf(nlist=2)

    # Reloaded store MUST have persisted the exact rebuilt IVF (nlist=4, nprobe=2)!
    re = RecallStore.load(p, embedder=emb, device="cpu", secret_key=SEC_KEY, expected_tip_hash=r2.tip_hash_hex)
    assert re.rabitq is not None and re.rabitq.ivf is not None
    assert re.rabitq.ivf.nlist == 4 and re.rabitq.ivf.nprobe == 2
    assert "REG-2015" in re.search("REG-2015", top_k=1)[0].text


def test_stale_reader_compact_and_save_append_refuse_clobbering_external_writer(tmp_path: pathlib.Path) -> None:
    """After an external writer commits a WAL frame OR compacts (replacing inode), a stale `load()`ed handle
    MUST raise `SRMSecurityError` on BOTH `compact()` and `save(..., append=True)` without overwriting external data.
    """
    emb = _make_tok_embedder(64)
    p = tmp_path / "stale_writer_guard.srm"

    with RecallStore.open(p, embedder=emb, key_dim=64, device="cpu", secret_key=SEC_KEY) as init:
        init.add(["Base doc 0"])
        init.compact()

    # Case 1: External writer appends a WAL frame (size changes)
    stale_a = RecallStore.load(p, embedder=emb, device="cpu", secret_key=SEC_KEY)
    stale_b = RecallStore.load(p, embedder=emb, device="cpu", secret_key=SEC_KEY)

    with RecallStore.open(p, embedder=emb, device="cpu", secret_key=SEC_KEY) as ext:
        ext.add(["External writer doc 1"])
        r_ext1 = ext.commit()
    snap_after_ext1 = p.read_bytes()

    stale_a.add(["Stale A doc trying to append"])
    with pytest.raises(SRMSecurityError, match="size changed|replaced"):
        stale_a.save(p, append=True)
    with pytest.raises(SRMSecurityError, match="size changed|replaced"):
        stale_a.compact()
    # Even a compact-triggering delete via save(append=True) MUST fail at top of _commit_with_fd!
    stale_b.delete(0)
    with pytest.raises(SRMSecurityError, match="size changed|replaced"):
        stale_b.save(p, append=True, shred_deletes=True)
    assert p.read_bytes() == snap_after_ext1

    # Case 2: External writer compacts (inode changes on POSIX!)
    stale_c = RecallStore.load(p, embedder=emb, device="cpu", secret_key=SEC_KEY)
    with RecallStore.open(p, embedder=emb, device="cpu", secret_key=SEC_KEY) as ext2:
        r_ext2 = ext2.compact()
    snap_after_ext2 = p.read_bytes()

    stale_c.add(["Stale C doc after external compact"])
    with pytest.raises(SRMSecurityError, match="size changed|inode changed|replaced"):
        stale_c.save(p, append=True)
    with pytest.raises(SRMSecurityError, match="size changed|inode changed|replaced"):
        stale_c.compact()
    assert p.read_bytes() == snap_after_ext2

    # External writer's data is 100% intact!
    verify = RecallStore.load(p, embedder=emb, device="cpu", secret_key=SEC_KEY, expected_tip_hash=r_ext2.tip_hash_hex)
    assert verify.n_records == 2 and verify.vault is not None and verify.vault.get(1) == "External writer doc 1"
    assert r_ext1.tip_hash_hex != r_ext2.tip_hash_hex


def test_inspect_tier2_mac_verification_and_headers_only_flag(tmp_path: pathlib.Path) -> None:
    """Verify `inspect()` reports `tier2_mac_verified` & `n_records_includes_wal` accurately and fails closed on MAC tamper."""
    emb = _make_tok_embedder(64)
    p = tmp_path / "inspect_t2.srm"

    with RecallStore.open(p, embedder=emb, key_dim=64, device="cpu", secret_key=SEC_KEY) as st:
        st.add(["Base keyed doc 0"])
        st.compact()
        st.add(["WAL keyed doc 1"])
        st.commit()

    # Without secret_key: header-only WAL scan -> tier2_mac_verified=False, n_records_includes_wal=False
    info_no_key = RecallStore.inspect(p)
    assert info_no_key["tier2_authenticated"] is True
    assert info_no_key["tier2_mac_verified"] is False
    assert info_no_key["n_records"] == 1
    assert info_no_key["n_records_includes_wal"] is False

    # With secret_key: verifies Tier-2 MAC and decrypts WAL -> tier2_mac_verified=True, n_records_includes_wal=True
    info_keyed = RecallStore.inspect(p, secret_key=SEC_KEY)
    assert info_keyed["tier2_mac_verified"] is True
    assert info_keyed["n_records"] == 2
    assert info_keyed["n_records_includes_wal"] is True

    # Tamper a base tensor byte -> inspect(..., secret_key=SEC_KEY) MUST fail closed with SRMSecurityError!
    raw = p.read_bytes()
    hdr_len = struct.unpack("<Q", raw[:8])[0]
    hdr_json = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
    s_off, _ = hdr_json["rabitq.packed_sign"]["data_offsets"]
    bad = bytearray(raw)
    bad[8 + hdr_len + s_off] ^= 0x01
    p_bad = tmp_path / "inspect_t2_tampered.srm"
    p_bad.write_bytes(bytes(bad))
    with pytest.raises(SRMSecurityError, match="MAC"):
        RecallStore.inspect(p_bad, secret_key=SEC_KEY)


def test_wal_replay_rejects_nonfinite_raw_f16_and_mismatched_abtt_dims(tmp_path: pathlib.Path) -> None:
    """Replay MUST reject NaN/Inf in `WAL_VEC_RAW_F16` and wrong `abtt_init` dimensions with `SRMSecurityError`."""
    emb = _make_tok_embedder(64)
    p = tmp_path / "replay_validate.srm"

    with RecallStore.open(p, embedder=emb, key_dim=64, device="cpu") as st:
        st.compact()
        anc = st._file_anchor_salt
        h0 = st._wal_tip_hash
        ep = st._snapshot_epoch
    assert anc is not None and h0 is not None
    base_raw = p.read_bytes()

    # 1. NaN vector in RAW_F16
    nan_vec = np.zeros((1, 64), dtype="<f2")
    nan_vec[0, 0] = np.float16(np.nan)
    f_nan, _ = build_wal_frame(
        ops=[{"op": WAL_OP_ADD, "start_rid": 0, "mode": "documents", "vec_codec": WAL_VEC_RAW_F16, "vec_payload": nan_vec.tobytes(), "vals_txt": ["bad nan"]}],
        frame_seq=1,
        file_anchor_salt=anc,
        snapshot_epoch=ep,
        prev_hash=h0,
        wal_enc_key=None,
        inner_t2_mac_key=None,
        base_security_flags=0,
    )
    p_nan = tmp_path / "nan_wal.srm"
    p_nan.write_bytes(base_raw + f_nan)
    with pytest.raises(SRMSecurityError, match="non-finite"):
        RecallStore.load(p_nan, embedder=emb, device="cpu")

    # 2. Wrong abtt_init dimension (32 != key_dim 64)
    f_abtt, _ = build_wal_frame(
        ops=[{
            "op": WAL_OP_ADD,
            "start_rid": 0,
            "mode": "documents",
            "vec_codec": WAL_VEC_RAW_F16,
            "vec_payload": np.zeros((1, 64), dtype="<f2").tobytes(),
            "vals_txt": ["bad abtt"],
            "abtt_init": {"mu": np.zeros(32, dtype=np.float32), "pcs": np.zeros((0, 32), dtype=np.float32)},
        }],
        frame_seq=1,
        file_anchor_salt=anc,
        snapshot_epoch=ep,
        prev_hash=h0,
        wal_enc_key=None,
        inner_t2_mac_key=None,
        base_security_flags=0,
    )
    p_abtt = tmp_path / "bad_abtt_wal.srm"
    p_abtt.write_bytes(base_raw + f_abtt)
    with pytest.raises(SRMSecurityError, match="abtt_init"):
        RecallStore.load(p_abtt, embedder=emb, device="cpu")


# ---------------------------------------------------------------------------
# 9. Round-2 Hostile Re-Audit Regression Suite
# ---------------------------------------------------------------------------
def test_r2_external_save_blocked_by_open_lock_and_unlinked_replaced_path_caught(tmp_path: pathlib.Path) -> None:
    """Verify:
    - An external `RecallStore.save(p, append=False)` is blocked (`BlockingIOError`) while `RecallStore.open(p)` holds the lock.
    - If `p` is externally unlinked or replaced via raw `os.replace` on POSIX, BOTH `commit()` and `compact()`
      detect the orphan fd (`SRMSecurityError`) instead of writing to an unlinked file or clobbering the replacement.
    """
    emb = _make_tok_embedder(64)
    p = tmp_path / "r2_lock_replace.srm"

    with RecallStore.open(p, embedder=emb, key_dim=64, device="cpu", secret_key=SEC_KEY) as st:
        st.add(["Held by open store"])
        st.commit()

        # External unbound store trying to overwrite locked `p` MUST fail with BlockingIOError!
        other = RecallStore(embedder=emb, key_dim=64, device="cpu", secret_key=SEC_KEY)
        other.add(["External overwrite attempt"])
        with pytest.raises(BlockingIOError):
            other.save(p, append=False)

        if sys.platform != "win32":
            # Simulate raw external os.replace (bypassing advisory locks) onto a brand-new inode
            ext_tmp = tmp_path / "external_replacement.tmp"
            ext_tmp.write_bytes(b"REPLACED_EXTERNALLY")
            os.replace(ext_tmp, p)

            st.add(["Orphan fd doc"])
            with pytest.raises(SRMSecurityError, match="unlinked or replaced"):
                st.commit()
            with pytest.raises(SRMSecurityError, match="unlinked or replaced"):
                st.compact()
            assert p.read_bytes() == b"REPLACED_EXTERNALLY"

            # Also simulate raw unlink
            os.unlink(p)
            with pytest.raises(SRMSecurityError, match="unlinked or replaced"):
                st.commit()
            with pytest.raises(SRMSecurityError, match="unlinked or replaced"):
                st.compact()


def test_r2_loaded_store_save_append_deleted_or_other_path_fails_closed(tmp_path: pathlib.Path) -> None:
    """On a loaded Tier-3 store:
    - `save(p1, append=True)` after `p1` is deleted from disk MUST raise `SRMSecurityError` (never bootstrap plaintext!).
    - `save(p2, append=True)` to a non-existent other path MUST raise `RuntimeError` (never create plaintext `p2`!).
    """
    emb = _make_tok_embedder(64)
    p1 = tmp_path / "r2_t3_p1.srm"
    p2 = tmp_path / "r2_t3_p2.srm"

    with RecallStore.open(p1, embedder=emb, key_dim=64, device="cpu", secret_key=SEC_KEY, passphrase=PASSPHRASE) as st:
        st.add(["Tier-3 secret record"])
        st.commit()

    ro = RecallStore.load(p1, embedder=emb, device="cpu", secret_key=SEC_KEY, passphrase=PASSPHRASE)
    ro.add(["Pending doc"])

    # 1. Different non-existent path -> RuntimeError, p2 must not be created!
    with pytest.raises(RuntimeError, match="same path"):
        ro.save(p2, passphrase=None, append=True)
    assert not p2.exists()

    # 2. Bound path removed from disk -> SRMSecurityError, p1 must not be recreated!
    os.unlink(p1)
    with pytest.raises(SRMSecurityError, match="removed from disk"):
        ro.save(p1, passphrase=None, append=True)
    assert not p1.exists()


def test_r2_inspect_rejects_stripped_srm_mac_and_keyed_false_downgrade(tmp_path: pathlib.Path) -> None:
    """`RecallStore.inspect(..., secret_key=...)` MUST reject BOTH:
    - A keyed file whose `__metadata__["srm_mac"]` was stripped.
    - A file downgraded to `keyed=False` when the caller supplied `secret_key=...`.
    """
    emb = _make_tok_embedder(64)
    st_k = RecallStore(embedder=emb, key_dim=64, device="cpu", secret_key=SEC_KEY)
    st_k.add(["Keyed record alpha"])
    t_k, m_k = st_k._export_srm_v2()

    # 1. Stripped `srm_mac` on keyed file
    p_nomac = tmp_path / "r2_stripped_mac.srm"
    p_nomac.write_bytes(
        st_save_bytes(t_k, metadata={"srm_format": "2.0", "srm_meta_json": json.dumps(m_k, separators=(",", ":"))})
    )
    with pytest.raises(SRMSecurityError, match="MAC"):
        RecallStore.inspect(p_nomac, secret_key=SEC_KEY)

    # 2. Unkeyed / downgraded `keyed=False` file inspected with `secret_key=...`
    st_plain = RecallStore(embedder=emb, key_dim=64, device="cpu")
    st_plain.add(["Plain record beta"])
    p_plain = tmp_path / "r2_plain_downgrade.srm"
    st_plain.save(p_plain)
    with pytest.raises(SRMSecurityError, match="saved unkeyed"):
        RecallStore.inspect(p_plain, secret_key=SEC_KEY)


def test_r2_compact_wrong_passphrase_rejected_and_save_allows_rotation(tmp_path: pathlib.Path) -> None:
    """`compact(passphrase="wrong")` on a Tier-3 store MUST raise `SRMSecurityError` and leave the file untouched,
    while `save(p, passphrase=new_pw, append=False)` explicitly allows passphrase rotation.
    """
    emb = _make_tok_embedder(64)
    p = tmp_path / "r2_compact_pass.srm"
    with RecallStore.open(p, embedder=emb, key_dim=64, device="cpu", secret_key=SEC_KEY, passphrase=PASSPHRASE) as st:
        st.add(["Tier-3 doc 0"])
        r1 = st.commit()
        orig_bytes = p.read_bytes()

        with pytest.raises(SRMSecurityError, match="Wrong passphrase"):
            st.compact(passphrase="totally-wrong-passphrase")
        assert p.read_bytes() == orig_bytes

    # Also on read-only loaded Tier-3 store
    ro = RecallStore.load(p, embedder=emb, device="cpu", secret_key=SEC_KEY, passphrase=PASSPHRASE)
    with pytest.raises(SRMSecurityError, match="Wrong passphrase"):
        ro.compact(passphrase="totally-wrong-passphrase")
    assert p.read_bytes() == orig_bytes

    # Explicit passphrase rotation via save(..., append=False) on open store succeeds cleanly!
    new_pw = "rotated-passphrase-2027-strong"
    with RecallStore.open(p, embedder=emb, device="cpu", secret_key=SEC_KEY, passphrase=PASSPHRASE, expected_tip_hash=r1.tip_hash_hex) as st2:
        st2.save(p, passphrase=new_pw, append=False)
        st2.add(["Post-rotation WAL doc 1"])
        r2 = st2.commit()
        assert r2.frame_seq == 1

    with pytest.raises(SRMSecurityError):
        RecallStore.load(p, embedder=emb, device="cpu", secret_key=SEC_KEY, passphrase=PASSPHRASE)
    re = RecallStore.load(
        p, embedder=emb, device="cpu", secret_key=SEC_KEY, passphrase=new_pw, expected_tip_hash=r2.tip_hash_hex
    )
    assert re.n_records == 2 and re.vault is not None and re.vault.get(1) == "Post-rotation WAL doc 1"


def test_r2_torn_tail_rejects_corrupt_partial_header_fields(tmp_path: pathlib.Path) -> None:
    """With `recover_torn_tail=True`, partial headers (`5..47` bytes) with invalid `ver`, `flags`,
    `reserved`, or `seq` MUST raise `SRMSecurityError` instead of being silently treated as torn tails.
    """
    emb = _make_tok_embedder(64)
    p = tmp_path / "r2_partial_hdr_src.srm"
    with RecallStore.open(p, embedder=emb, key_dim=64, device="cpu", secret_key=SEC_KEY) as st:
        st.add(["Base doc 0"])
        st.compact()
        base_end = st._base_file_bytes
        st.add(["Frame 1 doc"])
        st.commit()
        st.add(["Frame 2 doc"])
        st.commit()

    raw = p.read_bytes()
    frames = _locate_wal_frames(raw, base_end)
    f1_s, f1_e = frames[0]
    f2_s, _ = frames[1]
    assert f1_e == f2_s
    valid_partial = raw[f2_s : f2_s + 24]  # 24 bytes: covers magic(4)+ver(1)+flags(1)+reserved(2)+seq(8)+salt[:8]

    # Sanity check: valid 24-byte partial header recovers frame 1 cleanly
    p_ok = tmp_path / "r2_partial_valid.srm"
    p_ok.write_bytes(raw[:f2_s] + valid_partial)
    ro_ok = RecallStore.load(p_ok, embedder=emb, device="cpu", secret_key=SEC_KEY, recover_torn_tail=True)
    assert ro_ok.n_records == 2

    # 1. Bad version at byte 4 (5-byte partial header)
    b_ver = bytearray(valid_partial[:5])
    b_ver[4] = 99
    # 2. Unknown flag bit at byte 5 (6-byte partial header)
    b_uflag = bytearray(valid_partial[:6])
    b_uflag[5] |= 0x80
    # 3. Downgraded security tier flag at byte 5 (6-byte partial header)
    b_sflag = bytearray(valid_partial[:6])
    b_sflag[5] = 0x00
    # 4. Non-zero reserved field at bytes 6..8 (8-byte partial header)
    b_res = bytearray(valid_partial[:8])
    struct.pack_into("<H", b_res, 6, 1)
    # 5. Wrong frame_seq at bytes 8..16 (16-byte partial header)
    b_seq = bytearray(valid_partial[:16])
    struct.pack_into("<Q", b_seq, 8, 777)

    for name, bad_part in [
        ("bad_ver", b_ver),
        ("unknown_flag", b_uflag),
        ("downgraded_sec_flag", b_sflag),
        ("nonzero_reserved", b_res),
        ("wrong_seq", b_seq),
    ]:
        pb = tmp_path / f"r2_partial_{name}.srm"
        pb.write_bytes(raw[:f2_s] + bytes(bad_part))
        with pytest.raises(SRMSecurityError):
            RecallStore.load(pb, embedder=emb, device="cpu", secret_key=SEC_KEY, recover_torn_tail=True)


def test_wal_facts_lone_surrogate_question_does_not_wedge_commit(tmp_path):
    """Audit R3: lone surrogate in mode='facts', two_tier=False question must fail BEFORE mutating state or queueing WAL."""
    emb = _make_tok_embedder(dim=64)
    p = tmp_path / "facts_surrogate.srm"
    with RecallStore.open(
        p, embedder=emb, key_dim=64, mode="facts", two_tier=False, device="cpu", secret_key=SEC_KEY
    ) as st:
        with pytest.raises(UnicodeEncodeError):
            st.add([("bad\ud800question", "clean answer")])
        assert st.n_records == 0
        st.add([("good question", "good answer")])
        rec1 = st.commit()
        assert rec1.tip_hash_hex
        with pytest.raises(UnicodeEncodeError):
            st.update(0, ("bad\ud800question2", "clean new answer"))
        st.update(0, ("updated question", "updated answer"))
        rec2 = st.commit()
        assert rec2.tip_hash_hex != rec1.tip_hash_hex

    reloaded = RecallStore.load(p, embedder=emb, device="cpu", secret_key=SEC_KEY)
    assert reloaded.n_records == 1
    assert reloaded.vault.get(0) == "updated answer"


@pytest.mark.parametrize("residual_q", [True, False])
def test_wal_empty_base_preserves_custom_ivf_params_on_reload(tmp_path, residual_q):
    """Audit R3: custom ivf_nlist/ivf_nprobe passed to open() on an empty file must persist across uncompacted WAL reload."""
    emb = _make_tok_embedder(dim=64)
    p = tmp_path / f"custom_ivf_res{int(residual_q)}.srm"
    docs = [f"Document {i} about directive-{i:04d} threshold {1000 + i} EUR." for i in range(24)]
    with RecallStore.open(
        p,
        embedder=emb,
        key_dim=64,
        device="cpu",
        secret_key=SEC_KEY,
        residual_quantization=residual_q,
        ivf_nlist=4,
        ivf_nprobe=2,
    ) as st:
        st.add(docs)
        st.commit()
        st.add(["Extra follow-up document 25 about directive-0025."])
        st.commit()
        assert st.rabitq is not None and st.rabitq.ivf is not None
        assert st.rabitq.ivf.nlist == 4
        assert st.rabitq.ivf.nprobe == 2

    reloaded = RecallStore.load(p, embedder=emb, device="cpu", secret_key=SEC_KEY)
    assert reloaded.n_records == 25
    assert reloaded._ivf_nlist == 4
    assert reloaded._ivf_nprobe == 2
    assert reloaded.rabitq is not None and reloaded.rabitq.ivf is not None
    assert reloaded.rabitq.ivf.nlist == 4
    assert reloaded.rabitq.ivf.nprobe == 2


def test_v12_parallel_mac_v4_security_and_v3_backward_compat(tmp_path: pathlib.Path) -> None:
    """Verify v4 parallel Merkle MAC detects 1-bit tampering and remains compatible with legacy v3 MAC."""
    emb = _make_tok_embedder(dim=64)
    p_v4 = tmp_path / "mac_v4.srm"
    p_v3 = tmp_path / "mac_v3.srm"
    docs = [f"Mac test doc {i} token-{i:05d} invoice INV-{10000 + i}" for i in range(64)]

    st = RecallStore(embedder=emb, key_dim=64, device="cpu", secret_key=SEC_KEY)
    st.add(docs)
    st.save(p_v4)
    st.save(p_v3, compat_v10=True)

    with safe_open(str(p_v4), framework="numpy", device="cpu") as sf:
        m_v4 = dict(sf.metadata() or {})
        t_v4 = {k: sf.get_tensor(k) for k in sf.keys()}
    with safe_open(str(p_v3), framework="numpy", device="cpu") as sf:
        m_v3 = dict(sf.metadata() or {})
        t_v3 = {k: sf.get_tensor(k) for k in sf.keys()}

    assert m_v4["srm_mac"].startswith("v4:") and len(m_v4["srm_mac"]) == 67
    assert (not m_v3["srm_mac"].startswith("v4:")) and len(m_v3["srm_mac"]) == 64

    # Both v4 and legacy v3 load & inspect cleanly
    st_r4 = RecallStore.load(p_v4, embedder=emb, device="cpu", secret_key=SEC_KEY)
    st_r3 = RecallStore.load(p_v3, embedder=emb, device="cpu", secret_key=SEC_KEY)
    assert st_r4.n_records == 64 and st_r3.n_records == 64
    assert RecallStore.inspect(p_v4, secret_key=SEC_KEY)["tier2_mac_verified"] is True
    assert RecallStore.inspect(p_v3, secret_key=SEC_KEY)["tier2_mac_verified"] is True

    # Legacy v3 file still supports WAL append and reload cleanly
    with RecallStore.open(p_v3, embedder=emb, device="cpu", secret_key=SEC_KEY) as st_open_v3:
        st_open_v3.add(["WAL appended onto legacy v3 file INV-99999"])
        rec_v3 = st_open_v3.commit()
    st_r3_wal = RecallStore.load(
        p_v3, embedder=emb, device="cpu", secret_key=SEC_KEY, expected_tip_hash=rec_v3.tip_hash_hex
    )
    assert st_r3_wal.n_records == 65

    # 1-bit tamper in tensor payload or metadata MUST fail closed on v4
    p_tamper = tmp_path / "mac_v4_tamper.srm"
    bad_t = {k: v.copy() for k, v in t_v4.items()}
    bad_t["rabitq.packed_sign"][0, 0] ^= np.uint8(1)
    p_tamper.write_bytes(st_save_bytes(bad_t, metadata=m_v4))
    with pytest.raises(SRMSecurityError, match="MAC"):
        RecallStore.load(p_tamper, embedder=emb, device="cpu", secret_key=SEC_KEY)

    # Malformed v4 prefix / truncated hex MUST fail closed
    bad_m = dict(m_v4)
    bad_m["srm_mac"] = "v4:" + "0" * 62
    p_tamper.write_bytes(st_save_bytes(t_v4, metadata=bad_m))
    with pytest.raises(SRMSecurityError, match="MAC"):
        RecallStore.load(p_tamper, embedder=emb, device="cpu", secret_key=SEC_KEY)


def test_v12_chunked_ex3_zstd_roundtrip_legacy_compat_and_fail_closed(tmp_path: pathlib.Path) -> None:
    """Verify multi-frame parallel packed_ex3_zstd (>= 4 MiB) round-trips bit-exactly, stays readable
    by single-stream legacy readers, and fails closed on corrupted chunk metadata or zip-bombs.
    """
    import zstandard as _zstd
    from simeron_recall.rabitq import ConformalRaBitQ

    # 12,000 rows x 1024d -> 12000 * 384 B = 4.39 MiB > 4 MiB chunk threshold!
    rng = np.random.default_rng(1234)
    n_docs, d = 12_000, 1024
    X = rng.standard_normal((n_docs, d)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    mu = torch.zeros(d, dtype=torch.float32)
    pcs = torch.zeros((0, d), dtype=torch.float32)
    rq = ConformalRaBitQ(mu, pcs, d_key=d, key_bits=4, seed=777, device="cpu", residual=True)
    rq.add_batch(torch.from_numpy(X), return_anchors=False)
    orig_ex3 = rq.packed_ex3.copy()

    tensors, meta = rq.export_tensors(omit_seed=False)
    assert "rabitq.packed_ex3_zstd" in tensors
    assert isinstance(meta.get("ex3_chunk_rows"), list) and len(meta["ex3_chunk_rows"]) >= 2
    assert isinstance(meta.get("ex3_chunk_bytes"), list) and len(meta["ex3_chunk_bytes"]) == len(meta["ex3_chunk_rows"])
    assert sum(meta["ex3_chunk_rows"]) == n_docs
    assert sum(meta["ex3_chunk_bytes"]) == int(tensors["rabitq.packed_ex3_zstd"].nbytes)

    # 1. Parallel chunked decode matches bit-exactly + extra_capacity pre-allocates cleanly
    rq_par = ConformalRaBitQ.from_tensors(tensors, meta, device="cpu", extra_capacity=50)
    assert np.array_equal(rq_par.packed_ex3, orig_ex3)
    assert rq_par._buf_cap == n_docs + 50 and rq_par.n_entries == n_docs

    # 2. Legacy v1.0/v1.1 reader path (without ex3_chunk_* keys) decodes the multi-frame stream bit-exactly!
    meta_legacy = {k: v for k, v in meta.items() if k not in ("ex3_chunk_rows", "ex3_chunk_bytes")}
    rq_leg = ConformalRaBitQ.from_tensors(tensors, meta_legacy, device="cpu")
    assert np.array_equal(rq_leg.packed_ex3, orig_ex3)

    # 3. Fail-closed checks: mismatched metadata, bools, wrong sum, zip-bomb chunk
    bad_only_rows = dict(meta)
    bad_only_rows.pop("ex3_chunk_bytes")
    with pytest.raises(SRMSecurityError):
        ConformalRaBitQ.from_tensors(tensors, bad_only_rows, device="cpu")

    bad_bool = dict(meta, ex3_chunk_rows=[True] + list(meta["ex3_chunk_rows"][1:]))
    with pytest.raises(SRMSecurityError):
        ConformalRaBitQ.from_tensors(tensors, bad_bool, device="cpu")

    bad_sum = dict(meta, ex3_chunk_bytes=[meta["ex3_chunk_bytes"][0] + 1] + list(meta["ex3_chunk_bytes"][1:]))
    with pytest.raises(SRMSecurityError):
        ConformalRaBitQ.from_tensors(tensors, bad_sum, device="cpu")

    # Replace chunk 1 with a zip-bomb frame claiming > chunk_rows[1] * 384 bytes
    bomb_frame = _zstd.ZstdCompressor(level=1).compress(b"\x00" * ((meta["ex3_chunk_rows"][1] * 384) + 4096))
    c0_len = meta["ex3_chunk_bytes"][0]
    raw_bytes = tensors["rabitq.packed_ex3_zstd"].tobytes()
    tail_off = c0_len + meta["ex3_chunk_bytes"][1]
    bomb_stream = raw_bytes[:c0_len] + bomb_frame + raw_bytes[tail_off:]
    bomb_t = dict(tensors)
    bomb_t["rabitq.packed_ex3_zstd"] = np.frombuffer(bomb_stream, dtype=np.uint8).copy()
    bomb_m = dict(meta)
    bomb_m["ex3_chunk_bytes"] = [c0_len, len(bomb_frame)] + list(meta["ex3_chunk_bytes"][2:])
    with pytest.raises(SRMSecurityError, match="zip-bomb"):
        ConformalRaBitQ.from_tensors(bomb_t, bomb_m, device="cpu")


def test_v12_batched_wal_replay_mixed_ops_and_metadata_equivalence(tmp_path: pathlib.Path) -> None:
    """Coalesced WAL replay must match live state bit-exactly across interleaved ADD/UPDATE/DELETE and mixed metadata."""
    emb = _make_tok_embedder(dim=64)
    p = tmp_path / "batched_wal.srm"
    base_docs = [f"Base document {i} domain alpha-{i:04d}" for i in range(40)]
    st0 = RecallStore(embedder=emb, key_dim=64, device="cpu", secret_key=SEC_KEY)
    st0.add(base_docs, metadata=[{"year": 2025, "dept": "core"} for _ in base_docs])
    st0.save(p)

    with RecallStore.open(p, embedder=emb, device="cpu", secret_key=SEC_KEY, shred_on_delete=False) as st:
        # 15 consecutive single-doc WAL ADDs with mixed None and dict metadata
        for i in range(15):
            md = [{"year": 2026, "dept": "sales"}] if (i % 2 == 0) else None
            st.add([f"Batch-1 WAL doc {i} code B1-{i:04d}"], metadata=md)
            st.commit(fsync=False)
        # Interleaved UPDATE and tombstone DELETE
        st.update(42, "Updated WAL doc 42 code UPD-4242", metadata={"year": 2027, "dept": "legal"})
        st.commit(fsync=False)
        st.delete(43, shred=False)
        st.commit(fsync=False)
        # Another 10 consecutive single-doc WAL ADDs
        for i in range(10):
            st.add([f"Batch-2 WAL doc {i} code B2-{i:04d}"], metadata=[{"year": 2026, "dept": "eng"}])
            rec = st.commit(fsync=False)

        live_n = st.n_records
        live_tomb = set(st.tombstones)
        live_sign = st.rabitq.packed_sign.copy()
        live_ex3 = st.rabitq.packed_ex3.copy()
        live_hits_b1 = [(h.record_id, h.text) for h in st.search("B1-0010", top_k=3)]
        live_hits_upd = [(h.record_id, h.text) for h in st.search("UPD-4242", top_k=3, where={"dept": "legal"})]
        live_hits_b2 = [(h.record_id, h.text) for h in st.search("B2-0007", top_k=3, where={"dept": "eng"})]

    reloaded = RecallStore.load(
        p, embedder=emb, device="cpu", secret_key=SEC_KEY, expected_tip_hash=rec.tip_hash_hex
    )
    assert reloaded.n_records == live_n == 65
    assert reloaded.tombstones == live_tomb == {43}
    assert np.array_equal(reloaded.rabitq.packed_sign, live_sign)
    assert np.array_equal(reloaded.rabitq.packed_ex3, live_ex3)
    assert [(h.record_id, h.text) for h in reloaded.search("B1-0010", top_k=3)] == live_hits_b1
    assert [(h.record_id, h.text) for h in reloaded.search("UPD-4242", top_k=3, where={"dept": "legal"})] == live_hits_upd
    assert [(h.record_id, h.text) for h in reloaded.search("B2-0007", top_k=3, where={"dept": "eng"})] == live_hits_b2
    assert reloaded.vault.get(43) is None


def test_v12_compact_background_concurrent_search_and_safe_close(tmp_path: pathlib.Path) -> None:
    """Verify `compact_background()` lets concurrent readers search without error and `close()` joins cleanly."""
    import concurrent.futures as _cf

    emb = _make_tok_embedder(dim=64)
    p = tmp_path / "bg_compact.srm"
    st0 = RecallStore(embedder=emb, key_dim=64, device="cpu", secret_key=SEC_KEY)
    st0.add([f"Corpus entry {i} topic topic-{i % 100}" for i in range(600)])
    st0.save(p, passphrase=PASSPHRASE)

    with RecallStore.open(p, embedder=emb, device="cpu", secret_key=SEC_KEY, passphrase=PASSPHRASE) as st:
        for i in range(25):
            st.add([f"Recent WAL entry {i} ticket TKT-{5000 + i}"])
            st.commit(fsync=False)

        fut = st.compact_background()
        errors: list[Exception] = []
        n_searches = 0

        def _reader(tid: int) -> int:
            cnt = 0
            try:
                for step in range(20):
                    tok_q = f"TKT-{5000 + ((tid * 7 + step) % 25)}"
                    hits = st.search(f"Recent WAL entry ticket {tok_q}", top_k=5)
                    assert any(tok_q in h.text for h in hits)
                    cnt += 1
            except Exception as exc:
                errors.append(exc)
            return cnt

        with _cf.ThreadPoolExecutor(max_workers=4) as rpool:
            futs = [rpool.submit(_reader, tid) for tid in range(4)]
            n_searches = sum(f.result() for f in futs)

        rec = fut.result(timeout=30)
        assert not errors, f"Concurrent reader errors during compact_background(): {errors}"
        assert n_searches == 80
        assert rec.compacted is True
        assert st.wal_stats()["wal_pending_frames"] == 0

        # Trigger another background compaction and immediately exit context manager (`close()` must join cleanly!)
        st.add(["Final pre-close entry TKT-9999"])
        st.commit(fsync=False)
        fut2 = st.compact_background()
    # Context manager exited (`close()` completed); fut2 must already be finished cleanly!
    rec2 = fut2.result(timeout=5)
    assert rec2.compacted is True
    reopened = RecallStore.load(
        p, embedder=emb, device="cpu", secret_key=SEC_KEY, passphrase=PASSPHRASE, expected_tip_hash=rec2.tip_hash_hex
    )
    assert reopened.n_records == 626
    assert any("TKT-9999" in h.text for h in reopened.search("TKT-9999", top_k=3))


def test_v12_audit_coalesced_wal_rejects_row_size_desync_and_length_cancellation(tmp_path: pathlib.Path) -> None:
    """Audit CRITICAL-1 & HIGH-5: coalesced WAL replay MUST reject oversized/undersized quantized blobs
    and mismatched per-op list lengths (preventing cross-plane n_records != rabitq.n_entries desync).
    """
    from simeron_recall.memory import _replay_wal_ops_zstd
    from simeron_recall.serialization import WAL_OP_ADD, WAL_VEC_EXRABITQ_4B

    emb = _make_tok_embedder(dim=64)
    st = RecallStore(embedder=emb, key_dim=64, device="cpu")
    st.add([f"Seed doc {i}" for i in range(20)])
    codec, valid_blob = st.rabitq.export_row_wal(0)
    assert codec == WAL_VEC_EXRABITQ_4B
    # Force unassigned cid=0xFFFF, beta=0 so residual WAL row validation passes
    unassigned_blob = bytes([0, 0xFF, 0xFF, 0, 0]) + valid_blob[5:]

    # 1. Two ops each with count=1 and 2x valid_blob (over-row injection) MUST fail closed
    bad_over = [
        {"op": WAL_OP_ADD, "start_rid": 20, "count": 1, "vec_codec": codec, "vec_payload": unassigned_blob * 2, "vals_txt": ["a"], "keys_txt": None, "meta_rows": None},
        {"op": WAL_OP_ADD, "start_rid": 21, "count": 1, "vec_codec": codec, "vec_payload": unassigned_blob * 2, "vals_txt": ["b"], "keys_txt": None, "meta_rows": None},
    ]
    with pytest.raises(SRMSecurityError):
        _replay_wal_ops_zstd(st, bad_over)
    assert st.n_records == 20 and st.rabitq.n_entries == 20

    # 2. Metadata list length cancellation (count=2 len=1 + count=2 len=3) MUST fail closed
    bad_meta_len = [
        {"op": WAL_OP_ADD, "start_rid": 20, "count": 2, "vec_codec": codec, "vec_payload": unassigned_blob * 2, "vals_txt": ["a", "b"], "keys_txt": None, "meta_rows": [{"k": 1}]},
        {"op": WAL_OP_ADD, "start_rid": 22, "count": 2, "vec_codec": codec, "vec_payload": unassigned_blob * 2, "vals_txt": ["c", "d"], "keys_txt": None, "meta_rows": [{"k": 2}, {"k": 3}, {"k": 4}]},
    ]
    with pytest.raises(SRMSecurityError, match="meta_rows length"):
        _replay_wal_ops_zstd(st, bad_meta_len)
    assert st.n_records == 20 and st.rabitq.n_entries == 20


def test_v12_audit_compact_background_fifo_ordering_and_concurrent_close(tmp_path: pathlib.Path) -> None:
    """Audit HIGH-2, HIGH-3, CRITICAL-3, MEDIUM-6:
    - `compact_background(); add(); commit()` MUST execute in strict FIFO order (zero invalidated tip_hash).
    - Two concurrent `close()` calls during queued background compactions MUST drain cleanly without error.
    - `save_bytes()` and `wal_stats()` MUST remain race-free under concurrent mutations/compaction.
    """
    import threading as _th

    emb = _make_tok_embedder(dim=64)
    p = tmp_path / "fifo_bg.srm"
    st0 = RecallStore(embedder=emb, key_dim=64, device="cpu", secret_key=SEC_KEY)
    st0.add([f"Initial doc {i}" for i in range(120)])
    st0.save(p)

    # 1. Strict FIFO ordering: warm pool -> compact_background() -> add() -> commit()
    with RecallStore.open(p, embedder=emb, device="cpu", secret_key=SEC_KEY) as st:
        st.add(["Warmup doc"])
        st.commit(fsync=False)
        st.compact_background().result(timeout=15)  # warm worker pool

        for step in range(10):
            st.add([f"Pre-compact {step}"])
            st.commit(fsync=False)
            fut_c = st.compact_background()
            st.add([f"Post-compact {step}"])
            rec_post = st.commit(fsync=False)
            rec_c = fut_c.result(timeout=15)
            assert rec_c.compacted is True
            assert rec_post.compacted is False
            assert rec_post.snapshot_epoch == rec_c.snapshot_epoch
            assert rec_post.frame_seq == 1
            # Verify save_bytes() succeeds cleanly under lock
            raw_snap = st.save_bytes()
            assert len(raw_snap) > 0

        final_tip = rec_post.tip_hash_hex
        # Verify wal_stats never reports wal_attached=False during compaction
        fut_last = st.compact_background()
        while not fut_last.done():
            ws = st.wal_stats()
            assert ws["wal_attached"] is True
        rec_last = fut_last.result(timeout=15)
        final_tip = rec_last.tip_hash_hex

    reopened = RecallStore.load(
        p, embedder=emb, device="cpu", secret_key=SEC_KEY, expected_tip_hash=final_tip
    )
    assert reopened.n_records == 120 + 1 + 20

    # 2. Concurrent close() with two queued background compactions MUST NOT fail queued jobs
    st_cc = RecallStore.open(p, embedder=emb, device="cpu", secret_key=SEC_KEY)
    st_cc.add(["Concurrent close doc"])
    st_cc.commit(fsync=False)
    f1 = st_cc.compact_background()
    f2 = st_cc.compact_background()
    bar = _th.Barrier(2)
    close_errs: list[Exception] = []

    def _closer() -> None:
        try:
            bar.wait(timeout=5)
            st_cc.close()
        except Exception as exc:
            close_errs.append(exc)

    t1 = _th.Thread(target=_closer)
    t2 = _th.Thread(target=_closer)
    t1.start()
    t2.start()
    t1.join(timeout=15)
    t2.join(timeout=15)
    assert not close_errs
    r1 = f1.result(timeout=5)
    r2 = f2.result(timeout=5)
    assert r1.compacted is True and r2.compacted is True and r2.snapshot_epoch == r1.snapshot_epoch + 1


def test_v12_audit_zstd_frame_smuggling_skippable_and_erased_mask_fail_closed() -> None:
    """Audit MEDIUM-1, MEDIUM-7, LOW-1, LOW-2:
    - Skippable frames, multi-frame inside single chunk, trailing truncated frames rejected.
    - Non-binary / wrong-dtype / wrong-shape `rabitq.erased_mask` rejected.
    - Uppercase hex rejected by `_try_parse_hex32`.
    """
    import struct as _st
    import zstandard as _zstd
    from simeron_recall.keyed_bm25 import _safe_zstd_decompress
    from simeron_recall.rabitq import ConformalRaBitQ, _zstd_decompress_into_array
    from simeron_recall.serialization import _try_parse_hex32

    f100 = _zstd.ZstdCompressor(level=1).compress(b"A" * 100)
    skip0 = _st.pack("<II", 0x184D2A50, 0)
    out = np.empty(200, dtype=np.uint8)

    # Skippable prefix & suffix rejected
    with pytest.raises(SRMSecurityError):
        _zstd_decompress_into_array(np.frombuffer(skip0 + f100, dtype=np.uint8), out, 100, "test")
    with pytest.raises(SRMSecurityError):
        _zstd_decompress_into_array(np.frombuffer(f100 + skip0, dtype=np.uint8), out, 100, "test")
    # Truncated trailing frame rejected
    with pytest.raises(SRMSecurityError):
        _zstd_decompress_into_array(np.frombuffer(f100 + f100[:5], dtype=np.uint8), out, 100, "test")
    # Two frames inside one chunk with chunk metadata (max_frames=1) rejected
    with pytest.raises(SRMSecurityError):
        _zstd_decompress_into_array(
            np.frombuffer(f100 + f100, dtype=np.uint8),
            out,
            200,
            "test",
            chunk_rows=[2],
            chunk_bytes=[len(f100) * 2],
            row_bytes=100,
        )
    # Negative expected_bytes in _safe_zstd_decompress raises SRMSecurityError (not ValueError)
    with pytest.raises(SRMSecurityError):
        _safe_zstd_decompress(f100, -1)
    # Non-contiguous destination raises SRMSecurityError (not TypeError)
    with pytest.raises(SRMSecurityError):
        _zstd_decompress_into_array(np.frombuffer(f100, dtype=np.uint8), out[::2], 100, "test")

    # Uppercase hex rejected in _try_parse_hex32
    assert _try_parse_hex32("a" * 64) is not None
    assert _try_parse_hex32("A" * 64) is None

    # Invalid erased_mask dtype/values rejected in ConformalRaBitQ.from_tensors
    rng = np.random.default_rng(7)
    X = rng.standard_normal((10, 64)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    rq = ConformalRaBitQ(torch.zeros(64), torch.zeros((0, 64)), d_key=64, key_bits=4, seed=777, device="cpu", residual=True)
    rq.add_batch(torch.from_numpy(X), return_anchors=False)
    t_rq, m_rq = rq.export_tensors()
    bad_t = dict(t_rq, **{"rabitq.erased_mask": np.full(10, 2, dtype=np.uint8)})
    with pytest.raises(SRMSecurityError, match="erased_mask"):
        ConformalRaBitQ.from_tensors(bad_t, m_rq, device="cpu")
    bad_t2 = dict(t_rq, **{"rabitq.erased_mask": np.full(10, np.nan, dtype=np.float32)})
    with pytest.raises(SRMSecurityError, match="erased_mask"):
        ConformalRaBitQ.from_tensors(bad_t2, m_rq, device="cpu")


def test_v12_audit_wal_add_hint_bounded_and_raw_f16_ivf_parity(tmp_path: pathlib.Path) -> None:
    """Audit CRITICAL-2 & HIGH-3:
    - `_safe_wal_add_hint` ignores bogus unbacked counts (zero OOM amplification).
    - Consecutive `RAW_F16` WAL ops across IVF rebuild thresholds preserve bit-exact live parity on reload.
    """
    from simeron_recall.memory import _safe_wal_add_hint
    from simeron_recall.serialization import WAL_OP_ADD, WAL_VEC_RAW_F16

    bogus_ops = [
        {"op": WAL_OP_ADD, "start_rid": 0, "count": 500_000, "vec_codec": WAL_VEC_RAW_F16, "vec_payload": b""},
    ]
    assert _safe_wal_add_hint(bogus_ops, base_n_records=0, key_dim=1024) == 0

    # Real live RAW_F16 IVF boundary parity: base 10 (<16) -> add 10 (builds IVF -> RAW_F16) -> add 10 -> reload
    raw_emb = _make_tok_embedder(dim=64)
    emb = lambda texts: raw_emb(texts).half().float()  # exact float16 inputs -> 0 quantization loss in RAW_F16
    p = tmp_path / "ivf_parity.srm"
    st0 = RecallStore(embedder=emb, key_dim=64, device="cpu")
    st0.add([f"Doc base {i}" for i in range(10)])
    st0.save(p)
    with RecallStore.open(p, embedder=emb, device="cpu") as st:
        st.add([f"Doc batch1 {i}" for i in range(10)])  # triggers IVF creation -> RAW_F16
        st.commit(fsync=False)
        st.add([f"Doc batch2 {i}" for i in range(10)])
        rec = st.commit(fsync=False)
        live_c = st.rabitq.ivf.centroids_f16.copy()
        live_ps = st.rabitq.packed_sign.copy()
        live_ex3 = st.rabitq.packed_ex3.copy()
        live_beta = st.rabitq.beta_f16.copy()
        live_delta = list(st.rabitq.ivf.delta_ids)
    reloaded = RecallStore.load(p, embedder=emb, device="cpu", expected_tip_hash=rec.tip_hash_hex)
    assert np.array_equal(reloaded.rabitq.ivf.centroids_f16, live_c)
    assert np.array_equal(reloaded.rabitq.packed_sign, live_ps)
    assert np.array_equal(reloaded.rabitq.packed_ex3, live_ex3)
    assert np.array_equal(reloaded.rabitq.beta_f16, live_beta)
    assert list(reloaded.rabitq.ivf.delta_ids) == live_delta == list(range(20, 30))


# ---------------------------------------------------------------------------
# 10. v1.2 Round-2 Concurrency, Crypto, Zstd & WAL Hardening Regression Suite
# ---------------------------------------------------------------------------
def test_v12_r2_ticket_lock_cancelled_waiter_and_submit_failure_no_deadlock(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round-2 Concurrency CRITICAL-1 & CRITICAL-2:
    - A waiter interrupted by BaseException (e.g. KeyboardInterrupt) while waiting for its FIFO ticket
      must mark its ticket cancelled so subsequent writers and `close()` never deadlock.
    - If `_bg_compact_pool.submit()` raises, the ticket is released cleanly with zero hang.
    """
    import threading as _th

    emb = _make_tok_embedder(dim=64)
    p = tmp_path / "r2_ticket_cancel.srm"
    with RecallStore.open(p, embedder=emb, key_dim=64, device="cpu", secret_key=SEC_KEY) as st:
        st.add(["Seed doc 0"])
        st.commit(fsync=False)

        # 1. Inject KeyboardInterrupt inside _ticket_cond.wait() for a queued waiter
        entered_wait = _th.Event()
        real_cond = st._ticket_cond

        class _InterruptOnceCond:
            def __init__(self, inner):
                self._inner = inner
                self._fired = False

            def __enter__(self):
                return self._inner.__enter__()

            def __exit__(self, *a):
                return self._inner.__exit__(*a)

            def notify_all(self):
                return self._inner.notify_all()

            def wait(self, timeout=None):
                if not self._fired:
                    self._fired = True
                    entered_wait.set()
                    raise KeyboardInterrupt("simulated Ctrl-C in ticket wait")
                return self._inner.wait(timeout)

        st._ticket_cond = _InterruptOnceCond(real_cond)  # type: ignore[assignment]
        exc_holder: list[BaseException] = []

        with st._writer_scope():
            def _do_interrupted_add() -> None:
                try:
                    st.add(["Interrupted doc"])
                except BaseException as exc:
                    exc_holder.append(exc)

            t_waiter = _th.Thread(target=_do_interrupted_add)
            t_waiter.start()
            assert entered_wait.wait(timeout=5.0)
            t_waiter.join(timeout=5.0)

        st._ticket_cond = real_cond
        assert len(exc_holder) == 1 and isinstance(exc_holder[0], KeyboardInterrupt)
        # Subsequent write MUST NOT deadlock!
        st.add(["Post-interrupt doc 1"])
        rec1 = st.commit(fsync=False)
        assert st.n_records == 2

        # 2. Simulate _bg_compact_pool.submit() raising RuntimeError -> ticket must advance cleanly
        class _BrokenPool:
            def submit(self, *a, **kw):
                raise RuntimeError("simulated pool submit failure")

            def shutdown(self, wait=True):
                pass

        st._bg_compact_pool = _BrokenPool()  # type: ignore[assignment]
        with pytest.raises(RuntimeError, match="simulated pool submit failure"):
            st.compact_background()
        st._bg_compact_pool = None
        st.add(["Post-broken-pool doc 2"])
        rec2 = st.commit(fsync=False)
        assert st.n_records == 3 and rec2.tip_hash_hex != rec1.tip_hash_hex


def test_v12_r2_concurrent_open_fresh_file_atomic_and_detached_wal_fail_closed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round-2 Concurrency HIGH-2, CRITICAL-3 & MEDIUM-1:
    - Concurrent `RecallStore.open()` on a brand-new path yields exactly 1 clean winner and
      `BlockingIOError` for all losers (ZERO 0-byte `SRMSecurityError` races).
    - If `compact()` fails to re-open/lock the replaced file, `_wal_detached` fails closed on future writes.
    """
    import threading as _th

    emb = _make_tok_embedder(dim=64)
    p_fresh = tmp_path / "r2_fresh_race.srm"
    bar = _th.Barrier(6)
    winners: list[RecallStore] = []
    block_errs: list[Exception] = []
    other_errs: list[Exception] = []
    lock = _th.Lock()

    def _opener() -> None:
        bar.wait(timeout=5.0)
        try:
            st = RecallStore.open(p_fresh, embedder=emb, key_dim=64, device="cpu", secret_key=SEC_KEY)
            with lock:
                winners.append(st)
        except BlockingIOError as exc:
            with lock:
                block_errs.append(exc)
        except Exception as exc:
            with lock:
                other_errs.append(exc)

    threads = [_th.Thread(target=_opener) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15.0)
    try:
        assert not other_errs, f"Unexpected errors in concurrent fresh open(): {other_errs}"
        assert len(winners) == 1
        assert len(block_errs) == 5
        winners[0].add(["Winner doc"])
        rec = winners[0].commit(fsync=False)
    finally:
        for w in winners:
            w.close()

    re = RecallStore.load(p_fresh, embedder=emb, device="cpu", secret_key=SEC_KEY, expected_tip_hash=rec.tip_hash_hex)
    assert re.n_records == 1

    # Verify `_wal_detached` fail-closed when reopen after compact fails
    import simeron_recall.store as _store_mod

    p_det = tmp_path / "r2_detached.srm"
    st_det = RecallStore.open(p_det, embedder=emb, key_dim=64, device="cpu")
    try:
        st_det.add(["Detached test doc"])
        st_det.commit(fsync=False)
        monkeypatch.setattr(_store_mod, "reacquire_os_lock", lambda *a, **kw: (_ for _ in ()).throw(BlockingIOError("injected lock loss")))
        with pytest.raises(BlockingIOError, match="injected lock loss"):
            st_det.compact()
        assert st_det._wal_detached is True
        st_det.add(["After detach"])
        with pytest.raises(BlockingIOError, match="detached"):
            st_det.commit(fsync=False)
        with pytest.raises(BlockingIOError, match="detached"):
            st_det.compact()
        with pytest.raises(BlockingIOError, match="detached"):
            st_det.compact_background()
        with pytest.raises(BlockingIOError, match="detached"):
            st_det.save(p_det, append=False)
        # Saving emergency backup to a DIFFERENT path remains permitted
        p_backup = tmp_path / "r2_detached_backup.srm"
        st_det.save(p_backup, append=False)
        assert p_backup.exists() and p_backup.stat().st_size > 0
        with pytest.raises(BlockingIOError, match="detached"):
            st_det.save(p_det, append=False)
        p_backup = tmp_path / "r2_detached_backup.srm"
        st_det.save(p_backup, append=False)
        assert p_backup.exists()
    finally:
        st_det.close()


def test_v12_r2_reentrant_commit_shred_survives_concurrent_close(tmp_path: pathlib.Path) -> None:
    """Round-2 Concurrency HIGH-1: re-entrant `_writer_scope` during `commit()` GDPR shred compaction
    must complete even if another thread concurrently sets `_closing = True` in `close()`.
    """
    import threading as _th
    import time as _time

    emb = _make_tok_embedder(dim=64)
    p = tmp_path / "r2_shred_close.srm"
    st = RecallStore.open(p, embedder=emb, key_dim=64, device="cpu", secret_key=SEC_KEY, shred_on_delete=True)
    st.add(["Secret doc 0", "Keep doc 1"])
    st.commit(fsync=False)
    st.delete(0, shred=True)

    entered_compact = _th.Event()
    allow_compact = _th.Event()
    orig_compact = st._compact_unlocked

    def _hooked_compact(*args, **kwargs):
        entered_compact.set()
        assert allow_compact.wait(timeout=5.0)
        return orig_compact(*args, **kwargs)

    st._compact_unlocked = _hooked_compact  # type: ignore[method-assign]
    commit_res: list[Any] = []
    commit_err: list[BaseException] = []

    def _do_commit() -> None:
        try:
            commit_res.append(st.commit(fsync=False))
        except BaseException as exc:
            commit_err.append(exc)

    t_commit = _th.Thread(target=_do_commit)
    t_commit.start()
    assert entered_compact.wait(timeout=5.0)

    t_close = _th.Thread(target=st.close)
    t_close.start()
    try:
        # Wait briefly until close() has set `_closing = True`
        deadline = _time.perf_counter() + 2.0
        while (not st._closing) and _time.perf_counter() < deadline:
            _time.sleep(0.005)
        assert st._closing is True
    finally:
        allow_compact.set()

    t_commit.join(timeout=10.0)
    t_close.join(timeout=10.0)
    assert not commit_err, f"Re-entrant shred commit failed during concurrent close(): {commit_err}"
    assert len(commit_res) == 1 and commit_res[0].compacted is True
    re = RecallStore.load(p, embedder=emb, device="cpu", secret_key=SEC_KEY, expected_tip_hash=commit_res[0].tip_hash_hex)
    assert re.vault.get(0) is None and re.vault.get(1) == "Keep doc 1"


def test_v12_r2_zstd_validator_bm25_rle_dos_and_0d_mac_injectivity() -> None:
    """Round-2 Crypto/Zstd H1, H2, M1, M3:
    - KeyedBM25.from_tensors blocks RLE postings DoS when `dl_u16 == 0` or `total_postings` exceeds doc-length bound.
    - `validate_zstd_frames` blocks `btype=2, bsize=0` and lying `Frame_Content_Size` (exceeding max block capacity).
    - `compute_srm_v2_mac_v4` distinguishes 0-D scalar tensors from 1-D `(1,)` tensors.
    - `lexbloom` & `zstd_store` block skippable frames via shared `validate_zstd_frames`.
    """
    import struct as _st
    import zstandard as _zstd
    from simeron_recall.keyed_bm25 import KeyedBM25
    from simeron_recall.lexbloom import ZeroPlaintextLexBloom
    from simeron_recall.serialization import compute_srm_v2_mac_v4, validate_zstd_frames
    from simeron_recall.zstd_store import EncryptedZstdVault

    # 1. Valid 0-byte Zstd frame passes validate_zstd_frames(exact_size=True, max_bytes=0)
    empty_z = _zstd.ZstdCompressor(level=1).compress(b"")
    assert validate_zstd_frames(empty_z, 0, "empty") == (0, True)

    # 2. Illegal btype=2 (Compressed) with bsize=0 rejected
    # Frame header: magic(4) + FHD=0x20 (Single_Segment=1, FCS 1B) + FCS=0x00 + BlockHdr(last=1, btype=2, bsize=0 => 0x05 0x00 0x00)
    bad_btype2_zero = b"\x28\xb5\x2f\xfd\x20\x00\x05\x00\x00"
    with pytest.raises(SRMSecurityError, match="zero-length compressed"):
        validate_zstd_frames(bad_btype2_zero, 1024, "btype2_zero", exact_size=False)

    # 3. Lying Frame_Content_Size: single-segment FCS=200 (1B) with 1 raw block of size 10 (n_comp_blocks=0, 10 != 200)
    # BlockHdr: last=1 | (btype=0 << 1) | (10 << 3) = 81 = 0x51
    bad_fcs_raw = b"\x28\xb5\x2f\xfd\x20\xc8" + bytes([0x51, 0x00, 0x00]) + (b"A" * 10)
    with pytest.raises(SRMSecurityError, match="raw/RLE frame declares"):
        validate_zstd_frames(bad_fcs_raw, 200, "lying_raw_fcs")

    # 4. Lying Frame_Content_Size on compressed block: 1 compressed block cannot exceed block_max=131072, yet FCS=500000!
    # FHD=0xA0 (FCS_Flag=2 -> 4-byte FCS, Single_Segment=1 -> window=fcs, wait use Window_Desc=0x00 -> win=1024, FCS_Flag=2 -> FHD=0x80)
    # Actually: FHD=0x80 -> FCS_Flag=2 (4B FCS), Single_Segment=0 -> Window_Descriptor=0x00 (1024B) -> block_max=1024
    # FCS = 500000 (little-endian uint32), 1 compressed block of bsize=1: bh = 1 | (2<<1) | (1<<3) = 13 = 0x0D
    bad_fcs_comp = b"\x28\xb5\x2f\xfd\x80\x00" + _st.pack("<I", 500_000) + bytes([0x0D, 0x00, 0x00, 0xFF])
    with pytest.raises(SRMSecurityError, match="exceeds maximum possible output|exceeds"):
        validate_zstd_frames(bad_fcs_comp, 500_000, "lying_comp_fcs")

    # 5. KeyedBM25 RLE postings DoS blocked when dl_u16 is all zeros
    fake_post = _zstd.ZstdCompressor(level=1).compress(b"\x00" * 1024)
    bm_tensors = {
        "kbm25.term_hashes": np.array([12345], dtype=np.uint64),
        "kbm25.term_offsets": np.array([0, 1024], dtype=np.uint64),
        "kbm25.term_df": np.array([1], dtype=np.uint32),
        "kbm25.dl_u16": np.zeros(10, dtype=np.uint16),
        "kbm25.postings_zstd": np.frombuffer(fake_post, dtype=np.uint8).copy(),
    }
    bm_meta = {"n_entries": 10, "n_live": 10, "k1": 1.2, "b": 0.75, "avgdl": 1.0, "postings_bytes": 1024}
    with pytest.raises(SRMSecurityError, match="zero total document length|doc-length bound"):
        KeyedBM25.from_tensors(bm_tensors, bm_meta)

    # 5b. Legitimate long Unix paths / hyphen codes / CJK mixed codes (dl=1, postings=23..52) MUST round-trip!
    for label_doc, doc_txt in [
        ("unix_path", "/opt/apps/prod/region01/cluster02/namespace03/service04/module05/handler06/v1/api/auth/oauth2/token/refresh/policy/check/audit/log/export/metrics/summary"),
        ("hyphen_codes", "AB-CD-EF-GH-IJ-KL-MN-OP-QR-ST-UV-WX-YZ-01-02-03-04-05-06-07-08-09-10-11-12 XY-ZA-BC-DE-FG-HI-JK-LM-NO-PQ-RS-TU-VW-10-20-30-40-50-60-70-80-90-99-88-77"),
        ("cjk_mixed", "東京/" + "/".join(f"item{i}" for i in range(30))),
    ]:
        kb_ok = KeyedBM25()
        kb_ok.add_batch([doc_txt])
        t_ok, m_ok = kb_ok.export_tensors()
        kb_re = KeyedBM25.from_tensors(t_ok, m_ok)
        assert kb_re.vocab_size == kb_ok.vocab_size, f"Failed roundtrip for {label_doc}"

    # 5c. C99-accelerated delta search + candidate scoring matches compacted exact scores bit-for-bit!
    kb_d = KeyedBM25()
    kb_d.add_batch([f"Document {i} neural vector search engine alpha-{i % 17} beta-{i % 11}" for i in range(60)])
    kb_d.compact()
    kb_d.add_batch([f"Fresh WAL doc {j} neural vector search alpha-3 gamma-{j}" for j in range(15)])
    kb_d.update_row(5, "Updated doc 5 neural search gamma-99")
    kb_d.erase_row(12)
    q_test = ["neural vector search alpha-3", "gamma-99 updated", "beta-5 engine"]
    sem_c = np.array([[0, 3, 5, 12, 20, 60, 65, 74]] * len(q_test), dtype=np.int64)
    cands_delta, sw_delta, sc_delta, hc_delta, _ = kb_d.search_and_score_candidates(q_test, sem_c, k_lex=16)
    kb_d.compact()
    cands_comp, sw_comp, sc_comp, hc_comp, _ = kb_d.search_and_score_candidates(q_test, sem_c, k_lex=16)
    assert np.array_equal(cands_delta, cands_comp)
    assert np.allclose(sw_delta, sw_comp, atol=1e-5)
    assert np.allclose(sc_delta, sc_comp, atol=1e-5)
    assert np.array_equal(hc_delta, hc_comp)

    # 6. 0-D scalar vs 1-D (1,) MAC shape injectivity
    mk = b"K" * 32
    m0 = compute_srm_v2_mac_v4(mk, {"x": np.array(42, dtype=np.int64)}, "{}")
    m1 = compute_srm_v2_mac_v4(mk, {"x": np.array([42], dtype=np.int64)}, "{}")
    assert m0 != m1

    # 7. lexbloom and zstd_store reject skippable Zstd frames
    skip0 = _st.pack("<II", 0x184D2A50, 0)
    lb = ZeroPlaintextLexBloom(n_bits=256, device="cpu")
    lb.add_batch(["alpha beta gamma", "delta epsilon zeta"])
    lt, lm = lb.export_tensors()
    if "lexbloom.bitsliced_zstd" in lt:
        lt_bad = dict(lt, **{"lexbloom.bitsliced_zstd": np.frombuffer(skip0 + lt["lexbloom.bitsliced_zstd"].tobytes(), dtype=np.uint8).copy()})
        with pytest.raises(SRMSecurityError):
            ZeroPlaintextLexBloom.from_tensors(lt_bad, lm, device="cpu", n_records=2)

    vz = EncryptedZstdVault(block_size=4, zstd_level=3)
    vz.add_batch(["vault doc zero", "vault doc one"])
    vt, vm = vz.export_tensors()
    off0, off1 = int(vt["vault.offsets"][0]), int(vt["vault.offsets"][1])
    raw_b0 = vt["vault.blob"][off0:off1].tobytes()
    bad_blob = skip0 + raw_b0
    vt_bad = dict(
        vt,
        **{
            "vault.blob": np.frombuffer(bad_blob, dtype=np.uint8).copy(),
            "vault.offsets": np.array([0, len(bad_blob)], dtype=np.int64),
        },
    )
    vz_bad = EncryptedZstdVault.from_tensors(vt_bad, vm)
    with pytest.raises(SRMSecurityError):
        vz_bad.get(0)


def test_v12_r2_ivf_params_erased_wal_auto_ivf_and_pre_qr_dos_blocked(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round-2 Crypto/WAL H3, H4, M2, L2 + active-count IVF auto-build fix:
    - Custom `ivf_nlist`/`ivf_nprobe` preserved on `ConformalRaBitQ` after `RecallStore.load()`.
    - WAL `ADD` and `UPDATE` with `flags & 1` (`erased=True`) rejected by `_replay_wal_ops_zstd`.
    - Deleting 1 of 15 legacy docs then adding 1 (`n_entries=16, n_act=15`) does NOT crash `add_batch`.
    - Invalid `expected_tip_hash` or malformed `packed_ex3_zstd` NEVER invokes `_build_haar_rotation` (zero 4096d QR DoS!).
    """
    import simeron_recall.rabitq as _rq_mod
    import simeron_recall.store as _st_mod
    from simeron_recall.memory import _replay_wal_ops_zstd, _validate_srm_v2_payload
    from simeron_recall.rabitq import ConformalRaBitQ
    from simeron_recall.serialization import WAL_OP_ADD, WAL_OP_UPDATE, WAL_VEC_EXRABITQ_4B

    emb = _make_tok_embedder(dim=64)
    p = tmp_path / "r2_ivf_keep.srm"
    st = RecallStore(embedder=emb, key_dim=64, device="cpu", ivf_nlist=4, ivf_nprobe=2)
    st.add([f"IVF preserve doc {i}" for i in range(32)])
    st.save(p)

    # 1. ivf_nlist / ivf_nprobe preserved onto ConformalRaBitQ across reload!
    re = RecallStore.load(p, embedder=emb, device="cpu")
    assert re.rabitq is not None
    assert re.rabitq.ivf_nlist == 4 and re.rabitq.ivf_nprobe == 2

    # 2. WAL ADD and UPDATE with flags=1 (erased) rejected by _replay_wal_ops_zstd
    codec, valid_blob = re.rabitq.export_row_wal(0)
    assert codec == WAL_VEC_EXRABITQ_4B
    erased_blob = bytes([1, 0xFF, 0xFF, 0, 0]) + valid_blob[5:]
    with pytest.raises(SRMSecurityError, match="Erased flag"):
        _replay_wal_ops_zstd(
            re,
            [
                {
                    "op": WAL_OP_ADD,
                    "start_rid": re.n_records,
                    "count": 1,
                    "vec_codec": codec,
                    "vec_payload": erased_blob,
                    "vals_txt": ["sneaky erased add"],
                    "keys_txt": None,
                    "meta_rows": None,
                }
            ],
        )
    with pytest.raises(SRMSecurityError, match="Erased flag"):
        _replay_wal_ops_zstd(
            re,
            [
                {
                    "op": WAL_OP_UPDATE,
                    "rid": 0,
                    "has_routing": True,
                    "val_text": "sneaky erased upd",
                    "key_text": "sneaky erased upd",
                    "vec_codec": codec,
                    "vec_payload": erased_blob,
                    "meta_row": None,
                }
            ],
        )

    # 3. Legacy auto-IVF uses ACTIVE doc count (n_entries=16, n_erased=1 -> n_act=15 must NOT raise!)
    st_leg = RecallStore(
        embedder=emb, key_dim=64, device="cpu", residual_quantization=False, ivf_nlist=4, ivf_nprobe=2
    )
    st_leg.add([f"Leg doc {i}" for i in range(15)])
    st_leg.delete(0)
    st_leg.add(["Leg doc 15 (n_entries=16, n_act=15)"])
    assert st_leg.n_records == 16 and st_leg.rabitq is not None and st_leg.rabitq.ivf is None
    st_leg.add(["Leg doc 16 (n_entries=17, n_act=16 -> builds IVF)"])
    assert st_leg.rabitq.ivf is not None

    # 4. Pre-WAL / pre-Zstd QR DoS blocked: _build_haar_rotation must NEVER be called on bad expected_tip_hash or bad ex3 zstd!
    qr_calls = 0

    def _forbid_qr(*a, **kw):
        nonlocal qr_calls
        qr_calls += 1
        raise AssertionError("_build_haar_rotation must NOT be called before WAL/Zstd validation!")

    monkeypatch.setattr(_st_mod, "_build_haar_rotation", _forbid_qr)
    monkeypatch.setattr(_rq_mod, "_build_haar_rotation", _forbid_qr)
    with pytest.raises(SRMSecurityError, match="tip hash"):
        RecallStore.load(p, embedder=emb, device="cpu", expected_tip_hash="0" * 64)
    assert qr_calls == 0

    # Also ConformalRaBitQ.from_tensors with corrupted packed_ex3_zstd must fail BEFORE QR!
    t_bad, m_bad = st.rabitq.export_tensors()
    t_bad["rabitq.packed_ex3_zstd"] = np.frombuffer(b"NOT_A_VALID_ZSTD_FRAME", dtype=np.uint8).copy()
    t_bad.pop("rabitq.packed_ex3", None)
    with pytest.raises(SRMSecurityError):
        ConformalRaBitQ.from_tensors(t_bad, m_bad, device="cpu")
    assert qr_calls == 0

    # Bool rejection in _validate_srm_v2_payload (L2)
    t_s, m_s = st._export_srm_v2()
    m_bool = dict(m_s, ivf_nlist=True)
    with pytest.raises(SRMSecurityError, match="ivf_nlist"):
        _validate_srm_v2_payload(t_s, m_bool)

    # Round-3 HIGH-1 regression: deep delimited Unix paths & CJK+paths (dl=1, >20 subparts) MUST round-trip cleanly!
    monkeypatch.undo()
    p_path = tmp_path / "r3_deep_path.srm"
    deep_unix = "/opt/apps/prod/region01/cluster02/namespace03/service04/module05/handler06/v1/api/auth/oauth2/token/refresh/policy/check/audit/log/export/metrics/summary"
    deep_cjk = "東京/" + "/".join(f"item{i}" for i in range(30))
    st_path = RecallStore(embedder=emb, key_dim=64, device="cpu", lexical_mode="bm25")
    st_path.add([deep_unix, deep_cjk])
    st_path.save(p_path)
    re_path = RecallStore.load(p_path, embedder=emb, device="cpu")
    assert re_path.n_records == 2
    assert any("metrics" in h.text for h in re_path.search("metrics summary", top_k=2))


def test_v12_win32_close_before_link_fresh_open_races_and_fallbacks(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify the Windows close-before-link atomic fresh open() path across ALL 4 races/fallbacks:
    1. 6-thread barrier race on brand-new path -> 1 clean winner, 5 BlockingIOError, 0 leftover .tmp files.
    2. os.link FileExistsError (external process published first) -> cleanly loads existing file.
    3. os.link OSError(EPERM) (FAT32/exFAT fallback) -> process lock still serializes 6-thread race cleanly.
    4. External mutation in gap between os.link and OS lock -> SHA-256 mismatch triggers clean reload!
    """
    import errno as _errno
    import threading as _th
    import simeron_recall.store as _st_mod

    monkeypatch.setattr(_st_mod, "_PREFER_CLOSE_BEFORE_LINK", True)
    emb = _make_tok_embedder(dim=64)

    # 1. 6-thread concurrent fresh open()
    p1 = tmp_path / "win_race_1.srm"
    bar1 = _th.Barrier(6)
    winners1: list[RecallStore] = []
    block1: list[Exception] = []
    other1: list[Exception] = []
    mu1 = _th.Lock()

    def _w1() -> None:
        bar1.wait(timeout=5.0)
        try:
            st = RecallStore.open(p1, embedder=emb, key_dim=64, device="cpu", secret_key=SEC_KEY)
            with mu1:
                winners1.append(st)
        except BlockingIOError as exc:
            with mu1:
                block1.append(exc)
        except Exception as exc:
            with mu1:
                other1.append(exc)

    ts1 = [_th.Thread(target=_w1) for _ in range(6)]
    for t in ts1:
        t.start()
    for t in ts1:
        t.join(timeout=15.0)
    try:
        assert not other1, f"Unexpected errors in close-before-link race: {other1}"
        assert len(winners1) == 1 and len(block1) == 5
        winners1[0].add(["Win race winner doc"])
        rec1 = winners1[0].commit(fsync=False)
    finally:
        for w in winners1:
            w.close()
    assert not list(tmp_path.glob("*.init.*.tmp"))
    re1 = RecallStore.load(p1, embedder=emb, device="cpu", secret_key=SEC_KEY, expected_tip_hash=rec1.tip_hash_hex)
    assert re1.n_records == 1

    # 2. External process wins os.link -> FileExistsError -> falls through to existing-file open
    p2 = tmp_path / "win_race_exists.srm"
    seed_st = RecallStore(embedder=emb, key_dim=64, device="cpu", secret_key=SEC_KEY)
    seed_st.add(["External pre-published doc"])
    seed_bytes = seed_st.save_bytes()
    real_link = os.link

    def _link_file_exists(src: str, dst: str) -> None:
        if pathlib.Path(dst) == p2:
            p2.write_bytes(seed_bytes)
            raise FileExistsError("simulated concurrent publisher")
        real_link(src, dst)

    monkeypatch.setattr(os, "link", _link_file_exists)
    with RecallStore.open(p2, embedder=emb, key_dim=64, device="cpu", secret_key=SEC_KEY) as st2:
        assert st2.n_records == 1
        assert "External pre-published doc" in st2.search("External pre-published", top_k=1)[0].text
    assert not list(tmp_path.glob("*.init.*.tmp"))

    # 3. Non-hardlink filesystem fallback (OSError EPERM) -> 6-thread barrier still yields 1 winner + 5 BlockingIOError
    p3 = tmp_path / "win_fat32_fallback.srm"

    def _link_eperm(src: str, dst: str) -> None:
        if pathlib.Path(dst) == p3:
            raise PermissionError(_errno.EPERM, "hardlinks unsupported on FAT32")
        real_link(src, dst)

    monkeypatch.setattr(os, "link", _link_eperm)
    bar3 = _th.Barrier(6)
    winners3: list[RecallStore] = []
    block3: list[Exception] = []
    other3: list[Exception] = []
    mu3 = _th.Lock()

    def _w3() -> None:
        bar3.wait(timeout=5.0)
        try:
            st = RecallStore.open(p3, embedder=emb, key_dim=64, device="cpu", secret_key=SEC_KEY)
            with mu3:
                winners3.append(st)
        except BlockingIOError as exc:
            with mu3:
                block3.append(exc)
        except Exception as exc:
            with mu3:
                other3.append(exc)

    ts3 = [_th.Thread(target=_w3) for _ in range(6)]
    for t in ts3:
        t.start()
    for t in ts3:
        t.join(timeout=15.0)
    try:
        assert not other3, f"Unexpected errors in FAT32 fallback race: {other3}"
        assert len(winners3) == 1 and len(block3) == 5
        winners3[0].add(["FAT32 doc"])
        rec3 = winners3[0].commit(fsync=False)
    finally:
        for w in winners3:
            w.close()
    assert not list(tmp_path.glob("*.init.*.tmp"))
    re3 = RecallStore.load(p3, embedder=emb, device="cpu", secret_key=SEC_KEY, expected_tip_hash=rec3.tip_hash_hex)
    assert re3.n_records == 1

    # 4. External mutation in gap between os.link and reacquire_os_lock -> SHA-256 mismatch forces clean reload
    p4 = tmp_path / "win_gap_mutation.srm"
    monkeypatch.setattr(os, "link", real_link)
    real_reacq = _st_mod.reacquire_os_lock
    mutated_once = False

    def _reacq_after_external_commit(fd_arg: int, path_arg: pathlib.Path) -> None:
        nonlocal mutated_once
        if path_arg == p4 and not mutated_once:
            mutated_once = True
            # Simulate an external OS process overwriting p4 with a committed doc before we lock
            ext = RecallStore(embedder=emb, key_dim=64, device="cpu", secret_key=SEC_KEY)
            ext.add(["Committed by external process in gap"])
            data = ext.save_bytes()
            os.ftruncate(fd_arg, 0)
            os.lseek(fd_arg, 0, os.SEEK_SET)
            os.write(fd_arg, data)
            os.fsync(fd_arg)
        real_reacq(fd_arg, path_arg)

    monkeypatch.setattr(_st_mod, "reacquire_os_lock", _reacq_after_external_commit)
    with RecallStore.open(p4, embedder=emb, key_dim=64, device="cpu", secret_key=SEC_KEY) as st4:
        assert mutated_once is True
        assert st4.n_records == 1
        assert "external process in gap" in st4.search("external process gap", top_k=1)[0].text
        st4.add(["Second doc after reload"])
        rec4 = st4.commit(fsync=False)
    re4 = RecallStore.load(p4, embedder=emb, device="cpu", secret_key=SEC_KEY, expected_tip_hash=rec4.tip_hash_hex)
    assert re4.n_records == 2

