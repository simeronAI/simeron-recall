"""Comprehensive unit, regression, security, and multi-device verification tests for simeron-recall v1.0.0.

Covers:
  - Round-1 audit fixes (B1-B8, S1-S3, P1-P5) and Option 2 features across CPU, MPS, and CUDA+Triton
  - Round-2 hostile audit fixes (single-record conformal gate, all 3 update() paths, 100% atomic add/update/metadata,
    empty checkpoint save/load/add, emptied-shard zeroing, keyed .srm seed omission + MAC check, scrypt DoS bounds,
    malformed/OOB/NaN .srm rejection, embed_fingerprint guard, listwise M>26 cap, calibrate_conformal erased skipping,
    ask_batch doc+Two-Tier Tier-2, max_steps=0, SNR floor, S>255 shards, v1_legacy migration, Triton small_idxs,
    real hf_space/app.py Gradio callbacks, real benchmark_industry_rags.py & quickstart_*.py stub E2E execution!)
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import pathlib
import struct
import sys
import types

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from simeron_recall import (
    ColumnarMetadataStore,
    ConformalRaBitQ,
    EncryptedZstdVault,
    Packed1BitBank,
    RecallMemory,
    SRMSecurityError,
    ZeroPlaintextLexBloom,
)
from simeron_recall.kernels import (
    HAS_TRITON,
    lexbloom_scan_k4,
    pack_sign_to_int32,
    packed1bit_routed_matmul,
    rabitq4_asymmetric_scan,
    unpack_int32_to_sign,
)
from simeron_recall.lexbloom import extract_lex_tokens
from simeron_recall.math_ops import (
    RandomizedHadamardTransform,
    apply_content_rope,
    fwht_last_dim,
)
from simeron_recall.memory import _collect_yes_no_ids, _get_eos_ids, _get_pipe_sep_token_id
from simeron_recall.metadata import _MISSING_I64
from simeron_recall.serialization import _ENC_HDR_FMT, _ENC_MAGIC, load_srm_v2, save_srm_v2

RELEASE_ROOT = pathlib.Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Reusable lightweight toy model / tokenizer / embedder fixtures
# ---------------------------------------------------------------------------
class _SimpleOut:
    def __init__(self, logits: torch.Tensor):
        self.logits = logits


class _ToyTok:
    eos_token_id = 0
    pad_token_id = 0
    unk_token_id = 99
    chat_template = None

    def __init__(self, reject_system: bool = False, sp_space_prefix: bool = False):
        self._reject_system = reject_system
        self._sp_space_prefix = sp_space_prefix
        self._w2i = {"<eos>": 0, "Yes": 1, "No": 2, "|": 3, "▁": 4, "A": 5, "B": 6, "C": 7, "D": 8, "<unk>": 99}
        self._i2w = {v: k for k, v in self._w2i.items()}
        if reject_system:
            self.chat_template = "custom_no_system"

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **kwargs):
        if self._reject_system and any(m["role"] == "system" for m in msgs):
            raise ValueError("System role not supported by template!")
        return "\n".join(f"{m['role']}: {m['content']}" for m in msgs) + "\nassistant:"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids = []
        if self._sp_space_prefix and text.startswith(" "):
            ids.append(4)  # SentencePiece space token ▁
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
            w = self._i2w.get(ii, "")
            if w == "▁":
                continue
            out.append(w)
        return " ".join(out)

    def convert_tokens_to_ids(self, sp: str) -> int:
        return self.unk_token_id if sp not in self._w2i else self._w2i[sp]

    def __call__(self, text: str, return_tensors: str = "pt"):
        ids = self.encode(text) or [1]
        t = torch.tensor([ids], dtype=torch.long)

        class _Enc(dict):
            def to(self, dev):
                return _Enc({k: v.to(dev) for k, v in self.items()})

        return _Enc({"input_ids": t, "attention_mask": torch.ones_like(t)})


class _ToyLLM(torch.nn.Module):
    def __init__(
        self,
        vocab: int = 512,
        d: int = 64,
        boost_tok_id: int | None = None,
        dtype: torch.dtype = torch.float32,
        fail_logits_to_keep_runtime: bool = False,
        seed: int = 0,
    ):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.emb = torch.nn.Embedding(vocab, d)
        with torch.no_grad():
            self.emb.weight.copy_(torch.randn((vocab, d), generator=g))
        self.emb = self.emb.to(dtype)
        self.boost_tok_id = boost_tok_id
        self.vocab = vocab
        self.fail_logits_to_keep_runtime = fail_logits_to_keep_runtime
        self.last_logits_to_keep = None
        self.last_input_dtype = None
        self.rope_deltas = torch.zeros(1)

    def get_input_embeddings(self):
        return self.emb

    def forward(self, inputs_embeds=None, attention_mask=None, use_cache=False, logits_to_keep=None, **kwargs):
        if logits_to_keep is not None and self.fail_logits_to_keep_runtime:
            raise RuntimeError("Simulated backend rejecting 1D logits_to_keep")
        self.last_logits_to_keep = logits_to_keep
        self.last_input_dtype = inputs_embeds.dtype
        B, L, _ = inputs_embeds.shape
        dev = inputs_embeds.device
        full_logits = torch.zeros((B, L, self.vocab), dtype=torch.float32, device=dev)
        if self.boost_tok_id is not None:
            target_vec = F.normalize(self.emb.weight[self.boost_tok_id].detach().float(), dim=-1)
            for bi in range(B):
                valid_len = int(attention_mask[bi].sum().item())
                cos_max = float((F.normalize(inputs_embeds[bi, :valid_len].float(), dim=-1) @ target_vec).max().item())
                full_logits[bi, valid_len - 1, 1] = 8.0 if cos_max > 0.9 else -5.0  # Yes
                full_logits[bi, valid_len - 1, 2] = -5.0 if cos_max > 0.9 else 8.0  # No
                full_logits[bi, valid_len - 1, 7] = 9.0  # Letter C for listwise test
        if logits_to_keep is None:
            return _SimpleOut(full_logits)
        if isinstance(logits_to_keep, int):
            return _SimpleOut(full_logits[:, -logits_to_keep:, :])
        return _SimpleOut(full_logits[:, logits_to_keep, :])

    def generate(self, input_ids=None, inputs_embeds=None, attention_mask=None, max_new_tokens=8, **kwargs):
        dev = inputs_embeds.device if inputs_embeds is not None else input_ids.device
        if inputs_embeds is not None:
            self.last_input_dtype = inputs_embeds.dtype
            return torch.tensor([[1, 0]], dtype=torch.long, device=dev)
        return torch.cat([input_ids, torch.tensor([[2, 0]], dtype=torch.long, device=dev)], dim=1)


def _det_embedder(dim: int = 64):
    def _fn(texts: list[str]) -> torch.Tensor:
        out = []
        for t in texts:
            seed = int.from_bytes(hashlib.blake2b(t.encode("utf-8"), digest_size=4).digest(), "little") % (2**31 - 1)
            g = torch.Generator().manual_seed(seed)
            out.append(F.normalize(torch.randn(dim, generator=g), dim=-1))
        return torch.stack(out, dim=0)

    _fn.model_id = "toy/det-embedder"  # type: ignore[attr-defined]
    _fn.dim = dim  # type: ignore[attr-defined]
    return _fn


# ---------------------------------------------------------------------------
# 1. Core Math, RoPE, and Packed 1-Bit Kernel Parity
# ---------------------------------------------------------------------------
def test_fwht_rht_and_fp32_rope_isometry():
    torch.manual_seed(0)
    x = torch.randn(8, 256)
    assert torch.allclose(fwht_last_dim(fwht_last_dim(x)), x, atol=1e-5)
    for d in (256, 384):
        rht = RandomizedHadamardTransform(d=d, seed=1337)
        v = torch.randn(4, d)
        hv = rht(v)
        assert torch.allclose(hv.norm(dim=-1), v.norm(dim=-1), atol=1e-4)
        assert torch.allclose(rht.transpose(hv), v, atol=1e-4)

    # B8: Large phase angle FP32 trig precision preserved even when x is bf16/fp16
    x16 = torch.randn(4, 64, dtype=torch.bfloat16)
    theta_big = torch.full((4, 32), 100.0, dtype=torch.float32)
    xr = apply_content_rope(x16, theta_big)
    x_back = apply_content_rope(xr, -theta_big)
    assert torch.allclose(x_back.float(), x16.float(), atol=5e-2)

    # Chunked build_zca_rff_prototypes (T4 15 GB OOM fix) matches full-matrix reference!
    from simeron_recall.math_ops import build_zca_rff_prototypes

    emb_w = torch.randn(300, 32)
    p_full = build_zca_rff_prototypes(emb_w, d_val=64, chunk_rows=1024)
    p_chunk = build_zca_rff_prototypes(emb_w, d_val=64, chunk_rows=37)
    assert torch.allclose(p_full, p_chunk, atol=1e-5)


def test_packed_1bit_matmul_parity_guards_and_empty_batch():
    torch.manual_seed(2)
    S, d_in, d_val = 4, 256, 192
    W_fp = [torch.randn(d_val, d_in) for _ in range(S)]
    W_packed = torch.zeros((S, d_in // 32, d_val), dtype=torch.int32)
    alphas = torch.zeros(S, dtype=torch.float32)
    for si in range(S):
        W_packed[si], alphas[si] = pack_sign_to_int32(W_fp[si])
        assert torch.equal(unpack_int32_to_sign(W_packed[si]), torch.where(W_fp[si].T >= 0.0, 1.0, -1.0))

    # G1: All-zero weight matrix packs cleanly to zeros with alpha=0.0 (never +1 sign noise!)
    wp_zero, a_zero = pack_sign_to_int32(torch.zeros(d_val, d_in))
    assert int((wp_zero != 0).sum().item()) == 0 and a_zero == 0.0

    # B8: M==0 empty batch must NOT crash
    Y_empty = packed1bit_routed_matmul(
        torch.empty((0, d_in)), W_packed, alphas, torch.empty((0,), dtype=torch.int32)
    )
    assert Y_empty.shape == (0, d_val)

    # Regular + batched M=72 + float64 input guard
    X = F.normalize(torch.randn(72, d_in), dim=-1)
    sids = torch.tensor([i % S for i in range(72)], dtype=torch.int32)
    Y = packed1bit_routed_matmul(X, W_packed, alphas, sids)
    Y64 = packed1bit_routed_matmul(X.double(), W_packed, alphas, sids)
    assert Y64.dtype == torch.float64 and torch.allclose(Y64.float(), Y, atol=1e-4)
    for m in range(72):
        sid = int(sids[m].item())
        ref = X[m] @ (torch.where(W_fp[sid].T >= 0.0, 1.0, -1.0) * alphas[sid])
        assert torch.allclose(Y[m], ref, atol=1e-4)

    # OOB shard IDs and mismatched active_mask shapes fail loudly!
    with pytest.raises(IndexError, match="out of bounds"):
        packed1bit_routed_matmul(X[:2], W_packed, alphas, torch.tensor([0, 99], dtype=torch.int32))
    with pytest.raises(ValueError, match="active_mask"):
        rabitq4_asymmetric_scan(
            torch.randn(1, 64),
            torch.zeros((10, 32), dtype=torch.uint8),
            torch.ones(10, dtype=torch.float16),
            1.0,
            active_mask=torch.ones(5, dtype=torch.bool),
        )
    with pytest.raises(ValueError, match="active_mask"):
        lexbloom_scan_k4(
            torch.zeros((10, 4), dtype=torch.int64),
            torch.zeros((1, 4), dtype=torch.int32),
            torch.ones(1, dtype=torch.float32),
            1.0,
            active_mask=torch.ones(5, dtype=torch.bool),
        )


# ---------------------------------------------------------------------------
# 2. Audit Bug Fixes B1 - B8
# ---------------------------------------------------------------------------
def test_b1_add_after_load_and_editable_false_never_wipes_existing_shards(tmp_path: pathlib.Path):
    tok = _ToyTok()
    model = _ToyLLM(vocab=512, d=64)
    emb = _det_embedder(64)

    mem = RecallMemory(
        model=model, tokenizer=tok, embedder=emb, key_dim=64,
        mode="documents", backend="1bit", n_shards=2, d_in=512, d_val=384, max_slots=32, device="cpu", editable=True, auto_grow=True,
    )
    orig_docs = [f"Original clause {i} code LAW-{1000+i}/2024 value {i*100} EUR" for i in range(6)]
    mem.add(orig_docs)
    srm_path = tmp_path / "b1_test.srm"
    mem.save(srm_path)

    loaded = RecallMemory.load(srm_path, model=model, tokenizer=tok, embedder=emb, device="cpu")
    w_before = loaded.bank.W_packed.clone()
    assert loaded.bank.S == 2
    assert loaded.bank.shard_sealed == [True, True]

    new_ids = loaded.add(["Brand new 2026 doc code LAW-9999/2026 value 77777 EUR"])
    assert new_ids == [6]
    assert loaded.bank.S == 3
    assert torch.equal(loaded.bank.W_packed[:2], w_before)

    u0 = loaded._bank_anchors(np.array([0, 6], dtype=np.int64))
    decs = loaded.bank.decode_token_ids(u0, torch.tensor([0, 6]), loaded.E_proto, eos_id=0)
    assert "LAW-1000/2024" in tok.decode(decs[0])
    assert "LAW-9999/2026" in tok.decode(decs[1])

    loaded.update(6, "Updated 2026 doc code LAW-9999/2026 value 88888 EUR")
    with pytest.raises(RuntimeError, match="sealed"):
        loaded.update(0, "Should fail on sealed shard")

    mem_ro = RecallMemory(
        model=model, tokenizer=tok, embedder=emb, key_dim=64,
        mode="documents", backend="1bit", n_shards=1, d_in=512, d_val=384, max_slots=32, device="cpu", editable=False, auto_grow=False,
    )
    mem_ro.add(["Doc A"])
    with pytest.raises(RuntimeError, match="sealed"):
        mem_ro.add(["Doc B"])


def test_b2_small_n_facts_no_abtt_collapse():
    tok = _ToyTok()
    model = _ToyLLM(vocab=512, d=64)
    emb = _det_embedder(64)

    for n_facts in (1, 3, 7):
        mem = RecallMemory(
            model=model, tokenizer=tok, embedder=emb, key_dim=64,
            mode="facts", n_shards=1, d_in=512, d_val=384, max_slots=16, device="cpu",
        )
        facts = [(f"Question number {i}?", f"Answer{i}") for i in range(n_facts)]
        mem.add(facts)
        r_hit = mem.ask("Question number 0?")
        assert r_hit.used_memory is True
        assert r_hit.answer == "Answer0"

        q_rand = emb(["Completely unrelated random query xyz"])
        sims, _ = mem.rabitq.search_asymmetric(q_rand, topk=1)  # type: ignore[union-attr]
        assert -2.0 < float(sims[0, 0]) < 2.0
        r_miss = mem.ask("Completely unrelated random query xyz")
        assert r_miss.used_memory is False


def test_b3_facts_mode_with_orthogonal_keys_decodes_exact():
    tok = _ToyTok()
    model = _ToyLLM(vocab=512, d=64)
    emb = _det_embedder(64)
    for tt in (False, True):
        mem = RecallMemory(
            model=model, tokenizer=tok, embedder=emb, key_dim=64,
            mode="facts", two_tier=tt, use_orthogonal_keys=True,
            n_shards=2, d_in=512, d_val=384, max_slots=24, device="cpu",
        )
        facts = [(f"Ortho fact query {i}?", f"OrthoAns{i}") for i in range(12)]
        mem.add(facts)
        resp = mem.ask("Ortho fact query 7?")
        assert resp.used_memory is True
        assert resp.answer == "OrthoAns7"


def test_b4_s3_complete_gdpr_delete_zero_old_text_and_no_starvation():
    tok = _ToyTok()
    model = _ToyLLM(vocab=512, d=64)
    emb = _det_embedder(64)

    for kb in (1, 2, 4):
        mem = RecallMemory(
            model=model, tokenizer=tok, embedder=emb, key_dim=64,
            mode="documents", backend="1bit", key_bits=kb, n_shards=2, d_in=512, d_val=384, max_slots=32, device="cpu", editable=True,
        )
        docs = [f"Tax statute {i} under CODE-{5000+i}/2024 sets threshold {1000+i} EUR" for i in range(20)]
        mem.add(docs)

        with pytest.raises(IndexError):
            mem.update(-1, "bad")
        with pytest.raises(IndexError):
            mem.delete(999)

        mem.update(3, "Amended statute 3 under CODE-5003/2026 sets threshold 99999 EUR")
        u3 = mem._bank_anchors(np.array([3], dtype=np.int64))
        dec3 = tok.decode(mem.bank.decode_token_ids(u3, torch.tensor([3]), mem.E_proto, eos_id=0)[0])
        assert "99999" in dec3 and "CODE-5003/2026" in dec3

        mem.delete(5)
        assert 5 in mem.tombstones
        assert bool(mem.rabitq.erased_mask[5]) is True  # type: ignore[union-attr]
        if kb == 4:
            assert int(mem.rabitq.packed_4bit[5].sum()) == 0  # type: ignore[index]
            assert float(mem.rabitq.alpha_f16[5]) == 0.0  # type: ignore[index]
        else:
            assert int(mem.rabitq.packed_sign[5].sum()) == 0  # type: ignore[index]
        assert int(mem.lexbloom.packed_np[5].sum()) == 0  # type: ignore[union-attr]

        w_after_del = mem.bank.W_packed.clone()
        mem.delete(5)
        assert torch.equal(mem.bank.W_packed, w_after_del)

        for del_i in range(6, 18):
            mem.delete(del_i)
        _, ret_ids = mem.retrieve_documents("CODE-5019/2024 threshold", top_k=3)
        assert 19 in ret_ids[0].tolist()
        assert all(i not in mem.tombstones for i in ret_ids[0].tolist())

    lex = ZeroPlaintextLexBloom(n_bits=256, device="cpu")
    lex.add_batch([f"doc {i} token_{i}" for i in range(4200)])
    assert lex._sample_stride >= 1
    lex.erase_row(0)
    assert int(lex.sample_t[0].sum().item()) == 0  # type: ignore[index]
    assert len(lex._tok_cache) == 0


def test_b7_mistral_gemma_sentencepiece_compatibility():
    tok_sp = _ToyTok(reject_system=True, sp_space_prefix=True)
    model = _ToyLLM(vocab=512, d=64, boost_tok_id=tok_sp.encode("TARGET")[0])
    emb = _det_embedder(64)

    eos_set = _get_eos_ids(tok_sp)
    assert 0 in eos_set and 99 not in eos_set
    assert _get_pipe_sep_token_id(tok_sp) == 3

    yes_ids, no_ids = _collect_yes_no_ids(tok_sp)
    assert 1 in yes_ids and 2 in no_ids and not (set(yes_ids) & set(no_ids))

    mem = RecallMemory(
        model=model, tokenizer=tok_sp, embedder=emb, key_dim=64,
        mode="documents", n_shards=1, d_in=512, d_val=384, max_slots=32, device="cpu",
    )
    formatted = mem._format_chat("System instructions", "User query")
    assert "System instructions" in formatted and "User query" in formatted

    mem.add(["Doc A", "Doc B", "Doc C TARGET", "Doc D"])
    _, pre_ids = mem.retrieve_documents("Find TARGET", top_k=4)
    r_pw = mem.ask("Find TARGET", top_k=2, self_rerank=True, rerank_candidates=4, rerank_mode="pointwise")
    assert r_pw.used_memory is True and 2 == r_pw.retrieved_ids[0]
    assert model.last_logits_to_keep is not None

    r_lw = mem.ask("Find TARGET", top_k=2, self_rerank=True, rerank_candidates=4, rerank_mode="listwise")
    assert r_lw.used_memory is True and int(pre_ids[0, 2]) == r_lw.retrieved_ids[0]


def test_b8_cjk_greek_eu_codes_underscores_and_empty_query_lexbloom():
    toks_gr = extract_lex_tokens("Σύμφωνα με τον ν.5144/2024, 1ος κλάδος, ERR_404, GDPR 2016/679 και την ΚΥΑ 1234/2025")
    assert "5144/2024" in toks_gr
    assert "κυα.1234/2025" in toks_gr
    assert "ord1" in toks_gr
    assert "err_404" in toks_gr
    assert "2016/679" in toks_gr

    # Mixed CJK + ASCII sub-token splitting
    toks_mix = extract_lex_tokens("关于2026年VAT24%增值税起征点")
    assert "vat24" in toks_mix and "增值" in toks_mix

    docs = [
        "关于2026年增值税起征点调整的最新税务公告",
        "企业所得税季度预缴申报操作指南说明",
        "跨境电子商务出口退税备案流程规定",
    ]
    lex = ZeroPlaintextLexBloom(n_bits=1024, device="cpu")
    lex.add_batch(docs)
    _, idxs = lex.search_batch(["增值税起征点"], topk=2)
    assert int(idxs[0, 0]) == 0

    s_emp, i_emp = lex.search_batch(["the and of"], topk=2)
    assert (i_emp == -1).all() and (s_emp == 0.0).all()


# ---------------------------------------------------------------------------
# 3. Round-2 Hostile Core Engine Regressions (C1-C5, G1, H1-H9, M1-M5)
# ---------------------------------------------------------------------------
def test_r2_c1_single_active_record_conformal_and_tier2():
    """C1: N=1 active record must NOT bypass tau_hi via s2=-1e9 gap, and Tier-2 must be reachable."""
    D = 64
    rq = ConformalRaBitQ(torch.zeros(D), torch.zeros(0, D), d_key=D, key_bits=1, device="cpu")
    k0 = F.normalize(torch.randn(1, D), dim=-1)
    rq.add_batch(k0)
    rq.tau_hi = 0.85
    rq.tau_lo = 0.50
    rq.delta_gap = 0.15

    # Construct query with ~0.65 cosine to k0 (between tau_lo and tau_hi)
    ortho = F.normalize(torch.randn(1, D), dim=-1)
    ortho = F.normalize(ortho - (ortho @ k0.T) * k0, dim=-1)
    q_mid = F.normalize(0.65 * k0 + np.sqrt(1.0 - 0.65**2) * ortho, dim=-1)

    # query_gated must reject (NOT bypass via gap = 0.65 - (-1e9)!)
    hit, _, s1, _ = rq.query_gated(q_mid)
    if float(s1[0]) < rq.tau_hi:
        assert bool(hit[0]) is False

    # query_two_tier must assign Tier 2 (NOT Tier 1!)
    tier1, tier2, _, _ = rq.query_two_tier(q_mid)
    if rq.tau_lo <= float(s1[0]) < rq.tau_hi:
        assert bool(tier1[0]) is False and bool(tier2[0]) is True


def test_r2_c2_all_update_modes_and_resurrection_guard():
    """C2: Update works cleanly in doc non-ortho mode, facts two_tier bare-string mode, and resurrection guard."""
    tok = _ToyTok()
    model = _ToyLLM(vocab=512, d=64)
    emb = _det_embedder(64)

    # 1. Documents + use_orthogonal_keys=False (re-keys bank & RaBitQ!)
    mem_doc = RecallMemory(
        model=model, tokenizer=tok, embedder=emb, key_dim=64,
        mode="documents", backend="1bit", use_orthogonal_keys=False, n_shards=1, d_in=512, d_val=384, max_slots=32, device="cpu",
    )
    mem_doc.add(["Clause alpha 2024 value 100 EUR", "Clause beta 2024 value 200 EUR"])
    mem_doc.update(0, "Clause alpha 2026 amended value 999 EUR")
    u0 = mem_doc._bank_anchors(np.array([0], dtype=np.int64))
    dec0 = tok.decode(mem_doc.bank.decode_token_ids(u0, torch.tensor([0]), mem_doc.E_proto, eos_id=0)[0])
    assert "999" in dec0 and "2026" in dec0 and "100" not in dec0

    # 2. Facts + two_tier=True bare-string answer update preserves `| question` AND original RaBitQ question key!
    mem_tt = RecallMemory(
        model=model, tokenizer=tok, embedder=emb, key_dim=64,
        mode="facts", backend="1bit", two_tier=True, n_shards=1, d_in=512, d_val=384, max_slots=32, device="cpu",
    )
    mem_tt.add([("What is project alpha code?", "OldCode"), ("What is project beta code?", "BetaCode")])
    rq_before = mem_tt.rabitq.packed_sign[0].copy()  # type: ignore[index]
    mem_tt.update(0, "NewCode2026")
    # RaBitQ semantic key must stay on the QUESTION, NOT overwritten with "NewCode2026"!
    assert np.array_equal(mem_tt.rabitq.packed_sign[0], rq_before)  # type: ignore[index]
    r_upd = mem_tt.ask("What is project alpha code?")
    assert r_upd.used_memory is True and r_upd.answer == "NewCode2026"
    # Verify decoded raw payload still retains the `|` separator and question tail!
    u_tt = mem_tt._bank_anchors(np.array([0], dtype=np.int64))
    raw_dec = tok.decode(mem_tt.bank.decode_token_ids(u_tt, torch.tensor([0]), mem_tt.E_proto, eos_id=0)[0])
    assert "|" in raw_dec and "NewCode2026" in raw_dec

    # 3. Updating a deleted fact without (q, a) raises ValueError; passing (q, a) resurrects cleanly!
    mem_tt.delete(0)
    with pytest.raises(ValueError, match="deleted"):
        mem_tt.update(0, "OnlyAnswer")
    mem_tt.update(0, ("What is project alpha code?", "ResurrectedCode"))
    assert 0 not in mem_tt.tombstones
    assert mem_tt.ask("What is project alpha code?").answer == "ResurrectedCode"


def test_r2_c3_atomic_add_update_and_metadata_validation():
    """C3/A1/H4/H9: Failed add() or update() never leaves partial mutations across any plane."""
    tok = _ToyTok()
    model = _ToyLLM(vocab=512, d=64)
    emb = _det_embedder(64)

    # 1. Facts mode rejects 2-char string (was previously unpacked into ("a", "b")!)
    mem_f = RecallMemory(
        model=model, tokenizer=tok, embedder=emb, key_dim=64,
        mode="facts", n_shards=1, d_in=512, d_val=384, max_slots=16, device="cpu",
    )
    with pytest.raises(TypeError):
        mem_f.add(["ab"])  # type: ignore[list-item]
    assert mem_f.n_records == 0

    # 2. Metadata sentinel / overflow / non-string key / >256 cols all fail atomically before writing!
    mem_d = RecallMemory(
        model=model, tokenizer=tok, embedder=emb, key_dim=64,
        mode="documents", n_shards=1, d_in=512, d_val=384, max_slots=16, device="cpu",
    )
    mem_d.add(["Valid doc 0"], metadata=[{"year": 2024}])
    assert mem_d.n_records == 1

    for bad_meta in (
        [{"year": _MISSING_I64}],
        [{"year": 2**80}],
        [{123: 1}],  # type: ignore[dict-item]
        [{f"c{i}": i for i in range(300)}],
    ):
        with pytest.raises((ValueError, TypeError)):
            mem_d.add(["Should not commit"], metadata=bad_meta)
        assert mem_d.n_records == 1
        assert mem_d.rabitq.n_entries == 1  # type: ignore[union-attr]
        assert mem_d.lexbloom.n_entries == 1  # type: ignore[union-attr]
        assert mem_d.metadata.n_entries == 1

    # 3. Valid numpy integer / bool & empty operator dict `where={"year": {}}`
    mem_d.add(["Valid doc 1"], metadata=[{"year": np.int64(2026), "flag": np.bool_(True)}])
    m_present = mem_d.metadata.eval_mask({"flag": {}})
    assert m_present.tolist() == [False, True]


def test_r2_c5_g1_empty_checkpoint_and_emptied_shard_zeroing(tmp_path: pathlib.Path):
    """C5 & G1: Empty checkpoint preserves key_bits/lexbloom_bits across save/load; emptied shard zeros W_packed."""
    tok = _ToyTok()
    model = _ToyLLM(vocab=512, d=64)
    emb = _det_embedder(64)

    empty_mem = RecallMemory(
        model=model, tokenizer=tok, embedder=emb, key_dim=64,
        mode="documents", backend="1bit", key_bits=4, lexbloom_bits=512, n_shards=1, d_in=512, d_val=384, max_slots=16, device="cpu",
    )
    p_empty = tmp_path / "empty.srm"
    empty_mem.save(p_empty)
    re_empty = RecallMemory.load(p_empty, model=model, tokenizer=tok, embedder=emb, device="cpu")
    assert re_empty.n_records == 0 and re_empty.key_bits == 4 and re_empty.lexbloom_bits == 512
    re_empty.add(["First doc after empty load"])
    assert re_empty.n_records == 1 and re_empty.rabitq.key_bits == 4  # type: ignore[union-attr]

    # G1: Deleting the ONLY doc in a shard sets W_packed==0 and alpha==0.0!
    re_empty.delete(0)
    assert re_empty.bank.shard_token_counts[0] == 0
    assert float(re_empty.bank.alphas[0].item()) == 0.0
    assert int((re_empty.bank.W_packed[0] != 0).sum().item()) == 0


def test_r2_h1_h2_h5_h6_m1_m2_edge_cases():
    """H1 (listwise M>26 cap), H2 (conformal skips erased), H5/H6 (ask_batch doc + RuntimeError fallback), M1/M2/S>255."""
    tok = _ToyTok()
    model = _ToyLLM(vocab=512, d=64, boost_tok_id=tok.encode("NEEDLE")[0], fail_logits_to_keep_runtime=True)
    emb = _det_embedder(64)

    mem = RecallMemory(
        model=model, tokenizer=tok, embedder=emb, key_dim=64,
        mode="documents", backend="1bit", n_shards=2, d_in=512, d_val=384, max_slots=24, device="cpu",
    )
    docs = [f"Passage number {i} standard text" for i in range(30)]
    docs[5] = "Passage number 5 contains NEEDLE token"
    mem.add(docs)

    # H1: listwise with rerank_candidates=30 (>26!) must cap at 26 cleanly AND survive logits_to_keep RuntimeError!
    r_lw = mem.ask("Find NEEDLE", top_k=3, self_rerank=True, rerank_candidates=30, rerank_mode="listwise")
    assert r_lw.used_memory is True and len(r_lw.retrieved_ids) == 3

    # H5: ask_batch in document mode works & returns real latencies
    br = mem.ask_batch(["Find NEEDLE", "Passage number 1"])
    assert len(br) == 2 and all(r.latency_ms >= 0.0 for r in br)

    # H2: calibrate_conformal skips erased rows even when 20/30 rows are deleted!
    for i in range(20):
        mem.delete(i)
    all_keys = emb(docs)
    cal = mem.rabitq.calibrate_conformal(all_keys)  # type: ignore[union-attr]
    assert np.isfinite(cal["tau_hi"]) and np.isfinite(cal["tau_lo"])

    # M1: decode_token_ids(max_steps=0) returns empty token lists cleanly
    u = mem._bank_anchors(np.array([25], dtype=np.int64))
    assert mem.bank.decode_token_ids(u, torch.tensor([25]), mem.E_proto, eos_id=0, max_steps=0) == [[]]

    # M2: read_accum_token_ids SNR floor stops on empty shard (never subtracts random noise!)
    bk_empty = Packed1BitBank(n_shards=1, d_in=256, d_val=192, max_slots=16, device="cpu", keep_accum="cpu")
    bk_empty.shard_ids_u8 = np.array([0], dtype=np.uint8)
    toks_noise = bk_empty.read_accum_token_ids(
        0,
        F.normalize(torch.randn(1, 256), dim=-1),
        F.normalize(torch.randn(64, 192), dim=-1),
        eos_id=0,
    )
    assert toks_noise == []

    # S > 255 shards widens shard_ids_u8 to uint16 cleanly!
    bk_wide = Packed1BitBank(n_shards=260, d_in=64, d_val=64, max_slots=8, device="cpu", keep_accum="none")
    assert bk_wide.shard_ids_u8.dtype == np.uint16


# ---------------------------------------------------------------------------
# 4. Security Fixes (Round 1 S1-S2 + Round 2 Keyed Seeds, Scrypt DoS, OOB/NaN, Fingerprint)
# ---------------------------------------------------------------------------
def test_s1_s2_and_r2_security_keyed_seeds_scrypt_dos_fingerprint_and_v1_legacy(tmp_path: pathlib.Path):
    tok = _ToyTok()
    model = _ToyLLM(vocab=512, d=64, seed=11)
    model_diff_weights = _ToyLLM(vocab=512, d=64, seed=99)  # Same shape, different weights!
    emb = _det_embedder(64)

    # Empty secret_key or empty passphrase rejected immediately!
    with pytest.raises(ValueError, match="secret_key"):
        RecallMemory(model=model, tokenizer=tok, embedder=emb, key_dim=64, secret_key="", device="cpu")

    long_key = "K" * 128 + "-unique-suffix-99"  # > 64 bytes: must NOT truncate!
    mem = RecallMemory(
        model=model, tokenizer=tok, embedder=emb, key_dim=64,
        mode="documents", backend="1bit", n_shards=2, d_in=512, d_val=384, max_slots=32,
        device="cpu", secret_key=long_key,
    )
    secret = "CONFIDENTIAL-AFM-998877665"
    mem.add(
        [f"Client record {secret} tax due 42000 EUR", "Ordinary public memo"],
        metadata=[{"tenant_id": 7}, {"tenant_id": 9}],
    )
    with pytest.raises(ValueError, match="passphrase"):
        mem.save(tmp_path / "bad_pw.srm", passphrase="")

    # 1. Keyed unencrypted v2 OMITS derived seeds from JSON header & requires secret_key on load!
    p_v2 = tmp_path / "keyed_v2.srm"
    mem.save(p_v2)
    raw_v2 = p_v2.read_bytes()
    assert not raw_v2.startswith(b"PK\x03\x04")
    assert secret.encode("utf-8") not in raw_v2
    fmt, _, hdr_meta = load_srm_v2(p_v2)
    assert fmt == "v2" and hdr_meta["keyed"] is True and "key_check" in hdr_meta
    assert "seed" not in hdr_meta["bank"]
    assert "ortho_key_seed" not in hdr_meta
    assert "seed" not in hdr_meta["rabitq"]
    assert "salt_hex" not in hdr_meta["lexbloom"]

    # Missing or wrong secret_key fails closed!
    with pytest.raises(SRMSecurityError, match="secret_key"):
        RecallMemory.load(p_v2, model=model, tokenizer=tok, embedder=emb, device="cpu")
    with pytest.raises(SRMSecurityError, match="Invalid secret_key"):
        RecallMemory.load(p_v2, model=model, tokenizer=tok, embedder=emb, device="cpu", secret_key="K" * 128 + "-WRONG")

    # Correct secret_key loads cleanly!
    m2 = RecallMemory.load(p_v2, model=model, tokenizer=tok, embedder=emb, device="cpu", secret_key=long_key)
    _, r_ids = m2.retrieve_documents(f"Client {secret}", top_k=1, where={"tenant_id": 7})
    assert int(r_ids[0, 0]) == 0

    # D1: Same (vocab, dim) but DIFFERENT embedding weights caught by embed_fingerprint!
    with pytest.raises(ValueError, match="embed_fingerprint"):
        RecallMemory.load(p_v2, model=model_diff_weights, tokenizer=tok, embedder=emb, device="cpu", secret_key=long_key)
    # Opt-out works cleanly
    RecallMemory.load(
        p_v2, model=model_diff_weights, tokenizer=tok, embedder=emb, device="cpu", secret_key=long_key, strict_model_check=False
    )

    # 2. Encrypted v2 (AES-256-GCM + scrypt) + save_bytes() round-trip!
    p_enc = tmp_path / "encrypted_v2.srm"
    mem.save(p_enc, passphrase="  correct-horse-leading-space  ")
    raw_enc = p_enc.read_bytes()
    assert raw_enc.startswith(_ENC_MAGIC) and b"srm_meta_json" not in raw_enc
    raw_mem_bytes = mem.save_bytes(passphrase="  correct-horse-leading-space  ")
    assert raw_mem_bytes.startswith(_ENC_MAGIC)

    with pytest.raises(SRMSecurityError):
        RecallMemory.load(p_enc, model=model, tokenizer=tok, embedder=emb, device="cpu")
    with pytest.raises(SRMSecurityError):
        RecallMemory.load(p_enc, model=model, tokenizer=tok, embedder=emb, device="cpu", passphrase="correct-horse-leading-space")

    tampered = tmp_path / "tampered.srm"
    bad_bytes = bytearray(raw_enc)
    bad_bytes[-1] ^= 0xFF
    tampered.write_bytes(bytes(bad_bytes))
    with pytest.raises(SRMSecurityError):
        RecallMemory.load(
            tampered, model=model, tokenizer=tok, embedder=emb, device="cpu", passphrase="  correct-horse-leading-space  ", secret_key=long_key
        )

    m_enc = RecallMemory.load(
        p_enc, model=model, tokenizer=tok, embedder=emb, device="cpu", passphrase="  correct-horse-leading-space  ", secret_key=long_key
    )
    assert int(m_enc.retrieve_documents(f"Client {secret}", top_k=1)[1][0, 0]) == 0

    # 3. Scrypt r/p/n DoS parameter bomb rejected BEFORE KDF runs!
    p_dos = tmp_path / "scrypt_dos.srm"
    dos_hdr = struct.pack(_ENC_HDR_FMT, _ENC_MAGIC, b"\x01" * 16, b"\x02" * 12, 2**15, 1024, 1)
    p_dos.write_bytes(dos_hdr + b"\x00" * 32)
    with pytest.raises(SRMSecurityError, match="scrypt"):
        load_srm_v2(p_dos, passphrase="any")

    # 4. Malformed / OOM DoS / OOB / NaN `.srm` v2 rejected BEFORE allocation!
    base_bad_meta = {
        "version": "0.9.0", "backend": "1bit", "mode": "documents", "n_records": 2, "vocab_size": 512, "embed_dim": 64,
        "bank": {"n_shards": 2, "d_in": 512, "d_val": 384, "key_dim": 64, "max_slots": 32, "seed": 1337},
    }
    p_nan = tmp_path / "malformed_nan.srm"
    save_srm_v2(
        p_nan,
        {
            "bank.W_packed": torch.zeros((2, 16, 384), dtype=torch.int32),
            "bank.alphas": torch.tensor([1.0, float("nan")], dtype=torch.float32),
            "bank.shard_ids": torch.tensor([0, 1], dtype=torch.uint8),
        },
        base_bad_meta,
    )
    with pytest.raises(SRMSecurityError, match="bank.alphas"):
        RecallMemory.load(p_nan, model=model, tokenizer=tok, embedder=emb, device="cpu", strict_model_check=False)

    p_oob = tmp_path / "malformed_oob.srm"
    save_srm_v2(
        p_oob,
        {
            "bank.W_packed": torch.zeros((2, 16, 384), dtype=torch.int32),
            "bank.alphas": torch.tensor([1.0, 1.0], dtype=torch.float32),
            "bank.shard_ids": torch.tensor([0, 99], dtype=torch.uint8),
        },
        base_bad_meta,
    )
    with pytest.raises(SRMSecurityError, match="out of range"):
        RecallMemory.load(p_oob, model=model, tokenizer=tok, embedder=emb, device="cpu", strict_model_check=False)

    # 5. Legacy pickle RCE rejected by default, AND trusted v1_legacy migration preserves erased_mask!
    p_pickle = tmp_path / "malicious_legacy.srm"
    torch.save({"evil": 1}, p_pickle)
    with pytest.raises(SRMSecurityError, match="legacy v1 pickle"):
        RecallMemory.load(p_pickle, model=model, tokenizer=tok, embedder=emb, device="cpu")

    # Build a synthetic valid v1_legacy pickle payload and verify migration works cleanly!
    mem_plain = RecallMemory(
        model=model, tokenizer=tok, embedder=emb, key_dim=64,
        mode="documents", backend="1bit", n_shards=1, d_in=512, d_val=384, max_slots=32, device="cpu",
    )
    mem_plain.add(["Legacy doc zero", "Legacy doc one"])
    mem_plain.delete(1)
    v1_path = tmp_path / "trusted_v1.srm"
    torch.save({
        "mode": "documents", "two_tier": False, "n_records": 2, "use_orthogonal_keys": True,
        "ortho_key_seed": mem_plain.ortho_key_seed, "tombstones": [1],
        "vocab_size": 512, "embed_dim": 64, "embedder_id": "toy/det-embedder",
        "bank": mem_plain.bank.export_compact_state(),
        "rabitq": mem_plain.rabitq.state_dict(),  # type: ignore[union-attr]
        "lexbloom": mem_plain.lexbloom.state_dict(),  # type: ignore[union-attr]
    }, v1_path)
    m_v1 = RecallMemory.load(
        v1_path, model=model, tokenizer=tok, embedder=emb, device="cpu", allow_unsafe_legacy_pickle=True
    )
    assert m_v1.n_records == 2 and 1 in m_v1.tombstones and bool(m_v1.rabitq.erased_mask[1]) is True  # type: ignore[union-attr]

    # 6. Model vocab mismatch guard
    wrong_model = _ToyLLM(vocab=256, d=64)
    with pytest.raises(ValueError, match="vocab_size"):
        RecallMemory.load(p_v2, model=wrong_model, tokenizer=tok, embedder=emb, device="cpu", secret_key=long_key)


# ---------------------------------------------------------------------------
# 5. Option 2 Features: Metadata Pre-Filtering, ask_batch, Block Decode Parity, FP16 Model
# ---------------------------------------------------------------------------
def test_option2_metadata_filtering_ask_batch_block_decode_and_fp16_model():
    tok = _ToyTok()
    model = _ToyLLM(vocab=512, d=64, dtype=torch.float16)
    emb = _det_embedder(64)

    mem_d = RecallMemory(
        model=model, tokenizer=tok, embedder=emb, key_dim=64,
        mode="documents", n_shards=2, d_in=512, d_val=384, max_slots=32, device="cpu",
    )
    mem_d.add(
        [
            "Under Law-5162/2024 threshold is 25000 EUR",
            "Under Law-5162/2024 threshold is 35000 EUR",
            "Under POL-1024/2018 surcharge is 450 EUR",
        ],
        metadata=[{"year": 2024, "tenant_id": 1}, {"year": 2026, "tenant_id": 1}, {"year": 2018, "tenant_id": 2}],
    )
    _, ids_2026 = mem_d.retrieve_documents("Law-5162/2024 threshold", top_k=2, where={"year": {">=": 2026}})
    assert ids_2026[0].tolist() == [1]
    _, ids_t2 = mem_d.retrieve_documents("Law-5162/2024 threshold", top_k=2, where={"tenant_id": 2})
    assert ids_t2[0].tolist() == [2]
    _, ids_none = mem_d.retrieve_documents("Law-5162/2024", top_k=2, where={"year": 1999})
    assert ids_none.shape == (1, 0)

    resp_fp16 = mem_d.ask("Law-5162/2024", top_k=1, where={"year": 2026})
    assert resp_fp16.used_memory is True and model.last_input_dtype == torch.float16

    mem_f = RecallMemory(
        model=_ToyLLM(vocab=512, d=64), tokenizer=tok, embedder=emb, key_dim=64,
        mode="facts", backend="1bit", two_tier=True, n_shards=2, d_in=512, d_val=384, max_slots=24, device="cpu",
    )
    facts = [(f"Batch query {i}?", f"BatchAns{i}") for i in range(16)]
    mem_f.add(facts, metadata=[{"year": 2020 + (i % 4)} for i in range(16)])

    idxs = np.arange(16, dtype=np.int64)
    u_all = mem_f._bank_anchors(idxs)
    d1 = mem_f.bank.decode_token_ids(u_all, torch.from_numpy(idxs), mem_f.E_proto, eos_id=0, block_sz=1)
    d16 = mem_f.bank.decode_token_ids(u_all, torch.from_numpy(idxs), mem_f.E_proto, eos_id=0, block_sz=16)
    assert d1 == d16

    batch_res = mem_f.ask_batch(["Batch query 2?", "Batch query 9?"])
    assert batch_res[0].answer == "BatchAns2" and batch_res[0].used_memory is True
    assert batch_res[1].answer == "BatchAns9" and batch_res[1].used_memory is True

    # Force a Tier-2 query inside ask_batch (by raising tau_hi temporarily) -> exercises Layer-0 fallback cleanly!
    old_hi = mem_f.rabitq.tau_hi  # type: ignore[union-attr]
    mem_f.rabitq.tau_hi = 1.5  # type: ignore[union-attr]
    mem_f.rabitq.tau_lo = 0.2  # type: ignore[union-attr]
    t2_res = mem_f.ask_batch(["Batch query 2?"])
    mem_f.rabitq.tau_hi = old_hi  # type: ignore[union-attr]
    assert t2_res[0].used_memory is True and len(t2_res[0].retrieved_ids) >= 1

    miss_res = mem_f.ask_batch(["Batch query 2?"], where={"year": 1999})
    assert miss_res[0].used_memory is False and miss_res[0].retrieved_ids == []


# ---------------------------------------------------------------------------
# 6. Multi-Device Tests (Apple Silicon MPS & NVIDIA CUDA + Triton)
# ---------------------------------------------------------------------------
def test_b5_apple_silicon_mps_full_lifecycle():
    if not torch.backends.mps.is_available():
        pytest.skip("MPS not available")
    tok = _ToyTok()
    model = _ToyLLM(vocab=512, d=64).to("mps")
    emb = _det_embedder(64)

    for kb in (1, 2, 4):
        mem = RecallMemory(
            model=model, tokenizer=tok, embedder=emb, key_dim=64,
            mode="documents", key_bits=kb, n_shards=2, d_in=512, d_val=384, max_slots=32, device="mps", editable=True,
        )
        mem.add([f"MPS clause {i} under LAW-{8000+i}/2026 rate {10+i}%" for i in range(12)], metadata=[{"year": 2026}] * 12)
        _, ids = mem.retrieve_documents("LAW-8005/2026 rate", top_k=2, where={"year": 2026})
        assert int(ids[0, 0]) == 5
        mem.update(5, "MPS amended clause 5 under LAW-8005/2026 rate 99%")
        mem.delete(6)
        assert 6 in mem.tombstones

    mem_f = RecallMemory(
        model=model, tokenizer=tok, embedder=emb, key_dim=64,
        mode="facts", n_shards=1, d_in=512, d_val=384, max_slots=16, device="mps",
    )
    mem_f.add([(f"MPS fact {i}?", f"MPSVal{i}") for i in range(12)])
    r = mem_f.ask("MPS fact 4?")
    assert r.used_memory is True and r.answer == "MPSVal4"


def test_cuda_triton_kernels_bf16_fp16_and_mixed_small_idxs_parity():
    """Verify CUDA + Triton TC matmul, routed matmul, mixed small_idxs remainder, and 4-bit RaBitQ on FP16 & BF16!"""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    torch.manual_seed(42)
    S, d_in, d_val = 4, 512, 384
    W_fp = [torch.randn(d_val, d_in, device="cuda") for _ in range(S)]
    W_packed = torch.zeros((S, d_in // 32, d_val), dtype=torch.int32, device="cuda")
    alphas = torch.zeros(S, dtype=torch.float32, device="cuda")
    for si in range(S):
        W_packed[si], alphas[si] = pack_sign_to_int32(W_fp[si])

    dtypes = [torch.float16]
    if torch.cuda.is_bf16_supported():
        dtypes.append(torch.bfloat16)

    for dt in dtypes:
        # 1. Pure routed (M=4), pure TC (M=96), AND mixed TC + `small_idxs` remainder (40 + 5 + 24 + 3)!
        test_cases = [
            torch.tensor([i % S for i in range(4)], dtype=torch.int32, device="cuda"),
            torch.tensor([i % S for i in range(96)], dtype=torch.int32, device="cuda"),
            torch.tensor([0] * 40 + [1] * 5 + [2] * 24 + [3] * 3, dtype=torch.int32, device="cuda"),
        ]
        for sids in test_cases:
            M = int(sids.numel())
            X = F.normalize(torch.randn(M, d_in, device="cuda"), dim=-1).to(dt)
            Y = packed1bit_routed_matmul(X, W_packed, alphas, sids)
            assert Y.dtype == dt
            for m in range(M):
                sid = int(sids[m].item())
                W_sgn = torch.where(W_fp[sid].T >= 0.0, 1.0, -1.0) * alphas[sid]
                ref = (X[m].float() @ W_sgn).to(dt)
                assert torch.allclose(Y[m].float(), ref.float(), atol=3e-2), f"Triton parity failed dt={dt} M={M}"

    # Verify fused 4-bit RaBitQ Triton kernel parity vs CPU reference + active_mask!
    N, D = 1024, 128
    keys = F.normalize(torch.randn(N, D), dim=-1)
    rq_cpu = ConformalRaBitQ(torch.zeros(D), torch.zeros(0, D), d_key=D, key_bits=4, device="cpu")
    rq_gpu = ConformalRaBitQ(torch.zeros(D), torch.zeros(0, D), d_key=D, key_bits=4, device="cuda")
    rq_cpu.add_batch(keys)
    rq_gpu.add_batch(keys)
    q = keys[:8]
    mask = np.ones(N, dtype=bool)
    mask[:3] = False
    s_c, i_c = rq_cpu.search_asymmetric(q, topk=5, active_mask=mask)
    s_g, i_g = rq_gpu.search_asymmetric(q, topk=5, active_mask=mask)
    assert np.allclose(s_c, s_g, atol=2e-3)
    assert np.array_equal(i_c[:, 0], i_g[:, 0])
    assert all(int(x) >= 3 for x in i_g.reshape(-1))


# ---------------------------------------------------------------------------
# 7. Real Runtime Execution of HF Space, Benchmark CLI, and Quickstarts!
# ---------------------------------------------------------------------------
def _load_module_from_path(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_r2_hf_space_real_runtime_callbacks(monkeypatch):
    """Actually imports hf_space/app.py, builds Gradio UI, and runs ALL 5 callbacks live with toy model!"""
    app_path = RELEASE_ROOT / "hf_space" / "app.py"
    if not app_path.exists():
        pytest.skip("hf_space/app.py not present (expected in unpacked sdist)")
    gr = pytest.importorskip("gradio")

    app = _load_module_from_path("simeron_hf_space_app_test", app_path)
    tok = _ToyTok()
    model = _ToyLLM(vocab=512, d=64)
    emb = _det_embedder(64)

    monkeypatch.setattr(app, "_get_shared_models", lambda emb_id, target_dev=None: (model, tok, emb, "cpu"))
    monkeypatch.setattr(app, "_get_cpu_embedder", lambda emb_id: emb)
    app._MODEL_CACHE["model"] = model
    app._MODEL_CACHE["device"] = "fake_gpu_sentinel"

    # 1. Build actual Gradio Blocks app (works cleanly on Gradio 5 & 6!)
    demo = app.build_demo()
    assert isinstance(demo, gr.Blocks)

    preset = app.PRESET_SANDBOX
    # Ensure zero proprietary Greek tax law in the public HF Space app
    assert all("greek" not in k.lower() for k in app.PRESETS)
    assert all("greek" not in txt.lower() and "aade" not in txt.lower() for _, txt, _ in app.STARTER_STATUTES)

    # 2. Ask with valid query + None query + invalid year (side-by-side comparison HTML!)
    ans, card_html = app.ask_memory("What is the launch code for Project Orion?", True, "pointwise", 2, 0, preset, [])
    assert "With Simeron Recall" in card_html and "Without Simeron Recall" in card_html and ("KB" in card_html or "MB" in card_html)
    ans_none, msg_none = app.ask_memory(None, False, "pointwise", None, None, preset, None)
    assert ans_none == "" and "Type a question" in msg_none

    # 3. Add custom doc + Update + Delete + MAX_OPS DoS bound
    msg_add, log1, _, cleared = app.add_custom_doc("My dog's name is Rocket.", 2026, preset, [])
    assert "Saved as #3" in msg_add and len(log1) == 1 and cleared == ""
    msg_am, log2, _ = app.amend_statute(0, "Project Orion launch code is now SILVER-902.", 2026, preset, log1)
    assert "Updated #0" in msg_am and len(log2) == 2
    msg_del, log3, ledger = app.erase_record(1, preset, log2)
    assert "Deleted #1" in msg_del and len(log3) == 3
    assert "Deleted" in ledger

    full_log = [{"op": "add", "text": f"doc {i}", "meta": None} for i in range(app.MAX_OPS)]
    msg_cap, _, _, _ = app.add_custom_doc("overflow doc", 2026, preset, full_log)
    assert "Session limit reached" in msg_cap

    # 4. Tab 3 in-memory .srm v2 audit on CPU (both bucket-encrypted AND whole-file SRM2ENC preserving passphrase whitespace!)
    rep_plain = app.inspect_srm_v2("AMBER-739", "", preset, log3)
    assert "Bucket-Encrypted (AES-256-GCM keyed)" in rep_plain and "0 plain-text matches" in rep_plain
    rep_enc = app.inspect_srm_v2("AMBER-739", "  pw-with-spaces  ", preset, log3)
    assert "Encrypted" in rep_enc and "0 plain-text matches" in rep_enc
    # Regression guard: Tab 3 MUST NEVER touch or relocate the shared GPU LLM!
    assert app._MODEL_CACHE["device"] == "fake_gpu_sentinel"

    # 5. Missing .srm raises gr.Error instead of silently falling back to Starter!
    monkeypatch.setattr(app, "DEFAULT_SRM_REPO", "")
    with pytest.raises(gr.Error):
        app._resolve_srm_path("nonexistent_checkpoint_xyz.srm")


def test_r2_benchmark_and_quickstarts_stub_e2e(monkeypatch, tmp_path: pathlib.Path):
    """Actually executes benchmark_industry_rags.py, quickstart_facts.py, and quickstart_legal_docs.py end-to-end!"""
    tok = _ToyTok()
    model = _ToyLLM(vocab=512, d=64)
    emb = _det_embedder(64)

    def _fake_from_pretrained(cls, model_id, mode="documents", n_shards=1, embedder=None, device=None, **kw):
        return RecallMemory(
            model=model,
            tokenizer=tok,
            embedder=emb,
            key_dim=64,
            mode=mode,
            n_shards=n_shards,
            d_in=512,
            d_val=384,
            max_slots=32,
            device="cpu",
            editable=True,
            auto_grow=True,
        )

    monkeypatch.setattr(RecallMemory, "from_pretrained", classmethod(_fake_from_pretrained))

    # 1. benchmark_industry_rags.py (with n_docs=6 and --self-rerank)
    bench_path = RELEASE_ROOT / "benchmarks" / "benchmark_industry_rags.py"
    if bench_path.exists():
        bench = _load_module_from_path("simeron_bench_test", bench_path)
        summary = bench.main(["--n-docs", "6", "--self-rerank", "--max-new-tokens", "8"])
        assert set(summary.keys()) == {"Simeron_Recall", "BM25", "Dense", "Hybrid_RRF"}
        with pytest.raises(ValueError):
            bench.build_synthetic_legal_benchmark(0)

    # 2. examples/quickstart_facts.py
    qf_path = RELEASE_ROOT / "examples" / "quickstart_facts.py"
    if qf_path.exists():
        qf = _load_module_from_path("simeron_qf_test", qf_path)
        qf.main(["--device", "cpu"])

    # 3. examples/quickstart_legal_docs.py (including AES-256-GCM save + reload!)
    ql_path = RELEASE_ROOT / "examples" / "quickstart_legal_docs.py"
    if ql_path.exists():
        ql = _load_module_from_path("simeron_ql_test", ql_path)
        out_srm = tmp_path / "qs_legal_enc.srm"
        ql.main(["--device", "cpu", "--out", str(out_srm)])
        assert out_srm.exists() and out_srm.read_bytes().startswith(_ENC_MAGIC)


# ---------------------------------------------------------------------------
# 8. Packaging, LICENSE, HF Space, Colab, and Shipped .srm v2 Integrity (P1-P4)
# ---------------------------------------------------------------------------
def test_p1_p4_packaging_license_hf_space_colab_and_shipped_srm_v2():
    lic = (RELEASE_ROOT / "LICENSE").read_text(encoding="utf-8")
    for sec in ("5. Submission of Contributions.", "6. Trademarks.", "8. Limitation of Liability.", "9. Accepting Warranty"):
        assert sec in lic

    pp = (RELEASE_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "setuptools>=77.0.0" in pp
    assert "platform_system == 'Linux'" in pp
    assert "safetensors" in pp and "cryptography" in pp
    assert "torchvision" not in pp

    app_path = RELEASE_ROOT / "hf_space" / "app.py"
    if app_path.exists():
        app_src = app_path.read_text(encoding="utf-8")
        assert "_STATE" not in app_src and "simeron_space_audit.srm" not in app_src
        assert app_src.index("import spaces") < app_src.index("import torch")
        assert "_MODEL_LOCK" in app_src and "save_bytes" in app_src
        ast.parse(app_src)
    space_readme = RELEASE_ROOT / "hf_space" / "README.md"
    if space_readme.exists():
        for ln in space_readme.read_text(encoding="utf-8").splitlines():
            if ln.startswith("short_description:"):
                sd = ln.split(":", 1)[1].strip()
                assert 1 <= len(sd) <= 60, f"HF Space short_description exceeds 60 chars: {len(sd)}"
                assert ":" not in sd, "Unquoted colon in YAML short_description"

    reqs_path = RELEASE_ROOT / "hf_space" / "requirements.txt"
    if reqs_path.exists():
        reqs = [ln.strip() for ln in reqs_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert any("simeron-recall" in r for r in reqs)
        assert not any(r.startswith(("spaces", "gradio", "torch>", "torch=", "torchvision")) for r in reqs)

    nb_path = RELEASE_ROOT / "examples" / "simeron_recall_colab.ipynb"
    if nb_path.exists():
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        code_src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
        assert "pip -q install \"simeron-recall" in code_src
        assert "-U torch" not in code_src

    art_dir = RELEASE_ROOT / "artifacts_ready"
    for fname in ("squad_1k_zstd.srm", "wiki_50k_zstd.srm", "squad_1k_qwen35_4b.srm", "wiki_50k_qwen35_4b.srm"):
        p = art_dir / fname
        if p.exists():
            fmt, tensors, meta = load_srm_v2(p, allow_unsafe_legacy_pickle=False)
            assert fmt == "v2"
            if fname.endswith("_zstd.srm"):
                assert meta["backend"] == "zstd"
                assert "vault.blob" in tensors
            else:
                assert meta["vocab_size"] == 248320 and meta["embed_dim"] == 2560
                assert "bank.W_packed" in tensors
                b_chk = Packed1BitBank.from_tensors(tensors, meta["bank"], device="cpu", keep_accum="none")
                assert all(b_chk.shard_sealed), f"Populated shards in {fname} must be sealed on load!"


# ---------------------------------------------------------------------------
# 9. v0.8.0 Lossless Model-Agnostic AES-256-GCM Zstd Vault Backend Tests
# ---------------------------------------------------------------------------
def test_zstd_vault_unit_aead_tamper_and_erasure():
    """Verify bucketed zstd + AES-256-GCM compression, AAD bucket-swap protection, and exact erasure."""
    with pytest.raises(ValueError, match="32 bytes"):
        EncryptedZstdVault(block_size=4, aead_key=b"too-short")

    key = hashlib.sha256(b"unit-test-vault-key").digest()
    vault = EncryptedZstdVault(block_size=4, zstd_level=6, aead_key=key)
    assert vault.encrypted is True and vault.codec == "zstd"

    # Incremental adds spanning partial tail buckets & multiple full buckets
    docs = [f"Policy record {i}: Directive 2024/14 article {i+10} threshold {i*500} EUR" for i in range(10)]
    vault.add_batch(docs[:3])
    vault.add_batch(docs[3:7])
    vault.add_batch(docs[7:])
    assert vault.n_records == 10 and len(vault.buckets) == 3
    assert vault.get_batch(list(range(10))) == docs

    # Zero plaintext anywhere in encrypted blobs
    for b in vault.buckets:
        assert b"2024/14" not in b and b"Directive" not in b

    # Update & exact erase (nonce + version refreshed, 0 residual bytes in decrypted bucket!)
    old_blob_1 = vault.buckets[1]
    vault.update(5, "Amended policy 5: Directive 2026/20 rate 18%")
    assert vault.get(5) == "Amended policy 5: Directive 2026/20 rate 18%"
    assert vault.buckets[1] != old_blob_1 and vault.versions[1] >= 2

    vault.erase(6)
    assert vault.get(6) is None
    assert vault.get(4) == docs[4] and vault.get(5) == "Amended policy 5: Directive 2026/20 rate 18%"
    assert vault.get(7) == docs[7]

    # Tamper detection: flipping 1 bit in ciphertext OR swapping two buckets fails AEAD AAD check!
    tensors, vmeta = vault.export_tensors()
    reloaded = EncryptedZstdVault.from_tensors(tensors, vmeta, aead_key=key)
    assert reloaded.get(5) == "Amended policy 5: Directive 2026/20 rate 18%"
    assert reloaded.get(6) is None

    # Bucket-swap attack rejected by AAD binding `(bucket_id, version)`!
    reloaded.buckets[0], reloaded.buckets[1] = reloaded.buckets[1], reloaded.buckets[0]
    with pytest.raises(SRMSecurityError, match="decryption failed"):
        reloaded.get(0)

    # Bit-flip attack rejected!
    reloaded2 = EncryptedZstdVault.from_tensors(tensors, vmeta, aead_key=key)
    bad_b = bytearray(reloaded2.buckets[0])
    bad_b[-1] ^= 0x01
    reloaded2.buckets[0] = bytes(bad_b)
    with pytest.raises(SRMSecurityError, match="decryption failed"):
        reloaded2.get(0)

    # Wrong key rejected on load!
    wrong_key = hashlib.sha256(b"wrong-vault-key").digest()
    with pytest.raises(SRMSecurityError, match="decryption failed"):
        EncryptedZstdVault.from_tensors(tensors, vmeta, aead_key=wrong_key)


def test_zstd_backend_full_lifecycle_model_agnostic_and_security(tmp_path: pathlib.Path):
    """End-to-end tests for default `backend='zstd'`:
    model-agnostic cross-LLM loading, post-load mutability with 0 RAM, AES-256-GCM secrecy,
    documents + facts + two_tier + self_rerank + ask_batch + malformed vault rejection.
    """
    tok = _ToyTok()
    model_a = _ToyLLM(vocab=512, d=64, boost_tok_id=tok.encode("TARGET")[0], seed=1)
    model_b = _ToyLLM(vocab=1024, d=128, boost_tok_id=tok.encode("TARGET")[0], seed=99)  # Completely different LLM!
    emb = _det_embedder(64)

    # 1. Default backend is zstd, skips E_proto, and supports keyed AES-256-GCM at rest!
    secret_code = "SECRET-VAULT-ID-776655443"
    mem = RecallMemory(
        model=model_a, tokenizer=tok, embedder=emb, key_dim=64,
        mode="documents", device="cpu", secret_key="tenant-zstd-master-key-2026",
    )
    assert mem.backend == "zstd" and mem.bank is None and mem.E_proto is None and mem.vault is not None
    docs = [
        f"Record zero {secret_code} reserve rate 22 percent",
        "Record one standard memo without target",
        "Record two contains TARGET policy DIR-2024/14",
        "Record three unrelated note",
    ]
    mem.add(docs, metadata=[{"year": 2024}, {"year": 2024}, {"year": 2026}, {"year": 2025}])
    assert mem.memory_footprint_mb() > 0.0

    p_zstd = tmp_path / "keyed_zstd.srm"
    mem.save(p_zstd)
    raw = p_zstd.read_bytes()
    assert secret_code.encode("utf-8") not in raw and b"DIR-2024/14" not in raw

    # Missing or wrong secret_key rejected immediately
    with pytest.raises(SRMSecurityError, match="secret_key"):
        RecallMemory.load(p_zstd, model=model_b, tokenizer=tok, embedder=emb, device="cpu")
    with pytest.raises(SRMSecurityError, match="Invalid secret_key"):
        RecallMemory.load(p_zstd, model=model_b, tokenizer=tok, embedder=emb, device="cpu", secret_key="wrong")

    # 2. MODEL-AGNOSTIC LOAD: pack on model_a (V=512, D=64) -> load onto model_b (V=1024, D=128) with strict_model_check=True!
    loaded_b = RecallMemory.load(
        p_zstd, model=model_b, tokenizer=tok, embedder=emb, device="cpu",
        secret_key="tenant-zstd-master-key-2026", strict_model_check=True,
    )
    assert loaded_b.backend == "zstd" and loaded_b.n_records == 4
    assert loaded_b.vault is not None and loaded_b.vault.get(0) == docs[0]

    # Wrong embedder STILL fails closed under strict_model_check=True
    def _other_emb(txts: list[str]) -> torch.Tensor:
        return emb(txts)
    _other_emb.model_id = "other/embedder-v2"  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="embedder"):
        RecallMemory.load(
            p_zstd, model=model_b, tokenizer=tok, embedder=_other_emb, device="cpu",
            secret_key="tenant-zstd-master-key-2026", strict_model_check=True,
        )

    # 3. Pointwise + Listwise self-rerank + ask_batch + where= work identically on reloaded model_b!
    r_pw = loaded_b.ask("Find DIR-2024/14", top_k=2, self_rerank=True, rerank_candidates=4, rerank_mode="pointwise")
    assert r_pw.used_memory is True and r_pw.retrieved_ids[0] == 2
    r_lw = loaded_b.ask("Find DIR-2024/14", top_k=2, self_rerank=True, rerank_candidates=4, rerank_mode="listwise")
    assert r_lw.used_memory is True
    br = loaded_b.ask_batch(["Find TARGET", "Record zero"], where={"year": {">=": 2025}})
    assert len(br) == 2 and all(i in (2, 3) for r in br for i in r.retrieved_ids)

    # 4. POST-LOAD MUTABILITY WITH 0 ACCUMULATOR RAM: update & delete work right after load()!
    loaded_b.update(0, "Record zero AMENDED 2026 tax rate 18 percent", metadata={"year": 2026})
    assert loaded_b.vault.get(0) == "Record zero AMENDED 2026 tax rate 18 percent"
    loaded_b.delete(1)
    assert 1 in loaded_b.tombstones and loaded_b.vault.get(1) is None
    p_zstd_2 = tmp_path / "keyed_zstd_mutated.srm"
    loaded_b.save(p_zstd_2)
    assert secret_code.encode("utf-8") not in p_zstd_2.read_bytes()
    loaded_c = RecallMemory.load(
        p_zstd_2, model=model_a, tokenizer=tok, embedder=emb, device="cpu", secret_key="tenant-zstd-master-key-2026"
    )
    assert loaded_c.vault is not None and loaded_c.vault.get(0) == "Record zero AMENDED 2026 tax rate 18 percent"
    assert loaded_c.vault.get(1) is None and 1 in loaded_c.tombstones

    # 5. Facts mode + two_tier=True lossless decode, bare-string update, delete, resurrect, ask_batch!
    mem_f = RecallMemory(
        model=model_a, tokenizer=tok, embedder=emb, key_dim=64,
        mode="facts", backend="zstd", two_tier=True, device="cpu",
    )
    mem_f.add([(f"Fact question {i}?", f"ExactLosslessAns-{i}") for i in range(12)])
    assert mem_f.ask("Fact question 5?").answer == "ExactLosslessAns-5"
    mem_f.update(5, "UpdatedAns-5")
    assert mem_f.ask("Fact question 5?").answer == "UpdatedAns-5"
    assert mem_f.vault is not None and "Fact question 5?" in (mem_f.vault.get(5) or "")
    mem_f.delete(5)
    with pytest.raises(ValueError, match="deleted"):
        mem_f.update(5, "BareShouldFail")
    mem_f.update(5, ("Fact question 5?", "ResurrectedAns-5"))
    assert mem_f.ask("Fact question 5?").answer == "ResurrectedAns-5"
    b_f = mem_f.ask_batch(["Fact question 2?", "Fact question 5?"])
    assert [r.answer for r in b_f] == ["ExactLosslessAns-2", "ResurrectedAns-5"]

    # 6. Empty zstd checkpoint save -> load -> add works cleanly!
    empty_z = RecallMemory(model=model_a, tokenizer=tok, embedder=emb, key_dim=64, mode="documents", backend="zstd", device="cpu")
    p_emp = tmp_path / "empty_zstd.srm"
    empty_z.save(p_emp)
    re_emp = RecallMemory.load(p_emp, model=model_b, tokenizer=tok, embedder=emb, device="cpu")
    assert re_emp.n_records == 0 and re_emp.backend == "zstd"
    re_emp.add(["First zstd record after empty load"])
    assert re_emp.n_records == 1 and re_emp.vault is not None and re_emp.vault.get(0) == "First zstd record after empty load"

    # 7. Malformed / OOB vault.offsets rejected BEFORE allocating!
    p_bad = tmp_path / "bad_vault.srm"
    bad_t = {
        "vault.blob": np.zeros(8, dtype=np.uint8),
        "vault.offsets": np.array([0, 999], dtype=np.int64),
        "vault.versions": np.array([1], dtype=np.uint64),
    }
    bad_m = {
        "version": "0.8.0", "backend": "zstd", "mode": "documents", "n_records": 1,
        "key_dim": 64, "max_slots": 32,
        "vault": {"codec": "zstd", "zstd_level": 9, "block_size": 32, "n_records": 1, "n_buckets": 1, "encrypted": False},
    }
    save_srm_v2(p_bad, bad_t, bad_m)
    with pytest.raises(SRMSecurityError, match="vault.offsets"):
        RecallMemory.load(p_bad, model=model_a, tokenizer=tok, embedder=emb, device="cpu")


# ---------------------------------------------------------------------------
# 10. v0.9.0 Standalone RecallStore, Ollama/OpenAI Client, Chunking, String Metadata & CLI
# ---------------------------------------------------------------------------
def test_v090_standalone_store_chunking_string_meta_ollama_and_cli(tmp_path: pathlib.Path):
    """Verify zero-LLM RecallStore, RecallMemory<->RecallStore .srm parity, auto-chunking,
    zero-plaintext string metadata filters, Ollama & OpenAI loopback endpoints, security_report, and CLI.
    """
    import http.server
    import threading
    from simeron_recall import RecallStore, chunk_text
    from simeron_recall.cli import main as cli_main

    # 1. Sentence-aware chunking preserves boundaries and overlaps cleanly
    long_doc = " ".join(f"Sentence number {i} discusses Bulletin 2025/99 article {i+1}." for i in range(60))
    chunks = chunk_text(long_doc, chunk_size=50, chunk_overlap=10)
    assert len(chunks) >= 8 and all(len(c.split()) <= 50 for c in chunks)

    # 2. Standalone zero-LLM RecallStore with keyed AES-256-GCM + zero-plaintext string metadata!
    def _tok_embedder(dim: int = 64):
        def _fn(texts: list[str]) -> torch.Tensor:
            rows = []
            for t in texts:
                acc = torch.zeros(dim, dtype=torch.float32)
                for tok in t.lower().replace(",", " ").replace(".", " ").replace("?", " ").split():
                    seed = int.from_bytes(hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest(), "little") % (2**31 - 1)
                    g = torch.Generator().manual_seed(seed)
                    acc += torch.randn(dim, generator=g)
                rows.append(F.normalize(acc, dim=-1))
            return torch.stack(rows, dim=0)

        _fn.model_id = "toy/tok-embedder"  # type: ignore[attr-defined]
        _fn.dim = dim  # type: ignore[attr-defined]
        return _fn

    emb = _tok_embedder(64)
    store = RecallStore(embedder=emb, key_dim=64, device="cpu", secret_key="v090-laptop-secret-key")
    rep = store.security_report()
    assert rep["payload_encrypted_at_rest"] is True and rep["keyed_blind_index"] is True
    assert any("ORAM" in s for s in rep["threat_model"]["does_not_protect_against"])

    ids = store.add_documents(
        [
            "Under Directive-9142/2024 Art. 14, the Acme reporting threshold is 25,000 EUR for small firms.",
            "Under Rule-8024/2018 Art. 7, Beta reserve retention is 55% per fiscal year.",
            long_doc,
        ],
        metadata=[
            {"tenant": "acme_secret_tenant", "year": 2024},
            {"tenant": "beta_tenant", "year": 2018},
            {"tenant": "acme_secret_tenant", "year": 2026},
        ],
        chunk_size=60,
        chunk_overlap=10,
    )
    assert len(ids) >= 4

    # String metadata filtering (`==`, `in`, `!=`) + integer range filter; range operator on str fails cleanly
    hits_acme = store.search("What is the reporting threshold under Directive-9142/2024?", top_k=3, where={"tenant": "acme_secret_tenant", "year": {"<=": 2025}})
    assert len(hits_acme) == 1 and "25,000 EUR" in hits_acme[0].text
    hits_in = store.search("reserve Rule-8024/2018", top_k=3, where={"tenant": ["beta_tenant"]})
    assert len(hits_in) == 1 and "55%" in hits_in[0].text
    with pytest.raises(TypeError, match="Range operator"):
        store.search("test", where={"tenant": {">": "a"}})

    # Save encrypted .srm -> ZERO plaintext for BOTH document text AND string metadata values!
    p_srm = tmp_path / "laptop_store.srm"
    store.save(p_srm)
    raw = p_srm.read_bytes()
    assert b"25,000 EUR" not in raw and b"acme_secret_tenant" not in raw and b"beta_tenant" not in raw

    # Inspect without loading any embedder or LLM!
    info = RecallStore.inspect(p_srm)
    assert info["backend"] == "zstd" and info["keyed"] is True and info["vault_encrypted"] is True
    assert info["n_records"] == len(ids)
    assert cli_main(["inspect", str(p_srm)]) == 0

    # Reload in RecallStore + verify update, delete, and RecallMemory cross-load interoperability!
    reloaded = RecallStore.load(p_srm, embedder=emb, device="cpu", secret_key="v090-laptop-secret-key")
    hits_rel = reloaded.search("Directive-9142/2024", top_k=2, where={"tenant": "acme_secret_tenant", "year": 2024})
    assert len(hits_rel) == 1 and "25,000 EUR" in hits_rel[0].text

    reloaded.update(0, "Under Directive-9142/2024 Art. 14, the Acme reporting threshold is 35,000 EUR.", metadata={"tenant": "acme_secret_tenant", "year": 2026})
    hits_upd = reloaded.search("Directive-9142/2024", top_k=1, where={"tenant": "acme_secret_tenant", "year": 2026})
    assert "35,000 EUR" in hits_upd[0].text
    reloaded.delete(1)
    assert reloaded.search("Rule-8024/2018", top_k=3, where={"tenant": "beta_tenant"}) == []

    # Cross-load the exact RecallStore .srm file into RecallMemory with strict_model_check=True!
    tok = _ToyTok()
    model_a = _ToyLLM(vocab=512, d=64, boost_tok_id=tok.encode("TARGET")[0])
    mem_cross = RecallMemory.load(
        p_srm, model=model_a, tokenizer=tok, embedder=emb, device="cpu",
        secret_key="v090-laptop-secret-key", strict_model_check=True,
    )
    assert mem_cross.n_records == len(ids) and mem_cross.security_report()["payload_encrypted_at_rest"] is True

    # Unkeyed RecallMemory checkpoint rejects unexpected secret_key (matching RecallStore.load)
    p_unkeyed = tmp_path / "unkeyed_mem.srm"
    unkeyed_mem = RecallMemory(model=model_a, tokenizer=tok, embedder=emb, key_dim=64, mode="documents", device="cpu")
    unkeyed_mem.add(["Public doc"])
    unkeyed_mem.save(p_unkeyed)
    with pytest.raises(SRMSecurityError, match="unkeyed"):
        RecallMemory.load(p_unkeyed, model=model_a, tokenizer=tok, embedder=emb, device="cpu", secret_key="unexpected-key")

    # Empty CLI secret flag fails closed instead of silently downgrading to unencrypted Tier 1!
    from simeron_recall.cli import _resolve_secret
    with pytest.raises(ValueError, match="Empty secret"):
        _resolve_secret("", "SIMERON_NONEXISTENT_ENV_TEST")
    assert _resolve_secret(None, "SIMERON_NONEXISTENT_ENV_TEST") is None

    # 3. Live loopback HTTP verification for BOTH Ollama (`/api/chat`) and OpenAI/llama-server (`/v1/chat/completions`)!
    received: list[tuple[str, dict]] = []

    class _MockLLMHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(ln).decode("utf-8"))
            received.append((self.path, body))
            if self.path == "/api/chat":
                out = {"message": {"role": "assistant", "content": "<think>checking passage [1]</think>\n35,000 EUR (via Ollama Marlin-4B)"}}
            else:
                out = {"choices": [{"message": {"role": "assistant", "content": "35,000 EUR (via OpenAI/llama-server)"}}]}
            blob = json.dumps(out).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(blob)))
            self.end_headers()
            self.wfile.write(blob)

        def log_message(self, fmt, *args):
            return

    srv = http.server.HTTPServer(("127.0.0.1", 0), _MockLLMHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        r_ollama = reloaded.ask(
            "What is the Directive-9142/2024 reporting threshold?",
            generator="ollama:hf.co/SimeronAI/Marlin-4B",
            base_url=f"http://127.0.0.1:{port}",
            top_k=2,
            where={"tenant": "acme_secret_tenant"},
        )
        assert r_ollama.used_memory is True and "35,000 EUR" in r_ollama.answer and "Ollama" in r_ollama.answer
        assert "<think>" not in r_ollama.answer and "</think>" not in r_ollama.answer
        assert received[-1][0] == "/api/chat" and received[-1][1]["model"] == "hf.co/SimeronAI/Marlin-4B"
        assert received[-1][1].get("think") is False
        assert "35,000 EUR" in received[-1][1]["messages"][1]["content"]

        r_oai = reloaded.ask(
            "What is the Directive-9142/2024 reporting threshold?",
            generator="openai:marlin-4b",
            base_url=f"http://127.0.0.1:{port}/v1",
            top_k=2,
        )
        assert r_oai.used_memory is True and "OpenAI/llama-server" in r_oai.answer
        assert received[-1][0] == "/v1/chat/completions" and received[-1][1]["model"] == "marlin-4b"
    finally:
        srv.shutdown()
        srv.server_close()

    # 4. Unencrypted store explicitly warns `payload_encrypted_at_rest=False`!
    unenc = RecallStore(embedder=emb, key_dim=64, device="cpu", secret_key=None)
    assert unenc.security_report()["payload_encrypted_at_rest"] is False
    assert "zstd compressed only" in unenc.security_report()["default_file_encryption"]


def test_w20_bitsliced_lexbloom_and_2stage_cpu_rabitq_exactness():
    """Verify Bit-Sliced uint64 CPU LexBloom and 2-Stage CPU 4-bit RaBitQ parity, updates, erasures, and masks."""
    from simeron_recall.kernels import lexbloom_scan_k4

    # 1. Bit-Sliced uint64 LexBloom exactness vs tensor kernel (N=300 non-multiple of 64!)
    docs = [f"Document {i} covers Directive-{2020 + (i % 7)}/{i:03d} and compliance rule alpha_{i % 19}." for i in range(300)]
    lb = ZeroPlaintextLexBloom(n_bits=1024, device="cpu")
    lb.add_batch(docs)
    assert lb._bitsliced_u64 is not None and lb._bitsliced_u64.shape == (1024, (300 + 63) // 64)

    mask = np.ones(300, dtype=bool)
    mask[0:50] = False
    for q in ["Directive-2024/081 compliance", "alpha_7 rule", "nonexistent_xyz_token_999"]:
        s_bs, i_bs = lb.search_batch([q], topk=15, active_mask=mask)
        # Compare directly against tensor scan (N <= 4096 so sample_t == packed_t -> bit-exact IDF!)
        prep = lb._prep_query(q)
        if prep is not None:
            b_idx, b_msk, boosts, _ = prep
            _, nw = lb._compute_idf_weights(b_idx, b_msk, boosts)
            ref_scores = lexbloom_scan_k4(lb.packed_t, b_idx, b_msk, nw, active_mask=torch.from_numpy(mask))
            ts, ti = torch.topk(ref_scores, k=15, largest=True)
            assert np.allclose(s_bs[0], np.where(ts.numpy() >= 0.0, ts.numpy(), 0.0), atol=1e-5)
            # Every top-1 with unique max score matches exactly!
            if float(ts[0]) > float(ts[1]) + 1e-6:
                assert int(i_bs[0, 0]) == int(ti[0])

    # Verify update_row & erase_row keep _bitsliced_u64 synchronized
    lb.update_row(81, "Updated UNIQUE_TOKEN_Z999 statute")
    s_u, i_u = lb.search_batch(["UNIQUE_TOKEN_Z999"], topk=3)
    assert int(i_u[0, 0]) == 81 and float(s_u[0, 0]) > 0.5
    lb.erase_row(81)
    s_e, i_e = lb.search_batch(["UNIQUE_TOKEN_Z999"], topk=3)
    assert 81 not in [int(x) for x, sc in zip(i_e[0], s_e[0]) if sc > 0.0]

    # 2. 2-Stage CPU 4-bit RaBitQ (N=5000 > 4096) exact algebraic dot + top-10 overlap + erase/update + FP16 clamp
    torch.manual_seed(123)
    N, D = 5000, 128
    keys = F.normalize(torch.randn(N, D), dim=-1)
    # Include a near-zero pathological vector to verify inv_sc FP16 clamp (no inf!)
    keys[4999] = torch.full((D,), 1e-5)
    rq = ConformalRaBitQ(torch.zeros(D), torch.zeros(0, D), d_key=D, key_bits=4, device="cpu")
    rq.add_batch(keys)
    assert rq._cpu_sign_plane is not None and np.isfinite(rq.alpha_f16.astype(np.float32)).all()

    queries = F.normalize(keys[:10] + 0.15 * torch.randn(10, D), dim=-1)
    s_fast, i_fast = rq.search_asymmetric(queries, topk=10, exact=False)
    s_ex, i_ex = rq.search_asymmetric(queries, topk=10, exact=True)
    # Algebraic 4-bit dot matches exact scan to 1e-4, exact top-1 matches 10/10, and top-10 overlap >= 90% even on D=128 white noise
    assert np.array_equal(i_fast[:, 0], i_ex[:, 0])
    assert np.allclose(s_fast[:, 0], s_ex[:, 0], atol=1e-4)
    overlaps = [len(set(i_fast[r].tolist()) & set(i_ex[r].tolist())) / 10.0 for r in range(10)]
    assert sum(overlaps) / len(overlaps) >= 0.90, f"Low 2-stage CPU RQ4 overlap: {overlaps}"

    # Erase row 0 -> must vanish from both fast 2-stage and exact search!
    rq.erase_row(0)
    _, i_after = rq.search_asymmetric(keys[:1], topk=5, exact=False)
    assert 0 not in i_after[0].tolist()
    # Update row 0 -> must reappear as top-1!
    rq.update_row(0, keys[0])
    _, i_upd = rq.search_asymmetric(keys[:1], topk=5, exact=False)
    assert int(i_upd[0, 0]) == 0


def test_w20_quickstart_contract_security_and_query_prefix(monkeypatch, tmp_path: pathlib.Path):
    """End-to-end verification of README Quickstart APIs, CLI flags, security guards, and is_query=True prefixing."""
    import zlib
    from simeron_recall import FastReranker, RecallStore
    from simeron_recall import cli as sr_cli
    from simeron_recall.chunking import chunk_text
    from simeron_recall.store import _call_chat_generator
    from simeron_recall.zstd_store import EncryptedZstdVault

    # Track encode_queries vs encode_documents calls!
    call_log: list[tuple[str, int]] = []

    class _TrackingEmbedder:
        model_id = "mock/tracking-emb"
        dim = 64

        def __init__(self, model_id="mock/tracking-emb", device="cpu", truncate_dim=None):
            self.model_id = model_id
            self.dim = int(truncate_dim or 64)
            self._base = _det_embedder(self.dim)

        def encode_documents(self, texts: list[str]) -> torch.Tensor:
            call_log.append(("doc", len(texts)))
            return self._base(texts)

        def encode_queries(self, texts: list[str]) -> torch.Tensor:
            call_log.append(("query", len(texts)))
            return self._base(texts)

        def __call__(self, texts: list[str]) -> torch.Tensor:
            call_log.append(("call", len(texts)))
            return self._base(texts)

    # 1. Quickstart contract: RecallStore(embedder_id=..., secret_key=...), hits[0].doc_id, ask(llm=...), ans["answer"]
    monkeypatch.setattr("simeron_recall.store.UniversalEmbedder", _TrackingEmbedder)
    store = RecallStore(embedder_id="mock/tracking-emb", secret_key="quickstart-key", device="cpu")
    store.add_documents(
        [
            "Under Directive-2024/14 Art. 14, the compliance reporting threshold is 25,000 EUR.",
            "Under Policy-2018/07 Art. 7, quarterly reserve retention is 55%.",
        ],
        metadata=[{"tenant": "acme", "year": 2024}, {"tenant": "acme", "year": 2018}],
    )
    hits = store.search("What is the reporting threshold under Directive-2024/14?", where={"tenant": "acme", "year": {">=": 2024}})
    assert len(hits) >= 1 and hits[0].doc_id == hits[0].record_id == 0
    ans = store.ask(
        "What is the reporting threshold?",
        llm=lambda sys_p, usr_p: "25,000 EUR",
        where={"tenant": "acme"},
    )
    assert ans["answer"] == ans.answer == "25,000 EUR"
    assert store.search("anything", top_k=0) == []
    with pytest.raises(ValueError, match="top_k"):
        store.search("anything", top_k=-1)

    # 2. SSRF scheme guard blocks file:// URLs
    with pytest.raises(ValueError, match="http:// or https://"):
        _call_chat_generator("openai:gpt-4", "sys", "usr", base_url="file:///etc/passwd")

    # 3. Metadata $in rejects bare string (must not iterate characters!)
    with pytest.raises(TypeError, match="list, tuple, or set"):
        store.search("test", where={"tenant": {"$in": "acme"}})

    # 4. RecallStore.update encodes BEFORE mutating vault & preserves facts " | question" suffix
    f_store = RecallStore(embedder=_TrackingEmbedder(), key_dim=64, mode="facts", device="cpu")
    fid = f_store.add([("Capital of Greece?", "Athens")])[0]
    f_store.update(fid, "Thessaloniki")
    assert f_store.vault.get(fid) == "Thessaloniki | Capital of Greece?"

    # 5. FastReranker.rerank() helper works cleanly
    rr = object.__new__(FastReranker)
    monkeypatch.setattr(rr, "score", lambda q, docs, **kw: np.array([0.1, 0.9], dtype=np.float32))
    ranked = rr.rerank("capital", ["Mitochondria", "Paris"])
    assert ranked[0][0] == "Paris" and ranked[0][1] > ranked[1][1]

    # 6. RecallMemory calls encode_queries (is_query=True) at all 4 query sites + handles empty store gracefully
    tok = _ToyTok()
    model = _ToyLLM(vocab=512, d=64, boost_tok_id=tok.encode("TARGET")[0])
    emb = _TrackingEmbedder()
    mem_empty = RecallMemory(model=model, tokenizer=tok, embedder=emb, key_dim=64, mode="documents", device="cpu")
    r_empty = mem_empty.ask("empty store query")
    assert r_empty.used_memory is False and r_empty["used_memory"] is False
    call_log.clear()
    mem_empty.add(["TARGET document about Directive-2026/01"])
    mem_empty.retrieve_documents("Directive-2026/01", top_k=1)
    mem_empty.ask_batch(["Directive-2026/01"], top_k=1)
    assert ("query", 1) in call_log

    # 7. chunk_text never doubles chunk_size due to huge trailing sentence overlap
    big_sent = " ".join(["word"] * 25) + ". " + " ".join(["next"] * 25) + "."
    chunks = chunk_text(big_sent, chunk_size=30, chunk_overlap=10)
    assert all(len(c.split()) <= 30 for c in chunks)

    # 8. CLI --llm alias, --key-bits default=4, env var secrets, and _collect_files skipping .git/symlinks
    d_in = tmp_path / "docs"
    (d_in / ".git").mkdir(parents=True)
    (d_in / ".git" / "ignored.txt").write_text("secret git internals", encoding="utf-8")
    (d_in / "good.md").write_text("Directive-2026/99 sets the threshold to 42,000 EUR.", encoding="utf-8")
    found_files = sr_cli._collect_files(d_in)
    assert [p.name for p in found_files] == ["good.md"]
    out_srm = tmp_path / "cli_vault.srm"
    monkeypatch.setenv("SIMERON_SECRET_KEY", "env-cli-secret")
    assert sr_cli.main(["index", str(d_in), "-o", str(out_srm)]) == 0
    info = RecallStore.inspect(out_srm)
    assert info["key_bits"] == 4 and info["keyed"] is True and info["vault_encrypted"] is True
    assert sr_cli.main(["search", str(out_srm), "Directive-2026/99"]) == 0

    # 9. EncryptedZstdVault decompression bomb guard rejects payloads > 64 MiB
    v_zlib = EncryptedZstdVault(block_size=1, codec="zlib")
    bomb = zlib.compress(b"A" * (65 * 1024 * 1024), level=1)
    with pytest.raises(SRMSecurityError, match="safety limit"):
        v_zlib._decompress(bomb)


def test_r2_round2_security_hardening_and_facts_symmetry(tmp_path: pathlib.Path, monkeypatch):
    """Regression tests for Round-2 security & correctness fixes:
    C1 embedder allowlist/trust_remote_code, C2 Tier-3 passphrase downgrade, C3+H1 Tier-2 manifest MAC
    + vault.encrypted downgrade + per-file salt, H2 OPENAI_API_KEY non-leakage, M4 zstd thread safety,
    M2 facts centroid erasure, and symmetric mode='facts' encoding with asymmetric embedders.
    """
    import concurrent.futures
    import http.server
    import threading
    from safetensors import safe_open
    from safetensors.numpy import save as st_save_bytes
    from simeron_recall import RecallStore
    from simeron_recall.embedders import UniversalEmbedder
    from simeron_recall.store import _call_chat_generator
    from simeron_recall.zstd_store import EncryptedZstdVault

    tok = _ToyTok()
    model = _ToyLLM(vocab=512, d=64, boost_tok_id=tok.encode("TARGET")[0])
    emb = _det_embedder(64)
    sec_key = "0123456789abcdef0123456789abcdef"

    # C1. Untrusted embedder_id in .srm header is rejected by RecallStore.load(); voyage requires explicit opt-in
    evil_srm = tmp_path / "evil_emb.srm"
    st_evil = RecallStore(embedder=emb, key_dim=64, device="cpu", embedder_id="attacker/evil-voyage-4-nano")
    st_evil.add(["benign text"])
    st_evil.save(evil_srm)
    with pytest.raises(SRMSecurityError, match="untrusted embedder_id"):
        RecallStore.load(evil_srm, device="cpu")
    with pytest.raises(SRMSecurityError, match="trust_remote_code=True"):
        UniversalEmbedder("voyageai/voyage-4-nano", device="cpu")

    # C2. Tier-3 passphrase downgrade refused on BOTH RecallStore.load and RecallMemory.load!
    pub_srm = tmp_path / "public_t1.srm"
    st_pub = RecallStore(embedder=emb, key_dim=64, device="cpu")
    st_pub.add(["public doc"])
    st_pub.save(pub_srm)
    with pytest.raises(SRMSecurityError, match="downgrade"):
        RecallStore.load(pub_srm, embedder=emb, device="cpu", passphrase="expected-strong-pass")
    with pytest.raises(SRMSecurityError, match="downgrade"):
        RecallMemory.load(pub_srm, model=model, tokenizer=tok, embedder=emb, device="cpu", passphrase="expected-strong-pass")

    # C3 + H1. Tier-2 whole-file MAC blocks vault.encrypted=false downgrade, missing key_check, and version rollback!
    t2_srm = tmp_path / "keyed_t2.srm"
    st_t2 = RecallStore(embedder=emb, key_dim=64, device="cpu", secret_key=sec_key)
    st_t2.add(["Top secret clause alpha", "Top secret clause beta"])
    st_t2.save(t2_srm)
    info = RecallStore.inspect(t2_srm)
    assert info["tier2_authenticated"] is True and info["srm2enc_encrypted"] is False

    # Per-file salt produces distinct ciphertexts/salts even under identical secret_key
    t2_srm_b = tmp_path / "keyed_t2_b.srm"
    st_t2_b = RecallStore(embedder=emb, key_dim=64, device="cpu", secret_key=sec_key)
    st_t2_b.add(["Top secret clause alpha", "Top secret clause beta"])
    st_t2_b.save(t2_srm_b)
    assert st_t2._file_salt != st_t2_b._file_salt

    # Tamper vault.encrypted -> False and delete key_check -> MUST FAIL CLOSED on both RecallStore and RecallMemory!
    with safe_open(str(t2_srm), framework="numpy", device="cpu") as f:
        st_meta = dict(f.metadata() or {})
        tensors = {k: f.get_tensor(k) for k in f.keys()}
    meta_tampered = json.loads(st_meta["srm_meta_json"])
    meta_tampered["vault"]["encrypted"] = False
    meta_tampered.pop("key_check", None)
    st_meta_tampered = dict(st_meta)
    st_meta_tampered["srm_meta_json"] = json.dumps(meta_tampered, separators=(",", ":"))
    tampered_path = tmp_path / "tampered_t2.srm"
    tampered_path.write_bytes(st_save_bytes(tensors, metadata=st_meta_tampered))
    with pytest.raises(SRMSecurityError):
        RecallStore.load(tampered_path, embedder=emb, device="cpu", secret_key=sec_key)
    with pytest.raises(SRMSecurityError):
        RecallMemory.load(tampered_path, model=model, tokenizer=tok, embedder=emb, device="cpu", secret_key=sec_key)

    # Also verify EncryptedZstdVault.from_tensors directly refuses encrypted=False with aead_key!
    with pytest.raises(SRMSecurityError, match="downgrade"):
        EncryptedZstdVault.from_tensors(tensors, meta_tampered["vault"], aead_key=b"\x11" * 32)

    # H2. OPENAI_API_KEY env var is NOT sent to loopback/non-OpenAI endpoints, and cleartext non-loopback fails closed
    seen_headers: list[dict[str, str]] = []

    class _AuthCaptureHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            self.rfile.read(ln)
            seen_headers.append({k.lower(): v for k, v in self.headers.items()})
            blob = json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(blob)))
            self.end_headers()
            self.wfile.write(blob)

        def log_message(self, fmt, *args):
            return

    srv = http.server.HTTPServer(("127.0.0.1", 0), _AuthCaptureHandler)
    t_srv = threading.Thread(target=srv.serve_forever, daemon=True)
    t_srv.start()
    try:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-prod-must-not-leak")
        out = _call_chat_generator("marlin-4b", "sys", "usr", base_url=f"http://127.0.0.1:{srv.server_address[1]}/v1")
        assert out == "ok" and "authorization" not in seen_headers[-1]
        with pytest.raises(SRMSecurityError, match="cleartext HTTP"):
            _call_chat_generator("gpt-4o-mini", "sys", "usr", base_url="http://example.com/v1", api_key="sk-secret")
    finally:
        srv.shutdown()
        srv.server_close()

    # M4. Concurrent multi-threaded EncryptedZstdVault reads stay thread-safe!
    v_conc = EncryptedZstdVault(block_size=4, aead_key=b"\x22" * 32)
    v_conc.add_batch([f"record payload {i}" for i in range(40)])
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(v_conc.get_batch, [i % 40, (i + 7) % 40]) for i in range(64)]
        for idx, f in enumerate(futs):
            assert f.result() == [f"record payload {idx % 40}", f"record payload {(idx + 7) % 40}"]

    # Symmetric mode="facts" encoding + M2 full-erasure centroid zeroing with an ASYMMETRIC embedder!
    class _AsymEmbedder:
        model_id = "toy/asym-embedder"
        dim = 64

        def encode_documents(self, texts: list[str]) -> torch.Tensor:
            return emb(texts)

        def encode_queries(self, texts: list[str]) -> torch.Tensor:
            # Wildly shifted vector if erroneously called in mode="facts"!
            return -emb(texts)

        def __call__(self, texts: list[str]) -> torch.Tensor:
            return self.encode_documents(texts)

    asym = _AsymEmbedder()
    facts = [(f"What is code number {i}?", f"CODE-{i}") for i in range(12)]
    f_mem = RecallMemory(model=model, tokenizer=tok, embedder=asym, key_dim=64, mode="facts", device="cpu")
    f_ids = f_mem.add(facts)
    r_f = f_mem.ask("What is code number 3?")
    assert r_f.used_memory is True and "CODE-3" in r_f.answer
    f_st = RecallStore(embedder=asym, key_dim=64, mode="facts", device="cpu")
    f_st.add(facts)
    hits_f = f_st.search("What is code number 3?", top_k=1)
    assert len(hits_f) == 1 and "CODE-3" in hits_f[0].text
    for fid in f_ids:
        f_mem.delete(fid)
    assert float(f_mem.rabitq.mu_key.abs().sum().item()) == 0.0
    assert float(f_mem.rabitq.pcs_key.abs().sum().item()) == 0.0


def test_r3_final_audit_hardening(tmp_path: pathlib.Path, monkeypatch):
    """Regression suite for all 10 final-audit security and correctness blockers:
    CLI fail-closed env-var loading, 1-bit shard sealing with zeroed shard_token_counts,
    conformal calibration start_id & load preservation, >64 metadata columns round-trip,
    QR odd-factor DoS & missing-plane rejection, RecallStore facts update/two_tier parity,
    load_pretrained pre-download auth, Qwen3 _last_token_pool empty-row safety,
    unconditional Tier-2 MAC enforcement, and atomic RecallMemory add/update.
    """
    from safetensors import safe_open
    from safetensors.numpy import save as st_save_bytes
    from simeron_recall import RecallStore
    from simeron_recall import cli as sr_cli
    from simeron_recall.embedders import UniversalEmbedder

    tok = _ToyTok()
    model = _ToyLLM(vocab=512, d=64, boost_tok_id=tok.encode("TARGET")[0])
    emb = _det_embedder(64)

    # 1. CLI fails closed when SIMERON_SECRET_KEY / SIMERON_PASSPHRASE env var is set against unencrypted .srm
    pub_srm = tmp_path / "pub_cli.srm"
    st_pub = RecallStore(embedder=emb, key_dim=64, device="cpu")
    st_pub.add(["Public doc alpha"])
    st_pub.save(pub_srm)
    monkeypatch.setenv("SIMERON_PASSPHRASE", "expected-passphrase")
    monkeypatch.delenv("SIMERON_SECRET_KEY", raising=False)
    with pytest.raises(SRMSecurityError, match="downgrade"):
        sr_cli.main(["search", str(pub_srm), "alpha"])
    monkeypatch.delenv("SIMERON_PASSPHRASE", raising=False)
    monkeypatch.setenv("SIMERON_SECRET_KEY", "0123456789abcdef0123456789abcdef")
    with pytest.raises(SRMSecurityError, match="unkeyed"):
        sr_cli.main(["search", str(pub_srm), "alpha"])
    monkeypatch.delenv("SIMERON_SECRET_KEY", raising=False)

    # 2. Packed1BitBank seals populated shards even if legacy header has all-zero shard_token_counts
    m_1b = RecallMemory(
        model=model, tokenizer=tok, embedder=emb, key_dim=64,
        mode="documents", backend="1bit", n_shards=1, d_in=512, d_val=384, max_slots=32, device="cpu",
    )
    m_1b.add(["Original shard zero document"])
    p_zcnt = tmp_path / "zero_counts_1bit.srm"
    m_1b.save(p_zcnt)
    with safe_open(str(p_zcnt), framework="numpy", device="cpu") as f:
        st_m = dict(f.metadata() or {})
        st_t = {k: f.get_tensor(k) for k in f.keys()}
    hdr = json.loads(st_m["srm_meta_json"])
    hdr["bank"]["shard_token_counts"] = [0]
    st_m["srm_meta_json"] = json.dumps(hdr, separators=(",", ":"))
    p_zcnt.write_bytes(st_save_bytes(st_t, metadata=st_m))
    m_1b_re = RecallMemory.load(p_zcnt, model=model, tokenizer=tok, embedder=emb, device="cpu", editable_new_shards=True)
    assert m_1b_re.bank is not None and m_1b_re.bank.shard_sealed == [True]
    assert m_1b_re.bank.W_accum_cpu[0] is None
    w0_before = m_1b_re.bank.W_packed[0].clone()
    m_1b_re.add(["New doc goes to grown shard 1"])
    assert torch.equal(m_1b_re.bank.W_packed[0], w0_before) and m_1b_re.bank.S == 2

    # 3. Conformal calibration after load() and incremental add(5) -> add(10) never corrupts thresholds
    facts_20 = [(f"Question {i} about item {i}?", f"Answer-{i}") for i in range(20)]
    st_f = RecallStore(embedder=emb, key_dim=64, mode="facts", device="cpu")
    st_f.add(facts_20[:5])
    st_f.add(facts_20[5:15])
    tau_before = (st_f.rabitq.tau_hi, st_f.rabitq.tau_lo)
    assert st_f._conformal_calibrated is True and st_f.rabitq.tau_hi < 0.90
    p_f = tmp_path / "facts_cal.srm"
    st_f.save(p_f)
    st_f2 = RecallStore.load(p_f, embedder=emb, device="cpu")
    assert st_f2._conformal_calibrated is True
    st_f2.add(facts_20[15:] + [(f"Extra Q {j}?", f"ExtraA-{j}") for j in range(10)])
    assert (st_f2.rabitq.tau_hi, st_f2.rabitq.tau_lo) == tau_before

    # 4. >64 metadata columns (up to 256) save and reload cleanly
    st_meta80 = RecallStore(embedder=emb, key_dim=64, device="cpu")
    st_meta80.add(["Doc with 80 cols"], metadata=[{f"col_{i}": i for i in range(80)}])
    p_m80 = tmp_path / "meta80.srm"
    st_meta80.save(p_m80)
    st_meta80_re = RecallStore.load(p_m80, embedder=emb, device="cpu")
    assert len(st_meta80_re.metadata.columns) == 80

    # 5. QR odd-factor DoS & missing rabitq/lexbloom on non-empty checkpoints fail closed BEFORE allocation
    p_qr = tmp_path / "qr_dos.srm"
    save_srm_v2(
        p_qr,
        {
            "bank.W_packed": np.zeros((1, 1, 2), dtype=np.int32),
            "bank.alphas": np.ones((1,), dtype=np.float32),
            "bank.shard_ids": np.zeros((1,), dtype=np.uint8),
        },
        {
            "version": "0.9.0", "backend": "1bit", "mode": "documents", "n_records": 1,
            "bank": {"n_shards": 1, "d_in": 32, "d_val": 32766, "key_dim": 64, "max_slots": 32, "seed": 1},
        },
    )
    with pytest.raises(SRMSecurityError, match="Invalid d_val"):
        RecallMemory.load(p_qr, model=model, tokenizer=tok, embedder=emb, device="cpu", strict_model_check=False)

    p_norq = tmp_path / "missing_rq.srm"
    save_srm_v2(
        p_norq,
        {"vault.blob": np.zeros(4, dtype=np.uint8), "vault.offsets": np.array([0, 4], dtype=np.int64), "vault.versions": np.array([1], dtype=np.uint64)},
        {
            "version": "0.9.0", "backend": "zstd", "mode": "documents", "n_records": 1, "key_dim": 64, "max_slots": 32,
            "vault": {"codec": "zstd", "zstd_level": 9, "block_size": 32, "n_records": 1, "n_buckets": 1, "encrypted": False},
            "rabitq": None, "lexbloom": None,
        },
    )
    with pytest.raises(SRMSecurityError, match="Missing required rabitq"):
        RecallStore.load(p_norq, embedder=emb, device="cpu")

    # 6. RecallStore.update facts deleted-guard, pipe-in-answer, and two_tier=False round-trip preservation
    st_f.delete(0)
    with pytest.raises(ValueError, match="resurrect"):
        st_f.update(0, "BareShouldFail")
    st_f.update(1, "Alpha | Beta")
    assert st_f.vault.get(1) == "Alpha | Beta | Question 1 about item 1?"
    st_f.update(1, "Gamma")
    assert st_f.vault.get(1) == "Gamma | Question 1 about item 1?"

    m_notier = RecallMemory(model=model, tokenizer=tok, embedder=emb, key_dim=64, mode="facts", backend="zstd", two_tier=False, device="cpu")
    m_notier.add([("Plain Q?", "Plain A")])
    p_nt = tmp_path / "no_tier.srm"
    m_notier.save(p_nt)
    st_nt = RecallStore.load(p_nt, embedder=emb, device="cpu")
    assert st_nt.two_tier is False
    st_nt.save(p_nt)
    m_nt_re = RecallMemory.load(p_nt, model=model, tokenizer=tok, embedder=emb, device="cpu")
    assert m_nt_re.two_tier is False

    # 7. RecallMemory.load_pretrained fails Tier-2 MAC check BEFORE loading HF tokenizer/model
    sec = "0123456789abcdef0123456789abcdef"
    p_lp = tmp_path / "lp_t2.srm"
    st_lp = RecallStore(embedder=emb, key_dim=64, device="cpu", secret_key=sec)
    st_lp.add(["Confidential"])
    st_lp.save(p_lp)
    with safe_open(str(p_lp), framework="numpy", device="cpu") as f:
        lm = dict(f.metadata() or {})
        lt = {k: f.get_tensor(k) for k in f.keys()}
    lm.pop("srm_mac", None)
    p_lp.write_bytes(st_save_bytes(lt, metadata=lm))
    with pytest.raises(SRMSecurityError, match="MAC"):
        RecallMemory.load_pretrained(p_lp, "nonexistent/should-never-be-downloaded", secret_key=sec, device="cpu")
    # Also verify stripping srm_mac fails RecallStore.load even if file_salt_hex is absent!
    with pytest.raises(SRMSecurityError, match="MAC"):
        RecallStore.load(p_lp, embedder=emb, device="cpu", secret_key=sec)

    # 8. UniversalEmbedder._last_token_pool handles mixed left-padding with empty "" and L==0 safely
    hs = torch.arange(3 * 4 * 2, dtype=torch.float32).reshape(3, 4, 2)
    mask = torch.tensor([[1, 1, 1, 1], [0, 0, 1, 1], [0, 0, 0, 0]], dtype=torch.long)
    pooled = UniversalEmbedder._last_token_pool(hs, mask)
    assert torch.equal(pooled[0], hs[0, 3])
    assert torch.equal(pooled[1], hs[1, 3])
    assert torch.equal(pooled[2], torch.zeros(2))
    pooled_empty = UniversalEmbedder._last_token_pool(torch.zeros((1, 0, 2)), torch.zeros((1, 0), dtype=torch.long))
    assert pooled_empty.shape == (1, 2) and float(pooled_empty.abs().sum().item()) == 0.0

    # 9. Atomic RecallMemory add() (zstd surrogate) & update() (1bit bad dim) + empty IndexError
    m_empty = RecallMemory(model=model, tokenizer=tok, embedder=emb, key_dim=64, mode="documents", backend="zstd", device="cpu")
    with pytest.raises(IndexError):
        m_empty.update(0, "x")
    with pytest.raises(IndexError):
        m_empty.delete(0)
    with pytest.raises(UnicodeEncodeError):
        m_empty.add(["bad surrogate \ud800"])
    assert m_empty.n_records == 0 and m_empty.rabitq is None

    m_atom = RecallMemory(
        model=model, tokenizer=tok, embedder=emb, key_dim=64,
        mode="documents", backend="1bit", n_shards=1, d_in=512, d_val=384, max_slots=32, device="cpu",
    )
    m_atom.add(["Atomic doc zero"])
    w_snap = m_atom.bank.W_packed.clone()
    m_atom.embedder = lambda texts: torch.zeros((len(texts), 32))  # wrong dim!
    with pytest.raises(ValueError, match="output dim"):
        m_atom.update(0, "Should fail before mutating bank")
    assert torch.equal(m_atom.bank.W_packed, w_snap)


def test_v100_lexical_dominance_and_rerank_pool() -> None:
    """Verify v1.0.0 Peak-Normalized Lexical Dominance fusion + lexical rerank pool floor."""
    import simeron_recall
    from simeron_recall import RecallStore, fuse_dual_plane_scores, select_dual_plane_indices

    assert simeron_recall.__version__ == "1.1.0"

    # 1. Generic multi-doc semantic query (high background lexical overlap): dom_boost MUST be identically 0.0
    n_c = 40
    s_sem = np.linspace(0.60, 0.35, n_c, dtype=np.float32)
    s_word = np.full(n_c, 0.45, dtype=np.float32)
    s_word[:8] = 0.60  # bg_6 == 0.60 -> s_word - bg_6 <= 0.50 everywhere!
    s_code = np.zeros(n_c, dtype=np.float32)
    fused = fuse_dual_plane_scores(s_sem, s_word, s_code, has_code=False, n_query_tokens=5)
    top_sem = np.sort(s_sem)[::-1][:32]
    sigma_sem = max(float(np.std(top_sem)), 0.02)
    expected_base = s_sem + sigma_sem * (0.20 * s_word)
    assert np.allclose(fused, expected_base, atol=1e-6)

    # 1b. Moderate partial-overlap topical distractor (e.g., ArguAna/SciFact: s_word=0.75 vs bg_6=0.40): dom_boost MUST stay 0.0!
    s_word_topical = np.full(n_c, 0.35, dtype=np.float32)
    s_word_topical[:6] = 0.40
    s_word_topical[10] = 0.75  # partial overlap, gap=0.35 <= 0.50 -> must not override semantic ranking
    fused_t = fuse_dual_plane_scores(s_sem, s_word_topical, s_code, has_code=False, n_query_tokens=8)
    assert np.allclose(fused_t, s_sem + sigma_sem * (0.20 * s_word_topical), atol=1e-6)

    # 2. Buried multi-term exact match (dense diluted to 10th pct, unique s_word=1.0 vs bg_6=0.25): rescued to Rank #1!
    s_word_needle = np.full(n_c, 0.20, dtype=np.float32)
    s_word_needle[35] = 1.0  # buried near bottom of dense ranking (s_sem=0.38 vs 0.60)!
    fused_n = fuse_dual_plane_scores(s_sem, s_word_needle, s_code, has_code=False, n_query_tokens=5)
    assert int(np.argmax(fused_n)) == 35

    # 3. Single-token query guard: n_query_tokens < 2 disables dom_boost (protects against single-token Bloom FP)
    fused_1tok = fuse_dual_plane_scores(s_sem, s_word_needle, s_code, has_code=False, n_query_tokens=1)
    assert int(np.argmax(fused_1tok)) == 0

    # 4. Reranker candidate pool protection: reserves up to 4 lexical slots inside M=16 even if dense buried them!
    s_tot_weak = np.linspace(1.0, 0.0, 64, dtype=np.float32)
    s_w_pool = np.zeros(64, dtype=np.float32)
    s_w_pool[58] = 0.95
    s_w_pool[61] = 0.80
    picked = select_dual_plane_indices(s_tot_weak, s_w_pool, np.zeros(64, dtype=np.float32), False, 16, reserve_lexical_for_rerank=True)
    assert len(picked) == 16 and len(set(picked.tolist())) == 16
    assert 58 in picked.tolist() and 61 in picked.tolist()

    # 5. End-to-end RecallStore test: adversarial embedder dilutes needle chunk cosine, yet v1.0.0 returns Rank #1!
    rng = np.random.default_rng(100)
    distractors = [f"Historical encyclopedic paragraph number {i} discussing ancient Mediterranean architecture and trade routes." for i in range(49)]
    needle_doc = (
        "Ancient Athenian logic and classical philosophy evolved across centuries. "
        "Confidential Verification Entry: The secret access code for Sector Omega is KRYPTON-90421. "
        "Modern symphony orchestras combine woodwinds, brass, and percussion."
    )
    all_docs = distractors[:25] + [needle_doc] + distractors[25:]
    q_vec = rng.normal(size=(1, 64)).astype(np.float32)
    q_vec /= np.linalg.norm(q_vec, axis=-1, keepdims=True)
    doc_vecs = np.repeat(q_vec, len(all_docs), axis=0) + 0.35 * rng.normal(size=(len(all_docs), 64)).astype(np.float32)
    # Deliberately make the needle chunk's dense vector nearly orthogonal to query (simulating causal last-token dilution!)
    orth = rng.normal(size=(64,)).astype(np.float32)
    orth -= float(np.dot(orth, q_vec[0])) * q_vec[0]
    orth /= np.linalg.norm(orth)
    doc_vecs[25] = 0.15 * q_vec[0] + 0.98 * orth
    doc_vecs /= np.linalg.norm(doc_vecs, axis=-1, keepdims=True)

    class _AdversarialDilutedEmbedder:
        dim = 64
        model_id = "mock-diluted-embedder"
        def encode_documents(self, texts: list[str]) -> torch.Tensor:
            assert len(texts) == len(all_docs)
            return torch.from_numpy(doc_vecs.copy())
        def encode_queries(self, texts: list[str]) -> torch.Tensor:
            return torch.from_numpy(np.repeat(q_vec, len(texts), axis=0).copy())

    for bits in (1, 4):
        st = RecallStore(embedder=_AdversarialDilutedEmbedder(), key_dim=64, key_bits=bits, device="cpu")
        st.add(all_docs)
        hits = st.search("What is the secret access code for Sector Omega?", top_k=5)
        assert hits[0].record_id == 25 and "KRYPTON-90421" in hits[0].text

