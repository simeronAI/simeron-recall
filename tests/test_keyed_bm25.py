"""Comprehensive tests for Zero-Plaintext KeyedBM25-BMW & QSG-CC Fusion (`simeron_recall.keyed_bm25`)."""
from __future__ import annotations

import hashlib
import json
import math
import random
import struct
from typing import Any

import numpy as np
import pytest
from safetensors.numpy import save as st_save_bytes

from simeron_recall import _simd_cpu
from simeron_recall.keyed_bm25 import (
    BM25_B,
    BM25_K1,
    BMW_BLOCK_SIZE,
    HAS_ZSTD,
    KeyedBM25,
    _BMW_HDR_STRUCT,
    _bm25_idf,
    _bm25_tf_norm,
    _decode_bmw_block,
    _hash_token_u64,
    extract_bm25_tokens,
    fold_diacritics,
    fuse_qsg_cc,
    is_code_token,
    porter2_stem,
)
from simeron_recall.serialization import SRMSecurityError


# ---------------------------------------------------------------------------
# Reference Brute-Force BM25 Oracle (for 100% exact BMW parity verification)
# ---------------------------------------------------------------------------

def _reference_bm25_scores(
    docs: list[str | None],
    query: str,
    key_salt: bytes,
    active_mask: np.ndarray | None = None,
    k1: float = BM25_K1,
    b: float = BM25_B,
) -> tuple[np.ndarray, np.ndarray, bool, dict[str, Any]]:
    """Independent brute-force BM25 oracle over live documents (zero BMW shortcuts)."""
    n_entries = len(docs)
    dl = np.zeros(n_entries, dtype=np.int64)
    erased = np.zeros(n_entries, dtype=bool)
    postings: dict[int, dict[int, int]] = {}

    for rid, txt in enumerate(docs):
        if txt is None:
            erased[rid] = True
            continue
        w_cnt, c_cnt, doc_len = extract_bm25_tokens(txt, max_tokens=4096)
        dl[rid] = doc_len
        merged: dict[int, int] = {}
        for tok, tf in w_cnt.items():
            h = _hash_token_u64(tok, False, key_salt)
            merged[h] = min(255, merged.get(h, 0) + tf)
        for tok, tf in c_cnt.items():
            h = _hash_token_u64(tok, True, key_salt)
            merged[h] = min(255, merged.get(h, 0) + tf)
        for h, tf in merged.items():
            postings.setdefault(h, {})[rid] = tf

    n_live = int((~erased).sum())
    total_dl = int(dl[~erased].sum())
    avgdl = max(1.0, float(total_dl) / float(n_live)) if (n_live > 0 and total_dl > 0) else 1.0

    qw_cnt, qc_cnt, q_len = extract_bm25_tokens(query, max_tokens=64)
    w_hashes = list(dict.fromkeys(_hash_token_u64(t, False, key_salt) for t in qw_cnt))
    c_hashes = list(dict.fromkeys(_hash_token_u64(t, True, key_salt) for t in qc_cnt))
    has_code = len(c_hashes) > 0

    mask = ~erased if active_mask is None else (np.asarray(active_mask, dtype=bool) & (~erased))

    w_idfs = [_bm25_idf(len(postings.get(h, {})), n_live) for h in w_hashes]
    c_idfs = [_bm25_idf(len(postings.get(h, {})), n_live) for h in c_hashes]
    i_word = sum(w_idfs)
    i_code = sum(c_idfs)

    w_scores = np.zeros(n_entries, dtype=np.float64)
    for h, idf in zip(w_hashes, w_idfs):
        for rid, tf in postings.get(h, {}).items():
            if mask[rid]:
                w_scores[rid] += idf * _bm25_tf_norm(tf, int(dl[rid]), avgdl, k1=k1, b=b)

    c_scores = np.zeros(n_entries, dtype=np.float64)
    for h, idf in zip(c_hashes, c_idfs):
        for rid, tf in postings.get(h, {}).items():
            if mask[rid]:
                c_scores[rid] += idf * _bm25_tf_norm(tf, int(dl[rid]), avgdl, k1=k1, b=b)

    w_norm = (w_scores / (i_word + 1e-6)).astype(np.float32)
    c_norm = (c_scores / (i_code + 1e-6)).astype(np.float32)

    top_w = np.zeros(32, dtype=np.float64)
    pos_w = np.sort(w_norm[w_norm > 0.0])[::-1]
    take = min(32, pos_w.size)
    if take > 0:
        top_w[:take] = pos_w[:take]

    log_n1 = math.log(float(n_live) + 1.0) if n_live > 0 else 0.0
    rare_density = (
        float(np.clip((sum(sorted(w_idfs, reverse=True)[:3]) / min(3, len(w_idfs))) / log_n1, 0.0, 1.0))
        if (w_idfs and log_n1 > 1e-6)
        else 0.0
    )
    q_meta = {
        "peak_cov": float(np.clip(top_w[0], 0.0, 1.5)),
        "rho_lex": float((top_w[0] - top_w[15]) / (top_w[0] + 1e-6)) if top_w[0] > 0.0 else 0.0,
        "rare_density": rare_density,
        "n_qtoks": int(q_len) if q_len > 0 else (len(w_hashes) + len(c_hashes)),
        "bg_w": float(top_w[5]),
    }
    return w_norm, c_norm, has_code, q_meta


# ---------------------------------------------------------------------------
# 1. Porter2 Stemmer, Diacritic Folding, Code Detection & Tokenizer Tests
# ---------------------------------------------------------------------------

class TestPorter2AndTokenizer:
    @pytest.mark.parametrize(
        "word,expected",
        [
            # Canonical Snowball Porter2 English test vectors
            ("consign", "consign"),
            ("consigned", "consign"),
            ("consigning", "consign"),
            ("consignment", "consign"),
            ("consist", "consist"),
            ("consisted", "consist"),
            ("consistency", "consist"),
            ("consistent", "consist"),
            ("consistently", "consist"),
            ("consisting", "consist"),
            ("consists", "consist"),
            ("consolidate", "consolid"),
            ("consolidated", "consolid"),
            ("consolidating", "consolid"),
            ("consolidation", "consolid"),
            ("consolidations", "consolid"),
            ("knack", "knack"),
            ("knackeries", "knackeri"),
            ("knacks", "knack"),
            ("knag", "knag"),
            ("knave", "knave"),
            ("knaves", "knave"),
            ("knavish", "knavish"),
            ("kneaded", "knead"),
            ("kneading", "knead"),
            ("knee", "knee"),
            ("kneel", "kneel"),
            ("kneeled", "kneel"),
            ("kneeling", "kneel"),
            ("kneels", "kneel"),
            ("knees", "knee"),
            ("knell", "knell"),
            ("knelt", "knelt"),
            ("knew", "knew"),
            ("knick", "knick"),
            ("knif", "knif"),
            ("knife", "knife"),
            ("knight", "knight"),
            ("knightly", "knight"),
            ("knights", "knight"),
            ("knit", "knit"),
            ("knits", "knit"),
            ("knitted", "knit"),
            ("knitting", "knit"),
            ("knives", "knive"),
            ("knob", "knob"),
            ("knobs", "knob"),
            ("knock", "knock"),
            ("knocked", "knock"),
            ("knocker", "knocker"),
            ("knockers", "knocker"),
            ("knocking", "knock"),
            ("knocks", "knock"),
            ("knopp", "knopp"),
            ("knot", "knot"),
            ("knots", "knot"),
            # Special invariants & irregulars
            ("skis", "ski"),
            ("skies", "sky"),
            ("sky", "sky"),
            ("dying", "die"),
            ("lying", "lie"),
            ("tying", "tie"),
            ("idly", "idl"),
            ("gently", "gentl"),
            ("ugly", "ugli"),
            ("early", "earli"),
            ("only", "onli"),
            ("singly", "singl"),
            ("news", "news"),
            ("atlas", "atlas"),
            ("cosmos", "cosmos"),
            ("bias", "bias"),
            ("andes", "andes"),
            ("inning", "inning"),
            ("outing", "outing"),
            ("canning", "canning"),
            ("herring", "herring"),
            ("earring", "earring"),
            ("proceed", "proceed"),
            ("exceed", "exceed"),
            ("succeed", "succeed"),
            # Step 1a/1b/1c/2/3/4/5 edge cases
            ("running", "run"),
            ("runs", "run"),
            ("hoping", "hope"),
            ("hoped", "hope"),
            ("hopping", "hop"),
            ("hopped", "hop"),
            ("agreed", "agre"),
            ("agree", "agre"),
            ("agreeing", "agre"),
            ("agrees", "agre"),
            ("feed", "feed"),
            ("freed", "freed"),
            ("generative", "generat"),
            ("informative", "inform"),
            ("adoption", "adopt"),
            ("decision", "decis"),
            ("champion", "champion"),
            ("create", "creat"),
            ("created", "creat"),
            ("creating", "creat"),
            ("creation", "creation"),
            ("recreation", "recreat"),
            ("make", "make"),
            ("cease", "ceas"),
            ("fogy", "fogi"),
            ("analogies", "analog"),
            ("ties", "tie"),
            ("cries", "cri"),
            ("cried", "cri"),
            ("crying", "cri"),
            ("gas", "gas"),
            ("this", "this"),
            ("gaps", "gap"),
            ("kiwis", "kiwi"),
            ("communication", "communic"),
            ("communicating", "communic"),
            ("generalization", "general"),
            ("generously", "generous"),
            ("quantization", "quantiz"),
            ("quantized", "quantiz"),
            ("directives", "direct"),
            ("sadly", "sad"),
            ("happily", "happili"),
            ("box", "box"),
            ("boxing", "box"),
            ("snowing", "snow"),
            ("playing", "play"),
            ("axed", "axe"),
            ("yawning", "yawn"),
            ("youth", "youth"),
            ("by", "by"),
            ("say", "say"),
            ("cry", "cri"),
            ("apology", "apolog"),
        ],
    )
    def test_porter2_stem_canonical_vectors(self, word: str, expected: str) -> None:
        assert porter2_stem(word) == expected
        assert porter2_stem(word.upper()) == expected

    def test_porter2_lru_cache_active(self) -> None:
        porter2_stem.cache_clear()
        assert porter2_stem("retrieving") == "retriev"
        assert porter2_stem("retrieving") == "retriev"
        info = porter2_stem.cache_info()
        assert info.maxsize == 65536
        assert info.hits >= 1

    def test_fold_diacritics_ascii_fast_path_and_multilingual(self) -> None:
        assert fold_diacritics("Hello WORLD 2024!") == "hello world 2024!"
        assert fold_diacritics("Φόρος Εισοδήματος ν.5144/2024") == "φοροσ εισοδηματοσ ν.5144/2024"
        assert fold_diacritics("Café Naïve Résumé") == "cafe naive resume"
        assert fold_diacritics("") == ""

    def test_is_code_token_matches_lexbloom_contract(self) -> None:
        for positive in (
            "directive-2024/14",
            "vx-90482-q",
            "kestrel-7741",
            "ν.5144/2024",
            "5144/2024",
            "2016/679",
            "err_404",
            "πολ.1047/2015",
            "αρθρο26",
            "ord2",
        ):
            assert is_code_token(positive), f"Expected code token: {positive}"

        for negative in ("2024", "2026", "1/1/2026", "31.12.2025", "100", "hello", "φοροσ"):
            assert not is_code_token(negative), f"Expected non-code token: {negative}"

    def test_extract_bm25_tokens_codes_subparts_and_stemming(self) -> None:
        txt = "Directive-2024/14 references VX-90482-Q, Kestrel-7741, and ν.5144/2024 while running AI checks."
        w_cnt, c_cnt, doc_len = extract_bm25_tokens(txt)

        # Full exact codes preserved unstemmed in code_counts
        assert c_cnt["directive-2024/14"] == 1
        assert c_cnt["2024/14"] == 1
        assert c_cnt["vx-90482-q"] == 1
        assert c_cnt["kestrel-7741"] == 1
        assert c_cnt["ν.5144/2024"] == 1
        assert c_cnt["5144/2024"] == 1

        # Alphanumeric subparts (len >= 2) emitted into word_counts (stemmed if English word, raw if code/number)
        assert w_cnt["direct"] == 1
        assert w_cnt["2024"] == 2
        assert w_cnt["14"] == 1
        assert w_cnt["vx"] == 1
        assert w_cnt["90482"] == 1
        assert "q" not in w_cnt  # len < 2 skipped
        assert w_cnt["kestrel"] == 1
        assert w_cnt["7741"] == 1
        assert w_cnt["5144"] == 1

        # Plain English stemmed, 2-char kept raw, stopwords excluded
        assert w_cnt["refer"] == 1
        assert w_cnt["run"] == 1
        assert w_cnt["check"] == 1
        assert w_cnt["ai"] == 1
        assert "and" not in w_cnt
        assert "with" not in extract_bm25_tokens("with the system")[0]
        assert doc_len >= 7

    def test_extract_bm25_tokens_greek_spaced_and_cjk(self) -> None:
        w1, c1, _ = extract_bm25_tokens("Βάσει ν. 5144/2024 άρθρο 26 για 2ης κατηγορίας 2")
        w2, c2, _ = extract_bm25_tokens("Βάσει ν.5144/2024 αρθρο26")
        assert "ν.5144/2024" in c1 and "5144/2024" in c1
        assert "ν.5144/2024" in c2 and "5144/2024" in c2
        assert "αρθρο26" in c1 and "αρθρο26" in c2
        assert "ord2" in c1
        assert "κατηγορια2" in c1

        w_cjk, _, dl_cjk = extract_bm25_tokens("自然言語処理の研究")
        assert "自然" in w_cjk
        assert "言語" in w_cjk
        assert "処理" in w_cjk
        assert dl_cjk >= 5

    def test_no_96_token_truncation_cap(self) -> None:
        # Place rare needle past token #500 (well beyond LexBloom's 96-token cap!)
        filler = " ".join(f"padding{i}" for i in range(520))
        doc = f"{filler} Zephyr-9981 platypus"
        w_cnt, c_cnt, doc_len = extract_bm25_tokens(doc)
        assert "zephyr-9981" in c_cnt
        assert "platypus" in w_cnt
        assert doc_len >= 522


# ---------------------------------------------------------------------------
# 2. Zero-Plaintext Hashing & Binary BMW Block Format Verification
# ---------------------------------------------------------------------------

class TestZeroPlaintextAndBMWBinaryLayout:
    def test_hash_token_u64_exact_blake2b_contract(self) -> None:
        key = b"simeron-test-key-0123456789abcdef"
        h_w = _hash_token_u64("kestrel", False, key)
        h_c = _hash_token_u64("kestrel", True, key)
        exp_w = int.from_bytes(hashlib.blake2b(b"W:kestrel", key=key[:64], digest_size=8).digest(), "little")
        exp_c = int.from_bytes(hashlib.blake2b(b"C:kestrel", key=key[:64], digest_size=8).digest(), "little")
        assert h_w == exp_w
        assert h_c == exp_c
        assert h_w != h_c
        assert 0 <= h_w < (1 << 64)

        # Long keys (>64 bytes) slice cleanly to key[:64] without raising
        long_key = b"X" * 128
        assert _hash_token_u64("alpha", False, long_key) == _hash_token_u64("alpha", False, long_key[:64])

    def test_zero_plaintext_leaks_0_of_20_canaries(self) -> None:
        canaries = [
            f"SecretCanaryToken{i:02d}" for i in range(10)
        ] + [
            f"VX-{80000 + i}-Q" for i in range(5)
        ] + [
            f"ΕμπιστευτικοςΚωδικος{i}" for i in range(5)
        ]
        docs = [f"Internal record number {i} containing {c} for compliance verification." for i, c in enumerate(canaries)]
        idx = KeyedBM25(key_salt=b"enterprise-tenant-secret-salt-32b")
        idx.add_batch(docs)

        tensors, meta = idx.export_tensors(omit_salt=True)
        raw_st = st_save_bytes(tensors, metadata={"kbm25_meta": json.dumps(meta)})
        meta_bytes = json.dumps(meta).encode("utf-8")

        leaks = 0
        for c in canaries:
            probes = {
                c.encode("utf-8"),
                c.lower().encode("utf-8"),
                fold_diacritics(c).encode("utf-8"),
                porter2_stem(c.lower()).encode("utf-8") if c.isascii() and c.isalpha() else fold_diacritics(c).encode("utf-8"),
            }
            if any((p in raw_st) or (p in meta_bytes) for p in probes if len(p) >= 4):
                leaks += 1
        assert leaks == 0, f"Detected {leaks}/20 plaintext canary leaks!"

        # Different salts produce disjoint term hashes
        idx_other = KeyedBM25(key_salt=b"completely-different-tenant-salt")
        idx_other.add_batch(docs)
        assert not np.array_equal(idx.term_hashes, idx_other.term_hashes)

    @pytest.mark.parametrize("n_docs_term", [1, 127, 128, 129, 256, 257])
    def test_bmw_128_block_binary_layout_exact_contract(self, n_docs_term: int) -> None:
        # Construct corpus where term "quantum" appears in exactly `n_docs_term` docs with varied TFs
        docs = []
        expected_pairs: list[tuple[int, int]] = []
        for i in range(n_docs_term * 2):
            if i % 2 == 0 and len(expected_pairs) < n_docs_term:
                tf = 1 if (i % 6 == 0) else (3 if (i % 6 == 2) else 300)  # includes >255 cap test!
                docs.append(("quantum " * tf) + f"filler{i}")
                expected_pairs.append((i, min(255, tf)))
            else:
                docs.append(f"unrelated document number {i}")

        salt = b"bmw-layout-test"
        idx = KeyedBM25(key_salt=salt)
        idx.add_batch(docs)

        h_q = _hash_token_u64("quantum", False, salt)
        tidx = int(np.searchsorted(idx.term_hashes, np.uint64(h_q)))
        assert tidx < idx.term_hashes.shape[0] and int(idx.term_hashes[tidx]) == h_q
        assert int(idx.term_df[tidx]) == n_docs_term

        # Manually walk the raw byte layout to assert exact C99 `_fast_cpu.c` contract
        buf = idx.postings.tobytes()
        pos = int(idx.term_offsets[tidx])
        end_off = int(idx.term_offsets[tidx + 1])
        decoded_all: list[tuple[int, int]] = []
        n_blocks = 0
        avgdl = idx.avgdl
        k1_p1 = BM25_K1 + 1.0

        while pos < end_off:
            max_doc_id, max_tf_norm_q8, blk_n_docs, payload_len = _BMW_HDR_STRUCT.unpack_from(buf, pos)
            assert 1 <= blk_n_docs <= BMW_BLOCK_SIZE
            p_start = pos + 8
            p_end = p_start + payload_len
            assert p_end <= end_off
            d_ids, tfs = _decode_bmw_block(buf, p_start, blk_n_docs, p_end)
            assert len(d_ids) == blk_n_docs
            assert d_ids[-1] == max_doc_id

            # Verify max_tf_norm_q8 is a strict upper bound for every posting in this block
            block_ub = (max_tf_norm_q8 / 255.0) * k1_p1
            max_true = 0.0
            for d, tf in zip(d_ids, tfs):
                tn = _bm25_tf_norm(tf, int(idx.dl_u16[d]), avgdl)
                assert tn <= block_ub + 1e-12
                if tn > max_true:
                    max_true = tn
            expected_q8 = min(255, int(math.ceil(255.0 * max_true / k1_p1)))
            assert max_tf_norm_q8 == expected_q8

            decoded_all.extend(zip(d_ids, tfs))
            pos = p_end
            n_blocks += 1

        assert pos == end_off
        assert n_blocks == (n_docs_term + BMW_BLOCK_SIZE - 1) // BMW_BLOCK_SIZE
        assert decoded_all == expected_pairs


# ---------------------------------------------------------------------------
# 3. Exact Block-Max WAND Parity vs Brute-Force Oracle
# ---------------------------------------------------------------------------

class TestBMWExactParityAndRetrieval:
    def _make_synthetic_corpus(self, n_docs: int = 420, seed: int = 42) -> list[str]:
        rng = random.Random(seed)
        vocab = [
            "distributed", "consensus", "raft", "paxos", "sharding", "replication",
            "latency", "throughput", "encryption", "quantization", "retrieval", "embedding",
            "kernel", "memory", "storage", "database", "transaction", "checkpoint",
            "compliance", "regulation", "taxation", "deduction", "invoice", "ledger",
            "quantum", "photonics", "compiler", "pipeline", "telemetry", "anomaly",
        ]
        docs: list[str] = []
        for i in range(n_docs):
            length = rng.randint(15, 70)
            words = [rng.choice(vocab) for _ in range(length)]
            if i == 17:
                words.append("Directive-2024/14")
            if i == 193:
                words.extend(["VX-90482-Q", "Kestrel-7741"])
            if i == 333:
                words.append("ν.5144/2024")
                words.append("άρθρο 26")
            if i % 40 == 0:
                words.extend(["rarealpha", "rarebeta"])
            docs.append(" ".join(words))
        return docs

    def test_bmw_exact_parity_against_bruteforce_oracle(self) -> None:
        docs = self._make_synthetic_corpus(n_docs=420, seed=1337)
        salt = b"parity-test-salt-16b"
        idx = KeyedBM25(key_salt=salt)
        idx.add_batch(docs)

        queries = [
            "distributed consensus latency",
            "Directive-2024/14 compliance",
            "VX-90482-Q Kestrel-7741 encryption",
            "ν.5144/2024 άρθρο 26 taxation",
            "rarealpha rarebeta database",
            "nonexistentxyzzy999 database",
            "completely_oov_term_12345",
            "",
        ]
        sem_ids = np.array([[0, 5, 17, 193, 333, 400] for _ in queries], dtype=np.int64)

        cand_ids, w_norm, c_norm, has_code, q_meta = idx.search_and_score_candidates(
            queries, sem_ids, k_lex=32
        )

        for qi, q in enumerate(queries):
            ref_w, ref_c, ref_hc, ref_meta = _reference_bm25_scores(docs, q, salt)
            assert bool(has_code[qi]) == ref_hc
            assert q_meta[qi]["n_qtoks"] == ref_meta["n_qtoks"]
            assert q_meta[qi]["peak_cov"] == pytest.approx(ref_meta["peak_cov"], abs=1e-5)
            assert q_meta[qi]["rho_lex"] == pytest.approx(ref_meta["rho_lex"], abs=1e-5)
            assert q_meta[qi]["rare_density"] == pytest.approx(ref_meta["rare_density"], abs=1e-5)
            assert q_meta[qi]["bg_w"] == pytest.approx(ref_meta["bg_w"], abs=1e-5)

            valid = cand_ids[qi] >= 0
            cands = cand_ids[qi, valid]
            # Every scored candidate matches brute-force BM25 to float32 precision
            np.testing.assert_allclose(w_norm[qi, valid], ref_w[cands], rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(c_norm[qi, valid], ref_c[cands], rtol=1e-5, atol=1e-5)

            # Top-10 non-zero word matches from oracle must appear in candidate union (for non-code or word queries)
            pos_oracle = np.flatnonzero(ref_w > 0.0)
            if pos_oracle.size > 0 and not ref_hc:
                order = sorted(pos_oracle.tolist(), key=lambda d: (-float(ref_w[d]), d))[:10]
                cand_set = set(cands.tolist())
                for d in order:
                    assert d in cand_set, f"Query {q!r} missed exact top-10 doc {d}"

        # Verify exact code needles are rank #1 in standalone search_batch
        s_b, i_b = idx.search_batch(
            ["Directive-2024/14", "VX-90482-Q", "ν.5144/2024 άρθρο 26"], topk=5
        )
        assert int(i_b[0, 0]) == 17
        assert int(i_b[1, 0]) == 193
        assert int(i_b[2, 0]) == 333
        assert float(s_b[0, 0]) > 0.0

    def test_active_mask_and_tombstones_filtering(self) -> None:
        docs = self._make_synthetic_corpus(n_docs=300, seed=7)
        salt = b"mask-test-salt"
        idx = KeyedBM25(key_salt=salt)
        idx.add_batch(docs)

        rng = np.random.default_rng(123)
        active = rng.random(len(docs)) > 0.5
        active[17] = False
        tombstones = {193, 0, 5}
        eff_mask = active.copy()
        for t in tombstones:
            eff_mask[t] = False

        queries = ["Directive-2024/14 compliance", "distributed consensus latency"]
        sem_ids = np.array([[17, 193, 0, 10, 20], [193, 5, 1, 2, 3]], dtype=np.int64)
        cand_ids, w_norm, c_norm, _, q_meta = idx.search_and_score_candidates(
            queries, sem_ids, k_lex=32, tombstones=tombstones, active_mask=active
        )

        for qi, q in enumerate(queries):
            valid = cand_ids[qi] >= 0
            cands = cand_ids[qi, valid]
            # Zero excluded or tombstoned docs may appear
            for d in cands.tolist():
                assert bool(eff_mask[d]), f"Inactive/tombstoned doc {d} leaked into candidates!"
            ref_w, ref_c, _, ref_meta = _reference_bm25_scores(docs, q, salt, active_mask=eff_mask)
            np.testing.assert_allclose(w_norm[qi, valid], ref_w[cands], rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(c_norm[qi, valid], ref_c[cands], rtol=1e-5, atol=1e-5)
            assert q_meta[qi]["peak_cov"] == pytest.approx(ref_meta["peak_cov"], abs=1e-5)

    def test_empty_index_and_single_doc_edge_cases(self) -> None:
        empty = KeyedBM25()
        c_ids, wn, cn, hc, qm = empty.search_and_score_candidates(["hello world"], np.zeros((1, 0), dtype=np.int64))
        assert c_ids.shape == (1, 0)
        assert wn.shape == (1, 0)
        assert cn.shape == (1, 0)
        assert not bool(hc[0])
        assert qm[0]["peak_cov"] == 0.0

        single = KeyedBM25()
        single.add_batch(["Kestrel-7741 quantum telemetry"])
        c_ids, wn, cn, hc, qm = single.search_and_score_candidates(["Kestrel-7741"], np.array([[0]], dtype=np.int64))
        assert int(c_ids[0, 0]) == 0
        assert bool(hc[0])
        assert float(cn[0, 0]) > 0.5
        assert math.isfinite(qm[0]["rare_density"])


# ---------------------------------------------------------------------------
# 4. Live Mutations (`add_batch`, `update_row`, `erase_row`, `compact`) Parity
# ---------------------------------------------------------------------------

class TestLiveMutationsAndGDPRErasure:
    def test_incremental_add_update_erase_exact_parity_with_compact(self) -> None:
        salt = b"mutation-parity-salt"
        docs_part1 = [f"document {i} alpha consensus network latency" for i in range(160)]
        docs_part1[10] = "zephyrold oldcode-1111 latency"
        docs_part1[42] = "erasedcanary99999 vx-00001-z private payload"
        docs_part2 = [f"incremental doc {i} beta replication throughput Kestrel-7741" for i in range(45)]

        idx = KeyedBM25(key_salt=salt)
        idx.add_batch(docs_part1)          # compacted directly
        idx.add_batch(docs_part2)          # goes to _delta_postings
        idx.update_row(10, "freshupdated directive-2026/88 throughput")
        idx.update_row(170, "freshdelta omegaunique777")
        idx.erase_row(42)                  # compacted row erased
        idx.erase_row(180)                 # delta row erased
        idx.erase_row(42)                  # idempotent second erase

        # Verify GDPR RAM scrubbing on delta erasure
        assert 180 not in idx._doc_terms_delta
        assert int(idx.dl_u16[42]) == 0
        assert int(idx.dl_u16[180]) == 0
        assert idx.n_live == len(docs_part1) + len(docs_part2) - 2

        # Build ground-truth doc list matching the live state
        truth_docs: list[str | None] = list(docs_part1) + list(docs_part2)
        truth_docs[10] = "freshupdated directive-2026/88 throughput"
        truth_docs[170] = "freshdelta omegaunique777"
        truth_docs[42] = None
        truth_docs[180] = None

        queries = [
            "zephyrold oldcode-1111",
            "freshupdated directive-2026/88",
            "erasedcanary99999 vx-00001-z",
            "freshdelta omegaunique777",
            "Kestrel-7741 replication throughput",
            "consensus network latency",
        ]
        sem_ids = np.array([[10, 42, 170, 180, 0, 5] for _ in queries], dtype=np.int64)

        # Evaluate BEFORE compact()
        c_pre, w_pre, cd_pre, hc_pre, qm_pre = idx.search_and_score_candidates(queries, sem_ids, k_lex=32)

        # Erased rows & old superseded tokens must NEVER match
        assert 42 not in c_pre[2].tolist()
        assert 180 not in c_pre[2].tolist()
        assert np.all(w_pre[2] == 0.0) and np.all(cd_pre[2] == 0.0)
        assert np.all(w_pre[0] == 0.0) and np.all(cd_pre[0] == 0.0)

        # Updated compacted & delta rows must be Rank #1 matches
        assert int(c_pre[1, 0]) == 10 and float(cd_pre[1, 0]) > 0.5
        assert 170 in c_pre[3].tolist()

        # Verify exact parity against brute-force oracle BEFORE compact()
        for qi, q in enumerate(queries):
            ref_w, ref_c, ref_hc, ref_meta = _reference_bm25_scores(truth_docs, q, salt)
            valid = c_pre[qi] >= 0
            cands = c_pre[qi, valid]
            assert bool(hc_pre[qi]) == ref_hc
            np.testing.assert_allclose(w_pre[qi, valid], ref_w[cands], rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(cd_pre[qi, valid], ref_c[cands], rtol=1e-5, atol=1e-5)
            assert qm_pre[qi]["peak_cov"] == pytest.approx(ref_meta["peak_cov"], abs=1e-5)
            assert qm_pre[qi]["rho_lex"] == pytest.approx(ref_meta["rho_lex"], abs=1e-5)
            assert qm_pre[qi]["rare_density"] == pytest.approx(ref_meta["rare_density"], abs=1e-5)

        # Now compact() and verify bit-exact parity before vs after compact()!
        idx.compact()
        assert not idx._delta_postings
        assert not idx._doc_terms_delta
        assert idx._n_superseded == 0

        # Unique token from erased doc 42 must be completely purged from compacted term_hashes
        h_erased = _hash_token_u64("vx-00001-z", True, salt)
        assert idx._lookup_term_idx(h_erased) == -1

        c_post, w_post, cd_post, hc_post, qm_post = idx.search_and_score_candidates(queries, sem_ids, k_lex=32)
        np.testing.assert_array_equal(c_pre, c_post)
        np.testing.assert_allclose(w_pre, w_post, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(cd_pre, cd_post, rtol=1e-6, atol=1e-6)
        np.testing.assert_array_equal(hc_pre, hc_post)
        for m1, m2 in zip(qm_pre, qm_post):
            for k in ("peak_cov", "rho_lex", "rare_density", "bg_w", "n_qtoks"):
                assert m1[k] == pytest.approx(m2[k], abs=1e-6)

    def test_avgdl_increase_after_uncompacted_add_preserves_exact_bmw(self) -> None:
        # Short compacted docs (avgdl ~ 3), then huge delta docs raising live avgdl > 50!
        # Verifies ub_scale prevents false pruning in compacted blocks.
        salt = b"avgdl-shift-salt"
        short_docs = [f"alpha beta doc{i}" for i in range(150)]
        short_docs[140] = "alpha alpha alpha targetneedle"
        long_docs = [" ".join(f"longword{j}" for j in range(300)) for _ in range(50)]

        idx = KeyedBM25(key_salt=salt)
        idx.add_batch(short_docs)
        old_avgdl = idx._compacted_avgdl
        idx.add_batch(long_docs)
        assert idx.avgdl > old_avgdl * 10.0

        all_docs: list[str | None] = short_docs + long_docs
        ref_w, _, _, _ = _reference_bm25_scores(all_docs, "alpha targetneedle", salt)
        _, top_i = idx.search_batch(["alpha targetneedle"], topk=5)
        assert int(top_i[0, 0]) == 140
        cand_ids, w_norm, _, _, _ = idx.search_and_score_candidates(
            ["alpha targetneedle"], np.array([[140, 0, 1]], dtype=np.int64), k_lex=16
        )
        valid = cand_ids[0] >= 0
        np.testing.assert_allclose(w_norm[0, valid], ref_w[cand_ids[0, valid]], rtol=1e-5, atol=1e-5)

    def test_out_of_range_update_erase_raises(self) -> None:
        idx = KeyedBM25()
        idx.add_batch(["one doc"])
        with pytest.raises(IndexError):
            idx.update_row(1, "nope")
        with pytest.raises(IndexError):
            idx.erase_row(-1)

    def test_large_doc_id_gap_multibyte_leb128_and_randomized_fuzz_parity(self) -> None:
        # 1. Multi-byte LEB128 varint gap > 20,000 docs
        docs_big = ["common filler text"] * 20_050
        docs_big[0] = "multibytevarintneedle alpha"
        docs_big[20_049] = "multibytevarintneedle multibytevarintneedle beta"
        salt = b"fuzz-multibyte-salt"
        idx_big = KeyedBM25(key_salt=salt)
        idx_big.add_batch(docs_big)
        sc_b, id_b = idx_big.search_batch(["multibytevarintneedle"], topk=5)
        assert id_b[0, :2].tolist() == [20_049, 0]
        assert float(sc_b[0, 0]) > float(sc_b[0, 1]) > 0.0

        # 2. Randomized fuzz parity: 550 docs (>4 BMW blocks), 25 random queries, mutations + mask
        rng = random.Random(2027)
        vocab = [f"term{k}" for k in range(45)]
        docs_p1 = [" ".join(rng.choices(vocab, k=rng.randint(8, 35))) for _ in range(450)]
        docs_p2 = [" ".join(rng.choices(vocab, k=rng.randint(8, 35))) for _ in range(100)]

        idx = KeyedBM25(key_salt=salt)
        idx.add_batch(docs_p1)
        idx.add_batch(docs_p2)
        truth: list[str | None] = list(docs_p1) + list(docs_p2)

        for rid in rng.sample(range(550), 25):
            new_txt = " ".join(rng.choices(vocab, k=rng.randint(5, 25)))
            idx.update_row(rid, new_txt)
            truth[rid] = new_txt
        for rid in rng.sample(range(550), 20):
            idx.erase_row(rid)
            truth[rid] = None

        active = np.array([rng.random() > 0.25 for _ in range(550)], dtype=bool)
        queries = [" ".join(rng.choices(vocab, k=rng.randint(1, 5))) for _ in range(25)]
        sem_ids = np.array([rng.sample(range(550), 12) for _ in queries], dtype=np.int64)

        c_pre, w_pre, _, _, qm_pre = idx.search_and_score_candidates(
            queries, sem_ids, k_lex=16, active_mask=active
        )
        for qi, q in enumerate(queries):
            ref_w, _, _, ref_meta = _reference_bm25_scores(truth, q, salt, active_mask=active)
            valid = c_pre[qi] >= 0
            cands = c_pre[qi, valid]
            np.testing.assert_allclose(w_pre[qi, valid], ref_w[cands], rtol=1e-5, atol=1e-5)
            assert qm_pre[qi]["peak_cov"] == pytest.approx(ref_meta["peak_cov"], abs=1e-5)
            assert qm_pre[qi]["rho_lex"] == pytest.approx(ref_meta["rho_lex"], abs=1e-5)
            assert qm_pre[qi]["bg_w"] == pytest.approx(ref_meta["bg_w"], abs=1e-5)

            # Exact top-16 non-zero docs from oracle must match BMW top-16
            pos_docs = np.flatnonzero(ref_w > 0.0)
            top16_oracle = sorted(pos_docs.tolist(), key=lambda d: (-float(ref_w[d]), d))[:16]
            cand_set = set(cands.tolist())
            for d in top16_oracle:
                assert d in cand_set, f"Fuzz query {qi} ({q!r}) missed exact top-16 doc {d}"

        idx.compact()
        c_post, w_post, _, _, qm_post = idx.search_and_score_candidates(
            queries, sem_ids, k_lex=16, active_mask=active
        )
        np.testing.assert_array_equal(c_pre, c_post)
        np.testing.assert_allclose(w_pre, w_post, rtol=1e-6, atol=1e-6)
        for m1, m2 in zip(qm_pre, qm_post):
            assert m1["peak_cov"] == pytest.approx(m2["peak_cov"], abs=1e-6)
            assert m1["rho_lex"] == pytest.approx(m2["rho_lex"], abs=1e-6)
            assert m1["bg_w"] == pytest.approx(m2["bg_w"], abs=1e-6)


# ---------------------------------------------------------------------------
# 5. Serialization Roundtrip (`state_dict`, `export_tensors`, `from_tensors`) & Security
# ---------------------------------------------------------------------------

class TestSerializationAndSecurity:
    def test_roundtrip_zstd_and_raw_and_post_erase(self) -> None:
        salt = b"roundtrip-key-salt-24bytes"
        docs = [f"Record {i}: distributed consensus ledger Directive-2024/{10 + (i % 20)}" for i in range(260)]
        idx = KeyedBM25(key_salt=salt)
        idx.add_batch(docs[:200])
        idx.add_batch(docs[200:])
        idx.erase_row(15)
        idx.update_row(25, "Custom updated record Kestrel-9999")

        tensors, meta = idx.export_tensors(omit_salt=True)
        assert "salt_hex" not in meta
        assert set(tensors.keys()) <= {
            "kbm25.term_hashes",
            "kbm25.term_offsets",
            "kbm25.term_df",
            "kbm25.dl_u16",
            "kbm25.postings_zstd",
            "kbm25.postings",
            "kbm25.erased_mask",
        }
        assert ("kbm25.postings_zstd" in tensors) != ("kbm25.postings" in tensors)
        if HAS_ZSTD:
            assert "kbm25.postings_zstd" in tensors

        loaded = KeyedBM25.from_tensors(tensors, meta, key_salt=salt)
        assert loaded.n_entries == 260
        assert loaded.n_live == 259
        assert loaded.avgdl == pytest.approx(idx.avgdl, abs=1e-6)

        # Erased row stays erased cleanly even if erased again after reload
        loaded.erase_row(15)
        assert loaded.n_live == 259

        queries = ["Kestrel-9999 updated", "Directive-2024/15 consensus"]
        sem = np.array([[25, 15, 5], [5, 15, 25]], dtype=np.int64)
        r1 = idx.search_and_score_candidates(queries, sem, k_lex=32)
        r2 = loaded.search_and_score_candidates(queries, sem, k_lex=32)
        np.testing.assert_array_equal(r1[0], r2[0])
        np.testing.assert_allclose(r1[1], r2[1], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(r1[2], r2[2], rtol=1e-6, atol=1e-6)

        # Empty index roundtrip
        empty = KeyedBM25(key_salt=salt)
        et, em = empty.export_tensors()
        assert "kbm25.postings" in et
        empty2 = KeyedBM25.from_tensors(et, em, key_salt=salt)
        assert empty2.n_entries == 0 and empty2.vocab_size == 0

    def test_from_tensors_strict_validation_and_zip_bomb_defense(self) -> None:
        idx = KeyedBM25(key_salt=b"sec-salt")
        idx.add_batch([f"security test document {i} alpha beta gamma" for i in range(50)])
        base_t, base_m = idx.export_tensors()

        # 1. Missing required key
        t_miss = {k: v for k, v in base_t.items() if k != "kbm25.term_df"}
        with pytest.raises(SRMSecurityError):
            KeyedBM25.from_tensors(t_miss, base_m)

        # 2. Both raw and zstd postings present
        t_both = dict(base_t)
        t_both["kbm25.postings"] = idx.postings.copy()
        t_both["kbm25.postings_zstd"] = np.zeros(4, dtype=np.uint8)
        with pytest.raises(SRMSecurityError):
            KeyedBM25.from_tensors(t_both, base_m)

        # 3. Unsorted / duplicate term_hashes
        t_unsorted = dict(base_t)
        th = base_t["kbm25.term_hashes"].copy()
        th[0], th[1] = th[1], th[0]
        t_unsorted["kbm25.term_hashes"] = th
        with pytest.raises(SRMSecurityError):
            KeyedBM25.from_tensors(t_unsorted, base_m)

        t_dup = dict(base_t)
        th_d = base_t["kbm25.term_hashes"].copy()
        th_d[1] = th_d[0]
        t_dup["kbm25.term_hashes"] = th_d
        with pytest.raises(SRMSecurityError):
            KeyedBM25.from_tensors(t_dup, base_m)

        # 4. Non-monotonic term_offsets
        t_off = dict(base_t)
        to = base_t["kbm25.term_offsets"].copy()
        to[2] = to[1] - 1
        t_off["kbm25.term_offsets"] = to
        with pytest.raises(SRMSecurityError):
            KeyedBM25.from_tensors(t_off, base_m)

        # 5. dl_u16 length != meta["n_entries"]
        m_bad_n = dict(base_m, n_entries=999)
        with pytest.raises(SRMSecurityError):
            KeyedBM25.from_tensors(base_t, m_bad_n)

        # 6. Wrong dtype
        t_dtype = dict(base_t)
        t_dtype["kbm25.dl_u16"] = base_t["kbm25.dl_u16"].astype(np.int32)
        with pytest.raises(SRMSecurityError):
            KeyedBM25.from_tensors(t_dtype, base_m)

        # 7. Zstd zip-bombs (framed, unknown-size, multi-frame, and forged huge offset)
        if HAS_ZSTD:
            import zstandard as zstd

            # 7a. Framed zstd expanding to 10 MiB when expected_bytes is small
            bomb_framed = zstd.ZstdCompressor(level=3).compress(b"\x00" * (10 * 1024 * 1024))
            t_b1 = {k: v for k, v in base_t.items() if k != "kbm25.postings"}
            t_b1["kbm25.postings_zstd"] = np.frombuffer(bomb_framed, dtype=np.uint8).copy()
            with pytest.raises(SRMSecurityError):
                KeyedBM25.from_tensors(t_b1, base_m)

            # 7b. Streaming unknown-content-size zstd bomb
            bomb_nosize = zstd.ZstdCompressor(level=3, write_content_size=False).compress(b"\x00" * (2 * 1024 * 1024))
            t_b2 = dict(t_b1)
            t_b2["kbm25.postings_zstd"] = np.frombuffer(bomb_nosize, dtype=np.uint8).copy()
            with pytest.raises(SRMSecurityError):
                KeyedBM25.from_tensors(t_b2, base_m)

            # 7c. Multi-frame zstd bomb
            small_frame = zstd.ZstdCompressor(level=3).compress(b"\x00" * (int(base_t["kbm25.term_offsets"][-1]) // 2 + 16))
            t_b3 = dict(t_b1)
            t_b3["kbm25.postings_zstd"] = np.frombuffer(small_frame * 3, dtype=np.uint8).copy()
            with pytest.raises(SRMSecurityError):
                KeyedBM25.from_tensors(t_b3, base_m)

            # 7d. Forged huge term_offsets[-1] exceeding exact upper bound from term_df
            t_forged = dict(t_b1)
            to_big = base_t["kbm25.term_offsets"].copy()
            to_big[-1] = np.uint64(500_000_000)
            t_forged["kbm25.term_offsets"] = to_big
            m_forged = dict(base_m, postings_nbytes=500_000_000)
            with pytest.raises(SRMSecurityError):
                KeyedBM25.from_tensors(t_forged, m_forged)


# ---------------------------------------------------------------------------
# 6. C99 `_simd_cpu` Hook Dispatch & `prepare_query` Contract
# ---------------------------------------------------------------------------

class TestC99HookAndPrepareQuery:
    def test_prepare_query_contract(self) -> None:
        idx = KeyedBM25(key_salt=b"prep-salt")
        w_h, c_h, has_code, n_q = idx.prepare_query("Directive-2024/14 running running checks")
        assert w_h.dtype == np.uint64 and w_h.ndim == 1
        assert c_h.dtype == np.uint64 and c_h.ndim == 1
        assert len(set(w_h.tolist())) == w_h.size  # deduplicated
        assert len(set(c_h.tolist())) == c_h.size
        assert has_code is True
        assert n_q >= 3

        w2, c2, hc2, nq2 = idx.prepare_query("plain semantic query")
        assert hc2 is False and c2.size == 0 and w2.size == 3 and nq2 == 3

    def test_c99_simd_hooks_invoked_when_available(self, monkeypatch: pytest.MonkeyPatch) -> None:
        idx = KeyedBM25(key_salt=b"hook-salt")
        idx.add_batch(["alpha beta gamma", "delta epsilon zeta", "alpha epsilon"])

        calls = {"bmw": 0, "score": 0}

        def fake_bmw(
            term_hashes, term_offsets, term_df, postings, dl_u16, n_live, avgdl,
            q_hashes, q_weights, topk, active_mask=None, build_avgdl=0.0
        ):
            calls["bmw"] += 1
            assert term_hashes.dtype == np.uint64
            assert postings.dtype == np.uint8
            assert q_hashes.dtype == np.uint64
            assert q_weights.dtype == np.float32
            return (
                np.array([2.5], dtype=np.float32),
                np.array([0], dtype=np.int64),
                np.ones(q_hashes.shape[0], dtype=np.float32),
            )

        def fake_score(
            term_hashes, term_offsets, term_df, postings, dl_u16, n_live, avgdl,
            q_hashes, q_weights, cand_ids
        ):
            calls["score"] += 1
            assert cand_ids.dtype == np.int64
            assert q_weights.dtype == np.float32
            return np.full(cand_ids.shape[0], 0.5, dtype=np.float32)

        monkeypatch.setattr(_simd_cpu, "kbm25_bmw_search", fake_bmw, raising=False)
        monkeypatch.setattr(_simd_cpu, "kbm25_score_candidates", fake_score, raising=False)

        c_ids, wn, _, _, _ = idx.search_and_score_candidates(
            ["alpha"], np.array([[1, 2]], dtype=np.int64), k_lex=8
        )
        assert calls["bmw"] == 1
        assert calls["score"] == 1
        assert 0 in c_ids[0].tolist()
        assert np.all(np.isfinite(wn))


# ---------------------------------------------------------------------------
# 7. Universal Zero-Tuning Fusion (`fuse_qsg_cc`) Exact Formula & Invariants
# ---------------------------------------------------------------------------

class TestFuseQSGCC:
    def test_fuse_qsg_cc_exact_formula_values(self) -> None:
        s_sem = np.array([0.80, 0.78, 0.75, 0.72, 0.70, 0.68, 0.65, 0.60], dtype=np.float32)
        tb = np.array([0.00, 1.05, 0.20, 0.15, 0.10, 0.05, 0.02, 0.00], dtype=np.float32)
        tc = np.array([0.00, 1.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00], dtype=np.float32)
        q_meta = {"peak_cov": 1.05, "rho_lex": 0.90, "rare_density": 0.80, "n_qtoks": 3, "bg_w": 0.02}

        got = fuse_qsg_cc(s_sem, tb, tc, has_code=True, q_meta=q_meta)

        # Manual exact formula check
        sigma_sem = max(float(np.std(s_sem)), 0.02)
        span_sem = max(float(np.max(s_sem) - np.percentile(s_sem, 10)), sigma_sem)
        p_cov = min(1.5, max(0.0, 1.05))
        g_q = min(1.0, max(0.0, p_cov * 0.90 * 0.80))
        lam_q = 0.25 + 2.50 * g_q
        cov_dom = np.clip((tb - 0.45) / 0.20, 0.0, 1.0)
        exc_dom = np.clip((tb - 0.02 - 0.35) / 0.25, 0.0, 1.0)
        dom = 1.25 * span_sem * cov_dom * exc_dom
        expected = s_sem + sigma_sem * (lam_q * tb + 1.80 * tc) + dom

        np.testing.assert_allclose(got, expected.astype(np.float32), rtol=1e-5, atol=1e-5)
        # Needle at index 1 must beat semantic leader at index 0
        assert int(np.argmax(got)) == 1
        # Single-token query must suppress outlier dominance boost
        got_1tok = fuse_qsg_cc(
            s_sem, tb, np.zeros_like(tc), has_code=False,
            q_meta={"peak_cov": 1.05, "rho_lex": 0.90, "rare_density": 0.80, "n_qtoks": 1, "bg_w": 0.02},
        )
        assert float(got_1tok[1]) == pytest.approx(float(s_sem[1] + sigma_sem * lam_q * tb[1]), abs=1e-5)
        # Zero negative penalties on non-matching docs (indices 0 and 7)
        assert float(got[0]) == pytest.approx(float(s_sem[0]), abs=1e-6)
        assert float(got[7]) == pytest.approx(float(s_sem[7]), abs=1e-6)

    def test_fuse_qsg_cc_preserves_semantic_order_on_diffuse_common_query(self) -> None:
        # Diffuse common query: many docs share moderate tb (~0.5), low rho_lex, low rare_density
        s_sem = np.linspace(0.90, 0.50, 20, dtype=np.float32)
        tb = np.full(20, 0.50, dtype=np.float32)
        tb[5] = 0.55  # slightly higher lexical match on a semantically weaker doc
        tc = np.zeros(20, dtype=np.float32)
        q_meta = {"peak_cov": 0.55, "rho_lex": 0.05, "rare_density": 0.10, "n_qtoks": 4, "bg_w": 0.50}

        got = fuse_qsg_cc(s_sem, tb, tc, has_code=False, q_meta=q_meta)
        # Semantic rank #1 remains rank #1 (zero outlier dominance boost, minimal lam_q ~ 0.25)
        assert int(np.argmax(got)) == 0
        assert np.all(got >= s_sem - 1e-6)

    def test_fuse_qsg_cc_nan_inf_safety_and_empty(self) -> None:
        s_sem = np.array([np.nan, np.inf, -np.inf, 0.5, 0.4, 0.3], dtype=np.float32)
        tb = np.array([np.nan, -1.0, 0.8, np.inf, 0.0, 0.9], dtype=np.float32)
        tc = np.array([0.0, np.nan, 0.0, 0.0, -5.0, 1.0], dtype=np.float32)
        q_meta = {"peak_cov": float("nan"), "rho_lex": float("inf"), "rare_density": float("nan"), "bg_w": float("nan")}

        got = fuse_qsg_cc(s_sem, tb, tc, has_code=True, q_meta=q_meta)
        assert got.dtype == np.float32
        assert got.shape == (6,)
        assert np.all(np.isfinite(got))
        # No negative boost on doc 4 (`tb=0, tc=-5 -> clamped 0`)
        assert float(got[4]) == pytest.approx(0.4, abs=1e-6)

        # Empty input
        empty = fuse_qsg_cc(np.zeros(0), np.zeros(0), np.zeros(0), has_code=False)
        assert empty.shape == (0,) and empty.dtype == np.float32
