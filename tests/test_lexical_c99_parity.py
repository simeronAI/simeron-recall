"""Bit-exact parity & determinism test suite for the C99 multi-threaded lexical engine.

Verifies 100.000% bit-exact parity between C99 `_fast_cpu_lexical.h` kernels
(`kbm25_build_batch`, `kbm25_tokenize_batch`, `kbm25_compact_merge`, `lexbloom_encode_batch`)
and pure-Python `KeyedBM25` / `ZeroPlaintextLexBloom` implementations across:
  - Real `artifacts_ready/wiki_50k_zstd.srm` corpus (5,000 passages by default; all 50,000 when
    `SIMERON_TEST_FULL_WIKI_50K=1` is set).
  - Greek legal statutes, spaced prefixes, regex backtracking, ordinals, classes, and stopwords.
  - CJK ideograph/Kana bigrams, single-character CJK runs, and mixed CJK/code tokens.
  - RFC 7693 BLAKE2b edge cases (key_len 0..64, 128-byte & 256-byte exact block boundaries).
  - Tricky boundary cases: embedded `\\x00`, 200KB single-word token, >262,144-char docs,
    >8,192 unique-term docs, `aed`, `a-b`, `the-and`, `km²`, `1/2.2024`, `123456/2024`,
    `foo--bar`, `tf > 255`, non-`str` fallback, `compact()` parity, `LexBloom` parity, and
    `1T == 4T == 8T` bit-for-bit determinism.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
import struct
import subprocess
from typing import Any

import numpy as np
import pytest

from simeron_recall import _simd_cpu
from simeron_recall.keyed_bm25 import (
    BM25_B,
    BM25_K1,
    KeyedBM25,
    _STOPWORDS,
    _hash_token_u64,
    fold_diacritics,
)
from simeron_recall.lexbloom import (
    ZeroPlaintextLexBloom,
    _build_bmp_luts,
    _get_bmp_luts,
    _hash_token_k4,
)
from simeron_recall.serialization import SRMSecurityError

try:
    import zstandard as _zstd
except ImportError:
    _zstd = None  # type: ignore[assignment]

_REPO_ROOT = Path(__file__).resolve().parent.parent
_WIKI_SRM_PATH = _REPO_ROOT / "artifacts_ready" / "wiki_50k_zstd.srm"

_HAS_C99_LEXICAL = bool(
    getattr(_simd_cpu, "HAS_NATIVE_SIMD", False)
    and hasattr(_simd_cpu, "kbm25_build_batch")
    and hasattr(_simd_cpu, "kbm25_tokenize_batch")
    and hasattr(_simd_cpu, "kbm25_compact_merge")
    and hasattr(_simd_cpu, "lexbloom_encode_batch")
)

_SKIP_NO_C99 = pytest.mark.skipif(
    not _HAS_C99_LEXICAL,
    reason="C99 lexical hooks not yet wired in simeron_recall._simd_cpu",
)


def _as_arr(obj: Any, dtype: Any) -> np.ndarray:
    if isinstance(obj, (bytes, bytearray, memoryview)):
        return np.frombuffer(obj, dtype=dtype).copy()
    return np.ascontiguousarray(obj, dtype=dtype)


def _build_kbm25_python(
    docs: list[Any],
    *,
    salt: bytes,
    k1: float = BM25_K1,
    b: float = BM25_B,
    max_doc_tokens: int = 4096,
) -> KeyedBM25:
    """Build a reference KeyedBM25 strictly through the pure-Python path."""
    prev = _simd_cpu.HAS_NATIVE_SIMD
    try:
        _simd_cpu.HAS_NATIVE_SIMD = False
        idx = KeyedBM25(key_salt=salt, k1=k1, b=b, max_doc_tokens=max_doc_tokens)
        idx.add_batch(docs)
        return idx
    finally:
        _simd_cpu.HAS_NATIVE_SIMD = prev


def _build_lexbloom_python(
    docs: list[Any],
    *,
    salt: bytes,
    n_bits: int = 1024,
) -> ZeroPlaintextLexBloom:
    """Build a reference ZeroPlaintextLexBloom strictly through the pure-Python path."""
    prev = _simd_cpu.HAS_NATIVE_SIMD
    try:
        _simd_cpu.HAS_NATIVE_SIMD = False
        lb = ZeroPlaintextLexBloom(n_bits=n_bits, salt=salt)
        lb.add_batch(docs)
        return lb
    finally:
        _simd_cpu.HAS_NATIVE_SIMD = prev


def _assert_kbm25_bit_exact(actual: KeyedBM25, expected: KeyedBM25, label: str = "") -> None:
    pfx = f"[{label}] " if label else ""
    assert actual.n_entries == expected.n_entries, f"{pfx}n_entries mismatch"
    assert actual._total_dl == expected._total_dl, f"{pfx}total_dl mismatch: {actual._total_dl} vs {expected._total_dl}"
    assert np.array_equal(actual.dl_u16, expected.dl_u16), f"{pfx}dl_u16 mismatch"
    assert np.array_equal(actual.term_hashes, expected.term_hashes), f"{pfx}term_hashes mismatch"
    assert np.array_equal(actual.term_offsets, expected.term_offsets), f"{pfx}term_offsets mismatch"
    assert np.array_equal(actual.term_df, expected.term_df), f"{pfx}term_df mismatch"
    assert np.array_equal(actual.postings, expected.postings), f"{pfx}postings bytes mismatch"


def _load_wiki_passages(limit: int | None = None) -> list[str]:
    """Load real passages from `artifacts_ready/wiki_50k_zstd.srm` (zstandard or `zstd` CLI)."""
    if not _WIKI_SRM_PATH.exists():
        pytest.skip(f"Wiki archive not found at {_WIKI_SRM_PATH}")
    from safetensors import safe_open

    with safe_open(str(_WIKI_SRM_PATH), framework="numpy") as f:
        blob = f.get_tensor("vault.blob").tobytes()
        offsets = f.get_tensor("vault.offsets")

    docs: list[str] = []
    if _zstd is not None:
        dctx = _zstd.ZstdDecompressor()
        n_buckets = int(offsets.shape[0]) - 1
        for bi in range(n_buckets):
            raw = dctx.decompress(blob[int(offsets[bi]) : int(offsets[bi + 1])])
            pos = 0
            (n_slots,) = struct.unpack_from("<I", raw, pos)
            pos += 4
            for _ in range(n_slots):
                (slen,) = struct.unpack_from("<i", raw, pos)
                pos += 4
                if slen == -1:
                    docs.append("")
                else:
                    docs.append(raw[pos : pos + slen].decode("utf-8"))
                    pos += slen
            if limit is not None and len(docs) >= limit:
                break
    elif shutil.which("zstd") is not None:
        raw_all = subprocess.run(["zstd", "-dc"], input=blob, capture_output=True, check=True).stdout
        pos = 0
        raw_len = len(raw_all)
        while pos < raw_len:
            (n_slots,) = struct.unpack_from("<I", raw_all, pos)
            pos += 4
            for _ in range(n_slots):
                (slen,) = struct.unpack_from("<i", raw_all, pos)
                pos += 4
                if slen == -1:
                    docs.append("")
                else:
                    docs.append(raw_all[pos : pos + slen].decode("utf-8"))
                    pos += slen
    else:
        pytest.skip("Neither `zstandard` Python package nor `zstd` CLI available to decompress wiki_50k_zstd.srm")

    if limit is not None and len(docs) > limit:
        # Take a diverse mix (first 80% contiguous + 20% strided across the full 50k archive)
        n_head = (limit * 4) // 5
        n_tail = limit - n_head
        rem = docs[n_head:]
        step = max(1, len(rem) // max(1, n_tail))
        docs = docs[:n_head] + rem[::step][:n_tail]
    return docs


# ---------------------------------------------------------------------------
# 1. BMP LUT Mathematical Invariants (Always Runs Even Without C Extension)
# ---------------------------------------------------------------------------

class TestBMPLutInvariants:
    def test_bmp_lut_exact_shapes_and_folding_equivalence(self) -> None:
        fold_u16, flags_u8 = _build_bmp_luts()
        assert fold_u16.shape == (65536,) and fold_u16.dtype == np.uint16
        assert flags_u8.shape == (65536,) and flags_u8.dtype == np.uint8

        # Surrogates and multi-char decompositions must map to fallback sentinel 0xFFFF
        for cp in (0xD800, 0xDFFF, 0xFFFE, 0xFFFF, ord("한")):
            assert int(fold_u16[cp]) == 0xFFFF

        # Combining acute accent (Mn) maps to drop sentinel 0xFFFE
        assert int(fold_u16[0x0301]) == 0xFFFE

        # Greek final sigma & accented Greek fold to unaccented sigma/letters
        assert int(fold_u16[ord("ς")]) == ord("σ")
        assert int(fold_u16[ord("Σ")]) == ord("σ")
        assert int(fold_u16[ord("ό")]) == ord("ο")
        assert int(fold_u16[ord("Ά")]) == ord("α")

        # Superscript '²' (km²): WORD=1, DIGIT=1, RE_DIGIT=0, ALPHA=0
        fl_sq = int(flags_u8[ord("²")])
        assert (fl_sq & 0x01) != 0  # [^\W_]
        assert (fl_sq & 0x04) != 0  # isdigit()
        assert (fl_sq & 0x10) == 0  # \d
        assert (fl_sq & 0x08) == 0  # isalpha()

        # Verify fold_u16 matches fold_diacritics on every non-fallback BMP codepoint
        for cp in range(65536):
            f = int(fold_u16[cp])
            if f == 0xFFFF:
                continue
            expected = fold_diacritics(chr(cp))
            if f == 0xFFFE:
                assert expected == ""
            else:
                assert expected == chr(f)

        # Cached accessor returns the exact same objects
        c1 = _get_bmp_luts()
        c2 = _get_bmp_luts()
        assert c1[0] is c2[0] and c1[1] is c2[1]


# ---------------------------------------------------------------------------
# 2. RFC 7693 BLAKE2b Parity Across Key Lengths & 128B/256B Block Boundaries
# ---------------------------------------------------------------------------

@_SKIP_NO_C99
class TestRFC7693Blake2bParity:
    @pytest.mark.parametrize("key_len", [0, 1, 7, 16, 32, 64])
    def test_blake2b_key_lengths_and_exact_block_multiples(self, key_len: int) -> None:
        salt = bytes((i * 19 + 5) & 0xFF for i in range(key_len))
        # Craft tokens whose UTF-8 byte lengths (both raw and with b"W:" / b"C:") hit 127, 128, 129, 255, 256, 257
        docs = [
            "ab",
            "x1" * 62 + "z",          # 125B raw -> 127B with W:
            "x1" * 63,                # 126B raw -> 128B with W: (exact 128B multiple!)
            "x1" * 63 + "z",          # 127B raw -> 129B with W:
            "x1" * 64,                # 128B raw (exact 128B multiple for LexBloom!)
            "x1" * 64 + "z",          # 129B raw
            "x1" * 127,               # 254B raw -> 256B with W: (exact 256B multiple!)
            "x1" * 128,               # 256B raw (exact 256B multiple for LexBloom!)
            "x1" * 128 + "z",         # 257B raw
            "α1" * 63,                # multi-byte UTF-8 Greek code token
            "q" * 126,                # 126-char ASCII word -> Porter2 + exact 128B boundary
        ]

        # KeyedBM25 C99 vs Python
        py_kb = _build_kbm25_python(docs, salt=salt)
        c_kb = KeyedBM25(key_salt=salt)
        c_kb.add_batch(docs)
        _assert_kbm25_bit_exact(c_kb, py_kb, label=f"blake2b_klen={key_len}")

        # Verify against Python hashlib.blake2b directly for a 128B-multiple token
        tok_126 = "x1" * 63
        expected_w = int.from_bytes(
            hashlib.blake2b(b"W:" + tok_126.encode("utf-8"), key=salt, digest_size=8).digest(),
            "little",
        )
        expected_c = int.from_bytes(
            hashlib.blake2b(b"C:" + tok_126.encode("utf-8"), key=salt, digest_size=8).digest(),
            "little",
        )
        assert expected_w in set(c_kb.term_hashes.tolist())
        assert expected_c in set(c_kb.term_hashes.tolist())
        assert _hash_token_u64(tok_126, False, salt) == expected_w

        # LexBloom C99 vs Python
        py_lb = _build_lexbloom_python(docs, salt=salt, n_bits=1024)
        c_lb = ZeroPlaintextLexBloom(n_bits=1024, salt=salt)
        c_lb.add_batch(docs)
        assert np.array_equal(c_lb.packed_np, py_lb.packed_np)

        # Spot-check LexBloom 128B-multiple token against hashlib.blake2b(digest_size=16)
        tok_128 = "x1" * 64
        bits = _hash_token_k4(tok_128, 1024, salt)
        row_idx = docs.index(tok_128)
        for bit in bits:
            assert (int(c_lb.packed_np[row_idx, bit >> 3]) & (1 << (bit & 7))) != 0


# ---------------------------------------------------------------------------
# 3. Exhaustive Edge Cases, Greek Statutes, CJK, Porter2, Fallbacks
# ---------------------------------------------------------------------------

@_SKIP_NO_C99
class TestLexicalEdgeCasesParity:
    def _build_adversarial_corpus(self) -> list[Any]:
        all_sw = " ".join(sorted(_STOPWORDS))
        return [
            "",
            "    \t\n\r  ",
            "a",
            all_sw,
            "aed",
            "aed-b",
            "a-b",
            "the-and",
            "the_and",
            "km²",
            "Surface area is 125 km² across Athens.",
            "1/2.2024",
            "12/31/2024 and 1.2.1999 and 01/02/2025",
            "123456/2024",
            "2024/123456",
            "12345/2024/999",
            "1999/12/2024",
            "1999/12345678/2024",
            "foo--bar",
            "foo---bar__baz//qux..quux",
            "foo\x00bar\x001234/2024\x00ν. 5144/2024",
            ("quantum " * 300) + "tail",                       # tf > 255 saturation
            ("x" * 200_000) + " trailing_after_200kb",         # 200KB single-word token -> fallback
            ("a" * 240) + " " + ("b" * 241),                   # exact 240 vs 241 Porter2 boundary
            ("alpha " * 45_000) + "needle_past_262144",        # >262,144-char doc clamp
            ("beta " * 14_000) + "needle_past_65536",          # >65,536-char LexBloom clamp
            ("gamma " * 45_000) + "🚀_emoji_past_262144",      # 4-byte char AFTER 262,144 clamp!
            "Emoji 🚀 before clamp triggers clean fallback!",
            "Hangul 한국어 decomposes to Jamo -> fallback cleanly",
            "Café Naïve Résumé — smart ‘quotes’ “double” – en-dash",
            "Combining marks e\u0301 and Greek α\u0301 strip Mn cleanly",
            # Greek legal statutes, spaced prefixes, regex backtracking, ordinals, classes
            "Βάσει ν. 5144/2024 άρθρο 26α για 2ης κατηγορίας 2α παρ. 3β κλιμακίου 1",
            "ν. 5144-2024αβ ν. 5144.2024_x ν. 5144-abc ν. 5144_2024 ν. 5144αβ ν. 5144-2024α αρθρο. 12-34αβ",
            "παρ 12α παραγρ. 3β παρ. 123 παρ. 12αβ α 123 α. 123/45β αβ 123 ε 456 πολ 1047/2015 δεδ 999 φεκ 12/2024 κυα 1 πδ 2",
            "1ος 1ης 1η 1ο 1ον 1ου 1οι 1ες 1ων 1α 12ης 99ος 123η",
            "ν. 5",                                            # total==0 with non-empty c_cnt -> dl=1
            # CJK bigrams, single-char CJK, mixed CJK + ASCII/code
            "日本語abc-123/2024漢字 自然言語処理の研究 日 a日b 日本語 123日456",
            "東京・大阪—2024/1689_テスト",
            # Delimiter / short token / Porter2 special & step edge cases
            "a-1 1-2 1.2 ab_cd a.b x-y-z hello-world",
            "agreed agree agreeing agrees feed freed creation recreation generously communicating arsenal apology",
            "skis skies dying lying tying idly gently ugly early only singly sky news howe atlas cosmos bias andes",
            "inning outing canning herring earring proceed exceed succeed running hoping hopping sizing blizing ating",
            "consign consigned consigning consignment consistency consolidate consolidation knackeries",
            "Directive-2024/14 references VX-90482-Q, Kestrel-7741, and ν.5144/2024 while running AI checks.",
            # Dense Greek ordinals (stresses chunk slab over-allocation / retry path)
            " ".join(f"{(i % 99) + 1}η {(i % 99) + 1}α" for i in range(400)),
        ]

    def test_kbm25_and_lexbloom_edge_cases_bit_exact(self) -> None:
        docs = self._build_adversarial_corpus()
        salt = b"adversarial-edge-salt-v1"

        py_kb = _build_kbm25_python(docs, salt=salt)
        c_kb = KeyedBM25(key_salt=salt)
        c_kb.add_batch(docs)
        _assert_kbm25_bit_exact(c_kb, py_kb, label="edge_cases_kbm25")

        for n_bits in (256, 512, 1024, 2048):
            py_lb = _build_lexbloom_python(docs, salt=salt, n_bits=n_bits)
            c_lb = ZeroPlaintextLexBloom(n_bits=n_bits, salt=salt)
            c_lb.add_batch(docs)
            assert np.array_equal(c_lb.packed_np, py_lb.packed_np), f"LexBloom mismatch n_bits={n_bits}"

    def test_non_str_and_over_8192_unique_tokens_fallback(self) -> None:
        huge_unique = " ".join(f"uniqtok{i}" for i in range(9500))
        docs: list[Any] = [None, "normal ascii document", huge_unique, ""]
        salt = b"fallback-overflow-salt"

        py_kb = _build_kbm25_python(docs, salt=salt, max_doc_tokens=16384)
        c_kb = KeyedBM25(key_salt=salt, max_doc_tokens=16384)
        c_kb.add_batch(docs)
        _assert_kbm25_bit_exact(c_kb, py_kb, label="non_str_and_9500_unique")

        py_lb = _build_lexbloom_python(docs, salt=salt, n_bits=1024)
        c_lb = ZeroPlaintextLexBloom(n_bits=1024, salt=salt)
        c_lb.add_batch(docs)
        assert np.array_equal(c_lb.packed_np, py_lb.packed_np)

    def test_pure_ascii_batch_works_without_bmp_lut(self) -> None:
        docs = [f"document {i} testing pure ascii fast path running checks 2024/14" for i in range(200)]
        salt = b"pure-ascii-salt"
        ref = _build_kbm25_python(docs, salt=salt)
        th_b, to_b, df_b, po_b, dl_b, td = _simd_cpu.kbm25_build_batch(
            docs, salt, BM25_K1, BM25_B, 4096, None, None, ref._hash_doc_tokens
        )
        assert np.array_equal(_as_arr(th_b, np.uint64), ref.term_hashes)
        assert np.array_equal(_as_arr(to_b, np.uint64), ref.term_offsets)
        assert np.array_equal(_as_arr(df_b, np.uint32), ref.term_df)
        assert np.array_equal(_as_arr(po_b, np.uint8), ref.postings)
        assert np.array_equal(_as_arr(dl_b, np.uint16), ref.dl_u16)
        assert int(td) == ref._total_dl

        lb_ref = _build_lexbloom_python(docs, salt=salt, n_bits=1024)
        lb_raw = _simd_cpu.lexbloom_encode_batch(docs, salt, 1024, 96, None, None, lb_ref._encode_one_np_nocache)
        assert np.array_equal(_as_arr(lb_raw, np.uint8).reshape(len(docs), 128), lb_ref.packed_np)


# ---------------------------------------------------------------------------
# 4. Incremental Tokenize + Compact Merge Parity & Thread Determinism
# ---------------------------------------------------------------------------

@_SKIP_NO_C99
class TestCompactAndDeterminismParity:
    @pytest.mark.parametrize("k1,b", [(1.2, 0.75), (1.5, 0.60), (0.0, 0.0)])
    def test_incremental_update_erase_and_compact_bit_exact(self, k1: float, b: float) -> None:
        docs_a = [
            f"Passage {i} about quantum mechanics ν. 5144/2024 km² " + ("sharedterm " if i % 2 == 0 else "")
            for i in range(320)
        ]
        docs_b = [
            f"Incremental {i} Directive-2024/14 日本語テスト " + ("sharedterm " * (1 + (i % 5)))
            for i in range(180)
        ]
        salt = b"compact-parity-salt"

        # Pure-Python reference
        prev = _simd_cpu.HAS_NATIVE_SIMD
        try:
            _simd_cpu.HAS_NATIVE_SIMD = False
            py_idx = KeyedBM25(key_salt=salt, k1=k1, b=b)
            py_idx.add_batch(docs_a)
            py_idx.add_batch(docs_b)
            for rid in range(0, 320, 7):
                py_idx.update_row(rid, f"Rewritten {rid} with Kestrel-7741 and sharedterm")
            for rid in range(3, 320, 11):
                py_idx.erase_row(rid)
            for rid in range(320, 500, 13):
                py_idx.erase_row(rid)
            py_idx.compact()
        finally:
            _simd_cpu.HAS_NATIVE_SIMD = prev

        # Native C99 path (build_batch + tokenize_batch + compact_merge)
        c_idx = KeyedBM25(key_salt=salt, k1=k1, b=b)
        c_idx.add_batch(docs_a)
        c_idx.add_batch(docs_b)
        for rid in range(0, 320, 7):
            c_idx.update_row(rid, f"Rewritten {rid} with Kestrel-7741 and sharedterm")
        for rid in range(3, 320, 11):
            c_idx.erase_row(rid)
        for rid in range(320, 500, 13):
            c_idx.erase_row(rid)
        c_idx.compact()

        _assert_kbm25_bit_exact(c_idx, py_idx, label=f"compact_k1={k1}_b={b}")

        # Erase every remaining row and compact -> empty index bit-exact
        for rid in range(c_idx.n_entries):
            c_idx.erase_row(rid)
        c_idx.compact()
        assert c_idx.term_hashes.shape == (0,)
        assert c_idx.term_offsets.shape == (1,) and int(c_idx.term_offsets[0]) == 0
        assert c_idx.term_df.shape == (0,)
        assert c_idx.postings.shape == (0,)

    def test_compact_merge_rejects_corrupted_bmw_postings(self) -> None:
        idx = KeyedBM25(key_salt=b"corrupt-test")
        idx.add_batch(["hello world alpha", "hello beta gamma"])
        idx.add_batch(["delta doc"])
        # Corrupt postings length/header so compact_merge fails closed
        idx.postings = np.zeros(3, dtype=np.uint8)
        idx._postings_mv = memoryview(idx.postings).cast("B")
        with pytest.raises(SRMSecurityError):
            idx.compact()

    def test_1t_4t_8t_bit_exact_determinism(self) -> None:
        base_docs = [
            "Directive-2024/14 VX-90482-Q ν. 5144/2024 άρθρο 26α 2ης κατηγορίας 2",
            "Surface 125 km² 1/2.2024 123456/2024 foo--bar aed a-b the-and",
            "日本語abc-123/2024漢字 自然言語処理の研究 Emoji 🚀 fallback",
            "Café Naïve Résumé — smart ‘quotes’ running checks agreed creation",
        ]
        docs = [f"{base_docs[i % len(base_docs)]} docnum{i}" for i in range(600)]
        salt = b"determinism-1t-4t-8t"
        fold_u16, flags_u8 = _get_bmp_luts()
        ref = _build_kbm25_python(docs[:4], salt=salt)
        lb_ref = _build_lexbloom_python(docs[:4], salt=salt, n_bits=1024)

        prev_t = _simd_cpu.get_num_threads()
        try:
            snapshots: dict[int, tuple[Any, ...]] = {}
            for nt in (1, 4, 8):
                _simd_cpu.set_num_threads(nt)
                b_res = _simd_cpu.kbm25_build_batch(
                    docs, salt, BM25_K1, BM25_B, 4096, fold_u16, flags_u8, ref._hash_doc_tokens
                )
                t_res = _simd_cpu.kbm25_tokenize_batch(
                    docs, salt, 4096, 1000, fold_u16, flags_u8, ref._hash_doc_tokens
                )
                lb_res = _simd_cpu.lexbloom_encode_batch(
                    docs, salt, 1024, 96, fold_u16, flags_u8, lb_ref._encode_one_np_nocache
                )

                # Also test compact_merge determinism across 1T / 4T / 8T
                idx = KeyedBM25(key_salt=salt)
                idx.add_batch(docs[:400])
                idx.add_batch(docs[400:])
                for rid in range(0, 400, 9):
                    idx.erase_row(rid)
                idx.compact()

                snapshots[nt] = (
                    tuple(x.tobytes() if isinstance(x, np.ndarray) else (bytes(x) if isinstance(x, (bytes, bytearray, memoryview)) else x) for x in b_res),
                    tuple(x.tobytes() if isinstance(x, np.ndarray) else (bytes(x) if isinstance(x, (bytes, bytearray, memoryview)) else x) for x in t_res),
                    lb_res.tobytes() if isinstance(lb_res, np.ndarray) else bytes(lb_res),
                    idx.term_hashes.tobytes(),
                    idx.term_offsets.tobytes(),
                    idx.term_df.tobytes(),
                    idx.postings.tobytes(),
                )
            assert snapshots[1] == snapshots[4] == snapshots[8]
        finally:
            _simd_cpu.set_num_threads(prev_t)


# ---------------------------------------------------------------------------
# 5. Real Wikipedia Corpus Bit-Exact Parity (5,000 Default / 50,000 via Env Flag)
# ---------------------------------------------------------------------------

@_SKIP_NO_C99
class TestRealWikiParity:
    def test_wiki_srm_kbm25_and_lexbloom_bit_exact_parity(self) -> None:
        full = os.environ.get("SIMERON_TEST_FULL_WIKI_50K", "").strip().lower() in ("1", "true", "yes")
        limit = None if full else 5000
        docs = _load_wiki_passages(limit=limit)
        assert len(docs) >= 5000

        salt = b"simeron-wiki-parity-v1"
        prev_t = _simd_cpu.get_num_threads()
        try:
            # 1. Pure-Python reference
            py_kb = _build_kbm25_python(docs, salt=salt)
            py_lb = _build_lexbloom_python(docs, salt=salt, n_bits=1024)

            # 2. C99 multi-threaded (8T) parity vs Python
            _simd_cpu.set_num_threads(8)
            c_kb_8t = KeyedBM25(key_salt=salt)
            c_kb_8t.add_batch(docs)
            _assert_kbm25_bit_exact(c_kb_8t, py_kb, label=f"wiki_{len(docs)}_8t")

            c_lb_8t = ZeroPlaintextLexBloom(n_bits=1024, salt=salt)
            c_lb_8t.add_batch(docs)
            assert np.array_equal(c_lb_8t.packed_np, py_lb.packed_np)

            # 3. Verify 1T == 4T == 8T on real Wikipedia passages
            for nt in (1, 4):
                _simd_cpu.set_num_threads(nt)
                c_kb_nt = KeyedBM25(key_salt=salt)
                c_kb_nt.add_batch(docs)
                _assert_kbm25_bit_exact(c_kb_nt, c_kb_8t, label=f"wiki_{len(docs)}_{nt}t_vs_8t")

                c_lb_nt = ZeroPlaintextLexBloom(n_bits=1024, salt=salt)
                c_lb_nt.add_batch(docs)
                assert np.array_equal(c_lb_nt.packed_np, c_lb_8t.packed_np)

            # 4. Verify search_batch returns identical rankings & scores
            queries = [
                "quantum mechanics wave function",
                "European Union directive 2016/679",
                "Greek history Athens",
                "1999/12 football championship",
            ]
            s_c, i_c = c_kb_8t.search_batch(queries, topk=10)
            s_p, i_p = py_kb.search_batch(queries, topk=10)
            assert np.array_equal(i_c, i_p)
            assert np.allclose(s_c, s_p, atol=1e-6)
        finally:
            _simd_cpu.set_num_threads(prev_t)


# ---------------------------------------------------------------------------
# 6. C99 Security, Overflow, TOCTOU, UAF, & Wrapper Parity Regressions
# ---------------------------------------------------------------------------

@_SKIP_NO_C99
class TestC99HardeningRegressions:
    def _build_two_block_index(self) -> tuple[KeyedBM25, int, int, int, int, int]:
        """Return an index with 200 docs sharing 'sharedterm' across 2 BMW blocks plus block slice offsets."""
        idx = KeyedBM25(key_salt=b"bmw-hardening-salt")
        idx.add_batch([f"sharedterm doc{i}" for i in range(200)])
        ti = int(np.flatnonzero(idx.term_df == 200)[0])
        off0 = int(idx.term_offsets[ti])
        off1 = int(idx.term_offsets[ti + 1])
        po = bytes(idx.postings[off0:off1])
        pay_len0 = struct.unpack_from("<H", po, 6)[0]
        blk0_end = 8 + pay_len0
        pay_len1 = struct.unpack_from("<H", po, blk0_end + 6)[0]
        assert blk0_end + 8 + pay_len1 == len(po)
        return idx, ti, off0, off1, blk0_end, pay_len0

    def test_compact_merge_rejects_swapped_non_monotonic_bmw_blocks(self) -> None:
        idx, _ti, off0, off1, blk0_end, _pay0 = self._build_two_block_index()
        raw = bytes(idx.postings[off0:off1])
        swapped = raw[blk0_end:] + raw[:blk0_end]
        po = idx.postings.copy()
        po[off0:off1] = np.frombuffer(swapped, dtype=np.uint8)
        idx.postings = po
        idx._postings_mv = memoryview(idx.postings).cast("B")
        idx.add_batch(["delta trigger"])
        with pytest.raises(SRMSecurityError):
            idx.compact()

    def test_compact_merge_rejects_corrupt_header_max_doc(self) -> None:
        idx, _ti, off0, _off1, _blk0_end, _pay0 = self._build_two_block_index()
        po = idx.postings.copy()
        # Corrupt block 0 hdr_max_doc from 127 to 126
        struct.pack_into("<I", po, off0, 126)
        idx.postings = po
        idx._postings_mv = memoryview(idx.postings).cast("B")
        idx.add_batch(["delta trigger"])
        with pytest.raises(SRMSecurityError):
            idx.compact()

    def test_compact_merge_rejects_trailing_and_truncated_block_bytes(self) -> None:
        # Case A: trailing garbage byte inside block 0 payload (p != p_end)
        idx, ti, off0, off1, blk0_end, pay0 = self._build_two_block_index()
        raw = bytearray(idx.postings[off0:off1])
        struct.pack_into("<H", raw, 6, pay0 + 1)
        mutated = bytes(raw[:blk0_end]) + b"\x00" + bytes(raw[blk0_end:])
        new_po = np.concatenate([
            idx.postings[:off0],
            np.frombuffer(mutated, dtype=np.uint8),
            idx.postings[off1:],
        ])
        new_to = idx.term_offsets.copy()
        new_to[ti + 1 :] += np.uint64(1)
        idx.postings = new_po
        idx.term_offsets = new_to
        idx._postings_mv = memoryview(idx.postings).cast("B")
        idx.add_batch(["delta trigger"])
        with pytest.raises(SRMSecurityError):
            idx.compact()

        # Case B: truncated block payload (pay_len decremented by 1)
        idx2, ti2, off0_2, off1_2, blk0_end_2, pay0_2 = self._build_two_block_index()
        raw2 = bytearray(idx2.postings[off0_2:off1_2])
        assert pay0_2 >= 2
        struct.pack_into("<H", raw2, 6, pay0_2 - 1)
        mutated2 = bytes(raw2[: blk0_end_2 - 1]) + bytes(raw2[blk0_end_2:])
        new_po2 = np.concatenate([
            idx2.postings[:off0_2],
            np.frombuffer(mutated2, dtype=np.uint8),
            idx2.postings[off1_2:],
        ])
        new_to2 = idx2.term_offsets.copy()
        new_to2[ti2 + 1 :] -= np.uint64(1)
        idx2.postings = new_po2
        idx2.term_offsets = new_to2
        idx2._postings_mv = memoryview(idx2.postings).cast("B")
        idx2.add_batch(["delta trigger"])
        with pytest.raises(SRMSecurityError):
            idx2.compact()

    def test_compact_merge_rejects_integer_overflow_n_terms(self) -> None:
        assert _simd_cpu._fast_cpu is not None
        with pytest.raises((OverflowError, ValueError)):
            _simd_cpu._fast_cpu.kbm25_compact_merge(
                b"",
                b"\x00" * 8,
                b"",
                b"",
                1 << 62,
                b"",
                0,
                1.2,
                0.75,
                1.0,
                None,
                None,
                None,
                None,
                None,
            )
        with pytest.raises((OverflowError, ValueError)):
            _simd_cpu._fast_cpu.kbm25_compact_merge(
                b"",
                b"\x00" * 8,
                b"",
                b"",
                0,
                b"",
                (1 << 31) + 1,
                1.2,
                0.75,
                1.0,
                None,
                None,
                None,
                None,
                None,
            )

    def test_fallback_fn_mutating_texts_list_does_not_crash(self) -> None:
        fold_u16, flags_u8 = _get_bmp_luts()
        salt = b"mutating-fallback-salt"

        # 1. kbm25_build_batch (dict return)
        texts1 = ["Emoji 🚀 alpha", "plain ascii doc", "Hangul 한국어 beta"]

        def fb_bm25_dict(txt: Any) -> tuple[dict[int, int], int]:
            texts1.clear()
            return ({11111: 2, 22222: 1}, 3)

        th, to, df, po, dl, td = _simd_cpu.kbm25_build_batch(
            texts1, salt, BM25_K1, BM25_B, 4096, fold_u16, flags_u8, fb_bm25_dict
        )
        assert texts1 == []
        assert dl.shape == (3,) and int(dl[0]) == 3 and int(dl[2]) == 3
        assert int(td) >= 6 and th.size >= 2 and po.size > 0 and to.size == th.size + 1 and df.size == th.size

        # 2. kbm25_tokenize_batch (list-of-tuples return)
        texts2 = ["Emoji 🚀 gamma", "plain ascii doc", "Hangul 한국어 delta"]

        def fb_bm25_seq(txt: Any) -> tuple[list[tuple[int, int]], int]:
            texts2.clear()
            return ([(33333, 1), (44444, 4)], 5)

        ph, pd, pt, dl2, td2 = _simd_cpu.kbm25_tokenize_batch(
            texts2, salt, 4096, 10, fold_u16, flags_u8, fb_bm25_seq
        )
        assert texts2 == []
        assert dl2.shape == (3,) and int(dl2[0]) == 5 and int(dl2[2]) == 5
        assert int(td2) >= 10 and ph.size == pd.size == pt.size and ph.size >= 4

        # 3. lexbloom_encode_batch (normal fallback + max_tokens > 8192 fallback + generator input)
        texts3 = ["Emoji 🚀 one", "plain ascii", "Hangul 한국어 two"]

        def fb_lb(txt: Any) -> bytes:
            texts3.clear()
            return b"\xaa" * 128

        out3 = _simd_cpu.lexbloom_encode_batch(texts3, salt, 1024, 96, fold_u16, flags_u8, fb_lb)
        assert texts3 == []
        assert out3.shape == (3, 128)
        assert np.all(out3[0] == 0xAA) and np.all(out3[2] == 0xAA)

        texts4 = ["doc a", "doc b"]

        def fb_lb_big(txt: Any) -> bytes:
            texts4.clear()
            return b"\x55" * 128

        out4 = _simd_cpu.lexbloom_encode_batch(texts4, salt, 1024, 9000, fold_u16, flags_u8, fb_lb_big)
        assert texts4 == []
        assert out4.shape == (2, 128) and np.all(out4 == 0x55)

        # Generator input works cleanly without len(texts)
        gen_out = _simd_cpu.lexbloom_encode_batch(
            (f"generator doc {i}" for i in range(5)), salt, 1024, 96, fold_u16, flags_u8, None
        )
        assert gen_out.shape == (5, 128)

    def test_normalize_rows_f32_rejects_sum_dim_overflow(self) -> None:
        assert _simd_cpu._fast_cpu is not None
        with pytest.raises(OverflowError):
            _simd_cpu._fast_cpu.normalize_rows_f32(b"", 0, (1 << 61) + 1, 1)
        with pytest.raises(OverflowError):
            _simd_cpu._fast_cpu.normalize_rows_f32(b"", 0, (1 << 61) + 1, 2)

    def test_argmax_rows_f32_dead_mask_256_c_and_numpy_parity(self) -> None:
        sims = np.array([[0.1, 0.9, 0.5], [0.4, 0.8, 0.2]], dtype=np.float32)
        dead_mask = np.array([0, 256, 0], dtype=np.int64)
        a_c, s_c = _simd_cpu.argmax_rows_f32(sims, dead_mask=dead_mask)
        a_np, s_np = _simd_cpu._numpy_argmax_rows_f32(sims, dead_mask=dead_mask)
        np.testing.assert_array_equal(a_c, a_np)
        np.testing.assert_array_equal(s_c, s_np)
        np.testing.assert_array_equal(a_c, np.array([2, 0], dtype=np.uint16))
        np.testing.assert_allclose(s_c, np.array([0.5, 0.4], dtype=np.float32), atol=1e-6)

        with pytest.raises(ValueError):
            _simd_cpu.argmax_rows_f32(sims, dead_mask=np.array([0, 1], dtype=np.int64))
        with pytest.raises(ValueError):
            _simd_cpu._numpy_argmax_rows_f32(sims, dead_mask=np.array([0, 1], dtype=np.int64))

    def test_salt_longer_than_64_bytes_rejected(self) -> None:
        long_salt = b"s" * 65
        ok_salt = b"s" * 64
        with pytest.raises(ValueError):
            _simd_cpu.kbm25_build_batch(["hello world"], long_salt)
        with pytest.raises(ValueError):
            _simd_cpu.kbm25_tokenize_batch(["hello world"], long_salt)
        with pytest.raises(ValueError):
            _simd_cpu.lexbloom_encode_batch(["hello world"], long_salt)

        # Boundary 64-byte salt must succeed across all three
        th, _, _, _, _, td = _simd_cpu.kbm25_build_batch(["hello world"], ok_salt)
        assert td > 0 and th.size > 0
        ph, _, _, _, td2 = _simd_cpu.kbm25_tokenize_batch(["hello world"], ok_salt)
        assert td2 > 0 and ph.size > 0
        lb = _simd_cpu.lexbloom_encode_batch(["hello world"], ok_salt)
        assert lb.shape == (1, 128)

    def test_exrabitq_residual_nan_centroid_and_wrapper_validation_parity(self) -> None:
        z = np.ones((2, 8), dtype=np.float32) / np.sqrt(8.0)
        cents = np.array([[np.nan] + [0.0] * 7, [1.0 / np.sqrt(8.0)] * 8], dtype=np.float32)
        dc = np.array([0, 1], dtype=np.uint16)

        c_out = _simd_cpu.exrabitq_residual_quantize_batch(z, cents, dc, key_bits=4, search_mode=1)
        np_out = _simd_cpu._numpy_exrabitq_residual_quantize_batch(z, cents, dc, key_bits=4, search_mode=1)
        # Row 0 (NaN centroid): beta == 0.0, f1b == 0.0, f4b == 0.0, zeroed codes in BOTH C and NumPy
        for out in (c_out, np_out):
            ps, ex3, beta, f1, f4 = out
            assert float(beta[0]) == 0.0 and float(f1[0]) == 0.0 and float(f4[0]) == 0.0
            assert np.all(ps[0] == 0) and np.all(ex3[0] == 0)

        # Shared validation parity
        for fn in (_simd_cpu.exrabitq_residual_quantize_batch, _simd_cpu._numpy_exrabitq_residual_quantize_batch):
            with pytest.raises(ValueError):
                fn(z, cents, dc, key_bits=4, search_mode=2)
            with pytest.raises(ValueError):
                fn(z, np.zeros((1, 16), dtype=np.float32), dc, key_bits=4, search_mode=1)
            with pytest.raises(ValueError):
                fn(z, cents, np.array([0], dtype=np.uint16), key_bits=4, search_mode=1)

        sp = np.zeros((2, 1), dtype=np.uint8)
        b16 = np.zeros(2, dtype=np.float16)
        f16 = np.zeros(2, dtype=np.float16)
        for fn in (_simd_cpu.fastscan_build_ivf_csr, _simd_cpu._numpy_fastscan_build_ivf_csr):
            with pytest.raises(ValueError):
                fn(sp, b16, f16, dc, 65535)
            with pytest.raises(ValueError):
                fn(sp, np.zeros(1, dtype=np.float16), f16, dc, 2)

