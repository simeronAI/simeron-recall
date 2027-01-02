"""Zero-Plaintext Keyed Block-Max WAND BM25 (`KeyedBM25`) + Universal QSG-CC Fusion.

Provides a zero-plaintext, exact-BM25 lexical retrieval plane with:
  1. Built-in zero-dependency Snowball Porter2 English stemmer (`porter2_stem`), fast ASCII
     diacritic-folding path, multilingual Greek/EU legal code extraction, CJK bigrams, and
     no 96-token truncation cap (`max_tokens=4096` for documents, `64` for queries).
  2. Zero-plaintext keyed 64-bit BLAKE2b token hashing (`b"C:"` for exact codes, `b"W:"` for
     words/subparts) — zero raw token strings or vocabulary tables stored in tensors or metadata.
  3. Compact 128-doc Block-Max WAND (BMW) binary posting layout (fixed 8-byte little-endian
     header `<IBBH` + delta/TF LEB128 varint payload) matching the C99 `_fast_cpu.c` contract,
     with optional zstd level-3 posting compression and fail-closed zip-bomb validation.
  4. Live incremental `add_batch`, in-place `update_row`, GDPR-clean `erase_row` (O(1) erasure
     tracking + immediate RAM scrubbing of delta postings), and `compact()` with bit-exact
     parity between mutated/delta state and compacted-only state.
  5. Universal zero-tuning Query-Specific Gated Cross-Plane Calibration (`fuse_qsg_cc`) with
     corpus top-32 peak coverage, lexical sharpness, rare-term density, exact code channel,
     and outlier dominance rescue.
"""
from __future__ import annotations

from bisect import bisect_left
import functools
import hashlib
import heapq
import io
import math
import re
import struct
import unicodedata
from typing import Any

import numpy as np

from . import _simd_cpu
from .lexbloom import _resolve_batch_luts, select_dual_plane_indices
from .serialization import MAX_ZSTD_WINDOW_BYTES, SRMSecurityError, validate_zstd_frames

try:
    import zstandard as _zstd

    HAS_ZSTD = True
except ImportError:  # pragma: no cover - optional dependency
    _zstd = None  # type: ignore[assignment]
    HAS_ZSTD = False

# Shared BM25 + Block-Max WAND binary contract constants (mirrored by C99 `_fast_cpu.c`)
BM25_K1: float = 1.2
BM25_B: float = 0.75
BMW_BLOCK_SIZE: int = 128

_BMW_HDR_STRUCT = struct.Struct("<IBBH")  # max_doc_id(u32), max_tf_norm_q8(u8), n_docs(u8), payload_len(u16)
_BMW_HDR_SIZE: int = _BMW_HDR_STRUCT.size  # 8 bytes
_NO_MORE_DOCS: int = 0x7FFFFFFF
_DEFAULT_KEY_SALT: bytes = b"simeron-kbm25-v1"
_MAX_INPUT_CHARS: int = 262_144
_MAX_POSTINGS_BYTES: int = 1024 * 1024 * 1024  # 1 GiB hard cap against crafted archives

_STOPWORDS = frozenset({
    # English stopwords
    "the", "and", "for", "that", "with", "from", "this", "was", "were", "are", "have", "has", "had",
    "not", "but", "what", "which", "who", "whom", "when", "where", "why", "how", "into", "onto",
    "upon", "about", "after", "before", "between", "under", "over", "through", "during", "within",
    "without", "against", "among", "around", "their", "there", "these", "those", "they", "them",
    "his", "her", "its", "our", "your", "you", "she", "him", "will", "would", "could", "should",
    "can", "may", "might", "must", "shall", "also", "been", "being", "than", "then", "such", "some",
    "any", "all", "each", "other", "more", "most", "very", "only", "just", "does", "did", "doing",
    "done", "made", "make", "used", "using", "many", "much", "well", "first", "two", "one", "three",
    "is", "in", "on", "at", "to", "of", "by", "as", "be", "an", "or", "if", "it", "do", "no", "so",
    # Greek accent-folded stopwords (final sigma normalized ς -> σ)
    "και", "του", "τησ", "των", "τον", "την", "τουσ", "τισ", "το", "τα", "οι", "αι",
    "στο", "στη", "στον", "στην", "στα", "στουσ", "στισ", "σε", "με", "για", "απο", "προσ", "κατα",
    "μετα", "παρα", "υπο", "υπερ", "δια", "επι", "περι", "αντι", "χωρισ", "μεχρι", "εωσ",
    "ειναι", "ηταν", "θα", "να", "δεν", "μην", "που", "οτι", "πωσ", "ωσ", "αν", "οταν", "ενω",
    "αλλα", "ομωσ", "επειδη", "διοτι", "αρα", "λοιπον", "επισησ", "μονο", "ολο", "ολα", "ολοι",
    "ποιοσ", "ποια", "ποιο", "ποιοι", "ποιεσ", "ποσο", "ποσα", "ποτε", "τι", "πια",
    "αυτο", "αυτη", "αυτοσ", "αυτα", "αυτοι", "ενα", "ενασ", "μια", "καθε", "αλλο", "αλλη",
})

# Tokenization patterns mirrored from `lexbloom.py`
_TOK_CODE_RE = re.compile(r"[^\W_]+(?:[-/._][^\W_]+)*", re.UNICODE)
_DELIM_SPLIT_RE = re.compile(r"[-/._]+")
_GREEK_CODE_SPACE_RE = re.compile(
    r"\b(ν|πολ|δεδ|α|ε|φεκ|κυα|πδ|αρθρ\w*)\.?\s+(\d+(?:[-/.]\d+)?[α-ω]?)\b",
    re.UNICODE,
)
_GREEK_ORD_RE = re.compile(r"\b(\d{1,2})(ησ|η|οσ|ο|ον|ου|οι|εσ|ων|α)\b", re.UNICODE)
_GREEK_CLASS_RE = re.compile(r"\b(κατηγορια\w*|κλιμακι\w*|παρ|παραγρ\w*)\.?\s+(\d{1,2}[α-ω]?)\b", re.UNICODE)
_EMBEDDED_LAW_NUM_RE = re.compile(r"(?:\d{3,5}/(?:19|20)\d{2}|(?:19|20)\d{2}/\d{2,5})")
_CJK_RUN_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")
_CJK_SPLIT_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")
_LAW_NUM_RE = re.compile(r"^(?:\d{3,5}/(?:19|20)\d{2}|(?:19|20)\d{2}/\d{2,5})$")
_DATE_RE = re.compile(r"^\d{1,2}[/.]\d{1,2}[/.](?:19|20)\d{2}$")

# ---------------------------------------------------------------------------
# Built-in Snowball English (Porter2) Stemmer (zero external dependencies)
# ---------------------------------------------------------------------------

_P2_VOWELS = frozenset("aeiouy")
_P2_DOUBLES = frozenset(("bb", "dd", "ff", "gg", "mm", "nn", "pp", "rr", "tt"))
_P2_LI_ENDINGS = frozenset("cdeghkmnrt")
_P2_SPECIAL = {
    "skis": "ski",
    "skies": "sky",
    "dying": "die",
    "lying": "lie",
    "tying": "tie",
    "idly": "idl",
    "gently": "gentl",
    "ugly": "ugli",
    "early": "earli",
    "only": "onli",
    "singly": "singl",
    "sky": "sky",
    "news": "news",
    "howe": "howe",
    "atlas": "atlas",
    "cosmos": "cosmos",
    "bias": "bias",
    "andes": "andes",
}
_P2_POST_1A = frozenset({
    "inning", "outing", "canning", "herring", "earring",
    "proceed", "exceed", "succeed",
})
_P2_R1_PREFIXES = ("gener", "commun", "arsen")

# Sorted strictly by descending suffix length so first match is the longest match
_P2_STEP1B_ED_ING = ("ingly", "edly", "ing", "ed")

_P2_STEP2 = (
    ("ational", "ate"),
    ("ization", "ize"),
    ("fulness", "ful"),
    ("ousness", "ous"),
    ("iveness", "ive"),
    ("tional", "tion"),
    ("biliti", "ble"),
    ("lessli", "less"),
    ("entli", "ent"),
    ("ation", "ate"),
    ("alism", "al"),
    ("aliti", "al"),
    ("ousli", "ous"),
    ("iviti", "ive"),
    ("fulli", "ful"),
    ("enci", "ence"),
    ("anci", "ance"),
    ("abli", "able"),
    ("izer", "ize"),
    ("ator", "ate"),
    ("alli", "al"),
    ("bli", "ble"),
    ("ogi", "og"),
    ("li", ""),
)

_P2_STEP3 = (
    ("ational", "ate"),
    ("tional", "tion"),
    ("alize", "al"),
    ("icate", "ic"),
    ("iciti", "ic"),
    ("ative", ""),
    ("ical", "ic"),
    ("ness", ""),
    ("ful", ""),
)

_P2_STEP4 = (
    "ement",
    "ance",
    "ence",
    "able",
    "ible",
    "ment",
    "ant",
    "ent",
    "ism",
    "ate",
    "iti",
    "ous",
    "ive",
    "ize",
    "ion",
    "al",
    "er",
    "ic",
)


def _p2_has_vowel(s: str) -> bool:
    for ch in s:
        if ch in _P2_VOWELS:
            return True
    return False


def _p2_ends_short_syllable(s: str) -> bool:
    n = len(s)
    if n == 2:
        return s[0] in _P2_VOWELS and s[1] not in _P2_VOWELS
    if n >= 3:
        return (
            s[-3] not in _P2_VOWELS
            and s[-2] in _P2_VOWELS
            and s[-1] not in _P2_VOWELS
            and s[-1] not in ("w", "x", "Y")
        )
    return False


def _p2_find_region(w: str, start: int) -> int:
    n = len(w)
    i = start
    while i < n and w[i] not in _P2_VOWELS:
        i += 1
    while i < n and w[i] in _P2_VOWELS:
        i += 1
    return i + 1 if i < n else n


@functools.lru_cache(maxsize=65536)
def porter2_stem(word: str) -> str:
    """Official Snowball English (Porter2) stemmer with 64K LRU cache (zero dependencies)."""
    w = word.lower()
    if len(w) <= 2 or not w.isascii():
        return w
    if w[0] == "'":
        w = w[1:]
        if len(w) <= 2:
            return w

    special = _P2_SPECIAL.get(w)
    if special is not None:
        return special

    # Mark consonant 'y' (initial or immediately after a vowel) as 'Y'
    if "y" in w:
        chars = list(w)
        if chars[0] == "y":
            chars[0] = "Y"
        for i in range(1, len(chars)):
            if chars[i] == "y" and chars[i - 1] in _P2_VOWELS:
                chars[i] = "Y"
        w = "".join(chars)

    # Regions R1 and R2
    r1 = -1
    for pref in _P2_R1_PREFIXES:
        if w.startswith(pref):
            r1 = len(pref)
            break
    if r1 < 0:
        r1 = _p2_find_region(w, 0)
    r2 = _p2_find_region(w, r1)

    # Step 0: strip possessive / trailing apostrophe
    if w.endswith("'s'"):
        w = w[:-3]
    elif w.endswith("'s"):
        w = w[:-2]
    elif w.endswith("'"):
        w = w[:-1]
    if len(w) <= 2:
        return w.replace("Y", "y")

    # Step 1a
    if w.endswith("sses"):
        w = w[:-2]
    elif w.endswith("ied") or w.endswith("ies"):
        w = w[:-3] + ("i" if len(w) > 4 else "ie")
    elif w.endswith("us") or w.endswith("ss"):
        pass
    elif w.endswith("s"):
        if _p2_has_vowel(w[:-2]):
            w = w[:-1]

    if w in _P2_POST_1A:
        return w.replace("Y", "y")

    # Step 1b: longest suffix match wins
    if w.endswith("eedly"):
        if len(w) - 5 >= r1:
            w = w[:-3]
    elif w.endswith("eed"):
        if len(w) - 3 >= r1:
            w = w[:-1]
    else:
        for suf in _P2_STEP1B_ED_ING:
            if w.endswith(suf):
                stem = w[: -len(suf)]
                if _p2_has_vowel(stem):
                    w = stem
                    if w.endswith("at") or w.endswith("bl") or w.endswith("iz"):
                        w += "e"
                    elif len(w) >= 2 and w[-2:] in _P2_DOUBLES:
                        w = w[:-1]
                    elif r1 >= len(w) and _p2_ends_short_syllable(w):
                        w += "e"
                break

    # Step 1c
    if len(w) > 2 and w[-1] in ("y", "Y") and w[-2] not in _P2_VOWELS:
        w = w[:-1] + "i"

    # Step 2: longest matching suffix
    for suf, repl in _P2_STEP2:
        if w.endswith(suf):
            pos = len(w) - len(suf)
            if pos >= r1:
                if suf == "ogi":
                    if pos > 0 and w[pos - 1] == "l":
                        w = w[:pos] + repl
                elif suf == "li":
                    if pos > 0 and w[pos - 1] in _P2_LI_ENDINGS:
                        w = w[:pos]
                else:
                    w = w[:pos] + repl
            break

    # Step 3: longest matching suffix
    for suf, repl in _P2_STEP3:
        if w.endswith(suf):
            pos = len(w) - len(suf)
            if suf == "ative":
                if pos >= r2:
                    w = w[:pos]
            elif pos >= r1:
                w = w[:pos] + repl
            break

    # Step 4: longest matching suffix in R2
    for suf in _P2_STEP4:
        if w.endswith(suf):
            pos = len(w) - len(suf)
            if pos >= r2:
                if suf == "ion":
                    if pos > 0 and w[pos - 1] in ("s", "t"):
                        w = w[:pos]
                else:
                    w = w[:pos]
            break

    # Step 5
    if w.endswith("e"):
        pos = len(w) - 1
        if pos >= r2 or (pos >= r1 and not _p2_ends_short_syllable(w[:-1])):
            w = w[:-1]
    elif w.endswith("l"):
        pos = len(w) - 1
        if pos >= r2 and pos > 0 and w[-2] == "l":
            w = w[:-1]

    return w.replace("Y", "y")


# ---------------------------------------------------------------------------
# Diacritic Folding, Code Detection & BM25 Tokenizer
# ---------------------------------------------------------------------------

def fold_diacritics(text: str) -> str:
    """Accent/diacritic-invariant multilingual lowercase folding with fast ASCII path."""
    s = (text or "")[:_MAX_INPUT_CHARS]
    if s.isascii():
        return s.lower()
    nfd = unicodedata.normalize("NFD", s.lower())
    folded = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    return folded.replace("ς", "σ")


def is_code_token(tok: str) -> bool:
    """True ONLY for explicit structured statute/serial/article/ordinal/EU-reg identifiers
    (e.g. `ν.5144/2024`, `5144/2024`, `2016/679`, `Directive-2024/14`, `VX-90482-Q`, `Kestrel-7741`,
    `err_404`, `πολ.1047/2015`, `αρθρο26`, `ord2`).
    Excludes bare years (`2024`), calendar dates (`1/1/2026`), bare percentages, and plain numbers.
    """
    if not any(ch.isdigit() for ch in tok):
        return False
    if _DATE_RE.match(tok):
        return False
    if _LAW_NUM_RE.match(tok):
        return True
    return any(ch.isalpha() for ch in tok)


def _normalize_word_token(tok: str) -> str:
    """Stem plain ASCII English words (len >= 3) via Porter2; keep short/non-ASCII/numeric tokens folded."""
    if len(tok) >= 3 and tok.isascii() and tok.isalpha():
        return porter2_stem(tok)
    return tok


def extract_bm25_tokens(text: str, max_tokens: int = 4096) -> tuple[dict[str, int], dict[str, int], int]:
    """Extract BM25 `(word_counts, code_counts, doc_len)` with zero 96-token truncation cap.

    - Exact code tokens (`is_code_token(tok)`) are NEVER stemmed, go into `code_counts`,
      and also emit their alphanumeric subparts (`len >= 2`) into `word_counts` (stemmed if
      plain ASCII English word of length >= 3, raw if code/number/short/non-ASCII).
    - Plain ASCII English words (`len >= 3`, not in stopwords) are stemmed via `porter2_stem`.
    - Non-ASCII words, short 2-char alphanumeric tokens, Greek statutes/ordinals, and CJK
      bigrams are preserved folded.
    - `doc_len` is the total non-stopword content token count capped at `65535`.
    """
    if max_tokens <= 0 or not text:
        return {}, {}, 0

    folded = fold_diacritics(text)
    if not folded:
        return {}, {}, 0

    word_counts: dict[str, int] = {}
    code_counts: dict[str, int] = {}
    total = 0

    def _inc_word(tok: str) -> None:
        if len(tok) < 2 or tok in _STOPWORDS:
            return
        norm = _normalize_word_token(tok)
        if len(norm) >= 2:
            word_counts[norm] = word_counts.get(norm, 0) + 1

    def _inc_code(tok: str) -> None:
        if len(tok) < 2 or tok in _STOPWORDS:
            return
        code_counts[tok] = code_counts.get(tok, 0) + 1

    def _emit_code_subparts(tok: str) -> None:
        if any(ch in tok for ch in ("-", "/", ".", "_")):
            for sub in _DELIM_SPLIT_RE.split(tok):
                if len(sub) >= 2 and sub not in _STOPWORDS:
                    _inc_word(sub)
        else:
            # Undelimited code token (e.g. `vx90482`, `αρθρο26`) kept raw in word_counts too
            if len(tok) >= 2 and tok not in _STOPWORDS:
                word_counts[tok] = word_counts.get(tok, 0) + 1

    is_ascii = folded.isascii()

    # Fast skip for pure-ASCII English text: none of the Greek or CJK patterns can match ASCII
    if not is_ascii:
        for m_sp in _GREEK_CODE_SPACE_RE.finditer(folded):
            pref, num = m_sp.group(1), m_sp.group(2)
            if pref.startswith("αρθρ"):
                code_tok = f"αρθρο{num}"
                _inc_code(code_tok)
                word_counts[code_tok] = word_counts.get(code_tok, 0) + 1
            else:
                _inc_code(f"{pref}.{num}")
                # Note: `num` itself is also captured in the main `_TOK_CODE_RE` pass below.

        for m_ord in _GREEK_ORD_RE.finditer(folded):
            ord_tok = f"ord{m_ord.group(1)}"
            _inc_code(ord_tok)
            word_counts[ord_tok] = word_counts.get(ord_tok, 0) + 1

        for m_cls in _GREEK_CLASS_RE.finditer(folded):
            pref, num = m_cls.group(1), m_cls.group(2)
            if pref.startswith("κατηγορ"):
                c1, c2 = f"κατηγορια{num}", f"ord{num}"
                _inc_code(c1)
                _inc_code(c2)
                word_counts[c1] = word_counts.get(c1, 0) + 1
                word_counts[c2] = word_counts.get(c2, 0) + 1
            elif pref.startswith("κλιμακ"):
                c1, c2 = f"κλιμακιο{num}", f"ord{num}"
                _inc_code(c1)
                _inc_code(c2)
                word_counts[c1] = word_counts.get(c1, 0) + 1
                word_counts[c2] = word_counts.get(c2, 0) + 1
            elif pref.startswith("παρ"):
                c1 = f"παρ{num}"
                _inc_code(c1)
                word_counts[c1] = word_counts.get(c1, 0) + 1

    for m_obj in _TOK_CODE_RE.finditer(folded):
        if total >= max_tokens:
            break
        m = m_obj.group(0)
        if len(m) < 2 or m in _STOPWORDS:
            continue

        if not is_ascii:
            cjk_runs = _CJK_RUN_RE.findall(m)
            if cjk_runs:
                if len(m) <= 6:
                    if is_code_token(m):
                        _inc_code(m)
                    else:
                        word_counts[m] = word_counts.get(m, 0) + 1
                for run in cjk_runs:
                    if len(run) >= 2:
                        for j in range(len(run) - 1):
                            if total >= max_tokens:
                                break
                            bg = run[j : j + 2]
                            word_counts[bg] = word_counts.get(bg, 0) + 1
                            total += 1
                    else:
                        word_counts[run] = word_counts.get(run, 0) + 1
                        total += 1
                    if total >= max_tokens:
                        break
                for sub in _CJK_SPLIT_RE.split(m):
                    sub = sub.strip("-/._")
                    if len(sub) < 2 or sub in _STOPWORDS:
                        continue
                    if is_code_token(sub):
                        _inc_code(sub)
                        for law_m in _EMBEDDED_LAW_NUM_RE.findall(sub):
                            if law_m != sub:
                                _inc_code(law_m)
                        _emit_code_subparts(sub)
                    else:
                        _inc_word(sub)
                        if any(ch in sub for ch in ("-", "/", ".", "_")) and len(sub) >= 4:
                            for part in _DELIM_SPLIT_RE.split(sub):
                                _inc_word(part)
                continue

        if is_code_token(m):
            _inc_code(m)
            for law_m in _EMBEDDED_LAW_NUM_RE.findall(m):
                if law_m != m:
                    _inc_code(law_m)
            _emit_code_subparts(m)
            total += 1
        elif _DATE_RE.match(m):
            word_counts[m] = word_counts.get(m, 0) + 1
            for part in _DELIM_SPLIT_RE.split(m):
                if len(part) >= 2:
                    word_counts[part] = word_counts.get(part, 0) + 1
            total += 1
        elif any(ch in m for ch in ("-", "/", ".", "_")):
            added_sub = False
            for part in _DELIM_SPLIT_RE.split(m):
                if len(part) >= 2 and part not in _STOPWORDS:
                    _inc_word(part)
                    added_sub = True
            if not added_sub:
                word_counts[m] = word_counts.get(m, 0) + 1
            total += 1
        else:
            _inc_word(m)
            total += 1

    if total == 0 and (word_counts or code_counts):
        total = 1
    return word_counts, code_counts, min(65535, total)


# ---------------------------------------------------------------------------
# Zero-Plaintext Keyed Hashing & BM25 Math Helpers
# ---------------------------------------------------------------------------

def _normalize_key(key: bytes | None) -> bytes:
    if key is None:
        return _DEFAULT_KEY_SALT
    raw = bytes(key)
    if len(raw) > 64:
        return hashlib.blake2b(raw, person=b"simeron-kbm25k", digest_size=32).digest()
    return raw


def _hash_token_u64(tok: str, is_code: bool, key: bytes) -> int:
    """Zero-plaintext keyed 64-bit BLAKE2b hash (`b"C:"` for code tokens, `b"W:"` for word tokens)."""
    prefix = b"C:" if is_code else b"W:"
    digest = hashlib.blake2b(prefix + tok.encode("utf-8"), key=key[:64], digest_size=8).digest()
    return int.from_bytes(digest, "little", signed=False)


def _bm25_idf(df: int, n_live: int) -> float:
    """Standard non-negative Lucene/Robertson BM25 IDF."""
    if n_live <= 0:
        return 0.0
    if df <= 0:
        # OOV query term gets singleton-level IDF so partial matches on common words don't saturate coverage
        return math.log(1.0 + (float(n_live) - 0.5) / 1.5)
    df_c = min(df, n_live)
    return math.log(1.0 + (float(n_live) - float(df_c) + 0.5) / (float(df_c) + 0.5))


def _as_u_arr(obj: Any, dtype: Any) -> np.ndarray:
    if isinstance(obj, (bytes, bytearray, memoryview)):
        return np.frombuffer(obj, dtype=dtype).copy()
    if isinstance(obj, np.ndarray) and obj.dtype == dtype and obj.flags.c_contiguous and obj.flags.writeable:
        return obj
    return np.ascontiguousarray(obj, dtype=dtype).copy()


def _bm25_tf_norm(tf: int, dl: int, avgdl: float, k1: float = BM25_K1, b: float = BM25_B) -> float:
    denom = float(tf) + k1 * (1.0 - b + b * (float(dl) / max(1.0, avgdl)))
    if denom <= 0.0:
        return 0.0
    return (float(tf) * (k1 + 1.0)) / denom


# ---------------------------------------------------------------------------
# 128-Doc Block-Max WAND Binary Encoding / Decoding
# ---------------------------------------------------------------------------

def _encode_bmw_block(
    pairs: list[tuple[int, int]],
    dl_u16: np.ndarray,
    k1: float,
    b: float,
    avgdl: float,
) -> bytes:
    """Encode `1..128` sorted `(doc_id, tf)` postings into an 8-byte `<IBBH` header + LEB128 payload."""
    n_docs = len(pairs)
    if n_docs < 1 or n_docs > BMW_BLOCK_SIZE:
        raise ValueError(f"BMW block size must be in [1, {BMW_BLOCK_SIZE}], got {n_docs}")
    k1_p1 = k1 + 1.0
    one_m_b = 1.0 - b
    inv_avgdl = b / max(1.0, avgdl)
    max_tf_norm = 0.0
    prev = -1
    payload = bytearray()
    for doc_id, tf_raw in pairs:
        tf = 255 if tf_raw > 255 else (1 if tf_raw < 1 else tf_raw)
        dl = int(dl_u16[doc_id])
        tf_norm = (tf * k1_p1) / (tf + k1 * (one_m_b + dl * inv_avgdl))
        if tf_norm > max_tf_norm:
            max_tf_norm = tf_norm
        delta = doc_id - prev - 1
        if delta < 0:
            raise ValueError(f"BMW postings must be strictly increasing, got doc_id={doc_id} after {prev}")
        prev = doc_id
        flag = 1 if tf > 1 else 0
        v = (delta << 1) | flag
        while v >= 0x80:
            payload.append((v & 0x7F) | 0x80)
            v >>= 7
        payload.append(v)
        if flag:
            payload.append(tf)
    max_doc_id = pairs[-1][0]
    max_tf_norm_q8 = min(255, int(math.ceil(255.0 * max_tf_norm / k1_p1)))
    header = _BMW_HDR_STRUCT.pack(max_doc_id, max_tf_norm_q8, n_docs, len(payload))
    return header + bytes(payload)


def _decode_bmw_block(
    buf: bytes | memoryview,
    payload_start: int,
    n_docs: int,
    payload_end: int,
) -> tuple[list[int], list[int]]:
    """Decode a single BMW block payload into `(doc_ids, tfs)`."""
    doc_ids: list[int] = []
    tfs: list[int] = []
    pos = payload_start
    prev = -1
    for _ in range(n_docs):
        v = 0
        shift = 0
        while True:
            if pos >= payload_end:
                raise SRMSecurityError("Truncated LEB128 varint in KeyedBM25 BMW block.")
            byte = buf[pos]
            pos += 1
            v |= (byte & 0x7F) << shift
            if (byte & 0x80) == 0:
                break
            shift += 7
            if shift > 63:
                raise SRMSecurityError("Overlong LEB128 varint in KeyedBM25 BMW block.")
        flag = v & 1
        delta = v >> 1
        doc_id = prev + 1 + delta
        prev = doc_id
        if flag:
            if pos >= payload_end:
                raise SRMSecurityError("Truncated TF byte in KeyedBM25 BMW block.")
            tf = buf[pos]
            pos += 1
        else:
            tf = 1
        doc_ids.append(doc_id)
        tfs.append(tf)
    return doc_ids, tfs


def _safe_zstd_decompress_u8(raw_buf: memoryview | bytes | bytearray, expected_bytes: int) -> np.ndarray:
    """Decompress zstd postings directly into a single uint8 ndarray (blocks zip-bombs & 2x copy spikes)."""
    if not HAS_ZSTD:
        raise ImportError(
            "Loading zstd-compressed KeyedBM25 postings requires `zstandard>=0.22.0`. "
            "Install it with `pip install zstandard`."
        )
    if isinstance(expected_bytes, bool) or not isinstance(expected_bytes, (int, np.integer)):
        raise SRMSecurityError(f"Invalid expected_bytes={expected_bytes!r} for KeyedBM25 postings.")
    exp_b = int(expected_bytes)
    if exp_b < 0 or exp_b > _MAX_POSTINGS_BYTES:
        raise SRMSecurityError(f"KeyedBM25 postings expected_bytes={exp_b} out of bounds [0, {_MAX_POSTINGS_BYTES}].")
    src_mv = memoryview(raw_buf).cast("B")
    if len(src_mv) == 0:
        if exp_b == 0:
            return np.empty(0, dtype=np.uint8)
        raise SRMSecurityError("Empty zstd payload for non-empty KeyedBM25 postings.")

    known_sum, all_known = validate_zstd_frames(
        src_mv,
        exp_b,
        "KeyedBM25 postings",
        max_frames=256,
        max_window_bytes=MAX_ZSTD_WINDOW_BYTES,
        exact_size=True,
    )

    dctx = _zstd.ZstdDecompressor(max_window_size=MAX_ZSTD_WINDOW_BYTES)
    if all_known and known_sum == exp_b and exp_b <= max(1_048_576, len(src_mv) * 256):
        out_arr = np.empty(exp_b, dtype=np.uint8)
        mv = memoryview(out_arr).cast("B")
        total = 0
        try:
            with dctx.stream_reader(src_mv, read_across_frames=True) as reader:
                while total < exp_b:
                    n = reader.readinto(mv[total:exp_b])
                    if not n:
                        break
                    total += n
                if total == exp_b and reader.read(1):
                    raise SRMSecurityError(
                        f"KeyedBM25 zstd postings exceeded expected {exp_b} bytes (zip-bomb blocked)."
                    )
        except SRMSecurityError:
            raise
        except Exception as exc:
            raise SRMSecurityError(f"Failed to decompress KeyedBM25 zstd postings: {exc}") from exc
        if total != exp_b:
            raise SRMSecurityError(
                f"KeyedBM25 zstd postings length mismatch: got {total} bytes, expected {exp_b}."
            )
        return out_arr

    # Bounded streaming fallback for unknown-content-size or high-ratio frames
    chunks: list[bytes] = []
    total = 0
    limit = exp_b + 1
    try:
        with dctx.stream_reader(src_mv, read_across_frames=True) as reader:
            while total < limit:
                ch = reader.read(min(65536, limit - total))
                if not ch:
                    break
                chunks.append(ch)
                total += len(ch)
    except Exception as exc:
        raise SRMSecurityError(f"Failed to decompress KeyedBM25 zstd postings: {exc}") from exc
    if total > exp_b:
        raise SRMSecurityError(
            f"KeyedBM25 zstd postings exceeded expected {exp_b} bytes (zip-bomb blocked)."
        )
    if total != exp_b:
        raise SRMSecurityError(
            f"KeyedBM25 zstd postings length mismatch: got {total} bytes, expected {exp_b}."
        )
    out_arr = np.empty(exp_b, dtype=np.uint8)
    pos = 0
    for ch in chunks:
        cl = len(ch)
        out_arr[pos : pos + cl] = np.frombuffer(ch, dtype=np.uint8)
        pos += cl
    return out_arr


def _safe_zstd_decompress(raw: bytes, expected_bytes: int) -> bytes:
    """Decompress zstd postings with strict anti-zip-bomb & RFC 8878 frame-structure bounds."""
    return _safe_zstd_decompress_u8(raw, expected_bytes).tobytes()


# ---------------------------------------------------------------------------
# Exact Pure-Python Block-Max WAND Cursor
# ---------------------------------------------------------------------------

class _BMWCursor:
    """Lazy-decoding Block-Max WAND posting cursor with independent shallow block-header lookahead."""

    __slots__ = (
        "buf",
        "term_end",
        "idf",
        "k1_p1",
        "ub_scale",
        "ub",
        "doc_id",
        "cur_block_max_doc",
        "cur_payload_pos",
        "cur_n_docs",
        "cur_payload_end",
        "next_hdr_pos",
        "decoded",
        "doc_ids",
        "tfs",
        "idx",
        "sh_next_hdr",
        "sh_max_doc",
        "sh_ub",
    )

    def __init__(
        self,
        buf: memoryview,
        start_off: int,
        end_off: int,
        idf: float,
        k1: float,
        ub_scale: float = 1.0,
    ) -> None:
        self.buf = buf
        self.term_end = end_off
        self.idf = float(idf)
        self.k1_p1 = float(k1 + 1.0)
        self.ub_scale = float(ub_scale)
        self.ub = self.idf * self.k1_p1

        self.doc_id: int = _NO_MORE_DOCS
        self.cur_block_max_doc: int = _NO_MORE_DOCS
        self.cur_payload_pos: int = start_off
        self.cur_n_docs: int = 0
        self.cur_payload_end: int = start_off
        self.next_hdr_pos: int = start_off
        self.decoded: bool = False
        self.doc_ids: list[int] = []
        self.tfs: list[int] = []
        self.idx: int = 0

        self.sh_next_hdr: int = start_off
        self.sh_max_doc: int = -1
        self.sh_ub: float = 0.0

        if start_off < end_off:
            self._load_block_header(start_off)
            self._decode_current_block()
            self.sh_next_hdr = self.next_hdr_pos
            self.sh_max_doc = self.cur_block_max_doc
            self.sh_ub = self._compute_block_ub_from_hdr(start_off)

    def _compute_block_ub_from_hdr(self, hdr_pos: int) -> float:
        q8 = self.buf[hdr_pos + 4]
        raw_ub = (float(q8) / 255.0) * self.k1_p1 * self.ub_scale
        return self.idf * (self.k1_p1 if raw_ub > self.k1_p1 else raw_ub)

    def _load_block_header(self, hdr_pos: int) -> bool:
        if hdr_pos >= self.term_end:
            self.doc_id = _NO_MORE_DOCS
            self.cur_block_max_doc = _NO_MORE_DOCS
            self.decoded = False
            return False
        if hdr_pos + _BMW_HDR_SIZE > self.term_end:
            raise SRMSecurityError("Truncated KeyedBM25 BMW block header.")
        max_doc_id, _q8, n_docs, payload_len = _BMW_HDR_STRUCT.unpack_from(self.buf, hdr_pos)
        payload_start = hdr_pos + _BMW_HDR_SIZE
        payload_end = payload_start + payload_len
        if n_docs < 1 or n_docs > BMW_BLOCK_SIZE or payload_end > self.term_end:
            raise SRMSecurityError("Corrupted KeyedBM25 BMW block header bounds.")
        self.cur_block_max_doc = int(max_doc_id)
        self.cur_payload_pos = payload_start
        self.cur_n_docs = int(n_docs)
        self.cur_payload_end = payload_end
        self.next_hdr_pos = payload_end
        self.decoded = False
        return True

    def _decode_current_block(self) -> None:
        doc_ids, tfs = _decode_bmw_block(
            self.buf, self.cur_payload_pos, self.cur_n_docs, self.cur_payload_end
        )
        self.doc_ids = doc_ids
        self.tfs = tfs
        self.idx = 0
        self.doc_id = doc_ids[0] if doc_ids else _NO_MORE_DOCS
        self.decoded = True

    def current_tf(self) -> int:
        return self.tfs[self.idx]

    def shallow_max_doc_and_ub(self, target_doc: int) -> tuple[int, float]:
        """Advance shallow block-header lookahead to the block covering `target_doc` without decoding."""
        if self.cur_block_max_doc > self.sh_max_doc and self.cur_block_max_doc != _NO_MORE_DOCS:
            self.sh_max_doc = self.cur_block_max_doc
            self.sh_next_hdr = self.next_hdr_pos
            self.sh_ub = self._compute_block_ub_from_hdr(self.cur_payload_pos - _BMW_HDR_SIZE)

        while self.sh_max_doc < target_doc:
            if self.sh_next_hdr >= self.term_end:
                self.sh_max_doc = _NO_MORE_DOCS
                self.sh_ub = 0.0
                return _NO_MORE_DOCS, 0.0
            hdr_pos = self.sh_next_hdr
            if hdr_pos + _BMW_HDR_SIZE > self.term_end:
                raise SRMSecurityError("Truncated KeyedBM25 BMW block header during shallow advance.")
            max_doc_id, q8, n_docs, payload_len = _BMW_HDR_STRUCT.unpack_from(self.buf, hdr_pos)
            nxt = hdr_pos + _BMW_HDR_SIZE + payload_len
            if n_docs < 1 or n_docs > BMW_BLOCK_SIZE or nxt > self.term_end:
                raise SRMSecurityError("Corrupted KeyedBM25 BMW block header during shallow advance.")
            self.sh_max_doc = int(max_doc_id)
            raw_ub = (float(q8) / 255.0) * self.k1_p1 * self.ub_scale
            self.sh_ub = self.idf * (self.k1_p1 if raw_ub > self.k1_p1 else raw_ub)
            self.sh_next_hdr = nxt

        return self.sh_max_doc, self.sh_ub

    def advance(self, target_doc: int) -> int:
        """Advance cursor to first posting with `doc_id >= target_doc` using block-skipping."""
        if self.doc_id >= target_doc:
            return self.doc_id
        if target_doc > self.cur_block_max_doc:
            hdr_pos = self.next_hdr_pos
            while True:
                if not self._load_block_header(hdr_pos):
                    return _NO_MORE_DOCS
                if self.cur_block_max_doc >= target_doc:
                    break
                hdr_pos = self.next_hdr_pos
        if not self.decoded:
            self._decode_current_block()
        pos = bisect_left(self.doc_ids, target_doc, self.idx)
        if pos < len(self.doc_ids):
            self.idx = pos
            self.doc_id = self.doc_ids[pos]
            return self.doc_id
        # Should not happen since cur_block_max_doc >= target_doc, but guard cleanly
        if self._load_block_header(self.next_hdr_pos):
            self._decode_current_block()
            return self.doc_id
        self.doc_id = _NO_MORE_DOCS
        return _NO_MORE_DOCS

    def next_doc(self) -> int:
        if self.doc_id == _NO_MORE_DOCS:
            return _NO_MORE_DOCS
        nxt_idx = self.idx + 1
        if self.decoded and nxt_idx < len(self.doc_ids):
            self.idx = nxt_idx
            self.doc_id = self.doc_ids[nxt_idx]
            return self.doc_id
        if self._load_block_header(self.next_hdr_pos):
            self._decode_current_block()
            return self.doc_id
        self.doc_id = _NO_MORE_DOCS
        return _NO_MORE_DOCS


# ---------------------------------------------------------------------------
# KeyedBM25 Index Class
# ---------------------------------------------------------------------------

class KeyedBM25:
    """Zero-Plaintext Keyed Block-Max WAND BM25 Lexical Index.

    Stores ONLY keyed `uint64` term hashes, 128-doc Block-Max WAND postings, document
    frequencies, and `uint16` document lengths — zero raw words or vocabulary strings.
    Supports live `add_batch`, `update_row`, GDPR `erase_row`, `compact`, zstd `.srm`
    serialization, native C99 SIMD hooks, and exact pure-Python Block-Max WAND fallback.
    """

    def __init__(
        self,
        key_salt: bytes | None = None,
        *,
        salt: bytes | None = None,
        k1: float = BM25_K1,
        b: float = BM25_B,
        max_doc_tokens: int = 4096,
        max_query_tokens: int = 64,
        device: str = "cpu",
    ) -> None:
        raw_salt = key_salt if key_salt is not None else salt
        self.key_salt: bytes = _normalize_key(raw_salt)
        self.salt: bytes = self.key_salt  # alias matching ZeroPlaintextLexBloom
        self.k1: float = float(k1)
        self.b: float = float(b)
        if not math.isfinite(self.k1) or self.k1 < 0.0:
            raise ValueError(f"k1 must be a finite non-negative float, got {k1}")
        if not math.isfinite(self.b) or self.b < 0.0 or self.b > 1.0:
            raise ValueError(f"b must be a finite float in [0, 1], got {b}")
        self.max_doc_tokens: int = max(1, int(max_doc_tokens))
        self.max_query_tokens: int = max(1, int(max_query_tokens))
        self.device: str = str(device)

        # Compacted BMW binary arrays (exact C99 `_fast_cpu.c` contract)
        self.term_hashes: np.ndarray = np.zeros(0, dtype=np.uint64)
        self.term_offsets: np.ndarray = np.zeros(1, dtype=np.uint64)
        self.term_df: np.ndarray = np.zeros(0, dtype=np.uint32)
        self.dl_u16: np.ndarray = np.zeros(0, dtype=np.uint16)
        self.postings: np.ndarray = np.zeros(0, dtype=np.uint8)
        self._postings_mv: memoryview = memoryview(self.postings).cast("B")

        # Live entry / erasure / delta mutation tracking
        self.n_entries: int = 0
        self._erased_mask: np.ndarray = np.zeros(0, dtype=bool)
        self._n_erased: int = 0
        self._n_erased_persisted: int = 0
        self._total_dl: int = 0
        self._compacted_n: int = 0
        self._compacted_avgdl: float = 1.0

        self._superseded_mask: np.ndarray = np.zeros(0, dtype=bool)
        self._n_superseded: int = 0
        self._delta_postings: dict[int, dict[int, int]] = {}
        self._doc_terms_delta: dict[int, list[int]] = {}

    @property
    def erased_mask(self) -> np.ndarray:
        return self._erased_mask

    @property
    def n_live(self) -> int:
        return max(0, self.n_entries - self._n_erased - self._n_erased_persisted)

    @property
    def avgdl(self) -> float:
        nl = self.n_live
        if nl <= 0 or self._total_dl <= 0:
            return 1.0
        return max(1.0, float(self._total_dl) / float(nl))

    @property
    def vocab_size(self) -> int:
        if not self._delta_postings:
            return int(self.term_hashes.shape[0])
        comp_v = int(self.term_hashes.shape[0])
        extra = 0
        for h in self._delta_postings:
            if self._lookup_term_idx(h) < 0:
                extra += 1
        return comp_v + extra

    def _lookup_term_idx(self, h: int) -> int:
        v = int(self.term_hashes.shape[0])
        if v == 0:
            return -1
        h_u64 = np.uint64(h)
        pos = int(np.searchsorted(self.term_hashes, h_u64))
        if pos < v and self.term_hashes[pos] == h_u64:
            return pos
        return -1

    def _build_compacted_from_map(
        self,
        postings_map: dict[int, list[tuple[int, int]]],
        avgdl_use: float,
    ) -> None:
        if not postings_map:
            self.term_hashes = np.zeros(0, dtype=np.uint64)
            self.term_offsets = np.zeros(1, dtype=np.uint64)
            self.term_df = np.zeros(0, dtype=np.uint32)
            self.postings = np.zeros(0, dtype=np.uint8)
            self._postings_mv = memoryview(self.postings).cast("B")
            self._compacted_n = self.n_entries
            self._compacted_avgdl = max(1.0, float(avgdl_use))
            return

        sorted_hashes = sorted(postings_map.keys())
        v = len(sorted_hashes)
        term_hashes = np.asarray(sorted_hashes, dtype=np.uint64)
        term_offsets = np.empty(v + 1, dtype=np.uint64)
        term_df = np.empty(v, dtype=np.uint32)

        chunks: list[bytes] = []
        byte_pos = 0
        dl_u16 = self.dl_u16
        k1, b = self.k1, self.b
        avgdl_c = max(1.0, float(avgdl_use))

        for ti, h in enumerate(sorted_hashes):
            plist = postings_map[h]
            term_offsets[ti] = byte_pos
            term_df[ti] = len(plist)
            n_p = len(plist)
            for s0 in range(0, n_p, BMW_BLOCK_SIZE):
                blk = _encode_bmw_block(plist[s0 : s0 + BMW_BLOCK_SIZE], dl_u16, k1, b, avgdl_c)
                chunks.append(blk)
                byte_pos += len(blk)
        term_offsets[v] = byte_pos

        raw_bytes = b"".join(chunks)
        self.term_hashes = np.ascontiguousarray(term_hashes, dtype=np.uint64)
        self.term_offsets = np.ascontiguousarray(term_offsets, dtype=np.uint64)
        self.term_df = np.ascontiguousarray(term_df, dtype=np.uint32)
        self.postings = np.frombuffer(raw_bytes, dtype=np.uint8).copy()
        self._postings_mv = memoryview(self.postings).cast("B")
        self._compacted_n = self.n_entries
        self._compacted_avgdl = avgdl_c

    def _hash_doc_tokens(
        self,
        text: str,
        hash_cache: dict[tuple[str, bool], int] | None = None,
    ) -> tuple[dict[int, int], int]:
        """Tokenize & hash one document into `(hash_u64 -> clamped_tf, doc_len)`."""
        w_cnt, c_cnt, doc_len = extract_bm25_tokens(text, max_tokens=self.max_doc_tokens)
        key = self.key_salt
        merged: dict[int, int] = {}
        if hash_cache is not None:
            for tok, tf in w_cnt.items():
                ck = (tok, False)
                h = hash_cache.get(ck)
                if h is None:
                    h = _hash_token_u64(tok, False, key)
                    hash_cache[ck] = h
                prev = merged.get(h, 0)
                nv = prev + tf
                merged[h] = 255 if nv > 255 else nv
            for tok, tf in c_cnt.items():
                ck = (tok, True)
                h = hash_cache.get(ck)
                if h is None:
                    h = _hash_token_u64(tok, True, key)
                    hash_cache[ck] = h
                prev = merged.get(h, 0)
                nv = prev + tf
                merged[h] = 255 if nv > 255 else nv
        else:
            for tok, tf in w_cnt.items():
                h = _hash_token_u64(tok, False, key)
                prev = merged.get(h, 0)
                nv = prev + tf
                merged[h] = 255 if nv > 255 else nv
            for tok, tf in c_cnt.items():
                h = _hash_token_u64(tok, True, key)
                prev = merged.get(h, 0)
                nv = prev + tf
                merged[h] = 255 if nv > 255 else nv
        return merged, doc_len

    def add_batch(self, texts: list[str]) -> dict[str, Any]:
        """Index a batch of texts. Builds compacted BMW blocks directly on an empty index,
        or appends cleanly into live delta postings on subsequent incremental batches.
        """
        if not texts:
            return {
                "n_entries": self.n_entries,
                "vocab_size": int(self.term_hashes.shape[0]),
                "memory_mb": round(self.memory_bytes() / 1048576.0, 3),
            }

        n_new = len(texts)
        has_native = bool(getattr(_simd_cpu, "HAS_NATIVE_SIMD", False))

        if self.n_entries == 0:
            c_build_fn = getattr(_simd_cpu, "kbm25_build_batch", None) if has_native else None
            if c_build_fn is not None:
                fold_u16, flags_u8 = _resolve_batch_luts(texts)
                th_raw, to_raw, df_raw, po_raw, dl_raw, total_dl_raw = c_build_fn(
                    texts,
                    self.key_salt,
                    float(self.k1),
                    float(self.b),
                    int(self.max_doc_tokens),
                    fold_u16,
                    flags_u8,
                    self._hash_doc_tokens,
                )
                self.term_hashes = _as_u_arr(th_raw, np.uint64)
                self.term_offsets = _as_u_arr(to_raw, np.uint64)
                self.term_df = _as_u_arr(df_raw, np.uint32)
                self.postings = _as_u_arr(po_raw, np.uint8)
                self._postings_mv = memoryview(self.postings).cast("B")
                self.dl_u16 = _as_u_arr(dl_raw, np.uint16)
                self.n_entries = n_new
                self._erased_mask = np.zeros(n_new, dtype=bool)
                self._superseded_mask = np.zeros(n_new, dtype=bool)
                self._n_erased = 0
                self._n_erased_persisted = 0
                self._n_superseded = 0
                self._total_dl = int(total_dl_raw)
                self._delta_postings.clear()
                self._doc_terms_delta.clear()
                self._compacted_n = n_new
                self._compacted_avgdl = self.avgdl
            else:
                # Local ephemeral cache: speeds up batch hashing while retaining ZERO plaintext strings on `self`
                local_cache: dict[tuple[str, bool], int] = {}
                dl_arr = np.empty(n_new, dtype=np.uint16)
                postings_map: dict[int, list[tuple[int, int]]] = {}
                total_dl = 0
                for rid, txt in enumerate(texts):
                    h_tfs, doc_len = self._hash_doc_tokens(txt, local_cache)
                    dl_arr[rid] = np.uint16(doc_len)
                    total_dl += doc_len
                    for h, tf in h_tfs.items():
                        plist = postings_map.get(h)
                        if plist is None:
                            postings_map[h] = [(rid, tf)]
                        else:
                            plist.append((rid, tf))

                self.dl_u16 = dl_arr
                self.n_entries = n_new
                self._erased_mask = np.zeros(n_new, dtype=bool)
                self._superseded_mask = np.zeros(n_new, dtype=bool)
                self._n_erased = 0
                self._n_erased_persisted = 0
                self._n_superseded = 0
                self._total_dl = total_dl
                self._delta_postings.clear()
                self._doc_terms_delta.clear()
                self._build_compacted_from_map(postings_map, self.avgdl)
        else:
            old_n = self.n_entries
            new_n = old_n + n_new
            c_tok_fn = getattr(_simd_cpu, "kbm25_tokenize_batch", None) if has_native else None
            if c_tok_fn is not None:
                fold_u16, flags_u8 = _resolve_batch_luts(texts)
                ph_raw, pd_raw, pt_raw, dl_raw, added_dl_raw = c_tok_fn(
                    texts,
                    self.key_salt,
                    int(self.max_doc_tokens),
                    int(old_n),
                    fold_u16,
                    flags_u8,
                    self._hash_doc_tokens,
                )
                post_hashes = _as_u_arr(ph_raw, np.uint64)
                post_doc_ids = _as_u_arr(pd_raw, np.uint32)
                post_tfs = _as_u_arr(pt_raw, np.uint8)
                dl_new = _as_u_arr(dl_raw, np.uint16)
                added_dl = int(added_dl_raw)
                dp = self._delta_postings
                dtd = self._doc_terms_delta
                for h, rid, tf in zip(post_hashes.tolist(), post_doc_ids.tolist(), post_tfs.tolist()):
                    d_map = dp.get(h)
                    if d_map is None:
                        dp[h] = {rid: tf}
                    else:
                        d_map[rid] = tf
                    tlist = dtd.get(rid)
                    if tlist is None:
                        dtd[rid] = [h]
                    else:
                        tlist.append(h)
            else:
                local_cache = {}
                dl_new = np.empty(n_new, dtype=np.uint16)
                added_dl = 0
                for i, txt in enumerate(texts):
                    rid = old_n + i
                    h_tfs, doc_len = self._hash_doc_tokens(txt, local_cache)
                    dl_new[i] = np.uint16(doc_len)
                    added_dl += doc_len
                    if h_tfs:
                        terms_for_doc: list[int] = []
                        for h, tf in h_tfs.items():
                            d_map = self._delta_postings.get(h)
                            if d_map is None:
                                self._delta_postings[h] = {rid: tf}
                            else:
                                d_map[rid] = tf
                            terms_for_doc.append(h)
                        self._doc_terms_delta[rid] = terms_for_doc

            self.dl_u16 = np.ascontiguousarray(np.concatenate([self.dl_u16, dl_new]), dtype=np.uint16)
            self._erased_mask = np.concatenate([self._erased_mask, np.zeros(n_new, dtype=bool)])
            self._superseded_mask = np.concatenate([self._superseded_mask, np.zeros(n_new, dtype=bool)])
            self.n_entries = new_n
            self._total_dl += added_dl

        return {
            "n_entries": self.n_entries,
            "vocab_size": self.vocab_size,
            "avgdl": round(self.avgdl, 3),
            "memory_mb": round(self.memory_bytes() / 1048576.0, 3),
        }

    def _scrub_delta_row(self, rid: int) -> None:
        old_terms = self._doc_terms_delta.pop(rid, None)
        if old_terms is not None:
            for h in old_terms:
                d_map = self._delta_postings.get(h)
                if d_map is not None:
                    d_map.pop(rid, None)
                    if not d_map:
                        del self._delta_postings[h]

    def update_row(self, rid: int, new_text: str) -> None:
        """Update an existing record in-place via delta postings and superseded tracking."""
        idx = int(rid)
        if idx < 0 or idx >= self.n_entries:
            raise IndexError(f"KeyedBM25 record_id {idx} out of range [0, {self.n_entries})")

        self._scrub_delta_row(idx)
        if idx < self._compacted_n and not bool(self._superseded_mask[idx]):
            self._superseded_mask[idx] = True
            self._n_superseded += 1

        if bool(self._erased_mask[idx]):
            self._erased_mask[idx] = False
            self._n_erased -= 1
        else:
            old_dl = int(self.dl_u16[idx])
            self._total_dl -= old_dl
            if old_dl == 0 and self._n_erased_persisted > 0:
                self._n_erased_persisted -= 1

        h_tfs, doc_len = self._hash_doc_tokens(new_text, hash_cache=None)
        self.dl_u16[idx] = np.uint16(doc_len)
        self._total_dl += doc_len

        if h_tfs:
            terms_for_doc: list[int] = []
            for h, tf in h_tfs.items():
                d_map = self._delta_postings.get(h)
                if d_map is None:
                    self._delta_postings[h] = {idx: tf}
                else:
                    d_map[idx] = tf
                terms_for_doc.append(h)
            self._doc_terms_delta[idx] = terms_for_doc

    def erase_row(self, rid: int) -> None:
        """GDPR-clean row erasure: zeroes `dl_u16[rid]`, marks erased/superseded, scrubs delta RAM."""
        idx = int(rid)
        if idx < 0 or idx >= self.n_entries:
            raise IndexError(f"KeyedBM25 record_id {idx} out of range [0, {self.n_entries})")

        self._scrub_delta_row(idx)
        if idx < self._compacted_n and not bool(self._superseded_mask[idx]):
            self._superseded_mask[idx] = True
            self._n_superseded += 1

        if not bool(self._erased_mask[idx]):
            old_dl = int(self.dl_u16[idx])
            self._total_dl -= old_dl
            self.dl_u16[idx] = np.uint16(0)
            self._erased_mask[idx] = True
            if old_dl == 0 and self._n_erased_persisted > 0:
                self._n_erased_persisted -= 1
            self._n_erased += 1

    def _decode_term_all(self, tidx: int) -> list[tuple[int, int]]:
        """Decode all live (non-superseded, non-erased) postings of compacted term `tidx`."""
        start_off = int(self.term_offsets[tidx])
        end_off = int(self.term_offsets[tidx + 1])
        buf = self._postings_mv
        sup = self._superseded_mask
        erased = self._erased_mask
        has_sup = self._n_superseded > 0
        has_erased = self._n_erased > 0
        out: list[tuple[int, int]] = []
        pos = start_off
        while pos < end_off:
            if pos + _BMW_HDR_SIZE > end_off:
                raise SRMSecurityError("Truncated KeyedBM25 BMW block header during decode.")
            _max_doc, _q8, n_docs, payload_len = _BMW_HDR_STRUCT.unpack_from(buf, pos)
            p_start = pos + _BMW_HDR_SIZE
            p_end = p_start + payload_len
            if n_docs < 1 or n_docs > BMW_BLOCK_SIZE or p_end > end_off:
                raise SRMSecurityError("Corrupted KeyedBM25 BMW block header bounds during decode.")
            doc_ids, tfs = _decode_bmw_block(buf, p_start, n_docs, p_end)
            n_ent = self.n_entries
            for d in doc_ids:
                if d < 0 or d >= n_ent:
                    raise SRMSecurityError(f"Out-of-bounds doc_id {d} in KeyedBM25 postings (n_entries={n_ent}).")
            if has_sup or has_erased:
                for d, tf in zip(doc_ids, tfs):
                    if (not has_sup or not bool(sup[d])) and (not has_erased or not bool(erased[d])):
                        out.append((d, tf))
            else:
                out.extend(zip(doc_ids, tfs))
            pos = p_end
        return out

    def compact(self) -> None:
        """Merge all live compacted postings + delta postings into fresh 128-doc BMW blocks."""
        if (
            not self._delta_postings
            and self._n_superseded == 0
            and self._compacted_n == self.n_entries
        ):
            return

        erased = self._erased_mask
        has_erased = self._n_erased > 0
        c_cmp_fn = (
            getattr(_simd_cpu, "kbm25_compact_merge", None)
            if getattr(_simd_cpu, "HAS_NATIVE_SIMD", False)
            else None
        )
        if c_cmp_fn is not None:
            if self.n_entries > 0:
                if has_erased:
                    self._total_dl = int(self.dl_u16[~erased].astype(np.int64).sum())
                else:
                    self._total_dl = int(self.dl_u16.astype(np.int64).sum())
            else:
                self._total_dl = 0
            avgdl_use = self.avgdl

            if self._delta_postings:
                n_del = sum(len(m) for m in self._delta_postings.values())
                if n_del > 0:
                    dh = np.empty(n_del, dtype=np.uint64)
                    dd = np.empty(n_del, dtype=np.uint32)
                    dt = np.empty(n_del, dtype=np.uint8)
                    pos = 0
                    for h, d_map in self._delta_postings.items():
                        m_len = len(d_map)
                        if m_len == 0:
                            continue
                        dh[pos : pos + m_len] = h
                        dd[pos : pos + m_len] = list(d_map.keys())
                        dt[pos : pos + m_len] = list(d_map.values())
                        pos += m_len
                    if pos < n_del:
                        dh, dd, dt = dh[:pos], dd[:pos], dt[:pos]
                else:
                    dh = dd = dt = None
            else:
                dh = dd = dt = None

            sup_u8 = (
                np.ascontiguousarray(self._superseded_mask, dtype=np.uint8)
                if self._n_superseded > 0
                else None
            )
            erased_u8 = (
                np.ascontiguousarray(erased, dtype=np.uint8)
                if has_erased
                else None
            )
            try:
                new_th, new_to, new_df, new_po = c_cmp_fn(
                    self.term_hashes,
                    self.term_offsets,
                    self.term_df,
                    self.postings,
                    int(self.term_hashes.shape[0]),
                    self.dl_u16,
                    int(self.n_entries),
                    float(self.k1),
                    float(self.b),
                    float(avgdl_use),
                    sup_u8,
                    erased_u8,
                    dh,
                    dd,
                    dt,
                )
            except ValueError as exc:
                raise SRMSecurityError(str(exc)) from exc

            self.term_hashes = _as_u_arr(new_th, np.uint64)
            self.term_offsets = _as_u_arr(new_to, np.uint64)
            self.term_df = _as_u_arr(new_df, np.uint32)
            self.postings = _as_u_arr(new_po, np.uint8)
            self._postings_mv = memoryview(self.postings).cast("B")
            self._delta_postings.clear()
            self._doc_terms_delta.clear()
            self._superseded_mask.fill(False)
            self._n_superseded = 0
            self._compacted_n = self.n_entries
            self._compacted_avgdl = max(1.0, float(avgdl_use))
            return

        merged_map: dict[int, list[tuple[int, int]]] = {}

        # 1. Decode all live non-superseded compacted postings
        v_old = int(self.term_hashes.shape[0])
        for ti in range(v_old):
            h = int(self.term_hashes[ti])
            live_pairs = self._decode_term_all(ti)
            if live_pairs:
                merged_map[h] = live_pairs

        # 2. Merge live delta postings (guaranteed disjoint from non-superseded compacted postings)
        for h, d_map in self._delta_postings.items():
            if not d_map:
                continue
            delta_pairs = [
                (d, tf) for d, tf in d_map.items() if (not has_erased or not bool(erased[d]))
            ]
            if not delta_pairs:
                continue
            existing = merged_map.get(h)
            if existing is None:
                delta_pairs.sort(key=lambda x: x[0])
                merged_map[h] = delta_pairs
            else:
                existing.extend(delta_pairs)
                existing.sort(key=lambda x: x[0])

        # 3. Recompute exact _total_dl over live rows and rebuild BMW blocks
        if self.n_entries > 0:
            if has_erased:
                self._total_dl = int(self.dl_u16[~erased].astype(np.int64).sum())
            else:
                self._total_dl = int(self.dl_u16.astype(np.int64).sum())
        else:
            self._total_dl = 0

        self._delta_postings.clear()
        self._doc_terms_delta.clear()
        self._superseded_mask.fill(False)
        self._n_superseded = 0
        self._build_compacted_from_map(merged_map, self.avgdl)

    def memory_bytes(self) -> int:
        base = (
            int(self.term_hashes.nbytes)
            + int(self.term_offsets.nbytes)
            + int(self.term_df.nbytes)
            + int(self.dl_u16.nbytes)
            + int(self.postings.nbytes)
        )
        if self._delta_postings:
            delta_entries = sum(len(m) for m in self._delta_postings.values())
            base += delta_entries * 16
        return base

    # ------------------------------------------------------------------
    # Serialization (`state_dict`, `export_tensors`, `from_tensors`)
    # ------------------------------------------------------------------

    def state_dict(self) -> dict[str, np.ndarray]:
        """Compact any live mutations and export exact `.srm` v2 tensors.

        Exported keys:
          - `"kbm25.term_hashes"` (`uint64[V]`)
          - `"kbm25.term_offsets"` (`uint64[V + 1]`)
          - `"kbm25.term_df"` (`uint32[V]`)
          - `"kbm25.dl_u16"` (`uint16[N]`)
          - `"kbm25.postings_zstd"` (zstd level 3 if `zstandard` installed & smaller than raw)
            OR `"kbm25.postings"` (`uint8[B]`)
        """
        if self._delta_postings or self._n_superseded > 0 or self._compacted_n != self.n_entries:
            self.compact()

        tensors: dict[str, np.ndarray] = {
            "kbm25.term_hashes": np.ascontiguousarray(self.term_hashes, dtype=np.uint64),
            "kbm25.term_offsets": np.ascontiguousarray(self.term_offsets, dtype=np.uint64),
            "kbm25.term_df": np.ascontiguousarray(self.term_df, dtype=np.uint32),
            "kbm25.dl_u16": np.ascontiguousarray(self.dl_u16, dtype=np.uint16),
        }
        raw_post = np.ascontiguousarray(self.postings, dtype=np.uint8)
        if HAS_ZSTD and raw_post.nbytes > 0:
            mv_post = memoryview(raw_post).cast("B")
            threads = min(8, max(1, int(_simd_cpu.get_num_threads()))) if raw_post.nbytes >= (1024 * 1024) else 1
            if threads > 1:
                try:
                    comp = _zstd.ZstdCompressor(level=3, threads=threads).compress(mv_post)
                except Exception:
                    comp = _zstd.ZstdCompressor(level=3).compress(mv_post)
            else:
                comp = _zstd.ZstdCompressor(level=3).compress(mv_post)
            if len(comp) < raw_post.nbytes:
                tensors["kbm25.postings_zstd"] = np.frombuffer(comp, dtype=np.uint8).copy()
            else:
                tensors["kbm25.postings"] = raw_post
        else:
            tensors["kbm25.postings"] = raw_post
        if self._n_erased > 0 and self._erased_mask.shape[0] == self.n_entries:
            tensors["kbm25.erased_mask"] = np.ascontiguousarray(self._erased_mask.astype(np.uint8))
        return tensors

    def export_meta(self, omit_salt: bool = False) -> dict[str, Any]:
        """Export zero-plaintext metadata dictionary accompanying `state_dict()`."""
        meta: dict[str, Any] = {
            "n_entries": int(self.n_entries),
            "n_live": int(self.n_live),
            "avgdl": float(self._compacted_avgdl),
            "vocab_size": int(self.term_hashes.shape[0]),
            "postings_nbytes": int(self.postings.nbytes),
            "k1": float(self.k1),
            "b": float(self.b),
            "block_size": int(BMW_BLOCK_SIZE),
        }
        if not omit_salt:
            meta["salt_hex"] = self.key_salt.hex()
        return meta

    def export_tensors(self, omit_salt: bool = False) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Compact and export `(tensors, meta)` matching `ConformalRaBitQ`/`IVFRaBitQIndex`."""
        tensors = self.state_dict()
        meta = self.export_meta(omit_salt=omit_salt)
        return tensors, meta

    @classmethod
    def from_tensors(
        cls,
        tensors: dict[str, np.ndarray],
        meta: dict[str, Any],
        key_salt: bytes | None = None,
        *,
        device: str = "cpu",
    ) -> "KeyedBM25":
        """Strictly validate and deserialize a `KeyedBM25` index from `.srm` v2 tensors + metadata.

        Fails closed with `SRMSecurityError` on missing keys, wrong shapes/dtypes, unsorted or
        duplicate `term_hashes`, non-monotonic `term_offsets`, `dl_u16` length mismatch, invalid
        `term_df`, or zstd zip-bombs exceeding expected uncompressed length.
        """
        if not isinstance(tensors, dict):
            raise SRMSecurityError("KeyedBM25 tensors must be a dict.")
        if not isinstance(meta, dict):
            raise SRMSecurityError("KeyedBM25 metadata must be a dict.")

        for req_k in ("kbm25.term_hashes", "kbm25.term_offsets", "kbm25.term_df", "kbm25.dl_u16"):
            if req_k not in tensors:
                raise SRMSecurityError(f"Missing required KeyedBM25 tensor: {req_k!r}")

        has_raw = "kbm25.postings" in tensors
        has_zstd = "kbm25.postings_zstd" in tensors
        if has_raw == has_zstd:
            raise SRMSecurityError(
                "KeyedBM25 tensors must include exactly one of 'kbm25.postings' or 'kbm25.postings_zstd'."
            )

        th_raw = tensors["kbm25.term_hashes"]
        to_raw = tensors["kbm25.term_offsets"]
        df_raw = tensors["kbm25.term_df"]
        dl_raw = tensors["kbm25.dl_u16"]
        p_raw = tensors["kbm25.postings_zstd"] if has_zstd else tensors["kbm25.postings"]

        if not isinstance(th_raw, np.ndarray) or th_raw.ndim != 1 or th_raw.dtype != np.uint64:
            raise SRMSecurityError("Invalid kbm25.term_hashes: expected 1D uint64 array.")
        if not isinstance(to_raw, np.ndarray) or to_raw.ndim != 1 or to_raw.dtype != np.uint64:
            raise SRMSecurityError("Invalid kbm25.term_offsets: expected 1D uint64 array.")
        if not isinstance(df_raw, np.ndarray) or df_raw.ndim != 1 or df_raw.dtype != np.uint32:
            raise SRMSecurityError("Invalid kbm25.term_df: expected 1D uint32 array.")
        if not isinstance(dl_raw, np.ndarray) or dl_raw.ndim != 1 or dl_raw.dtype != np.uint16:
            raise SRMSecurityError("Invalid kbm25.dl_u16: expected 1D uint16 array.")
        if not isinstance(p_raw, np.ndarray) or p_raw.ndim != 1 or p_raw.dtype != np.uint8:
            raise SRMSecurityError("Invalid kbm25.postings: expected 1D uint8 array.")

        v = int(th_raw.shape[0])
        if int(to_raw.shape[0]) != v + 1:
            raise SRMSecurityError(
                f"kbm25.term_offsets length {to_raw.shape[0]} != vocab_size + 1 ({v + 1})."
            )
        if int(df_raw.shape[0]) != v:
            raise SRMSecurityError(f"kbm25.term_df length {df_raw.shape[0]} != vocab_size ({v}).")

        n_entries = int(dl_raw.shape[0])
        if "n_entries" in meta:
            m_ne = meta["n_entries"]
            if isinstance(m_ne, bool) or not isinstance(m_ne, (int, np.integer)) or int(m_ne) < 0:
                raise SRMSecurityError(f"Invalid KeyedBM25 meta.n_entries: {m_ne!r}")
            if int(m_ne) != n_entries:
                raise SRMSecurityError(
                    f"kbm25.dl_u16 length ({n_entries}) != meta.n_entries ({int(m_ne)})."
                )

        if "vocab_size" in meta:
            m_vs = meta["vocab_size"]
            if isinstance(m_vs, bool) or not isinstance(m_vs, (int, np.integer)) or int(m_vs) != v:
                raise SRMSecurityError(f"KeyedBM25 vocab_size mismatch: meta={m_vs!r}, tensor={v}.")

        if "block_size" in meta:
            m_bs = meta["block_size"]
            if isinstance(m_bs, bool) or not isinstance(m_bs, (int, np.integer)) or int(m_bs) != BMW_BLOCK_SIZE:
                raise SRMSecurityError(
                    f"Unsupported KeyedBM25 block_size={m_bs!r}; expected {BMW_BLOCK_SIZE}."
                )

        n_live = n_entries
        if "n_live" in meta:
            m_nl = meta["n_live"]
            if isinstance(m_nl, bool) or not isinstance(m_nl, (int, np.integer)):
                raise SRMSecurityError(f"Invalid KeyedBM25 meta.n_live: {m_nl!r}")
            n_live = int(m_nl)
            if n_live < 0 or n_live > n_entries:
                raise SRMSecurityError(
                    f"Invalid KeyedBM25 meta.n_live={n_live} for n_entries={n_entries}."
                )

        k1_raw = meta.get("k1", BM25_K1)
        b_raw = meta.get("b", BM25_B)
        if isinstance(k1_raw, bool) or isinstance(b_raw, bool):
            raise SRMSecurityError(f"Invalid KeyedBM25 parameters k1={k1_raw!r}, b={b_raw!r}.")
        try:
            k1 = float(k1_raw)
            b = float(b_raw)
        except (TypeError, ValueError) as exc:
            raise SRMSecurityError(f"Invalid KeyedBM25 parameters k1={k1_raw!r}, b={b_raw!r}.") from exc
        if (not math.isfinite(k1)) or k1 < 0.0 or (not math.isfinite(b)) or b < 0.0 or b > 1.0:
            raise SRMSecurityError(f"Invalid KeyedBM25 parameters k1={k1}, b={b}.")

        # Monotonicity and range checks
        if v > 1 and not bool(np.all(th_raw[1:] > th_raw[:-1])):
            raise SRMSecurityError("kbm25.term_hashes must be strictly monotonically increasing.")
        if int(to_raw[0]) != 0:
            raise SRMSecurityError(f"kbm25.term_offsets[0] must be 0, got {int(to_raw[0])}.")
        if v > 0:
            if not bool(np.all(to_raw[1:] >= to_raw[:-1])):
                raise SRMSecurityError("kbm25.term_offsets must be monotonically non-decreasing.")
            if bool(np.any(df_raw == 0)) or bool(np.any(df_raw > n_entries)):
                raise SRMSecurityError("kbm25.term_df contains out-of-range document frequencies.")
            # Every term with df >= 1 must occupy at least 1 header (8B) + 1 varint byte (1B) = 9B
            spans = to_raw[1:] - to_raw[:-1]
            if bool(np.any(spans < (_BMW_HDR_SIZE + 1))):
                raise SRMSecurityError("kbm25.term_offsets contains truncated term posting slice.")

        expected_bytes = int(to_raw[-1])
        if "postings_nbytes" in meta:
            m_pb = meta["postings_nbytes"]
            if isinstance(m_pb, bool) or not isinstance(m_pb, (int, np.integer)) or int(m_pb) != expected_bytes:
                raise SRMSecurityError(
                    f"KeyedBM25 postings_nbytes mismatch: meta={m_pb!r}, term_offsets[-1]={expected_bytes}."
                )

        # Tight mathematical upper bound on valid uncompressed posting size (blocks forged huge offsets & RLE DoS)
        total_dl = int(dl_raw.astype(np.int64).sum()) if n_entries > 0 else 0
        n_nonempty = int(np.count_nonzero(dl_raw > 0)) if n_entries > 0 else 0
        if v == 0:
            max_exact_bytes = 0
        else:
            df_u64 = df_raw.astype(np.uint64)
            n_blocks_total = int(((df_u64 + np.uint64(BMW_BLOCK_SIZE - 1)) // np.uint64(BMW_BLOCK_SIZE)).sum())
            total_postings = int(df_u64.sum())
            # Cross-check posting count against non-empty document lengths: zero-length corpus cannot hold vocabulary
            # terms, no term can exceed n_nonempty docs, and a single delimited path/URL/code token (dl=1) may emit
            # up to _MAX_INPUT_CHARS // 2 subparts (exact tokenizer ceiling, zero false rejects on long paths/URLs).
            if total_dl == 0 or n_nonempty == 0:
                raise SRMSecurityError(
                    f"KeyedBM25 vocab_size={v} is inconsistent with zero total document length (dl_u16 all zero)."
                )
            if bool(np.any(df_raw > n_nonempty)):
                raise SRMSecurityError(
                    f"KeyedBM25 term_df exceeds non-empty document count ({n_nonempty})."
                )
            max_postings_from_dl = n_nonempty * (_MAX_INPUT_CHARS // 2)
            if total_postings > max_postings_from_dl:
                raise SRMSecurityError(
                    f"KeyedBM25 total postings ({total_postings}) exceeds bound from dl_u16 ({max_postings_from_dl})."
                )
            # Each block has 8-byte header; each posting is at most 5B LEB128 (33-bit) + 1B TF = 6B
            max_exact_bytes = n_blocks_total * _BMW_HDR_SIZE + total_postings * 6

        if expected_bytes > _MAX_POSTINGS_BYTES or expected_bytes > max_exact_bytes:
            raise SRMSecurityError(
                f"KeyedBM25 expected postings size ({expected_bytes} B) exceeds valid bound "
                f"({min(_MAX_POSTINGS_BYTES, max_exact_bytes)} B)."
            )

        if has_zstd:
            postings = _safe_zstd_decompress_u8(
                memoryview(np.ascontiguousarray(p_raw, dtype=np.uint8)).cast("B"),
                expected_bytes=expected_bytes,
            )
        else:
            postings = np.ascontiguousarray(p_raw, dtype=np.uint8).copy()
            if int(postings.shape[0]) != expected_bytes:
                raise SRMSecurityError(
                    f"kbm25.postings length ({postings.shape[0]}) != term_offsets[-1] ({expected_bytes})."
                )

        # Resolve key salt
        if key_salt is not None:
            resolved_salt = bytes(key_salt)
        elif "salt_hex" in meta and meta["salt_hex"] is not None:
            sh = meta["salt_hex"]
            if not isinstance(sh, str):
                raise SRMSecurityError("Invalid KeyedBM25 meta.salt_hex type.")
            try:
                resolved_salt = bytes.fromhex(sh)
            except ValueError as exc:
                raise SRMSecurityError(f"Invalid KeyedBM25 meta.salt_hex: {exc}") from exc
        else:
            resolved_salt = _DEFAULT_KEY_SALT

        obj = cls(key_salt=resolved_salt, k1=k1, b=b, device=device)
        obj.term_hashes = np.ascontiguousarray(th_raw, dtype=np.uint64).copy()
        obj.term_offsets = np.ascontiguousarray(to_raw, dtype=np.uint64).copy()
        obj.term_df = np.ascontiguousarray(df_raw, dtype=np.uint32).copy()
        obj.dl_u16 = np.ascontiguousarray(dl_raw, dtype=np.uint16).copy()
        obj.postings = postings
        obj._postings_mv = memoryview(obj.postings).cast("B")

        obj.n_entries = n_entries
        if "kbm25.erased_mask" in tensors:
            em_raw = tensors["kbm25.erased_mask"]
            if (
                not isinstance(em_raw, np.ndarray)
                or em_raw.ndim != 1
                or em_raw.dtype != np.uint8
                or int(em_raw.shape[0]) != n_entries
            ):
                raise SRMSecurityError("Invalid kbm25.erased_mask shape/dtype.")
            if em_raw.size > 0 and bool(np.any(em_raw > 1)):
                raise SRMSecurityError("kbm25.erased_mask must contain binary {0, 1} values.")
            obj._erased_mask = em_raw.astype(bool).copy()
            obj._n_erased = int(np.count_nonzero(obj._erased_mask))
            if "n_live" in meta and (n_entries - obj._n_erased) != n_live:
                raise SRMSecurityError(
                    f"kbm25.erased_mask count ({obj._n_erased}) inconsistent with meta.n_live={n_live} (n_entries={n_entries})."
                )
            if obj._n_erased > 0 and bool(np.any(obj.dl_u16[obj._erased_mask] != 0)):
                raise SRMSecurityError("kbm25.erased_mask marks a row with non-zero dl_u16.")
            obj._n_erased_persisted = 0
        else:
            n_missing_live = max(0, n_entries - n_live)
            zero_dl_mask = obj.dl_u16 == 0
            n_zero_dl = int(zero_dl_mask.sum())
            if n_missing_live > n_zero_dl:
                raise SRMSecurityError(
                    f"KeyedBM25 meta.n_live={n_live} implies {n_missing_live} erased rows, "
                    f"exceeding {n_zero_dl} zero-length rows in kbm25.dl_u16."
                )
            if n_missing_live > 0 and n_zero_dl == n_missing_live:
                obj._erased_mask = zero_dl_mask.copy()
                obj._n_erased = n_missing_live
                obj._n_erased_persisted = 0
            else:
                obj._erased_mask = np.zeros(n_entries, dtype=bool)
                obj._n_erased = 0
                obj._n_erased_persisted = n_missing_live
        obj._superseded_mask = np.zeros(n_entries, dtype=bool)
        obj._n_superseded = 0
        obj._compacted_n = n_entries
        obj._total_dl = int(obj.dl_u16[~obj._erased_mask].astype(np.int64).sum()) if n_entries > 0 else 0

        if "avgdl" in meta:
            avg_raw = meta["avgdl"]
            if isinstance(avg_raw, bool):
                raise SRMSecurityError(f"Invalid KeyedBM25 meta.avgdl: {avg_raw!r}")
            try:
                m_avgdl = float(avg_raw)
            except (TypeError, ValueError) as exc:
                raise SRMSecurityError(f"Invalid KeyedBM25 meta.avgdl: {avg_raw!r}") from exc
            if not math.isfinite(m_avgdl) or m_avgdl <= 0.0:
                raise SRMSecurityError(f"Invalid KeyedBM25 meta.avgdl: {avg_raw!r}")
            obj._compacted_avgdl = max(1.0, m_avgdl)
        else:
            obj._compacted_avgdl = obj.avgdl
        return obj

    # ------------------------------------------------------------------
    # Query Preparation, Exact DF, Block-Max WAND Search & Scoring
    # ------------------------------------------------------------------

    def prepare_query(self, query: str) -> tuple[np.ndarray, np.ndarray, bool, int]:
        """Prepare `(word_hashes_u64, code_hashes_u64, has_code, n_qtoks)` for search or C99 engine."""
        w_cnt, c_cnt, q_len = extract_bm25_tokens(query, max_tokens=self.max_query_tokens)
        key = self.key_salt

        w_hashes: list[int] = []
        w_seen: set[int] = set()
        for tok in w_cnt:
            h = _hash_token_u64(tok, False, key)
            if h not in w_seen:
                w_seen.add(h)
                w_hashes.append(h)

        c_hashes: list[int] = []
        c_seen: set[int] = set()
        for tok in c_cnt:
            h = _hash_token_u64(tok, True, key)
            if h not in c_seen:
                c_seen.add(h)
                c_hashes.append(h)

        w_arr = np.asarray(w_hashes, dtype=np.uint64)
        c_arr = np.asarray(c_hashes, dtype=np.uint64)
        has_code = c_arr.size > 0
        n_qtoks = int(q_len) if q_len > 0 else int(w_arr.size + c_arr.size)
        return w_arr, c_arr, has_code, n_qtoks

    def _resolve_active_mask(
        self,
        active_mask: np.ndarray | Any | None = None,
        tombstones: set[int] | None = None,
    ) -> np.ndarray | None:
        mask_np: np.ndarray | None = None
        if active_mask is not None:
            if hasattr(active_mask, "detach") and hasattr(active_mask, "cpu"):
                mask_np = active_mask.detach().cpu().numpy().astype(bool)
            else:
                mask_np = np.asarray(active_mask, dtype=bool)
            if mask_np.shape != (self.n_entries,):
                raise ValueError(
                    f"active_mask shape {mask_np.shape} != expected ({self.n_entries},)"
                )
        if self._n_erased > 0:
            if mask_np is None:
                mask_np = ~self._erased_mask
            else:
                mask_np = mask_np & (~self._erased_mask)
        if tombstones:
            if mask_np is None:
                mask_np = np.ones(self.n_entries, dtype=bool)
            else:
                mask_np = mask_np.copy()
            for tid in tombstones:
                ti = int(tid)
                if 0 <= ti < self.n_entries:
                    mask_np[ti] = False
        return mask_np

    def _count_superseded_in_compacted_term(self, tidx: int, sup_ids: list[int]) -> int:
        """Count how many sorted `sup_ids` appear in compacted term `tidx` using block-skipping."""
        if not sup_ids:
            return 0
        start_off = int(self.term_offsets[tidx])
        end_off = int(self.term_offsets[tidx + 1])
        buf = self._postings_mv
        pos = start_off
        s_idx = 0
        n_sup = len(sup_ids)
        count = 0
        while pos < end_off and s_idx < n_sup:
            if pos + _BMW_HDR_SIZE > end_off:
                raise SRMSecurityError("Truncated KeyedBM25 BMW block header during superseded count.")
            max_doc, _q8, n_docs, payload_len = _BMW_HDR_STRUCT.unpack_from(buf, pos)
            p_start = pos + _BMW_HDR_SIZE
            p_end = p_start + payload_len
            if n_docs < 1 or n_docs > BMW_BLOCK_SIZE or p_end > end_off:
                raise SRMSecurityError("Corrupted KeyedBM25 BMW block header bounds during superseded count.")
            if max_doc < sup_ids[s_idx]:
                pos = p_end
                continue
            doc_ids, _ = _decode_bmw_block(buf, p_start, n_docs, p_end)
            b_idx = 0
            n_b = len(doc_ids)
            while s_idx < n_sup and sup_ids[s_idx] <= max_doc:
                target = sup_ids[s_idx]
                b_idx = bisect_left(doc_ids, target, b_idx)
                if b_idx < n_b and doc_ids[b_idx] == target:
                    count += 1
                    b_idx += 1
                s_idx += 1
            pos = p_end
        return count

    def _resolve_query_terms(
        self,
        q_hashes: np.ndarray,
        sup_ids: list[int] | None,
    ) -> tuple[list[tuple[int, int, float]], float, list[float]]:
        """Resolve each query hash into `(h, compacted_tidx_or_neg1, exact_idf)`, total `I_q`, and all IDFs."""
        n_live = self.n_live
        resolved: list[tuple[int, int, float]] = []
        idfs: list[float] = []
        i_total = 0.0
        for h_raw in q_hashes.tolist():
            h = int(h_raw)
            tidx = self._lookup_term_idx(h)
            c_df = int(self.term_df[tidx]) if tidx >= 0 else 0
            if tidx >= 0 and sup_ids:
                c_df -= self._count_superseded_in_compacted_term(tidx, sup_ids)
                if c_df < 0:
                    c_df = 0
            d_map = self._delta_postings.get(h) if self._delta_postings else None
            d_df = len(d_map) if d_map else 0
            exact_df = c_df + d_df
            idf = _bm25_idf(exact_df, n_live)
            idfs.append(idf)
            i_total += idf
            if exact_df > 0:
                resolved.append((h, tidx, idf))
        return resolved, i_total, idfs

    def _bmw_search_compacted_python(
        self,
        resolved: list[tuple[int, int, float]],
        topk: int,
        avgdl: float,
        compacted_mask: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact pure-Python Block-Max WAND over compacted postings."""
        if topk <= 0 or not resolved or self._compacted_n == 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)

        ub_scale = (avgdl / self._compacted_avgdl) if avgdl > self._compacted_avgdl else 1.0
        buf = self._postings_mv
        cursors: list[_BMWCursor] = []
        for _h, tidx, idf in resolved:
            if tidx < 0 or idf <= 0.0:
                continue
            s_off = int(self.term_offsets[tidx])
            e_off = int(self.term_offsets[tidx + 1])
            if s_off < e_off:
                cur = _BMWCursor(buf, s_off, e_off, idf, self.k1, ub_scale=ub_scale)
                if cur.doc_id != _NO_MORE_DOCS:
                    cursors.append(cur)

        if not cursors:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)

        k1 = self.k1
        k1_p1 = k1 + 1.0
        one_m_b = 1.0 - self.b
        inv_avgdl = self.b / max(1.0, avgdl)
        dl_u16 = self.dl_u16

        # Min-heap of `(score, -doc_id)` so top-k keeps highest scores and smallest doc_ids on ties
        heap: list[tuple[float, int]] = []
        threshold = 0.0
        eps = 1e-5

        cursors.sort(key=lambda c: c.doc_id)

        while cursors:
            n_c = len(cursors)
            if len(heap) < topk:
                pivot_idx = 0
                pivot_doc = cursors[0].doc_id
            else:
                acc_ub = 0.0
                pivot_idx = -1
                thr_cmp = threshold - eps
                for j in range(n_c):
                    acc_ub += cursors[j].ub
                    if acc_ub >= thr_cmp:
                        pivot_idx = j
                        break
                if pivot_idx < 0:
                    break
                pivot_doc = cursors[pivot_idx].doc_id

            if pivot_doc == _NO_MORE_DOCS:
                break

            # Include all cursors aligned with pivot_doc
            end_idx = pivot_idx
            while end_idx + 1 < n_c and cursors[end_idx + 1].doc_id == pivot_doc:
                end_idx += 1

            # Block-Max upper-bound check before decoding/evaluating
            if len(heap) >= topk:
                bm_ub = 0.0
                min_block_max = _NO_MORE_DOCS
                for j in range(end_idx + 1):
                    b_max, b_ub = cursors[j].shallow_max_doc_and_ub(pivot_doc)
                    bm_ub += b_ub
                    if b_max < min_block_max:
                        min_block_max = b_max
                if bm_ub < threshold - eps:
                    next_target = _NO_MORE_DOCS if min_block_max == _NO_MORE_DOCS else (min_block_max + 1)
                    if end_idx + 1 < n_c and cursors[end_idx + 1].doc_id < next_target:
                        next_target = cursors[end_idx + 1].doc_id
                    if next_target <= pivot_doc:
                        next_target = pivot_doc + 1
                    for j in range(end_idx + 1):
                        cursors[j].advance(next_target)
                    cursors = [c for c in cursors if c.doc_id != _NO_MORE_DOCS]
                    cursors.sort(key=lambda c: c.doc_id)
                    continue

            if cursors[0].doc_id == pivot_doc:
                # All cursors 0..end_idx are at pivot_doc -> evaluate exact BM25 score
                if pivot_doc < 0 or pivot_doc >= self.n_entries:
                    raise SRMSecurityError(
                        f"Out-of-bounds doc_id {pivot_doc} in KeyedBM25 BMW block (n_entries={self.n_entries})."
                    )
                is_active = compacted_mask is None or bool(compacted_mask[pivot_doc])
                if is_active:
                    dl = int(dl_u16[pivot_doc])
                    k1_norm = k1 * (one_m_b + dl * inv_avgdl)
                    score = 0.0
                    for j in range(end_idx + 1):
                        tf = cursors[j].current_tf()
                        score += cursors[j].idf * ((tf * k1_p1) / (tf + k1_norm))
                    if score > 0.0:
                        score_f32 = float(np.float32(score))
                        item = (score_f32, -pivot_doc)
                        if len(heap) < topk:
                            heapq.heappush(heap, item)
                            if len(heap) == topk:
                                threshold = heap[0][0]
                        elif item > heap[0]:
                            heapq.heapreplace(heap, item)
                            threshold = heap[0][0]
                for j in range(end_idx + 1):
                    cursors[j].next_doc()
                cursors = [c for c in cursors if c.doc_id != _NO_MORE_DOCS]
                cursors.sort(key=lambda c: c.doc_id)
            else:
                # Advance cursors before pivot_doc up to pivot_doc
                for j in range(pivot_idx):
                    cursors[j].advance(pivot_doc)
                cursors = [c for c in cursors if c.doc_id != _NO_MORE_DOCS]
                cursors.sort(key=lambda c: c.doc_id)

        if not heap:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)

        heap.sort(key=lambda x: (-x[0], -x[1]))
        top_ids = np.asarray([-x[1] for x in heap], dtype=np.int64)
        top_scores = np.asarray([x[0] for x in heap], dtype=np.float32)
        return top_ids, top_scores

    def _build_c_qweights(
        self, q_hashes: np.ndarray, resolved: list[tuple[int, int, float]]
    ) -> tuple[np.ndarray, dict[int, float]] | None:
        """Compute exact float32 weights `exact_idf / idf_compacted` plus the matching per-hash
        effective IDF `idf_compacted * float(qw)` so C99 compacted scoring and Python delta scoring
        agree bit-for-bit even on exact BM25 score ties.
        """
        n_q = int(q_hashes.shape[0])
        if n_q == 0 or self.n_live <= 0:
            return None
        res_map = {h: (tidx, exact_idf) for h, tidx, exact_idf in resolved}
        qw = np.zeros(n_q, dtype=np.float32)
        eff_idf_map: dict[int, float] = {}
        n_live = int(self.n_live)
        for i, h_raw in enumerate(q_hashes.tolist()):
            h_int = int(h_raw)
            item = res_map.get(h_int)
            if item is None:
                continue
            tidx, exact_idf = item
            if tidx < 0 or exact_idf <= 0.0:
                continue
            c_df = int(self.term_df[tidx])
            if c_df <= 0:
                continue
            idf_c = _bm25_idf(min(c_df, n_live), n_live)
            if idf_c <= 0.0 or not math.isfinite(idf_c):
                return None
            w = exact_idf / idf_c
            if not (w > 0.0 and math.isfinite(w)):
                return None
            w_f32 = np.float32(w)
            qw[i] = w_f32
            eff_idf_map[h_int] = idf_c * float(w_f32)
        return qw, eff_idf_map

    def _bmw_search_raw(
        self,
        q_hashes: np.ndarray,
        resolved: list[tuple[int, int, float]],
        topk: int,
        avgdl: float,
        mask_np: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact top-k raw BM25 search across compacted BMW (C99 or Python) + live delta postings."""
        if topk <= 0 or q_hashes.size == 0 or self.n_entries == 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)

        is_clean_compacted = self._n_superseded == 0 and not self._delta_postings
        c_bmw_fn = (
            getattr(_simd_cpu, "kbm25_bmw_search", None)
            if (self.k1 == BM25_K1 and self.b == BM25_B)
            else None
        )

        if is_clean_compacted and c_bmw_fn is not None:
            q_weights = np.ones(q_hashes.shape[0], dtype=np.float32)
            comp_scores, comp_ids, _q_idfs = c_bmw_fn(
                self.term_hashes,
                self.term_offsets,
                self.term_df,
                self.postings,
                self.dl_u16,
                int(self.n_live),
                float(avgdl),
                q_hashes,
                q_weights,
                int(topk),
                active_mask=mask_np,
                build_avgdl=float(self._compacted_avgdl),
            )
            return (
                np.ascontiguousarray(comp_ids, dtype=np.int64).reshape(-1),
                np.ascontiguousarray(comp_scores, dtype=np.float32).reshape(-1),
            )

        # Build compacted mask excluding superseded rows
        if self._n_superseded > 0:
            if mask_np is None:
                compacted_mask: np.ndarray | None = ~self._superseded_mask
            else:
                compacted_mask = mask_np & (~self._superseded_mask)
        else:
            compacted_mask = mask_np

        c_eff_idfs: dict[int, float] | None = None
        if self._compacted_n == 0 or self.term_hashes.size == 0:
            comp_ids = np.empty(0, dtype=np.int64)
            comp_scores = np.empty(0, dtype=np.float32)
        else:
            c_qw_pair = self._build_c_qweights(q_hashes, resolved) if c_bmw_fn is not None else None
            if c_bmw_fn is not None and c_qw_pair is not None:
                c_qw, c_eff_idfs = c_qw_pair
                if bool(np.any(c_qw > 0.0)):
                    c_sc, c_id, _ = c_bmw_fn(
                        self.term_hashes,
                        self.term_offsets,
                        self.term_df,
                        self.postings,
                        self.dl_u16,
                        int(self.n_live),
                        float(avgdl),
                        q_hashes,
                        c_qw,
                        int(topk),
                        active_mask=compacted_mask,
                        build_avgdl=float(self._compacted_avgdl),
                    )
                    comp_ids = np.ascontiguousarray(c_id, dtype=np.int64).reshape(-1)
                    comp_scores = np.ascontiguousarray(c_sc, dtype=np.float32).reshape(-1)
                else:
                    comp_ids = np.empty(0, dtype=np.int64)
                    comp_scores = np.empty(0, dtype=np.float32)
            else:
                comp_ids, comp_scores = self._bmw_search_compacted_python(
                    resolved, topk=topk, avgdl=avgdl, compacted_mask=compacted_mask
                )

        if not self._delta_postings:
            return comp_ids, comp_scores

        # Score disjoint live delta docs using exact same per-term IDF & avgdl as compacted base
        delta_acc: dict[int, float] = {}
        k1 = self.k1
        k1_p1 = k1 + 1.0
        one_m_b = 1.0 - self.b
        inv_avgdl = self.b / max(1.0, avgdl)
        dl_u16 = self.dl_u16

        for h, _tidx, idf in resolved:
            if idf <= 0.0:
                continue
            d_map = self._delta_postings.get(h)
            if not d_map:
                continue
            use_idf = c_eff_idfs.get(h, idf) if c_eff_idfs is not None else idf
            for doc_id, tf in d_map.items():
                if mask_np is not None and not bool(mask_np[doc_id]):
                    continue
                dl = int(dl_u16[doc_id])
                sc = use_idf * ((tf * k1_p1) / (tf + k1 * (one_m_b + dl * inv_avgdl)))
                delta_acc[doc_id] = delta_acc.get(doc_id, 0.0) + sc

        if not delta_acc:
            return comp_ids, comp_scores

        # Merge disjoint compacted top-k and delta scores (using matching float32 precision for tie parity)
        merged: list[tuple[float, int]] = [
            (float(sc), int(did)) for did, sc in zip(comp_ids.tolist(), comp_scores.tolist()) if sc > 0.0
        ]
        for did, sc in delta_acc.items():
            if sc > 0.0:
                merged.append((float(np.float32(sc)), did))
        merged.sort(key=lambda x: (-x[0], x[1]))
        merged = merged[:topk]
        return (
            np.asarray([x[1] for x in merged], dtype=np.int64),
            np.asarray([x[0] for x in merged], dtype=np.float32),
        )

    def _score_candidates_raw(
        self,
        q_hashes: np.ndarray,
        resolved: list[tuple[int, int, float]],
        cand_ids: np.ndarray,
        avgdl: float,
        mask_np: np.ndarray | None,
    ) -> np.ndarray:
        """Exact raw BM25 scoring of `cand_ids` via C99 hook or block-skip gallop + delta merge."""
        n_c = int(cand_ids.shape[0])
        if n_c == 0 or q_hashes.size == 0 or self.n_entries == 0:
            return np.zeros(n_c, dtype=np.float32)

        is_clean_compacted = self._n_superseded == 0 and not self._delta_postings
        c_sc_fn = (
            getattr(_simd_cpu, "kbm25_score_candidates", None)
            if (self.k1 == BM25_K1 and self.b == BM25_B)
            else None
        )
        if is_clean_compacted and c_sc_fn is not None:
            q_weights = np.ones(q_hashes.shape[0], dtype=np.float32)
            cands_c = np.ascontiguousarray(cand_ids, dtype=np.int64)
            out = np.ascontiguousarray(
                c_sc_fn(
                    self.term_hashes,
                    self.term_offsets,
                    self.term_df,
                    self.postings,
                    self.dl_u16,
                    int(self.n_live),
                    float(avgdl),
                    q_hashes,
                    q_weights,
                    cands_c,
                ),
                dtype=np.float32,
            ).reshape(n_c)
            if mask_np is not None:
                valid_c = (cands_c >= 0) & (cands_c < self.n_entries)
                safe_c = np.where(valid_c, cands_c, 0)
                active_c = valid_c & mask_np[safe_c]
                out = np.where(active_c, out, np.float32(0.0)).astype(np.float32, copy=False)
            return out

        # Map unique valid active candidate IDs to their positions in `cand_ids`
        pos_by_doc: dict[int, list[int]] = {}
        for pos, raw_d in enumerate(cand_ids.tolist()):
            d = int(raw_d)
            if d < 0 or d >= self.n_entries:
                continue
            if mask_np is not None and not bool(mask_np[d]):
                continue
            lst = pos_by_doc.get(d)
            if lst is None:
                pos_by_doc[d] = [pos]
            else:
                lst.append(pos)

        if not pos_by_doc:
            return np.zeros(n_c, dtype=np.float32)

        comp_cands: list[int] = []
        delta_cands: list[int] = []
        for d in sorted(pos_by_doc.keys()):
            if d < self._compacted_n and (self._n_superseded == 0 or not bool(self._superseded_mask[d])):
                comp_cands.append(d)
            else:
                delta_cands.append(d)

        scores_by_doc: dict[int, float] = {}
        k1 = self.k1
        k1_p1 = k1 + 1.0
        one_m_b = 1.0 - self.b
        inv_avgdl = self.b / max(1.0, avgdl)
        dl_u16 = self.dl_u16
        buf = self._postings_mv

        # 1. C99 fast path or Python block-skip gallop over compacted postings for `comp_cands`
        c_eff_idfs_sc: dict[int, float] | None = None
        if comp_cands and self.term_hashes.size > 0:
            c_qw_pair_sc = self._build_c_qweights(q_hashes, resolved) if c_sc_fn is not None else None
            if c_sc_fn is not None and c_qw_pair_sc is not None:
                c_qw_sc, c_eff_idfs_sc = c_qw_pair_sc
                if bool(np.any(c_qw_sc > 0.0)):
                    cc_arr = np.asarray(comp_cands, dtype=np.int64)
                    cc_sc = np.ascontiguousarray(
                        c_sc_fn(
                            self.term_hashes,
                            self.term_offsets,
                            self.term_df,
                            self.postings,
                            self.dl_u16,
                            int(self.n_live),
                            float(avgdl),
                            q_hashes,
                            c_qw_sc,
                            cc_arr,
                        ),
                        dtype=np.float32,
                    ).reshape(len(comp_cands))
                    for d_id, sc_v in zip(comp_cands, cc_sc.tolist()):
                        if sc_v > 0.0:
                            scores_by_doc[d_id] = sc_v
            else:
                n_cc = len(comp_cands)
                for _h, tidx, idf in resolved:
                    if tidx < 0 or idf <= 0.0:
                        continue
                    pos = int(self.term_offsets[tidx])
                    end_off = int(self.term_offsets[tidx + 1])
                    c_idx = 0
                    while pos < end_off and c_idx < n_cc:
                        if pos + _BMW_HDR_SIZE > end_off:
                            raise SRMSecurityError("Truncated KeyedBM25 BMW block header during candidate scoring.")
                        max_doc, _q8, n_docs, payload_len = _BMW_HDR_STRUCT.unpack_from(buf, pos)
                        p_start = pos + _BMW_HDR_SIZE
                        p_end = p_start + payload_len
                        if n_docs < 1 or n_docs > BMW_BLOCK_SIZE or p_end > end_off:
                            raise SRMSecurityError("Corrupted KeyedBM25 BMW block header bounds during candidate scoring.")
                        if max_doc < comp_cands[c_idx]:
                            pos = p_end
                            continue
                        doc_ids, tfs = _decode_bmw_block(buf, p_start, n_docs, p_end)
                        b_idx = 0
                        n_b = len(doc_ids)
                        while c_idx < n_cc and comp_cands[c_idx] <= max_doc:
                            target = comp_cands[c_idx]
                            b_idx = bisect_left(doc_ids, target, b_idx)
                            if b_idx < n_b and doc_ids[b_idx] == target:
                                tf = tfs[b_idx]
                                dl = int(dl_u16[target])
                                sc = idf * ((tf * k1_p1) / (tf + k1 * (one_m_b + dl * inv_avgdl)))
                                scores_by_doc[target] = scores_by_doc.get(target, 0.0) + sc
                                b_idx += 1
                            c_idx += 1
                        pos = p_end

        # 2. Exact delta scoring for `delta_cands`
        if delta_cands and self._delta_postings:
            for h, _tidx, idf in resolved:
                if idf <= 0.0:
                    continue
                d_map = self._delta_postings.get(h)
                if not d_map:
                    continue
                use_idf = c_eff_idfs_sc.get(h, idf) if c_eff_idfs_sc is not None else idf
                for target in delta_cands:
                    tf = d_map.get(target)
                    if tf is not None:
                        dl = int(dl_u16[target])
                        sc = use_idf * ((tf * k1_p1) / (tf + k1 * (one_m_b + dl * inv_avgdl)))
                        scores_by_doc[target] = scores_by_doc.get(target, 0.0) + sc

        out = np.zeros(n_c, dtype=np.float32)
        for d, sc in scores_by_doc.items():
            for p in pos_by_doc[d]:
                out[p] = np.float32(sc)
        return out

    def search_batch(
        self,
        queries: list[str],
        topk: int = 64,
        active_mask: np.ndarray | Any | None = None,
        tombstones: set[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Standalone batched KeyedBM25 search returning `(scores_f32[B, k], doc_ids_i64[B, k])`."""
        b_sz = len(queries)
        if self.n_entries == 0 or topk <= 0:
            return np.zeros((b_sz, 0), dtype=np.float32), np.full((b_sz, 0), -1, dtype=np.int64)

        k_use = min(int(topk), self.n_entries)
        out_s = np.zeros((b_sz, k_use), dtype=np.float32)
        out_i = np.full((b_sz, k_use), -1, dtype=np.int64)

        mask_np = self._resolve_active_mask(active_mask=active_mask, tombstones=tombstones)
        sup_ids = (
            np.flatnonzero(self._superseded_mask[: self._compacted_n]).tolist()
            if self._n_superseded > 0
            else None
        )
        avgdl = self.avgdl

        for qi, q in enumerate(queries):
            w_hashes, c_hashes, has_code, _ = self.prepare_query(q)
            if w_hashes.size == 0 and c_hashes.size == 0:
                continue
            w_res, i_word, _ = self._resolve_query_terms(w_hashes, sup_ids)
            w_ids, w_raw = self._bmw_search_raw(w_hashes, w_res, topk=k_use, avgdl=avgdl, mask_np=mask_np)
            w_norm = w_raw / np.float32(i_word + 1e-6)

            if not has_code:
                take = min(k_use, int(w_ids.shape[0]))
                if take > 0:
                    out_i[qi, :take] = w_ids[:take]
                    out_s[qi, :take] = w_norm[:take]
                continue

            c_res, i_code, _ = self._resolve_query_terms(c_hashes, sup_ids)
            c_ids, c_raw = self._bmw_search_raw(c_hashes, c_res, topk=k_use, avgdl=avgdl, mask_np=mask_np)
            c_norm = c_raw / np.float32(i_code + 1e-6)

            u_set = set(w_ids.tolist()) | set(c_ids.tolist())
            if not u_set:
                continue
            u_arr = np.asarray(sorted(u_set), dtype=np.int64)
            w_map = {int(d): float(s) for d, s in zip(w_ids.tolist(), w_norm.tolist())}
            c_map = {int(d): float(s) for d, s in zip(c_ids.tolist(), c_norm.tolist())}

            miss_w = [d for d in u_arr.tolist() if d not in w_map]
            if miss_w and w_hashes.size > 0:
                mw_arr = np.asarray(miss_w, dtype=np.int64)
                mw_sc = self._score_candidates_raw(w_hashes, w_res, mw_arr, avgdl, mask_np) / np.float32(i_word + 1e-6)
                for d, s in zip(miss_w, mw_sc.tolist()):
                    w_map[d] = s

            miss_c = [d for d in u_arr.tolist() if d not in c_map]
            if miss_c and c_hashes.size > 0:
                mc_arr = np.asarray(miss_c, dtype=np.int64)
                mc_sc = self._score_candidates_raw(c_hashes, c_res, mc_arr, avgdl, mask_np) / np.float32(i_code + 1e-6)
                for d, s in zip(miss_c, mc_sc.tolist()):
                    c_map[d] = s

            comb = [(w_map.get(d, 0.0) + 1.80 * c_map.get(d, 0.0), d) for d in u_arr.tolist()]
            comb.sort(key=lambda x: (-x[0], x[1]))
            take = min(k_use, len(comb))
            for r in range(take):
                out_s[qi, r] = np.float32(comb[r][0])
                out_i[qi, r] = comb[r][1]

        return out_s, out_i

    def search_and_score_candidates(
        self,
        queries: list[str],
        sem_ids: np.ndarray,
        k_lex: int = 64,
        tombstones: set[int] | None = None,
        active_mask: np.ndarray | Any | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        """Fused KeyedBM25-BMW search + candidate union + normalized split scoring + QSG-CC metadata.

        Returns `(cand_ids_i64[B, M], bm25_word_norm[B, M], bm25_code_norm[B, M], has_code_bool[B], q_meta_list)`
        where `q_meta_list[b]` holds `{"rho_lex", "rare_density", "peak_cov", "n_qtoks", "bg_w"}`.
        """
        b_sz = len(queries)
        sem_arr = np.asarray(sem_ids, dtype=np.int64)
        if sem_arr.ndim == 1:
            sem_arr = sem_arr.reshape(b_sz, -1) if b_sz > 0 else sem_arr.reshape(0, 0)
        if sem_arr.shape[0] != b_sz:
            raise ValueError(f"sem_ids batch size {sem_arr.shape[0]} != len(queries) {b_sz}")

        k_sem = int(sem_arr.shape[1]) if sem_arr.ndim == 2 else 0
        if self.n_entries == 0 or b_sz == 0:
            q_meta_empty = [
                {"rho_lex": 0.0, "rare_density": 0.0, "peak_cov": 0.0, "n_qtoks": 0, "bg_w": 0.0}
                for _ in range(b_sz)
            ]
            return (
                np.full((b_sz, 0), -1, dtype=np.int64),
                np.zeros((b_sz, 0), dtype=np.float32),
                np.zeros((b_sz, 0), dtype=np.float32),
                np.zeros(b_sz, dtype=bool),
                q_meta_empty,
            )

        k_use = min(max(0, int(k_lex)), self.n_entries)
        max_u = k_sem + k_use
        cand_arr = np.full((b_sz, max_u), -1, dtype=np.int64)
        out_w = np.zeros((b_sz, max_u), dtype=np.float32)
        out_c = np.zeros((b_sz, max_u), dtype=np.float32)
        has_code_arr = np.zeros(b_sz, dtype=bool)
        q_meta_list: list[dict[str, Any]] = []

        mask_np = self._resolve_active_mask(active_mask=active_mask, tombstones=tombstones)
        sup_ids = (
            np.flatnonzero(self._superseded_mask[: self._compacted_n]).tolist()
            if self._n_superseded > 0
            else None
        )
        avgdl = self.avgdl
        n_live = self.n_live
        log_n_live_p1 = math.log(float(n_live) + 1.0) if n_live > 0 else 0.0

        # Always collect at least top-32 corpus word scores for QSG-CC statistics (top_w[0], [5], [15])
        k_word_search = min(max(k_use, 32), self.n_entries)

        for qi, q in enumerate(queries):
            w_hashes, c_hashes, has_code, n_qtoks = self.prepare_query(q)
            has_code_arr[qi] = has_code

            seen: set[int] = set()
            u_list: list[int] = []
            for di in sem_arr[qi]:
                d = int(di)
                if d < 0 or d >= self.n_entries or d in seen:
                    continue
                if mask_np is not None and not bool(mask_np[d]):
                    continue
                seen.add(d)
                u_list.append(d)

            if w_hashes.size == 0 and c_hashes.size == 0:
                n_u = min(len(u_list), max_u)
                if n_u > 0:
                    cand_arr[qi, :n_u] = u_list[:n_u]
                q_meta_list.append(
                    {"rho_lex": 0.0, "rare_density": 0.0, "peak_cov": 0.0, "n_qtoks": 0, "bg_w": 0.0}
                )
                continue

            # Word plane BMW search + exact corpus top-32 normalized statistics
            w_res, i_word, w_idfs = self._resolve_query_terms(w_hashes, sup_ids)
            w_denom = i_word + 1e-6
            if w_hashes.size > 0 and k_word_search > 0:
                w_ids, w_raw = self._bmw_search_raw(
                    w_hashes, w_res, topk=k_word_search, avgdl=avgdl, mask_np=mask_np
                )
                w_norm_hits = w_raw / np.float32(w_denom)
            else:
                w_ids = np.empty(0, dtype=np.int64)
                w_norm_hits = np.empty(0, dtype=np.float32)

            top_w = np.zeros(32, dtype=np.float64)
            n_tw = min(32, int(w_norm_hits.shape[0]))
            if n_tw > 0:
                top_w[:n_tw] = w_norm_hits[:n_tw].astype(np.float64)

            peak_cov = float(np.clip(top_w[0], 0.0, 1.5))
            rho_lex = float((top_w[0] - top_w[15]) / (top_w[0] + 1e-6)) if top_w[0] > 0.0 else 0.0
            if w_idfs and log_n_live_p1 > 1e-6:
                top3 = sorted(w_idfs, reverse=True)[:3]
                rare_density = float(np.clip((sum(top3) / float(len(top3))) / log_n_live_p1, 0.0, 1.0))
            else:
                rare_density = 0.0
            bg_w = float(top_w[5])

            q_meta_list.append(
                {
                    "rho_lex": rho_lex,
                    "rare_density": rare_density,
                    "peak_cov": peak_cov,
                    "n_qtoks": int(n_qtoks),
                    "bg_w": bg_w,
                }
            )

            # Code plane BMW search (prioritize exact code matches into lexical candidate union)
            c_res: list[tuple[int, int, float]] = []
            i_code = 0.0
            c_ids = np.empty(0, dtype=np.int64)
            c_norm_hits = np.empty(0, dtype=np.float32)
            if has_code:
                c_res, i_code, _ = self._resolve_query_terms(c_hashes, sup_ids)
                if k_use > 0:
                    c_ids, c_raw = self._bmw_search_raw(
                        c_hashes, c_res, topk=k_use, avgdl=avgdl, mask_np=mask_np
                    )
                    c_norm_hits = c_raw / np.float32(i_code + 1e-6)

            lex_added = 0
            if has_code and k_use > 0:
                for d_raw, sc_raw in zip(c_ids.tolist(), c_norm_hits.tolist()):
                    if lex_added >= k_use:
                        break
                    if sc_raw > 0.0 and d_raw >= 0 and d_raw not in seen:
                        seen.add(d_raw)
                        u_list.append(d_raw)
                        lex_added += 1

            if k_use > 0:
                for d_raw, sc_raw in zip(w_ids[:k_use].tolist(), w_norm_hits[:k_use].tolist()):
                    if lex_added >= k_use:
                        break
                    if sc_raw > 0.0 and d_raw >= 0 and d_raw not in seen:
                        seen.add(d_raw)
                        u_list.append(d_raw)
                        lex_added += 1

            n_u = min(len(u_list), max_u)
            if n_u == 0:
                continue
            u_slice = u_list[:n_u]
            cand_arr[qi, :n_u] = u_slice

            # Populate exact normalized word scores (reuse BMW scores + score remaining semantic/code cands)
            if w_hashes.size > 0:
                w_map = {int(d): float(s) for d, s in zip(w_ids.tolist(), w_norm_hits.tolist())}
                miss_pos: list[int] = []
                miss_ids: list[int] = []
                for pos, d in enumerate(u_slice):
                    cached = w_map.get(d)
                    if cached is not None:
                        out_w[qi, pos] = np.float32(cached)
                    else:
                        miss_pos.append(pos)
                        miss_ids.append(d)
                if miss_ids:
                    mw_arr = np.asarray(miss_ids, dtype=np.int64)
                    mw_raw = self._score_candidates_raw(w_hashes, w_res, mw_arr, avgdl, mask_np)
                    mw_norm = (mw_raw / np.float32(w_denom)).astype(np.float32, copy=False)
                    out_w[qi, np.asarray(miss_pos, dtype=np.int64)] = mw_norm

            # Populate exact normalized code scores
            if has_code:
                c_denom = i_code + 1e-6
                c_map = {int(d): float(s) for d, s in zip(c_ids.tolist(), c_norm_hits.tolist())}
                miss_pos_c: list[int] = []
                miss_ids_c: list[int] = []
                for pos, d in enumerate(u_slice):
                    cached = c_map.get(d)
                    if cached is not None:
                        out_c[qi, pos] = np.float32(cached)
                    else:
                        miss_pos_c.append(pos)
                        miss_ids_c.append(d)
                if miss_ids_c:
                    mc_arr = np.asarray(miss_ids_c, dtype=np.int64)
                    mc_raw = self._score_candidates_raw(c_hashes, c_res, mc_arr, avgdl, mask_np)
                    mc_norm = (mc_raw / np.float32(c_denom)).astype(np.float32, copy=False)
                    out_c[qi, np.asarray(miss_pos_c, dtype=np.int64)] = mc_norm

        return cand_arr, out_w, out_c, has_code_arr, q_meta_list


# ---------------------------------------------------------------------------
# Universal Zero-Tuning Fusion (`fuse_qsg_cc`)
# ---------------------------------------------------------------------------

def fuse_qsg_cc(
    s_sem: np.ndarray,
    bm25_word_norm: np.ndarray,
    bm25_code_norm: np.ndarray,
    has_code: bool,
    q_meta: dict[str, Any] | None = None,
    *,
    rho_lex: float | None = None,
    rare_density: float | None = None,
    peak_cov: float | None = None,
    n_qtoks: int | None = None,
    bg_w: float | None = None,
) -> np.ndarray:
    """Universal Zero-Tuning Query-Specific Gated Cross-Plane Calibration (QSG-CC).

    Pre-committed formula:
      - `p_cov = clip(top_w[0], 0.0, 1.5)`
      - `rho_lex = (top_w[0] - top_w[15]) / (top_w[0] + 1e-6)`
      - `rare_density = mean(top-3 word idfs) / log(n_live + 1.0)` (clipped to `[0, 1]`)
      - `g_q = clip(p_cov * rho_lex * rare_density, 0.0, 1.0)`
      - `lam_q = 0.25 + 2.50 * g_q`
      - `bg_w = top_w[5]` (6th highest lexical score)
      - `cov_dom = clip((tilde_b - 0.45) / 0.20, 0.0, 1.0)` (gated by `n_qtoks >= 2` when provided)
      - `exc_dom = clip((tilde_b - bg_w - 0.35) / 0.25, 0.0, 1.0)`
      - `dom = 1.25 * span_sem * cov_dom * exc_dom`
      - `s_tot = s_sem + sigma_sem * (lam_q * tilde_b + (1.80 * tilde_c if has_code else 0.0)) + dom`

    Strictly NaN/Inf-safe with zero negative penalties on non-matching documents.
    """
    sem_raw = np.asarray(s_sem, dtype=np.float32).reshape(-1)
    n_v = int(sem_raw.shape[0])
    if n_v == 0:
        return np.zeros(0, dtype=np.float32)

    sem = np.nan_to_num(sem_raw, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
    tb = np.maximum(
        np.float32(0.0),
        np.nan_to_num(
            np.asarray(bm25_word_norm, dtype=np.float32).reshape(-1)[:n_v],
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ),
    ).astype(np.float32, copy=False)
    tc = np.maximum(
        np.float32(0.0),
        np.nan_to_num(
            np.asarray(bm25_code_norm, dtype=np.float32).reshape(-1)[:n_v],
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ),
    ).astype(np.float32, copy=False)

    meta = q_meta if isinstance(q_meta, dict) else {}

    def _safe_scalar(val: Any, default: float) -> float:
        try:
            fv = float(val)
            return fv if math.isfinite(fv) else default
        except (TypeError, ValueError):
            return default

    # Derive corpus top-w fallbacks from `tb` only when caller omits `q_meta` fields
    top_tb: np.ndarray | None = None
    need_top_tb = (
        (peak_cov is None and "peak_cov" not in meta)
        or (rho_lex is None and "rho_lex" not in meta)
        or (bg_w is None and "bg_w" not in meta)
    )
    if need_top_tb:
        top_tb = np.zeros(32, dtype=np.float64)
        sorted_tb = np.sort(tb)[::-1]
        take = min(32, n_v)
        if take > 0:
            top_tb[:take] = sorted_tb[:take].astype(np.float64)

    if peak_cov is not None:
        p_cov_v = _safe_scalar(peak_cov, 0.0)
    elif "peak_cov" in meta:
        p_cov_v = _safe_scalar(meta["peak_cov"], 0.0)
    else:
        assert top_tb is not None
        p_cov_v = float(top_tb[0])
    p_cov_v = float(np.clip(p_cov_v, 0.0, 1.5))

    if rho_lex is not None:
        rho_v = _safe_scalar(rho_lex, 0.0)
    elif "rho_lex" in meta:
        rho_v = _safe_scalar(meta["rho_lex"], 0.0)
    else:
        assert top_tb is not None
        rho_v = float((top_tb[0] - top_tb[15]) / (top_tb[0] + 1e-6)) if top_tb[0] > 0.0 else 0.0
    rho_v = float(np.clip(rho_v, 0.0, 1.0))

    if rare_density is not None:
        rare_v = _safe_scalar(rare_density, 0.0)
    elif "rare_density" in meta:
        rare_v = _safe_scalar(meta["rare_density"], 0.0)
    else:
        rare_v = 0.0
    rare_v = float(np.clip(rare_v, 0.0, 1.0))

    if bg_w is not None:
        bg_v = max(0.0, _safe_scalar(bg_w, 0.0))
    elif "bg_w" in meta:
        bg_v = max(0.0, _safe_scalar(meta["bg_w"], 0.0))
    else:
        assert top_tb is not None
        bg_v = float(top_tb[5])

    n_qtoks_raw = n_qtoks if n_qtoks is not None else meta.get("n_qtoks")
    allow_dom = True
    if n_qtoks_raw is not None:
        try:
            allow_dom = int(n_qtoks_raw) >= 2
        except (TypeError, ValueError):
            allow_dom = True

    top_sem = np.sort(sem)[::-1][: min(32, n_v)]
    std_val = float(np.std(top_sem)) if len(top_sem) >= 4 else 0.05
    sigma_sem = max(std_val if math.isfinite(std_val) else 0.05, 0.02)

    raw_span = float(np.max(sem) - np.percentile(sem, 10)) if n_v >= 2 else sigma_sem
    span_sem = max(raw_span if math.isfinite(raw_span) else sigma_sem, sigma_sem)

    g_q = float(np.clip(p_cov_v * rho_v * rare_v, 0.0, 1.0))
    lam_q = 0.25 + 2.50 * g_q

    lex_term = np.float32(lam_q) * tb
    if has_code:
        lex_term = lex_term + np.float32(1.80) * tc

    if allow_dom:
        cov_dom = np.clip((tb - np.float32(0.45)) / np.float32(0.20), np.float32(0.0), np.float32(1.0))
        exc_dom = np.clip(
            (tb - np.float32(bg_v) - np.float32(0.35)) / np.float32(0.25),
            np.float32(0.0),
            np.float32(1.0),
        )
        dom = np.float32(1.25 * span_sem) * (cov_dom * exc_dom)
    else:
        dom = np.float32(0.0)

    s_tot = sem + np.float32(sigma_sem) * lex_term + dom
    return np.nan_to_num(s_tot, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)


ZeroPlaintextKeyedBM25 = KeyedBM25

__all__ = [
    "BM25_K1",
    "BM25_B",
    "BMW_BLOCK_SIZE",
    "HAS_ZSTD",
    "KeyedBM25",
    "ZeroPlaintextKeyedBM25",
    "porter2_stem",
    "fold_diacritics",
    "is_code_token",
    "extract_bm25_tokens",
    "_hash_token_u64",
    "fuse_qsg_cc",
    "select_dual_plane_indices",
]
