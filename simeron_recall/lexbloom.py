"""Zero-Plaintext Keyed 1-Bit Lexical Bloom Filter (`LexBloom`) with on-the-fly bitwise IDF."""
from __future__ import annotations

import array
import hashlib
import io
import math
import re
import threading
import unicodedata
from typing import Any

import numpy as np
import torch

from . import _simd_cpu
from .kernels import lexbloom_scan_k4
from .serialization import SRMSecurityError

try:
    import zstandard as _zstd

    HAS_ZSTD = True
except ImportError:
    _zstd = None  # type: ignore[assignment]
    HAS_ZSTD = False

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

# Preserves exact statute/serial/entity codes like `POL-1024/2018`, `ν.5144/2024`, `ERR_404`, `2016/679`
_TOK_CODE_RE = re.compile(r"[^\W_]+(?:[-/._][^\W_]+)*", re.UNICODE)
_GREEK_CODE_SPACE_RE = re.compile(
    r"\b(ν|πολ|δεδ|α|ε|φεκ|κυα|πδ|αρθρ\w*)\.?\s+(\d+(?:[-/.]\d+)?[α-ω]?)\b",
    re.UNICODE,
)
# Normalize Greek inflected ordinals (`1ος`/`1ης`/`1η`/`1ο` -> `ord1`, `2ος`/`2ης`/`2η`/`2ο` -> `ord2`)
_GREEK_ORD_RE = re.compile(r"\b(\d{1,2})(ησ|η|οσ|ο|ον|ου|οι|εσ|ων|α)\b", re.UNICODE)
_GREEK_CLASS_RE = re.compile(r"\b(κατηγορια\w*|κλιμακι\w*|παρ|παραγρ\w*)\.?\s+(\d{1,2}[α-ω]?)\b", re.UNICODE)
# Extracts embedded statute/EU regulation numbers (`5144/2024` AND year-first EU `2016/679` / `2024/1689`)
_EMBEDDED_LAW_NUM_RE = re.compile(r"(?:\d{3,5}/(?:19|20)\d{2}|(?:19|20)\d{2}/\d{2,5})")
# Detects CJK ideographs & Japanese Kana runs (space-free scripts need character bigrams)
_CJK_RUN_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")

_LAW_NUM_RE = re.compile(r"^(?:\d{3,5}/(?:19|20)\d{2}|(?:19|20)\d{2}/\d{2,5})$")
_DATE_RE = re.compile(r"^\d{1,2}[/.]\d{1,2}[/.](?:19|20)\d{2}$")
_MAX_INPUT_CHARS = 65536

_BMP_LUT_LOCK = threading.Lock()
_BMP_LUTS: tuple[np.ndarray, np.ndarray] | None = None


def _build_bmp_luts() -> tuple[np.ndarray, np.ndarray]:
    """Build interpreter-exact BMP folding (`uint16[65536]`) and char-flag (`uint8[65536]`) LUTs."""
    w_match = re.compile(r"[^\W_]", re.UNICODE).match
    s_match = re.compile(r"\s", re.UNICODE).match
    d_match = re.compile(r"\d", re.UNICODE).match
    norm = unicodedata.normalize
    cat = unicodedata.category
    comb = unicodedata.combining

    fold_arr = array.array("H", [0]) * 65536
    flags_ba = bytearray(65536)

    for cp in range(65536):
        if 0xD800 <= cp <= 0xDFFF:
            fold_arr[cp] = 0xFFFF
            continue
        ch = chr(cp)
        fl = 0
        if w_match(ch) is not None:
            fl |= 0x01
        if s_match(ch) is not None:
            fl |= 0x02
        if ch.isdigit():
            fl |= 0x04
        if ch.isalpha():
            fl |= 0x08
        if d_match(ch) is not None:
            fl |= 0x10
        if (
            (0x3040 <= cp <= 0x30FF)
            or (0x3400 <= cp <= 0x4DBF)
            or (0x4E00 <= cp <= 0x9FFF)
            or (0xF900 <= cp <= 0xFAFF)
        ):
            fl |= 0x20
        if 0x03B1 <= cp <= 0x03C9:
            fl |= 0x40
        if cp in (45, 47, 46, 95):
            fl |= 0x80
        flags_ba[cp] = fl

        if cp < 128:
            fold_arr[cp] = (cp + 32) if (65 <= cp <= 90) else cp
        elif comb(ch) > 0 and cat(ch) != "Mn":
            fold_arr[cp] = 0xFFFF
        else:
            nfd = norm("NFD", ch.lower())
            f = "".join(c for c in nfd if cat(c) != "Mn").replace("ς", "σ")
            lf = len(f)
            if lf == 0:
                fold_arr[cp] = 0xFFFE
            elif lf == 1:
                oc = ord(f)
                fold_arr[cp] = oc if (oc < 0xFFFE and comb(f) == 0) else 0xFFFF
            else:
                fold_arr[cp] = 0xFFFF

    fold_u16 = np.ascontiguousarray(np.frombuffer(fold_arr, dtype=np.uint16).copy(), dtype=np.uint16)
    flags_u8 = np.ascontiguousarray(np.frombuffer(flags_ba, dtype=np.uint8).copy(), dtype=np.uint8)
    return fold_u16, flags_u8


def _get_bmp_luts() -> tuple[np.ndarray, np.ndarray]:
    """Lazily build and cache interpreter-exact `(fold_u16, flags_u8)` BMP tables once per process."""
    global _BMP_LUTS
    cached = _BMP_LUTS
    if cached is not None:
        return cached
    with _BMP_LUT_LOCK:
        if _BMP_LUTS is None:
            _BMP_LUTS = _build_bmp_luts()
        return _BMP_LUTS


def _resolve_batch_luts(texts: list[str] | Any) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return cached BMP LUTs if already built or on first batch containing any non-ASCII text."""
    cached = _BMP_LUTS
    if cached is not None:
        return cached
    for txt in texts:
        if not isinstance(txt, str) or not txt.isascii():
            return _get_bmp_luts()
    return None, None


def fold_diacritics(text: str) -> str:
    """Accent/diacritic-invariant multilingual lowercase normalization (folds Greek tonos & final ς -> σ)."""
    s = (text or "")[:_MAX_INPUT_CHARS]
    if s.isascii():
        return s.lower()
    nfd = unicodedata.normalize("NFD", s.lower())
    folded = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    return folded.replace("ς", "σ")


def is_code_token(tok: str) -> bool:
    """True ONLY for explicit structured statute/serial/article/ordinal/EU-reg identifiers
    (e.g. `ν.5144/2024`, `5144/2024`, `2016/679`, `err_404`, `πολ.1047/2015`, `αρθρο26`, `ord2`).
    Explicitly excludes bare years (`2024`, `2026`), calendar dates (`1/1/2026`), bare percentages, and amounts!
    """
    if not any(ch.isdigit() for ch in tok):
        return False
    if _DATE_RE.match(tok):
        return False
    if _LAW_NUM_RE.match(tok):
        return True
    return any(ch.isalpha() for ch in tok)


def extract_lex_tokens(text: str, max_tokens: int = 96) -> list[str]:
    """Extract accent-invariant content tokens, Greek/EU legal codes, ordinals, and CJK bigrams."""
    folded = fold_diacritics(text)
    out: list[str] = []
    seen: set[str] = set()

    def _add(t: str) -> None:
        if len(t) >= 2 and t not in _STOPWORDS and t not in seen and len(out) < max_tokens:
            seen.add(t)
            out.append(t)

    for m_sp in _GREEK_CODE_SPACE_RE.finditer(folded):
        pref, num = m_sp.group(1), m_sp.group(2)
        if pref.startswith("αρθρ"):
            _add(f"αρθρο{num}")
        else:
            _add(f"{pref}.{num}")
            _add(num)

    for m_ord in _GREEK_ORD_RE.finditer(folded):
        _add(f"ord{m_ord.group(1)}")
    for m_cls in _GREEK_CLASS_RE.finditer(folded):
        pref, num = m_cls.group(1), m_cls.group(2)
        if pref.startswith("κατηγορ"):
            _add(f"κατηγορια{num}")
            _add(f"ord{num}")
        elif pref.startswith("κλιμακ"):
            _add(f"κλιμακιο{num}")
            _add(f"ord{num}")
        elif pref.startswith("παρ"):
            _add(f"παρ{num}")

    for m_obj in _TOK_CODE_RE.finditer(folded):
        m = m_obj.group(0)
        for law_m in _EMBEDDED_LAW_NUM_RE.findall(m):
            _add(law_m)

        cjk_runs = _CJK_RUN_RE.findall(m)
        if cjk_runs:
            if len(m) <= 6:
                _add(m)
            for run in cjk_runs:
                for j in range(len(run) - 1):
                    _add(run[j : j + 2])
                    if len(out) >= max_tokens:
                        break
            for sub in re.split(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+", m):
                sub = sub.strip("-/._")
                if sub:
                    _add(sub)
                    if any(ch in sub for ch in ("-", "/", ".", "_")) and len(sub) >= 4:
                        for part in re.split(r"[-/._]+", sub):
                            _add(part)
        else:
            _add(m)
            if any(ch in m for ch in ("-", "/", ".", "_")) and len(m) >= 4:
                for sub in re.split(r"[-/._]+", m):
                    _add(sub)

        if len(out) >= max_tokens:
            break
    return out


def _normalize_salt(salt: bytes) -> bytes:
    raw = bytes(salt)
    if len(raw) > 64:
        return hashlib.blake2b(raw, person=b"simeron-lexsalt", digest_size=32).digest()
    return raw


def _hash_token_k4(token: str, n_bits: int, salt: bytes) -> tuple[int, int, int, int]:
    digest = hashlib.blake2b(token.encode("utf-8"), key=salt, digest_size=16).digest()
    mask = n_bits - 1
    return (
        int.from_bytes(digest[0:2], "little") & mask,
        int.from_bytes(digest[2:4], "little") & mask,
        int.from_bytes(digest[4:6], "little") & mask,
        int.from_bytes(digest[6:8], "little") & mask,
    )


def _packed_to_bitsliced(packed_np: np.ndarray, n_bits: int) -> np.ndarray:
    """Build L1-cache-friendly bit-sliced uint64[n_bits, ceil(N/64)] from uint8[N, n_bits//8]."""
    N = int(packed_np.shape[0])
    n_words = (N + 63) // 64
    bs = np.zeros((n_bits, n_words), dtype=np.uint64)
    if N == 0:
        return bs
    # Process in 8192-row blocks (multiple of 64) to keep peak temporary RAM <10 MiB even at 500K docs
    blk = 8192
    for s0 in range(0, N, blk):
        s1 = min(N, s0 + blk)
        w0 = s0 >> 6
        chunk = packed_np[s0:s1]
        rem = (s1 - s0) & 63
        if rem != 0:
            pad_rows = 64 - rem
            chunk = np.pad(chunk, ((0, pad_rows), (0, 0)), mode="constant")
        unp = np.unpackbits(chunk, axis=1, bitorder="little")  # [M_pad, n_bits]
        packed_t = np.packbits(np.ascontiguousarray(unp.T), axis=1, bitorder="little")  # [n_bits, w_blk * 8]
        u64_blk = np.ascontiguousarray(packed_t).view("<u8").astype(np.uint64, copy=False)
        bs[:, w0 : w0 + u64_blk.shape[1]] = u64_blk
    return bs


def _bitsliced_to_packed(bs: np.ndarray, n_entries: int, n_bits: int) -> np.ndarray:
    """Lossless inverse of bit-slicing: uint64[n_bits, ceil(N/64)] -> uint8[N, n_bits//8]."""
    n_bytes = n_bits // 8
    if n_entries == 0:
        return np.zeros((0, n_bytes), dtype=np.uint8)
    out = np.empty((n_entries, n_bytes), dtype=np.uint8)
    n_words = int(bs.shape[1])
    blk_words = 128  # 128 * 64 = 8192 rows per block -> peak temp RAM <10 MiB
    for w0 in range(0, n_words, blk_words):
        w1 = min(n_words, w0 + blk_words)
        s0 = w0 << 6
        s1 = min(n_entries, w1 << 6)
        u8_blk = np.ascontiguousarray(bs[:, w0:w1], dtype="<u8").view(np.uint8)
        unp = np.unpackbits(u8_blk, axis=1, bitorder="little")
        rows_bits = np.ascontiguousarray(unp[:, : s1 - s0].T)
        out[s0:s1] = np.packbits(rows_bits, axis=1, bitorder="little")
    return out


_MAX_LEXBLOOM_ZSTD_BYTES: int = 2 * 1024 * 1024 * 1024  # 2 GiB hard anti-OOM ceiling


def _decompress_bitsliced_zstd(comp_arr: np.ndarray, expected_bytes: int) -> bytes:
    """Strictly bounded streaming zstd decompression for `lexbloom.bitsliced_zstd` (blocks content-size & streaming bombs)."""
    if not HAS_ZSTD:
        raise ImportError(
            "Loading a compressed `lexbloom.bitsliced_zstd` checkpoint requires `zstandard>=0.22.0`. "
            "Install it with `pip install zstandard`."
        )
    if expected_bytes < 0 or expected_bytes > _MAX_LEXBLOOM_ZSTD_BYTES:
        raise SRMSecurityError(
            f"lexbloom.bitsliced_zstd expected size {expected_bytes} exceeds {_MAX_LEXBLOOM_ZSTD_BYTES} byte limit."
        )
    if not isinstance(comp_arr, np.ndarray) or comp_arr.ndim != 1 or comp_arr.dtype != np.uint8:
        raise SRMSecurityError("Invalid lexbloom.bitsliced_zstd shape/dtype (expected 1D uint8).")
    comp_bytes = np.ascontiguousarray(comp_arr, dtype=np.uint8).tobytes()
    if expected_bytes == 0 and len(comp_bytes) == 0:
        return b""
    if len(comp_bytes) == 0:
        raise SRMSecurityError("Empty lexbloom.bitsliced_zstd payload for non-empty index.")

    try:
        fp = _zstd.get_frame_parameters(comp_bytes)
    except Exception as exc:
        raise SRMSecurityError(f"Corrupted lexbloom.bitsliced_zstd frame header: {exc}") from exc
    unknown_sz = getattr(_zstd, "CONTENTSIZE_UNKNOWN", 0xFFFFFFFFFFFFFFFF)
    error_sz = getattr(_zstd, "CONTENTSIZE_ERROR", 0xFFFFFFFFFFFFFFFE)
    if fp.content_size == error_sz:
        raise SRMSecurityError("Corrupted lexbloom.bitsliced_zstd frame content size.")
    if fp.content_size != unknown_sz and int(fp.content_size) != expected_bytes:
        raise SRMSecurityError(
            f"lexbloom.bitsliced_zstd content size mismatch: {fp.content_size} != {expected_bytes}"
        )

    dctx = _zstd.ZstdDecompressor()
    chunks: list[bytes] = []
    total = 0
    limit = expected_bytes + 1
    try:
        with dctx.stream_reader(io.BytesIO(comp_bytes), read_across_frames=True) as reader:
            while total < limit:
                ch = reader.read(min(131072, limit - total))
                if not ch:
                    break
                chunks.append(ch)
                total += len(ch)
    except Exception as exc:
        raise SRMSecurityError(f"Failed to decompress lexbloom.bitsliced_zstd: {exc}") from exc
    if total > expected_bytes:
        raise SRMSecurityError(
            f"lexbloom.bitsliced_zstd exceeded expected {expected_bytes} bytes (zip-bomb blocked)."
        )
    if total != expected_bytes:
        raise SRMSecurityError(
            f"lexbloom.bitsliced_zstd decompressed size mismatch: {total} != {expected_bytes}"
        )
    return b"".join(chunks)


class ZeroPlaintextLexBloom:
    """Zero-Plaintext Keyed 1-Bit Lexical Bloom Plane.

    Stores ONLY `packed: uint8[N, n_bits // 8]` (128 B/doc at 1024 bits; 32 B/fact at 256 bits)
    or its lossless zstd-9 bit-sliced form (`lexbloom.bitsliced_zstd`).
    Zero plaintext words, zero vocabulary dictionary, zero inverted index stored.
    Supports O(1) in-place row update (`update_row`), exact erasure (`erase_row`) clearing
    in-memory token cache and syncing IDF samples, and native `active_mask` pre-filtering.
    """

    def __init__(self, n_bits: int = 1024, salt: bytes = b"simeron-lexbloom-v4", device: str = "cpu"):
        assert n_bits in (256, 512, 1024, 2048) and (n_bits & (n_bits - 1)) == 0
        self.n_bits = int(n_bits)
        self.n_bytes = n_bits // 8
        self.k_hashes = 4
        self.salt = _normalize_salt(salt)
        self.device = torch.device(device)
        self._tok_cache: dict[str, tuple[int, int, int, int]] = {}
        self._packed_np: np.ndarray | None = np.zeros((0, self.n_bytes), dtype=np.uint8)
        self._packed_t: torch.Tensor | None = None
        self._sample_t: torch.Tensor | None = None
        self._sample_stride: int = 1
        self._bitsliced_u64: np.ndarray | None = None
        self._popcnt_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
        self.erased_mask: np.ndarray = np.zeros(0, dtype=bool)
        self._n_erased: int = 0
        self.n_entries = 0

    @property
    def packed_np(self) -> np.ndarray:
        if self._packed_np is None:
            if self._bitsliced_u64 is not None and self.n_entries > 0:
                self._packed_np = _bitsliced_to_packed(self._bitsliced_u64, self.n_entries, self.n_bits)
            else:
                self._packed_np = np.zeros((0, self.n_bytes), dtype=np.uint8)
        return self._packed_np

    @packed_np.setter
    def packed_np(self, val: np.ndarray | None) -> None:
        self._packed_np = val

    @property
    def packed_t(self) -> torch.Tensor | None:
        if self._packed_t is None and self.n_entries > 0:
            if self._packed_np is not None or self._bitsliced_u64 is not None:
                p_np = self.packed_np
                self._packed_t = torch.from_numpy(p_np).to(device=self.device, dtype=torch.uint8).contiguous()
                self._sample_stride = max(1, self.n_entries // 4_096) if self.n_entries > 4_096 else 1
                self._sample_t = (
                    self._packed_t[:: self._sample_stride].contiguous()
                    if self._sample_stride > 1
                    else self._packed_t
                )
        return self._packed_t

    @packed_t.setter
    def packed_t(self, val: torch.Tensor | None) -> None:
        self._packed_t = val

    @property
    def sample_t(self) -> torch.Tensor | None:
        if self._sample_t is None and self.n_entries > 0:
            _ = self.packed_t
        return self._sample_t

    @sample_t.setter
    def sample_t(self, val: torch.Tensor | None) -> None:
        self._sample_t = val

    def _bits_for_tok(self, tok_s: str) -> tuple[int, int, int, int]:
        res = self._tok_cache.get(tok_s)
        if res is None:
            res = _hash_token_k4(tok_s, self.n_bits, self.salt)
            if len(self._tok_cache) < 250_000:
                self._tok_cache[tok_s] = res
        return res

    def _encode_one_np(self, text: str) -> np.ndarray:
        row = np.zeros(self.n_bytes, dtype=np.uint8)
        for tok_s in extract_lex_tokens(text):
            for b in self._bits_for_tok(tok_s):
                row[b >> 3] |= np.uint8(1 << (b & 7))
        return row

    def _rebuild_bitsliced_cpu(self) -> None:
        """Build L1-cache-friendly bit-sliced uint64[n_bits, ceil(N/64)] view on CPU (0 B extra disk)."""
        if self.device.type != "cpu" or self.n_entries == 0:
            self._bitsliced_u64 = None
            return
        self._bitsliced_u64 = _packed_to_bitsliced(self.packed_np, self.n_bits)

    def _sync_bitsliced_row(self, idx: int, row: np.ndarray | None) -> None:
        if self._bitsliced_u64 is None:
            return
        w = idx >> 6
        bit = np.uint64(1) << np.uint64(idx & 63)
        if row is None:
            self._bitsliced_u64[:, w] &= ~bit
            return
        bits = np.unpackbits(row, bitorder="little").astype(np.uint64)
        self._bitsliced_u64[:, w] = (self._bitsliced_u64[:, w] & ~bit) | (bits * bit)

    def _sync_device(self) -> None:
        p_np = self.packed_np
        self._packed_t = torch.from_numpy(p_np).to(device=self.device, dtype=torch.uint8).contiguous()
        self._sample_stride = max(1, self.n_entries // 4_096) if self.n_entries > 4_096 else 1
        self._sample_t = (
            self._packed_t[:: self._sample_stride].contiguous()
            if self._sample_stride > 1
            else self._packed_t
        )
        self._rebuild_bitsliced_cpu()

    def _sync_sample_row(self, idx: int) -> None:
        if self._sample_t is None or self._packed_t is None:
            return
        if self._sample_stride > 1 and (idx % self._sample_stride == 0):
            s_idx = idx // self._sample_stride
            if s_idx < self._sample_t.shape[0]:
                self._sample_t[s_idx].copy_(self._packed_t[idx])

    def _encode_one_np_nocache(self, text: str) -> np.ndarray:
        row = np.zeros(self.n_bytes, dtype=np.uint8)
        for tok_s in extract_lex_tokens(text):
            for b in _hash_token_k4(tok_s, self.n_bits, self.salt):
                row[b >> 3] |= np.uint8(1 << (b & 7))
        return row

    def add_batch(self, texts: list[str]) -> dict[str, Any]:
        if not texts:
            return {"n_entries": self.n_entries, "memory_mb": round(self.memory_bytes() / 1048576.0, 3)}
        N_new = len(texts)
        c_enc_fn = (
            getattr(_simd_cpu, "lexbloom_encode_batch", None)
            if getattr(_simd_cpu, "HAS_NATIVE_SIMD", False)
            else None
        )
        if c_enc_fn is not None:
            fold_u16, flags_u8 = _resolve_batch_luts(texts)
            raw = c_enc_fn(
                texts,
                self.salt,
                self.n_bits,
                96,
                fold_u16,
                flags_u8,
                self._encode_one_np_nocache,
            )
            if isinstance(raw, (bytes, bytearray, memoryview)):
                arr = np.frombuffer(raw, dtype=np.uint8).copy().reshape(N_new, self.n_bytes)
            else:
                arr = np.ascontiguousarray(raw, dtype=np.uint8).reshape(N_new, self.n_bytes)
        else:
            arr = np.zeros((N_new, self.n_bytes), dtype=np.uint8)
            for i, txt in enumerate(texts):
                row = arr[i]
                for tok_s in extract_lex_tokens(txt):
                    for b in self._bits_for_tok(tok_s):
                        row[b >> 3] |= np.uint8(1 << (b & 7))
        if self.n_entries == 0:
            self._packed_np = np.ascontiguousarray(arr)
            self.erased_mask = np.zeros(N_new, dtype=bool)
            self._n_erased = 0
        else:
            self._packed_np = np.ascontiguousarray(np.concatenate([self.packed_np, arr], axis=0))
            self.erased_mask = np.concatenate([self.erased_mask, np.zeros(N_new, dtype=bool)])
        self.n_entries = int(self._packed_np.shape[0])
        self._sync_device()
        lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.float32)
        mean_fill = float(lut[self._packed_np[: min(self.n_entries, 5000)]].sum(axis=-1).mean() / float(self.n_bits))
        return {
            "n_entries": self.n_entries,
            "n_bits": self.n_bits,
            "memory_mb": round(self._packed_np.nbytes / 1048576.0, 3),
            "mean_bit_fill": round(mean_fill, 4),
        }

    def update_row(self, idx: int, new_text: str) -> None:
        if idx < 0 or idx >= self.n_entries:
            raise IndexError(f"LexBloom record_id {idx} out of range [0, {self.n_entries})")
        row = self._encode_one_np(new_text)
        if self._packed_np is not None:
            self._packed_np[idx] = row
        if self.erased_mask[idx]:
            self.erased_mask[idx] = False
            if self._n_erased > 0:
                self._n_erased -= 1
        self._sync_bitsliced_row(idx, row)
        if self._packed_t is not None:
            self._packed_t[idx].copy_(torch.from_numpy(row).to(self.device))
            self._sync_sample_row(idx)
        # Clear cached plaintext tokens from RAM when overwriting a record!
        self._tok_cache.clear()

    def erase_row(self, idx: int) -> None:
        if idx < 0 or idx >= self.n_entries:
            raise IndexError(f"LexBloom record_id {idx} out of range [0, {self.n_entries})")
        if self._packed_np is not None:
            self._packed_np[idx].fill(0)
        if not self.erased_mask[idx]:
            self.erased_mask[idx] = True
            self._n_erased += 1
        self._sync_bitsliced_row(idx, None)
        if self._packed_t is not None:
            self._packed_t[idx].zero_()
            self._sync_sample_row(idx)
        # Clear cached plaintext token strings from RAM immediately on GDPR erasure!
        self._tok_cache.clear()

    def memory_bytes(self) -> int:
        if self._packed_np is not None:
            return int(self._packed_np.nbytes)
        if self._bitsliced_u64 is not None:
            return int(self._bitsliced_u64.nbytes)
        return int(self.n_entries * self.n_bytes)

    def _prep_query(self, q: str, max_tokens: int = 24):
        q_toks = extract_lex_tokens(q, max_tokens=max_tokens)
        if not q_toks:
            return None
        b_idx_l, b_msk_l, boost_l, is_code_l = [], [], [], []
        for qt in q_toks:
            bits = self._bits_for_tok(qt)
            b_idx_l.append([b >> 3 for b in bits])
            b_msk_l.append([1 << (b & 7) for b in bits])
            has_digit = is_code_token(qt)
            has_delim = any(ch in qt for ch in ("-", "/", ".", "_"))
            boost_l.append(2.5 if (has_digit and has_delim) else (1.8 if has_digit else 1.0))
            is_code_l.append(has_digit)
        b_idx = torch.tensor(b_idx_l, dtype=torch.int32, device=self.device)
        b_msk = torch.tensor(b_msk_l, dtype=torch.int32, device=self.device)
        boosts = torch.tensor(boost_l, dtype=torch.float32, device=self.device)
        code_mask = torch.tensor(is_code_l, dtype=torch.bool, device=self.device)
        return b_idx, b_msk, boosts, code_mask

    @torch.no_grad()
    def _compute_idf_weights(
        self, b_idx: torch.Tensor, b_msk: torch.Tensor, boosts: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.sample_t is not None
        T = b_idx.shape[0]
        flat_cols = b_idx.long().reshape(-1)
        flat_msks = b_msk.to(torch.uint8).reshape(-1)
        cols = self.sample_t[:, flat_cols]
        df = ((cols & flat_msks.unsqueeze(0)) != 0).reshape(-1, T, 4).all(dim=-1).sum(dim=0, dtype=torch.float32)
        log_s1 = math.log(float(self.sample_t.shape[0]) + 1.0)
        raw_idf = (log_s1 - torch.log(df + 1.0)).clamp(min=0.1) * boosts
        return raw_idf, raw_idf / (raw_idf.sum() + 1e-6)

    def _popcnt_u64_sum(self, arr_u64: np.ndarray) -> int:
        if hasattr(np, "bitwise_count"):
            return int(np.bitwise_count(arr_u64).sum())
        return int(self._popcnt_lut[arr_u64.view(np.uint8)].sum())

    def _resolve_active_mask(
        self,
        active_mask: np.ndarray | torch.Tensor | None = None,
        tombstones: set[int] | None = None,
    ) -> np.ndarray | None:
        mask_np: np.ndarray | None = None
        if active_mask is not None:
            mask_np = (
                active_mask.detach().cpu().numpy().astype(bool)
                if isinstance(active_mask, torch.Tensor)
                else np.asarray(active_mask, dtype=bool)
            )
            if mask_np.shape != (self.n_entries,):
                raise ValueError(
                    f"active_mask shape {mask_np.shape} != expected ({self.n_entries},)"
                )
        if self._n_erased > 0 and self.erased_mask.shape[0] == self.n_entries:
            if mask_np is None:
                mask_np = ~self.erased_mask
            else:
                mask_np = mask_np & (~self.erased_mask)
        if tombstones:
            if mask_np is None:
                mask_np = np.ones(self.n_entries, dtype=bool)
            else:
                mask_np = mask_np.copy()
            for tid in tombstones:
                if 0 <= tid < self.n_entries:
                    mask_np[tid] = False
        return mask_np

    def _pack_mask_u64(self, mask_np: np.ndarray | None) -> np.ndarray | None:
        if mask_np is None or self._bitsliced_u64 is None:
            return None
        if mask_np.shape != (self.n_entries,):
            raise ValueError(
                f"active_mask shape {mask_np.shape} != expected ({self.n_entries},)"
            )
        n_words = self._bitsliced_u64.shape[1]
        pad = n_words * 64 - self.n_entries
        m_u8 = mask_np.astype(bool, copy=False).astype(np.uint8, copy=False)
        if pad > 0:
            m_u8 = np.pad(m_u8, (0, pad), mode="constant")
        return np.ascontiguousarray(np.packbits(m_u8, bitorder="little")).view("<u8").astype(np.uint64, copy=False)

    def _prep_query_cpu(self, q: str, max_tokens: int = 24):
        q_toks = extract_lex_tokens(q, max_tokens=max_tokens)
        if not q_toks:
            return None
        bits_l: list[tuple[int, int, int, int]] = []
        boost_l: list[float] = []
        is_code_l: list[bool] = []
        for qt in q_toks:
            bits_l.append(self._bits_for_tok(qt))
            has_digit = is_code_token(qt)
            has_delim = any(ch in qt for ch in ("-", "/", ".", "_"))
            boost_l.append(2.5 if (has_digit and has_delim) else (1.8 if has_digit else 1.0))
            is_code_l.append(has_digit)
        return bits_l, np.asarray(boost_l, dtype=np.float32), np.asarray(is_code_l, dtype=bool)

    def _scan_bitsliced_cpu(
        self,
        bits_l: list[tuple[int, int, int, int]],
        boosts: np.ndarray,
        mask_np: np.ndarray | None = None,
        mask_u64: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
        """Bit-sliced uint64 L1-resident LexBloom scan with exact full-corpus IDF (~10-25x faster on CPU)."""
        assert self._bitsliced_u64 is not None
        bs = self._bitsliced_u64
        T = len(bits_l)
        hit_words: list[np.ndarray] = []
        df = np.empty(T, dtype=np.float32)
        for t, (b0, b1, b2, b3) in enumerate(bits_l):
            hw = bs[b0] & bs[b1] & bs[b2] & bs[b3]
            df[t] = float(self._popcnt_u64_sum(hw))
            if mask_u64 is not None:
                hw = hw & mask_u64
            hit_words.append(hw)
        log_n1 = math.log(float(self.n_entries) + 1.0)
        raw_idf = np.maximum(log_n1 - np.log(df + 1.0), 0.1).astype(np.float32) * boosts
        nw = raw_idf / (float(raw_idf.sum()) + 1e-6)

        scores = np.zeros(self.n_entries, dtype=np.float32)
        if mask_np is not None:
            scores[~mask_np] = -1e9
        for t, hw in enumerate(hit_words):
            w_t = float(nw[t])
            if w_t <= 0.0:
                continue
            nz = np.flatnonzero(hw)
            if nz.size == 0:
                continue
            u8 = np.ascontiguousarray(hw[nz], dtype="<u8").view(np.uint8)
            bits = np.unpackbits(u8, bitorder="little")
            loc = np.flatnonzero(bits)
            if loc.size > 0:
                rids = (nz[loc >> 6] << 6) + (loc & 63)
                scores[rids] += w_t
        return scores, raw_idf, hit_words

    @torch.no_grad()
    def search_batch(
        self,
        queries: list[str],
        topk: int = 64,
        active_mask: np.ndarray | torch.Tensor | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        assert self.n_entries > 0 and (self._bitsliced_u64 is not None or self.packed_t is not None)
        B = len(queries)
        k_use = min(topk, self.n_entries)
        out_s = np.zeros((B, k_use), dtype=np.float32)
        out_i = np.full((B, k_use), -1, dtype=np.int64)

        if self._bitsliced_u64 is not None:
            mask_np = self._resolve_active_mask(active_mask=active_mask)
            mask_u64 = self._pack_mask_u64(mask_np)
            for qi, q in enumerate(queries):
                prep_c = self._prep_query_cpu(q)
                if prep_c is None:
                    continue
                bits_l, boosts, _ = prep_c
                top_i, top_s, _ = _simd_cpu.lexbloom_bitsliced_scan(
                    self._bitsliced_u64,
                    self.n_entries,
                    bits_l,
                    boosts,
                    topk=k_use,
                    active_mask_u64=mask_u64,
                    active_mask_u8=None if mask_u64 is not None else mask_np,
                )
                take = min(k_use, int(top_i.shape[0]))
                if take > 0:
                    valid = top_s[:take] >= 0.0
                    out_s[qi, :take] = np.where(valid, top_s[:take], 0.0)
                    out_i[qi, :take] = np.where(valid, top_i[:take], -1)
            return out_s, out_i

        pt = self.packed_t
        assert pt is not None
        mask_np = self._resolve_active_mask(active_mask=active_mask)
        mask_t = (
            torch.as_tensor(mask_np, dtype=torch.bool, device=self.device)
            if mask_np is not None
            else None
        )
        for qi, q in enumerate(queries):
            prep = self._prep_query(q)
            if prep is None:
                continue
            b_idx, b_msk, boosts, _ = prep
            _, nw = self._compute_idf_weights(b_idx, b_msk, boosts)
            scores = lexbloom_scan_k4(pt, b_idx, b_msk, nw, active_mask=mask_t)
            ts, ti = torch.topk(scores, k=k_use, largest=True)
            ts_np = ts.cpu().numpy()
            ti_np = ti.cpu().numpy()
            valid = ts_np >= 0.0
            out_s[qi] = np.where(valid, ts_np, 0.0)
            out_i[qi] = np.where(valid, ti_np, -1)
        return out_s, out_i

    @torch.no_grad()
    def score_candidates(self, queries: list[str], cand_idxs: np.ndarray) -> np.ndarray:
        s_word, s_code, has_code = self.score_candidates_split(queries, cand_idxs)
        return np.where(has_code[:, None], 0.5 * s_word + 0.5 * s_code, s_word).astype(np.float32)

    @torch.no_grad()
    def score_candidates_split(
        self, queries: list[str], cand_idxs: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        B, K = cand_idxs.shape
        out_w = np.zeros((B, K), dtype=np.float32)
        out_c = np.zeros((B, K), dtype=np.float32)
        has_code = np.zeros(B, dtype=bool)
        if self.n_entries == 0 or K == 0:
            return out_w, out_c, has_code
        pt = self.packed_t
        if pt is None:
            return out_w, out_c, has_code
        for qi, q in enumerate(queries):
            prep = self._prep_query(q)
            if prep is None:
                continue
            b_idx, b_msk, boosts, code_mask = prep
            raw_idf, _ = self._compute_idf_weights(b_idx, b_msk, boosts)
            T = b_idx.shape[0]
            flat_cols = b_idx.long().reshape(-1)
            flat_msks = b_msk.to(torch.uint8).reshape(-1)
            row_ids = cand_idxs[qi]
            valid = (row_ids >= 0) & (row_ids < self.n_entries)
            safe = np.where(valid, row_ids, 0)
            c_rows = pt[torch.from_numpy(safe).to(device=self.device, dtype=torch.long)][:, flat_cols]
            pres = ((c_rows & flat_msks.unsqueeze(0)) != 0).reshape(K, T, 4).all(dim=-1).float()

            w_word = torch.where(~code_mask, raw_idf, torch.zeros_like(raw_idf))
            if float(w_word.sum().item()) > 1e-6:
                sc_w = (pres @ (w_word / w_word.sum())).cpu().numpy()
                out_w[qi] = np.where(valid, sc_w, 0.0)

            w_code = torch.where(code_mask, raw_idf, torch.zeros_like(raw_idf))
            if float(w_code.sum().item()) > 1e-6:
                has_code[qi] = True
                sc_c = (pres @ (w_code / w_code.sum())).cpu().numpy()
                out_c[qi] = np.where(valid, sc_c, 0.0)
        return out_w, out_c, has_code

    @torch.no_grad()
    def search_and_score_candidates(
        self,
        queries: list[str],
        sem_idxs: np.ndarray,
        k_lex: int = 64,
        tombstones: set[int] | None = None,
        active_mask: np.ndarray | torch.Tensor | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Fused single-pass LexBloom search + candidate union + split `(s_word, s_code, has_code)` scoring!"""
        assert self.n_entries > 0 and (self._bitsliced_u64 is not None or self.packed_t is not None)
        B = len(queries)
        k_sem = sem_idxs.shape[1]
        k_use = min(k_lex, self.n_entries)
        max_u = k_sem + k_use
        cand_arr = np.full((B, max_u), -1, dtype=np.int64)
        out_w = np.zeros((B, max_u), dtype=np.float32)
        out_c = np.zeros((B, max_u), dtype=np.float32)
        has_code = np.zeros(B, dtype=bool)

        mask_np = self._resolve_active_mask(active_mask=active_mask, tombstones=tombstones)

        if self._bitsliced_u64 is not None:
            mask_u64 = self._pack_mask_u64(mask_np)
            for qi, q in enumerate(queries):
                prep_c = self._prep_query_cpu(q)
                seen: set[int] = set()
                u_list: list[int] = []
                for di in sem_idxs[qi]:
                    d = int(di)
                    if d < 0 or d >= self.n_entries or d in seen:
                        continue
                    if mask_np is not None and not bool(mask_np[d]):
                        continue
                    seen.add(d)
                    u_list.append(d)

                if prep_c is None:
                    n_u = min(len(u_list), max_u)
                    if n_u > 0:
                        cand_arr[qi, :n_u] = u_list[:n_u]
                    continue

                bits_l, boosts, code_mask = prep_c
                top_idx_c, top_sc_c, raw_idf = _simd_cpu.lexbloom_bitsliced_scan(
                    self._bitsliced_u64,
                    self.n_entries,
                    bits_l,
                    boosts,
                    topk=k_use,
                    active_mask_u64=mask_u64,
                    active_mask_u8=None if mask_u64 is not None else mask_np,
                )
                for di_raw, sc_raw in zip(top_idx_c.tolist(), top_sc_c.tolist()):
                    if sc_raw > 0.0 and di_raw >= 0 and di_raw not in seen and (mask_np is None or bool(mask_np[di_raw])):
                        seen.add(di_raw)
                        u_list.append(di_raw)

                n_u = min(len(u_list), max_u)
                if n_u == 0:
                    continue
                u_arr = np.asarray(u_list[:n_u], dtype=np.int64)
                cand_arr[qi, :n_u] = u_arr

                sw_c, sc_c, hc_c = _simd_cpu.lexbloom_score_candidates_split(
                    self._bitsliced_u64, self.n_entries, bits_l, raw_idf, code_mask, u_arr
                )
                out_w[qi, :n_u] = sw_c
                out_c[qi, :n_u] = sc_c
                if hc_c:
                    has_code[qi] = True
            return cand_arr, out_w, out_c, has_code

        pt = self.packed_t
        assert pt is not None
        mask_t = (
            torch.from_numpy(mask_np).to(device=self.device, dtype=torch.bool)
            if mask_np is not None
            else None
        )

        for qi, q in enumerate(queries):
            prep = self._prep_query(q)
            seen: set[int] = set()
            u_list: list[int] = []
            for di in sem_idxs[qi]:
                d = int(di)
                if d < 0 or d >= self.n_entries or d in seen:
                    continue
                if mask_np is not None and not bool(mask_np[d]):
                    continue
                seen.add(d)
                u_list.append(d)

            if prep is None:
                n_u = min(len(u_list), max_u)
                if n_u > 0:
                    cand_arr[qi, :n_u] = u_list[:n_u]
                continue

            b_idx, b_msk, boosts, code_mask = prep
            raw_idf, nw = self._compute_idf_weights(b_idx, b_msk, boosts)
            scores = lexbloom_scan_k4(pt, b_idx, b_msk, nw, active_mask=mask_t)
            ts, ti = torch.topk(scores, k=k_use, largest=True)
            for di, sc in zip(ti.cpu().tolist(), ts.cpu().tolist()):
                if sc > 0.0 and di >= 0 and di not in seen and (mask_np is None or bool(mask_np[di])):
                    seen.add(di)
                    u_list.append(di)

            n_u = min(len(u_list), max_u)
            if n_u == 0:
                continue
            cand_arr[qi, :n_u] = u_list[:n_u]

            T = b_idx.shape[0]
            flat_cols = b_idx.long().reshape(-1)
            flat_msks = b_msk.to(torch.uint8).reshape(-1)
            c_rows = pt[torch.tensor(u_list[:n_u], dtype=torch.long, device=self.device)][:, flat_cols]
            pres = ((c_rows & flat_msks.unsqueeze(0)) != 0).reshape(n_u, T, 4).all(dim=-1).float()

            w_word = torch.where(~code_mask, raw_idf, torch.zeros_like(raw_idf))
            if float(w_word.sum().item()) > 1e-6:
                out_w[qi, :n_u] = (pres @ (w_word / w_word.sum())).cpu().numpy()

            w_code = torch.where(code_mask, raw_idf, torch.zeros_like(raw_idf))
            if float(w_code.sum().item()) > 1e-6:
                has_code[qi] = True
                out_c[qi, :n_u] = (pres @ (w_code / w_code.sum())).cpu().numpy()

        return cand_arr, out_w, out_c, has_code

    def export_tensors(
        self, omit_seed: bool = False, *, compress: bool = True
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Serialize LexBloom tensors for `.srm` v2 archives with lossless zstd-9 bit-sliced compression."""
        tensors: dict[str, np.ndarray] = {}
        packed_raw_nbytes = self.n_entries * self.n_bytes
        used_zstd = False
        if compress and HAS_ZSTD and self.n_entries >= 256:
            bs = (
                self._bitsliced_u64
                if self._bitsliced_u64 is not None
                else _packed_to_bitsliced(self.packed_np, self.n_bits)
            )
            bs_le = np.ascontiguousarray(bs, dtype="<u8")
            comp = _zstd.ZstdCompressor(level=9).compress(bs_le.tobytes())
            if len(comp) < packed_raw_nbytes:
                tensors["lexbloom.bitsliced_zstd"] = np.frombuffer(comp, dtype=np.uint8).copy()
                used_zstd = True
        if not used_zstd:
            tensors["lexbloom.packed"] = np.ascontiguousarray(self.packed_np, dtype=np.uint8)
        if self._n_erased > 0 and self.erased_mask.shape[0] == self.n_entries:
            tensors["lexbloom.erased_mask"] = np.ascontiguousarray(self.erased_mask, dtype=np.uint8)
        meta: dict[str, Any] = {"n_bits": self.n_bits, "n_entries": self.n_entries}
        if not omit_seed:
            meta["salt_hex"] = self.salt.hex()
        return tensors, meta

    @classmethod
    def from_tensors(
        cls,
        tensors: dict[str, np.ndarray],
        meta: dict[str, Any] | None = None,
        device: str = "cpu",
        salt_override: bytes | None = None,
        n_records: int | None = None,
    ) -> "ZeroPlaintextLexBloom":
        """Load LexBloom from `.srm` v2 tensors (accepts BOTH `lexbloom.bitsliced_zstd` and legacy `lexbloom.packed`)."""
        m = meta if meta is not None else tensors
        if not isinstance(m, dict):
            raise SRMSecurityError("Invalid lexbloom metadata (expected dict).")
        raw_nb = m.get("n_bits")
        if isinstance(raw_nb, bool) or not isinstance(raw_nb, (int, np.integer)):
            raise SRMSecurityError(f"Invalid lexbloom.n_bits={raw_nb!r}")
        n_bits = int(raw_nb)
        if n_bits not in (256, 512, 1024, 2048):
            raise SRMSecurityError(f"Invalid lexbloom.n_bits={n_bits}")

        if salt_override is not None:
            salt = bytes(salt_override)
        elif "salt" in m and m["salt"] is not None:
            salt = bytes(m["salt"])
        elif "salt_hex" in m and m["salt_hex"] is not None:
            if not isinstance(m["salt_hex"], str):
                raise SRMSecurityError("Invalid lexbloom.salt_hex type.")
            try:
                salt = bytes.fromhex(m["salt_hex"])
            except ValueError as exc:
                raise SRMSecurityError("Malformed lexbloom.salt_hex.") from exc
        else:
            salt = b"simeron-lexbloom-v4"

        obj = cls(n_bits=n_bits, salt=salt, device=device)

        meta_n: int | None = None
        for nk in ("n_entries", "n_records"):
            if nk in m and m[nk] is not None:
                raw_n = m[nk]
                if isinstance(raw_n, bool) or not isinstance(raw_n, (int, np.integer)):
                    raise SRMSecurityError(f"Invalid lexbloom.{nk}={raw_n!r}")
                meta_n = int(raw_n)
                break
        if n_records is not None:
            if isinstance(n_records, bool) or not isinstance(n_records, (int, np.integer)):
                raise SRMSecurityError(f"Invalid n_records={n_records!r}")
            n_rec_int = int(n_records)
            if meta_n is not None and meta_n != n_rec_int:
                raise SRMSecurityError(f"LexBloom n_entries mismatch: {meta_n} != {n_rec_int}")
            expected_n: int | None = n_rec_int
        else:
            expected_n = meta_n

        if expected_n is not None and expected_n < 0:
            raise SRMSecurityError(f"Negative LexBloom n_entries={expected_n}")

        if "lexbloom.bitsliced_zstd" in tensors:
            if expected_n is None:
                raise SRMSecurityError("lexbloom.bitsliced_zstd requires n_entries/n_records in metadata.")
            n_words = (expected_n + 63) // 64
            expected_bytes = n_bits * n_words * 8
            raw_bs = _decompress_bitsliced_zstd(tensors["lexbloom.bitsliced_zstd"], expected_bytes)
            obj.n_entries = expected_n
            if expected_n > 0:
                bs = np.frombuffer(raw_bs, dtype="<u8").astype(np.uint64, copy=True).reshape(n_bits, n_words)
                rem = expected_n & 63
                if rem != 0:
                    valid_mask = (np.uint64(1) << np.uint64(rem)) - np.uint64(1)
                    bs[:, -1] &= valid_mask
                if obj.device.type == "cpu":
                    # Populate _bitsliced_u64 directly; rebuild packed_np / packed_t lazily on demand!
                    obj._bitsliced_u64 = bs
                    obj._packed_np = None
                    obj._packed_t = None
                    obj._sample_t = None
                else:
                    obj._packed_np = _bitsliced_to_packed(bs, expected_n, n_bits)
                    obj._sync_device()
            else:
                obj._packed_np = np.zeros((0, obj.n_bytes), dtype=np.uint8)
                obj._bitsliced_u64 = None
        elif "lexbloom.packed" in tensors or "packed_np" in tensors:
            raw_p = tensors["lexbloom.packed"] if "lexbloom.packed" in tensors else tensors["packed_np"]
            if not isinstance(raw_p, np.ndarray) or raw_p.dtype != np.uint8 or raw_p.ndim != 2 or raw_p.shape[1] != obj.n_bytes:
                raise SRMSecurityError(
                    f"Invalid LexBloom packed shape/dtype: {getattr(raw_p, 'shape', None)} / {getattr(raw_p, 'dtype', None)}"
                )
            if expected_n is not None and int(raw_p.shape[0]) != expected_n:
                raise SRMSecurityError(
                    f"LexBloom packed row count mismatch: {raw_p.shape[0]} != {expected_n}"
                )
            obj._packed_np = np.ascontiguousarray(raw_p, dtype=np.uint8)
            obj.n_entries = int(obj._packed_np.shape[0])
            if obj.n_entries > 0:
                obj._sync_device()
        elif expected_n == 0:
            obj._packed_np = np.zeros((0, obj.n_bytes), dtype=np.uint8)
            obj.n_entries = 0
        else:
            raise SRMSecurityError("Missing lexbloom tensor ('lexbloom.bitsliced_zstd' or 'lexbloom.packed').")

        em_raw = tensors.get("lexbloom.erased_mask")
        if em_raw is None:
            em_raw = tensors.get("erased_mask")
        if em_raw is not None:
            if (
                not isinstance(em_raw, np.ndarray)
                or em_raw.ndim != 1
                or em_raw.shape != (obj.n_entries,)
                or em_raw.dtype not in (np.uint8, np.bool_)
            ):
                raise SRMSecurityError("Invalid lexbloom.erased_mask shape/dtype.")
            obj.erased_mask = np.ascontiguousarray(em_raw, dtype=bool)
            obj._n_erased = int(np.count_nonzero(obj.erased_mask))
        else:
            obj.erased_mask = np.zeros(obj.n_entries, dtype=bool)
            obj._n_erased = 0
        return obj

    def state_dict(self, *, compress: bool = False) -> dict[str, Any]:
        if compress:
            tensors, _ = self.export_tensors(omit_seed=False, compress=True)
            sd: dict[str, Any] = {
                "n_bits": self.n_bits,
                "n_entries": self.n_entries,
                "salt": self.salt,
            }
            sd.update(tensors)
            return sd
        sd = {
            "n_bits": self.n_bits,
            "n_entries": self.n_entries,
            "salt": self.salt,
            "packed_np": self.packed_np,
        }
        if self._n_erased > 0 and self.erased_mask.shape[0] == self.n_entries:
            sd["erased_mask"] = self.erased_mask.copy()
        return sd

    @classmethod
    def from_state_dict(cls, sd: dict[str, Any], device: str = "cpu") -> "ZeroPlaintextLexBloom":
        if "lexbloom.bitsliced_zstd" in sd or "lexbloom.packed" in sd:
            return cls.from_tensors(sd, sd, device=device)
        obj = cls(n_bits=int(sd["n_bits"]), salt=bytes(sd["salt"]), device=device)
        obj._packed_np = np.ascontiguousarray(sd["packed_np"])
        if obj._packed_np.ndim != 2 or obj._packed_np.shape[1] != obj.n_bytes:
            raise ValueError(f"Invalid LexBloom packed shape {obj._packed_np.shape}, expected (*, {obj.n_bytes})")
        obj.n_entries = int(obj._packed_np.shape[0])
        if "erased_mask" in sd and sd["erased_mask"] is not None:
            em = np.ascontiguousarray(sd["erased_mask"], dtype=bool)
            if em.shape != (obj.n_entries,):
                raise ValueError(f"Invalid LexBloom erased_mask shape {em.shape}, expected ({obj.n_entries},)")
            obj.erased_mask = em
            obj._n_erased = int(np.count_nonzero(em))
        else:
            obj.erased_mask = np.zeros(obj.n_entries, dtype=bool)
            obj._n_erased = 0
        if obj.n_entries > 0:
            obj._sync_device()
        return obj


def fuse_dual_plane_scores(
    s_sem: np.ndarray,
    s_word: np.ndarray,
    s_code: np.ndarray,
    has_code: bool,
    *,
    n_query_tokens: int = 0,
) -> np.ndarray:
    """Scale-invariant Dual-Plane score fusion with Peak-Normalized Lexical Dominance (v1.0.0).

    Preserves cohesive semantic ranking on general queries (`s_word <= 0.75` or
    `s_word - bg_6 <= 0.50` -> identically 0.0 extra boost), while rescuing near-exact
    multi-term lexical outliers buried inside long or mixed chunks where dense bi-encoders
    dilute the target sentence.
    """
    sem = np.asarray(s_sem, dtype=np.float32).reshape(-1)
    n_v = int(sem.shape[0])
    if n_v == 0:
        return np.zeros(0, dtype=np.float32)
    sem = np.where(np.isfinite(sem), sem, np.float32(0.0)).astype(np.float32, copy=False)
    if n_v == 1:
        return sem.copy()

    s_w = np.asarray(s_word, dtype=np.float32).reshape(-1)[:n_v]
    s_c = np.asarray(s_code, dtype=np.float32).reshape(-1)[:n_v]
    s_w = np.where(np.isfinite(s_w), s_w, np.float32(0.0)).astype(np.float32, copy=False)
    s_c = np.where(np.isfinite(s_c), s_c, np.float32(0.0)).astype(np.float32, copy=False)

    sem_sorted = np.sort(sem)
    top_sem = sem_sorted[::-1][: min(32, n_v)]
    std_val = float(np.std(top_sem)) if len(top_sem) >= 4 else 0.05
    sigma_sem = max(std_val if math.isfinite(std_val) else 0.05, 0.02)
    base_boost = sigma_sem * (0.20 * s_w + (1.40 * s_c if has_code else 0.0))

    if int(n_query_tokens) >= 2:
        bg_w = float(np.partition(s_w, n_v - 6)[n_v - 6]) if n_v >= 6 else float(np.min(s_w))
        p10_pos = 0.1 * (n_v - 1)
        p10_lo = int(p10_pos)
        p10_hi = p10_lo + 1 if p10_lo + 1 < n_v else p10_lo
        v_lo = float(sem_sorted[p10_lo])
        p10 = v_lo + (p10_pos - p10_lo) * (float(sem_sorted[p10_hi]) - v_lo)
        raw_span = float(sem_sorted[-1]) - p10
        span_sem = max(raw_span if math.isfinite(raw_span) else sigma_sem, sigma_sem)
        cov = np.clip((s_w - 0.75) / 0.15, 0.0, 1.0)
        excess = np.clip((s_w - bg_w - 0.50) / 0.25, 0.0, 1.0)
        dom_boost = (1.25 * span_sem) * (cov * excess)
    else:
        dom_boost = 0.0

    return (sem + base_boost + dom_boost).astype(np.float32, copy=False)


def select_dual_plane_indices(
    s_tot: np.ndarray,
    s_word: np.ndarray,
    s_code: np.ndarray,
    has_code: bool,
    k_out: int,
    *,
    reserve_lexical_for_rerank: bool = False,
) -> np.ndarray:
    """Select top-`k_out` candidate positions from the Dual-Plane union.

    When `reserve_lexical_for_rerank=True` (`k_out >= 8`), reserves up to `min(4, k_out // 4)`
    slots for the strongest non-zero LexBloom hits so dense embedder blindspots never evict
    Rank-#1 lexical matches before the reranker (`LW16` or `FastReranker`) scores them.
    """
    tot = np.asarray(s_tot, dtype=np.float32).reshape(-1)
    n_v = int(tot.shape[0])
    k_take = min(max(0, int(k_out)), n_v)
    if k_take == 0:
        return np.zeros(0, dtype=np.int64)

    dp_order = np.argsort(-tot)
    if (not reserve_lexical_for_rerank) or k_take < 8 or n_v <= k_take:
        return dp_order[:k_take].astype(np.int64, copy=False)

    s_w = np.asarray(s_word, dtype=np.float32).reshape(-1)[:n_v]
    s_c = np.asarray(s_code, dtype=np.float32).reshape(-1)[:n_v]
    lex_key = (2.0 * s_c + s_w) if has_code else s_w

    k_lex_floor = min(4, k_take // 4)
    k_dp = k_take - k_lex_floor
    picked: list[int] = [int(i) for i in dp_order[:k_dp].tolist()]
    seen: set[int] = set(picked)

    lex_order = np.lexsort((-tot, -lex_key))
    lex_added = 0
    for raw_i in lex_order.tolist():
        if lex_added >= k_lex_floor:
            break
        if float(lex_key[raw_i]) <= 0.0:
            break
        if raw_i not in seen:
            picked.append(int(raw_i))
            seen.add(int(raw_i))
            lex_added += 1

    if len(picked) < k_take:
        for raw_i in dp_order[k_dp:].tolist():
            if len(picked) >= k_take:
                break
            if raw_i not in seen:
                picked.append(int(raw_i))
                seen.add(int(raw_i))

    return np.asarray(picked[:k_take], dtype=np.int64)
