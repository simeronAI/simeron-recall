"""Zero-Pickle Safe `.srm` v2 Binary Format (`safetensors` + Streaming `SRM2ENC` + Encrypted Single-File `SRMW` WAL).

Security guarantees:
  1. Compacted unencrypted / Tier-2 `.srm` v2 files are 100% pure Hugging Face `safetensors` archives
     (`file_size == base_st_len`, zero pickle, zero RCE, green HF Hub "Safe" badge, zero-copy streaming write).
  2. Encrypted `.srm` v2 files (`passphrase="..."`) wrap the `safetensors` payload in streaming
     `SRM2ENC\x01` (`AES-256-GCM` + `scrypt` `N=2^16, r=8, p=1`, 64 MiB, 4 MiB chunked streaming <= 4 MiB
     overhead RAM, 64-byte header binding `base_ct_len` and `snapshot_epoch` in GCM AAD), while preserving
     100% backward-compatible loading of v1.0.0 `SRM2ENC\x00` (48-byte header) and optional `compat_v10=True`.
  3. Keyed instances (`secret_key=...`) generate a fresh 16-byte `file_salt` per store, derive isolated
     per-file subkeys (vault AEAD, blind-index salts, Tier-2 manifest MAC, and domain-separated WAL keys)
     from a pre-hashed 256-bit BLAKE2b master key, omit seeds from headers, and authenticate the entire
     Tier-2 archive via constant-time `__metadata__["srm_mac"]`.
  4. Optional single-file `SRMW` write-ahead log (WAL) tail appended after `base_end` uses domain-separated
     WAL subkeys, per-frame subkeys `K_frame = BLAKE2b-256("srm-wal-fk:v1" || frame_salt || frame_seq, key=wal_enc_key)`,
     fresh random 16-byte `frame_salt` + 12-byte `nonce` per frame, 112-byte hash-chained AAD binding
     `("SRM2WAL1", file_anchor_salt, snapshot_epoch, H_prev, frame_header)`, optional trailing 32-byte
     `inner_t2_mac` when BOTH `passphrase` and `secret_key` are active, strict fail-closed torn-tail
     rejection by default (`recover_torn_tail=False`), and `expected_tip_hash` anti-truncation pinning.
  5. Writes are atomic (`mkstemp` -> `0o600` -> `fsync` -> close fd on Windows -> `os.replace` -> parent dir
     `fsync`), cross-platform exclusive advisory file locks prevent concurrent dual writers, cached mutable
     `bytearray(32)` `scrypt` keys are zeroed in-place on `close()`, and legacy v1 pickle files fail closed.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import hmac
import io
import json
import math
import os
import pathlib
import stat
import struct
import sys
import tempfile
import threading
import warnings
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from safetensors import safe_open

try:
    import zstandard as _zstd

    _HAS_ZSTD = True
except ImportError:  # pragma: no cover
    _zstd = None  # type: ignore[assignment]
    _HAS_ZSTD = False

SRM_FORMAT_VERSION = "2.0"

_ENC_MAGIC_V0 = b"SRM2ENC\x00"
_ENC_MAGIC_V1 = b"SRM2ENC\x01"
_ENC_MAGIC = _ENC_MAGIC_V1  # Preserves compatibility with callers checking `raw.startswith(_ENC_MAGIC)`

_ENC_HDR_FMT_V0 = "<8s16s12sIII"  # magic(8), salt(16), nonce(12), scrypt_n, scrypt_r, scrypt_p -> 48 bytes
_ENC_HDR_LEN_V0 = struct.calcsize(_ENC_HDR_FMT_V0)
_ENC_HDR_FMT_V1 = "<8s16s12sIIIQQ"  # + base_ct_len(u64), snapshot_epoch(u64) -> 64 bytes
_ENC_HDR_LEN_V1 = struct.calcsize(_ENC_HDR_FMT_V1)
# Preserves backward compatibility with tests packing a 6-field scrypt DoS header via `_ENC_HDR_FMT`
_ENC_HDR_FMT = _ENC_HDR_FMT_V0
_ENC_HDR_LEN = _ENC_HDR_LEN_V0

_STREAM_CHUNK_BYTES = 4 * 1024 * 1024
_MAX_HEADER_BYTES = 16 * 1024 * 1024
_MAX_SCRYPT_MEM = 128 * 1024 * 1024

# Single-file encrypted WAL (`SRMW`) constants
WAL_MAGIC = b"SRMW"
WAL_AAD_PREFIX = b"SRM2WAL1"
WAL_VERSION = 1
WAL_HDR_FMT = "<4sBBHQ16s12sI"  # magic(4), ver(1), flags(1), reserved(2), seq(8), frame_salt(16), nonce(12), body_len(4) -> 48 bytes
WAL_HDR_LEN = struct.calcsize(WAL_HDR_FMT)

WAL_FLAG_ENCRYPTED = 0x01
WAL_FLAG_TIER3 = 0x02
WAL_FLAG_TIER2 = 0x04
WAL_FLAG_INNER_T2_MAC = 0x08
WAL_FLAG_ZSTD = 0x10
_WAL_SECURITY_FLAG_MASK = WAL_FLAG_ENCRYPTED | WAL_FLAG_TIER3 | WAL_FLAG_TIER2 | WAL_FLAG_INNER_T2_MAC
_WAL_ALL_KNOWN_FLAGS = _WAL_SECURITY_FLAG_MASK | WAL_FLAG_ZSTD

WAL_OP_ADD = 1
WAL_OP_UPDATE = 2
WAL_OP_DELETE = 3

WAL_VEC_NONE = 0
WAL_VEC_EXRABITQ_4B = 1
WAL_VEC_EXRABITQ_1B = 2
WAL_VEC_LEGACY_RABITQ = 3
WAL_VEC_RAW_F16 = 4

_WAL_OP_PAYLOAD_MAGIC = b"SWOP"
_MAX_WAL_FRAME_BYTES = 128 * 1024 * 1024
_MAX_WAL_DECOMP_BYTES = 256 * 1024 * 1024
_MAX_WAL_TOTAL_DECOMPRESSED = 1024 * 1024 * 1024
_MAX_WAL_OPS_PER_FRAME = 1_000_000
_MAX_WAL_FRAMES_PER_FILE = 1_000_000

# Non-overlapping far-past-EOF sentinel lock offsets on Windows (prevents WinError 33 on byte-0 reads)
_WIN_LOCK_OFFSET = 0x7FFFFFF0
_WIN_LOCKEX_OFFSET = 0x7FFFFFFFFFFFFFF0
_WIN_LOCKFILE_FAIL_IMMEDIATELY = 0x00000001
_WIN_LOCKFILE_EXCLUSIVE_LOCK = 0x00000002

_NP_DTYPE_TO_ST: dict[np.dtype, str] = {
    np.dtype("bool"): "BOOL",
    np.dtype("uint8"): "U8",
    np.dtype("int8"): "I8",
    np.dtype("uint16"): "U16",
    np.dtype("int16"): "I16",
    np.dtype("uint32"): "U32",
    np.dtype("int32"): "I32",
    np.dtype("uint64"): "U64",
    np.dtype("int64"): "I64",
    np.dtype("float16"): "F16",
    np.dtype("float32"): "F32",
    np.dtype("float64"): "F64",
}

_ST_DTYPE_TO_NP: dict[str, tuple[np.dtype, int]] = {
    "BOOL": (np.dtype("|b1"), 1),
    "U8": (np.dtype("<u1"), 1),
    "I8": (np.dtype("<i1"), 1),
    "U16": (np.dtype("<u2"), 2),
    "I16": (np.dtype("<i2"), 2),
    "U32": (np.dtype("<u4"), 4),
    "I32": (np.dtype("<i4"), 4),
    "U64": (np.dtype("<u8"), 8),
    "I64": (np.dtype("<i8"), 8),
    "F16": (np.dtype("<f2"), 2),
    "F32": (np.dtype("<f4"), 4),
    "F64": (np.dtype("<f8"), 8),
}

_PROCESS_LOCK_GUARD = threading.Lock()
_PROCESS_LOCKED_PATHS: set[pathlib.Path] = set()


class SRMSecurityError(ValueError):
    """Raised when loading an untrusted legacy pickle file, wrong key/passphrase, or malformed/tampered `.srm` file."""


@dataclass(frozen=True)
class CommitReceipt:
    """Cryptographic commit receipt returned by `RecallStore.commit()` and `RecallStore.compact()`.

    Pin `tip_hash_hex` externally (for example in a database row or audit log) and pass it as
    `expected_tip_hash=` to `RecallStore.open()` / `RecallStore.load()` to detect silent WAL
    tail truncation or whole-file snapshot rollback.
    """

    snapshot_epoch: int
    frame_seq: int
    tip_hash_hex: str
    file_size: int
    compacted: bool


@dataclass
class WALReadResult:
    """Verified WAL scan/replay result returned by `read_wal_frames()`."""

    ops: list[dict[str, Any]]
    frame_count: int
    wal_bytes: int
    valid_end_offset: int
    torn_tail_bytes: int
    tip_hash: bytes
    uncompacted_deletes: int | None
    op_count: int | None


def zero_bytearray(buf: bytearray | None) -> None:
    """Overwrite a mutable `bytearray` key buffer with zeros in place."""
    if buf is not None and len(buf) > 0:
        buf[:] = bytes(len(buf))


def write_all_fd(fd: int, data: bytes | bytearray | memoryview) -> None:
    """Write every byte in `data` to raw OS file descriptor `fd` (short-write safe)."""
    mv = memoryview(data).cast("B")
    total = len(mv)
    written = 0
    while written < total:
        n = os.write(fd, mv[written:])
        if n <= 0:
            raise OSError("Short write to .srm file descriptor.")
        written += n


def _get_win32_lock_api():  # pragma: no cover - Windows-only locking path
    import ctypes

    class _OVERLAPPED(ctypes.Structure):
        _fields_ = [
            ("Internal", ctypes.c_size_t),
            ("InternalHigh", ctypes.c_size_t),
            ("Offset", ctypes.c_uint32),
            ("OffsetHigh", ctypes.c_uint32),
            ("hEvent", ctypes.c_void_p),
        ]

    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        lock_ex = kernel32.LockFileEx
        lock_ex.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(_OVERLAPPED),
        ]
        lock_ex.restype = ctypes.c_int
        unlock_ex = kernel32.UnlockFileEx
        unlock_ex.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(_OVERLAPPED),
        ]
        unlock_ex.restype = ctypes.c_int
        return ctypes, lock_ex, unlock_ex, _OVERLAPPED
    except (AttributeError, OSError):
        return None


def _os_flock_exclusive(fd: int, path: pathlib.Path) -> None:
    if sys.platform == "win32":  # pragma: no cover - Windows-only locking path
        import msvcrt

        cur = os.lseek(fd, 0, os.SEEK_CUR)
        try:
            win_api = _get_win32_lock_api()
            if win_api is not None:
                ctypes_mod, lock_ex, _, overlapped_cls = win_api
                ov = overlapped_cls()
                ov.Offset = _WIN_LOCKEX_OFFSET & 0xFFFFFFFF
                ov.OffsetHigh = (_WIN_LOCKEX_OFFSET >> 32) & 0xFFFFFFFF
                handle = msvcrt.get_osfhandle(fd)
                ok = lock_ex(
                    handle,
                    _WIN_LOCKFILE_EXCLUSIVE_LOCK | _WIN_LOCKFILE_FAIL_IMMEDIATELY,
                    0,
                    1,
                    0,
                    ctypes_mod.byref(ov),
                )
                if ok:
                    return
                err = ctypes_mod.get_last_error()
                if err not in (87, 120):  # Not ERROR_INVALID_PARAMETER / ERROR_CALL_NOT_IMPLEMENTED
                    raise BlockingIOError(
                        f"Store file is locked by another writer: {path} (winerror={err})"
                    )
            try:
                os.lseek(fd, _WIN_LOCK_OFFSET, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise BlockingIOError(f"Store file is locked by another writer: {path}") from exc
        finally:
            try:
                os.lseek(fd, cur, os.SEEK_SET)
            except OSError:
                pass
    else:
        import fcntl

        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (BlockingIOError, OSError) as exc:
            raise BlockingIOError(f"Store file is locked by another writer: {path}") from exc


def _os_funlock(fd: int) -> None:
    if sys.platform == "win32":  # pragma: no cover - Windows-only locking path
        import msvcrt

        try:
            cur = os.lseek(fd, 0, os.SEEK_CUR)
        except OSError:
            cur = None
        try:
            unlocked = False
            win_api = _get_win32_lock_api()
            if win_api is not None:
                ctypes_mod, _, unlock_ex, overlapped_cls = win_api
                ov = overlapped_cls()
                ov.Offset = _WIN_LOCKEX_OFFSET & 0xFFFFFFFF
                ov.OffsetHigh = (_WIN_LOCKEX_OFFSET >> 32) & 0xFFFFFFFF
                try:
                    handle = msvcrt.get_osfhandle(fd)
                    unlocked = bool(unlock_ex(handle, 0, 1, 0, ctypes_mod.byref(ov)))
                except OSError:
                    unlocked = False
            if not unlocked:
                try:
                    os.lseek(fd, _WIN_LOCK_OFFSET, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
        finally:
            if cur is not None:
                try:
                    os.lseek(fd, cur, os.SEEK_SET)
                except OSError:
                    pass
    else:
        import fcntl

        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass


def acquire_process_lock(path: pathlib.Path) -> pathlib.Path:
    """Acquire only the in-process writer guard for `path` (non-blocking)."""
    key = path.resolve()
    with _PROCESS_LOCK_GUARD:
        if key in _PROCESS_LOCKED_PATHS:
            raise BlockingIOError(f"Store file is already open for writing in this process: {path}")
        _PROCESS_LOCKED_PATHS.add(key)
    return key


def acquire_exclusive_lock(fd: int, path: pathlib.Path) -> pathlib.Path:
    """Acquire non-blocking cross-platform exclusive advisory lock + process-local write guard."""
    key = acquire_process_lock(path)
    try:
        _os_flock_exclusive(fd, path)
    except Exception:
        with _PROCESS_LOCK_GUARD:
            _PROCESS_LOCKED_PATHS.discard(key)
        raise
    return key


def reacquire_os_lock(fd: int, path: pathlib.Path) -> None:
    """Re-acquire the OS advisory lock after closing and replacing a file during `compact()`."""
    _os_flock_exclusive(fd, path)


def release_exclusive_lock(
    fd: int | None,
    lock_key: pathlib.Path | None,
    *,
    keep_process_lock: bool = False,
) -> None:
    """Release OS advisory lock and optionally process-local write guard."""
    if fd is not None:
        _os_funlock(fd)
    if (not keep_process_lock) and lock_key is not None:
        with _PROCESS_LOCK_GUARD:
            _PROCESS_LOCKED_PATHS.discard(lock_key)


def derive_secret_params(secret_key: bytes | str, file_salt: bytes | None = None) -> dict[str, Any]:
    """Derive independent keyed parameters from an arbitrary-length non-empty `secret_key` (zero truncation).

    When `file_salt` (16 random bytes per store) is provided, derives an isolated per-file master key
    so two `.srm` files created with the same `SIMERON_SECRET_KEY` never share vault, MAC, WAL, or blind-index keys.
    """
    raw = secret_key.encode("utf-8") if isinstance(secret_key, str) else bytes(secret_key)
    if not raw:
        raise ValueError("secret_key must be non-empty; pass None for unkeyed mode.")
    if len(raw) < 16:
        warnings.warn(
            "secret_key is shorter than 16 bytes; use a 32-byte random key (e.g. secrets.token_hex(32)) "
            "or a passphrase with save(..., passphrase=...) for offline brute-force resistance.",
            UserWarning,
            stacklevel=2,
        )
    # Pre-hash arbitrary-length input into a full 32-byte master key (eliminates BLAKE2b 64-byte key cap!)
    root_master = hashlib.blake2b(raw, person=b"simeron-kdf-v2", digest_size=32).digest()
    if file_salt is not None:
        fs = bytes(file_salt)
        if len(fs) != 16:
            raise SRMSecurityError(f"Invalid file_salt length: expected 16 bytes, got {len(fs)}.")
        master = hashlib.blake2b(b"simeron-recall:file-kdf:v3" + fs, key=root_master, digest_size=32).digest()
    else:
        master = root_master
    salt = hashlib.blake2b(b"simeron-recall:lexbloom-salt:v2", key=master, digest_size=32).digest()
    h_ortho = hashlib.blake2b(b"simeron-recall:ortho-seed:v2", key=master, digest_size=8).digest()
    h_bank = hashlib.blake2b(b"simeron-recall:bank-seed:v2", key=master, digest_size=8).digest()
    h_rabitq = hashlib.blake2b(b"simeron-recall:rabitq-seed:v2", key=master, digest_size=8).digest()
    vault_aead_key = hashlib.blake2b(b"simeron-recall:vault-aead:v2", key=master, digest_size=32).digest()
    meta_salt = hashlib.blake2b(b"simeron-recall:meta-salt:v2", key=master, digest_size=32).digest()
    tier2_mac_key = hashlib.blake2b(b"simeron-recall:tier2-mac:v3", key=master, digest_size=32).digest()
    wal_enc_key = hashlib.blake2b(b"simeron-recall:wal-enc:v1", key=master, digest_size=32).digest()
    wal_inner_mac_key = hashlib.blake2b(b"simeron-recall:wal-inner-mac:v1", key=master, digest_size=32).digest()
    key_check = hashlib.blake2b(b"simeron-recall:key-check:v2", key=master, digest_size=16).hexdigest()
    return {
        "lexbloom_salt": salt,
        "ortho_key_seed": int.from_bytes(h_ortho, "little"),
        "bank_seed": int.from_bytes(h_bank, "little") & 0x0FFFFFFFFFFFFFFF,
        "rabitq_seed": int.from_bytes(h_rabitq, "little") & 0x0FFFFFFFFFFFFFFF,
        "vault_aead_key": vault_aead_key,
        "meta_salt": meta_salt,
        "tier2_mac_key": tier2_mac_key,
        "wal_enc_key": wal_enc_key,
        "wal_inner_mac_key": wal_inner_mac_key,
        "key_check": key_check,
    }


def verify_key_check_tag(derived_tag: str, saved_tag: str) -> bool:
    if not isinstance(saved_tag, str) or len(saved_tag) != 32 or not saved_tag.isascii():
        return False
    return hmac.compare_digest(str(derived_tag), saved_tag)


def derive_wal_keys(
    *,
    scrypt_key: bytes | bytearray | None,
    t2_wal_enc_key: bytes | None,
    t2_wal_inner_mac_key: bytes | None,
    file_anchor_salt: bytes,
    snapshot_epoch: int,
) -> tuple[bytes | None, bytes | None, int]:
    """Derive domain-separated epoch-bound WAL encryption & inner MAC subkeys plus expected security flags."""
    if len(file_anchor_salt) != 16:
        raise SRMSecurityError(f"Invalid WAL file_anchor_salt length: {len(file_anchor_salt)}")
    ep_b = struct.pack("<Q", int(snapshot_epoch))
    has_t3 = scrypt_key is not None
    has_t2 = t2_wal_enc_key is not None
    if not has_t3 and not has_t2:
        return None, None, 0
    if has_t2 and not has_t3:
        assert t2_wal_enc_key is not None
        wk = hashlib.blake2b(
            b"srm-wal-enc:t2:v1" + file_anchor_salt + ep_b,
            key=bytes(t2_wal_enc_key),
            digest_size=32,
        ).digest()
        return wk, None, WAL_FLAG_ENCRYPTED | WAL_FLAG_TIER2
    if has_t3 and not has_t2:
        assert scrypt_key is not None
        wk = hashlib.blake2b(
            b"srm-wal-enc:t3:v1" + file_anchor_salt + ep_b,
            key=bytes(scrypt_key),
            digest_size=32,
        ).digest()
        return wk, None, WAL_FLAG_ENCRYPTED | WAL_FLAG_TIER3
    # Combined Tier 2 + Tier 3: both passphrase AND secret_key protect confidentiality + inner MAC authenticity
    assert scrypt_key is not None and t2_wal_enc_key is not None and t2_wal_inner_mac_key is not None
    wk = hashlib.blake2b(
        b"srm-wal-enc:t23:v1" + file_anchor_salt + ep_b + bytes(t2_wal_enc_key),
        key=bytes(scrypt_key),
        digest_size=32,
    ).digest()
    imk = hashlib.blake2b(
        b"srm-wal-t2mac-key:v1" + file_anchor_salt + ep_b,
        key=bytes(t2_wal_inner_mac_key),
        digest_size=32,
    ).digest()
    return wk, imk, WAL_FLAG_ENCRYPTED | WAL_FLAG_TIER2 | WAL_FLAG_TIER3 | WAL_FLAG_INNER_T2_MAC


def derive_wal_frame_key(wal_enc_key: bytes, frame_salt: bytes, frame_seq: int) -> bytes:
    """Derive a unique 256-bit per-frame AEAD key (eliminates multi-commit GCM nonce-collision bounds)."""
    return hashlib.blake2b(
        b"srm-wal-fk:v1" + frame_salt + struct.pack("<Q", int(frame_seq)),
        key=wal_enc_key,
        digest_size=32,
    ).digest()


def compute_wal_h0(
    file_anchor_salt: bytes,
    snapshot_epoch: int,
    base_len: int,
    base_digest: bytes,
) -> bytes:
    """Compute the initial 32-byte WAL hash-chain anchor `H_0` committing to the exact base snapshot."""
    return hashlib.blake2b(
        b"srm-wal-h0:v1" + file_anchor_salt + struct.pack("<QQ", int(snapshot_epoch), int(base_len)) + base_digest,
        digest_size=32,
    ).digest()


def build_wal_aad(
    file_anchor_salt: bytes,
    snapshot_epoch: int,
    prev_hash: bytes,
    frame_hdr: bytes,
) -> bytes:
    """Build 112-byte hash-chained WAL AAD binding prefix, file anchor, epoch, `H_prev`, and full 48B header."""
    return WAL_AAD_PREFIX + file_anchor_salt + struct.pack("<Q", int(snapshot_epoch)) + prev_hash + frame_hdr


def compute_wal_next_hash(
    prev_hash: bytes,
    frame_hdr: bytes,
    tag_bytes: bytes,
    inner_mac: bytes,
) -> bytes:
    """Advance the 32-byte WAL hash chain `H_seq -> H_{seq+1}`."""
    return hashlib.blake2b(
        b"srm-wal-chain:v1" + prev_hash + frame_hdr + tag_bytes + inner_mac,
        digest_size=32,
    ).digest()


def _to_contig_np(v: Any) -> np.ndarray:
    if hasattr(v, "detach") and hasattr(v, "cpu") and hasattr(v, "numpy"):
        arr = v.detach().cpu().numpy()
    else:
        arr = np.asarray(v)
    if arr.dtype.byteorder == ">" or (
        sys.byteorder == "big" and arr.dtype.byteorder == "=" and arr.dtype.itemsize > 1
    ):
        arr = arr.astype(arr.dtype.newbyteorder("<"))
    # Preserve 0-D scalars verbatim (np.ascontiguousarray silently promotes shape () -> (1,))
    if arr.ndim == 0:
        return arr.copy() if not arr.flags.c_contiguous else arr
    return np.ascontiguousarray(arr)


_MAC_V4_PREFIX = "v4:"
_MAC_V4_CHUNK_BYTES = 4 * 1024 * 1024


def _mac_worker_count() -> int:
    try:
        from . import _simd_cpu

        t = int(_simd_cpu.get_num_threads())
        if t > 0:
            return min(8, t)
    except Exception:
        pass
    return min(8, max(1, os.cpu_count() or 1))


def _hash_mac_v4_leaf(args: tuple[bytes, bytes, bytes, bytes, int, int, int, memoryview | bytes]) -> bytes:
    mac_key, kb, dt, shape_hdr, total_nb, c_idx, n_chunks, chunk_mv = args
    h = hashlib.blake2b(key=mac_key, person=b"srm-t2-leafv4", digest_size=32)
    h.update(struct.pack("<II", len(kb), len(dt)))
    h.update(kb)
    h.update(dt)
    h.update(shape_hdr)
    h.update(struct.pack("<QIIQ", total_nb, c_idx, n_chunks, len(chunk_mv)))
    if len(chunk_mv) > 0:
        h.update(chunk_mv)
    return h.digest()


def compute_srm_v2_mac_v4(mac_key: bytes, tensors: dict[str, np.ndarray], meta_json: str) -> str:
    """Compute a parallel 2-level keyed BLAKE2b-256 Merkle MAC (`v4:<hex64>`) over metadata & tensors."""
    mk = bytes(mac_key)
    names = sorted(tensors.keys())
    tasks: list[tuple[bytes, bytes, bytes, bytes, int, int, int, memoryview | bytes]] = []
    total_payload_bytes = 0
    for k in names:
        kb = k.encode("utf-8")
        arr = _to_contig_np(tensors[k])
        dt = arr.dtype.str.encode("ascii")
        shape_hdr = struct.pack("<I", arr.ndim) + b"".join(struct.pack("<Q", int(d)) for d in arr.shape)
        nb = int(arr.nbytes)
        total_payload_bytes += nb
        if nb == 0:
            tasks.append((mk, kb, dt, shape_hdr, 0, 0, 1, b""))
        else:
            mv = memoryview(arr.reshape(-1)).cast("B")
            n_chunks = (nb + _MAC_V4_CHUNK_BYTES - 1) // _MAC_V4_CHUNK_BYTES
            for c_idx in range(n_chunks):
                off = c_idx * _MAC_V4_CHUNK_BYTES
                tasks.append((mk, kb, dt, shape_hdr, nb, c_idx, n_chunks, mv[off : off + _MAC_V4_CHUNK_BYTES]))

    workers = _mac_worker_count()
    if workers > 1 and len(tasks) >= 2 and total_payload_bytes >= _MAC_V4_CHUNK_BYTES:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            leaves = list(pool.map(_hash_mac_v4_leaf, tasks))
    else:
        leaves = [_hash_mac_v4_leaf(t) for t in tasks]

    root = hashlib.blake2b(key=mk, person=b"srm-t2-rootv4", digest_size=32)
    mj = meta_json.encode("utf-8")
    root.update(struct.pack("<QQQ", len(mj), len(names), len(leaves)))
    root.update(mj)
    for leaf in leaves:
        root.update(leaf)
    return _MAC_V4_PREFIX + root.hexdigest()


def compute_srm_v2_mac(
    mac_key: bytes,
    tensors: dict[str, np.ndarray],
    meta_json: str,
    *,
    version: int = 3,
) -> str:
    """Compute a keyed BLAKE2b-256 manifest MAC (`version=3` sequential hex64 or `version=4` parallel tree)."""
    if int(version) == 4:
        return compute_srm_v2_mac_v4(mac_key, tensors, meta_json)
    if int(version) != 3:
        raise ValueError(f"Unsupported SRM MAC version: {version!r}")
    h = hashlib.blake2b(key=bytes(mac_key), person=b"srm-tier2-macv3", digest_size=32)
    mj = meta_json.encode("utf-8")
    h.update(struct.pack("<Q", len(mj)))
    h.update(mj)
    names = sorted(tensors.keys())
    h.update(struct.pack("<Q", len(names)))
    for k in names:
        kb = k.encode("utf-8")
        arr = _to_contig_np(tensors[k])
        dt = arr.dtype.str.encode("ascii")
        h.update(struct.pack("<II", len(kb), len(dt)))
        h.update(kb)
        h.update(dt)
        h.update(struct.pack("<I", arr.ndim))
        for dim in arr.shape:
            h.update(struct.pack("<Q", int(dim)))
        if arr.nbytes > 0:
            raw_view = memoryview(arr.reshape(-1)).cast("B")
            h.update(struct.pack("<Q", len(raw_view)))
            h.update(raw_view)
        else:
            h.update(struct.pack("<Q", 0))
    return h.hexdigest()


def verify_srm_v2_mac(
    mac_key: bytes,
    tensors: dict[str, np.ndarray],
    meta_json: str | None,
    saved_mac: str | None,
) -> bool:
    if not isinstance(saved_mac, str) or not isinstance(meta_json, str):
        return False
    if _try_parse_mac_digest32(saved_mac) is None:
        return False
    if saved_mac.startswith(_MAC_V4_PREFIX) and len(saved_mac) == 67:
        expected = compute_srm_v2_mac_v4(mac_key, tensors, meta_json)
        return hmac.compare_digest(expected, saved_mac)
    if len(saved_mac) == 64:
        expected = compute_srm_v2_mac(mac_key, tensors, meta_json, version=3)
        return hmac.compare_digest(expected, saved_mac)
    return False


def _get_aesgcm():
    try:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        return AESGCM
    except ImportError as exc:
        raise ImportError(
            "AEAD passphrase encryption requires `cryptography>=41.0.0`. "
            "Install it with `pip install cryptography`."
        ) from exc


def _get_aes_gcm_cipher():
    try:
        from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

        return Cipher, algorithms, modes
    except ImportError as exc:
        raise ImportError(
            "AEAD passphrase encryption requires `cryptography>=41.0.0`. "
            "Install it with `pip install cryptography`."
        ) from exc


def _validate_scrypt_params(n: int, r: int, p: int) -> None:
    if (
        n < 16384
        or n > 2**16
        or (n & (n - 1)) != 0
        or r < 1
        or r > 16
        or p < 1
        or p > 4
        or (n * r * p) > 2**20
        or (128 * r * (n + p + 2)) > _MAX_SCRYPT_MEM
    ):
        raise SRMSecurityError("Invalid or excessive scrypt KDF parameters in encrypted .srm header.")


def _derive_aead_key(passphrase: str | bytes, salt: bytes, n: int = 65536, r: int = 8, p: int = 1) -> bytes:
    pw = passphrase.encode("utf-8") if isinstance(passphrase, str) else bytes(passphrase)
    if not pw:
        raise ValueError("passphrase must be non-empty; pass None for unencrypted safetensors save.")
    _validate_scrypt_params(n, r, p)
    try:
        if hasattr(hashlib, "scrypt"):
            return hashlib.scrypt(pw, salt=salt, n=n, r=r, p=p, maxmem=_MAX_SCRYPT_MEM, dklen=32)
        from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

        return Scrypt(salt=salt, length=32, n=n, r=r, p=p).derive(pw)
    except (ValueError, OverflowError) as exc:
        raise SRMSecurityError(f"scrypt key derivation failed: {exc}") from exc


def _is_safetensors_header(prefix: bytes, total_size: int | None = None) -> bool:
    if len(prefix) < 10:
        return False
    hdr_len = struct.unpack("<Q", prefix[:8])[0]
    if hdr_len < 2 or hdr_len > _MAX_HEADER_BYTES:
        return False
    if total_size is not None and (8 + hdr_len) > total_size:
        return False
    return prefix[8:9] == b"{"


def _fsync_dir(dir_path: pathlib.Path) -> None:
    if not hasattr(os, "O_DIRECTORY"):
        return
    try:
        dfd = os.open(str(dir_path), os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    except OSError:
        pass


def _prepare_st_plan(
    clean_tensors: dict[str, np.ndarray],
    st_meta: dict[str, str],
) -> tuple[bytes, list[tuple[str, np.ndarray]], int, bytes]:
    """Build an 8-byte-aligned Hugging Face `safetensors` header plan without copying tensor payloads."""
    ordered = sorted(clean_tensors.items(), key=lambda kv: (-kv[1].dtype.itemsize, kv[0]))
    hdr_dict: dict[str, Any] = {"__metadata__": {str(k): str(v) for k, v in st_meta.items()}}
    offset = 0
    for name, arr in ordered:
        st_dt = _NP_DTYPE_TO_ST.get(arr.dtype)
        if st_dt is None:
            raise ValueError(f"Unsupported tensor dtype for .srm safetensors export: {arr.dtype}")
        nb = int(arr.nbytes)
        hdr_dict[name] = {
            "dtype": st_dt,
            "shape": [int(d) for d in arr.shape],
            "data_offsets": [offset, offset + nb],
        }
        offset += nb
    hdr_bytes = json.dumps(hdr_dict, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    if pad:
        hdr_bytes += b" " * pad
    prefix_bytes = struct.pack("<Q", len(hdr_bytes)) + hdr_bytes
    base_st_len = len(prefix_bytes) + offset
    return prefix_bytes, ordered, base_st_len, hdr_bytes


def _write_st_streaming_fd(
    f: Any,
    prefix_bytes: bytes,
    ordered_tensors: list[tuple[str, np.ndarray]],
    *,
    compute_digest: bool = False,
) -> tuple[int, bytes | None]:
    """Stream a pure Hugging Face `safetensors` file directly from NumPy tensor views (0 duplicate RAM)."""
    h = hashlib.blake2b(digest_size=32) if compute_digest else None
    f.write(prefix_bytes)
    if h is not None:
        h.update(prefix_bytes)
    written = len(prefix_bytes)
    for _, arr in ordered_tensors:
        nb = int(arr.nbytes)
        if nb <= 0:
            continue
        mv = memoryview(arr.reshape(-1)).cast("B")
        for off in range(0, nb, _STREAM_CHUNK_BYTES):
            chunk = mv[off : off + _STREAM_CHUNK_BYTES]
            f.write(chunk)
            if h is not None:
                h.update(chunk)
        written += nb
    return written, (h.digest() if h is not None else None)


def _hash_file_range_blake2b(f: Any, length: int) -> bytes:
    """Stream-hash `[0 : length]` of file object `f` into a 32-byte BLAKE2b digest in 4 MiB chunks."""
    h = hashlib.blake2b(digest_size=32)
    f.seek(0)
    rem = int(length)
    while rem > 0:
        chunk = f.read(min(_STREAM_CHUNK_BYTES, rem))
        if not chunk:
            raise SRMSecurityError("Unexpected EOF while hashing .srm base archive.")
        h.update(chunk)
        rem -= len(chunk)
    return h.digest()


MAX_ZSTD_WINDOW_BYTES = 32 * 1024 * 1024  # 32 MiB hard window cap (L1/L3 encoders use <= 2 MiB)
_ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"


def validate_zstd_frames(
    src_mv: memoryview | bytes | bytearray,
    max_bytes: int,
    label: str,
    *,
    max_frames: int = 256,
    max_window_bytes: int = MAX_ZSTD_WINDOW_BYTES,
    exact_size: bool = True,
) -> tuple[int, bool]:
    """Shared RFC 8878 Zstd frame-structure pre-validator (zero-copy, fail-closed).

    Walks every Zstd frame from byte 0 to `len(src_mv)` BEFORE any buffer allocation or
    decompression, blocking:
      - skippable frames (`0x184D2A50..5F`), external dictionary IDs, and non-standard magic,
      - excessive `window_size > max_window_bytes` (default 32 MiB),
      - `CONTENTSIZE_ERROR` or summed known `content_size > max_bytes`,
      - illegal `btype == 3` (reserved) and `btype == 2, bsize == 0` (empty compressed block),
      - lying `Frame_Content_Size` exceeding mathematical max output `frame_raw_rle + n_comp_blocks * block_max`
        (and exact equality `frame_raw_rle == content_size` when `n_comp_blocks == 0`),
      - excessive frame counts (`> max_frames`), truncated blocks/checksums, and trailing junk bytes.

    Returns `(known_content_size_sum, all_frames_had_known_size)`.
    """
    if not _HAS_ZSTD:
        raise ImportError(
            f"Loading zstd-compressed {label} requires `zstandard>=0.22.0`. Install with `pip install zstandard`."
        )
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, (int, np.integer)):
        raise SRMSecurityError(f"Invalid max_bytes type for {label}: {max_bytes!r}")
    max_b = int(max_bytes)
    if max_b < 0 or max_b > 4 * 1024 * 1024 * 1024:
        raise SRMSecurityError(f"Invalid max_bytes={max_b} for {label}")
    mv = memoryview(src_mv).cast("B")
    total_len = len(mv)
    if total_len == 0:
        if max_b == 0:
            return 0, True
        raise SRMSecurityError(f"Empty zstd payload for non-empty {label}")

    unknown_sz = getattr(_zstd, "CONTENTSIZE_UNKNOWN", 0xFFFFFFFFFFFFFFFF)
    error_sz = getattr(_zstd, "CONTENTSIZE_ERROR", 0xFFFFFFFFFFFFFFFE)
    pos = 0
    frames = 0
    known_sum = 0
    all_known = True
    raw_rle_total = 0
    blocks = 0
    max_blocks = max(65536, (max_b // 1024) + 1024)

    while pos < total_len:
        frames += 1
        if frames > max_frames:
            raise SRMSecurityError(f"{label} zstd stream exceeds max frame count {max_frames}.")
        if pos + 4 > total_len or mv[pos : pos + 4].tobytes() != _ZSTD_MAGIC:
            raise SRMSecurityError(f"Invalid or skippable zstd frame magic in {label} at offset {pos}.")
        sub = mv[pos:]
        try:
            hdr_sz = int(_zstd.frame_header_size(sub))
            fp = _zstd.get_frame_parameters(sub)
        except Exception as exc:
            raise SRMSecurityError(f"Corrupted zstd frame header in {label}: {exc}") from exc
        if hdr_sz < 5 or pos + hdr_sz > total_len:
            raise SRMSecurityError(f"Truncated zstd frame header in {label} at offset {pos}.")
        if fp.content_size == error_sz:
            raise SRMSecurityError(f"Corrupted zstd frame content size in {label}.")
        if int(fp.dict_id) != 0:
            raise SRMSecurityError(f"External zstd dictionary ID not permitted in {label}.")
        win_sz = int(fp.window_size)
        has_fcs = fp.content_size != unknown_sz
        fcs = int(fp.content_size) if has_fcs else -1
        if win_sz < 0 or (win_sz == 0 and not (has_fcs and fcs == 0)) or win_sz > max_window_bytes:
            raise SRMSecurityError(
                f"{label} zstd frame window_size {win_sz} exceeds safety cap {max_window_bytes}."
            )
        if has_fcs:
            known_sum += fcs
            if known_sum > max_b:
                raise SRMSecurityError(
                    f"{label} zstd frame claims {known_sum} bytes > expected {max_b} (zip-bomb blocked)."
                )
        else:
            all_known = False

        block_max = min(win_sz, 131072)
        frame_raw_rle = 0
        n_comp_blocks = 0
        pos += hdr_sz
        while True:
            blocks += 1
            if blocks > max_blocks:
                raise SRMSecurityError(f"{label} zstd stream exceeds maximum block count.")
            if pos + 3 > total_len:
                raise SRMSecurityError(f"Truncated zstd block header in {label}.")
            bh = mv[pos] | (mv[pos + 1] << 8) | (mv[pos + 2] << 16)
            pos += 3
            last = bh & 1
            btype = (bh >> 1) & 3
            bsize = bh >> 3
            if btype == 3:
                raise SRMSecurityError(f"Reserved zstd block type in {label}.")
            if btype == 2 and bsize == 0:
                raise SRMSecurityError(f"Illegal zero-length compressed zstd block in {label}.")
            if bsize > block_max:
                raise SRMSecurityError(f"{label} zstd block size {bsize} exceeds RFC 8878 Block_Maximum_Size {block_max}.")
            if btype in (0, 1):
                frame_raw_rle += bsize
                raw_rle_total += bsize
                if raw_rle_total > max_bytes or (has_fcs and frame_raw_rle > fcs):
                    raise SRMSecurityError(
                        f"{label} zstd raw/RLE output exceeds limit {max_bytes} (zip-bomb blocked)."
                    )
            else:
                n_comp_blocks += 1
            wire = 1 if btype == 1 else bsize
            if pos + wire > total_len:
                raise SRMSecurityError(f"Truncated zstd block payload in {label}.")
            pos += wire
            if last:
                break
        if has_fcs:
            if n_comp_blocks == 0:
                if frame_raw_rle != fcs:
                    raise SRMSecurityError(
                        f"{label} zstd raw/RLE frame declares content_size {fcs} != actual {frame_raw_rle}."
                    )
            elif frame_raw_rle + n_comp_blocks * block_max < fcs:
                raise SRMSecurityError(
                    f"{label} zstd frame content_size {fcs} exceeds mathematical max output for {n_comp_blocks} compressed block(s)."
                )
        if fp.has_checksum:
            if pos + 4 > total_len:
                raise SRMSecurityError(f"Truncated zstd frame checksum in {label}.")
            pos += 4

    if exact_size and all_known and known_sum != max_bytes:
        raise SRMSecurityError(f"{label} zstd frame header declares {known_sum} bytes != expected {max_bytes}.")
    return known_sum, all_known


def _try_parse_hex32(val: Any) -> bytes | None:
    if not isinstance(val, str) or len(val) != 64 or (not val.isascii()) or (val != val.lower()):
        return None
    try:
        out = bytes.fromhex(val)
        return out if len(out) == 32 else None
    except ValueError:
        return None


def _try_parse_mac_digest32(val: Any) -> bytes | None:
    if not isinstance(val, str):
        return None
    if val.startswith(_MAC_V4_PREFIX) and len(val) == 67:
        return _try_parse_hex32(val[3:])
    return _try_parse_hex32(val)


def _write_srm2enc_streaming_fd(
    f: Any,
    prefix_bytes: bytes,
    ordered_tensors: list[tuple[str, np.ndarray]],
    base_st_len: int,
    *,
    key: bytes | bytearray,
    salt: bytes,
    nonce: bytes,
    scrypt_n: int,
    scrypt_r: int,
    scrypt_p: int,
    snapshot_epoch: int,
    compat_v10: bool = False,
) -> tuple[int, bytes]:
    """Stream `SRM2ENC` (`\x01` 64B header or `\x00` 48B v1.0 compat) using 4 MiB AES-256-GCM chunks."""
    Cipher, algorithms, modes = _get_aes_gcm_cipher()
    base_ct_len = base_st_len + 16
    if compat_v10:
        hdr = struct.pack(_ENC_HDR_FMT_V0, _ENC_MAGIC_V0, salt, nonce, scrypt_n, scrypt_r, scrypt_p)
    else:
        hdr = struct.pack(
            _ENC_HDR_FMT_V1,
            _ENC_MAGIC_V1,
            salt,
            nonce,
            scrypt_n,
            scrypt_r,
            scrypt_p,
            base_ct_len,
            int(snapshot_epoch),
        )
    f.write(hdr)
    encryptor = Cipher(algorithms.AES(bytes(key)), modes.GCM(nonce)).encryptor()
    encryptor.authenticate_additional_data(hdr)

    p_mv = memoryview(prefix_bytes)
    for off in range(0, len(p_mv), _STREAM_CHUNK_BYTES):
        out_c = encryptor.update(p_mv[off : off + _STREAM_CHUNK_BYTES])
        if out_c:
            f.write(out_c)

    for _, arr in ordered_tensors:
        nb = int(arr.nbytes)
        if nb <= 0:
            continue
        mv = memoryview(arr.reshape(-1)).cast("B")
        for off in range(0, nb, _STREAM_CHUNK_BYTES):
            out_c = encryptor.update(mv[off : off + _STREAM_CHUNK_BYTES])
            if out_c:
                f.write(out_c)

    tail = encryptor.finalize()
    if tail:
        f.write(tail)
    tag = encryptor.tag
    f.write(tag)
    return len(hdr) + base_ct_len, tag


def _parse_st_header_and_len(
    hdr_bytes: bytes,
    total_size: int,
    *,
    require_exact_size: bool = False,
) -> tuple[dict[str, Any], int]:
    """Strictly parse a safetensors JSON header and return `(hdr_json, base_st_len)`."""
    try:
        hdr_json = json.loads(hdr_bytes.decode("utf-8"))
    except Exception as exc:
        raise SRMSecurityError(f"Corrupted safetensors header JSON: {exc}") from exc
    if not isinstance(hdr_json, dict):
        raise SRMSecurityError("Invalid safetensors header root (expected JSON object).")

    intervals: list[tuple[int, int]] = []
    for k, entry in hdr_json.items():
        if k == "__metadata__":
            if not isinstance(entry, dict):
                raise SRMSecurityError("Invalid safetensors __metadata__ section.")
            continue
        if not isinstance(entry, dict):
            raise SRMSecurityError(f"Invalid tensor header entry for {k!r}.")
        dt_name = entry.get("dtype")
        if dt_name not in _ST_DTYPE_TO_NP:
            raise SRMSecurityError(f"Unsupported or invalid safetensors dtype {dt_name!r} for {k!r}.")
        _, itemsize = _ST_DTYPE_TO_NP[dt_name]
        shape = entry.get("shape")
        if not isinstance(shape, list) or len(shape) > 16:
            raise SRMSecurityError(f"Invalid tensor shape for {k!r}.")
        n_elem = 1
        for dim in shape:
            if isinstance(dim, bool) or not isinstance(dim, int) or dim < 0 or dim > (1 << 50):
                raise SRMSecurityError(f"Invalid tensor dimension {dim!r} for {k!r}.")
            n_elem *= dim
            if n_elem > (1 << 50):
                raise SRMSecurityError(f"Tensor element count overflow for {k!r}.")
        offsets = entry.get("data_offsets")
        if not isinstance(offsets, list) or len(offsets) != 2:
            raise SRMSecurityError(f"Invalid data_offsets for {k!r}.")
        s, e = offsets[0], offsets[1]
        if isinstance(s, bool) or isinstance(e, bool) or not isinstance(s, int) or not isinstance(e, int):
            raise SRMSecurityError(f"Invalid data_offsets types for {k!r}.")
        if s < 0 or e < s or (e - s) != n_elem * itemsize:
            raise SRMSecurityError(f"Invalid tensor byte range [{s}, {e}] for {k!r}.")
        intervals.append((s, e))

    intervals.sort(key=lambda iv: (iv[0], iv[1]))
    prev_end = 0
    for s, e in intervals:
        if s != prev_end:
            raise SRMSecurityError("Non-contiguous or overlapping tensor data_offsets in safetensors header.")
        prev_end = e

    base_st_len = 8 + len(hdr_bytes) + prev_end
    if base_st_len > total_size:
        raise SRMSecurityError("Truncated safetensors payload.")
    if require_exact_size and base_st_len != total_size:
        raise SRMSecurityError("Unexpected trailing bytes inside safetensors payload.")
    return hdr_json, base_st_len


def _load_st_tensors_from_buffer(
    buf: memoryview,
    hdr_json: dict[str, Any],
    data_offset: int,
) -> dict[str, np.ndarray]:
    tensors: dict[str, np.ndarray] = {}
    for k, entry in hdr_json.items():
        if k == "__metadata__":
            continue
        np_dt, _ = _ST_DTYPE_TO_NP[entry["dtype"]]
        shape = tuple(int(d) for d in entry["shape"])
        s, e = int(entry["data_offsets"][0]), int(entry["data_offsets"][1])
        if e == s:
            try:
                tensors[k] = np.empty(shape, dtype=np_dt)
            except (ValueError, MemoryError, OverflowError) as exc:
                raise SRMSecurityError(f"Invalid tensor shape {shape!r} for {k!r}: {exc}") from exc
        else:
            raw_slice = buf[data_offset + s : data_offset + e]
            try:
                arr = np.frombuffer(raw_slice, dtype=np_dt).reshape(shape).copy()
            except (ValueError, MemoryError, OverflowError) as exc:
                raise SRMSecurityError(f"Invalid tensor shape {shape!r} for {k!r}: {exc}") from exc
            tensors[k] = arr
    return tensors


def _load_st_tensors_from_file_slice(
    f: Any,
    hdr_json: dict[str, Any],
    data_offset: int,
) -> dict[str, np.ndarray]:
    tensors: dict[str, np.ndarray] = {}
    for k, entry in hdr_json.items():
        if k == "__metadata__":
            continue
        np_dt, _ = _ST_DTYPE_TO_NP[entry["dtype"]]
        shape = tuple(int(d) for d in entry["shape"])
        s, e = int(entry["data_offsets"][0]), int(entry["data_offsets"][1])
        nb = e - s
        if nb == 0:
            try:
                tensors[k] = np.empty(shape, dtype=np_dt)
            except (ValueError, MemoryError, OverflowError) as exc:
                raise SRMSecurityError(f"Invalid tensor shape {shape!r} for {k!r}: {exc}") from exc
        else:
            f.seek(data_offset + s)
            try:
                arr = np.empty(shape, dtype=np_dt)
            except (ValueError, MemoryError, OverflowError) as exc:
                raise SRMSecurityError(f"Invalid tensor shape {shape!r} for {k!r}: {exc}") from exc
            mv = memoryview(arr.reshape(-1)).cast("B")
            pos = 0
            while pos < nb:
                n = f.readinto(mv[pos:])
                if not n:
                    raise SRMSecurityError(f"Truncated tensor payload for {k!r}.")
                pos += n
            tensors[k] = arr
    return tensors


def _resolve_t12_anchor_and_h0(
    meta: dict[str, Any],
    meta_json: str,
    srm_mac: str | None,
    hdr_bytes: bytes,
    base_st_len: int,
    base_digest_override: bytes | None = None,
) -> tuple[bytes, int, bytes]:
    raw_ep = meta.get("snapshot_epoch", 1)
    if isinstance(raw_ep, bool) or not isinstance(raw_ep, int) or raw_ep < 0:
        raise SRMSecurityError(f"Invalid snapshot_epoch in .srm metadata: {raw_ep!r}")
    snapshot_epoch = int(raw_ep)

    mac_bytes = _try_parse_mac_digest32(srm_mac)
    if meta.get("keyed"):
        fs_hex = meta.get("file_salt_hex")
        if fs_hex is not None:
            try:
                anchor_salt = bytes.fromhex(str(fs_hex))
            except ValueError as exc:
                raise SRMSecurityError("Malformed file_salt_hex in .srm metadata.") from exc
            if len(anchor_salt) != 16:
                raise SRMSecurityError(f"Invalid file_salt_hex length: expected 16 bytes, got {len(anchor_salt)}.")
        elif mac_bytes is not None and isinstance(srm_mac, str):
            anchor_salt = hashlib.blake2b(b"srm-legacy-fs:" + srm_mac.encode("ascii"), digest_size=16).digest()
        else:
            anchor_salt = b"\x00" * 16
        if mac_bytes is not None:
            base_digest = mac_bytes
        elif base_digest_override is not None:
            base_digest = base_digest_override
        else:
            base_digest = hashlib.blake2b(hdr_bytes, digest_size=32).digest()
    else:
        wa_hex = meta.get("wal_anchor_hex")
        if wa_hex is not None:
            try:
                anchor_salt = bytes.fromhex(str(wa_hex))
            except ValueError as exc:
                raise SRMSecurityError("Malformed wal_anchor_hex in .srm metadata.") from exc
            if len(anchor_salt) != 16:
                raise SRMSecurityError(f"Invalid wal_anchor_hex length: expected 16 bytes, got {len(anchor_salt)}.")
        else:
            anchor_salt = hashlib.blake2b(
                b"srm-t1-legacy-anchor:" + meta_json.encode("utf-8"),
                digest_size=16,
            ).digest()
        base_digest = (
            base_digest_override
            if base_digest_override is not None
            else hashlib.blake2b(hdr_bytes, digest_size=32).digest()
        )

    base_h0 = compute_wal_h0(anchor_salt, snapshot_epoch, base_st_len, base_digest)
    return anchor_salt, snapshot_epoch, base_h0


def _stream_save_to_fileobj(
    f: Any,
    tensors: dict[str, np.ndarray],
    metadata: dict[str, Any],
    *,
    passphrase: str | bytes | None = None,
    mac_key: bytes | None = None,
    snapshot_epoch: int = 1,
    compat_v10: bool = False,
    cached_scrypt_key: bytearray | bytes | None = None,
    cached_scrypt_salt: bytes | None = None,
    cached_scrypt_params: tuple[int, int, int] | None = None,
    keep_scrypt_key: bool = False,
) -> dict[str, Any]:
    """Core zero-copy streaming serializer with overlapped `scrypt` for fresh Tier-3 saves."""
    use_tier3 = (passphrase is not None) or (cached_scrypt_key is not None)
    scrypt_pool: concurrent.futures.ThreadPoolExecutor | None = None
    scrypt_fut: concurrent.futures.Future[bytes] | None = None
    salt: bytes | None = None
    nonce: bytes | None = None
    scrypt_n, scrypt_r, scrypt_p = 65536, 8, 1
    key_ba: bytearray | None = None
    owns_key_ba = False

    if use_tier3:
        nonce = os.urandom(12)
        if cached_scrypt_key is not None and passphrase is None:
            if len(cached_scrypt_key) != 32 or cached_scrypt_salt is None or len(cached_scrypt_salt) != 16:
                raise SRMSecurityError("Invalid cached scrypt key/salt state.")
            if cached_scrypt_params is None or len(cached_scrypt_params) != 3:
                raise SRMSecurityError("Missing cached scrypt parameters.")
            scrypt_n, scrypt_r, scrypt_p = (int(x) for x in cached_scrypt_params)
            _validate_scrypt_params(scrypt_n, scrypt_r, scrypt_p)
            salt = bytes(cached_scrypt_salt)
            key_ba = bytearray(cached_scrypt_key)
            owns_key_ba = not keep_scrypt_key
        else:
            assert passphrase is not None
            pw_check = passphrase.encode("utf-8") if isinstance(passphrase, str) else bytes(passphrase)
            if not pw_check:
                raise ValueError("passphrase must be non-empty; pass None for unencrypted safetensors save.")
            salt = os.urandom(16)
            scrypt_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            scrypt_fut = scrypt_pool.submit(_derive_aead_key, passphrase, salt, scrypt_n, scrypt_r, scrypt_p)

    try:
        clean_tensors = {k: _to_contig_np(v) for k, v in tensors.items()}
        if not clean_tensors:
            clean_tensors["srm.empty"] = np.zeros(0, dtype=np.uint8)
        meta_json = json.dumps(metadata, ensure_ascii=False, separators=(",", ":"))
        st_meta: dict[str, str] = {
            "srm_format": SRM_FORMAT_VERSION,
            "srm_meta_json": meta_json,
        }
        srm_mac: str | None = None
        if mac_key is not None:
            srm_mac = compute_srm_v2_mac(mac_key, clean_tensors, meta_json, version=(3 if compat_v10 else 4))
            st_meta["srm_mac"] = srm_mac
        prefix_bytes, ordered, base_st_len, hdr_bytes = _prepare_st_plan(clean_tensors, st_meta)

        if not use_tier3:
            has_t2_mac = bool(metadata.get("keyed")) and (_try_parse_mac_digest32(srm_mac) is not None)
            total_written, full_base_digest = _write_st_streaming_fd(
                f,
                prefix_bytes,
                ordered,
                compute_digest=not has_t2_mac,
            )
            anchor_salt, ep_eff, base_h0 = _resolve_t12_anchor_and_h0(
                metadata,
                meta_json,
                srm_mac,
                hdr_bytes,
                base_st_len,
                base_digest_override=full_base_digest,
            )
            return {
                "base_end": total_written,
                "file_size": total_written,
                "snapshot_epoch": ep_eff,
                "file_anchor_salt": anchor_salt,
                "base_h0": base_h0,
                "scrypt_key": None,
                "scrypt_salt": None,
                "scrypt_params": None,
                "srm2enc_version": None,
            }

        if scrypt_fut is not None:
            key_ba = bytearray(scrypt_fut.result())
            owns_key_ba = not keep_scrypt_key
        assert key_ba is not None and salt is not None and nonce is not None
        total_written, base_tag = _write_srm2enc_streaming_fd(
            f,
            prefix_bytes,
            ordered,
            base_st_len,
            key=key_ba,
            salt=salt,
            nonce=nonce,
            scrypt_n=scrypt_n,
            scrypt_r=scrypt_r,
            scrypt_p=scrypt_p,
            snapshot_epoch=int(snapshot_epoch),
            compat_v10=compat_v10,
        )
        base_ct_len = base_st_len + 16
        base_h0 = compute_wal_h0(salt, int(snapshot_epoch), base_ct_len, base_tag)
        ret_key = key_ba if keep_scrypt_key else None
        return {
            "base_end": total_written,
            "file_size": total_written,
            "snapshot_epoch": int(snapshot_epoch),
            "file_anchor_salt": salt,
            "base_h0": base_h0,
            "scrypt_key": ret_key,
            "scrypt_salt": salt,
            "scrypt_params": (scrypt_n, scrypt_r, scrypt_p),
            "srm2enc_version": 0 if compat_v10 else 1,
        }
    finally:
        if scrypt_pool is not None:
            scrypt_pool.shutdown(wait=True)
        if owns_key_ba and key_ba is not None:
            zero_bytearray(key_ba)


def save_srm_v2_bytes(
    tensors: dict[str, np.ndarray],
    metadata: dict[str, Any],
    passphrase: str | bytes | None = None,
    mac_key: bytes | None = None,
    *,
    snapshot_epoch: int = 1,
    compat_v10: bool = False,
) -> bytes:
    """Serialize a safe zero-pickle `.srm` v2 checkpoint directly to `bytes` (optionally AES-256-GCM encrypted)."""
    buf = io.BytesIO()
    _stream_save_to_fileobj(
        buf,
        tensors=tensors,
        metadata=metadata,
        passphrase=passphrase,
        mac_key=mac_key,
        snapshot_epoch=snapshot_epoch,
        compat_v10=compat_v10,
        keep_scrypt_key=False,
    )
    return buf.getvalue()


def save_srm_v2(
    path: str | pathlib.Path,
    tensors: dict[str, np.ndarray],
    metadata: dict[str, Any],
    passphrase: str | bytes | None = None,
    mac_key: bytes | None = None,
    *,
    snapshot_epoch: int = 1,
    compat_v10: bool = False,
    cached_scrypt_key: bytearray | bytes | None = None,
    cached_scrypt_salt: bytes | None = None,
    cached_scrypt_params: tuple[int, int, int] | None = None,
    before_replace: Callable[[], None] | None = None,
    return_info: bool = False,
) -> dict[str, Any] | None:
    """Atomically write a safe zero-pickle `.srm` v2 checkpoint (`0o600` permissions, streaming write, fsync + replace)."""
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(dir=str(p.parent), prefix=f".{p.name}.", suffix=".tmp")
    info: dict[str, Any] | None = None
    try:
        try:
            os.chmod(tmp_name, 0o600)
        except OSError:
            pass
        with os.fdopen(fd, "wb") as f:
            info = _stream_save_to_fileobj(
                f,
                tensors=tensors,
                metadata=metadata,
                passphrase=passphrase,
                mac_key=mac_key,
                snapshot_epoch=snapshot_epoch,
                compat_v10=compat_v10,
                cached_scrypt_key=cached_scrypt_key,
                cached_scrypt_salt=cached_scrypt_salt,
                cached_scrypt_params=cached_scrypt_params,
                keep_scrypt_key=return_info,
            )
            f.flush()
            os.fsync(f.fileno())
            if info is not None:
                st_tmp = os.fstat(f.fileno())
                info["file_inode"] = None if sys.platform == "win32" else (int(st_tmp.st_dev), int(st_tmp.st_ino))
        if before_replace is not None:
            before_replace()
        os.replace(tmp_name, p)
        _fsync_dir(p.parent)
    except Exception:
        if info is not None and info.get("scrypt_key") is not None:
            zero_bytearray(info["scrypt_key"])
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return info if return_info else None


def _stream_decrypt_gcm_to_buffer(
    f: Any,
    ct_offset: int,
    base_ct_len: int,
    *,
    key: bytes | bytearray,
    nonce: bytes,
    aad: bytes,
) -> tuple[bytearray, bytes]:
    """Stream-decrypt AES-256-GCM payload in 4 MiB chunks and verify 16B tag BEFORE returning plaintext."""
    Cipher, algorithms, modes = _get_aes_gcm_cipher()
    ct_only_len = base_ct_len - 16
    f.seek(ct_offset + ct_only_len)
    tag = f.read(16)
    if len(tag) != 16:
        raise SRMSecurityError("Truncated AES-256-GCM authentication tag in encrypted .srm file.")
    f.seek(ct_offset)
    decryptor = Cipher(algorithms.AES(bytes(key)), modes.GCM(nonce, tag)).decryptor()
    decryptor.authenticate_additional_data(aad)

    plain = bytearray(ct_only_len)
    mv = memoryview(plain)
    pos = 0
    try:
        while pos < ct_only_len:
            want = min(_STREAM_CHUNK_BYTES, ct_only_len - pos)
            chunk = f.read(want)
            if not chunk:
                raise SRMSecurityError("Unexpected EOF while decrypting encrypted .srm file.")
            dec = decryptor.update(chunk)
            dlen = len(dec)
            mv[pos : pos + dlen] = dec
            pos += dlen
        fin = decryptor.finalize()
        if fin:
            mv[pos : pos + len(fin)] = fin
            pos += len(fin)
    except SRMSecurityError:
        raise
    except Exception as exc:
        raise SRMSecurityError("Decryption failed: wrong passphrase or tampered .srm file.") from exc
    if pos != ct_only_len:
        raise SRMSecurityError("Decrypted payload length mismatch.")
    return plain, tag


def load_srm_v2(
    path: str | pathlib.Path,
    passphrase: str | bytes | None = None,
    allow_unsafe_legacy_pickle: bool = False,
    metadata_only: bool = False,
    return_envelope: bool = False,
    recover_torn_tail: bool = False,
) -> tuple[Any, ...]:
    """Load a `.srm` base checkpoint safely (supports pure safetensors, `SRM2ENC\\x00`, and `SRM2ENC\\x01`).

    Returns `(format_tag, tensors_np, metadata_dict)` (or 4-tuple adding `envelope` when `return_envelope=True`).
    When `return_envelope=True` on an encrypted file, `envelope["scrypt_key"]` is a mutable `bytearray(32)`
    owned by the caller (zero it via `zero_bytearray()` when no longer needed).
    """
    p = pathlib.Path(path)
    if not p.is_file():
        raise SRMSecurityError(f"{p} is not a regular file.")
    with p.open("rb") as f:
        st = os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode):
            raise SRMSecurityError(f"{p} is not a regular file.")
        file_size = int(st.st_size)
        file_inode = None if sys.platform == "win32" else (int(st.st_dev), int(st.st_ino))
        prefix = f.read(64)

        # 1. Encrypted `.srm` v2 (`SRM2ENC\x01` 64-byte header OR legacy v1.0.0 `SRM2ENC\x00` 48-byte header)
        if prefix.startswith(_ENC_MAGIC_V1) or prefix.startswith(_ENC_MAGIC_V0):
            if passphrase is None:
                raise SRMSecurityError(
                    f"{p.name} is an AES-256-GCM encrypted .srm v2 file. Pass `passphrase=...` to load()."
                )
            is_v1 = prefix.startswith(_ENC_MAGIC_V1)
            # Validate scrypt DoS bounds immediately from bytes [0:48] BEFORE checking anything else!
            if len(prefix) >= _ENC_HDR_LEN_V0:
                _, salt_pre, nonce_pre, scrypt_n, scrypt_r, scrypt_p = struct.unpack(
                    _ENC_HDR_FMT_V0, prefix[:_ENC_HDR_LEN_V0]
                )
                _validate_scrypt_params(scrypt_n, scrypt_r, scrypt_p)
            else:
                raise SRMSecurityError(f"Corrupted or truncated encrypted .srm file: {p}")

            if is_v1:
                if file_size < _ENC_HDR_LEN_V1 + 16 or len(prefix) < _ENC_HDR_LEN_V1:
                    raise SRMSecurityError(f"Corrupted or truncated SRM2ENC v1 .srm file: {p}")
                hdr = prefix[:_ENC_HDR_LEN_V1]
                _, salt, nonce, scrypt_n, scrypt_r, scrypt_p, base_ct_len, snapshot_epoch = struct.unpack(
                    _ENC_HDR_FMT_V1, hdr
                )
                if base_ct_len < 16 or (_ENC_HDR_LEN_V1 + base_ct_len) > file_size:
                    raise SRMSecurityError(f"Corrupted or truncated SRM2ENC v1 base payload in {p.name}.")
                base_end = _ENC_HDR_LEN_V1 + base_ct_len
                if file_size > base_end:
                    f.seek(base_end)
                    tail_magic = f.read(4)
                    if (not recover_torn_tail) and tail_magic != WAL_MAGIC:
                        raise SRMSecurityError(
                            f"{p.name} has trailing bytes after SRM2ENC base without valid SRMW WAL magic."
                        )
                    if recover_torn_tail and tail_magic != WAL_MAGIC[: len(tail_magic)]:
                        raise SRMSecurityError(
                            f"{p.name} has corrupted non-SRMW trailing bytes after SRM2ENC base."
                        )
                ct_offset = _ENC_HDR_LEN_V1
                enc_ver = 1
            else:
                if file_size < _ENC_HDR_LEN_V0 + 16:
                    raise SRMSecurityError(f"Corrupted or truncated encrypted .srm file: {p}")
                hdr = prefix[:_ENC_HDR_LEN_V0]
                salt, nonce = salt_pre, nonce_pre
                base_ct_len = file_size - _ENC_HDR_LEN_V0
                base_end = file_size
                snapshot_epoch = 1
                ct_offset = _ENC_HDR_LEN_V0
                enc_ver = 0

            key_ba = bytearray(_derive_aead_key(passphrase, salt, n=scrypt_n, r=scrypt_r, p=scrypt_p))
            try:
                st_buf, base_tag = _stream_decrypt_gcm_to_buffer(
                    f,
                    ct_offset,
                    base_ct_len,
                    key=key_ba,
                    nonce=nonce,
                    aad=hdr,
                )
                st_mv = memoryview(st_buf)
                if not _is_safetensors_header(bytes(st_mv[:64]), total_size=len(st_buf)):
                    raise SRMSecurityError("Decrypted payload is not a valid safetensors archive.")
                hdr_len = struct.unpack("<Q", st_mv[:8])[0]
                hdr_bytes = bytes(st_mv[8 : 8 + hdr_len])
                hdr_json, _ = _parse_st_header_and_len(hdr_bytes, len(st_buf), require_exact_size=True)
                st_meta = hdr_json.get("__metadata__", {})
                if "srm_meta_json" not in st_meta:
                    raise SRMSecurityError("Encrypted safetensors archive is missing srm_meta_json.")
                meta_json = st_meta["srm_meta_json"]
                try:
                    meta = json.loads(meta_json)
                except Exception as exc:
                    raise SRMSecurityError(f"Corrupted srm_meta_json inside encrypted .srm: {exc}") from exc
                if not isinstance(meta, dict):
                    raise SRMSecurityError("Invalid srm_meta_json root inside encrypted .srm (expected dict).")
                if is_v1 and isinstance(meta, dict) and "snapshot_epoch" in meta:
                    meta_ep = meta["snapshot_epoch"]
                    if isinstance(meta_ep, bool) or not isinstance(meta_ep, int) or int(meta_ep) != int(snapshot_epoch):
                        raise SRMSecurityError("SRM2ENC v1 header snapshot_epoch disagrees with inner metadata.")
                elif not is_v1 and isinstance(meta, dict) and "snapshot_epoch" in meta:
                    raw_ep0 = meta["snapshot_epoch"]
                    if isinstance(raw_ep0, bool) or not isinstance(raw_ep0, int) or raw_ep0 < 0:
                        raise SRMSecurityError("Invalid snapshot_epoch in SRM2ENC v0 metadata.")
                    snapshot_epoch = int(raw_ep0)
                tensors = {} if metadata_only else _load_st_tensors_from_buffer(st_mv, hdr_json, 8 + hdr_len)
            except Exception:
                zero_bytearray(key_ba)
                raise

            base_h0 = compute_wal_h0(salt, int(snapshot_epoch), base_ct_len, base_tag)
            if not return_envelope:
                zero_bytearray(key_ba)
                return ("v2", tensors, meta)
            env = {
                "srm2enc": True,
                "srm2enc_version": enc_ver,
                "srm_mac": st_meta.get("srm_mac"),
                "srm_meta_json": meta_json,
                "base_end": base_end,
                "file_size": file_size,
                "snapshot_epoch": int(snapshot_epoch),
                "file_anchor_salt": salt,
                "base_h0": base_h0,
                "scrypt_key": key_ba,
                "scrypt_salt": salt,
                "scrypt_params": (scrypt_n, scrypt_r, scrypt_p),
                "has_wal_bytes": file_size > base_end,
                "file_inode": file_inode,
            }
            return ("v2", tensors, meta, env)

        # Reject silent Tier-3 downgrade if caller expected an SRM2ENC passphrase-encrypted file!
        if passphrase is not None:
            raise SRMSecurityError(
                f"{p.name} is not an SRM2ENC encrypted archive, but a passphrase was supplied. "
                "Refusing unencrypted downgrade."
            )

        # 2. Unencrypted / Tier-2 `.srm` v2 (pure safetensors + optional self-delimited `SRMW` WAL tail)
        if _is_safetensors_header(prefix, total_size=file_size):
            hdr_len = struct.unpack("<Q", prefix[:8])[0]
            f.seek(8)
            hdr_bytes = f.read(hdr_len)
            if len(hdr_bytes) != hdr_len:
                raise SRMSecurityError(f"Truncated safetensors header in {p.name}.")
            hdr_json, base_st_len = _parse_st_header_and_len(hdr_bytes, file_size, require_exact_size=False)

            if file_size > base_st_len:
                f.seek(base_st_len)
                tail_magic = f.read(4)
                if (not recover_torn_tail) and tail_magic != WAL_MAGIC:
                    raise SRMSecurityError(
                        f"{p.name} has trailing bytes after safetensors archive without valid SRMW WAL magic."
                    )
                if recover_torn_tail and tail_magic != WAL_MAGIC[: len(tail_magic)]:
                    raise SRMSecurityError(
                        f"{p.name} has corrupted non-SRMW trailing bytes after safetensors archive."
                    )

            st_meta = hdr_json.get("__metadata__") or {}
            if "srm_meta_json" not in st_meta:
                raise SRMSecurityError(f"{p.name} is a safetensors file without Simeron Recall metadata.")
            meta_json = st_meta["srm_meta_json"]
            try:
                meta = json.loads(meta_json)
            except Exception as exc:
                raise SRMSecurityError(f"Failed to parse srm_meta_json: {exc}") from exc
            if not isinstance(meta, dict):
                raise SRMSecurityError("Invalid srm_meta_json root (expected dict).")

            if metadata_only:
                tensors = {}
            elif file_size == base_st_len:
                try:
                    with safe_open(str(p), framework="numpy", device="cpu") as sf:
                        tensors = {k: sf.get_tensor(k) for k in sf.keys()}
                except Exception as exc:
                    raise SRMSecurityError(f"Failed to parse .srm v2 safetensors archive: {exc}") from exc
            else:
                tensors = _load_st_tensors_from_file_slice(f, hdr_json, 8 + hdr_len)

            has_t2_mac = bool(meta.get("keyed")) and (_try_parse_mac_digest32(st_meta.get("srm_mac")) is not None)
            base_digest_override: bytes | None = None
            if return_envelope and not has_t2_mac:
                base_digest_override = _hash_file_range_blake2b(f, base_st_len)

            anchor_salt, snapshot_epoch, base_h0 = _resolve_t12_anchor_and_h0(
                meta,
                meta_json,
                st_meta.get("srm_mac"),
                hdr_bytes,
                base_st_len,
                base_digest_override=base_digest_override,
            )
            env = {
                "srm2enc": False,
                "srm2enc_version": None,
                "srm_mac": st_meta.get("srm_mac"),
                "srm_meta_json": meta_json,
                "base_end": base_st_len,
                "file_size": file_size,
                "snapshot_epoch": snapshot_epoch,
                "file_anchor_salt": anchor_salt,
                "base_h0": base_h0,
                "scrypt_key": None,
                "scrypt_salt": None,
                "scrypt_params": None,
                "has_wal_bytes": file_size > base_st_len,
                "file_inode": file_inode,
            }
            return ("v2", tensors, meta, env) if return_envelope else ("v2", tensors, meta)

    # 3. Legacy v1 pickle file -> FAIL CLOSED by default!
    if not allow_unsafe_legacy_pickle:
        raise SRMSecurityError(
            f"{p.name} is a legacy v1 pickle checkpoint. Pickle deserialization is disabled by default "
            "to prevent arbitrary code execution (RCE). Only if you generated this file yourself, "
            "migrate it via `RecallMemory.load(..., allow_unsafe_legacy_pickle=True)` and re-save in v2 safetensors format."
        )

    import torch

    legacy_sd = torch.load(p, map_location="cpu", weights_only=False)
    env = {
        "srm2enc": False,
        "srm2enc_version": None,
        "srm_mac": None,
        "srm_meta_json": None,
        "base_end": file_size,
        "file_size": file_size,
        "snapshot_epoch": 0,
        "file_anchor_salt": b"\x00" * 16,
        "base_h0": b"\x00" * 32,
        "scrypt_key": None,
        "scrypt_salt": None,
        "scrypt_params": None,
        "has_wal_bytes": False,
        "file_inode": file_inode,
    }
    return ("v1_legacy", {}, legacy_sd, env) if return_envelope else ("v1_legacy", {}, legacy_sd)


# ---------------------------------------------------------------------------
# Zero-Pickle Binary WAL Operation Codec & Hash-Chained AEAD Frame Engine
# ---------------------------------------------------------------------------
def _pack_meta_row(row: dict[str, int] | None) -> bytes:
    if not row:
        return struct.pack("<H", 0)
    if len(row) > 256:
        raise ValueError(f"Metadata row exceeds 256 columns: {len(row)}")
    parts = [struct.pack("<H", len(row))]
    for k, v in sorted(row.items()):
        kb = k.encode("utf-8")
        if len(kb) > 65535:
            raise ValueError(f"Metadata column name too long: {len(kb)}")
        parts.append(struct.pack("<H", len(kb)))
        parts.append(kb)
        parts.append(struct.pack("<q", int(v)))
    return b"".join(parts)


def _unpack_meta_row(raw: bytes, pos: int) -> tuple[dict[str, int], int]:
    total = len(raw)
    if pos + 2 > total:
        raise SRMSecurityError("Truncated WAL metadata column count.")
    (n_cols,) = struct.unpack_from("<H", raw, pos)
    pos += 2
    if n_cols > 256:
        raise SRMSecurityError(f"Excessive WAL metadata column count: {n_cols}")
    out: dict[str, int] = {}
    for _ in range(n_cols):
        if pos + 2 > total:
            raise SRMSecurityError("Truncated WAL metadata column name length.")
        (klen,) = struct.unpack_from("<H", raw, pos)
        pos += 2
        if klen == 0 or pos + klen + 8 > total:
            raise SRMSecurityError("Corrupted WAL metadata column entry.")
        try:
            k = raw[pos : pos + klen].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise SRMSecurityError(f"Invalid UTF-8 in WAL metadata column name: {exc}") from exc
        pos += klen
        (val,) = struct.unpack_from("<q", raw, pos)
        pos += 8
        out[k] = int(val)
    return out, pos


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<I", len(b)) + b


def _unpack_str(raw: bytes, pos: int) -> tuple[str, int]:
    total = len(raw)
    if pos + 4 > total:
        raise SRMSecurityError("Truncated WAL string length.")
    (slen,) = struct.unpack_from("<I", raw, pos)
    pos += 4
    if pos + slen > total:
        raise SRMSecurityError("Truncated WAL string payload.")
    try:
        s = raw[pos : pos + slen].decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SRMSecurityError(f"Invalid UTF-8 in WAL string payload: {exc}") from exc
    return s, pos + slen


def encode_wal_ops(ops: list[dict[str, Any]]) -> bytes:
    """Serialize WAL operations into a strict zero-pickle length-prefixed binary payload."""
    if len(ops) > _MAX_WAL_OPS_PER_FRAME:
        raise ValueError(f"Too many WAL ops in a single frame: {len(ops)}")
    parts: list[bytes] = [struct.pack("<4sI", _WAL_OP_PAYLOAD_MAGIC, len(ops))]
    for op in ops:
        op_code = int(op["op"])
        parts.append(struct.pack("<B", op_code))
        if op_code == WAL_OP_ADD:
            start_rid = int(op["start_rid"])
            vals_txt: list[str] = op["vals_txt"]
            keys_txt: list[str] | None = op.get("keys_txt")
            meta_rows: list[dict[str, int]] | None = op.get("meta_rows")
            count = len(vals_txt)
            mode_b = 1 if op.get("mode") == "facts" else 0
            add_flags = 0
            has_distinct = keys_txt is not None and keys_txt != vals_txt
            if has_distinct:
                add_flags |= 0x01
            has_meta = meta_rows is not None and any(bool(r) for r in meta_rows)
            if has_meta:
                add_flags |= 0x02
            abtt = op.get("abtt_init")
            if abtt is not None:
                add_flags |= 0x04
            conf = op.get("conformal")
            if conf is not None:
                add_flags |= 0x08
            vec_codec = int(op.get("vec_codec", WAL_VEC_NONE))
            vec_payload: bytes = bytes(op.get("vec_payload") or b"")
            parts.append(struct.pack("<QIBBB", start_rid, count, mode_b, add_flags, vec_codec))
            if abtt is not None:
                mu_arr = np.ascontiguousarray(abtt["mu"], dtype="<f4").reshape(-1)
                pcs_arr = np.ascontiguousarray(abtt["pcs"], dtype="<f4")
                if pcs_arr.ndim != 2 or pcs_arr.shape[1] != mu_arr.shape[0]:
                    raise ValueError("Invalid abtt_init pcs shape.")
                parts.append(struct.pack("<II", int(mu_arr.shape[0]), int(pcs_arr.shape[0])))
                parts.append(mu_arr.tobytes())
                if pcs_arr.nbytes > 0:
                    parts.append(pcs_arr.tobytes())
            if conf is not None:
                parts.append(
                    struct.pack("<fff", float(conf["tau_hi"]), float(conf["tau_lo"]), float(conf["delta_gap"]))
                )
            parts.append(struct.pack("<I", len(vec_payload)))
            if vec_payload:
                parts.append(vec_payload)
            for s in vals_txt:
                parts.append(_pack_str(s))
            if has_distinct and keys_txt is not None:
                for s in keys_txt:
                    parts.append(_pack_str(s))
            if has_meta and meta_rows is not None:
                for row in meta_rows:
                    parts.append(_pack_meta_row(row))
        elif op_code == WAL_OP_UPDATE:
            rid = int(op["rid"])
            has_routing = bool(op.get("has_routing", True))
            val_text = str(op["val_text"])
            key_text = op.get("key_text")
            has_key_text = key_text is not None and str(key_text) != val_text
            meta_row = op.get("meta_row")
            has_meta = bool(meta_row)
            upd_flags = (0x01 if has_routing else 0) | (0x02 if has_key_text else 0) | (0x04 if has_meta else 0)
            parts.append(struct.pack("<QB", rid, upd_flags))
            parts.append(_pack_str(val_text))
            if has_key_text:
                parts.append(_pack_str(str(key_text)))
            if has_routing:
                vec_codec = int(op.get("vec_codec", WAL_VEC_NONE))
                vec_payload = bytes(op.get("vec_payload") or b"")
                parts.append(struct.pack("<BI", vec_codec, len(vec_payload)))
                if vec_payload:
                    parts.append(vec_payload)
            if has_meta:
                parts.append(_pack_meta_row(meta_row))
        elif op_code == WAL_OP_DELETE:
            parts.append(struct.pack("<Q", int(op["rid"])))
        else:
            raise ValueError(f"Unsupported WAL op code: {op_code}")
    return b"".join(parts)


def decode_wal_ops(raw: bytes) -> list[dict[str, Any]]:
    """Strictly parse a decrypted WAL operation payload with full bounds validation."""
    total = len(raw)
    if total < 8:
        raise SRMSecurityError("Truncated WAL op payload header.")
    magic, n_ops = struct.unpack_from("<4sI", raw, 0)
    if magic != _WAL_OP_PAYLOAD_MAGIC:
        raise SRMSecurityError(f"Invalid WAL op payload magic: {magic!r}")
    if n_ops > _MAX_WAL_OPS_PER_FRAME:
        raise SRMSecurityError(f"Excessive WAL op count: {n_ops}")
    pos = 8
    ops: list[dict[str, Any]] = []
    for _ in range(n_ops):
        if pos + 1 > total:
            raise SRMSecurityError("Truncated WAL op code.")
        op_code = raw[pos]
        pos += 1
        if op_code == WAL_OP_ADD:
            if pos + 15 > total:
                raise SRMSecurityError("Truncated WAL OP_ADD header.")
            start_rid, count, mode_b, add_flags, vec_codec = struct.unpack_from("<QIBBB", raw, pos)
            pos += 15
            if mode_b not in (0, 1) or (add_flags & ~0x0F) != 0 or vec_codec > 4:
                raise SRMSecurityError("Invalid WAL OP_ADD flags or codec.")
            if count > _MAX_WAL_OPS_PER_FRAME:
                raise SRMSecurityError(f"Excessive WAL OP_ADD count: {count}")
            abtt_init: dict[str, np.ndarray] | None = None
            if add_flags & 0x04:
                if pos + 8 > total:
                    raise SRMSecurityError("Truncated WAL abtt_init header.")
                d_key, k_pcs = struct.unpack_from("<II", raw, pos)
                pos += 8
                if d_key < 8 or d_key > 4096 or k_pcs > 64:
                    raise SRMSecurityError(f"Invalid WAL abtt_init dims ({d_key}, {k_pcs}).")
                mu_nb = d_key * 4
                pcs_nb = k_pcs * d_key * 4
                if pos + mu_nb + pcs_nb > total:
                    raise SRMSecurityError("Truncated WAL abtt_init arrays.")
                mu_np = np.frombuffer(raw, dtype="<f4", count=d_key, offset=pos).copy()
                pos += mu_nb
                pcs_np = (
                    np.frombuffer(raw, dtype="<f4", count=k_pcs * d_key, offset=pos).reshape(k_pcs, d_key).copy()
                    if k_pcs > 0
                    else np.zeros((0, d_key), dtype=np.float32)
                )
                pos += pcs_nb
                if not np.isfinite(mu_np).all() or not np.isfinite(pcs_np).all():
                    raise SRMSecurityError("Non-finite values in WAL abtt_init.")
                abtt_init = {"mu": mu_np, "pcs": pcs_np}
            conformal: dict[str, float] | None = None
            if add_flags & 0x08:
                if pos + 12 > total:
                    raise SRMSecurityError("Truncated WAL conformal header.")
                tau_hi, tau_lo, delta_gap = struct.unpack_from("<fff", raw, pos)
                pos += 12
                if not all(math.isfinite(x) for x in (tau_hi, tau_lo, delta_gap)):
                    raise SRMSecurityError("Non-finite WAL conformal thresholds.")
                conformal = {"tau_hi": float(tau_hi), "tau_lo": float(tau_lo), "delta_gap": float(delta_gap)}
            if pos + 4 > total:
                raise SRMSecurityError("Truncated WAL OP_ADD vector length.")
            (vec_len,) = struct.unpack_from("<I", raw, pos)
            pos += 4
            if pos + vec_len > total:
                raise SRMSecurityError("Truncated WAL OP_ADD vector payload.")
            vec_payload = raw[pos : pos + vec_len]
            pos += vec_len
            vals_txt: list[str] = []
            for _ in range(count):
                s, pos = _unpack_str(raw, pos)
                vals_txt.append(s)
            keys_txt: list[str] | None = None
            if add_flags & 0x01:
                keys_txt = []
                for _ in range(count):
                    s, pos = _unpack_str(raw, pos)
                    keys_txt.append(s)
            meta_rows: list[dict[str, int]] | None = None
            if add_flags & 0x02:
                meta_rows = []
                for _ in range(count):
                    mr, pos = _unpack_meta_row(raw, pos)
                    meta_rows.append(mr)
            ops.append(
                {
                    "op": WAL_OP_ADD,
                    "start_rid": int(start_rid),
                    "count": int(count),
                    "mode": "facts" if mode_b == 1 else "documents",
                    "vec_codec": int(vec_codec),
                    "vec_payload": vec_payload,
                    "vals_txt": vals_txt,
                    "keys_txt": keys_txt,
                    "meta_rows": meta_rows,
                    "abtt_init": abtt_init,
                    "conformal": conformal,
                }
            )
        elif op_code == WAL_OP_UPDATE:
            if pos + 9 > total:
                raise SRMSecurityError("Truncated WAL OP_UPDATE header.")
            rid, upd_flags = struct.unpack_from("<QB", raw, pos)
            pos += 9
            if upd_flags & ~0x07:
                raise SRMSecurityError("Invalid WAL OP_UPDATE flags.")
            val_text, pos = _unpack_str(raw, pos)
            key_text = val_text
            if upd_flags & 0x02:
                key_text, pos = _unpack_str(raw, pos)
            vec_codec = WAL_VEC_NONE
            vec_payload = b""
            has_routing = bool(upd_flags & 0x01)
            if has_routing:
                if pos + 5 > total:
                    raise SRMSecurityError("Truncated WAL OP_UPDATE vector header.")
                vec_codec, vec_len = struct.unpack_from("<BI", raw, pos)
                pos += 5
                if vec_codec > 4 or pos + vec_len > total:
                    raise SRMSecurityError("Corrupted WAL OP_UPDATE vector payload.")
                vec_payload = raw[pos : pos + vec_len]
                pos += vec_len
            meta_row: dict[str, int] | None = None
            if upd_flags & 0x04:
                meta_row, pos = _unpack_meta_row(raw, pos)
            ops.append(
                {
                    "op": WAL_OP_UPDATE,
                    "rid": int(rid),
                    "has_routing": has_routing,
                    "val_text": val_text,
                    "key_text": key_text,
                    "vec_codec": int(vec_codec),
                    "vec_payload": vec_payload,
                    "meta_row": meta_row,
                }
            )
        elif op_code == WAL_OP_DELETE:
            if pos + 8 > total:
                raise SRMSecurityError("Truncated WAL OP_DELETE payload.")
            (rid,) = struct.unpack_from("<Q", raw, pos)
            pos += 8
            ops.append({"op": WAL_OP_DELETE, "rid": int(rid)})
        else:
            raise SRMSecurityError(f"Unknown WAL op code: {op_code}")

    if pos != total:
        raise SRMSecurityError("Trailing garbage bytes inside WAL op payload.")
    return ops


_MAX_WAL_ZSTD_WINDOW_BYTES = MAX_ZSTD_WINDOW_BYTES


def _decompress_wal_zstd_bounded(data: bytes, max_bytes: int = _MAX_WAL_DECOMP_BYTES) -> bytes:
    if not _HAS_ZSTD:
        raise ImportError("Reading zstd-compressed WAL frames requires `zstandard>=0.22.0`.")
    cap = min(int(max_bytes), _MAX_WAL_DECOMP_BYTES)
    if cap < 0:
        raise SRMSecurityError(f"Cumulative WAL decompressed size exceeds {_MAX_WAL_TOTAL_DECOMPRESSED} byte limit.")
    if len(data) == 0:
        raise SRMSecurityError("Empty zstd payload in WAL frame.")
    validate_zstd_frames(
        data,
        cap,
        "WAL frame",
        max_frames=256,
        max_window_bytes=_MAX_WAL_ZSTD_WINDOW_BYTES,
        exact_size=False,
    )

    dctx = _zstd.ZstdDecompressor(max_window_size=_MAX_WAL_ZSTD_WINDOW_BYTES)
    chunks: list[bytes] = []
    total = 0
    limit = cap + 1
    try:
        with dctx.stream_reader(io.BytesIO(data), read_across_frames=True) as reader:
            while total < limit:
                ch = reader.read(min(131072, limit - total))
                if not ch:
                    break
                chunks.append(ch)
                total += len(ch)
    except Exception as exc:
        raise SRMSecurityError(f"Failed to decompress WAL frame: {exc}") from exc
    if total > cap:
        raise SRMSecurityError(f"WAL frame decompressed size exceeds {cap} byte limit.")
    return b"".join(chunks)


def build_wal_frame(
    *,
    ops: list[dict[str, Any]],
    frame_seq: int,
    file_anchor_salt: bytes,
    snapshot_epoch: int,
    prev_hash: bytes,
    wal_enc_key: bytes | None,
    inner_t2_mac_key: bytes | None,
    base_security_flags: int,
) -> tuple[bytes, bytes]:
    """Encode, compress, encrypt (per-frame AES-256-GCM subkey + 112B AAD), and hash-chain one `SRMW` frame."""
    if frame_seq < 1:
        raise ValueError(f"WAL frame_seq must be >= 1, got {frame_seq}")
    plain = encode_wal_ops(ops)
    zstd_flag = 0
    body_plain = plain
    if _HAS_ZSTD and len(plain) >= 128:
        comp = _zstd.ZstdCompressor(level=3).compress(plain)
        if len(comp) < len(plain):
            body_plain = comp
            zstd_flag = WAL_FLAG_ZSTD

    flags = int(base_security_flags) | zstd_flag
    body_len = len(body_plain)
    if body_len > _MAX_WAL_FRAME_BYTES:
        raise ValueError(f"WAL frame size {body_len} exceeds {_MAX_WAL_FRAME_BYTES} byte cap; compact instead.")

    frame_salt = os.urandom(16)
    nonce = os.urandom(12)
    frame_hdr = struct.pack(
        WAL_HDR_FMT,
        WAL_MAGIC,
        WAL_VERSION,
        flags,
        0,
        int(frame_seq),
        frame_salt,
        nonce,
        body_len,
    )
    aad = build_wal_aad(file_anchor_salt, snapshot_epoch, prev_hash, frame_hdr)

    if flags & WAL_FLAG_ENCRYPTED:
        if wal_enc_key is None:
            raise SRMSecurityError("Missing wal_enc_key for encrypted WAL frame.")
        AESGCM = _get_aesgcm()
        k_frame = derive_wal_frame_key(wal_enc_key, frame_salt, frame_seq)
        ct_tag = AESGCM(k_frame).encrypt(nonce, body_plain, associated_data=aad)
        ct = ct_tag[:-16]
        tag = ct_tag[-16:]
    else:
        ct = body_plain
        tag = hashlib.blake2b(aad + ct, digest_size=32).digest()

    if flags & WAL_FLAG_INNER_T2_MAC:
        if inner_t2_mac_key is None:
            raise SRMSecurityError("Missing inner_t2_mac_key for combined Tier-2+3 WAL frame.")
        inner_mac = hashlib.blake2b(
            b"srm-wal-t2mac:v1" + aad + ct + tag,
            key=inner_t2_mac_key,
            digest_size=32,
        ).digest()
    else:
        inner_mac = b""

    next_hash = compute_wal_next_hash(prev_hash, frame_hdr, tag, inner_mac)
    return frame_hdr + ct + tag + inner_mac, next_hash


def read_wal_frames(
    path: str | pathlib.Path,
    *,
    start_offset: int,
    file_size: int,
    file_anchor_salt: bytes,
    snapshot_epoch: int,
    base_h0: bytes,
    wal_enc_key: bytes | None,
    inner_t2_mac_key: bytes | None,
    expected_security_flags: int,
    recover_torn_tail: bool = False,
    expected_tip_hash: str | None = None,
    headers_only: bool = False,
) -> WALReadResult:
    """Authenticate, verify hash-chain continuity, and decode all `SRMW` WAL frames from `[start_offset, file_size)`."""
    pos = int(start_offset)
    cur_hash = bytes(base_h0)
    expected_seq = 1
    frame_count = 0
    torn_tail_bytes = 0
    all_ops: list[dict[str, Any]] = []
    op_count = 0
    uncompacted_deletes = 0
    total_decompressed = 0
    AESGCM = _get_aesgcm() if (not headers_only and (expected_security_flags & WAL_FLAG_ENCRYPTED)) else None

    if pos < file_size:
        with pathlib.Path(path).open("rb") as f:
            f.seek(pos)
            while pos < file_size:
                if frame_count >= _MAX_WAL_FRAMES_PER_FILE:
                    raise SRMSecurityError("WAL frame count exceeds safety cap.")
                rem = file_size - pos
                if rem < WAL_HDR_LEN:
                    tail = f.read(rem)
                    if not recover_torn_tail:
                        raise SRMSecurityError(
                            f"Truncated or trailing WAL bytes ({rem} B) at offset {pos}."
                        )
                    prefix_n = min(rem, len(WAL_MAGIC))
                    if tail[:prefix_n] != WAL_MAGIC[:prefix_n]:
                        raise SRMSecurityError("Corrupted non-SRMW trailing bytes in WAL tail.")
                    if rem >= 5 and tail[4] != WAL_VERSION:
                        raise SRMSecurityError(
                            f"Invalid WAL frame version ({tail[4]}) in truncated tail at offset {pos}."
                        )
                    if rem >= 6:
                        t_flags = tail[5]
                        if t_flags & ~_WAL_ALL_KNOWN_FLAGS:
                            raise SRMSecurityError(
                                f"Unknown WAL frame flags ({t_flags:#x}) in truncated tail at offset {pos}."
                            )
                        if (t_flags & _WAL_SECURITY_FLAG_MASK) != expected_security_flags:
                            raise SRMSecurityError(
                                f"Refusing downgraded or mismatched WAL frame security tier in truncated tail "
                                f"({t_flags & _WAL_SECURITY_FLAG_MASK:#x} != {expected_security_flags:#x})."
                            )
                    if rem >= 8 and struct.unpack_from("<H", tail, 6)[0] != 0:
                        raise SRMSecurityError(
                            f"Invalid WAL reserved bytes in truncated tail at offset {pos}."
                        )
                    if rem >= 16:
                        t_seq = struct.unpack_from("<Q", tail, 8)[0]
                        if t_seq != expected_seq:
                            raise SRMSecurityError(
                                f"WAL frame sequence mismatch in truncated tail at offset {pos}: "
                                f"expected {expected_seq}, got {t_seq}."
                            )
                    torn_tail_bytes = rem
                    break

                frame_hdr = f.read(WAL_HDR_LEN)
                magic, ver, flags, reserved, frame_seq, frame_salt, nonce, body_len = struct.unpack(
                    WAL_HDR_FMT, frame_hdr
                )
                if magic != WAL_MAGIC:
                    raise SRMSecurityError(f"Invalid WAL frame magic {magic!r} at offset {pos}.")
                if ver != WAL_VERSION or reserved != 0:
                    raise SRMSecurityError(f"Invalid WAL frame version/reserved ({ver}, {reserved}) at offset {pos}.")
                if flags & ~_WAL_ALL_KNOWN_FLAGS:
                    raise SRMSecurityError(f"Unknown WAL frame flags ({flags:#x}) at offset {pos}.")
                if body_len > _MAX_WAL_FRAME_BYTES:
                    raise SRMSecurityError(
                        f"WAL frame body_len={body_len} exceeds safety limit {_MAX_WAL_FRAME_BYTES}."
                    )
                if frame_seq != expected_seq:
                    raise SRMSecurityError(
                        f"WAL frame sequence mismatch at offset {pos}: expected {expected_seq}, got {frame_seq}."
                    )
                sec_flags = flags & _WAL_SECURITY_FLAG_MASK
                if sec_flags != expected_security_flags:
                    raise SRMSecurityError(
                        f"Refusing downgraded or mismatched WAL frame security tier ({sec_flags:#x} != {expected_security_flags:#x})."
                    )

                is_enc = bool(flags & WAL_FLAG_ENCRYPTED)
                has_inner = bool(flags & WAL_FLAG_INNER_T2_MAC)
                tag_len = 16 if is_enc else 32
                inner_len = 32 if has_inner else 0
                frame_total = WAL_HDR_LEN + body_len + tag_len + inner_len

                if pos + frame_total > file_size:
                    if recover_torn_tail:
                        torn_tail_bytes = file_size - pos
                        break
                    raise SRMSecurityError(
                        f"Truncated WAL frame #{expected_seq} at offset {pos} (need {frame_total} B, have {rem} B)."
                    )

                body = f.read(body_len)
                tag = f.read(tag_len)
                inner_mac = f.read(inner_len) if inner_len else b""
                if len(body) != body_len or len(tag) != tag_len or len(inner_mac) != inner_len:
                    raise SRMSecurityError(f"Unexpected short read on WAL frame #{frame_seq}.")

                aad = build_wal_aad(file_anchor_salt, snapshot_epoch, cur_hash, frame_hdr)

                if not headers_only:
                    # Verify Tier-2 inner MAC BEFORE outer decryption on combined Tier-2+3 archives!
                    if has_inner:
                        if inner_t2_mac_key is None:
                            raise SRMSecurityError(
                                "WAL frame requires secret_key inner MAC verification, but inner_t2_mac_key is missing."
                            )
                        exp_inner = hashlib.blake2b(
                            b"srm-wal-t2mac:v1" + aad + body + tag,
                            key=inner_t2_mac_key,
                            digest_size=32,
                        ).digest()
                        if not hmac.compare_digest(exp_inner, inner_mac):
                            raise SRMSecurityError(
                                f"WAL Tier-2 inner MAC verification failed on frame #{frame_seq}: forged frame or wrong secret_key."
                            )

                    if is_enc:
                        if wal_enc_key is None or AESGCM is None:
                            raise SRMSecurityError("Missing WAL encryption key for encrypted WAL frame.")
                        k_frame = derive_wal_frame_key(wal_enc_key, frame_salt, frame_seq)
                        try:
                            plain_raw = AESGCM(k_frame).decrypt(nonce, body + tag, associated_data=aad)
                        except Exception as exc:
                            raise SRMSecurityError(
                                f"WAL AEAD decryption failed on frame #{frame_seq}: tampered frame, wrong key, or cross-epoch/file splice."
                            ) from exc
                    else:
                        exp_tag = hashlib.blake2b(aad + body, digest_size=32).digest()
                        if not hmac.compare_digest(exp_tag, tag):
                            raise SRMSecurityError(
                                f"WAL integrity checksum mismatch on Tier-1 frame #{frame_seq}."
                            )
                        plain_raw = body

                    rem_decomp_budget = _MAX_WAL_TOTAL_DECOMPRESSED - total_decompressed
                    if flags & WAL_FLAG_ZSTD:
                        plain_ops_bytes = _decompress_wal_zstd_bounded(
                            plain_raw,
                            max_bytes=min(_MAX_WAL_DECOMP_BYTES, rem_decomp_budget),
                        )
                    else:
                        if len(plain_raw) > rem_decomp_budget:
                            raise SRMSecurityError(
                                f"Cumulative WAL decompressed size exceeds {_MAX_WAL_TOTAL_DECOMPRESSED} byte limit."
                            )
                        plain_ops_bytes = plain_raw
                    total_decompressed += len(plain_ops_bytes)
                    if total_decompressed > _MAX_WAL_TOTAL_DECOMPRESSED:
                        raise SRMSecurityError(
                            f"Cumulative WAL decompressed size exceeds {_MAX_WAL_TOTAL_DECOMPRESSED} byte limit."
                        )
                    frame_ops = decode_wal_ops(plain_ops_bytes)
                    all_ops.extend(frame_ops)
                    op_count += len(frame_ops)
                    for op in frame_ops:
                        if op["op"] == WAL_OP_DELETE:
                            uncompacted_deletes += 1

                cur_hash = compute_wal_next_hash(cur_hash, frame_hdr, tag, inner_mac)
                pos += frame_total
                frame_count += 1
                expected_seq += 1

    valid_end = pos
    wal_bytes = valid_end - int(start_offset)

    if expected_tip_hash is not None:
        if (
            not isinstance(expected_tip_hash, str)
            or not expected_tip_hash.isascii()
            or _try_parse_hex32(expected_tip_hash.lower()) is None
        ):
            raise SRMSecurityError("Invalid expected_tip_hash: must be a 64-character hex string.")
        if not hmac.compare_digest(cur_hash.hex(), expected_tip_hash.lower()):
            raise SRMSecurityError(
                "WAL tip hash mismatch: file was truncated or rolled back relative to expected_tip_hash."
            )

    return WALReadResult(
        ops=all_ops,
        frame_count=frame_count,
        wal_bytes=wal_bytes,
        valid_end_offset=valid_end,
        torn_tail_bytes=torn_tail_bytes,
        tip_hash=cur_hash,
        uncompacted_deletes=(0 if frame_count == 0 else (None if headers_only else uncompacted_deletes)),
        op_count=(0 if frame_count == 0 else (None if headers_only else op_count)),
    )
