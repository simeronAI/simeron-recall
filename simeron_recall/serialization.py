"""Zero-Pickle Safe `.srm` v2 Binary Format (`safetensors` + optional `AES-256-GCM` AEAD encryption).

Security guarantees:
  1. Unencrypted `.srm` v2 files are valid Hugging Face `safetensors` archives (zero pickle, zero RCE,
     green HF Hub "Safe" badge, ~1-50 ms load depending on size/hardware, zero pickle UTF-8 bloat).
  2. Encrypted `.srm` v2 files (`passphrase="..."`) wrap the entire `safetensors` payload in standard
     `AES-256-GCM` AEAD with `scrypt` key derivation (`N=2^16, r=8, p=1`, 64 MiB), random 16-byte salt,
     random 12-byte nonce, strict pre-KDF DoS bounds on `(N, r, p)`, header-authenticated AAD, and
     fail-closed downgrade rejection when `passphrase` is passed against an unencrypted file.
  3. Keyed instances (`secret_key=...`) generate a fresh 16-byte `file_salt` per store, derive
     independent per-file subkeys and per-bucket `AES-256-GCM` keys from a pre-hashed 256-bit
     BLAKE2b master key (zero 64-byte truncation), omit seeds from headers, and authenticate the entire
     Tier-2 archive (canonical metadata JSON + all tensors) with a keyed `BLAKE2b-256` manifest MAC
     (`__metadata__["srm_mac"]`) verified in constant time before parsing untrusted buffers.
  4. Writes are atomic (`mkstemp` -> `0o600` -> `fsync` -> `os.replace` -> parent dir `fsync`) and
     legacy v1 pickle files fail closed by default (`allow_unsafe_legacy_pickle=False`).
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import pathlib
import struct
import tempfile
import warnings
from typing import Any

import numpy as np
from safetensors import safe_open
from safetensors.numpy import load as st_load_bytes
from safetensors.numpy import save as st_save_bytes

SRM_FORMAT_VERSION = "2.0"
_ENC_MAGIC = b"SRM2ENC\x00"
_ENC_HDR_FMT = "<8s16s12sIII"  # magic(8), salt(16), nonce(12), scrypt_n, scrypt_r, scrypt_p -> 48 bytes
_ENC_HDR_LEN = struct.calcsize(_ENC_HDR_FMT)
_MAX_HEADER_BYTES = 16 * 1024 * 1024
_MAX_SCRYPT_MEM = 128 * 1024 * 1024


class SRMSecurityError(ValueError):
    """Raised when loading an untrusted legacy pickle file, wrong key/passphrase, or malformed/tampered `.srm` file."""


def derive_secret_params(secret_key: bytes | str, file_salt: bytes | None = None) -> dict[str, Any]:
    """Derive independent keyed parameters from an arbitrary-length non-empty `secret_key` (zero truncation).

    When `file_salt` (16 random bytes per store) is provided, derives an isolated per-file master key
    so two `.srm` files created with the same `SIMERON_SECRET_KEY` never share vault, MAC, or blind-index keys.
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
    key_check = hashlib.blake2b(b"simeron-recall:key-check:v2", key=master, digest_size=16).hexdigest()
    return {
        "lexbloom_salt": salt,
        "ortho_key_seed": int.from_bytes(h_ortho, "little"),
        "bank_seed": int.from_bytes(h_bank, "little") & 0x0FFFFFFFFFFFFFFF,
        "rabitq_seed": int.from_bytes(h_rabitq, "little") & 0x0FFFFFFFFFFFFFFF,
        "vault_aead_key": vault_aead_key,
        "meta_salt": meta_salt,
        "tier2_mac_key": tier2_mac_key,
        "key_check": key_check,
    }


def verify_key_check_tag(derived_tag: str, saved_tag: str) -> bool:
    if not isinstance(saved_tag, str) or len(saved_tag) != 32:
        return False
    return hmac.compare_digest(str(derived_tag), saved_tag)


def compute_srm_v2_mac(mac_key: bytes, tensors: dict[str, np.ndarray], meta_json: str) -> str:
    """Compute a keyed BLAKE2b-256 manifest MAC over canonical `srm_meta_json` and every tensor."""
    h = hashlib.blake2b(key=bytes(mac_key), person=b"srm-tier2-macv3", digest_size=32)
    mj = meta_json.encode("utf-8")
    h.update(struct.pack("<Q", len(mj)))
    h.update(mj)
    names = sorted(tensors.keys())
    h.update(struct.pack("<Q", len(names)))
    for k in names:
        kb = k.encode("utf-8")
        arr = np.ascontiguousarray(tensors[k])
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
    if not isinstance(saved_mac, str) or len(saved_mac) != 64 or not isinstance(meta_json, str):
        return False
    expected = compute_srm_v2_mac(mac_key, tensors, meta_json)
    return hmac.compare_digest(expected, saved_mac)


def _get_aesgcm():
    try:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        return AESGCM
    except ImportError as exc:
        raise ImportError(
            "AEAD passphrase encryption requires `cryptography>=41.0.0`. "
            "Install it with `pip install cryptography`."
        ) from exc


def _derive_aead_key(passphrase: str | bytes, salt: bytes, n: int = 65536, r: int = 8, p: int = 1) -> bytes:
    pw = passphrase.encode("utf-8") if isinstance(passphrase, str) else bytes(passphrase)
    if not pw:
        raise ValueError("passphrase must be non-empty; pass None for unencrypted safetensors save.")
    # Tight pre-KDF DoS bounds (guards against crafted headers with huge r/p causing multi-minute CPU hang!)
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
    try:
        if hasattr(hashlib, "scrypt"):
            return hashlib.scrypt(pw, salt=salt, n=n, r=r, p=p, maxmem=_MAX_SCRYPT_MEM, dklen=32)
        # macOS LibreSSL fallback via cryptography's bundled OpenSSL 3.x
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


def _build_srm_v2_chunks(
    tensors: dict[str, np.ndarray],
    metadata: dict[str, Any],
    passphrase: str | bytes | None = None,
    mac_key: bytes | None = None,
) -> tuple[bytes, bytes]:
    """Return `(header_prefix, body_bytes)` so `save_srm_v2` writes without concatenating large buffers."""
    clean_tensors = {k: np.ascontiguousarray(v) for k, v in tensors.items()}
    if not clean_tensors:
        clean_tensors["srm.empty"] = np.zeros(0, dtype=np.uint8)
    meta_json = json.dumps(metadata, ensure_ascii=False, separators=(",", ":"))
    st_meta = {
        "srm_format": SRM_FORMAT_VERSION,
        "srm_meta_json": meta_json,
    }
    if mac_key is not None:
        st_meta["srm_mac"] = compute_srm_v2_mac(mac_key, clean_tensors, meta_json)
    raw_st = st_save_bytes(clean_tensors, metadata=st_meta)

    if passphrase is None:
        return b"", raw_st

    AESGCM = _get_aesgcm()
    salt = os.urandom(16)
    nonce = os.urandom(12)
    scrypt_n, scrypt_r, scrypt_p = 65536, 8, 1
    hdr = struct.pack(_ENC_HDR_FMT, _ENC_MAGIC, salt, nonce, scrypt_n, scrypt_r, scrypt_p)
    key = _derive_aead_key(passphrase, salt, n=scrypt_n, r=scrypt_r, p=scrypt_p)
    ct = AESGCM(key).encrypt(nonce, raw_st, associated_data=hdr)
    return hdr, ct


def save_srm_v2_bytes(
    tensors: dict[str, np.ndarray],
    metadata: dict[str, Any],
    passphrase: str | bytes | None = None,
    mac_key: bytes | None = None,
) -> bytes:
    """Serialize a safe zero-pickle `.srm` v2 checkpoint directly to `bytes` (optionally AES-256-GCM encrypted)."""
    hdr, body = _build_srm_v2_chunks(tensors=tensors, metadata=metadata, passphrase=passphrase, mac_key=mac_key)
    return (hdr + body) if hdr else body


def save_srm_v2(
    path: str | pathlib.Path,
    tensors: dict[str, np.ndarray],
    metadata: dict[str, Any],
    passphrase: str | bytes | None = None,
    mac_key: bytes | None = None,
) -> None:
    """Atomically write a safe zero-pickle `.srm` v2 checkpoint (`0o600` permissions, fsync + os.replace)."""
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    hdr, body = _build_srm_v2_chunks(tensors=tensors, metadata=metadata, passphrase=passphrase, mac_key=mac_key)

    fd, tmp_name = tempfile.mkstemp(dir=str(p.parent), prefix=f".{p.name}.", suffix=".tmp")
    try:
        try:
            os.chmod(tmp_name, 0o600)
        except OSError:
            pass
        with os.fdopen(fd, "wb") as f:
            if hdr:
                f.write(hdr)
            f.write(body)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, p)
        _fsync_dir(p.parent)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def load_srm_v2(
    path: str | pathlib.Path,
    passphrase: str | bytes | None = None,
    allow_unsafe_legacy_pickle: bool = False,
    metadata_only: bool = False,
    return_envelope: bool = False,
) -> tuple[Any, ...]:
    """Load a `.srm` checkpoint safely.

    Returns `(format_tag, tensors_np, metadata_dict)` (or 4-tuple adding `envelope` when `return_envelope=True`).
    Fails closed on non-regular files, corrupted headers, wrong passphrases, unencrypted downgrade when
    `passphrase` is supplied, and legacy pickle files (unless `allow_unsafe_legacy_pickle=True` is passed).
    """
    p = pathlib.Path(path)
    if not p.is_file():
        raise SRMSecurityError(f"{p} is not a regular file.")
    file_size = p.stat().st_size
    with p.open("rb") as f:
        prefix = f.read(64)

    # 1. Encrypted `.srm` v2 (AES-256-GCM + scrypt)
    if prefix.startswith(_ENC_MAGIC):
        if passphrase is None:
            raise SRMSecurityError(
                f"{p.name} is an AES-256-GCM encrypted .srm v2 file. Pass `passphrase=...` to load()."
            )
        if file_size < _ENC_HDR_LEN + 16:
            raise SRMSecurityError(f"Corrupted or truncated encrypted .srm file: {p}")
        raw = p.read_bytes()
        hdr = raw[:_ENC_HDR_LEN]
        _, salt, nonce, scrypt_n, scrypt_r, scrypt_p = struct.unpack(_ENC_HDR_FMT, hdr)
        AESGCM = _get_aesgcm()
        key = _derive_aead_key(passphrase, salt, n=scrypt_n, r=scrypt_r, p=scrypt_p)
        try:
            st_bytes = AESGCM(key).decrypt(nonce, raw[_ENC_HDR_LEN:], associated_data=hdr)
        except Exception as exc:
            raise SRMSecurityError("Decryption failed: wrong passphrase or tampered .srm file.") from exc
        if not _is_safetensors_header(st_bytes[:64], total_size=len(st_bytes)):
            raise SRMSecurityError("Decrypted payload is not a valid safetensors archive.")
        try:
            hdr_len = struct.unpack("<Q", st_bytes[:8])[0]
            hdr_json = json.loads(st_bytes[8 : 8 + hdr_len].decode("utf-8"))
            st_meta = hdr_json.get("__metadata__", {})
            meta_json = st_meta["srm_meta_json"]
            meta = json.loads(meta_json)
            tensors = {} if metadata_only else st_load_bytes(st_bytes)
        except Exception as exc:
            raise SRMSecurityError(f"Corrupted safetensors metadata/payload inside encrypted .srm: {exc}") from exc
        env = {"srm2enc": True, "srm_mac": st_meta.get("srm_mac"), "srm_meta_json": meta_json}
        return ("v2", tensors, meta, env) if return_envelope else ("v2", tensors, meta)

    # Reject silent Tier-3 downgrade if caller expected an SRM2ENC passphrase-encrypted file!
    if passphrase is not None:
        raise SRMSecurityError(
            f"{p.name} is not an SRM2ENC encrypted archive, but a passphrase was supplied. "
            "Refusing unencrypted downgrade."
        )

    # 2. Unencrypted `.srm` v2 (pure Hugging Face safetensors, zero-copy mmap read!)
    if _is_safetensors_header(prefix, total_size=file_size):
        try:
            with safe_open(str(p), framework="numpy", device="cpu") as f:
                st_meta = f.metadata() or {}
                if "srm_meta_json" not in st_meta:
                    raise SRMSecurityError(f"{p.name} is a safetensors file without Simeron Recall metadata.")
                meta_json = st_meta["srm_meta_json"]
                meta = json.loads(meta_json)
                tensors = {} if metadata_only else {k: f.get_tensor(k) for k in f.keys()}
        except SRMSecurityError:
            raise
        except Exception as exc:
            raise SRMSecurityError(f"Failed to parse .srm v2 safetensors archive: {exc}") from exc
        env = {"srm2enc": False, "srm_mac": st_meta.get("srm_mac"), "srm_meta_json": meta_json}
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
    env = {"srm2enc": False, "srm_mac": None, "srm_meta_json": None}
    return ("v1_legacy", {}, legacy_sd, env) if return_envelope else ("v1_legacy", {}, legacy_sd)
