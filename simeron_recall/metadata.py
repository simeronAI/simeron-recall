"""Zero-Plaintext Columnar Metadata Store for O(N) Pre-Filtering (~9 B/record per column).

Supports exact `int64` / `bool` range and equality filters (`==`, `!=`, `>`, `>=`, `<`, `<=`, `in`)
PLUS zero-plaintext exact-match `str` filters (`==`, `!=`, `in`) stored as keyed 63-bit BLAKE2b
hashes so raw string values are never written to `.srm` files on disk.
"""
from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

_MISSING_I64 = int(np.iinfo(np.int64).min)
_MIN_VALID_I64 = _MISSING_I64 + 1
_MAX_VALID_I64 = int(np.iinfo(np.int64).max)
_MAX_COLUMNS = 256
_DEFAULT_META_SALT = b"simeron-meta-str-v1"


def _hash_str_value(key: str, val: str, salt: bytes) -> int:
    """Deterministically hash a string metadata value into a non-sentinel signed int64 (zero plaintext)."""
    payload = f"{key}\x00{val}".encode("utf-8")
    digest = hashlib.blake2b(payload, key=salt[:64], digest_size=8).digest()
    # Mask to positive 63-bit signed int64 [1, 2^63 - 1] so it never collides with _MISSING_I64
    hv = int.from_bytes(digest, "little") & 0x7FFFFFFFFFFFFFFF
    return hv if hv != 0 else 1


def _validate_value(key: str, val: Any, salt: bytes, *, allow_str: bool = True) -> tuple[int, bool]:
    if isinstance(val, str):
        if not allow_str:
            raise TypeError(
                f"Range operator on metadata field {key!r} only accepts integer/bool values (got str)."
            )
        return _hash_str_value(key, val, salt), True
    if not isinstance(val, (int, bool, np.integer, np.bool_)):
        raise TypeError(
            f"Zero-plaintext metadata field {key!r} only accepts int, bool, or str values "
            f"(got {type(val).__name__})."
        )
    iv = int(val)
    if iv < _MIN_VALID_I64 or iv > _MAX_VALID_I64:
        raise ValueError(
            f"Metadata field {key!r} value {iv} is outside valid int64 range [{_MIN_VALID_I64}, {_MAX_VALID_I64}]."
        )
    return iv, False


def _validate_row_dict(row: dict[str, Any] | None, salt: bytes) -> dict[str, int]:
    if not row:
        return {}
    if not isinstance(row, dict):
        raise TypeError(f"Metadata row must be a dict or None, got {type(row).__name__}")
    clean: dict[str, int] = {}
    for k, v in row.items():
        if not isinstance(k, str) or not k:
            raise TypeError(f"Metadata column name must be a non-empty str, got {k!r}")
        iv, _ = _validate_value(k, v, salt, allow_str=True)
        clean[k] = iv
    return clean


class ColumnarMetadataStore:
    """Atomic, fixed-width columnar metadata store (`int64` arrays, zero raw text on disk).

    Enables exact, sub-millisecond pre-filtering (`where={"year": {">=": 2025}, "tenant": "acme"}`)
    directly before RaBitQ & LexBloom top-k selection with zero plaintext strings stored on disk.
    """

    def __init__(self, max_columns: int = _MAX_COLUMNS, str_salt: bytes | None = None) -> None:
        self.max_columns = int(max_columns)
        self.str_salt: bytes = bytes(str_salt) if str_salt is not None else _DEFAULT_META_SALT
        self.n_entries: int = 0
        self.active: np.ndarray = np.zeros(0, dtype=np.uint8)
        self._n_inactive: int = 0
        self.columns: dict[str, np.ndarray] = {}

    def validate_batch(
        self, n_new: int, metadata: list[dict[str, int | bool | str]] | None = None
    ) -> list[dict[str, int]] | None:
        """Strictly validate a batch BEFORE mutating any state (ensures atomic `add()`)."""
        if n_new <= 0 or metadata is None:
            return None
        if len(metadata) != n_new:
            raise ValueError(f"metadata length ({len(metadata)}) must match items length ({n_new})")
        cleaned: list[dict[str, int]] = []
        new_keys: set[str] = set()
        for row in metadata:
            c = _validate_row_dict(row, self.str_salt)
            cleaned.append(c)
            new_keys.update(c.keys())
        total_cols = len(set(self.columns.keys()) | new_keys)
        if total_cols > self.max_columns:
            raise ValueError(f"Metadata column count ({total_cols}) exceeds limit ({self.max_columns}).")
        return cleaned

    def validate_row_update(self, idx: int, metadata: dict[str, int | bool | str] | None = None) -> dict[str, int]:
        if idx < 0 or idx >= self.n_entries:
            raise IndexError(f"Metadata record_id {idx} out of range [0, {self.n_entries})")
        clean = _validate_row_dict(metadata, self.str_salt)
        total_cols = len(set(self.columns.keys()) | set(clean.keys()))
        if total_cols > self.max_columns:
            raise ValueError(f"Metadata column count ({total_cols}) exceeds limit ({self.max_columns}).")
        return clean

    def add_batch(self, n_new: int, metadata: list[dict[str, int | bool]] | None = None) -> None:
        if n_new <= 0:
            return
        cleaned = self.validate_batch(n_new, metadata)

        old_n = self.n_entries
        new_n = old_n + n_new
        new_keys: set[str] = set()
        if cleaned is not None:
            for row in cleaned:
                new_keys.update(row.keys())

        # Build all new arrays cleanly BEFORE committing (100% atomic!)
        next_active = (
            np.concatenate([self.active, np.ones(n_new, dtype=np.uint8)])
            if old_n > 0
            else np.ones(n_new, dtype=np.uint8)
        )
        next_cols: dict[str, np.ndarray] = {}
        all_keys = set(self.columns.keys()) | new_keys
        for k in all_keys:
            prev = self.columns.get(k)
            if prev is None:
                prev = np.full(old_n, _MISSING_I64, dtype=np.int64)
            add_arr = np.full(n_new, _MISSING_I64, dtype=np.int64)
            if cleaned is not None:
                for i, row in enumerate(cleaned):
                    if k in row:
                        add_arr[i] = row[k]
            next_cols[k] = np.concatenate([prev, add_arr]) if old_n > 0 else add_arr

        # Commit atomically
        self.active = next_active
        self.columns = next_cols
        self.n_entries = new_n
        if old_n == 0:
            self._n_inactive = 0

    def update_row(self, idx: int, metadata: dict[str, int | bool] | None = None) -> None:
        clean = self.validate_row_update(idx, metadata)
        # Allocate any brand-new columns before committing
        new_cols = {
            k: np.full(self.n_entries, _MISSING_I64, dtype=np.int64)
            for k in clean
            if k not in self.columns
        }
        self.columns.update(new_cols)
        for k, iv in clean.items():
            self.columns[k][idx] = iv
        if self.active[idx] == 0:
            self.active[idx] = 1
            if self._n_inactive > 0:
                self._n_inactive -= 1
        else:
            self.active[idx] = 1

    def erase_row(self, idx: int) -> None:
        if idx < 0 or idx >= self.n_entries:
            raise IndexError(f"Metadata record_id {idx} out of range [0, {self.n_entries})")
        if self.active[idx] != 0:
            self.active[idx] = 0
            self._n_inactive += 1
        for col in self.columns.values():
            col[idx] = _MISSING_I64

    def eval_mask(
        self,
        where: dict[str, Any] | None = None,
        tombstones: set[int] | None = None,
    ) -> np.ndarray | None:
        """Evaluate vectorized boolean mask `bool[N]` combining active flags, tombstones, and `where` predicates."""
        if self.n_entries == 0:
            return np.zeros(0, dtype=bool)

        has_inactive = (self._n_inactive > 0) or bool(tombstones)
        if where is None and not has_inactive:
            return None

        mask = self.active != 0
        if tombstones:
            for tid in tombstones:
                if 0 <= tid < self.n_entries:
                    mask[tid] = False

        if where:
            for key, cond in where.items():
                if key not in self.columns:
                    return np.zeros(self.n_entries, dtype=bool)
                col = self.columns[key]
                present = col != _MISSING_I64
                if isinstance(cond, dict):
                    if not cond:
                        mask &= present
                        continue
                    for op, val in cond.items():
                        if op in ("==", "$eq"):
                            iv, _ = _validate_value(key, val, self.str_salt, allow_str=True)
                            mask &= present & (col == iv)
                        elif op in ("!=", "$ne"):
                            iv, _ = _validate_value(key, val, self.str_salt, allow_str=True)
                            mask &= present & (col != iv)
                        elif op in (">", "$gt"):
                            iv, _ = _validate_value(key, val, self.str_salt, allow_str=False)
                            mask &= present & (col > iv)
                        elif op in (">=", "$gte"):
                            iv, _ = _validate_value(key, val, self.str_salt, allow_str=False)
                            mask &= present & (col >= iv)
                        elif op in ("<", "$lt"):
                            iv, _ = _validate_value(key, val, self.str_salt, allow_str=False)
                            mask &= present & (col < iv)
                        elif op in ("<=", "$lte"):
                            iv, _ = _validate_value(key, val, self.str_salt, allow_str=False)
                            mask &= present & (col <= iv)
                        elif op in ("in", "$in"):
                            if isinstance(val, (str, bytes)) or not isinstance(val, (list, tuple, set)):
                                raise TypeError(
                                    f"Metadata operator {op!r} on {key!r} requires a list, tuple, or set (got {type(val).__name__})."
                                )
                            vals = np.asarray(
                                [_validate_value(key, x, self.str_salt, allow_str=True)[0] for x in val],
                                dtype=np.int64,
                            )
                            mask &= present & np.isin(col, vals)
                        else:
                            raise ValueError(f"Unsupported metadata filter operator: {op!r}")
                elif isinstance(cond, (list, tuple, set)):
                    vals = np.asarray(
                        [_validate_value(key, x, self.str_salt, allow_str=True)[0] for x in cond],
                        dtype=np.int64,
                    )
                    mask &= present & np.isin(col, vals)
                else:
                    iv, _ = _validate_value(key, cond, self.str_salt, allow_str=True)
                    mask &= present & (col == iv)
        return mask

    def memory_bytes(self) -> int:
        tot = int(self.active.nbytes)
        for col in self.columns.values():
            tot += int(col.nbytes)
        return tot

    def export_tensors(self) -> tuple[dict[str, np.ndarray], list[str]]:
        tensors: dict[str, np.ndarray] = {}
        if self.n_entries > 0 and (self._n_inactive > 0 or not bool(self.active.all())):
            tensors["meta.active"] = np.ascontiguousarray(self.active)
        col_names = sorted(self.columns.keys())
        for k in col_names:
            tensors[f"meta.col.{k}"] = np.ascontiguousarray(self.columns[k])
        return tensors, col_names

    @classmethod
    def from_tensors(
        cls,
        tensors: dict[str, np.ndarray],
        col_names: list[str],
        n_records: int,
        str_salt: bytes | None = None,
    ) -> "ColumnarMetadataStore":
        obj = cls(str_salt=str_salt)
        obj.n_entries = int(n_records)
        if "meta.active" in tensors:
            act = np.ascontiguousarray(tensors["meta.active"], dtype=np.uint8)
            if act.shape != (obj.n_entries,):
                raise ValueError(f"meta.active shape {act.shape} != ({obj.n_entries},)")
            obj.active = act
            obj._n_inactive = obj.n_entries - int(np.count_nonzero(act))
        else:
            obj.active = np.ones(obj.n_entries, dtype=np.uint8)
            obj._n_inactive = 0
        for k in col_names:
            tk = f"meta.col.{k}"
            if tk in tensors:
                col = np.ascontiguousarray(tensors[tk], dtype=np.int64)
                if col.shape != (obj.n_entries,):
                    raise ValueError(f"{tk} shape {col.shape} != ({obj.n_entries},)")
                obj.columns[k] = col
        return obj
