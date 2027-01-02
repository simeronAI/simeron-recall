"""High-level 5-line developer API for Simeron Recall (v1.0.0 hardened)."""
from __future__ import annotations

import concurrent.futures
import hashlib
import inspect
import math
import os
import pathlib
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F

from .bank import Packed1BitBank
from .chunking import chunk_documents
from .embedders import SAFE_EMBEDDER_ALLOWLIST, UniversalEmbedder
from .keyed_bm25 import KeyedBM25, fuse_qsg_cc
from .lexbloom import (
    ZeroPlaintextLexBloom,
    extract_lex_tokens,
    fuse_dual_plane_scores,
    select_dual_plane_indices,
)
from .math_ops import best_cuda_low_dtype, build_zca_rff_prototypes, fit_abtt, make_orthogonal_bank_keys
from .metadata import ColumnarMetadataStore
from .rabitq import (
    ConformalRaBitQ,
    _MAX_EX3_CHUNKS,
    _MAX_RABITQ_ZSTD_BYTES,
    _build_haar_rotation,
    _validate_ex3_chunk_meta,
)
from .serialization import (
    SRMSecurityError,
    WAL_OP_ADD,
    WAL_OP_DELETE,
    WAL_OP_UPDATE,
    WAL_VEC_EXRABITQ_1B,
    WAL_VEC_EXRABITQ_4B,
    WAL_VEC_LEGACY_RABITQ,
    WAL_VEC_RAW_F16,
    derive_secret_params,
    derive_wal_keys,
    load_srm_v2,
    read_wal_frames,
    save_srm_v2,
    save_srm_v2_bytes,
    validate_zstd_frames,
    verify_key_check_tag,
    verify_srm_v2_mac,
    zero_bytearray,
)
from .zstd_store import EncryptedZstdVault

_RABITQ_ADD_SUPPORTS_RETURN_ANCHORS: bool | None = None


def _rabitq_add_batch(
    rabitq: ConformalRaBitQ,
    raw_keys: torch.Tensor,
    *,
    return_anchors: bool,
) -> torch.Tensor | None:
    """Call `rabitq.add_batch` passing `return_anchors=` whenever supported by `ConformalRaBitQ`."""
    global _RABITQ_ADD_SUPPORTS_RETURN_ANCHORS
    if _RABITQ_ADD_SUPPORTS_RETURN_ANCHORS is None:
        _RABITQ_ADD_SUPPORTS_RETURN_ANCHORS = "return_anchors" in inspect.signature(ConformalRaBitQ.add_batch).parameters
    if _RABITQ_ADD_SUPPORTS_RETURN_ANCHORS:
        return rabitq.add_batch(raw_keys, return_anchors=return_anchors)  # type: ignore[call-arg]
    return rabitq.add_batch(raw_keys)


def _encode_rabitq_wal_batch(
    rabitq: ConformalRaBitQ,
    start_rid: int,
    count: int,
    raw_keys: torch.Tensor,
    *,
    ivf_rebuilt: bool = False,
) -> tuple[int, bytes]:
    """Export WAL vector payload using fast pre-quantized codecs `1/2/3` when available, else `RAW_F16` (`4`)."""
    if (
        (not ivf_rebuilt)
        and (start_rid > 0 or getattr(rabitq, "ivf", None) is None)
        and hasattr(rabitq, "export_row_wal")
        and hasattr(rabitq, "append_quantized_wal_batch")
        and hasattr(rabitq, "update_row_wal")
    ):
        try:
            parts: list[bytes] = []
            codec_seen: int | None = None
            row_len: int | None = None
            all_compatible = True
            for rid in range(start_rid, start_rid + count):
                res = rabitq.export_row_wal(rid)  # type: ignore[attr-defined]
                if (
                    isinstance(res, tuple)
                    and len(res) == 2
                    and isinstance(res[0], int)
                    and res[0] in (WAL_VEC_EXRABITQ_4B, WAL_VEC_EXRABITQ_1B, WAL_VEC_LEGACY_RABITQ)
                    and isinstance(res[1], (bytes, bytearray))
                ):
                    c_i, rb = int(res[0]), bytes(res[1])
                    # In residual mode, if add_batch triggered fresh IVF clustering (cid != 0xFFFF),
                    # fall back to RAW_F16 so replay builds identical centroids/clusters.
                    if c_i in (WAL_VEC_EXRABITQ_4B, WAL_VEC_EXRABITQ_1B) and len(rb) >= 3:
                        cid_val = int.from_bytes(rb[1:3], "little")
                        if cid_val != 0xFFFF:
                            all_compatible = False
                            break
                    # In legacy mode, if IVF was newly created or rebuilt (start_rid == 0 or empty delta_ids)
                    # with assigned cluster IDs (cid != 0xFFFF), fall back to RAW_F16 so replay matches IVF state.
                    if c_i == WAL_VEC_LEGACY_RABITQ and len(rb) >= 4:
                        cid_val = int.from_bytes(rb[2:4], "little")
                        ivf_obj = getattr(rabitq, "ivf", None)
                        if cid_val != 0xFFFF and (
                            start_rid == 0 or ivf_obj is None or len(getattr(ivf_obj, "delta_ids", ())) == 0
                        ):
                            all_compatible = False
                            break
                    if codec_seen is None:
                        codec_seen = c_i
                        row_len = len(rb)
                    elif codec_seen != c_i or row_len != len(rb):
                        all_compatible = False
                        break
                    parts.append(rb)
                else:
                    all_compatible = False
                    break
            if all_compatible and codec_seen is not None and len(parts) == count:
                return codec_seen, b"".join(parts)
        except Exception:
            pass
    arr_f16 = np.ascontiguousarray(raw_keys.detach().float().cpu().numpy(), dtype="<f2")
    return WAL_VEC_RAW_F16, arr_f16.tobytes()


def _encode_rabitq_wal_row(
    rabitq: ConformalRaBitQ,
    rid: int,
    raw_key: torch.Tensor,
) -> tuple[int, bytes]:
    """Export a single updated row's WAL vector payload (codecs `1/2/3` if supported, else `RAW_F16`)."""
    if (
        hasattr(rabitq, "export_row_wal")
        and hasattr(rabitq, "update_row_wal")
    ):
        try:
            res = rabitq.export_row_wal(rid)  # type: ignore[attr-defined]
            if (
                isinstance(res, tuple)
                and len(res) == 2
                and isinstance(res[0], int)
                and res[0] in (WAL_VEC_EXRABITQ_1B, WAL_VEC_EXRABITQ_4B, WAL_VEC_LEGACY_RABITQ)
                and isinstance(res[1], (bytes, bytearray))
            ):
                return int(res[0]), bytes(res[1])
        except Exception:
            pass
    arr_f16 = np.ascontiguousarray(raw_key.detach().float().cpu().numpy().reshape(1, -1), dtype="<f2")
    return WAL_VEC_RAW_F16, arr_f16.tobytes()


_MAX_WAL_PREALLOC_HINT = 65_536
_MAX_WAL_PREALLOC_BYTES = 64 * 1024 * 1024  # 64 MiB hard cap on pre-replay residual headroom


def _safe_wal_add_hint(
    wal_ops: list[dict[str, Any]],
    base_n_records: int,
    key_dim: int,
    rq_meta: dict[str, Any] | None = None,
) -> int:
    """Compute a strictly codec-verified, byte-capped pre-allocation hint for `WAL_OP_ADD` replay.

    Verifies exact codec + exact per-row vector payload byte length and caps total pre-allocated
    residual headroom to <= 64 MiB so crafted Tier-1 WAL frames cannot trigger OOM amplification.
    """
    if not wal_ops or key_dim <= 0 or (key_dim % 8) != 0:
        return 0
    rb = int(key_dim) // 8
    is_res = bool(isinstance(rq_meta, dict) and str(rq_meta.get("format", "")) == "exrabitq")
    kb = int(rq_meta.get("key_bits", 4)) if isinstance(rq_meta, dict) else 4
    if is_res:
        alloc_row_bytes = (4 * rb + 7) if kb == 4 else (rb + 5)
    else:
        alloc_row_bytes = max(1, kb * rb + 3)
    max_rows = min(_MAX_WAL_PREALLOC_HINT, _MAX_WAL_PREALLOC_BYTES // max(1, alloc_row_bytes))
    if max_rows <= 0:
        return 0

    exp_rid = int(base_n_records)
    total = 0
    for op in wal_ops:
        if int(op.get("op", -1)) != WAL_OP_ADD:
            continue
        sr = op.get("start_rid")
        cnt = op.get("count")
        vp = op.get("vec_payload")
        vc = op.get("vec_codec")
        if (
            isinstance(sr, bool)
            or not isinstance(sr, int)
            or sr != exp_rid
            or isinstance(cnt, bool)
            or not isinstance(cnt, int)
            or cnt < 0
            or isinstance(vc, bool)
            or not isinstance(vc, int)
        ):
            break
        if cnt == 0:
            continue
        if vc == WAL_VEC_RAW_F16:
            exp_row_sz = int(key_dim) * 2
        elif vc == WAL_VEC_EXRABITQ_4B and is_res and kb == 4:
            exp_row_sz = 9 + 4 * rb
        elif vc == WAL_VEC_EXRABITQ_1B and is_res and kb == 1:
            exp_row_sz = 7 + rb
        elif vc == WAL_VEC_LEGACY_RABITQ and (not is_res) and kb in (1, 2, 4):
            exp_row_sz = 6 + kb * rb
        else:
            break
        if not isinstance(vp, (bytes, bytearray, memoryview)) or len(vp) != cnt * exp_row_sz:
            break
        total += cnt
        exp_rid += cnt
        if total >= max_rows:
            return max_rows
    return total


def _replay_wal_ops_zstd(obj: Any, ops: list[dict[str, Any]]) -> None:
    """Replay authenticated `SRMW` WAL operations onto a `backend='zstd'` `RecallStore` or `RecallMemory`.

    Coalesces consecutive compatible pre-quantized `WAL_OP_ADD` records (strictly respecting IVF
    rebuild thresholds, exact quantized blob sizes, and per-op field lengths) so replaying dozens
    or hundreds of single-document commits executes in single-digit milliseconds while preserving
    100% bit-exact parity and fail-closed validation against sequential replay.
    """
    n_ops = len(ops)
    idx = 0
    while idx < n_ops:
        op = ops[idx]
        code = int(op["op"])
        if code == WAL_OP_ADD:
            first_start = int(op["start_rid"])
            first_count = int(op["count"])
            if first_start != obj.n_records:
                raise SRMSecurityError(
                    f"WAL OP_ADD start_rid mismatch: expected {obj.n_records}, got {first_start}."
                )
            if first_count < 0:
                raise SRMSecurityError(f"Invalid negative WAL OP_ADD count: {first_count}")
            if first_count == 0:
                idx += 1
                continue

            vec_codec = int(op["vec_codec"])
            # Only coalesce pre-quantized codecs (never RAW_F16, which encodes IVF rebuild boundaries!)
            can_coalesce = (
                obj.rabitq is not None
                and vec_codec in (WAL_VEC_EXRABITQ_4B, WAL_VEC_EXRABITQ_1B, WAL_VEC_LEGACY_RABITQ)
                and op.get("abtt_init") is None
                and op.get("conformal") is None
                and hasattr(obj.rabitq, "append_quantized_wal_batch")
                and hasattr(obj.rabitq, "_expected_wal_blob_size")
            )
            if can_coalesce:
                try:
                    exp_row_sz = int(obj.rabitq._expected_wal_blob_size(vec_codec))  # type: ignore[attr-defined]
                except (ValueError, TypeError) as exc:
                    raise SRMSecurityError(f"Invalid WAL OP_ADD quantized codec {vec_codec}: {exc}") from exc

                has_ivf = obj.rabitq.ivf is not None
                sim_delta = len(obj.rabitq.ivf.delta_ids) if has_ivf else 0
                if (not has_ivf) and (not obj.rabitq.residual_format):
                    if obj.rabitq.ivf_nlist == 0:
                        legacy_auto_thr = None
                    elif obj.rabitq.ivf_nlist is not None:
                        legacy_auto_thr = max(16, int(obj.rabitq.ivf_nlist))
                    else:
                        legacy_auto_thr = max(16, int(obj.rabitq.ivf_min_docs))
                else:
                    legacy_auto_thr = None

                run_ops: list[dict[str, Any]] = []
                exp_rid = obj.n_records
                j = idx
                while j < n_ops:
                    op_j = ops[j]
                    if int(op_j["op"]) != WAL_OP_ADD:
                        break
                    sr_j = int(op_j["start_rid"])
                    cnt_j = int(op_j["count"])
                    if sr_j != exp_rid or cnt_j < 0:
                        if j == idx:
                            raise SRMSecurityError(
                                f"WAL OP_ADD start_rid/count mismatch: expected start_rid={exp_rid}, got {sr_j} (count={cnt_j})."
                            )
                        break
                    if cnt_j == 0:
                        j += 1
                        continue
                    if (
                        int(op_j["vec_codec"]) != vec_codec
                        or op_j.get("abtt_init") is not None
                        or op_j.get("conformal") is not None
                    ):
                        break
                    # Break BEFORE crossing any IVF rebuild/auto-build boundary so coalescing stays bit-exact!
                    next_n = exp_rid + cnt_j
                    if has_ivf:
                        if (sim_delta + cnt_j) > max(8192, next_n // 4):
                            break
                        sim_delta += cnt_j
                    elif legacy_auto_thr is not None and next_n >= legacy_auto_thr:
                        break
                    run_ops.append(op_j)
                    exp_rid = next_n
                    j += 1

                if len(run_ops) > 1:
                    all_vals: list[str] = []
                    all_keys: list[str] = []
                    all_meta_rows: list[dict[str, int]] = []
                    any_meta = False
                    payload_parts: list[bytes] = []
                    total_count = 0

                    for op_j in run_ops:
                        cnt_j = int(op_j["count"])
                        v_j = op_j.get("vals_txt")
                        k_j = op_j["keys_txt"] if op_j.get("keys_txt") is not None else v_j
                        mr_j = op_j.get("meta_rows")
                        vp_j = op_j.get("vec_payload")
                        if not isinstance(v_j, list) or len(v_j) != cnt_j:
                            raise SRMSecurityError(
                                f"WAL OP_ADD vals_txt length mismatch: got {len(v_j) if isinstance(v_j, list) else type(v_j).__name__}, expected {cnt_j}."
                            )
                        if not isinstance(k_j, list) or len(k_j) != cnt_j:
                            raise SRMSecurityError(
                                f"WAL OP_ADD keys_txt length mismatch: got {len(k_j) if isinstance(k_j, list) else type(k_j).__name__}, expected {cnt_j}."
                            )
                        if mr_j is not None and (not isinstance(mr_j, list) or len(mr_j) != cnt_j):
                            raise SRMSecurityError(
                                f"WAL OP_ADD meta_rows length mismatch: got {len(mr_j) if isinstance(mr_j, list) else type(mr_j).__name__}, expected {cnt_j}."
                            )
                        if not isinstance(vp_j, (bytes, bytearray)) or len(vp_j) != cnt_j * exp_row_sz:
                            raise SRMSecurityError(
                                f"WAL OP_ADD quantized payload length {len(vp_j) if isinstance(vp_j, (bytes, bytearray)) else -1} != expected {cnt_j * exp_row_sz}."
                            )
                        if mr_j is not None:
                            any_meta = True
                        all_vals.extend(v_j)
                        all_keys.extend(k_j)
                        payload_parts.append(bytes(vp_j))
                        total_count += cnt_j

                    if any_meta:
                        for op_j in run_ops:
                            cnt_j = int(op_j["count"])
                            mr_j = op_j.get("meta_rows")
                            if mr_j is None:
                                all_meta_rows.extend({} for _ in range(cnt_j))
                            else:
                                all_meta_rows.extend(mr_j)
                        comb_meta: list[dict[str, int]] | None = all_meta_rows
                    else:
                        comb_meta = None

                    try:
                        obj.metadata.validate_batch(total_count, metadata=comb_meta)
                    except (ValueError, TypeError) as exc:
                        raise SRMSecurityError(f"Invalid WAL OP_ADD metadata: {exc}") from exc

                    comb_payload = b"".join(payload_parts)
                    if len(comb_payload) != total_count * exp_row_sz:
                        raise SRMSecurityError(
                            f"WAL OP_ADD combined payload length {len(comb_payload)} != expected {total_count * exp_row_sz}."
                        )
                    old_rq_n = int(obj.rabitq.n_entries)
                    try:
                        obj.rabitq.append_quantized_wal_batch(
                            vec_codec, comb_payload, expected_count=total_count, allow_erased=False
                        )  # type: ignore[attr-defined]
                    except (ValueError, TypeError) as exc:
                        raise SRMSecurityError(f"Invalid WAL OP_ADD quantized blob: {exc}") from exc
                    if int(obj.rabitq.n_entries) != old_rq_n + total_count:
                        raise SRMSecurityError(
                            f"WAL OP_ADD rabitq entry desync: {obj.rabitq.n_entries} != {old_rq_n + total_count}."
                        )

                    if obj.kbm25 is not None:
                        obj.kbm25.add_batch(all_keys)
                    if obj.lexbloom is not None:
                        obj.lexbloom.add_batch(all_keys)
                    assert obj.vault is not None
                    obj.vault.add_batch(all_vals)
                    try:
                        obj.metadata.add_batch(total_count, metadata=comb_meta)
                    except (ValueError, TypeError) as exc:
                        raise SRMSecurityError(f"Invalid WAL OP_ADD metadata: {exc}") from exc
                    obj.n_records += total_count
                    idx = j
                    continue

            count = first_count
            vals_txt = op.get("vals_txt")
            keys_txt = op["keys_txt"] if op.get("keys_txt") is not None else vals_txt
            meta_rows = op.get("meta_rows")
            vec_payload: bytes = op["vec_payload"]
            if not isinstance(vals_txt, list) or len(vals_txt) != count:
                raise SRMSecurityError(
                    f"WAL OP_ADD vals_txt length mismatch: got {len(vals_txt) if isinstance(vals_txt, list) else type(vals_txt).__name__}, expected {count}."
                )
            if not isinstance(keys_txt, list) or len(keys_txt) != count:
                raise SRMSecurityError(
                    f"WAL OP_ADD keys_txt length mismatch: got {len(keys_txt) if isinstance(keys_txt, list) else type(keys_txt).__name__}, expected {count}."
                )
            if meta_rows is not None and (not isinstance(meta_rows, list) or len(meta_rows) != count):
                raise SRMSecurityError(
                    f"WAL OP_ADD meta_rows length mismatch: got {len(meta_rows) if isinstance(meta_rows, list) else type(meta_rows).__name__}, expected {count}."
                )

            if obj.rabitq is None:
                abtt = op.get("abtt_init")
                if abtt is not None:
                    mu_np = np.ascontiguousarray(abtt["mu"], dtype=np.float32)
                    pcs_np = np.ascontiguousarray(abtt["pcs"], dtype=np.float32)
                    if mu_np.shape != (obj.key_dim,) or pcs_np.ndim != 2 or pcs_np.shape[1] != obj.key_dim:
                        raise SRMSecurityError(
                            f"WAL OP_ADD abtt_init shape mismatch: mu={mu_np.shape}, pcs={pcs_np.shape}, expected key_dim={obj.key_dim}."
                        )
                    if not (np.isfinite(mu_np).all() and np.isfinite(pcs_np).all()):
                        raise SRMSecurityError("WAL OP_ADD abtt_init contains non-finite values.")
                    mu_t = torch.from_numpy(mu_np)
                    pcs_t = torch.from_numpy(pcs_np)
                else:
                    mu_t = torch.zeros(obj.key_dim, dtype=torch.float32)
                    pcs_t = torch.zeros((0, obj.key_dim), dtype=torch.float32)
                use_res = bool(getattr(obj, "residual_quantization", obj.kbm25 is not None))
                obj.rabitq = ConformalRaBitQ(
                    mu_t,
                    pcs_t,
                    d_key=obj.key_dim,
                    key_bits=obj.key_bits,
                    seed=obj._rabitq_seed,
                    device=str(obj.dev),
                    ivf_nlist=obj._ivf_nlist,
                    ivf_nprobe=obj._ivf_nprobe,
                    residual=(use_res and obj.mode == "documents" and obj.key_bits in (1, 4)),
                )

            try:
                obj.metadata.validate_batch(count, metadata=meta_rows)
            except (ValueError, TypeError) as exc:
                raise SRMSecurityError(f"Invalid WAL OP_ADD metadata: {exc}") from exc

            if vec_codec == WAL_VEC_RAW_F16:
                expected_nb = count * obj.key_dim * 2
                if len(vec_payload) != expected_nb:
                    raise SRMSecurityError(
                        f"WAL OP_ADD RAW_F16 payload length {len(vec_payload)} != expected {expected_nb}."
                    )
                arr_f32 = np.frombuffer(vec_payload, dtype="<f2").reshape(count, obj.key_dim).astype(np.float32)
                if not np.isfinite(arr_f32).all():
                    raise SRMSecurityError("WAL OP_ADD RAW_F16 payload contains non-finite values.")
                _rabitq_add_batch(obj.rabitq, torch.from_numpy(arr_f32), return_anchors=False)
            elif vec_codec in (WAL_VEC_EXRABITQ_4B, WAL_VEC_EXRABITQ_1B, WAL_VEC_LEGACY_RABITQ):
                if not hasattr(obj.rabitq, "append_quantized_wal_batch"):
                    raise SRMSecurityError(
                        f"WAL OP_ADD pre-quantized codec {vec_codec} requires ConformalRaBitQ.append_quantized_wal_batch."
                    )
                if len(vec_payload) == 0 or (len(vec_payload) % count) != 0:
                    raise SRMSecurityError(
                        f"WAL OP_ADD quantized payload length {len(vec_payload)} invalid for count={count}."
                    )
                row_sz = len(vec_payload) // count
                blobs = [vec_payload[i * row_sz : (i + 1) * row_sz] for i in range(count)]
                try:
                    obj.rabitq.append_quantized_wal_batch(
                        vec_codec, blobs, allow_erased=False
                    )  # type: ignore[attr-defined]
                except (ValueError, TypeError) as exc:
                    raise SRMSecurityError(f"Invalid WAL OP_ADD quantized blob: {exc}") from exc
            else:
                raise SRMSecurityError(f"Unsupported WAL OP_ADD vector codec: {vec_codec}")

            conf = op.get("conformal")
            if conf is not None:
                obj.rabitq.tau_hi = float(conf["tau_hi"])
                obj.rabitq.tau_lo = float(conf["tau_lo"])
                obj.rabitq.delta_gap = float(conf["delta_gap"])
                obj._conformal_calibrated = True

            if obj.kbm25 is not None:
                obj.kbm25.add_batch(keys_txt)
            if obj.lexbloom is not None:
                obj.lexbloom.add_batch(keys_txt)
            assert obj.vault is not None
            obj.vault.add_batch(vals_txt)
            try:
                obj.metadata.add_batch(count, metadata=meta_rows)
            except (ValueError, TypeError) as exc:
                raise SRMSecurityError(f"Invalid WAL OP_ADD metadata: {exc}") from exc
            obj.n_records += count
            idx += 1

        elif code == WAL_OP_UPDATE:
            rid = int(op["rid"])
            if rid < 0 or rid >= obj.n_records:
                raise SRMSecurityError(f"WAL OP_UPDATE rid {rid} out of range [0, {obj.n_records}).")
            assert obj.vault is not None and obj.rabitq is not None
            try:
                obj.metadata.validate_row_update(rid, metadata=op.get("meta_row"))
            except (ValueError, TypeError) as exc:
                raise SRMSecurityError(f"Invalid WAL OP_UPDATE metadata: {exc}") from exc
            if bool(op.get("has_routing", True)):
                vec_codec = int(op["vec_codec"])
                vec_payload = op["vec_payload"]
                if vec_codec == WAL_VEC_RAW_F16:
                    expected_nb = obj.key_dim * 2
                    if len(vec_payload) != expected_nb:
                        raise SRMSecurityError(
                            f"WAL OP_UPDATE RAW_F16 payload length {len(vec_payload)} != expected {expected_nb}."
                        )
                    arr_f32 = np.frombuffer(vec_payload, dtype="<f2").reshape(1, obj.key_dim).astype(np.float32)
                    if not np.isfinite(arr_f32).all():
                        raise SRMSecurityError("WAL OP_UPDATE RAW_F16 payload contains non-finite values.")
                    obj.rabitq.update_row(rid, torch.from_numpy(arr_f32))
                elif vec_codec in (WAL_VEC_EXRABITQ_4B, WAL_VEC_EXRABITQ_1B, WAL_VEC_LEGACY_RABITQ):
                    if not hasattr(obj.rabitq, "update_row_wal"):
                        raise SRMSecurityError(
                            f"WAL OP_UPDATE pre-quantized codec {vec_codec} requires ConformalRaBitQ.update_row_wal."
                        )
                    try:
                        obj.rabitq.update_row_wal(
                            rid, vec_codec, vec_payload, allow_erased=False
                        )  # type: ignore[attr-defined]
                    except (ValueError, TypeError) as exc:
                        raise SRMSecurityError(f"Invalid WAL OP_UPDATE quantized blob: {exc}") from exc
                else:
                    raise SRMSecurityError(f"Unsupported WAL OP_UPDATE vector codec: {vec_codec}")
                obj.vault.update(rid, str(op["val_text"]))
                key_txt = str(op.get("key_text", op["val_text"]))
                if obj.kbm25 is not None:
                    obj.kbm25.update_row(rid, key_txt)
                if obj.lexbloom is not None:
                    obj.lexbloom.update_row(rid, key_txt)
            else:
                obj.vault.update(rid, str(op["val_text"]))
            try:
                obj.metadata.update_row(rid, metadata=op.get("meta_row"))
            except (ValueError, TypeError) as exc:
                raise SRMSecurityError(f"Invalid WAL OP_UPDATE metadata: {exc}") from exc
            obj.tombstones.discard(rid)
            idx += 1

        elif code == WAL_OP_DELETE:
            rid = int(op["rid"])
            if rid < 0 or rid >= obj.n_records:
                raise SRMSecurityError(f"WAL OP_DELETE rid {rid} out of range [0, {obj.n_records}).")
            if rid not in obj.tombstones:
                assert obj.vault is not None and obj.rabitq is not None
                obj.vault.erase(rid)
                obj.rabitq.erase_row(rid)
                if obj.kbm25 is not None:
                    obj.kbm25.erase_row(rid)
                if obj.lexbloom is not None:
                    obj.lexbloom.erase_row(rid)
                obj.metadata.erase_row(rid)
                obj.tombstones.add(rid)
            idx += 1
        else:
            raise SRMSecurityError(f"Unknown WAL op code during replay: {code}")


@dataclass
class RecallResponse:
    answer: str
    used_memory: bool
    retrieved_ids: list[int] = field(default_factory=list)
    latency_ms: float = 0.0

    def __getitem__(self, key: str) -> Any:
        if key in ("answer", "used_memory", "retrieved_ids", "latency_ms"):
            return getattr(self, key)
        raise KeyError(key)


class _FrozenBGEEmbedder(UniversalEmbedder):
    """Backward-compatible alias for `UniversalEmbedder` supporting BGE, Qwen3-Embedding, EmbeddingGemma 2, and Voyage-4-Nano."""

    def __init__(
        self,
        model_id: str = "BAAI/bge-large-en-v1.5",
        device: str = "cpu",
        truncate_dim: int | None = None,
        trust_remote_code: bool = False,
    ):
        super().__init__(
            model_id=model_id,
            device=device,
            truncate_dim=truncate_dim,
            trust_remote_code=trust_remote_code,
        )


def _tokenize_after_anchor(tok, anchor: str, text: str, max_len: int) -> list[int]:
    anc_ids = tok.encode(anchor, add_special_tokens=False)
    full_ids = tok.encode(anchor + " " + text.strip(), add_special_tokens=False)
    if len(full_ids) >= len(anc_ids) and full_ids[: len(anc_ids)] == anc_ids:
        delta = full_ids[len(anc_ids) :]
    else:
        delta = tok.encode(" " + text.strip(), add_special_tokens=False)
    return delta[:max_len]


def _get_eos_ids(tok) -> set[int]:
    unk_id = getattr(tok, "unk_token_id", None)
    eos_ids: set[int] = set()
    if tok.eos_token_id is not None:
        eos_ids.add(int(tok.eos_token_id))
    for sp in ("<|im_end|>", "<|eot_id|>", "</s>", "<end_of_turn>"):
        try:
            tid = tok.convert_tokens_to_ids(sp)
        except Exception:
            tid = None
        if isinstance(tid, int) and tid >= 0 and (unk_id is None or tid != int(unk_id)):
            eos_ids.add(tid)
    return eos_ids


def _get_pipe_sep_token_id(tok) -> int:
    """Safely locate the `|` separator token ID across BPE (Qwen/Llama) and SentencePiece (Mistral/Gemma)."""
    ids_spaced = tok.encode(" |", add_special_tokens=False)
    ids_bare = tok.encode("|", add_special_tokens=False)
    if ids_spaced and len(ids_spaced) == 1:
        return int(ids_spaced[0])
    if ids_spaced:
        return int(ids_spaced[-1])
    if ids_bare:
        return int(ids_bare[-1])
    return -1


def _collect_yes_no_ids(tok) -> tuple[list[int], list[int]]:
    yes_set: set[int] = set()
    no_set: set[int] = set()
    for w in ("Yes", "yes", " Yes", " yes"):
        ids = tok.encode(w, add_special_tokens=False)
        if ids:
            yes_set.add(int(ids[-1]))
    for w in ("No", "no", " No", " no"):
        ids = tok.encode(w, add_special_tokens=False)
        if ids:
            no_set.add(int(ids[-1]))
    overlap = yes_set & no_set
    yes_clean = sorted(yes_set - overlap)
    no_clean = sorted(no_set - overlap)
    if not yes_clean:
        yes_clean = [0]
    if not no_clean:
        no_clean = [1]
    return yes_clean, no_clean


def _sanitize_control_tokens(tok, text: str) -> str:
    """Strip literal special chat-template control tokens from untrusted user queries."""
    s = str(text or "")
    specials = getattr(tok, "all_special_tokens", None) or ()
    for sp in specials:
        if isinstance(sp, str) and len(sp) >= 3 and sp in s:
            s = s.replace(sp, "")
    for common in ("<|im_start|>", "<|im_end|>", "<|eot_id|>", "<start_of_turn>", "<end_of_turn>"):
        if common in s:
            s = s.replace(common, "")
    return s


def _load_hf_model_compat(model_id: str, dtype: torch.dtype, dev: str):
    """Load HF causal or multimodal model across `transformers` <4.56 (`torch_dtype=`) and >=4.56 (`dtype=`),
    streaming straight onto `dev` via `accelerate` when available so 4B models avoid 16-24 GiB CPU RAM spikes.
    """
    from transformers import AutoModelForCausalLM

    has_accel = False
    if dev != "cpu":
        try:
            import accelerate  # noqa: F401

            has_accel = True
        except ImportError:
            has_accel = False

    def _try_load(auto_cls):
        base_kw: dict[str, Any] = {"use_safetensors": True}
        if has_accel:
            base_kw["low_cpu_mem_usage"] = True
            base_kw["device_map"] = {"": dev}
        for d_key in ("dtype", "torch_dtype"):
            try:
                return auto_cls.from_pretrained(model_id, **{d_key: dtype, **base_kw})
            except TypeError:
                if has_accel:
                    try:
                        return auto_cls.from_pretrained(model_id, **{d_key: dtype, "use_safetensors": True})
                    except TypeError:
                        continue
                continue
        return auto_cls.from_pretrained(model_id, torch_dtype=dtype, use_safetensors=True)

    try:
        model = _try_load(AutoModelForCausalLM)
    except (ValueError, KeyError) as exc:
        err_l = str(exc).lower()
        if "qwen3_5" in err_l or "model type" in err_l:
            try:
                from transformers import AutoModelForImageTextToText

                model = _try_load(AutoModelForImageTextToText)
            except Exception as exc2:
                raise RuntimeError(
                    f"Failed to load {model_id!r} ({exc2}). Qwen3.5 / Marlin-4B models require "
                    '`transformers>=5.2.0` and `accelerate>=1.1.0` (`pip install -U "simeron-recall[qwen35]"`).'
                ) from exc2
        else:
            from transformers import AutoModelForImageTextToText

            model = _try_load(AutoModelForImageTextToText)
    return model if has_accel else model.to(dev)


def _model_embed_fingerprint(E_orig: torch.Tensor) -> str:
    """Deterministic cross-dtype fingerprint sampling 32 interior & boundary rows of `E_orig`.
    Rounds rows through BF16 -> canonical little-endian `<f4` so FP16/BF16/FP32 loads of the exact
    same model match reliably, while fine-tuned or different models with equal `(V, D)` fail closed.
    """
    V, d_m = E_orig.shape
    n_samp = min(32, V)
    idxs = np.linspace(0, V - 1, n_samp, dtype=np.int64)
    sample = E_orig[torch.from_numpy(idxs).to(E_orig.device)].detach().to(torch.bfloat16).float().cpu().numpy()
    h = hashlib.blake2b(np.ascontiguousarray(sample, dtype="<f4").tobytes(), digest_size=16).hexdigest()
    return f"v2_V{V}_D{d_m}_{h}"


def _validate_srm_v2_payload(tensors: dict[str, np.ndarray], meta: dict[str, Any]) -> None:
    """Strictly validate untrusted `.srm` v2 header & tensors BEFORE allocating bank/vault/RaBitQ buffers!"""
    try:
        _validate_srm_v2_payload_inner(tensors, meta)
    except SRMSecurityError:
        raise
    except (TypeError, ValueError, KeyError, AttributeError, OverflowError) as exc:
        raise SRMSecurityError(f"Malformed .srm v2 header or tensor schema: {exc}") from exc


def _validate_srm_v2_payload_inner(tensors: dict[str, np.ndarray], meta: dict[str, Any]) -> None:
    if not isinstance(meta, dict):
        raise SRMSecurityError("Invalid .srm metadata root (expected dict).")
    mode = meta.get("mode")
    if mode not in ("documents", "facts"):
        raise SRMSecurityError(f"Invalid .srm mode: {mode!r}")
    backend = str(meta.get("backend", "1bit"))
    if backend not in ("1bit", "zstd"):
        raise SRMSecurityError(f"Invalid .srm backend: {backend!r}")
    raw_n = meta.get("n_records", -1)
    if isinstance(raw_n, bool) or not isinstance(raw_n, int):
        raise SRMSecurityError(f"Invalid n_records type in .srm header: {raw_n!r}")
    n_records = int(raw_n)
    if n_records < 0 or n_records > 50_000_000:
        raise SRMSecurityError(f"Invalid n_records in .srm header: {n_records}")
    if "snapshot_epoch" in meta:
        raw_ep = meta["snapshot_epoch"]
        if isinstance(raw_ep, bool) or not isinstance(raw_ep, int) or raw_ep < 0:
            raise SRMSecurityError(f"Invalid snapshot_epoch in .srm header: {raw_ep!r}")
    if "wal_anchor_hex" in meta:
        wa = meta["wal_anchor_hex"]
        if not isinstance(wa, str) or len(bytes.fromhex(wa)) != 16:
            raise SRMSecurityError("Invalid wal_anchor_hex in .srm header.")
    if "ivf_nlist" in meta and meta["ivf_nlist"] is not None:
        iv_nl = meta["ivf_nlist"]
        if isinstance(iv_nl, bool) or not isinstance(iv_nl, int) or not (0 <= iv_nl <= 65534):
            raise SRMSecurityError(f"Invalid ivf_nlist in .srm header: {iv_nl!r}")
    if "ivf_nprobe" in meta and meta["ivf_nprobe"] is not None:
        iv_np = meta["ivf_nprobe"]
        if isinstance(iv_np, bool) or not isinstance(iv_np, int) or not (1 <= iv_np <= 65534):
            raise SRMSecurityError(f"Invalid ivf_nprobe in .srm header: {iv_np!r}")

    def _odd_factor(val: int) -> int:
        return val // (val & -val)

    if backend == "1bit":
        bsd = meta.get("bank")
        if not isinstance(bsd, dict):
            raise SRMSecurityError("Missing or invalid bank metadata in .srm header.")
        S = int(bsd.get("n_shards", 0))
        d_in = int(bsd.get("d_in", 0))
        d_val = int(bsd.get("d_val", 0))
        key_dim = int(bsd.get("key_dim", 0))
        max_slots = int(bsd.get("max_slots", 0))
        if not (1 <= S <= 100_000):
            raise SRMSecurityError(f"Invalid n_shards={S}")
        if not (32 <= d_in <= 32768 and d_in % 32 == 0 and _odd_factor(d_in) <= 64):
            raise SRMSecurityError(f"Invalid d_in={d_in}")
        if not (2 <= d_val <= 32768 and d_val % 2 == 0 and _odd_factor(d_val) <= 64):
            raise SRMSecurityError(f"Invalid d_val={d_val}")
        if not (8 <= key_dim <= 4096 and key_dim % 8 == 0 and _odd_factor(key_dim) <= 64):
            raise SRMSecurityError(f"Invalid key_dim={key_dim}")
        if not (1 <= max_slots <= 4096):
            raise SRMSecurityError(f"Invalid max_slots={max_slots}")
        if not meta.get("keyed"):
            if "seed" not in bsd or isinstance(bsd["seed"], bool):
                raise SRMSecurityError("Missing or invalid bank.seed in unkeyed .srm header.")
            int(bsd["seed"])
        if "shard_token_counts" in bsd:
            stc = bsd["shard_token_counts"]
            if not isinstance(stc, list) or len(stc) != S or any(isinstance(c, bool) or not isinstance(c, int) or c < 0 for c in stc):
                raise SRMSecurityError("Invalid bank.shard_token_counts in .srm header.")

        for req_k in ("bank.W_packed", "bank.alphas", "bank.shard_ids"):
            if req_k not in tensors:
                raise SRMSecurityError(f"Missing required tensor {req_k!r}")
        wp = tensors["bank.W_packed"]
        al = tensors["bank.alphas"]
        sids = tensors["bank.shard_ids"]
        if wp.dtype != np.int32 or wp.shape != (S, d_in // 32, d_val):
            raise SRMSecurityError(
                f"bank.W_packed mismatch: got {wp.shape} {wp.dtype}, expected {(S, d_in // 32, d_val)} int32"
            )
        if al.dtype != np.float32 or al.shape != (S,) or not np.isfinite(al).all() or (al < 0).any():
            raise SRMSecurityError(f"bank.alphas invalid: {al.shape} {al.dtype}")
        if sids.ndim != 1 or sids.shape[0] != n_records:
            raise SRMSecurityError(f"bank.shard_ids length {sids.shape} != n_records={n_records}")
        if n_records > 0 and (int(sids.min()) < 0 or int(sids.max()) >= S):
            raise SRMSecurityError(f"bank.shard_ids out of range [0, {S})")
    else:
        vmeta = meta.get("vault")
        if not isinstance(vmeta, dict):
            raise SRMSecurityError("Missing or invalid vault metadata in zstd .srm header.")
        codec = str(vmeta.get("codec", ""))
        if codec not in ("zstd", "zlib"):
            raise SRMSecurityError(f"Invalid vault codec: {codec!r}")
        bs = int(vmeta.get("block_size", 0))
        if not (1 <= bs <= 4096):
            raise SRMSecurityError(f"Invalid vault block_size={bs}")
        vn = int(vmeta.get("n_records", -1))
        if vn != n_records:
            raise SRMSecurityError(f"vault n_records {vn} != meta n_records {n_records}")
        expected_buckets = (n_records + bs - 1) // bs if n_records > 0 else 0
        nb = int(vmeta.get("n_buckets", -1))
        if nb != expected_buckets:
            raise SRMSecurityError(f"vault n_buckets {nb} != expected {expected_buckets}")
        key_dim = int(meta.get("key_dim", 0))
        if not (8 <= key_dim <= 4096 and key_dim % 8 == 0 and _odd_factor(key_dim) <= 64):
            raise SRMSecurityError(f"Invalid key_dim={key_dim}")
        max_slots = int(meta.get("max_slots", 320))
        if not (1 <= max_slots <= 8192):
            raise SRMSecurityError(f"Invalid max_slots={max_slots}")
        for req_k in ("vault.blob", "vault.offsets", "vault.versions"):
            if req_k not in tensors:
                raise SRMSecurityError(f"Missing required tensor {req_k!r}")
        vb = tensors["vault.blob"]
        vo = tensors["vault.offsets"]
        vv = tensors["vault.versions"]
        if vb.ndim != 1 or vb.dtype != np.uint8:
            raise SRMSecurityError(f"vault.blob invalid: {vb.shape} {vb.dtype}")
        if vo.ndim != 1 or vo.dtype != np.int64 or vo.shape[0] != nb + 1:
            raise SRMSecurityError(f"vault.offsets invalid: {vo.shape} {vo.dtype}, expected ({nb + 1},) int64")
        if int(vo[0]) != 0 or int(vo[-1]) != int(vb.shape[0]) or (nb > 0 and bool((np.diff(vo) < 0).any())):
            raise SRMSecurityError("vault.offsets out of bounds or non-monotonic")
        if vv.ndim != 1 or vv.dtype != np.uint64 or vv.shape[0] != nb:
            raise SRMSecurityError(f"vault.versions invalid: {vv.shape} {vv.dtype}, expected ({nb},) uint64")

    rq_meta = meta.get("rabitq")
    if n_records > 0 and rq_meta is None:
        raise SRMSecurityError("Missing required rabitq metadata on non-empty checkpoint.")
    if rq_meta is not None:
        if not isinstance(rq_meta, dict):
            raise SRMSecurityError("Invalid rabitq metadata (expected dict).")
        if n_records == 0:
            raise SRMSecurityError("rabitq metadata present on empty (n_records=0) checkpoint.")
        raw_kb = rq_meta.get("key_bits", 0)
        raw_dk = rq_meta.get("d_key", 0)
        if isinstance(raw_kb, bool) or isinstance(raw_dk, bool) or not isinstance(raw_kb, int) or not isinstance(raw_dk, int):
            raise SRMSecurityError(f"Invalid rabitq key_bits/d_key type: {raw_kb!r} / {raw_dk!r}")
        kb = int(raw_kb)
        dk = int(raw_dk)
        if kb not in (1, 2, 4) or dk != key_dim:
            raise SRMSecurityError(f"Invalid rabitq key_bits={kb} / d_key={dk}")
        if "seed" in rq_meta:
            if isinstance(rq_meta["seed"], bool):
                raise SRMSecurityError("Invalid rabitq.seed type.")
            int(rq_meta["seed"])
        if "rerank_k" in rq_meta:
            raw_rk = rq_meta["rerank_k"]
            if isinstance(raw_rk, bool) or not isinstance(raw_rk, int):
                raise SRMSecurityError(f"Invalid rabitq.rerank_k type: {raw_rk!r}")
            rk = int(raw_rk)
            if not (1 <= rk <= 1_000_000):
                raise SRMSecurityError(f"Invalid rabitq.rerank_k={rk}")
        if "rabitq.mu_key" not in tensors or "rabitq.pcs_key" not in tensors:
            raise SRMSecurityError("Missing rabitq.mu_key or rabitq.pcs_key")
        mu = tensors["rabitq.mu_key"]
        pcs = tensors["rabitq.pcs_key"]
        if mu.shape != (dk,) or not np.isfinite(mu).all():
            raise SRMSecurityError(f"Invalid rabitq.mu_key shape/values: {mu.shape}")
        if pcs.ndim != 2 or pcs.shape[1] != dk or pcs.shape[0] > 64 or not np.isfinite(pcs).all():
            raise SRMSecurityError(f"Invalid rabitq.pcs_key shape/values: {pcs.shape}")
        fmt_str = str(rq_meta.get("format", ""))
        if fmt_str not in ("", "exrabitq"):
            raise SRMSecurityError(f"Unsupported rabitq.format={fmt_str!r}")
        is_exrq = fmt_str == "exrabitq"
        if is_exrq:
            if kb not in (1, 4):
                raise SRMSecurityError(f"Invalid exrabitq key_bits={kb} (must be 1 or 4)")
            ps = tensors.get("rabitq.packed_sign")
            bf = tensors.get("rabitq.beta_f16")
            f1 = tensors.get("rabitq.f1b_f16")
            if ps is None or ps.dtype != np.uint8 or ps.shape != (n_records, dk // 8):
                raise SRMSecurityError("Invalid rabitq.packed_sign shape/dtype")
            if bf is None or bf.dtype != np.float16 or bf.shape != (n_records,) or not np.isfinite(bf.astype(np.float32)).all():
                raise SRMSecurityError("Invalid rabitq.beta_f16 shape/dtype")
            if f1 is None or f1.dtype != np.float16 or f1.shape != (n_records,) or not np.isfinite(f1.astype(np.float32)).all():
                raise SRMSecurityError("Invalid rabitq.f1b_f16 shape/dtype")
            if kb == 4:
                f4 = tensors.get("rabitq.f4b_f16")
                if f4 is None or f4.dtype != np.float16 or f4.shape != (n_records,) or not np.isfinite(f4.astype(np.float32)).all():
                    raise SRMSecurityError("Invalid rabitq.f4b_f16 shape/dtype")
                ex3_z = tensors.get("rabitq.packed_ex3_zstd")
                ex3_r = tensors.get("rabitq.packed_ex3")
                ex3_row_bytes = (dk // 8) * 3
                if n_records * ex3_row_bytes > _MAX_RABITQ_ZSTD_BYTES:
                    raise SRMSecurityError("rabitq 4-bit exrabitq size exceeds 4 GiB safety cap.")
                if (ex3_z is not None) == (ex3_r is not None):
                    raise SRMSecurityError("exrabitq 4-bit must include exactly one of rabitq.packed_ex3_zstd or rabitq.packed_ex3")
                if ex3_z is not None:
                    if ex3_z.ndim != 1 or ex3_z.dtype != np.uint8:
                        raise SRMSecurityError("Invalid rabitq.packed_ex3_zstd shape/dtype")
                    validated_c = _validate_ex3_chunk_meta(
                        rq_meta.get("ex3_chunk_rows"),
                        rq_meta.get("ex3_chunk_bytes"),
                        n_ent=n_records,
                        row_bytes=ex3_row_bytes,
                        compressed_nbytes=int(ex3_z.nbytes),
                    )
                    src_mv_v = memoryview(np.ascontiguousarray(ex3_z, dtype=np.uint8).reshape(-1)).cast("B")
                    if validated_c is not None:
                        c_rows_v, c_bytes_v = validated_c
                        s_off_v = 0
                        for rv_v, bv_v in zip(c_rows_v, c_bytes_v):
                            validate_zstd_frames(
                                src_mv_v[s_off_v : s_off_v + bv_v],
                                rv_v * ex3_row_bytes,
                                "rabitq.packed_ex3_zstd",
                                max_frames=1,
                            )
                            s_off_v += bv_v
                    else:
                        validate_zstd_frames(
                            src_mv_v,
                            n_records * ex3_row_bytes,
                            "rabitq.packed_ex3_zstd",
                            max_frames=_MAX_EX3_CHUNKS,
                        )
                else:
                    if rq_meta.get("ex3_chunk_rows") is not None or rq_meta.get("ex3_chunk_bytes") is not None:
                        raise SRMSecurityError("Unexpected ex3_chunk_* metadata alongside uncompressed rabitq.packed_ex3.")
                    if ex3_r is None or ex3_r.dtype != np.uint8 or ex3_r.shape != (n_records, ex3_row_bytes):
                        raise SRMSecurityError("Invalid rabitq.packed_ex3 shape/dtype")
        else:
            if "rabitq.alpha_f16" not in tensors:
                raise SRMSecurityError("Missing rabitq.alpha_f16")
            af = tensors["rabitq.alpha_f16"]
            if af.shape != (n_records,) or not np.isfinite(af.astype(np.float32)).all():
                raise SRMSecurityError(f"Invalid rabitq.alpha_f16: {af.shape}")
            if kb == 4:
                p4 = tensors.get("rabitq.packed_4bit")
                if p4 is None or p4.dtype != np.uint8 or p4.shape != (n_records, dk // 2):
                    raise SRMSecurityError("Invalid rabitq.packed_4bit shape/dtype")
            else:
                ps = tensors.get("rabitq.packed_sign")
                if ps is None or ps.dtype != np.uint8 or ps.shape != (n_records, dk // 8):
                    raise SRMSecurityError("Invalid rabitq.packed_sign shape/dtype")
                if kb == 2:
                    pm = tensors.get("rabitq.packed_mag")
                    if pm is None or pm.dtype != np.uint8 or pm.shape != (n_records, dk // 8):
                        raise SRMSecurityError("Invalid rabitq.packed_mag shape/dtype")
        if "rabitq.erased_mask" in tensors:
            er_t = tensors["rabitq.erased_mask"]
            if (
                not isinstance(er_t, np.ndarray)
                or er_t.ndim != 1
                or er_t.shape != (n_records,)
                or er_t.dtype not in (np.uint8, np.bool_)
                or (er_t.size > 0 and bool(np.any(er_t.view(np.uint8) > 1)))
            ):
                raise SRMSecurityError("Invalid rabitq.erased_mask shape/dtype/values")
        for tk in ("tau_hi", "tau_lo", "delta_gap"):
            if not math.isfinite(float(rq_meta.get(tk, float("nan")))):
                raise SRMSecurityError(f"Non-finite rabitq.{tk}")
        has_ivf_c = "rabitq.ivf_centroids_f16" in tensors
        has_ivf_d = "rabitq.ivf_doc_clusters" in tensors
        ivf_meta = rq_meta.get("ivf")
        if has_ivf_c or has_ivf_d or (ivf_meta is not None):
            all_zero_ivf = isinstance(ivf_meta, dict) and bool(ivf_meta.get("all_cluster_zero", False))
            if not (has_ivf_c and isinstance(ivf_meta, dict) and (has_ivf_d or all_zero_ivf)):
                raise SRMSecurityError("Incomplete rabitq IVF metadata/tensors in .srm checkpoint.")
            raw_k = ivf_meta.get("nlist")
            raw_p = ivf_meta.get("nprobe")
            if isinstance(raw_k, bool) or not isinstance(raw_k, int) or not (1 <= raw_k <= 65534):
                raise SRMSecurityError(f"Invalid rabitq.ivf.nlist={raw_k!r}")
            if all_zero_ivf and raw_k != 1:
                raise SRMSecurityError(f"rabitq.ivf.all_cluster_zero requires nlist=1, got {raw_k}")
            if isinstance(raw_p, bool) or not isinstance(raw_p, int) or not (1 <= raw_p <= raw_k):
                raise SRMSecurityError(f"Invalid rabitq.ivf.nprobe={raw_p!r}")
            if "seed" in ivf_meta and (isinstance(ivf_meta["seed"], bool) or not isinstance(ivf_meta["seed"], int)):
                raise SRMSecurityError("Invalid rabitq.ivf.seed type.")
            ivf_c = tensors["rabitq.ivf_centroids_f16"]
            if ivf_c.dtype != np.float16 or ivf_c.shape != (raw_k, dk) or not np.isfinite(ivf_c.astype(np.float32)).all():
                raise SRMSecurityError(f"Invalid rabitq.ivf_centroids_f16: {ivf_c.shape} {ivf_c.dtype}")
            if has_ivf_d:
                ivf_d = tensors["rabitq.ivf_doc_clusters"]
                if ivf_d.dtype != np.uint16 or ivf_d.shape != (n_records,):
                    raise SRMSecurityError(f"Invalid rabitq.ivf_doc_clusters: {ivf_d.shape} {ivf_d.dtype}")
                if ivf_d.size > 0 and bool(((ivf_d >= raw_k) & (ivf_d != 0xFFFF)).any()):
                    raise SRMSecurityError("Out-of-bounds cluster ID in rabitq.ivf_doc_clusters")
    elif ("rabitq.ivf_centroids_f16" in tensors) or ("rabitq.ivf_doc_clusters" in tensors):
        raise SRMSecurityError("rabitq.ivf_* tensors present without rabitq metadata.")

    lex_meta = meta.get("lexbloom")
    kbm25_meta = meta.get("kbm25")
    if n_records > 0 and mode == "documents" and lex_meta is None and kbm25_meta is None:
        raise SRMSecurityError("Missing required lexbloom or kbm25 metadata on non-empty documents checkpoint.")
    if lex_meta is not None:
        if not isinstance(lex_meta, dict):
            raise SRMSecurityError("Invalid lexbloom metadata (expected dict).")
        nb = int(lex_meta.get("n_bits", 0))
        if nb not in (256, 512, 1024, 2048):
            raise SRMSecurityError(f"Invalid lexbloom.n_bits={nb}")
        if "salt_hex" in lex_meta:
            if not isinstance(lex_meta["salt_hex"], str):
                raise SRMSecurityError("Invalid lexbloom.salt_hex type.")
            bytes.fromhex(lex_meta["salt_hex"])
        lz = tensors.get("lexbloom.bitsliced_zstd")
        lp = tensors.get("lexbloom.packed")
        if lz is not None:
            if lz.ndim != 1 or lz.dtype != np.uint8:
                raise SRMSecurityError("Invalid lexbloom.bitsliced_zstd shape/dtype")
        elif lp is None or lp.dtype != np.uint8 or lp.shape != (n_records, nb // 8):
            raise SRMSecurityError("Invalid lexbloom.packed shape/dtype")
    if kbm25_meta is not None:
        if not isinstance(kbm25_meta, dict):
            raise SRMSecurityError("Invalid kbm25 metadata (expected dict).")
        if "salt_hex" in kbm25_meta:
            if not isinstance(kbm25_meta["salt_hex"], str):
                raise SRMSecurityError("Invalid kbm25.salt_hex type.")
            bytes.fromhex(kbm25_meta["salt_hex"])
        th = tensors.get("kbm25.term_hashes")
        to = tensors.get("kbm25.term_offsets")
        tdf = tensors.get("kbm25.term_df")
        dl = tensors.get("kbm25.dl_u16")
        if (
            th is None or th.ndim != 1 or th.dtype != np.uint64
            or to is None or to.ndim != 1 or to.dtype != np.uint64 or to.shape[0] != th.shape[0] + 1
            or tdf is None or tdf.ndim != 1 or tdf.dtype != np.uint32 or tdf.shape[0] != th.shape[0]
            or dl is None or dl.ndim != 1 or dl.dtype != np.uint16 or dl.shape[0] != n_records
        ):
            raise SRMSecurityError("Invalid kbm25 tensor shapes/dtypes")
        pz = tensors.get("kbm25.postings_zstd")
        pr = tensors.get("kbm25.postings")
        if (pz is not None) == (pr is not None):
            raise SRMSecurityError("kbm25 must include exactly one of kbm25.postings or kbm25.postings_zstd")
        if pz is not None:
            if pz.ndim != 1 or pz.dtype != np.uint8:
                raise SRMSecurityError("Invalid kbm25.postings_zstd shape/dtype")
        elif pr is None or pr.ndim != 1 or pr.dtype != np.uint8:
            raise SRMSecurityError("Invalid kbm25.postings shape/dtype")
        if "kbm25.erased_mask" in tensors:
            kem = tensors["kbm25.erased_mask"]
            if kem.ndim != 1 or kem.dtype != np.uint8 or kem.shape != (n_records,):
                raise SRMSecurityError("Invalid kbm25.erased_mask shape/dtype")
            if kem.size > 0 and bool(np.any(kem > 1)):
                raise SRMSecurityError("kbm25.erased_mask must contain binary {0, 1} values")
            kem_b = kem.astype(bool)
            n_kem = int(np.count_nonzero(kem_b))
            if "n_live" in kbm25_meta:
                nl_v = kbm25_meta["n_live"]
                if isinstance(nl_v, bool) or not isinstance(nl_v, int) or (n_records - n_kem) != nl_v:
                    raise SRMSecurityError("kbm25.erased_mask inconsistent with kbm25.n_live")
            if n_kem > 0 and bool(np.any(dl[kem_b] != 0)):
                raise SRMSecurityError("kbm25.erased_mask marks a row with non-zero dl_u16")
        elif "n_live" in kbm25_meta:
            nl_v = kbm25_meta["n_live"]
            if isinstance(nl_v, bool) or not isinstance(nl_v, int) or nl_v < 0 or nl_v > n_records:
                raise SRMSecurityError(f"Invalid kbm25.n_live: {nl_v!r}")
            if (n_records - nl_v) > int(np.count_nonzero(dl == 0)):
                raise SRMSecurityError("kbm25.n_live implies more erased rows than zero-length dl_u16 rows")
        for fk in ("k1", "b", "avgdl"):
            if fk in kbm25_meta:
                fv_raw = kbm25_meta[fk]
                if isinstance(fv_raw, bool):
                    raise SRMSecurityError(f"Invalid kbm25.{fk} type (bool)")
                try:
                    fv = float(fv_raw)
                except (TypeError, ValueError) as exc:
                    raise SRMSecurityError(f"Invalid kbm25.{fk}: {fv_raw!r}") from exc
                if not math.isfinite(fv):
                    raise SRMSecurityError(f"Non-finite kbm25.{fk}")
                if fk == "k1" and fv < 0.0:
                    raise SRMSecurityError(f"Invalid kbm25.k1={fv}")
                if fk == "b" and not (0.0 <= fv <= 1.0):
                    raise SRMSecurityError(f"Invalid kbm25.b={fv}")
                if fk == "avgdl" and fv <= 0.0:
                    raise SRMSecurityError(f"Invalid kbm25.avgdl={fv}")

    if "meta.active" in tensors and (tensors["meta.active"].shape != (n_records,) or tensors["meta.active"].dtype != np.uint8):
        raise SRMSecurityError("meta.active shape/dtype mismatch")
    mcols = meta.get("metadata_cols")
    if mcols is None:
        mcols = []
    if not isinstance(mcols, list) or len(mcols) > 256:
        raise SRMSecurityError("Invalid metadata_cols list or column count exceeds 256.")
    for col_name in mcols:
        if not isinstance(col_name, str) or not col_name:
            raise SRMSecurityError(f"Invalid metadata column name: {col_name!r}")
        tk = f"meta.col.{col_name}"
        if tk in tensors and (tensors[tk].shape != (n_records,) or tensors[tk].dtype != np.int64):
            raise SRMSecurityError(f"{tk} shape/dtype mismatch")
    if "tombstones" in tensors:
        tb = tensors["tombstones"]
        if tb.ndim != 1 or not np.issubdtype(tb.dtype, np.integer) or (tb.size > 0 and (int(tb.min()) < 0 or int(tb.max()) >= n_records)):
            raise SRMSecurityError("tombstones invalid dtype or out of bounds [0, n_records)")


class RecallMemory:
    """Drop-in dual-plane memory for any open-weight Hugging Face LLM (v1.0.0).

    Supports two pluggable payload backends behind the exact same `ConformalRaBitQ` +
    `ZeroPlaintextLexBloom` + `ColumnarMetadataStore` + native LLM Self-Reranking stack:
      - `backend="zstd"` (default): Lossless, model-agnostic bucketed Zstd + per-bucket AES-256-GCM
        vault (`EncryptedZstdVault`). Packs 50K passages into ~23–42 MiB (2.6–4.7x smaller than
        1-bit neural superposition), works across any LLM family without re-packing, and supports
        <0.1 ms in-place edits and exact 0.000 KL erasure with 0 bytes of FP32 accumulator RAM.
      - `backend="1bit"`: Parametric 1-bit Bussgang neural superposition bank (`Packed1BitBank`)
        storing token representations directly inside wide 1-bit Hadamard weight shards.

    Two unified modes:
      - `mode="documents"`: Full-document dual-plane memory (`RaBitQ + LexBloom-1024`) with
        Layer-0 continuous injection & native LLM Self-Reranking (0 extra reranker weights).
      - `mode="facts"`: High-capacity atomic fact store (`RaBitQ-1bit` conformal gating +
        direct Tier-1 lookup with optional Tier-2 Layer-0 verification).
    """

    def __init__(
        self,
        model,
        tokenizer,
        embedder: Callable[[list[str]], torch.Tensor],
        key_dim: int = 1024,
        mode: str = "documents",
        backend: str = "zstd",
        n_shards: int = 4,
        d_in: int = 4096,
        d_val: int = 3072,
        max_slots: int | None = None,
        key_bits: int | None = None,
        lexbloom_bits: int = 1024,
        zstd_block_size: int | None = None,
        zstd_level: int = 9,
        device: str | None = None,
        editable: bool = True,
        two_tier: bool = False,
        auto_grow: bool = True,
        max_tokens_per_shard: int = 115_000,
        use_orthogonal_keys: bool | None = None,
        seed: int = 42,
        ortho_key_seed: int = 202601,
        rabitq_seed: int = 777,
        lexbloom_salt: bytes | None = None,
        secret_key: bytes | str | None = None,
        ivf_nlist: int | None = None,
        ivf_nprobe: int | None = None,
        _skip_bank_init: bool = False,
        _file_salt: bytes | None = None,
    ):
        assert mode in ("documents", "facts")
        if backend not in ("zstd", "1bit"):
            raise ValueError(f"Unsupported backend {backend!r}; expected 'zstd' or '1bit'.")
        self.model = model
        self.tok = tokenizer
        self.embedder = embedder
        self.key_dim = int(key_dim)
        self.mode = mode
        self.backend = str(backend)
        self.two_tier = bool(two_tier and mode == "facts")
        self.use_orthogonal_keys = bool(use_orthogonal_keys if use_orthogonal_keys is not None else (mode == "documents"))
        self.n_shards = int(n_shards)
        self.d_in = int(d_in)
        self.d_val = int(d_val)
        default_slots = 320 if mode == "documents" else (40 if self.two_tier else 12)
        self.max_slots = int(max_slots if max_slots is not None else default_slots)
        self.key_bits = int(key_bits if key_bits is not None else (4 if mode == "documents" else 1))
        self.lexbloom_bits = int(lexbloom_bits)
        self.zstd_block_size = int(zstd_block_size if zstd_block_size is not None else (32 if mode == "documents" else 64))
        self.zstd_level = int(zstd_level)
        self.editable = bool(editable)
        self.auto_grow = bool(auto_grow)
        self.max_tokens_per_shard = int(max_tokens_per_shard)
        self._ivf_nlist = ivf_nlist
        self._ivf_nprobe = ivf_nprobe

        if secret_key is not None:
            self._file_salt: bytes | None = (
                bytes(_file_salt) if _file_salt is not None else (None if _skip_bank_init else os.urandom(16))
            )
            derived = derive_secret_params(secret_key, file_salt=self._file_salt)
            self._is_keyed = True
            self._key_check: str | None = str(derived["key_check"])
            self.seed = int(derived["bank_seed"])
            self.ortho_key_seed = int(derived["ortho_key_seed"])
            self._rabitq_seed = int(derived["rabitq_seed"])
            self._lexbloom_salt = bytes(derived["lexbloom_salt"])
            self._vault_aead_key: bytes | None = bytes(derived["vault_aead_key"])
            self._meta_salt: bytes | None = bytes(derived["meta_salt"])
            self._tier2_mac_key: bytes | None = bytes(derived["tier2_mac_key"])
        else:
            self._file_salt = None
            self._is_keyed = False
            self._key_check = None
            self.seed = int(seed)
            self.ortho_key_seed = int(ortho_key_seed)
            self._rabitq_seed = int(rabitq_seed)
            self._lexbloom_salt = bytes(lexbloom_salt) if lexbloom_salt is not None else b"simeron-lexbloom-v4"
            self._vault_aead_key = None
            self._meta_salt = None
            self._tier2_mac_key = None

        if device is not None:
            self.dev = torch.device(device)
        elif torch.cuda.is_available():
            self.dev = torch.device("cuda")
        elif torch.backends.mps.is_available():
            self.dev = torch.device("mps")
        else:
            self.dev = torch.device("cpu")

        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token

        E_orig_raw = self.model.get_input_embeddings().weight.detach()
        self.model_dtype = E_orig_raw.dtype
        self.serve_dtype = best_cuda_low_dtype(self.dev)
        if E_orig_raw.device == self.dev and E_orig_raw.dtype == self.serve_dtype and E_orig_raw.is_contiguous():
            self.E_orig = E_orig_raw
        else:
            self.E_orig = E_orig_raw.to(device=self.dev, dtype=self.serve_dtype).contiguous()
        self._embed_fingerprint = _model_embed_fingerprint(E_orig_raw)
        self.E_proto: torch.Tensor | None = (
            build_zca_rff_prototypes(self.E_orig, d_val=self.d_val, seed=12345) if self.backend == "1bit" else None
        )
        self._prompt_emb_cache: dict[str, torch.Tensor] = {}

        if _skip_bank_init:
            self.bank: Packed1BitBank | None = None
            self.vault: EncryptedZstdVault | None = None
        elif self.backend == "1bit":
            self.bank = Packed1BitBank(
                d_in=self.d_in,
                d_val=self.d_val,
                key_dim=self.key_dim,
                n_shards=self.n_shards,
                max_slots=self.max_slots,
                seed=self.seed,
                device=str(self.dev),
                keep_accum="cpu" if editable else "none",
                auto_grow=self.auto_grow,
                max_tokens_per_shard=self.max_tokens_per_shard,
            )
            self.vault = None
        else:
            self.bank = None
            self.vault = EncryptedZstdVault(
                block_size=self.zstd_block_size,
                zstd_level=self.zstd_level,
                aead_key=self._vault_aead_key,
            )
        self.rabitq: ConformalRaBitQ | None = None
        self.kbm25: KeyedBM25 | None = None
        self.lexbloom: ZeroPlaintextLexBloom | None = (
            ZeroPlaintextLexBloom(n_bits=self.lexbloom_bits, salt=self._lexbloom_salt, device=str(self.dev))
            if (mode == "documents" and not _skip_bank_init)
            else None
        )
        self.metadata = ColumnarMetadataStore(str_salt=self._meta_salt)
        self.tombstones: set[int] = set()
        self.n_records = 0
        self._conformal_calibrated = False

    @classmethod
    def from_pretrained(
        cls,
        model_id: str,
        mode: str = "documents",
        backend: str = "zstd",
        embedder_id: str = "BAAI/bge-large-en-v1.5",
        device: str | None = None,
        n_shards: int = 4,
        editable: bool = True,
        **kwargs,
    ) -> "RecallMemory":
        from transformers import AutoTokenizer

        if device is not None:
            dev = device
        elif torch.cuda.is_available():
            dev = "cuda"
        elif torch.backends.mps.is_available():
            dev = "mps"
        else:
            dev = "cpu"
        dtype = best_cuda_low_dtype(dev)
        tok = AutoTokenizer.from_pretrained(model_id)
        model = _load_hf_model_compat(model_id, dtype=dtype, dev=dev)
        model.eval()
        embedder = _FrozenBGEEmbedder(embedder_id, device=dev)
        return cls(
            model=model,
            tokenizer=tok,
            embedder=embedder,
            key_dim=embedder.dim,
            mode=mode,
            backend=backend,
            n_shards=n_shards,
            device=dev,
            editable=editable,
            **kwargs,
        )

    @classmethod
    def load_pretrained(
        cls,
        path: str | pathlib.Path,
        model_id: str,
        *,
        embedder_id: str | None = None,
        device: str | None = None,
        passphrase: str | bytes | None = None,
        secret_key: bytes | str | None = None,
        strict_model_check: bool = True,
        editable_new_shards: bool = True,
        trust_remote_code: bool = False,
        allow_arbitrary_embedder: bool = False,
        recover_torn_tail: bool = False,
        expected_tip_hash: str | None = None,
    ) -> "RecallMemory":
        """One-line helper: load a pretrained HF LLM + embedder and attach a `.srm` v2 checkpoint."""
        from transformers import AutoTokenizer

        dev = device or ("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
        # Authenticate and validate the .srm v2 base + WAL BEFORE downloading multi-GB HF models or embedders!
        fmt_hdr, tensors_hdr, meta_hdr, env_hdr = load_srm_v2(
            path,
            passphrase=passphrase,
            allow_unsafe_legacy_pickle=False,
            return_envelope=True,
            recover_torn_tail=recover_torn_tail,
        )
        try:
            if fmt_hdr != "v2" or not isinstance(meta_hdr, dict):
                raise SRMSecurityError("RecallMemory.load_pretrained only supports zero-pickle .srm v2 checkpoints.")
            derived_hdr = None
            if meta_hdr.get("keyed"):
                if secret_key is None:
                    raise SRMSecurityError(
                        "This .srm checkpoint was saved with a secret_key. Pass `secret_key=...` to load_pretrained()."
                    )
                fs_hex = meta_hdr.get("file_salt_hex")
                fs_bytes = None
                if fs_hex is not None:
                    try:
                        fs_bytes = bytes.fromhex(str(fs_hex))
                    except ValueError as exc:
                        raise SRMSecurityError("Malformed file_salt_hex in .srm header.") from exc
                derived_hdr = derive_secret_params(secret_key, file_salt=fs_bytes)
                if not verify_key_check_tag(derived_hdr["key_check"], meta_hdr.get("key_check") or ""):
                    raise SRMSecurityError("Invalid secret_key or missing key_check for keyed .srm checkpoint.")
                if not verify_srm_v2_mac(
                    derived_hdr["tier2_mac_key"], tensors_hdr, env_hdr.get("srm_meta_json"), env_hdr.get("srm_mac")
                ):
                    raise SRMSecurityError("Tier-2 manifest MAC verification failed: .srm checkpoint was tampered with.")
            elif secret_key is not None:
                raise SRMSecurityError("This .srm checkpoint was saved unkeyed; omit secret_key when loading.")
            _validate_srm_v2_payload(tensors_hdr, meta_hdr)

            wal_enc_k, wal_imk, wal_sec_flags = derive_wal_keys(
                scrypt_key=env_hdr.get("scrypt_key"),
                t2_wal_enc_key=derived_hdr["wal_enc_key"] if derived_hdr is not None else None,
                t2_wal_inner_mac_key=derived_hdr["wal_inner_mac_key"] if derived_hdr is not None else None,
                file_anchor_salt=env_hdr["file_anchor_salt"],
                snapshot_epoch=int(env_hdr["snapshot_epoch"]),
            )
            wal_res_hdr = read_wal_frames(
                path,
                start_offset=int(env_hdr["base_end"]),
                file_size=int(env_hdr["file_size"]),
                file_anchor_salt=env_hdr["file_anchor_salt"],
                snapshot_epoch=int(env_hdr["snapshot_epoch"]),
                base_h0=env_hdr["base_h0"],
                wal_enc_key=wal_enc_k,
                inner_t2_mac_key=wal_imk,
                expected_security_flags=wal_sec_flags,
                recover_torn_tail=recover_torn_tail,
                expected_tip_hash=expected_tip_hash,
            )
            if wal_res_hdr.frame_count > 0 and str(meta_hdr.get("backend", "1bit")) != "zstd":
                raise SRMSecurityError("Encrypted WAL frames are only supported on backend='zstd' checkpoints.")
        finally:
            zero_bytearray(env_hdr.get("scrypt_key"))

        saved_kdim = meta_hdr.get("key_dim")
        if saved_kdim is None and isinstance(meta_hdr.get("bank"), dict):
            saved_kdim = meta_hdr["bank"].get("key_dim")
        if embedder_id is None:
            embedder_id = str(meta_hdr.get("embedder_id") or "BAAI/bge-large-en-v1.5")
            if (not allow_arbitrary_embedder) and embedder_id not in SAFE_EMBEDDER_ALLOWLIST:
                raise SRMSecurityError(
                    f"Refusing to auto-download untrusted embedder_id {embedder_id!r} from .srm header. "
                    "Pass `embedder_id=...` explicitly or `allow_arbitrary_embedder=True`."
                )
        dtype = best_cuda_low_dtype(dev)
        tok = AutoTokenizer.from_pretrained(model_id)
        model = _load_hf_model_compat(model_id, dtype=dtype, dev=dev)
        model.eval()
        embedder = _FrozenBGEEmbedder(
            embedder_id,
            device=dev,
            truncate_dim=int(saved_kdim) if saved_kdim is not None else None,
            trust_remote_code=trust_remote_code,
        )
        return cls.load(
            path,
            model=model,
            tokenizer=tok,
            embedder=embedder,
            device=dev,
            passphrase=passphrase,
            secret_key=secret_key,
            strict_model_check=strict_model_check,
            editable_new_shards=editable_new_shards,
            recover_torn_tail=recover_torn_tail,
            expected_tip_hash=expected_tip_hash,
        )

    def _cached_tok_emb(self, text: str) -> torch.Tensor:
        emb = self._prompt_emb_cache.get(text)
        if emb is None:
            ids = self.tok.encode(text, add_special_tokens=False)
            emb = self.E_orig[torch.tensor(ids, dtype=torch.long, device=self.dev)]
            if len(self._prompt_emb_cache) < 256:
                self._prompt_emb_cache[text] = emb
        return emb

    def _encode_payload_tokens(self, payload_text: str) -> list[int]:
        eos_id = int(self.tok.eos_token_id)
        clean_txt = _sanitize_control_tokens(self.tok, payload_text)
        if self.mode == "facts" and not self.two_tier:
            ids = self.tok.encode(clean_txt.strip(), add_special_tokens=False)[: self.max_slots - 1]
        else:
            ids = _tokenize_after_anchor(self.tok, "[1]", clean_txt, self.max_slots - 1)
        return ids + [eos_id]

    def _format_chat(self, sys_msg: str, user_msg: str) -> str:
        """Chat-template wrapper resilient across Qwen3.5, Qwen2.5, Llama-3.1, Mistral, and Gemma."""
        if hasattr(self.tok, "apply_chat_template") and getattr(self.tok, "chat_template", None):
            msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]
            try:
                return self.tok.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                try:
                    return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                except Exception:
                    pass
            except Exception:
                pass
            merged = [{"role": "user", "content": f"{sys_msg}\n\n{user_msg}"}]
            try:
                return self.tok.apply_chat_template(
                    merged, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                try:
                    return self.tok.apply_chat_template(merged, tokenize=False, add_generation_prompt=True)
                except Exception:
                    pass
            except Exception:
                pass
        return f"{sys_msg}\n\n{user_msg}\n"

    def _validate_record_id(self, record_id: int) -> int:
        rid = int(record_id)
        if rid < 0 or rid >= self.n_records:
            raise IndexError(f"record_id {rid} out of range [0, {self.n_records})")
        return rid

    def _bank_anchors(self, idxs: np.ndarray) -> torch.Tensor:
        if self.use_orthogonal_keys:
            return make_orthogonal_bank_keys(idxs, key_dim=self.key_dim, seed=self.ortho_key_seed)
        assert self.rabitq is not None
        return self.rabitq.get_canonical_anchors(idxs)

    def _eval_active_mask(self, where: dict[str, Any] | None = None) -> np.ndarray | None:
        return self.metadata.eval_mask(where=where, tombstones=self.tombstones)

    def add(
        self,
        items: list[str] | list[tuple[str, str]],
        metadata: list[dict[str, int | bool]] | None = None,
    ) -> list[int]:
        """Atomically write documents (`list[str]`) or facts (`list[(question, answer)]`) into 1-bit neural weights.
        Pre-validates items, metadata, embedder dimensions, and target shard writability BEFORE mutating any plane!
        """
        if not items:
            return []

        # 1. Pre-flight validation (100% atomic: zero state mutation on error!)
        if self.mode == "facts":
            keys_txt: list[str] = []
            vals_txt: list[str] = []
            for idx_i, pair in enumerate(items):
                if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                    raise TypeError(
                        f"mode='facts' requires (question, answer) 2-tuples; item {idx_i} got {type(pair).__name__}: {pair!r}"
                    )
                q_s, a_s = str(pair[0]), str(pair[1])
                keys_txt.append(q_s)
                vals_txt.append(f"{a_s.strip()} | {q_s.strip()}" if self.two_tier else a_s)
        else:
            keys_txt = [str(x) for x in items]
            vals_txt = keys_txt

        self.metadata.validate_batch(len(items), metadata=metadata)
        if self.backend == "zstd":
            for v_s in vals_txt:
                v_s.encode("utf-8")
        if self.backend == "1bit":
            assert self.bank is not None
            self.bank.check_can_append(len(items))

        raw_keys = self.embedder(keys_txt)
        if raw_keys.shape[-1] != self.key_dim:
            raise ValueError(
                f"Embedder output dim ({raw_keys.shape[-1]}) does not match RecallMemory key_dim ({self.key_dim})."
            )

        # 2. Commit across all planes cleanly
        start_id = self.n_records
        if self.rabitq is None:
            if self.mode == "documents":
                mu = torch.zeros(self.key_dim, dtype=torch.float32)
                pcs = torch.zeros((0, self.key_dim), dtype=torch.float32)
            else:
                k_rem = min(3, max(0, len(keys_txt) - 5))
                mu, pcs = fit_abtt(raw_keys[: min(len(keys_txt), 20_000)], k_remove=k_rem)
            self.rabitq = ConformalRaBitQ(
                mu,
                pcs,
                d_key=self.key_dim,
                key_bits=self.key_bits,
                seed=self._rabitq_seed,
                device=str(self.dev),
                ivf_nlist=self._ivf_nlist,
                ivf_nprobe=self._ivf_nprobe,
            )

        u_canon = _rabitq_add_batch(
            self.rabitq,
            raw_keys,
            return_anchors=(self.backend == "1bit" and not self.use_orthogonal_keys),
        )
        if self.mode == "facts" and not self._conformal_calibrated and len(keys_txt) >= 10:
            self.rabitq.calibrate_conformal(raw_keys, start_id=start_id)
            self._conformal_calibrated = True
        if self.kbm25 is not None:
            self.kbm25.add_batch(keys_txt)
        if self.lexbloom is not None:
            self.lexbloom.add_batch(keys_txt)

        ids = list(range(start_id, start_id + len(items)))
        if self.backend == "1bit":
            assert self.bank is not None and self.E_proto is not None
            u_write = (
                make_orthogonal_bank_keys(ids, key_dim=self.key_dim, seed=self.ortho_key_seed)
                if self.use_orthogonal_keys
                else u_canon
            )
            tok_lists = [self._encode_payload_tokens(v) for v in vals_txt]
            self.bank.write_tokens_batch(ids, u_write, tok_lists, self.E_proto, sign=+1.0, repack=True)
        else:
            assert self.vault is not None
            self.vault.add_batch(vals_txt)
        self.metadata.add_batch(len(items), metadata=metadata)
        self.n_records += len(items)
        return ids

    def add_documents(
        self,
        documents: list[str],
        metadata: list[dict[str, int | bool | str]] | None = None,
        *,
        chunk_size: int = 280,
        chunk_overlap: int = 40,
    ) -> list[int]:
        """Auto-chunk long documents on paragraph/sentence boundaries and add them atomically."""
        chunks, chunk_meta = chunk_documents(
            documents, metadata=metadata, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        return self.add(chunks, metadata=chunk_meta)

    def security_report(self) -> dict[str, Any]:
        """Return an explicit, cryptographically honest summary of encryption & threat boundaries."""
        vault_enc = bool(self.backend == "zstd" and self.vault is not None and self.vault.encrypted)
        if self.backend == "zstd":
            enc_desc = (
                "Per-file + per-bucket AES-256-GCM AEAD + Tier-2 BLAKE2b-256 manifest MAC (passphrase wraps whole file in SRM2ENC)"
                if vault_enc
                else "None (zstd compressed only; pass secret_key and/or passphrase to encrypt at rest)"
            )
            protects = [
                "plaintext scraping and raw file-theft reads (when secret_key or passphrase is set)",
                "bucket swap, cross-file splicing, selective per-bucket rollback, and header/index tampering (Tier-2 manifest MAC; whole-file snapshot rollback requires external version pinning)",
                "unauthenticated LexBloom dictionary probing (when secret_key is set)",
                "pickle deserialization RCE (zero-pickle safetensors v2)",
            ]
        else:
            enc_desc = (
                "Keyed seed omission + Tier-2 BLAKE2b-256 manifest MAC (1-bit weights are NOT AEAD-encrypted without passphrase)"
                if self._is_keyed
                else "None (unkeyed 1-bit weights; pass passphrase on save() for AES-256-GCM encryption at rest)"
            )
            protects = [
                "header and tensor tampering (when secret_key Tier-2 MAC or passphrase SRM2ENC is set)",
                "unauthenticated LexBloom dictionary probing (when secret_key is set)",
                "pickle deserialization RCE (zero-pickle safetensors v2)",
            ]
        return {
            "backend": self.backend,
            "n_records": self.n_records,
            "active_records": self.n_records - len(self.tombstones),
            "payload_encrypted_at_rest": vault_enc,
            "keyed_blind_index": bool(self._is_keyed),
            "default_file_encryption": enc_desc,
            "zero_pickle_safetensors": True,
            "threat_model": {
                "protects_against": protects,
                "does_not_protect_against": [
                    "query-access pattern observation (not ORAM)",
                    "approximate pairwise vector geometry (r = 0.9917) and rotated IVF cluster centroids/assignments in Tier 2 (add passphrase for Tier 3)",
                    (
                        "frequency and co-occurrence analysis on deterministic keyed KeyedBM25 per-term df/postings, LexBloom bit densities, or hashed string metadata equality in Tier 2 (add passphrase for Tier 3)"
                        if self.kbm25 is not None
                        else "frequency analysis on deterministic keyed LexBloom bit densities or hashed string metadata equality"
                    ),
                    "compress-then-encrypt cross-slot length leakage inside shared zstd buckets",
                    "unencrypted decompression/demodulation if saved without secret_key and passphrase",
                ],
            },
        }

    def _decode_layer0_embeddings(self, u_anchors: torch.Tensor, idxs_np: np.ndarray) -> list[torch.Tensor]:
        """Return per-record Layer-0 embedding sequences from either the 1-bit bank or the zstd vault."""
        eos_id = int(self.tok.eos_token_id)
        if self.backend == "1bit":
            assert self.bank is not None and self.E_proto is not None
            return self.bank.demodulate_layer0_embeddings(
                u_anchors, torch.from_numpy(idxs_np), self.E_proto, self.E_orig, eos_id=eos_id
            )
        assert self.vault is not None
        texts = self.vault.get_batch(idxs_np)
        out: list[torch.Tensor] = []
        # EncryptedZstdVault stores full unclipped UTF-8 documents (no 320-slot positional table);
        # allow up to 2,048 tokens per retrieved passage in documents mode so long chunks are never truncated.
        tok_cap = max(self.max_slots - 1, 2048) if self.mode == "documents" else (self.max_slots - 1)
        for txt in texts:
            clean_txt = _sanitize_control_tokens(self.tok, txt)
            ids = _tokenize_after_anchor(self.tok, "[1]", clean_txt, tok_cap)
            if ids:
                out.append(self.E_orig[torch.tensor(ids, dtype=torch.long, device=self.dev)])
            else:
                out.append(torch.zeros((0, self.E_orig.shape[1]), dtype=self.serve_dtype, device=self.dev))
        return out

    def _decode_fact_answers(self, u_anchors: torch.Tensor, idxs_np: np.ndarray) -> list[str]:
        """Decode exact fact answers for Tier-1 hits from either the 1-bit bank or the zstd vault."""
        if self.backend == "1bit":
            assert self.bank is not None and self.E_proto is not None
            eos_id = int(self.tok.eos_token_id)
            sep_tok_id = _get_pipe_sep_token_id(self.tok) if self.two_tier else -1
            tids_list = self.bank.decode_token_ids(u_anchors, torch.from_numpy(idxs_np), self.E_proto, eos_id=eos_id)
            answers: list[str] = []
            for tids in tids_list:
                if sep_tok_id >= 0 and sep_tok_id in tids:
                    tids = tids[: tids.index(sep_tok_id)]
                ans = self.tok.decode(tids, skip_special_tokens=True).strip()
                if self.two_tier and "|" in ans:
                    ans = ans.split("|", 1)[0].strip()
                answers.append(ans)
            return answers
        assert self.vault is not None
        raw_vals = self.vault.get_batch(idxs_np)
        out: list[str] = []
        for val in raw_vals:
            ans = val.split("|", 1)[0].strip() if (self.two_tier and "|" in val) else val.strip()
            out.append(ans)
        return out

    def update(
        self,
        record_id: int,
        new_or_old_content: str | tuple[str, str],
        new_content: str | tuple[str, str] | None = None,
        metadata: dict[str, int | bool] | None = None,
    ) -> None:
        """Atomic in-place overwrite across payload store + RaBitQ + LexBloom + metadata.

        Supports BOTH:
          - Zero-old-text 2-arg form: `mem.update(rid, new_text)`
          - Explicit 3-arg form: `mem.update(rid, old_text, new_text)` (backward-compatible)
        In `backend="zstd"`, updates work even after `RecallMemory.load()` with 0 accumulator RAM (<0.1 ms).
        In `mode="facts"`, pass `(question, new_answer)` to re-key or resurrect a deleted record;
        a bare `new_answer` string updates the answer in place (automatically preserving `| {question}`
        when `two_tier=True`!).
        """
        rid = self._validate_record_id(record_id)
        assert self.rabitq is not None, "Call .add(...) before .update(...)"
        self.metadata.validate_row_update(rid, metadata=metadata)
        if self.backend == "1bit":
            assert self.bank is not None
            sid = int(self.bank.shard_ids_u8[rid])
            if self.bank.shard_sealed[sid]:
                raise RuntimeError(
                    f"Shard {sid} is sealed (loaded from a compact .srm checkpoint or initialized with editable=False) "
                    "and cannot be mutated in place."
                )

        if new_content is None:
            old_raw = None
            new_raw = new_or_old_content
        else:
            old_raw = new_or_old_content
            new_raw = new_content

        # Guard facts-mode bare string edge cases BEFORE mutating anything!
        is_fact_bare_str = self.mode == "facts" and not isinstance(new_raw, tuple)
        if is_fact_bare_str and rid in self.tombstones:
            raise ValueError(
                "Cannot resurrect a deleted fact with a bare answer string; pass (question, new_answer)."
            )

        def _format_val_and_key(raw: str | tuple[str, str]) -> tuple[str, str]:
            if isinstance(raw, tuple):
                q, a = raw
                val = f"{a.strip()} | {q.strip()}" if (self.mode == "facts" and self.two_tier) else a.strip()
                return val, q.strip()
            s = str(raw)
            return s, s

        new_val_txt, new_key_txt = _format_val_and_key(new_raw)
        should_update_rabitq = (self.mode == "documents") or isinstance(new_raw, tuple)

        if self.backend == "zstd":
            assert self.vault is not None
            if is_fact_bare_str and self.two_tier:
                prior = self.vault.get(rid)
                if prior is not None and "|" in prior:
                    _, q_tail = prior.split("|", 1)
                    new_val_txt = f"{new_val_txt.strip()} | {q_tail.strip()}"
                else:
                    raise ValueError(
                        "In mode='facts', two_tier=True, pass (question, new_answer) when the prior `|` question suffix cannot be recovered."
                    )
            new_emb = None
            if should_update_rabitq:
                new_emb = self.embedder([new_key_txt])
                if new_emb.shape[-1] != self.key_dim:
                    raise ValueError(
                        f"Embedder output dim ({new_emb.shape[-1]}) != RecallMemory key_dim ({self.key_dim})."
                    )
            self.vault.update(rid, new_val_txt)
            if new_emb is not None:
                self.rabitq.update_row(rid, new_emb)
            if self.kbm25 is not None:
                self.kbm25.update_row(rid, new_key_txt)
            if self.lexbloom is not None:
                self.lexbloom.update_row(rid, new_key_txt)
            self.metadata.update_row(rid, metadata=metadata)
            self.tombstones.discard(rid)
            return

        assert self.bank is not None and self.E_proto is not None
        eos_id = int(self.tok.eos_token_id)
        new_toks = self._encode_payload_tokens(new_val_txt)

        u_anchor_old = self._bank_anchors(np.array([rid], dtype=np.int64))
        if old_raw is not None:
            old_val_txt, _ = _format_val_and_key(old_raw)
            old_toks: list[int] | None = self._encode_payload_tokens(old_val_txt)
        else:
            old_toks = None

        # Preserve trailing `" | {question}"` when updating a two_tier fact with a bare answer string!
        if is_fact_bare_str and self.two_tier:
            sep_tok_id = _get_pipe_sep_token_id(self.tok)
            if old_toks is None:
                old_toks = self.bank.read_accum_token_ids(rid, u_anchor_old, self.E_proto, eos_id=eos_id)
            if sep_tok_id >= 0 and sep_tok_id in old_toks:
                sep_pos = old_toks.index(sep_tok_id)
                tail = old_toks[sep_pos:]  # includes `|`, question tokens, and trailing `eos_id`
                ans_ids = _tokenize_after_anchor(self.tok, "[1]", new_val_txt, max(1, self.max_slots - len(tail)))
                new_toks = (ans_ids + tail)[: self.max_slots]
                if new_toks[-1] != eos_id:
                    new_toks[-1] = eos_id
            else:
                raise ValueError(
                    "In mode='facts', two_tier=True, pass (question, new_answer) when the prior `|` question suffix cannot be recovered."
                )

        # Encode new key BEFORE mutating 1-bit shards so embedder errors cannot desynchronize planes!
        new_emb_1bit = None
        if should_update_rabitq:
            new_emb_1bit = self.embedder([new_key_txt])
            if new_emb_1bit.shape[-1] != self.key_dim:
                raise ValueError(
                    f"Embedder output dim ({new_emb_1bit.shape[-1]}) != RecallMemory key_dim ({self.key_dim})."
                )

        rekey_non_ortho = (not self.use_orthogonal_keys) and should_update_rabitq

        if rekey_non_ortho:
            if rid not in self.tombstones:
                self.bank.erase_tokens_fast(rid, u_anchor_old, old_toks, self.E_proto, eos_id=eos_id)
            assert new_emb_1bit is not None
            self.rabitq.update_row(rid, new_emb_1bit)
            u_anchor_new = self._bank_anchors(np.array([rid], dtype=np.int64))
            self.bank.overwrite_tokens_fast(rid, u_anchor_new, [], new_toks, self.E_proto, eos_id=eos_id)
        else:
            if rid in self.tombstones:
                self.bank.overwrite_tokens_fast(rid, u_anchor_old, [], new_toks, self.E_proto, eos_id=eos_id)
            else:
                self.bank.overwrite_tokens_fast(rid, u_anchor_old, old_toks, new_toks, self.E_proto, eos_id=eos_id)
            if new_emb_1bit is not None:
                self.rabitq.update_row(rid, new_emb_1bit)

        if self.kbm25 is not None:
            self.kbm25.update_row(rid, new_key_txt)
        if self.lexbloom is not None:
            self.lexbloom.update_row(rid, new_key_txt)
        self.metadata.update_row(rid, metadata=metadata)
        self.tombstones.discard(rid)

    def rebuild_ivf(self, nlist: int | None = None, nprobe: int | None = None) -> None:
        """Build or compact the rotated-space IVF-RaBitQ cluster index without renumbering record IDs."""
        if self.rabitq is not None:
            self.rabitq.rebuild_ivf(nlist=nlist, nprobe=nprobe)

    def delete(self, record_id: int, old_content: str | tuple[str, str] | None = None) -> None:
        """Complete GDPR-grade erasure across payload store + RaBitQ + LexBloom + metadata + tombstone.

        In `backend="zstd"`, erases record_id and re-compresses/re-encrypts its bucket with a fresh
        nonce in <0.1 ms (0.000 KL, 0 residual bytes, works even after `RecallMemory.load()`).
        In `backend="1bit"`, subtracts from FP32 accumulators (requires an unsealed shard).
        Idempotent: deleting an already-deleted record is a safe no-op.
        """
        rid = self._validate_record_id(record_id)
        assert self.rabitq is not None, "Call .add(...) before .delete(...)"
        if rid in self.tombstones:
            return
        if self.backend == "zstd":
            assert self.vault is not None
            self.vault.erase(rid)
            self.rabitq.erase_row(rid)
            if self.kbm25 is not None:
                self.kbm25.erase_row(rid)
            if self.lexbloom is not None:
                self.lexbloom.erase_row(rid)
            self.metadata.erase_row(rid)
            self.tombstones.add(rid)
            return

        assert self.bank is not None and self.E_proto is not None
        sid = int(self.bank.shard_ids_u8[rid])
        if self.bank.shard_sealed[sid]:
            raise RuntimeError(
                f"Shard {sid} is sealed (loaded from a compact .srm checkpoint or initialized with editable=False) "
                "and cannot be unlearned in place."
            )

        eos_id = int(self.tok.eos_token_id)
        u_anchor = self._bank_anchors(np.array([rid], dtype=np.int64))
        if old_content is not None:
            if isinstance(old_content, tuple):
                q, a = old_content
                old_val = f"{a.strip()} | {q.strip()}" if (self.mode == "facts" and self.two_tier) else a.strip()
            else:
                old_val = str(old_content)
            old_toks: list[int] | None = self._encode_payload_tokens(old_val)
        else:
            old_toks = None

        self.bank.erase_tokens_fast(rid, u_anchor, old_toks, self.E_proto, eos_id=eos_id)
        self.rabitq.erase_row(rid)
        if self.kbm25 is not None:
            self.kbm25.erase_row(rid)
        if self.lexbloom is not None:
            self.lexbloom.erase_row(rid)
        self.metadata.erase_row(rid)
        self.tombstones.add(rid)

    def _encode_queries(self, texts: list[str]) -> torch.Tensor:
        if hasattr(self.embedder, "encode_queries"):
            return self.embedder.encode_queries(texts)
        return self.embedder(texts)

    def retrieve_documents(
        self,
        question: str,
        top_k: int = 5,
        k_cand: int = 64,
        return_scores: bool = False,
        where: dict[str, Any] | None = None,
        reserve_lexical_for_rerank: bool = False,
    ) -> tuple[torch.Tensor, np.ndarray] | tuple[torch.Tensor, np.ndarray, np.ndarray]:
        """Scale-Invariant True-Code-Gated Dual-Plane retrieval."""
        if self.n_records == 0 or self.rabitq is None or (self.lexbloom is None and self.kbm25 is None):
            empty_u = torch.zeros((1, 0, self.key_dim), dtype=torch.float32)
            empty_i = np.zeros((1, 0), dtype=np.int64)
            if return_scores:
                return empty_u, empty_i, np.zeros((1, 0), dtype=np.float32)
            return empty_u, empty_i
        active_mask = self._eval_active_mask(where=where)
        if active_mask is not None and not active_mask.any():
            empty_u = torch.zeros((1, 0, self.key_dim), dtype=torch.float32)
            empty_i = np.zeros((1, 0), dtype=np.int64)
            if return_scores:
                return empty_u, empty_i, np.zeros((1, 0), dtype=np.float32)
            return empty_u, empty_i

        q_key = self._encode_queries([question])
        z_q = self.rabitq._rotate_unit(q_key)
        k_c = min(max(int(k_cand), int(top_k)), self.rabitq.n_entries)
        sem_s, sem_i = self.rabitq.search_asymmetric(q_key, topk=k_c, z_q=z_q, active_mask=active_mask)
        q_meta_0: dict[str, Any] | None = None
        if self.kbm25 is not None:
            cand_arr, s_word, s_code, has_code, q_meta_list = self.kbm25.search_and_score_candidates(
                [question], sem_i, k_lex=k_c, tombstones=self.tombstones, active_mask=active_mask
            )
            q_meta_0 = q_meta_list[0] if q_meta_list else None
        else:
            assert self.lexbloom is not None
            cand_arr, s_word, s_code, has_code = self.lexbloom.search_and_score_candidates(
                [question], sem_i, k_lex=k_c, tombstones=self.tombstones, active_mask=active_mask
            )
        valid = cand_arr[0] >= 0
        n_v = int(valid.sum())
        if n_v == 0:
            empty_u = torch.zeros((1, 0, self.key_dim), dtype=torch.float32)
            empty_i = np.zeros((1, 0), dtype=np.int64)
            if return_scores:
                return empty_u, empty_i, np.zeros((1, 0), dtype=np.float32)
            return empty_u, empty_i

        k_out = min(top_k, n_v)
        cand_v = cand_arr[:, :n_v]
        can_reuse_sem = self.use_orthogonal_keys and not (
            self.rabitq.key_bits == 2 and self.rabitq.device.type in ("cuda", "mps")
        )
        if can_reuse_sem:
            sem_map = {int(rid): float(sc) for rid, sc in zip(sem_i[0].tolist(), sem_s[0].tolist()) if rid >= 0}
            s_sem_0 = np.empty(n_v, dtype=np.float32)
            miss_pos: list[int] = []
            miss_ids: list[int] = []
            for pos, rid in enumerate(cand_v[0].tolist()):
                cached = sem_map.get(rid)
                if cached is not None:
                    s_sem_0[pos] = cached
                else:
                    miss_pos.append(pos)
                    miss_ids.append(rid)
            if miss_ids:
                miss_arr = np.asarray(miss_ids, dtype=np.int64)[None, :]
                s_miss, _ = self.rabitq.score_candidates(q_key, miss_arr, z_q=z_q, return_anchors=False)
                s_sem_0[np.asarray(miss_pos, dtype=np.int64)] = s_miss[0]
            u_canon = np.empty((0, 0, 0), dtype=np.float32)
        else:
            s_sem, u_canon = self.rabitq.score_candidates(
                q_key, cand_v, z_q=z_q, return_anchors=(not self.use_orthogonal_keys)
            )
            s_sem_0 = s_sem[0]
        if self.kbm25 is not None:
            s_tot = fuse_qsg_cc(s_sem_0, s_word[0, :n_v], s_code[0, :n_v], bool(has_code[0]), q_meta=q_meta_0)
        else:
            n_qtoks = len(extract_lex_tokens(question, max_tokens=24))
            s_tot = fuse_dual_plane_scores(
                s_sem_0, s_word[0, :n_v], s_code[0, :n_v], bool(has_code[0]), n_query_tokens=n_qtoks
            )
        order = select_dual_plane_indices(
            s_tot,
            s_word[0, :n_v],
            s_code[0, :n_v],
            bool(has_code[0]),
            k_out,
            reserve_lexical_for_rerank=reserve_lexical_for_rerank,
        )
        i_out = cand_v[0, order][None, :]
        u_out = (
            make_orthogonal_bank_keys(i_out, key_dim=self.key_dim, seed=self.ortho_key_seed)
            if self.use_orthogonal_keys
            else torch.from_numpy(u_canon[0, order]).unsqueeze(0)
        )
        if return_scores:
            return u_out, i_out, s_tot[order][None, :].astype(np.float32)
        return u_out, i_out

    def _model_forward_logits_at(
        self, emb_in: torch.Tensor, am: torch.Tensor, last_pos: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Run `self.model` with `logits_to_keep` optimization and resilient fallback across all HF models."""
        emb_cast = emb_in.to(dtype=self.model_dtype)
        if hasattr(self.model, "model") and hasattr(self.model.model, "rope_deltas"):
            self.model.model.rope_deltas = None

        if last_pos is None:
            try:
                out = self.model(inputs_embeds=emb_cast, attention_mask=am, use_cache=False, logits_to_keep=1)
                return out.logits[:, -1, :]
            except (TypeError, RuntimeError, ValueError):
                out = self.model(inputs_embeds=emb_cast, attention_mask=am, use_cache=False)
                return out.logits[:, -1, :]

        M = emb_cast.shape[0]
        uniq_pos, inv_idx = torch.unique(last_pos, sorted=True, return_inverse=True)
        try:
            out = self.model(inputs_embeds=emb_cast, attention_mask=am, use_cache=False, logits_to_keep=uniq_pos)
            if out.logits.shape[1] == uniq_pos.shape[0]:
                return out.logits[torch.arange(M, device=self.dev), inv_idx, :]
            return out.logits[torch.arange(M, device=self.dev), last_pos, :]
        except (TypeError, RuntimeError, ValueError):
            out = self.model(inputs_embeds=emb_cast, attention_mask=am, use_cache=False)
            return out.logits[torch.arange(M, device=self.dev), last_pos, :]

    @torch.no_grad()
    def self_rerank_documents(
        self,
        question: str,
        u_cands: torch.Tensor,
        idx_cands: np.ndarray,
        top_k: int = 5,
        mode: str = "pointwise",
        ret_scores: np.ndarray | None = None,
    ) -> tuple[torch.Tensor, np.ndarray, list[torch.Tensor]]:
        """Calibrated Zero-Plaintext Native LLM Self-Reranking (`pointwise` or `listwise`)."""
        eos_id = int(self.tok.eos_token_id)
        M = idx_cands.shape[1]
        if M == 0:
            return u_cands, idx_cands, []

        # Cap listwise mode cleanly at 26 letters (A-Z) so headers never overflow into punctuation!
        if mode == "listwise" and M > 26:
            u_cands = u_cands[:, :26]
            idx_cands = idx_cands[:, :26]
            if ret_scores is not None:
                ret_scores = np.asarray(ret_scores, dtype=np.float32).reshape(-1)[:26][None, :]
            M = 26

        embs_m = self._decode_layer0_embeddings(u_cands[0], idx_cands[0])
        if M <= top_k:
            return u_cands[:, :top_k], idx_cands[:, :top_k], embs_m[:top_k]

        if ret_scores is not None:
            rs = np.asarray(ret_scores, dtype=np.float32).reshape(-1)[:M]
            r_span = float(rs.max() - rs.min())
            s_ret_norm = (rs - float(rs.min())) / r_span if r_span > 1e-6 else np.linspace(1.0, 0.0, M, dtype=np.float32)
        else:
            s_ret_norm = np.linspace(1.0, 0.0, M, dtype=np.float32)

        q_clean = _sanitize_control_tokens(self.tok, question).strip()

        if mode == "listwise":
            letters = [chr(ord("A") + i) for i in range(M)]
            letter_id_groups: list[list[int]] = []
            for ch in letters:
                g_set: set[int] = set()
                for form in (ch, " " + ch):
                    ids_f = self.tok.encode(form, add_special_tokens=False)
                    if ids_f:
                        g_set.add(int(ids_f[-1]))
                letter_id_groups.append(sorted(g_set))

            sys_lw = (
                "You are a precise multilingual relevance judge. Read the labeled candidate passages and determine "
                "which single passage label best contains the facts, rules, or legal provisions to answer the question. "
                "Output ONLY the single uppercase letter (e.g. A)."
            )
            marker = "<<<SIMERON_LW_SLOTS>>>"
            full_prompt = self._format_chat(
                sys_lw, f"Candidate passages:\n[A]{marker}\nQuestion: {q_clean}\nBest passage letter:"
            )
            pre_str, post_str = full_prompt.split(marker, 1)
            pre_emb = self._cached_tok_emb(pre_str)
            post_emb = self.E_orig[torch.tensor(self.tok.encode(post_str, add_special_tokens=False), dtype=torch.long, device=self.dev)]
            parts = [pre_emb]
            for m_i in range(M):
                if m_i > 0:
                    parts.append(self._cached_tok_emb(f"\n[{letters[m_i]}]"))
                if embs_m[m_i].shape[0] > 0:
                    parts.append(embs_m[m_i])
            parts.append(post_emb)
            seq_emb = torch.cat(parts, dim=0).unsqueeze(0)
            L_true = int(seq_emb.shape[1])
            if self.dev.type == "cuda":
                # Fixed shape bucketing prevents per-length Triton/fla JIT recompilation stalls on hybrid models
                buckets = (256, 512, 768, 1024, 1536, 2048, 2560, 3072, 4096, 6144, 8192)
                L_buck = next((b for b in buckets if b >= L_true), ((L_true + 511) // 512) * 512)
                if L_buck > L_true:
                    pad_emb = torch.zeros((1, L_buck, seq_emb.shape[2]), dtype=seq_emb.dtype, device=self.dev)
                    pad_emb[:, :L_true, :] = seq_emb
                    am = torch.zeros((1, L_buck), dtype=torch.long, device=self.dev)
                    am[:, :L_true] = 1
                    last_pos = torch.tensor([L_true - 1], dtype=torch.long, device=self.dev)
                    logits_last = self._model_forward_logits_at(pad_emb, am, last_pos=last_pos)[0].float()
                else:
                    am = torch.ones((1, L_true), dtype=torch.long, device=self.dev)
                    logits_last = self._model_forward_logits_at(seq_emb, am, last_pos=None)[0].float()
            else:
                am = torch.ones((1, L_true), dtype=torch.long, device=self.dev)
                logits_last = self._model_forward_logits_at(seq_emb, am, last_pos=None)[0].float()
            raw_l = torch.stack(
                [torch.logsumexp(logits_last[torch.tensor(grp, dtype=torch.long, device=self.dev)], dim=0) for grp in letter_id_groups]
            )
            p_lw = torch.softmax(raw_l, dim=-1).cpu().numpy()
            fused = 0.75 * p_lw + 0.25 * s_ret_norm
            order = np.argsort(-fused)[:top_k]
            return u_cands[:, order], idx_cands[:, order], [embs_m[int(o)] for o in order]

        yes_ids, no_ids = _collect_yes_no_ids(self.tok)
        sys_rr = (
            "You are a precise multilingual relevance judge. Determine whether this passage contains relevant facts, "
            "rules, or legal provisions to answer the question (in any language). Reply ONLY with Yes or No."
        )
        marker = "<<<SIMERON_RR_DOC>>>"
        full_prompt = self._format_chat(sys_rr, f"Passage:\n[1]{marker}\nQuestion: {q_clean}")
        pre_str, post_str = full_prompt.split(marker, 1)
        pre_emb = self._cached_tok_emb(pre_str)
        post_emb = self.E_orig[torch.tensor(self.tok.encode(post_str, add_special_tokens=False), dtype=torch.long, device=self.dev)]

        seqs = [
            torch.cat([pre_emb, ce, post_emb], dim=0) if ce.shape[0] > 0 else torch.cat([pre_emb, post_emb], dim=0)
            for ce in embs_m
        ]
        lens = [int(sq.shape[0]) for sq in seqs]
        ml = max(lens)
        d_m = self.E_orig.shape[1]
        emb_pad = torch.zeros((M, ml, d_m), dtype=self.serve_dtype, device=self.dev)
        am = torch.zeros((M, ml), dtype=torch.long, device=self.dev)
        for bi, (sq, L) in enumerate(zip(seqs, lens)):
            emb_pad[bi, :L] = sq
            am[bi, :L] = 1
        last_pos = torch.tensor([L - 1 for L in lens], dtype=torch.long, device=self.dev)
        logits_last = self._model_forward_logits_at(emb_pad, am, last_pos=last_pos)

        yes_t = torch.tensor(yes_ids, dtype=torch.long, device=self.dev)
        no_t = torch.tensor(no_ids, dtype=torch.long, device=self.dev)
        l_yes = torch.logsumexp(logits_last[:, yes_t].float(), dim=-1)
        l_no = torch.logsumexp(logits_last[:, no_t].float(), dim=-1)
        diff = (l_yes - l_no).cpu().numpy()
        p_yes = 1.0 / (1.0 + np.exp(-np.clip(diff, -20.0, 20.0)))
        fused = 0.70 * p_yes + 0.30 * s_ret_norm
        order = np.argsort(-fused)[:top_k]
        return u_cands[:, order], idx_cands[:, order], [embs_m[int(o)] for o in order]

    @torch.no_grad()
    def _generate_from_layer0_embs(
        self,
        embs_list: list[torch.Tensor],
        sys_msg: str,
        user_msg_with_marker: str,
        marker: str,
        max_new_tokens: int = 32,
    ) -> str:
        full_prompt = self._format_chat(sys_msg, user_msg_with_marker)
        pre_str, suf_str = full_prompt.split(marker, 1)
        pre_emb = self._cached_tok_emb(pre_str)
        suf_emb = self.E_orig[torch.tensor(self.tok.encode(suf_str, add_special_tokens=False), dtype=torch.long, device=self.dev)]
        nl_emb = self._cached_tok_emb("\n")

        parts = [pre_emb]
        for ci, ce in enumerate(embs_list):
            parts.append(self._cached_tok_emb(f"[{ci + 1}]"))
            if ce.shape[0] > 0:
                parts.append(ce)
            parts.append(nl_emb)
        parts.append(suf_emb)

        seq_emb = torch.cat(parts, dim=0).unsqueeze(0).to(dtype=self.model_dtype)
        L = seq_emb.shape[1]
        am = torch.ones((1, L), dtype=torch.long, device=self.dev)
        eos_ids = _get_eos_ids(self.tok)

        if hasattr(self.model, "generate"):
            if hasattr(self.model, "model") and hasattr(self.model.model, "rope_deltas"):
                self.model.model.rope_deltas = None
            gen_out = self.model.generate(
                inputs_embeds=seq_emb,
                attention_mask=am,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=sorted(eos_ids),
                pad_token_id=self.tok.pad_token_id,
                use_cache=True,
            )
            return self.tok.decode(gen_out[0], skip_special_tokens=True).strip()

        pos_ids = torch.arange(L, dtype=torch.long, device=self.dev).unsqueeze(0)
        cur_pos = torch.tensor([[L]], dtype=torch.long, device=self.dev)
        out = self.model(inputs_embeds=seq_emb, attention_mask=am, position_ids=pos_ids, use_cache=True)
        pkv = out.past_key_values
        nxt = out.logits[:, -1, :].argmax(dim=-1)
        gen_ids: list[int] = []
        for step in range(max_new_tokens):
            tid = int(nxt[0].item())
            if tid in eos_ids:
                break
            gen_ids.append(tid)
            if step == max_new_tokens - 1:
                break
            am = torch.cat([am, torch.ones((1, 1), dtype=torch.long, device=self.dev)], dim=1)
            out = self.model(
                input_ids=nxt.unsqueeze(1), attention_mask=am, position_ids=cur_pos, past_key_values=pkv, use_cache=True
            )
            cur_pos = cur_pos + 1
            pkv = out.past_key_values
            nxt = out.logits[:, -1, :].argmax(dim=-1)
        return self.tok.decode(gen_ids, skip_special_tokens=True).strip()

    @torch.no_grad()
    def _answer_two_tier_layer0(
        self, question: str, valid_ids: np.ndarray, sep_tok_id: int, max_new_tokens: int
    ) -> str:
        if self.backend == "zstd":
            assert self.vault is not None
            raw_vals = self.vault.get_batch(valid_ids)
            reordered: list[torch.Tensor] = []
            for rv in raw_vals:
                if "|" in rv:
                    ans_s, q_s = rv.split("|", 1)
                    txt = f"{q_s.strip()} {ans_s.strip()}"
                else:
                    txt = rv.strip()
                ids = _tokenize_after_anchor(self.tok, "[1]", _sanitize_control_tokens(self.tok, txt), self.max_slots - 1)
                if ids:
                    reordered.append(self.E_orig[torch.tensor(ids, dtype=torch.long, device=self.dev)])
                else:
                    reordered.append(torch.zeros((0, self.E_orig.shape[1]), dtype=self.serve_dtype, device=self.dev))
        else:
            eos_id = int(self.tok.eos_token_id)
            assert self.bank is not None and self.E_proto is not None
            u_valid = self._bank_anchors(valid_ids)
            embs_raw = self.bank.demodulate_layer0_embeddings(
                u_valid, torch.from_numpy(valid_ids), self.E_proto, self.E_orig, eos_id=eos_id
            )
            reordered = []
            sep_unit = F.normalize(self.E_orig[sep_tok_id].float(), dim=-1, eps=1e-6) if sep_tok_id >= 0 else None
            for e_seq in embs_raw:
                if sep_unit is not None and e_seq.shape[0] >= 3:
                    cos_sep = F.normalize(e_seq.float(), dim=-1, eps=1e-6) @ sep_unit
                    sp = int(cos_sep.argmax().item())
                    if float(cos_sep[sp].item()) > 0.90 and 0 < sp < e_seq.shape[0] - 1:
                        e_seq = torch.cat([e_seq[sp + 1 :], e_seq[:sp]], dim=0)
                reordered.append(e_seq)
        marker = "<<<SIMERON_T2_SLOTS>>>"
        sys_t2 = (
            "You are a precise factual assistant. Use the updated reference facts below ONLY if one directly "
            "applies to the query (they override prior knowledge); otherwise answer accurately from your own "
            "knowledge. Output ONLY the exact short answer entity."
        )
        q_clean = _sanitize_control_tokens(self.tok, question).strip()
        return self._generate_from_layer0_embs(
            reordered, sys_t2, f"Reference facts:\n{marker}\n\nQuestion: {q_clean}", marker, max_new_tokens=max_new_tokens
        )

    @torch.no_grad()
    def _fallback_base_llm(self, question: str, max_new_tokens: int = 32) -> str:
        q_clean = _sanitize_control_tokens(self.tok, question).strip()
        prompt = f"Question: {q_clean}\nAnswer:"
        eos_ids = _get_eos_ids(self.tok)
        if hasattr(self.model, "generate"):
            if hasattr(self.model, "model") and hasattr(self.model.model, "rope_deltas"):
                self.model.model.rope_deltas = None
            inp = self.tok(prompt, return_tensors="pt").to(self.dev)
            gen = self.model.generate(
                **inp,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=sorted(eos_ids),
                pad_token_id=self.tok.pad_token_id,
            )
            return self.tok.decode(gen[0, inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        # Manual greedy fallback for models without `.generate()`
        ids = self.tok.encode(prompt, add_special_tokens=False)
        inp_emb = self.E_orig[torch.tensor(ids, dtype=torch.long, device=self.dev)].unsqueeze(0).to(dtype=self.model_dtype)
        L = inp_emb.shape[1]
        am = torch.ones((1, L), dtype=torch.long, device=self.dev)
        pos_ids = torch.arange(L, dtype=torch.long, device=self.dev).unsqueeze(0)
        cur_pos = torch.tensor([[L]], dtype=torch.long, device=self.dev)
        out = self.model(inputs_embeds=inp_emb, attention_mask=am, position_ids=pos_ids, use_cache=True)
        pkv = out.past_key_values
        nxt = out.logits[:, -1, :].argmax(dim=-1)
        gen_ids: list[int] = []
        for step in range(max_new_tokens):
            tid = int(nxt[0].item())
            if tid in eos_ids:
                break
            gen_ids.append(tid)
            if step == max_new_tokens - 1:
                break
            am = torch.cat([am, torch.ones((1, 1), dtype=torch.long, device=self.dev)], dim=1)
            out = self.model(input_ids=nxt.unsqueeze(1), attention_mask=am, position_ids=cur_pos, past_key_values=pkv, use_cache=True)
            cur_pos = cur_pos + 1
            pkv = out.past_key_values
            nxt = out.logits[:, -1, :].argmax(dim=-1)
        return self.tok.decode(gen_ids, skip_special_tokens=True).strip()

    @torch.no_grad()
    def ask(
        self,
        question: str,
        top_k: int = 5,
        max_new_tokens: int = 32,
        self_rerank: bool = False,
        rerank_candidates: int = 10,
        rerank_mode: str = "pointwise",
        where: dict[str, Any] | None = None,
    ) -> RecallResponse:
        """Query Simeron Recall and return a grounded answer (supports `where={...}` metadata pre-filtering)."""
        t0 = time.perf_counter()
        if self.n_records == 0 or self.rabitq is None:
            ans = self._fallback_base_llm(question, max_new_tokens=max_new_tokens)
            return RecallResponse(ans, False, [], round((time.perf_counter() - t0) * 1000.0, 2))
        eos_id = int(self.tok.eos_token_id)
        active_mask = self._eval_active_mask(where=where)

        if self.mode == "facts":
            # Symmetric Q-to-Q matching: stored fact keys use document/unprefixed encoding, so query identically.
            q_key = self.embedder([question])
            if self.two_tier:
                sep_tok_id = _get_pipe_sep_token_id(self.tok)
                t1, t2, _, idx_k = self.rabitq.query_two_tier(
                    q_key, tier2_topk=3, tombstones=self.tombstones, active_mask=active_mask
                )
                if bool(t1[0]) and int(idx_k[0, 0]) >= 0:
                    idx0 = idx_k[:, 0]
                    u0 = self._bank_anchors(idx0) if self.backend == "1bit" else torch.zeros((1, 0))
                    ans = self._decode_fact_answers(u0, idx0)[0]
                    return RecallResponse(ans, True, [int(idx0[0])], round((time.perf_counter() - t0) * 1000.0, 2))
                if bool(t2[0]):
                    valid_ids = np.array([int(i) for i in idx_k[0] if int(i) >= 0], dtype=np.int64)
                    if len(valid_ids) > 0:
                        ans = self._answer_two_tier_layer0(question, valid_ids, sep_tok_id, max_new_tokens=max_new_tokens)
                        return RecallResponse(ans, True, valid_ids.tolist(), round((time.perf_counter() - t0) * 1000.0, 2))
            else:
                hits, _, _, bidx = self.rabitq.query_gated(q_key, tombstones=self.tombstones, active_mask=active_mask)
                if bool(hits[0]) and int(bidx[0]) >= 0:
                    u_hit = self._bank_anchors(bidx) if self.backend == "1bit" else torch.zeros((1, 0))
                    ans = self._decode_fact_answers(u_hit, bidx)[0]
                    return RecallResponse(ans, True, [int(bidx[0])], round((time.perf_counter() - t0) * 1000.0, 2))
            ans = self._fallback_base_llm(question, max_new_tokens=max_new_tokens)
            return RecallResponse(ans, False, [], round((time.perf_counter() - t0) * 1000.0, 2))

        # Document mode
        if top_k < 0:
            raise ValueError(f"top_k must be non-negative, got {top_k}")
        if top_k == 0:
            ans = self._fallback_base_llm(question, max_new_tokens=max_new_tokens)
            return RecallResponse(ans, False, [], round((time.perf_counter() - t0) * 1000.0, 2))
        if self_rerank:
            u_cands, idx_cands, ret_s = self.retrieve_documents(
                question,
                top_k=max(top_k, rerank_candidates),
                return_scores=True,
                where=where,
                reserve_lexical_for_rerank=True,
            )
            if idx_cands.shape[1] == 0:
                ans = self._fallback_base_llm(question, max_new_tokens=max_new_tokens)
                return RecallResponse(ans, False, [], round((time.perf_counter() - t0) * 1000.0, 2))
            _, idx_top, embs_list = self.self_rerank_documents(
                question, u_cands, idx_cands, top_k=top_k, mode=rerank_mode, ret_scores=ret_s
            )
            if idx_top.shape[1] == 0:
                ans = self._fallback_base_llm(question, max_new_tokens=max_new_tokens)
                return RecallResponse(ans, False, [], round((time.perf_counter() - t0) * 1000.0, 2))
        else:
            u_top, idx_top = self.retrieve_documents(question, top_k=top_k, where=where)
            if idx_top.shape[1] == 0:
                ans = self._fallback_base_llm(question, max_new_tokens=max_new_tokens)
                return RecallResponse(ans, False, [], round((time.perf_counter() - t0) * 1000.0, 2))
            embs_list = self._decode_layer0_embeddings(u_top[0], idx_top[0])
        q_clean = _sanitize_control_tokens(self.tok, question).strip()
        marker = "<<<SIMERON_DOC_SLOTS>>>"
        sys_msg = "Answer concisely using ONLY the retrieved reference passages."
        user_msg = f"Reference passages:\n{marker}\n\nQuestion: {q_clean}\nShort answer:"
        ans = self._generate_from_layer0_embs(embs_list, sys_msg, user_msg, marker, max_new_tokens=max_new_tokens)
        return RecallResponse(ans, True, idx_top[0].tolist(), round((time.perf_counter() - t0) * 1000.0, 2))

    @torch.no_grad()
    def ask_batch(
        self,
        questions: list[str],
        top_k: int = 5,
        max_new_tokens: int = 32,
        self_rerank: bool = False,
        rerank_candidates: int = 10,
        rerank_mode: str = "pointwise",
        where: dict[str, Any] | None = None,
    ) -> list[RecallResponse]:
        """Batched query execution:
        - `mode="facts"`: single batched embedder + batched RaBitQ + Tensor Core 1-bit decode for all Tier-1
          hits, plus direct Tier-2/Tier-3 handling without re-embedding!
        - `mode="documents"`: batched embedder + batched RaBitQ + batched LexBloom retrieval.
        """
        if not questions:
            return []
        t0 = time.perf_counter()
        if self.n_records == 0 or self.rabitq is None:
            return [
                RecallResponse(
                    self._fallback_base_llm(q, max_new_tokens=max_new_tokens),
                    False,
                    [],
                    round((time.perf_counter() - t0) * 1000.0 / max(1, len(questions)), 2),
                )
                for q in questions
            ]
        B = len(questions)
        eos_id = int(self.tok.eos_token_id)
        active_mask = self._eval_active_mask(where=where)

        if self.mode == "facts":
            # Symmetric Q-to-Q matching: stored fact keys use document/unprefixed encoding, so query identically.
            q_keys = self.embedder(questions)
            responses: list[RecallResponse | None] = [None] * B
            if self.two_tier:
                sep_tok_id = _get_pipe_sep_token_id(self.tok)
                t1, t2, _, idx_k = self.rabitq.query_two_tier(
                    q_keys, tier2_topk=3, tombstones=self.tombstones, active_mask=active_mask
                )
                t1_qs = [qi for qi in range(B) if bool(t1[qi]) and int(idx_k[qi, 0]) >= 0]
                if t1_qs:
                    hit_ids = np.array([int(idx_k[qi, 0]) for qi in t1_qs], dtype=np.int64)
                    u_hits = self._bank_anchors(hit_ids) if self.backend == "1bit" else torch.zeros((len(t1_qs), 0))
                    ans_list = self._decode_fact_answers(u_hits, hit_ids)
                    ms = round((time.perf_counter() - t0) * 1000.0 / max(1, B), 2)
                    for qi, rid, ans in zip(t1_qs, hit_ids.tolist(), ans_list):
                        responses[qi] = RecallResponse(ans, True, [rid], ms)
                # Handle Tier 2 & Tier 3 directly from batched `t2`/`idx_k` (zero re-embedding or re-scanning!)
                for qi in range(B):
                    if responses[qi] is not None:
                        continue
                    q_t0 = time.perf_counter()
                    if bool(t2[qi]):
                        valid_ids = np.array([int(i) for i in idx_k[qi] if int(i) >= 0], dtype=np.int64)
                        if len(valid_ids) > 0:
                            ans = self._answer_two_tier_layer0(questions[qi], valid_ids, sep_tok_id, max_new_tokens=max_new_tokens)
                            responses[qi] = RecallResponse(ans, True, valid_ids.tolist(), round((time.perf_counter() - q_t0) * 1000.0, 2))
                            continue
                    ans = self._fallback_base_llm(questions[qi], max_new_tokens=max_new_tokens)
                    responses[qi] = RecallResponse(ans, False, [], round((time.perf_counter() - q_t0) * 1000.0, 2))
                return [r for r in responses if r is not None]

            hits, _, _, bidx = self.rabitq.query_gated(q_keys, tombstones=self.tombstones, active_mask=active_mask)
            hit_qs = [qi for qi in range(B) if bool(hits[qi]) and int(bidx[qi]) >= 0]
            if hit_qs:
                hit_ids = np.array([int(bidx[qi]) for qi in hit_qs], dtype=np.int64)
                u_hits = self._bank_anchors(hit_ids) if self.backend == "1bit" else torch.zeros((len(hit_qs), 0))
                ans_list = self._decode_fact_answers(u_hits, hit_ids)
                ms = round((time.perf_counter() - t0) * 1000.0 / max(1, B), 2)
                for qi, rid, ans in zip(hit_qs, hit_ids.tolist(), ans_list):
                    responses[qi] = RecallResponse(ans, True, [rid], ms)
            for qi in range(B):
                if responses[qi] is None:
                    q_t0 = time.perf_counter()
                    ans = self._fallback_base_llm(questions[qi], max_new_tokens=max_new_tokens)
                    responses[qi] = RecallResponse(ans, False, [], round((time.perf_counter() - q_t0) * 1000.0, 2))
            return [r for r in responses if r is not None]

        # Document mode batched retrieval + synthesis
        if top_k < 0:
            raise ValueError(f"top_k must be non-negative, got {top_k}")
        assert self.lexbloom is not None or self.kbm25 is not None
        if top_k == 0 or (active_mask is not None and not active_mask.any()):
            out_empty: list[RecallResponse] = []
            for q in questions:
                q_t0 = time.perf_counter()
                ans = self._fallback_base_llm(q, max_new_tokens=max_new_tokens)
                out_empty.append(RecallResponse(ans, False, [], round((time.perf_counter() - q_t0) * 1000.0, 2)))
            return out_empty

        k_pick = max(top_k, rerank_candidates) if self_rerank else top_k
        q_keys = self._encode_queries(questions)
        z_q = self.rabitq._rotate_unit(q_keys)
        k_c = min(max(64, k_pick), self.rabitq.n_entries)
        _, sem_i = self.rabitq.search_asymmetric(q_keys, topk=k_c, z_q=z_q, active_mask=active_mask)
        q_meta_list: list[dict[str, Any]] | None = None
        if self.kbm25 is not None:
            cand_arr, s_word, s_code, has_code, q_meta_list = self.kbm25.search_and_score_candidates(
                questions, sem_i, k_lex=k_c, tombstones=self.tombstones, active_mask=active_mask
            )
        else:
            assert self.lexbloom is not None
            cand_arr, s_word, s_code, has_code = self.lexbloom.search_and_score_candidates(
                questions, sem_i, k_lex=k_c, tombstones=self.tombstones, active_mask=active_mask
            )
        out_res: list[RecallResponse] = []
        for qi, q in enumerate(questions):
            q_t0 = time.perf_counter()
            valid = cand_arr[qi] >= 0
            n_v = int(valid.sum())
            if n_v == 0:
                ans = self._fallback_base_llm(q, max_new_tokens=max_new_tokens)
                out_res.append(RecallResponse(ans, False, [], round((time.perf_counter() - q_t0) * 1000.0, 2)))
                continue
            cand_v = cand_arr[qi : qi + 1, :n_v]
            s_sem, u_canon = self.rabitq.score_candidates(
                q_keys[qi : qi + 1], cand_v, z_q=z_q[qi : qi + 1], return_anchors=(not self.use_orthogonal_keys)
            )
            if self.kbm25 is not None:
                qm = q_meta_list[qi] if q_meta_list else None
                s_tot = fuse_qsg_cc(s_sem[0], s_word[qi, :n_v], s_code[qi, :n_v], bool(has_code[qi]), q_meta=qm)
            else:
                n_qtoks = len(extract_lex_tokens(q, max_tokens=24))
                s_tot = fuse_dual_plane_scores(
                    s_sem[0], s_word[qi, :n_v], s_code[qi, :n_v], bool(has_code[qi]), n_query_tokens=n_qtoks
                )
            k_out = min(k_pick, n_v)
            order = select_dual_plane_indices(
                s_tot,
                s_word[qi, :n_v],
                s_code[qi, :n_v],
                bool(has_code[qi]),
                k_out,
                reserve_lexical_for_rerank=bool(self_rerank),
            )
            i_out = cand_v[0, order][None, :]
            u_out = (
                make_orthogonal_bank_keys(i_out, key_dim=self.key_dim, seed=self.ortho_key_seed)
                if self.use_orthogonal_keys
                else torch.from_numpy(u_canon[0, order]).unsqueeze(0)
            )
            if self_rerank:
                _, idx_top, embs_list = self.self_rerank_documents(
                    q, u_out, i_out, top_k=top_k, mode=rerank_mode, ret_scores=s_tot[order][None, :].astype(np.float32)
                )
            else:
                idx_top = i_out[:, :top_k]
                embs_list = self._decode_layer0_embeddings(u_out[0, :top_k], idx_top[0])
            if idx_top.shape[1] == 0:
                ans = self._fallback_base_llm(q, max_new_tokens=max_new_tokens)
                out_res.append(RecallResponse(ans, False, [], round((time.perf_counter() - q_t0) * 1000.0, 2)))
                continue
            q_clean = _sanitize_control_tokens(self.tok, q).strip()
            marker = "<<<SIMERON_DOC_SLOTS>>>"
            sys_msg = "Answer concisely using ONLY the retrieved reference passages."
            user_msg = f"Reference passages:\n{marker}\n\nQuestion: {q_clean}\nShort answer:"
            ans = self._generate_from_layer0_embs(embs_list, sys_msg, user_msg, marker, max_new_tokens=max_new_tokens)
            out_res.append(RecallResponse(ans, True, idx_top[0].tolist(), round((time.perf_counter() - q_t0) * 1000.0, 2)))
        return out_res

    def memory_footprint_mb(self) -> float:
        tot = self.vault.memory_bytes() if self.backend == "zstd" and self.vault is not None else (
            self.bank.memory_bytes() if self.bank is not None else 0
        )
        if self.rabitq is not None:
            tot += self.rabitq.memory_bytes()
        if self.kbm25 is not None:
            tot += self.kbm25.memory_bytes()
        if self.lexbloom is not None:
            tot += self.lexbloom.memory_bytes()
        tot += self.metadata.memory_bytes()
        return round(tot / 1048576.0, 3)

    def _build_srm_v2_payload(self, omit_keyed_seeds: bool) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        tensors: dict[str, np.ndarray] = {}
        bank_meta: dict[str, Any] | None = None
        vault_meta: dict[str, Any] | None = None
        rabitq_meta: dict[str, Any] | None = None
        lex_meta: dict[str, Any] | None = None
        kbm25_meta: dict[str, Any] | None = None

        if self.backend == "zstd" and self.n_records >= 256:
            assert self.vault is not None
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
                f_vault = pool.submit(self.vault.export_tensors)
                f_rq = pool.submit(self.rabitq.export_tensors, omit_keyed_seeds) if self.rabitq is not None else None
                if self.kbm25 is not None:
                    f_lex = pool.submit(self.kbm25.export_tensors, omit_keyed_seeds)
                elif self.lexbloom is not None:
                    f_lex = pool.submit(self.lexbloom.export_tensors, omit_keyed_seeds)
                else:
                    f_lex = None
                vt, vault_meta = f_vault.result()
                tensors.update(vt)
                if f_rq is not None:
                    rq_t, rabitq_meta = f_rq.result()
                    tensors.update(rq_t)
                if f_lex is not None:
                    if self.kbm25 is not None:
                        kt, kbm25_meta = f_lex.result()
                        tensors.update(kt)
                    else:
                        lt, lex_meta = f_lex.result()
                        tensors.update(lt)
        else:
            if self.backend == "1bit":
                assert self.bank is not None
                bt, bank_meta = self.bank.export_tensors(omit_seed=omit_keyed_seeds)
                tensors.update(bt)
            else:
                assert self.vault is not None
                vt, vault_meta = self.vault.export_tensors()
                tensors.update(vt)

            if self.rabitq is not None:
                rq_t, rabitq_meta = self.rabitq.export_tensors(omit_seed=omit_keyed_seeds)
                tensors.update(rq_t)

            if self.kbm25 is not None:
                kt, kbm25_meta = self.kbm25.export_tensors(omit_salt=omit_keyed_seeds)
                tensors.update(kt)
            elif self.lexbloom is not None:
                lt, lex_meta = self.lexbloom.export_tensors(omit_seed=omit_keyed_seeds)
                tensors.update(lt)

        meta_t, meta_cols = self.metadata.export_tensors()
        tensors.update(meta_t)

        if self.tombstones:
            tensors["tombstones"] = np.array(sorted(self.tombstones), dtype=np.int64)

        header_meta: dict[str, Any] = {
            "version": "1.2.0",
            "backend": self.backend,
            "mode": self.mode,
            "two_tier": self.two_tier,
            "use_orthogonal_keys": self.use_orthogonal_keys,
            "key_dim": self.key_dim,
            "max_slots": self.max_slots,
            "key_bits": self.key_bits,
            "lexbloom_bits": self.lexbloom_bits,
            "n_records": self.n_records,
            "embedder_id": getattr(self.embedder, "model_id", None),
            "keyed": bool(self._is_keyed),
            "bank": bank_meta,
            "vault": vault_meta,
            "rabitq": rabitq_meta,
            "lexbloom": lex_meta,
            "kbm25": kbm25_meta,
            "metadata_cols": meta_cols,
        }
        if self.backend == "1bit":
            header_meta["vocab_size"] = int(self.E_orig.shape[0])
            header_meta["embed_dim"] = int(self.E_orig.shape[1])
            header_meta["embed_fingerprint"] = self._embed_fingerprint
        if self._file_salt is not None:
            header_meta["file_salt_hex"] = self._file_salt.hex()
        if self._is_keyed:
            header_meta["key_check"] = self._key_check
        if not omit_keyed_seeds:
            header_meta["ortho_key_seed"] = self.ortho_key_seed
        if self._ivf_nlist is not None:
            header_meta["ivf_nlist"] = int(self._ivf_nlist)
        if self._ivf_nprobe is not None:
            header_meta["ivf_nprobe"] = int(self._ivf_nprobe)
        return tensors, header_meta

    def save_bytes(self, passphrase: str | bytes | None = None, *, compat_v10: bool = False) -> bytes:
        """Serialize safe zero-pickle `.srm` v2 bytes in memory (zero temporary files)."""
        # Always omit derived seeds when keyed (consistent with RecallStore!) so secret_key is always enforced.
        omit_seeds = bool(self._is_keyed)
        tensors, header_meta = self._build_srm_v2_payload(omit_keyed_seeds=omit_seeds)
        return save_srm_v2_bytes(
            tensors=tensors,
            metadata=header_meta,
            passphrase=passphrase,
            mac_key=self._tier2_mac_key,
            compat_v10=compat_v10,
        )

    def save(self, path: str | pathlib.Path, passphrase: str | bytes | None = None, *, compat_v10: bool = False) -> None:
        """Atomically save a safe zero-pickle `.srm` v2 (`safetensors`) checkpoint (optionally AES-256-GCM encrypted)."""
        omit_seeds = bool(self._is_keyed)
        tensors, header_meta = self._build_srm_v2_payload(omit_keyed_seeds=omit_seeds)
        save_srm_v2(
            path,
            tensors=tensors,
            metadata=header_meta,
            passphrase=passphrase,
            mac_key=self._tier2_mac_key,
            compat_v10=compat_v10,
        )

    @classmethod
    def load(
        cls,
        path: str | pathlib.Path,
        model,
        tokenizer,
        embedder: Callable[[list[str]], torch.Tensor],
        device: str | None = None,
        passphrase: str | bytes | None = None,
        secret_key: bytes | str | None = None,
        allow_unsafe_legacy_pickle: bool = False,
        strict_model_check: bool = True,
        editable_new_shards: bool = True,
        recover_torn_tail: bool = False,
        expected_tip_hash: str | None = None,
    ) -> "RecallMemory":
        """Load a safe `.srm` v2 (`safetensors` or AES-256-GCM encrypted + optional `SRMW` WAL) checkpoint.

        - Legacy v1 pickle checkpoints are REJECTED by default (`allow_unsafe_legacy_pickle=False`).
        - Keyed checkpoints (`secret_key=...` at creation) require the matching `secret_key` when saved unencrypted.
        - Validates all tensor shapes, dtypes, finite values, shard bounds, model fingerprint, and WAL MACs BEFORE allocating.
        """
        fmt, tensors, meta, env = load_srm_v2(
            path,
            passphrase=passphrase,
            allow_unsafe_legacy_pickle=allow_unsafe_legacy_pickle,
            return_envelope=True,
            recover_torn_tail=recover_torn_tail,
        )
        try:
            dev = device or ("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))

            if fmt == "v1_legacy":
                sd = meta
                bsd = sd["bank"]
                rq_sd = sd.get("rabitq")
                lex_sd = sd.get("lexbloom")
                obj = cls(
                    model=model,
                    tokenizer=tokenizer,
                    embedder=embedder,
                    key_dim=int(bsd["key_dim"]),
                    mode=str(sd["mode"]),
                    backend="1bit",
                    two_tier=bool(sd.get("two_tier", False)),
                    use_orthogonal_keys=bool(sd.get("use_orthogonal_keys", False)),
                    n_shards=int(bsd["n_shards"]),
                    d_in=int(bsd["d_in"]),
                    d_val=int(bsd["d_val"]),
                    max_slots=int(bsd["max_slots"]),
                    key_bits=int(rq_sd["key_bits"]) if rq_sd is not None else sd.get("key_bits"),
                    lexbloom_bits=int(lex_sd["n_bits"]) if lex_sd is not None else 1024,
                    seed=int(bsd["seed"]),
                    ortho_key_seed=int(sd.get("ortho_key_seed", 202601)),
                    lexbloom_salt=bytes(lex_sd["salt"]) if (lex_sd is not None and "salt" in lex_sd) else None,
                    device=dev,
                    editable=False,
                    auto_grow=bool(bsd.get("auto_grow", True)),
                    max_tokens_per_shard=int(bsd.get("max_tokens_per_shard", 115_000)),
                    _skip_bank_init=True,
                )
                obj.bank = Packed1BitBank.from_compact_state(bsd, device=dev, keep_accum="none")
                if editable_new_shards:
                    obj.bank.keep_accum = "cpu"
                    obj.bank.W_accum_cpu = [
                        None if sealed else torch.zeros((obj.d_val, obj.d_in), dtype=torch.float32, device="cpu")
                        for sealed in obj.bank.shard_sealed
                    ]
                obj.rabitq = ConformalRaBitQ.from_state_dict(rq_sd, device=dev) if rq_sd is not None else None
                obj.lexbloom = ZeroPlaintextLexBloom.from_state_dict(lex_sd, device=dev) if lex_sd is not None else None
                obj.tombstones = set(int(x) for x in sd.get("tombstones", []))
                obj.n_records = int(sd["n_records"])
                if obj.rabitq is not None and obj.tombstones:
                    for tid in obj.tombstones:
                        if 0 <= tid < obj.rabitq.n_entries:
                            obj.rabitq.erased_mask[tid] = True
                obj.metadata = ColumnarMetadataStore()
                obj.metadata.add_batch(obj.n_records)
                for tid in obj.tombstones:
                    if 0 <= tid < obj.n_records:
                        obj.metadata.erase_row(tid)
                return obj

            # 1. Verify keyed checkpoint credentials & Tier-2 manifest MAC BEFORE trusting headers or allocating!
            if not isinstance(meta, dict):
                raise SRMSecurityError("Invalid .srm metadata root (expected dict).")
            derived_sec: dict[str, Any] | None = None
            file_salt: bytes | None = None
            if meta.get("keyed"):
                if secret_key is None:
                    raise SRMSecurityError(
                        "This .srm checkpoint was saved with a secret_key. Pass `secret_key=...` to RecallMemory.load()."
                    )
                fs_hex = meta.get("file_salt_hex")
                if fs_hex is not None:
                    try:
                        file_salt = bytes.fromhex(str(fs_hex))
                    except ValueError as exc:
                        raise SRMSecurityError("Malformed file_salt_hex in .srm header.") from exc
                derived_sec = derive_secret_params(secret_key, file_salt=file_salt)
                saved_tag = meta.get("key_check")
                if not verify_key_check_tag(derived_sec["key_check"], saved_tag or ""):
                    raise SRMSecurityError("Invalid secret_key or missing key_check for keyed .srm checkpoint.")
                saved_mac = env.get("srm_mac")
                if not verify_srm_v2_mac(
                    derived_sec["tier2_mac_key"], tensors, env.get("srm_meta_json"), saved_mac
                ):
                    raise SRMSecurityError("Tier-2 manifest MAC verification failed: .srm checkpoint was tampered with.")
            elif secret_key is not None:
                raise SRMSecurityError(
                    "This .srm checkpoint was saved unkeyed, but a secret_key was supplied. Omit secret_key or re-save with secret_key."
                )

            # 2. Strict schema, shape, dtype, finite, and bounds validation BEFORE allocating any memory!
            _validate_srm_v2_payload(tensors, meta)
            backend = str(meta.get("backend", "1bit"))

            # 2b. Authenticate and decode any appended `SRMW` WAL frames (also verifies `expected_tip_hash`)!
            wal_enc_k, wal_imk, wal_sec_flags = derive_wal_keys(
                scrypt_key=env.get("scrypt_key"),
                t2_wal_enc_key=derived_sec["wal_enc_key"] if derived_sec is not None else None,
                t2_wal_inner_mac_key=derived_sec["wal_inner_mac_key"] if derived_sec is not None else None,
                file_anchor_salt=env["file_anchor_salt"],
                snapshot_epoch=int(env["snapshot_epoch"]),
            )
            wal_res = read_wal_frames(
                path,
                start_offset=int(env["base_end"]),
                file_size=int(env["file_size"]),
                file_anchor_salt=env["file_anchor_salt"],
                snapshot_epoch=int(env["snapshot_epoch"]),
                base_h0=env["base_h0"],
                wal_enc_key=wal_enc_k,
                inner_t2_mac_key=wal_imk,
                expected_security_flags=wal_sec_flags,
                recover_torn_tail=recover_torn_tail,
                expected_tip_hash=expected_tip_hash,
            )
            if wal_res.frame_count > 0 and backend != "zstd":
                raise SRMSecurityError("Encrypted WAL frames are only supported on backend='zstd' checkpoints.")

            # 3. Verify model + embedder compatibility BEFORE allocating buffers
            if strict_model_check:
                saved_emb_id = meta.get("embedder_id")
                cur_emb_id = getattr(embedder, "model_id", None)
                if saved_emb_id and cur_emb_id and saved_emb_id != cur_emb_id:
                    raise ValueError(
                        f"Checkpoint embedder ({saved_emb_id!r}) does not match current embedder ({cur_emb_id!r}). "
                        f"Pass embedder_id={saved_emb_id!r} (or strict_model_check=False to override)."
                    )
                if backend == "1bit":
                    E_raw = model.get_input_embeddings().weight.detach()
                    saved_v = meta.get("vocab_size")
                    saved_d = meta.get("embed_dim")
                    if saved_v is not None and int(E_raw.shape[0]) != int(saved_v):
                        raise ValueError(
                            f"Checkpoint vocab_size ({saved_v}) does not match target model vocab_size ({E_raw.shape[0]}). "
                            "Load this .srm checkpoint with the matching LLM family, or pass strict_model_check=False."
                        )
                    if saved_d is not None and int(E_raw.shape[1]) != int(saved_d):
                        raise ValueError(
                            f"Checkpoint embed_dim ({saved_d}) does not match target model embed_dim ({E_raw.shape[1]})."
                        )
                    saved_fp = meta.get("embed_fingerprint")
                    if saved_fp is not None and str(saved_fp).startswith("v2_"):
                        cur_fp = _model_embed_fingerprint(E_raw)
                        if saved_fp != cur_fp:
                            raise ValueError(
                                f"Checkpoint embed_fingerprint ({saved_fp}) does not match target model ({cur_fp}). "
                                "Load with the exact matching base model weights, or pass strict_model_check=False."
                            )

            rq_meta = meta.get("rabitq")
            lex_meta = meta.get("lexbloom")
            ortho_seed = int(derived_sec["ortho_key_seed"]) if derived_sec is not None else int(meta.get("ortho_key_seed", 202601))
            rq_seed = (
                int(derived_sec["rabitq_seed"])
                if derived_sec is not None
                else (int(rq_meta["seed"]) if (rq_meta and "seed" in rq_meta) else 777)
            )
            lex_salt = (
                bytes(derived_sec["lexbloom_salt"])
                if derived_sec is not None
                else (bytes.fromhex(lex_meta["salt_hex"]) if (lex_meta and "salt_hex" in lex_meta) else None)
            )
            saved_kb = meta.get("key_bits")
            if saved_kb is None and rq_meta is not None:
                saved_kb = int(rq_meta["key_bits"])

            ivf_nl_meta = int(meta["ivf_nlist"]) if meta.get("ivf_nlist") is not None else None
            ivf_np_meta = int(meta["ivf_nprobe"]) if meta.get("ivf_nprobe") is not None else None
            if backend == "1bit":
                bsd = meta["bank"]
                bank_seed = int(derived_sec["bank_seed"]) if derived_sec is not None else int(bsd["seed"])
                obj = cls(
                    model=model,
                    tokenizer=tokenizer,
                    embedder=embedder,
                    key_dim=int(bsd["key_dim"]),
                    mode=str(meta["mode"]),
                    backend="1bit",
                    two_tier=bool(meta.get("two_tier", False)),
                    use_orthogonal_keys=bool(meta.get("use_orthogonal_keys", False)),
                    n_shards=int(bsd["n_shards"]),
                    d_in=int(bsd["d_in"]),
                    d_val=int(bsd["d_val"]),
                    max_slots=int(bsd["max_slots"]),
                    key_bits=int(saved_kb) if saved_kb is not None else None,
                    lexbloom_bits=int(lex_meta["n_bits"]) if lex_meta is not None else int(meta.get("lexbloom_bits", 1024)),
                    seed=bank_seed,
                    ortho_key_seed=ortho_seed,
                    rabitq_seed=rq_seed,
                    lexbloom_salt=lex_salt,
                    secret_key=secret_key,
                    ivf_nlist=ivf_nl_meta,
                    ivf_nprobe=ivf_np_meta,
                    device=dev,
                    editable=False,
                    auto_grow=bool(bsd.get("auto_grow", True)),
                    max_tokens_per_shard=int(bsd.get("max_tokens_per_shard", 115_000)),
                    _skip_bank_init=True,
                    _file_salt=file_salt,
                )
                obj._is_keyed = bool(meta.get("keyed", False))
                obj._file_salt = file_salt
                obj._key_check = meta.get("key_check")
                obj._tier2_mac_key = bytes(derived_sec["tier2_mac_key"]) if derived_sec is not None else None
                obj.bank = Packed1BitBank.from_tensors(tensors, bsd, device=dev, keep_accum="none", seed_override=bank_seed)
                if editable_new_shards:
                    obj.bank.keep_accum = "cpu"
                    obj.bank.W_accum_cpu = [
                        None if sealed else torch.zeros((obj.d_val, obj.d_in), dtype=torch.float32, device="cpu")
                        for sealed in obj.bank.shard_sealed
                    ]
            else:
                vmeta = meta["vault"]
                vault_key = bytes(derived_sec["vault_aead_key"]) if derived_sec is not None else None
                obj = cls(
                    model=model,
                    tokenizer=tokenizer,
                    embedder=embedder,
                    key_dim=int(meta["key_dim"]),
                    mode=str(meta["mode"]),
                    backend="zstd",
                    two_tier=bool(meta.get("two_tier", False)),
                    use_orthogonal_keys=bool(meta.get("use_orthogonal_keys", False)),
                    max_slots=int(meta.get("max_slots", 320)),
                    key_bits=int(saved_kb) if saved_kb is not None else None,
                    lexbloom_bits=int(lex_meta["n_bits"]) if lex_meta is not None else int(meta.get("lexbloom_bits", 1024)),
                    zstd_block_size=int(vmeta["block_size"]),
                    zstd_level=int(vmeta.get("zstd_level", 9)),
                    ortho_key_seed=ortho_seed,
                    rabitq_seed=rq_seed,
                    lexbloom_salt=lex_salt,
                    secret_key=secret_key,
                    ivf_nlist=ivf_nl_meta,
                    ivf_nprobe=ivf_np_meta,
                    device=dev,
                    editable=True,
                    _skip_bank_init=True,
                    _file_salt=file_salt,
                )
                obj._is_keyed = bool(meta.get("keyed", False))
                obj._file_salt = file_salt
                obj._key_check = meta.get("key_check")
                obj._tier2_mac_key = bytes(derived_sec["tier2_mac_key"]) if derived_sec is not None else None
                obj.vault = EncryptedZstdVault.from_tensors(tensors, vmeta, aead_key=vault_key)

            wal_add_hint = _safe_wal_add_hint(
                wal_res.ops,
                int(meta["n_records"]),
                int(meta.get("key_dim") or (rq_meta or {}).get("d_key", 0)),
                rq_meta=rq_meta,
            )
            if rq_meta is not None:
                with concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="simeron-mem-load") as mpool:
                    q_fut = mpool.submit(_build_haar_rotation, int(rq_meta["d_key"]), int(rq_seed))
                    try:
                        obj.rabitq = ConformalRaBitQ.from_tensors(
                            tensors,
                            rq_meta,
                            device=dev,
                            seed_override=rq_seed,
                            Q_future=q_fut,
                            extra_capacity=wal_add_hint,
                            ivf_nlist=obj._ivf_nlist,
                            ivf_nprobe=obj._ivf_nprobe,
                        )
                    except Exception:
                        q_fut.cancel()
                        raise
            else:
                obj.rabitq = None
            kbm25_meta = meta.get("kbm25")
            kbm_salt = (
                hashlib.blake2b(bytes(derived_sec["lexbloom_salt"]) + b":kbm25", digest_size=32).digest()
                if derived_sec is not None
                else None
            )
            if kbm25_meta is not None:
                obj.kbm25 = KeyedBM25.from_tensors(tensors, kbm25_meta, key_salt=kbm_salt, device=dev)
                obj.lexbloom = None
            elif lex_meta is not None and ("lexbloom.bitsliced_zstd" in tensors or "lexbloom.packed" in tensors):
                obj.lexbloom = ZeroPlaintextLexBloom.from_tensors(
                    tensors, lex_meta, device=dev, salt_override=lex_salt, n_records=int(meta["n_records"])
                )
                obj.kbm25 = None
            elif obj.mode == "documents":
                if meta.get("lexical_mode") == "bm25":
                    obj.kbm25 = KeyedBM25(key_salt=kbm_salt, device=dev)
                    obj.lexbloom = None
                else:
                    obj.lexbloom = ZeroPlaintextLexBloom(
                        n_bits=obj.lexbloom_bits,
                        salt=lex_salt if lex_salt is not None else b"simeron-lexbloom-v4",
                        device=dev,
                    )
                    obj.kbm25 = None
            else:
                obj.lexbloom = None
                obj.kbm25 = None

            obj.residual_quantization = bool(meta.get("residual_quantization", obj.kbm25 is not None))
            obj.n_records = int(meta["n_records"])
            obj._conformal_calibrated = bool(obj.rabitq is not None and obj.n_records >= 10)
            obj.tombstones = set(int(x) for x in tensors["tombstones"].tolist()) if "tombstones" in tensors else set()
            meta_salt = bytes(derived_sec["meta_salt"]) if derived_sec is not None else None
            obj.metadata = ColumnarMetadataStore.from_tensors(
                tensors, meta.get("metadata_cols", []), n_records=obj.n_records, str_salt=meta_salt
            )
            if wal_res.ops:
                _replay_wal_ops_zstd(obj, wal_res.ops)
            return obj
        finally:
            zero_bytearray(env.get("scrypt_key"))
