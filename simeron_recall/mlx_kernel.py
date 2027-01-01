"""Optional Native Apple Silicon MLX Backend for Simeron Recall 1-Bit Packed Shards.

Zero required dependency: only imported when a developer on Apple Silicon has `mlx` installed
(`pip install mlx`). Reads the exact same `.srm` packed `int32` 1-bit weights with unified-memory
zero-copy execution on M1 / M2 / M3 / M4 Metal GPUs.
"""
from __future__ import annotations

import numpy as np

try:
    import mlx.core as mx

    HAS_MLX = True
except Exception:
    mx = None  # type: ignore
    HAS_MLX = False

_MLX_BYTE_LUT = None


def _get_mlx_lut():
    global _MLX_BYTE_LUT
    if _MLX_BYTE_LUT is None:
        assert HAS_MLX
        vals = np.arange(256, dtype=np.uint8)[:, None]
        bits = ((vals >> np.arange(8, dtype=np.uint8)[None, :]) & 1).astype(np.float16) * 2.0 - 1.0
        _MLX_BYTE_LUT = mx.array(bits)
    return _MLX_BYTE_LUT


def mlx_packed1bit_routed_matmul(
    X_np: np.ndarray,
    W_packed_np: np.ndarray,
    alphas_np: np.ndarray,
    sids_np: np.ndarray,
) -> np.ndarray:
    """Apple Silicon Metal unified-memory 1-bit routed matmul via MLX (FP32 alpha scaling)."""
    if not HAS_MLX:
        raise ImportError("Apple MLX is not installed. Run `pip install mlx` on Apple Silicon macOS.")

    lut = _get_mlx_lut()
    M, d_in = X_np.shape
    _, K_words, d_val = W_packed_np.shape
    assert d_in == K_words * 32
    if M == 0:
        return np.empty((0, d_val), dtype=np.float32)

    X_mx = mx.array(X_np.astype(np.float16))
    Y_out = np.empty((M, d_val), dtype=np.float32)

    for sid in np.unique(sids_np).tolist():
        idx = np.where(sids_np == sid)[0]
        w_u8 = np.ascontiguousarray(W_packed_np[sid]).view(np.uint8).reshape(K_words, d_val, 4)
        w_mx = mx.take(lut, mx.array(w_u8, dtype=mx.uint8), axis=0)
        w_mat = mx.transpose(w_mx, (0, 2, 3, 1)).reshape(d_in, d_val)
        y_sub = (X_mx[mx.array(idx)] @ w_mat).astype(mx.float32) * float(alphas_np[sid])
        mx.eval(y_sub)
        Y_out[idx] = np.array(y_sub, dtype=np.float32)
    return Y_out
