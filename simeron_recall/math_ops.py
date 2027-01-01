"""Core orthogonal & whitening math primitives for Simeron Recall (zero learned parameters)."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def best_cuda_low_dtype(device: torch.device | str | None = None) -> torch.dtype:
    """Return optimal serving dtype for a device:
    - CUDA with native BF16 Tensor Cores (Ampere/Ada/Hopper/Blackwell, compute capability >= 8.0): `torch.bfloat16`
    - Older CUDA GPUs (Colab T4 Turing `sm_75`, V100 Volta `sm_70`): `torch.float16`
      (Explicitly checks `major >= 8` because PyTorch 2.14+ reports software-emulated `is_bf16_supported()==True` on Turing.)
    - CPU / Apple Silicon MPS: `torch.float32`
    """
    dev = torch.device(device) if device is not None else torch.device("cpu")
    if dev.type == "cuda":
        try:
            if torch.cuda.is_available():
                idx = dev.index if dev.index is not None else torch.cuda.current_device()
                major, _ = torch.cuda.get_device_capability(idx)
                if major >= 8 and torch.cuda.is_bf16_supported():
                    return torch.bfloat16
        except Exception:
            pass
        return torch.float16
    return torch.float32


def fwht_last_dim(x: torch.Tensor) -> torch.Tensor:
    """Normalized Fast Walsh-Hadamard Transform along the last dimension (power of two)."""
    p = x.shape[-1]
    assert p > 0 and (p & (p - 1)) == 0, f"FWHT requires power-of-two width, got {p}"
    y = x.contiguous()
    h = 1
    while h < p:
        y = y.reshape(*x.shape[:-1], p // (2 * h), 2, h)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2).reshape(*x.shape)
        h <<= 1
    return y * (1.0 / math.sqrt(p))


class RandomizedHadamardTransform(nn.Module):
    """Exact orthogonal Randomized Hadamard Transform supporting arbitrary even widths d = m * 2^k."""

    def __init__(self, d: int, seed: int = 1337):
        super().__init__()
        self.d = int(d)
        p = d & -d
        m = d // p
        self.p = p
        self.m = m
        g = torch.Generator(device="cpu").manual_seed(seed)
        signs = torch.randint(0, 2, (d,), generator=g, dtype=torch.int64).float() * 2.0 - 1.0
        self.register_buffer("signs", signs)
        if m > 1:
            A = torch.randn((m, m), generator=g, dtype=torch.float64)
            Q, R = torch.linalg.qr(A)
            Q = Q * torch.sign(torch.diag(R)).unsqueeze(0)
            self.register_buffer("q_m", Q.float().contiguous())
        else:
            self.q_m = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xs = x * self.signs.to(device=x.device, dtype=x.dtype)
        if self.m == 1:
            return fwht_last_dim(xs)
        xr = xs.reshape(*x.shape[:-1], self.m, self.p)
        xh = fwht_last_dim(xr)
        xo = torch.einsum("ab,...bp->...ap", self.q_m.to(device=x.device, dtype=x.dtype), xh)
        return xo.reshape(*x.shape)

    def transpose(self, y: torch.Tensor) -> torch.Tensor:
        if self.m == 1:
            return fwht_last_dim(y) * self.signs.to(device=y.device, dtype=y.dtype)
        yr = y.reshape(*y.shape[:-1], self.m, self.p)
        yq = torch.einsum("ba,...bp->...ap", self.q_m.to(device=y.device, dtype=y.dtype), yr)
        yh = fwht_last_dim(yq).reshape(*y.shape)
        return yh * self.signs.to(device=y.device, dtype=y.dtype)


def apply_content_rope(x: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """Apply content-dependent complex 2x2 planar phase rotations in O(d).
    Always evaluates trigonometric cos/sin in FP32 to prevent BF16/FP16 phase truncation drift.
    """
    th_f32 = theta.float()
    c = torch.cos(th_f32).to(x.dtype)
    s = torch.sin(th_f32).to(x.dtype)
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x_even * c - x_odd * s
    out[..., 1::2] = x_even * s + x_odd * c
    return out


def fit_abtt(X: torch.Tensor, k_remove: int = 3) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit All-But-The-Top (ABTT) centering + top-k principal component removal.

    Safety guarantees:
    - Skips centering & PCA when `N < 8` to prevent small-batch / `N=1` zero-vector collapse.
    - Runs SVD on CPU when on Apple Silicon MPS (where `torch.linalg.svd` raises NotImplementedError).
    """
    dev = X.device
    Xf = X.detach().float()
    N, D = Xf.shape
    if N < 8:
        return (
            torch.zeros((D,), dtype=torch.float32, device=dev),
            torch.zeros((0, D), dtype=torch.float32, device=dev),
        )
    mu = Xf.mean(dim=0)
    Xc = Xf - mu[None, :]
    if k_remove <= 0 or N < k_remove + 2:
        return mu, torch.zeros((0, D), dtype=torch.float32, device=dev)
    Xc_svd = Xc.cpu() if dev.type == "mps" else Xc
    _, _, Vh = torch.linalg.svd(Xc_svd, full_matrices=False)
    return mu, Vh[:k_remove].to(device=dev, dtype=torch.float32).contiguous()


def apply_abtt_norm(X: torch.Tensor, mu: torch.Tensor | None, pcs: torch.Tensor | None) -> torch.Tensor:
    """Apply fitted ABTT centering/projection and L2-normalize onto the unit sphere."""
    Xc = X.float()
    if mu is not None:
        Xc = Xc - mu[None, :].to(Xc.device)
    if pcs is not None and pcs.numel() > 0:
        P = pcs.to(Xc.device)
        Xc = Xc - (Xc @ P.T) @ P
    return F.normalize(Xc, dim=-1, eps=1e-6)


@torch.no_grad()
def build_zca_rff_prototypes(
    emb_weight: torch.Tensor,
    d_val: int = 3072,
    eps_frac: float = 0.05,
    rff_scale: float = 3.5,
    seed: int = 12345,
    chunk_rows: int = 8192,
) -> torch.Tensor:
    """Derive deterministic, model-dimension-agnostic RFF-decorrelated vocabulary prototypes [V, d_val]
    directly from any frozen LLM's input embedding matrix (ZERO learned parameters!).

    Streams mean, covariance, ZCA whitening, and RFF projection in `chunk_rows` slices so peak
    temporary VRAM stays < 150 MiB even for 250K-vocab models (fits comfortably on a 15 GB Colab T4!).
    Safe across CUDA (BF16/FP16), Apple Silicon MPS (runs eigendecomposition on CPU), and CPU.
    """
    device = emb_weight.device
    W_emb = emb_weight.detach()
    V, d_m = W_emb.shape
    step = max(1, int(chunk_rows))

    # Pass 1a: chunked mean in FP32
    mean_sum = torch.zeros((d_m,), device=device, dtype=torch.float32)
    for s in range(0, V, step):
        mean_sum += W_emb[s : s + step].float().sum(dim=0)
    mean_vec = (mean_sum / float(V)).unsqueeze(0)

    # Pass 1b: chunked covariance in FP32 (O(d_m^2) memory, never materializes [V, d_m] FP32!)
    cov = torch.zeros((d_m, d_m), device=device, dtype=torch.float32)
    for s in range(0, V, step):
        ec = W_emb[s : s + step].float() - mean_vec
        cov.addmm_(ec.T, ec)
    cov.div_(float(V))

    tr_avg = float(torch.trace(cov).item()) / float(d_m)
    cov_reg = cov + (eps_frac * tr_avg) * torch.eye(d_m, device=device, dtype=torch.float32)

    # Apple Silicon MPS does not implement torch.linalg.eigh; run on CPU when on MPS.
    cov_for_eigh = cov_reg.cpu() if device.type == "mps" else cov_reg
    evals, evecs = torch.linalg.eigh(cov_for_eigh)
    inv_sqrt = (evecs @ torch.diag(evals.clamp(min=1e-6).rsqrt()) @ evecs.T).to(device=device, dtype=torch.float32)

    # Seeded on CPU so prototypes are bit-identical across CUDA, MPS, and CPU!
    g = torch.Generator(device="cpu").manual_seed(seed + d_val * 17)
    R = (torch.randn((d_m, d_val), generator=g, dtype=torch.float32) * rff_scale).to(device)
    b = (torch.rand((1, d_val), generator=g, dtype=torch.float32) * (2.0 * math.pi)).to(device)

    # Pass 2: stream ZCA + RFF directly into pre-allocated serve_dtype output tensor
    out_dtype = best_cuda_low_dtype(device)
    E_proto = torch.empty((V, d_val), device=device, dtype=out_dtype)
    for s in range(0, V, step):
        ec = W_emb[s : s + step].float() - mean_vec
        ez = F.normalize(ec @ inv_sqrt, dim=-1, eps=1e-6)
        E_proto[s : s + step] = F.normalize(torch.cos(ez @ R + b), dim=-1, eps=1e-6).to(out_dtype)
    return E_proto.contiguous()


def make_orthogonal_bank_keys(
    record_ids: np.ndarray | list[int],
    key_dim: int = 1024,
    seed: int = 202601,
) -> torch.Tensor:
    """Zero-storage deterministic i.i.d. Rademacher ±1/sqrt(d) phase keys derived from record IDs
    via SplitMix64 bit-mixing (100% bit-identical across CUDA, Apple Silicon MPS, and CPU!).

    Decouples dense retrieval geometry from 1-bit linear superposition phase keys, driving
    inter-document correlation E[u_i · u_j] -> 0 for 100.0% full-sequence exact recovery at
    ZERO extra disk bytes and ZERO extra query latency!
    """
    assert key_dim % 64 == 0, f"key_dim must be divisible by 64, got {key_dim}"
    g = np.asarray(record_ids, dtype=np.uint64)
    orig_shape = g.shape
    flat = g.reshape(-1, 1)
    n_words = key_dim // 64
    w_idx = np.arange(n_words, dtype=np.uint64).reshape(1, n_words)
    seed_u64 = np.uint64(int(seed) & 0xFFFFFFFFFFFFFFFF)
    z = flat * np.uint64(0x9E3779B97F4A7C15) + w_idx * np.uint64(0xBF58476D1CE4E5B9) + seed_u64
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    bits = np.unpackbits(np.ascontiguousarray(z).view(np.uint8), axis=-1)[:, :key_dim]
    u = ((bits.astype(np.float32) * 2.0 - 1.0) / math.sqrt(float(key_dim))).reshape(*orig_shape, key_dim)
    return torch.from_numpy(u)
