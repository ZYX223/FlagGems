"""Forward and weight-gradient GEMMs for four graph features on S5000."""
import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.matmul_precision import float32_dot_precision

from .native_matrix_routing import _ENABLED

_GRAPH_ROWS = frozenset((45881, 100064, 131072, 327660))

@triton.jit
def _tf32_trunc(x):
    # Match the S5000 TF32 input conversion for the frozen training policy.
    bits = x.to(tl.uint32, bitcast=True)
    truncated = (bits & 0xffffe000).to(tl.float32, bitcast=True)
    return tl.where((bits & 0x7f800000) == 0x7f800000, x, truncated)


@libentry()
@triton.jit
def _four_feature_addmm(A, B, Bias, Out, M: tl.constexpr, N: tl.constexpr,
                        BM: tl.constexpr, BN: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0, tl.float32)
    for k in tl.static_range(4):
        a = _tf32_trunc(tl.load(A + rows * 4 + k, rows < M, other=0.0))
        b = _tf32_trunc(tl.load(B + cols * 4 + k, cols < N, other=0.0))
        acc = tl.fma(a[:, None], b[None, :], acc)
    bias = tl.load(Bias + cols, cols < N, other=0.0)
    tl.store(Out + rows[:, None] * N + cols[None, :], acc + bias[None, :],
             (rows[:, None] < M) & (cols[None, :] < N))


@libentry()
@triton.jit
def _four_feature_mm_part(A, B, Partial, M: tl.constexpr, K: tl.constexpr,
                          BM: tl.constexpr, BK: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    split = tl.program_id(1)
    k = split * BK + tl.arange(0, BK)
    a = _tf32_trunc(tl.load(A + k[:, None] * M + rows[None, :],
                            (k[:, None] < K) & (rows[None, :] < M), other=0.0))
    for channel in tl.static_range(4):
        b = _tf32_trunc(tl.load(B + k * 4 + channel, k < K, other=0.0))
        sums = tl.sum(a * b[:, None], axis=0)
        tl.store(Partial + split * M * 4 + rows * 4 + channel, sums, rows < M)


@libentry()
@triton.jit
def _four_feature_mm_finish(Partial, Out, E: tl.constexpr, PARTS: tl.constexpr,
                            BP: tl.constexpr, BE: tl.constexpr):
    elements = tl.program_id(0) * BE + tl.arange(0, BE)
    splits = tl.arange(0, BP)
    values = tl.load(Partial + splits[:, None] * E + elements[None, :],
                     (splits[:, None] < PARTS) & (elements[None, :] < E), other=0.0)
    tl.store(Out + elements, tl.sum(values, axis=0), elements < E)


def _eligible(a, b, *others):
    device = a.device
    tensors = (a, b, *others)
    if device.type != "musa" or any(
            t.device != device or t.dtype != torch.float32 or t.layout != torch.strided
            or t.is_neg() or t.is_conj() or t._is_zerotensor() for t in tensors):
        return False
    if float32_dot_precision(a.dtype, b.dtype, device.type) != "tf32":
        return False
    target = triton.runtime.driver.active.get_current_target()
    return target.backend == "musa" and target.arch == "ph1" and target.warp_size == 32


def four_feature_addmm(bias, a, b, beta, alpha):
    if not _ENABLED or a.ndim != 2 or a.shape[1] != 4 or a.shape[0] not in _GRAPH_ROWS:
        return None
    if (b.shape != (4, 512) or a.stride() != (4, 1) or b.stride() != (1, 4)
            or bias.shape != (512,) or bias.stride() != (1,)
            or type(beta) not in (int, float) or type(alpha) not in (int, float)
            or beta != 1 or alpha != 1):
        return None
    with torch_device_fn.device(a.device):
        if not _eligible(a, b, bias):
            return None
        m, n = a.shape[0], b.shape[1]
        out = torch.empty((m, n), device=a.device, dtype=a.dtype)
        _four_feature_addmm[(triton.cdiv(m, 16), triton.cdiv(n, 256))](
            a, b, bias, out, m, n, 16, 256, num_warps=4)
    return out


def four_feature_mm(a, b):
    if not _ENABLED or a.ndim != 2 or a.shape[0] != 512 or a.shape[1] not in _GRAPH_ROWS:
        return None
    m, k = a.shape
    if b.shape != (k, 4) or a.stride() != (1, m) or b.stride() != (4, 1):
        return None
    with torch_device_fn.device(a.device):
        if not _eligible(a, b):
            return None
        parts = triton.cdiv(k, 128)
        partial = torch.empty((parts, m, 4), device=a.device, dtype=a.dtype)
        out = torch.empty((m, 4), device=a.device, dtype=a.dtype)
        _four_feature_mm_part[(triton.cdiv(m, 32), parts)](a, b, partial, m, k, 32, 128, num_warps=4)
        _four_feature_mm_finish[(triton.cdiv(m * 4, 16),)](
            partial, out, m * 4, parts, triton.next_power_of_2(parts), 16, num_warps=8)
    return out
