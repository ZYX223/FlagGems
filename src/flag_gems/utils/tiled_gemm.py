# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dense FP32 tile operations shared by vendor GEMM implementations."""

import os

import torch
import triton
import triton.language as tl


def fast_fp32(a, b):
    if os.environ.get("FLAGGEMS_EXPERIMENTAL_TILED_GEMM") != "1":
        return False
    if not (
        a.ndim == b.ndim == 2
        and a.shape[1] == b.shape[0]
        and a.device == b.device
        and a.dtype == b.dtype == torch.float32
    ):
        return False
    if any(
        x.layout != torch.strided
        or x.is_neg()
        or not (x.is_contiguous() or x.T.is_contiguous())
        for x in (a, b)
    ):
        return False
    if min(*a.shape, b.shape[1]) <= 0:
        return False
    # All kernel offsets, including partial buffers, must fit int32.
    if max(a.numel(), b.numel(), a.shape[0] * b.shape[1]) >= 2**30:
        return False
    if a.device.type == "musa":
        musa = getattr(torch.backends, "musa", None)
        backend = (
            getattr(musa, "matmul", None)
            if musa is not None
            else getattr(torch.backends, "mudnn", None)
        )
        return bool(getattr(backend, "allow_tf32", False))
    if a.device.type == "npu":
        return bool(getattr(torch.npu.matmul, "allow_hf32", False))
    if a.device.type != "cuda":
        return False
    backend = torch.backends.cuda.matmul
    if (
        not getattr(torch.version, "hip", None)
        and hasattr(backend, "fp32_precision")
        and hasattr(getattr(torch.backends.cudnn, "conv", None), "fp32_precision")
    ):
        return backend.fp32_precision == "tf32"
    return backend.allow_tf32


@triton.jit
def _rne(x):
    bits = x.to(tl.uint32, bitcast=True)
    special = (bits & 0x7F800000) == 0x7F800000
    rounded = (bits + 0xFFF + ((bits >> 13) & 1)) & 0xFFFFE000
    return tl.where(special, x, rounded.to(tl.float32, bitcast=True))


@triton.jit
def _round_dense(X, Y, count, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + i, i < count, other=0.0)
    tl.store(Y + i, _rne(x), i < count)


def _prepare(x):
    # Only dense matrices reach here. Preserve transposed operands and never
    # reuse a rounded tensor after a weight update.
    y = torch.empty_like(x)
    _round_dense[(triton.cdiv(x.numel(), 4096),)](x, y, x.numel(), 4096, num_warps=4)
    return y


@triton.jit
def _tiles(
    A,
    B,
    C,
    Bias,
    M,
    N,
    K,
    am,
    ak,
    bk,
    bn,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SPLITS: tl.constexpr,
    PRECISION: tl.constexpr,
    INLINE_RNE: tl.constexpr,
    SILU: tl.constexpr,
):
    pid = tl.program_id(0)
    split = tl.program_id(1)
    gm = tl.cdiv(M, BM)
    gn = tl.cdiv(N, BN)
    first = pid // (8 * gn) * 8
    group = tl.minimum(gm - first, 8)
    local = pid % (8 * gn)
    row = first + local % group
    col = local // group
    m = row * BM + tl.arange(0, BM)
    n = col * BN + tl.arange(0, BN)
    tiles = tl.cdiv(K, BK)
    per_split = tl.cdiv(tiles, SPLITS)
    acc = tl.zeros((BM, BN), tl.float32)
    for t in range(split * per_split, tl.minimum((split + 1) * per_split, tiles)):
        k = t * BK + tl.arange(0, BK)
        a = tl.load(
            A + m[:, None] * am + k[None, :] * ak,
            (m[:, None] < M) & (k[None, :] < K),
            other=0.0,
        )
        b = tl.load(
            B + k[:, None] * bk + n[None, :] * bn,
            (k[:, None] < K) & (n[None, :] < N),
            other=0.0,
        )
        if INLINE_RNE:
            a = _rne(a)
            b = _rne(b)
        if PRECISION == "hf32":
            acc = tl.dot(a, b, acc, input_precision=PRECISION)
        else:
            acc += tl.dot(a, b, input_precision=PRECISION, out_dtype=tl.float32)
    if Bias is not None:
        acc += tl.load(Bias + n, n < N, other=0.0)[None, :]
    if SILU:
        acc = acc / (1.0 + tl.exp(-acc))
    dst = C + split * M * N + m[:, None] * N + n[None, :]
    if ((row + 1) * BM <= M) & ((col + 1) * BN <= N):
        tl.store(dst, acc)
    else:
        tl.store(dst, acc, (m[:, None] < M) & (n[None, :] < N))


@triton.jit
def _finish(P, C, count, SPLITS: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), tl.float32)
    for s in tl.static_range(SPLITS):
        acc += tl.load(P + s * count + i, i < count, other=0.0)
    tl.store(C + i, acc, i < count)


def tiled_mm(
    a,
    b,
    *,
    tile,
    splits=1,
    rounding="prepare",
    stages=2,
    warps=4,
    bias=None,
    silu=False,
):
    from flag_gems.runtime import torch_device_fn

    m, k = a.shape
    n = b.shape[1]
    if (bias is not None or silu) and splits != 1:
        raise ValueError("Apply the epilogue only after reduction")
    bm, bn, bk = tile
    with torch_device_fn.device(a.device):
        if rounding == "prepare":
            a, b = _prepare(a), _prepare(b)
        out = torch.empty((m, n), dtype=a.dtype, device=a.device)
        partial = (
            out
            if splits == 1
            else torch.empty((splits, m, n), dtype=a.dtype, device=a.device)
        )
        grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn), splits)
        _tiles[grid](
            a,
            b,
            partial,
            bias,
            m,
            n,
            k,
            *a.stride(),
            *b.stride(),
            bm,
            bn,
            bk,
            splits,
            "hf32" if a.device.type == "npu" else "tf32",
            rounding == "inline",
            silu,
            num_warps=warps,
            num_stages=stages,
        )
        if splits != 1:
            _finish[(triton.cdiv(m * n, 256),)](
                partial, out, m * n, splits, 256, num_warps=4, num_stages=1
            )
        return out


def is_ph1(x):
    from flag_gems.runtime import torch_device_fn

    with torch_device_fn.device(x.device):
        target = triton.runtime.driver.active.get_current_target()
        if target.backend != "musa" or target.warp_size != 32:
            return False
        # Triton 3.2 reports a numeric target on S5000.
        return target.arch == "ph1" or (
            target.arch == 31 and "S5000" in torch_device_fn.get_device_name(x.device)
        )


def feature_bias(bias, a, b, beta, alpha):
    # Only the unit-scale vector epilogue is specialized. In particular,
    # beta=0 must not read bias, even when the bias contains NaNs.
    return (
        type(alpha) in (int, float)
        and type(beta) in (int, float)
        and alpha == beta == 1
        and bias.ndim == 1
        and b.ndim == 2
        and bias.shape == (b.shape[1],)
        and bias.device == a.device
        and bias.dtype == torch.float32
        and bias.layout == torch.strided
        and bias.is_contiguous()
        and not bias.is_neg()
        and fast_fp32(a, b)
    )
