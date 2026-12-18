# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Shared Ascend FP32 matrix kernels and Cube launch helpers."""

import contextlib
import os
import threading
from functools import lru_cache

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, libtuner

_BLOCKIFY_LOCK = threading.RLock()


@contextlib.contextmanager
def _blockified():
    # Some A2/A3 compiler versions still read the environment when emitting the
    # blockify pass, even if the launcher accepts a per-kernel option.
    with _BLOCKIFY_LOCK:
        previous = os.environ.get("TRITON_ALL_BLOCKS_PARALLEL")
        os.environ["TRITON_ALL_BLOCKS_PARALLEL"] = "1"
        try:
            yield
        finally:
            if previous is None:
                os.environ.pop("TRITON_ALL_BLOCKS_PARALLEL", None)
            else:
                os.environ["TRITON_ALL_BLOCKS_PARALLEL"] = previous


@lru_cache(maxsize=None)
def _mm_cube_cores(device):
    return getattr(torch_device_fn.get_device_properties(device), "cube_core_num", 0)


@libentry()
@triton.jit(do_not_specialize=["alpha", "beta"])
def _fast_fp32_kernel(
    A,
    B,
    Bias,
    C,
    alpha,
    beta,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    AM: tl.constexpr,
    AK: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
    IM: tl.constexpr,
    IN: tl.constexpr,
    CM: tl.constexpr,
    CN: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    ZERO_BETA: tl.constexpr,
    TM: tl.constexpr,
    TN: tl.constexpr,
    TK: tl.constexpr,
    PARTS: tl.constexpr,
):
    pid = tl.program_id(0)
    part = tl.program_id(1)
    grid_n = tl.cdiv(N, TN)
    rows = pid // grid_n * TM + tl.arange(0, TM)
    cols = pid % grid_n * TN + tl.arange(0, TN)
    rk = tl.arange(0, TK)
    # Contiguous K segments expose parallelism without interleaved input jumps.
    part_k: tl.constexpr = tl.cdiv(K, TK * PARTS) * TK
    start = part * part_k
    acc = tl.zeros((TM, TN), tl.float32)
    for step in range(tl.cdiv(part_k, TK)):
        kk = start + step * TK + rk
        a = tl.load(
            A + rows[:, None] * AM + kk[None, :] * AK,
            (rows[:, None] < M) & (kk[None, :] < K),
            other=0,
        )
        b = tl.load(
            B + kk[:, None] * BK + cols[None, :] * BN,
            (kk[:, None] < K) & (cols[None, :] < N),
            other=0,
        )
        acc = tl.dot(a, b, acc, input_precision="hf32")
    if PARTS == 1:
        acc *= alpha
        if HAS_BIAS and not ZERO_BETA:
            bias = tl.load(
                Bias + rows[:, None] * IM + cols[None, :] * IN,
                (rows[:, None] < M) & (cols[None, :] < N),
                other=0,
            )
            acc += bias.to(tl.float32) * beta
        offset = rows[:, None] * CM + cols[None, :] * CN
    else:
        offset = part * M * N + rows[:, None] * N + cols[None, :]
    tl.store(C + offset, acc, (rows[:, None] < M) & (cols[None, :] < N))


@libentry()
@triton.jit
def _fast_fp32_finish(
    P,
    Bias,
    C,
    alpha,
    beta,
    M: tl.constexpr,
    N: tl.constexpr,
    PARTS: tl.constexpr,
    IM: tl.constexpr,
    IN: tl.constexpr,
    CM: tl.constexpr,
    CN: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    ZERO_BETA: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    part = tl.arange(0, PARTS)
    values = tl.load(
        P + part[None, :] * M * N + index[:, None], index[:, None] < M * N, other=0
    )
    acc = tl.sum(values, axis=1) * alpha
    row = index // N
    col = index % N
    if HAS_BIAS and not ZERO_BETA:
        bias = tl.load(Bias + row * IM + col * IN, index < M * N, other=0)
        acc += bias.to(tl.float32) * beta
    tl.store(C + row * CM + col * CN, acc, index < M * N)


@libentry()
@triton.jit
def _fast_fp32_copy(
    X,
    Y,
    M: tl.constexpr,
    N: tl.constexpr,
    YM: tl.constexpr,
    YN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(X + index, index < M * N, other=0)
    tl.store(Y + index // N * YM + index % N * YN, value, index < M * N)


def _prune_grouped_fp32(configs, named_args, **kwargs):
    args = {**named_args, **kwargs}
    if args["K"] < 16:
        return [
            c
            for c in configs
            if c.kwargs["TK"] == 16
            and (args["IM"] == 0 or c.kwargs["TM"] * c.kwargs["TN"] <= 8192)
        ]
    max_k = 1 << (args["K"].bit_length() - 1)
    return [c for c in configs if 128 <= c.kwargs["TK"] <= max_k]


@libentry()
@libtuner(
    configs=[
        triton.Config(dict(TM=m, TN=n, TK=k, GROUP_M=8), num_warps=4, num_stages=2)
        for m, n, k in (
            (32, 128, 16),
            (64, 128, 16),
            (128, 128, 16),
            (64, 128, 128),
            (128, 128, 128),
            (128, 256, 128),
            (256, 128, 128),
            (128, 128, 256),
        )
    ],
    key=[
        "M",
        "N",
        "K",
        "RHS_LAYOUT",
        "INPUT_PRECISION",
        "AM",
        "AK",
        "BK",
        "BN",
        "HAS_BIAS",
        "ZERO_BETA",
        "IM",
        "IN",
        "CM",
        "CN",
    ],
    prune_configs_by={"early_config_prune": _prune_grouped_fp32},
)
@triton.jit(do_not_specialize=["alpha", "beta"])
def _grouped_fp32_kernel(
    A,
    B,
    Bias,
    C,
    alpha,
    beta,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    AM: tl.constexpr,
    AK: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
    IM: tl.constexpr,
    IN: tl.constexpr,
    CM: tl.constexpr,
    CN: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    ZERO_BETA: tl.constexpr,
    RHS_LAYOUT: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
    TM: tl.constexpr,
    TN: tl.constexpr,
    TK: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    gm = tl.cdiv(M, TM)
    gn = tl.cdiv(N, TN)
    width = GROUP_M * gn
    group = pid // width
    size = tl.minimum(gm - group * GROUP_M, GROUP_M)
    pm = group * GROUP_M + pid % size
    pn = (pid % width) // size
    rows = pm * TM + tl.arange(0, TM)
    cols = pn * TN + tl.arange(0, TN)
    rk = tl.arange(0, TK)
    acc = tl.zeros((TM, TN), tl.float32)
    for block in range(tl.cdiv(K, TK)):
        kk = block * TK + rk
        a = tl.load(
            A + rows[:, None] * AM + kk[None, :] * AK,
            (rows[:, None] < M) & (kk[None, :] < K),
            other=0,
        )
        b = tl.load(
            B + kk[:, None] * BK + cols[None, :] * BN,
            (kk[:, None] < K) & (cols[None, :] < N),
            other=0,
        )
        acc = tl.dot(a, b, acc, input_precision=INPUT_PRECISION)
    acc *= alpha
    if HAS_BIAS and not ZERO_BETA:
        if IM == 0 and IN == 0:
            value = tl.load(Bias)
        elif IM == 0:
            value = tl.load(Bias + cols * IN, cols < N, other=0)[None, :]
        else:
            value = tl.load(
                Bias + rows[:, None] * IM + cols[None, :] * IN,
                (rows[:, None] < M) & (cols[None, :] < N),
                other=0,
            )
        acc += value.to(tl.float32) * beta
    tl.store(
        C + rows[:, None] * CM + cols[None, :] * CN,
        acc,
        (rows[:, None] < M) & (cols[None, :] < N),
    )


@libentry()
@triton.jit(do_not_specialize=["alpha", "beta"])
def _short_k_fp32_kernel(
    A,
    B,
    Bias,
    C,
    alpha,
    beta,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    AM: tl.constexpr,
    AK: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
    IM: tl.constexpr,
    IN: tl.constexpr,
    CM: tl.constexpr,
    CN: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    ZERO_BETA: tl.constexpr,
    TM: tl.constexpr,
    TN: tl.constexpr,
):
    pid = tl.program_id(0)
    gn = tl.cdiv(N, TN)
    rows = pid // gn * TM + tl.arange(0, TM)
    cols = pid % gn * TN + tl.arange(0, TN)
    acc = tl.zeros((TM, TN), tl.float32)
    # A short exact FP32 outer-product sum avoids padding K to a Cube tile.
    for k in tl.static_range(K):
        a = tl.load(A + rows * AM + k * AK, rows < M, other=0)
        b = tl.load(B + k * BK + cols * BN, cols < N, other=0)
        acc = acc + a[:, None] * b[None, :]
    acc *= alpha
    if HAS_BIAS and not ZERO_BETA:
        value = tl.load(
            Bias + rows[:, None] * IM + cols[None, :] * IN,
            (rows[:, None] < M) & (cols[None, :] < N),
            other=0,
        )
        acc += value * beta
    tl.store(
        C + rows[:, None] * CM + cols[None, :] * CN,
        acc,
        (rows[:, None] < M) & (cols[None, :] < N),
    )


@libentry()
@triton.jit(do_not_specialize=["alpha", "beta"])
def _short_k_packed_fp32_kernel(
    A,
    B,
    Bias,
    C,
    alpha,
    beta,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    AM: tl.constexpr,
    AK: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
    IM: tl.constexpr,
    IN: tl.constexpr,
    CM: tl.constexpr,
    CN: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    ZERO_BETA: tl.constexpr,
    TM: tl.constexpr,
    TN: tl.constexpr,
    GRID: tl.constexpr,
):
    # Both operands are loaded along contiguous short feature vectors before
    # deinterleaving. No strided scalar gather is needed for each outer product.
    gn: tl.constexpr = tl.cdiv(N, TN)
    kk = tl.arange(0, 4)
    for work in range(tl.program_id(0), tl.cdiv(M, TM) * gn, GRID):
        rows = (work // gn).to(tl.int64) * TM + tl.arange(0, TM)
        cols = (work % gn).to(tl.int64) * TN + tl.arange(0, TN)
        av = tl.load(
            A + rows[:, None] * AM + kk[None, :] * AK,
            (rows[:, None] < M) & (kk[None, :] < K),
            other=0,
        ).reshape((TM, 2, 2))
        bv = tl.load(
            B + cols[:, None] * BN + kk[None, :] * BK,
            (cols[:, None] < N) & (kk[None, :] < K),
            other=0,
        ).reshape((TN, 2, 2))
        a02, a13 = tl.split(av)
        a0, a2 = tl.split(a02)
        a1, a3 = tl.split(a13)
        b02, b13 = tl.split(bv)
        b0, b2 = tl.split(b02)
        b1, b3 = tl.split(b13)
        acc = a0[:, None] * b0[None, :]
        acc = acc + a1[:, None] * b1[None, :]
        acc = acc + a2[:, None] * b2[None, :]
        acc = acc + a3[:, None] * b3[None, :]
        acc = acc * alpha
        if HAS_BIAS and not ZERO_BETA:
            if IM == 0:
                bias = tl.load(Bias + cols * IN, cols < N, other=0)[None, :]
            else:
                bias = tl.load(
                    Bias + rows[:, None] * IM + cols[None, :] * IN,
                    (rows[:, None] < M) & (cols[None, :] < N),
                    other=0,
                )
            acc = acc + bias * beta
        tl.store(
            C + rows[:, None] * CM + cols[None, :] * CN,
            acc,
            (rows[:, None] < M) & (cols[None, :] < N),
        )


@libentry()
@triton.jit(do_not_specialize=["beta"])
def _zero_alpha_fp32_kernel(
    Bias,
    C,
    beta,
    M: tl.constexpr,
    N: tl.constexpr,
    IM: tl.constexpr,
    IN: tl.constexpr,
    CM: tl.constexpr,
    CN: tl.constexpr,
    ZERO_BETA: tl.constexpr,
    BLOCK: tl.constexpr,
):
    indices = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    rows, cols = indices // N, indices % N
    mask = indices < M * N
    if ZERO_BETA:
        value = tl.full((BLOCK,), 0, tl.float32)
    else:
        value = tl.load(Bias + rows * IM + cols * IN, mask, other=0).to(tl.float32)
        value = value * beta
    tl.store(C + rows * CM + cols * CN, value, mask)


def _copy_fast_alias(target, out, aliased):
    if aliased:
        with torch_device_fn.device(out.device):
            _fast_fp32_copy[(triton.cdiv(out.numel(), 1024),)](
                target,
                out,
                *out.shape,
                *out.stride(),
                1024,
                num_warps=4,
                multibuffer=False,
            )
    return out


def _use_fast_fp32(a, b, out=None):
    return (
        a.dtype == b.dtype == torch.float32
        and (out is None or out.dtype == torch.float32)
        and (a.shape[1] < 16 or torch_device_fn.matmul.allow_hf32)
    )


def _launch_fast_fp32(a, b, out, bias=None, alpha=1, beta=1):
    assert a.ndim == b.ndim == 2 and a.shape[1] == b.shape[0], "incompatible dimensions"
    m, k = a.shape
    n = b.shape[1]
    assert out.shape == (m, n), "incompatible output shape"
    if m == 0 or n == 0:
        return out
    # Preserve aliased operands without framework clones or matrix fallback.
    aliased = any(torch._C._is_alias_of(out, x) for x in (a, b, bias) if x is not None)
    target = torch.empty((m, n), device=out.device, dtype=out.dtype) if aliased else out
    am, ak = a.stride()
    bk, bn = b.stride()
    cm, cn = target.stride()
    im = inn = 0
    if bias is not None:
        shape = (1,) * (2 - bias.ndim) + tuple(bias.shape)
        strides = (0,) * (2 - bias.ndim) + tuple(bias.stride())
        assert all(
            d in (1, size) for d, size in zip(shape, (m, n))
        ), "incompatible bias"
        im = 0 if shape[0] == 1 else strides[0]
        inn = 0 if shape[1] == 1 else strides[1]
    # Native addmm ignores both matrices when alpha is zero. Multiplying an
    # already computed NaN/Inf product by zero would not preserve that contract.
    if alpha == 0 and bias is not None:
        with torch_device_fn.device(out.device), _blockified():
            _zero_alpha_fp32_kernel[(triton.cdiv(m * n, 1024),)](
                bias,
                target,
                beta,
                m,
                n,
                im,
                inn,
                cm,
                cn,
                beta == 0,
                1024,
                num_warps=4,
                multibuffer=False,
            )
        return _copy_fast_alias(target, out, aliased)
    # Contiguous short feature vectors are deinterleaved once before their
    # FP32 outer products. Fully populated feature vectors avoid masked gather
    # temporaries; other short reductions retain their validated Cube path.
    # A bounded Vector grid amortizes large-output work.
    if (
        k == 4
        and m * n >= 262144
        and n >= 128
        and ak == bk == 1
        and am == k
        and bn == k
        and cn == 1
        and cm >= n
        and (im == 0 or beta == 0)
    ):
        tm, tn = 32, min(512, triton.next_power_of_2(n))
        tiles = triton.cdiv(m, tm) * triton.cdiv(n, tn)
        grid = min(2 * _mm_cube_cores(out.device.index), tiles)
        with torch_device_fn.device(out.device), _blockified():
            _short_k_packed_fp32_kernel[(grid,)](
                a,
                b,
                bias if bias is not None else a,
                target,
                alpha,
                beta,
                m,
                n,
                k,
                am,
                ak,
                bk,
                bn,
                im,
                inn,
                cm,
                cn,
                bias is not None,
                beta == 0,
                tm,
                tn,
                grid,
                num_warps=4,
                multibuffer=False,
                sync_solver=True,
            )
        return _copy_fast_alias(target, out, aliased)
    if k < 16 and m * n <= 4096:
        tm, tn = (16, 256) if k <= 8 else (8, 128)
        with torch_device_fn.device(out.device), _blockified():
            _short_k_fp32_kernel[(triton.cdiv(m, tm) * triton.cdiv(n, tn),)](
                a,
                b,
                bias if bias is not None else a,
                target,
                alpha,
                beta,
                m,
                n,
                k,
                am,
                ak,
                bk,
                bn,
                im,
                inn,
                cm,
                cn,
                bias is not None,
                beta == 0,
                tm,
                tn,
                num_warps=4,
                multibuffer=False,
                sync_solver=True,
            )
        return _copy_fast_alias(target, out, aliased)
    if k < 16 or (m >= 4096 and n >= 128 and k >= 128 and ak == 1 and min(bk, bn) == 1):

        def grid(meta):
            return (triton.cdiv(m, meta["TM"]) * triton.cdiv(n, meta["TN"]),)

        with torch_device_fn.device(out.device), _blockified():
            _grouped_fp32_kernel[grid](
                a,
                b,
                bias if bias is not None else a,
                target,
                alpha,
                beta,
                m,
                n,
                k,
                am,
                ak,
                bk,
                bn,
                im,
                inn,
                cm,
                cn,
                bias is not None,
                beta == 0,
                RHS_LAYOUT=1 if bn == 1 else 2,
                INPUT_PRECISION="ieee" if k < 16 else "hf32",
                multibuffer=k >= 16,
                sync_solver=(bn == 1),
            )
        return _copy_fast_alias(target, out, aliased)
    # Exchange matrix roles through strides; no physical transpose is needed.
    if n < 16 and m >= 16:
        a, b = b, a
        am, ak, bk, bn = bn, bk, ak, am
        m, n = n, m
        cm, cn = cn, cm
        im, inn = inn, im
    cores = _mm_cube_cores(a.device.index)
    tm = min(128, max(16, triton.next_power_of_2(m)))
    tn = min(512 if m < 16 else 128, max(16, triton.next_power_of_2(n)))
    # Restrict this pipeline to complete output and K-partition tiles.
    # A ragged boundary regressed in measurement; retain its existing path.
    narrow_long_pipeline = (
        1 <= m <= 8
        and 256 <= n <= 1024
        and k >= 65536
        and n % 256 == 0
        and am == 1
        and ak == m
        and bk == n
        and bn == 1
    )
    if narrow_long_pipeline:
        candidate_parts = triton.next_power_of_2(
            triton.cdiv(2 * cores, triton.cdiv(n, 256))
        )
        narrow_long_pipeline = k % (128 * candidate_parts) == 0
    if narrow_long_pipeline:
        tn = 256
    # Keep a short reduction tile within K; masked oversized Cube tiles can
    # miscompile on the supported Ascend stack (covered by vector-bias tests).
    tk = min(128 if tn > 128 else 256, max(16, 1 << (max(k, 1).bit_length() - 1)))
    # Gathered/broadcast tiles need extra UB temporaries; bound their dimensions.
    if min(a.stride()) != 1 or min(b.stride()) != 1:
        tm, tn, tk = min(tm, 64), min(tn, 64), min(tk, 64)
    tiles = triton.cdiv(m, tm) * triton.cdiv(n, tn)
    waves = 2 if narrow_long_pipeline else 1
    desired = triton.next_power_of_2(triton.cdiv(waves * cores, tiles))
    work_limit = max(1, k // (4 * tk))
    work_limit = 1 << (work_limit.bit_length() - 1)
    # A half-full Cube wave already amortizes this reduction. Splitting it
    # adds a second launch and disables the single-part pipeline.
    parts = 1 if 2 * tiles >= cores else min(desired, work_limit)
    # Fully masked K partitions must not contribute nonzero partial results.
    # Keep the power-of-two reduction layout and require valid work per part.
    while parts > 1 and (parts - 1) * triton.cdiv(k, tk * parts) * tk >= k:
        parts //= 2
    partial = (
        torch.empty((parts, m, n), device=out.device, dtype=torch.float32)
        if parts > 1
        else target
    )
    with torch_device_fn.device(out.device), _blockified():
        _fast_fp32_kernel[(tiles, parts)](
            a,
            b,
            bias if bias is not None else a,
            partial,
            alpha,
            beta,
            m,
            n,
            k,
            am,
            ak,
            bk,
            bn,
            im,
            inn,
            cm,
            cn,
            bias is not None,
            beta == 0,
            tm,
            tn,
            tk,
            parts,
            num_warps=4,
            num_stages=2,
            # Two FP32 input buffers must fit the tested 512-KiB CBUF budget.
            multibuffer=(
                (parts == 1 or narrow_long_pipeline)
                and 2 * 4 * tk * (tm + tn) <= 512 * 1024
            ),
            unit_flag=False,
            sync_solver=(ak == 1 and bn == 1),
        )
        if parts > 1:
            _fast_fp32_finish[(triton.cdiv(m * n, 32),)](
                partial,
                bias if bias is not None else a,
                target,
                alpha,
                beta,
                m,
                n,
                parts,
                im,
                inn,
                cm,
                cn,
                bias is not None,
                beta == 0,
                32,
                num_warps=4,
                multibuffer=False,
            )
    return _copy_fast_alias(target, out, aliased)
