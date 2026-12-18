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

import logging
import weakref
from collections import OrderedDict
from typing import NamedTuple

import torch
import triton
import triton.language as tl

from flag_gems.ops.index_add import _validate_index_add_args
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import dim_compress, libentry
from flag_gems.utils import triton_lang_extension as tle

logger = logging.getLogger(__name__)

_FALLBACK_KEYSET = torch._C.DispatchKeySet(
    torch._C.DispatchKey.CompositeExplicitAutograd
)


@libentry()
@triton.jit
def index_add_kernel(
    inp_ptr,
    out_ptr,
    index_ptr,
    src_ptr,
    M,
    N,
    alpha,
    inp_len,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tle.program_id(axis=0)
    pid_n = tle.program_id(axis=1)

    rows_offset = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    cols_offset = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)[None, :]

    rows_mask = rows_offset < M
    cols_mask = cols_offset < N
    block_mask = rows_mask & cols_mask

    cur_indices = tl.load(index_ptr + cols_offset, mask=cols_mask, other=0)

    inp_off = rows_offset * inp_len + cur_indices
    cur_inp = tl.load(inp_ptr + inp_off, mask=block_mask, other=0.0)

    src_off = rows_offset * N + cols_offset
    cur_src = tl.load(src_ptr + src_off, mask=block_mask, other=0.0)

    result = cur_inp + alpha * cur_src
    tl.store(out_ptr + inp_off, result, mask=block_mask)


@libentry()
@triton.jit
def _index_add_contiguous_suffix_kernel(
    out,
    index,
    src,
    row_count,
    index_len,
    out_dim,
    suffix_size,
    alpha,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ROW_BLOCKS_PER_PROGRAM: tl.constexpr,
    FULL_COLUMNS: tl.constexpr,
    ACCUMULATE_FP32: tl.constexpr,
):
    pid_row_group = tle.program_id(axis=0)
    pid_n = tle.program_id(axis=1)

    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    col_mask = cols < suffix_size
    active_group = pid_row_group > 0

    # Contiguous tensors are viewed as [prefix, index_len, suffix].
    # Row grouping keeps Ascend launch axes within the device limit.  The first
    # row-group is intentionally unused; it absorbs repeated program-0 execution
    # seen during Ascend lowering while preserving atomic-add semantics.
    for block_offset in tl.static_range(0, ROW_BLOCKS_PER_PROGRAM):
        pid_row = (pid_row_group - 1) * ROW_BLOCKS_PER_PROGRAM + block_offset
        # Keep each atomic update one-dimensional.  The Ascend lowering of a
        # [BLOCK_M, BLOCK_N] atomic tile is substantially slower for wide suffixes.
        for row_offset in tl.static_range(0, BLOCK_M):
            row = pid_row * BLOCK_M + row_offset
            row_mask = active_group & (row < row_count)

            # A masked load still needs a valid base address: the unused first
            # row-group has pid_row == -1, so `row` is negative there and both
            # `index + src_dim_idx` and `src + src_offsets` would be computed
            # below the allocation. Masking the lanes does not help, because the
            # Ascend lowering issues the scalar base address regardless and the
            # core traps with
            #   errorStr: The scalar instruction accesses an invalid GM address
            # once that address is not mapped. Whether it is mapped depends on
            # what the caching allocator placed before `src`, which is why this
            # only fired after a larger index_add in the same process. Sanitize
            # the coordinate before decoding, as the flat kernel below does.
            safe_row = tl.where(row_mask, row, 0)

            src_dim_idx = safe_row % index_len
            prefix_idx = safe_row // index_len
            dst_dim_idx = tl.load(index + src_dim_idx, mask=row_mask, other=0).to(
                tl.int64
            )
            valid = row_mask & (dst_dim_idx >= 0) & (dst_dim_idx < out_dim)

            safe_cols = cols
            if not FULL_COLUMNS:
                safe_cols = tl.minimum(cols, suffix_size - 1)
            src_offsets = safe_row * suffix_size + safe_cols
            # Keep the base scalar so complete columns retain vector stores.
            # Masked atomics may still issue zero updates after Ascend lowering.
            out_row = tl.where(valid, prefix_idx * out_dim + dst_dim_idx, 0)
            out_offsets = out_row * suffix_size + safe_cols
            values = tl.load(src + src_offsets, mask=row_mask & col_mask, other=0.0)
            if ACCUMULATE_FP32:
                values = values.to(tl.float32)
            tl.atomic_add(
                out + out_offsets,
                values * alpha,
                mask=valid & col_mask,
                sem="relaxed",
            )


@libentry()
@triton.jit
def _index_add_contiguous_suffix_flat_kernel(
    out,
    index,
    src,
    total_count,
    index_len: tl.constexpr,
    out_dim,
    suffix_size,
    alpha,
    BLOCK_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    ACCUMULATE_FP32: tl.constexpr,
):
    pid_group = tle.program_id(axis=0)

    # A 1D layout handles tiny-suffix updates.  Program 0
    # is a no-op for the same reason as the row-tiled kernel above.
    active_group = pid_group > 0
    for block_offset in tl.static_range(0, BLOCKS_PER_PROGRAM):
        pid = (pid_group - 1) * BLOCKS_PER_PROGRAM + block_offset
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = active_group & (offsets < total_count)

        # A neutral atomic update still needs a valid address. Sanitize the
        # logical coordinate before decoding rows and columns, including pid 0.
        safe_offsets = tl.where(mask, offsets, 0)
        cols = safe_offsets % suffix_size
        rows = safe_offsets // suffix_size
        src_dim_idx = rows % index_len
        prefix_idx = rows // index_len
        dst_dim_idx = tl.load(index + src_dim_idx, mask=mask, other=0).to(tl.int64)
        valid = mask & (dst_dim_idx >= 0) & (dst_dim_idx < out_dim)

        src_offsets = rows * suffix_size + cols
        safe_dst_dim_idx = tl.minimum(tl.maximum(dst_dim_idx, 0), out_dim - 1)
        out_offsets = (prefix_idx * out_dim + safe_dst_dim_idx) * suffix_size + cols
        values = tl.load(src + src_offsets, mask=mask, other=0.0)
        if ACCUMULATE_FP32:
            values = values.to(tl.float32)
        tl.atomic_add(out + out_offsets, values * alpha, mask=valid, sem="relaxed")


def _get_block_config(M, N):
    BLOCK_M = 4 if M < 4096 else 8
    BLOCK_N = max(4, min(512, triton.next_power_of_2(N)))
    return BLOCK_M, BLOCK_N


def _volume(shape):
    value = 1
    for item in shape:
        value *= int(item)
    return value


def _assert_index_in_bounds(index, upper_bound):
    # Validate before scatter so an in-place call leaves its input unchanged on error.
    lower, upper = torch.ops.aten.aminmax.default.redispatch(
        _FALLBACK_KEYSET, index, dim=None, keepdim=False
    )
    assert (
        lower.item() >= 0 and upper.item() < upper_bound
    ), "0 <= index < self.size(dim)"


def _can_use_contiguous_suffix_path(inp, dim, index, src):
    if src.numel() == 0:
        return False
    if not (
        inp.ndim == src.ndim
        and 0 <= dim < inp.ndim
        and index.ndim == 1
        and index.dtype in (torch.int32, torch.int64)
        and inp.dtype == src.dtype
        and index.numel() == src.size(dim)
        and inp.is_contiguous()
        and src.is_contiguous()
        and all(inp.size(i) == src.size(i) for i in range(inp.ndim) if i != dim)
    ):
        return False
    return _volume(src.shape[dim + 1 :]) > 1


def _flat_contiguous_suffix_block_config(total_count):
    block_size = 128
    blocks = triton.cdiv(total_count, block_size)
    blocks_per_program = 1
    if blocks > 65535:
        blocks_per_program = triton.next_power_of_2(triton.cdiv(blocks, 65535))
        if blocks_per_program > 16:
            return None
    return block_size, blocks, blocks_per_program


def _run_contiguous_suffix_flat_path(out, dim, index, src, alpha):
    suffix_size = _volume(src.shape[dim + 1 :])
    row_count = _volume(src.shape[:dim]) * index.numel()
    total_count = row_count * suffix_size
    config = _flat_contiguous_suffix_block_config(total_count)
    if config is None:
        return False

    block_size, blocks, blocks_per_program = config
    grid = (triton.cdiv(blocks, blocks_per_program) + 1,)
    with torch_device_fn.device(out.device):
        _index_add_contiguous_suffix_flat_kernel[grid](
            out,
            index,
            src,
            total_count,
            index.numel(),
            out.size(dim),
            suffix_size,
            alpha,
            BLOCK_SIZE=block_size,
            BLOCKS_PER_PROGRAM=blocks_per_program,
            ACCUMULATE_FP32=(
                out.dtype == torch.float32 and src.dtype == torch.bfloat16
            ),
        )
    return True


def _contiguous_suffix_block_config(row_count, suffix_size):
    block_m = 16
    block_n = 64 if suffix_size <= 64 else 512
    if triton.cdiv(suffix_size, block_n) > 65535:
        return None

    row_blocks = triton.cdiv(row_count, block_m)
    row_blocks_per_program = 1
    if row_blocks > 65535:
        row_blocks_per_program = triton.next_power_of_2(triton.cdiv(row_blocks, 65535))
        if row_blocks_per_program > 16:
            return None
    return block_m, block_n, row_blocks, row_blocks_per_program


def _run_contiguous_suffix_path(out, dim, index, src, alpha):
    suffix_size = _volume(src.shape[dim + 1 :])
    if dim == 0 or suffix_size < 16:
        return _run_contiguous_suffix_flat_path(out, dim, index, src, alpha)

    row_count = _volume(src.shape[:dim]) * index.numel()
    config = _contiguous_suffix_block_config(row_count, suffix_size)
    if config is None:
        return False

    block_m, block_n, row_blocks, row_blocks_per_program = config

    grid = (
        triton.cdiv(row_blocks, row_blocks_per_program) + 1,
        triton.cdiv(suffix_size, block_n),
    )
    with torch_device_fn.device(out.device):
        _index_add_contiguous_suffix_kernel[grid](
            out,
            index,
            src,
            row_count,
            index.numel(),
            out.size(dim),
            suffix_size,
            alpha,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            ROW_BLOCKS_PER_PROGRAM=row_blocks_per_program,
            FULL_COLUMNS=(suffix_size % block_n == 0),
            ACCUMULATE_FP32=(
                out.dtype == torch.float32 and src.dtype == torch.bfloat16
            ),
        )
    return True


def index_add(inp, dim, index, src, alpha=1):
    logger.debug("GEMS_ASCEND INDEX_ADD")

    dim = _validate_index_add_args(inp, dim, index, src)
    if src.numel() == 0:
        return inp.clone(memory_format=torch.contiguous_format)

    inp = inp.contiguous()
    index = index.contiguous()
    src = src.contiguous()

    inp_len = inp.size(dim)
    N = index.numel()
    M = src.numel() // N

    normalized_dim = dim % inp.ndim if -inp.ndim <= dim < inp.ndim else dim
    if _can_use_contiguous_suffix_path(inp, normalized_dim, index, src):
        _assert_index_in_bounds(index, inp.size(dim))
        accumulate_fp32 = inp.dtype == torch.bfloat16
        out = inp.float() if accumulate_fp32 else inp.clone()
        if _run_contiguous_suffix_path(out, normalized_dim, index, src, alpha):
            return out.to(inp.dtype) if accumulate_fp32 else out

    final_dim = inp.ndim - 1
    if dim != final_dim:
        inp = dim_compress(inp, dim)
        src = dim_compress(src, dim)

    out = inp.clone()

    BLOCK_M, BLOCK_N = _get_block_config(M, N)
    grid = (
        triton.cdiv(M, BLOCK_M),
        triton.cdiv(N, BLOCK_N),
    )

    with torch_device_fn.device(inp.device):
        index_add_kernel[grid](
            inp,
            out,
            index,
            src,
            M,
            N,
            alpha,
            inp_len,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
        )

    if dim != final_dim:
        order = list(range(out.ndim - 1))
        order.insert(dim, final_dim)
        return out.permute(order).contiguous()
    else:
        return out


def index_add_(inp, dim, index, src, alpha=1):
    logger.debug("GEMS_ASCEND INDEX_ADD_")

    dim = _validate_index_add_args(inp, dim, index, src)
    if src is inp or index is inp:
        raise RuntimeError(
            "input overlaps with source or index; clone the overlapping tensor "
            "before calling index_add_"
        )
    if src.numel() == 0:
        return inp
    if torch._C._is_alias_of(inp, src) or torch._C._is_alias_of(inp, index):
        raise RuntimeError(
            "input overlaps with source or index; clone the overlapping tensor "
            "before calling index_add_"
        )

    index = index.contiguous()
    src = src.contiguous()

    inp_len = inp.size(dim)
    N = index.numel()
    M = src.numel() // N

    normalized_dim = dim % inp.ndim if -inp.ndim <= dim < inp.ndim else dim
    if _can_use_contiguous_suffix_path(inp, normalized_dim, index, src):
        _assert_index_in_bounds(index, inp.size(dim))
        accumulate_fp32 = inp.dtype == torch.bfloat16
        out = inp.float() if accumulate_fp32 else inp
        if _run_contiguous_suffix_path(out, normalized_dim, index, src, alpha):
            if accumulate_fp32:
                inp.copy_(out)
            return inp

    final_dim = inp.ndim - 1

    if dim != final_dim:
        inp_work = dim_compress(inp.clone().contiguous(), dim)
        src_work = dim_compress(src, dim)
        out_work = inp_work.clone()

        BLOCK_M, BLOCK_N = _get_block_config(M, N)
        grid = (
            triton.cdiv(M, BLOCK_M),
            triton.cdiv(N, BLOCK_N),
        )

        with torch_device_fn.device(inp.device):
            index_add_kernel[grid](
                inp_work,
                out_work,
                index,
                src_work,
                M,
                N,
                alpha,
                inp_len,
                BLOCK_M=BLOCK_M,
                BLOCK_N=BLOCK_N,
            )

        order = list(range(out_work.ndim - 1))
        order.insert(dim, final_dim)
        inp_work = out_work.permute(order).contiguous()
        inp.copy_(inp_work)
    else:
        inp_contig = inp.contiguous()
        out_contig = inp_contig.clone()

        BLOCK_M, BLOCK_N = _get_block_config(M, N)
        grid = (
            triton.cdiv(M, BLOCK_M),
            triton.cdiv(N, BLOCK_N),
        )

        with torch_device_fn.device(inp.device):
            index_add_kernel[grid](
                inp_contig,
                out_contig,
                index,
                src,
                M,
                N,
                alpha,
                inp_len,
                BLOCK_M=BLOCK_M,
                BLOCK_N=BLOCK_N,
            )

        if inp.is_contiguous():
            inp.copy_(out_contig)
        else:
            inp.copy_(out_contig)

    return inp


@libentry()
@triton.jit
def _run_heads(
    Index,
    Prefix,
    Counts,
    Bad,
    E: tl.constexpr,
    N: tl.constexpr,
    IS: tl.constexpr,
    ROW_LIMIT: tl.constexpr,
    NB: tl.constexpr,
    GRID: tl.constexpr,
    BLOCK: tl.constexpr,
):
    for block in range(tle.program_id(0), NB, GRID):
        row = block.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        valid = row < E
        if IS == 0:
            key = tl.load(Index).to(tl.int64)
            invalid = valid & ((key < 0) | (key >= N))
            head = valid & ((row % ROW_LIMIT) == 0)
        else:
            key = tl.load(Index + row * IS, valid, other=0).to(tl.int64)
            previous = tl.load(
                Index + tl.maximum(row - 1, 0) * IS, valid & (row > 0), other=-1
            ).to(tl.int64)
            invalid = valid & ((key < 0) | (key >= N))
            head = valid & (((row % ROW_LIMIT) == 0) | (key != previous))
        prefix = tl.cumsum(head.to(tl.int32), 0)
        tl.store(Prefix + row, prefix, valid)
        tl.store(Counts + block, tl.sum(head.to(tl.int32), 0))
        tl.store(Bad + block, tl.max(invalid.to(tl.int32), 0))


@libentry()
@triton.jit
def _scan_int_blocks(
    X,
    Out,
    Sums,
    N: tl.constexpr,
    NB: tl.constexpr,
    GRID: tl.constexpr,
    BLOCK: tl.constexpr,
):
    for block in range(tle.program_id(0), NB, GRID):
        offset = block.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(X + offset, offset < N, other=0)
        tl.store(Out + offset, tl.cumsum(x, 0), offset < N)
        tl.store(Sums + block, tl.sum(x, 0))


@libentry()
@triton.jit
def _add_scan_offsets(
    Out,
    BlockPrefix,
    N: tl.constexpr,
    NB: tl.constexpr,
    GRID: tl.constexpr,
    BLOCK: tl.constexpr,
):
    for block in range(tle.program_id(0), NB, GRID):
        offset = block.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        base = tl.load(BlockPrefix + tl.maximum(block - 1, 0), block > 0, other=0)
        x = tl.load(Out + offset, offset < N, other=0)
        tl.store(Out + offset, x + base, offset < N)


@libentry()
@triton.jit
def _max_int_blocks(
    X, Out, N: tl.constexpr, NB: tl.constexpr, GRID: tl.constexpr, BLOCK: tl.constexpr
):
    for block in range(tle.program_id(0), NB, GRID):
        offset = block.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(X + offset, offset < N, other=0)
        tl.store(Out + block, tl.max(x, 0))


@libentry()
@triton.jit
def _run_metadata(CountsPrefix, Bad, Meta, NB: tl.constexpr):
    count = tl.load(CountsPrefix + NB - 1)
    invalid = tl.load(Bad)
    tl.store(Meta, count)
    tl.store(Meta + 1, invalid)


@libentry()
@triton.jit
def _write_run_starts(
    Index,
    Prefix,
    BlockPrefix,
    Starts,
    E: tl.constexpr,
    IS: tl.constexpr,
    ROW_LIMIT: tl.constexpr,
    NRUNS: tl.constexpr,
    NB: tl.constexpr,
    GRID: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tle.program_id(0)
    for block in range(pid, NB, GRID):
        row = block.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        valid = row < E
        if IS == 0:
            head = valid & ((row % ROW_LIMIT) == 0)
        else:
            key = tl.load(Index + row * IS, valid, other=0)
            previous = tl.load(
                Index + tl.maximum(row - 1, 0) * IS, valid & (row > 0), other=-1
            )
            head = valid & (((row % ROW_LIMIT) == 0) | (key != previous))
        base = tl.load(BlockPrefix + tl.maximum(block - 1, 0), block > 0, other=0)
        local = tl.load(Prefix + row, valid, other=0)
        run = (base + local - 1).to(tl.int64)
        tl.store(Starts + run, row, head & (run >= 0) & (run < NRUNS))
    if pid == 0:
        tl.store(Starts + NRUNS, E)


@libentry()
@triton.jit
def _prepared_run_scatter(
    Out,
    Index,
    Src,
    Starts,
    alpha,
    B: tl.constexpr,
    N: tl.constexpr,
    E: tl.constexpr,
    C: tl.constexpr,
    NRUNS: tl.constexpr,
    SB: tl.constexpr,
    SE: tl.constexpr,
    SC: tl.constexpr,
    IS: tl.constexpr,
    FC: tl.constexpr,
    NB: tl.constexpr,
    GRID: tl.constexpr,
    BC: tl.constexpr,
):
    group = tle.program_id(0)
    if group > 0:
        for task in range(group - 1, NB, GRID):
            run = (task // FC) % NRUNS
            batch = (task // (FC * NRUNS)).to(tl.int64)
            col = ((task % FC) * BC + tl.arange(0, BC)).to(tl.int64)
            first = tl.load(Starts + run)
            last = tl.load(Starts + run + 1)
            key = tl.load(Index + first * IS).to(tl.int64)
            total = tl.full((BC,), 0.0, tl.float32)
            for row in range(first, last):
                value = tl.load(
                    Src + batch * SB + row * SE + col * SC, col < C, other=0.0
                ).to(tl.float32)
                total += value * alpha
            # Every prepared run is nonempty and bounds-validated. The atomic
            # mask depends only on feature width, never an index-derived flag.
            tl.atomic_add(
                Out + (batch * N + key) * C + col, total, col < C, sem="relaxed"
            )


@libentry()
@triton.jit
def _prepared_src_gradient(
    Grad,
    Index,
    Out,
    alpha,
    B: tl.constexpr,
    N: tl.constexpr,
    E: tl.constexpr,
    C: tl.constexpr,
    GB: tl.constexpr,
    GN: tl.constexpr,
    GC: tl.constexpr,
    IS: tl.constexpr,
    FC: tl.constexpr,
    NB: tl.constexpr,
    GRID: tl.constexpr,
    BC: tl.constexpr,
):
    for task in range(tle.program_id(0), NB, GRID):
        flat_row = (task // FC).to(tl.int64)
        row = flat_row % E
        batch = flat_row // E
        col = ((task % FC) * BC + tl.arange(0, BC)).to(tl.int64)
        key = tl.load(Index + row * IS).to(tl.int64)
        value = tl.load(Grad + batch * GB + key * GN + col * GC, col < C, other=0.0)
        tl.store(Out + flat_row * C + col, value * alpha, col < C)


# Cache run boundaries only. Keys distinguish slices, strides and in-place updates.
_RUN_PLANS = OrderedDict()
_RUN_PLAN_BYTES = 64 * 1024 * 1024
_RUN_PLAN_COUNT = 64


def _index_identity(index, upper, limit):
    root = index
    while root._base is not None:
        root = root._base
    try:
        versions = (root._version, index._version)
    except RuntimeError:
        return root, None
    storage = root.untyped_storage()
    return root, (
        id(root),
        *versions,
        storage.data_ptr(),
        storage.nbytes(),
        str(index.device),
        index.dtype,
        index.storage_offset(),
        index.shape[0],
        index.stride(0),
        upper,
        limit,
    )


def _scan_counts(value):
    n = value.numel()
    blocks = triton.cdiv(n, 1024)
    grid = min(blocks, 4096)
    out = torch.empty_like(value)
    sums = torch.empty(blocks, dtype=torch.int32, device=value.device)
    _scan_int_blocks[(grid,)](value, out, sums, n, blocks, grid, 1024)
    if blocks > 1:
        prefix = _scan_counts(sums)
        _add_scan_offsets[(grid,)](out, prefix, n, blocks, grid, 1024)
    return out


class _RunPlan(NamedTuple):
    root: weakref.ReferenceType
    starts: torch.Tensor
    count: int


def _prepare_runs(index, upper, limit):
    root, key = _index_identity(index, upper, limit)
    if key is not None and key in _RUN_PLANS:
        plan = _RUN_PLANS.pop(key)
        if plan.root() is root:
            _RUN_PLANS[key] = plan
            return plan
    e = index.numel()
    if not 0 < e < 2**31:
        raise ValueError(
            "prepared runs require a nonempty index with fewer than 2^31 entries"
        )
    blocks = triton.cdiv(e, 1024)
    grid = min(blocks, 4096)
    local = torch.empty(e, dtype=torch.int32, device=index.device)
    counts = torch.empty(blocks, dtype=torch.int32, device=index.device)
    bad = torch.empty_like(counts)
    _run_heads[(grid,)](
        index, local, counts, bad, e, upper, index.stride(0), limit, blocks, grid, 1024
    )
    prefix = _scan_counts(counts)
    while bad.numel() > 1:
        n = bad.numel()
        groups = triton.cdiv(n, 1024)
        g = min(groups, 4096)
        reduced = torch.empty(groups, dtype=torch.int32, device=index.device)
        _max_int_blocks[(g,)](bad, reduced, n, groups, g, 1024)
        bad = reduced
    metadata = torch.empty(2, dtype=torch.int32, device=index.device)
    _run_metadata[(1,)](prefix, bad, metadata, blocks)
    count, invalid = metadata.cpu().tolist()
    if invalid:
        raise IndexError("scatter index out of range")
    if not 1 <= count <= e:
        raise RuntimeError("invalid prepared run count")
    if _index_identity(index, upper, limit)[1] != key:
        raise RuntimeError("index changed during preparation")
    starts = torch.empty(count + 1, dtype=torch.int64, device=index.device)
    _write_run_starts[(grid,)](
        index,
        local,
        prefix,
        starts,
        e,
        index.stride(0),
        limit,
        count,
        blocks,
        grid,
        1024,
    )
    plan = _RunPlan(weakref.ref(root), starts, count)
    if key is not None and not starts.is_inference():
        _RUN_PLANS[key] = plan
        while (
            len(_RUN_PLANS) > _RUN_PLAN_COUNT
            or sum(x.starts.numel() * 8 for x in _RUN_PLANS.values()) > _RUN_PLAN_BYTES
        ):
            _RUN_PLANS.popitem(last=False)
    return plan


class _PreparedIndexAdd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, index, src, alpha):
        ctx.save_for_backward(index)
        ctx.src_shape, ctx.alpha = tuple(src.shape), alpha
        ctx.mark_dirty(inp)
        with torch_device_fn.device(inp.device):
            plan = _prepare_runs(index, inp.shape[1], 8)
            fc = triton.cdiv(src.shape[-1], 512)
            blocks = inp.shape[0] * plan.count * fc
            grid = min(blocks, 4096)
            _prepared_run_scatter[(grid + 1,)](
                inp,
                index,
                src,
                plan.starts,
                alpha,
                inp.shape[0],
                inp.shape[1],
                src.shape[1],
                inp.shape[2],
                plan.count,
                *src.stride(),
                index.stride(0),
                fc,
                blocks,
                grid,
                512,
            )
        return inp

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, gradient):
        (index,) = ctx.saved_tensors
        b, e, c = ctx.src_shape
        result = torch.empty(
            ctx.src_shape, dtype=gradient.dtype, device=gradient.device
        )
        with torch_device_fn.device(gradient.device):
            fc = triton.cdiv(c, 512)
            blocks = b * e * fc
            grid = min(blocks, 4096)
            _prepared_src_gradient[(grid,)](
                gradient,
                index,
                result,
                ctx.alpha,
                b,
                gradient.shape[1],
                e,
                c,
                *gradient.stride(),
                index.stride(0),
                fc,
                blocks,
                grid,
                512,
            )
        return gradient, None, result, None


def index_add_grouped_(inp, dim, index, src, alpha=1):
    """Accumulate adjacent runs along dim 1 for repeatedly used row indices."""
    dim = _validate_index_add_args(inp, dim, index, src)
    if (
        dim != 1
        or inp.ndim != 3
        or index.ndim != 1
        or not inp.is_contiguous()
        or inp.dtype != torch.float32
        or not src.numel()
        or any(t.is_neg() for t in (inp, index, src))
    ):
        return index_add_(inp, dim, index, src, alpha=alpha)
    if torch._C._is_alias_of(inp, src) or torch._C._is_alias_of(inp, index):
        raise RuntimeError("index_add_ destination overlaps source or index")
    if (
        torch.is_grad_enabled()
        and inp.requires_grad
        and (
            inp.is_leaf
            or (inp._base is not None and inp._base.is_leaf and inp._base.requires_grad)
        )
    ):
        raise RuntimeError(
            "a leaf Variable that requires grad cannot be modified in-place"
        )
    return _PreparedIndexAdd.apply(inp, index, src, alpha)
