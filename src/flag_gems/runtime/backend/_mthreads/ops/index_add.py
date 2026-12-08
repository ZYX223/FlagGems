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

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import dim_compress, libentry
from flag_gems.utils import triton_lang_extension as ext

from .grouped_index_accumulate import grouped_index_accumulate, index_bounds

logger = logging.getLogger(__name__)


@libentry()
@triton.heuristics(runtime.get_heuristic_config("index_add"))
@triton.jit
def index_add_kernel(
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
    """
    Kernel for index_add operation with autotune.

    After dim_compress, tensors are reshaped so that:
    - inp has shape (M, inp_len) where inp_len is the size of target dimension
    - src has shape (M, N) where N is the size of index

    For each row m and each index position n:
        out[m, index[n]] += alpha * src[m, n]
    """
    pid_m = ext.program_id(axis=0)
    pid_n = ext.program_id(axis=1)

    # Calculate row and column offsets
    rows_offset = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    cols_offset = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)[None, :]

    # Create masks
    rows_mask = rows_offset < M
    cols_mask = cols_offset < N
    block_mask = rows_mask & cols_mask

    # Load indices for this block of columns
    cur_indices = tl.load(index_ptr + cols_offset, mask=cols_mask, other=0)

    # Calculate offsets into inp/out (which has shape M x inp_len)
    inp_off = rows_offset * inp_len + cur_indices

    # Calculate offsets into src (which has shape M x N)
    src_off = rows_offset * N + cols_offset

    # Load source values
    cur_src = tl.load(src_ptr + src_off, mask=block_mask, other=0.0)

    # Use atomic_add to correctly handle repeated indices in index,
    # aligned with the common op (src/flag_gems/ops/index_add.py).
    # When multiple source elements map to the same output position (duplicate
    # indices), plain load-store would cause race conditions or lost updates.
    # atomic_add guarantees all contributions are accumulated correctly.
    tl.atomic_add(out_ptr + inp_off, alpha * cur_src, mask=block_mask)


def index_add(inp, dim, index, src, alpha=1):
    """
    Optimized index_add for mthreads backend.

    self.index_add_(dim, index, source, alpha=1) -> Tensor

    For a 3-D tensor the output is:
        self[index[i], :, :] += alpha * src[i, :, :]  # if dim == 0
        self[:, index[i], :] += alpha * src[:, i, :]  # if dim == 1
        self[:, :, index[i]] += alpha * src[:, :, i]  # if dim == 2
    """
    logger.debug("GEMS_MTHREADS INDEX_ADD")

    # Make inputs contiguous
    inp = inp.contiguous()
    index = index.contiguous()
    src = src.contiguous()

    # FlagTree 0.6 cannot lower BF16 atomic_add on S5000. The shared
    # implementation accumulates in FP32 and casts the result back once.
    if inp.dtype == torch.bfloat16:
        from flag_gems.ops.index_add import index_add as generic_index_add

        if not -inp.ndim <= dim < inp.ndim:
            raise IndexError("index_add dimension out of range")
        dim %= inp.ndim
        expected = (*inp.shape[:dim], index.numel(), *inp.shape[dim + 1 :])
        if (
            index.ndim > 1
            or index.dtype not in (torch.int32, torch.int64)
            or not (inp.device == src.device == index.device)
            or src.dtype != inp.dtype
            or src.shape != expected
        ):
            raise RuntimeError("invalid index_add index or source")
        if not src.numel():
            return inp.clone()
        return generic_index_add(inp, dim, index, src, alpha=alpha)

    # Normalize dimension
    dim = dim % inp.ndim
    inp_len = inp.size(dim)
    N = index.numel()
    M = src.numel() // N

    # Bounds check: the common op (src/flag_gems/ops/index_add.py) performs this
    # inside the Triton kernel. Other backends (kunlunxin, ascend, cambricon) do
    # it in Python instead, which we follow here.
    # Use min/max to avoid allocating full-size boolean tensors.
    idx_min = index.min().item()
    idx_max = index.max().item()
    assert idx_min >= 0 and idx_max < inp_len, "0 <= index < self.size(dim)"

    # Move target dim to last position for coalesced memory access
    final_dim = inp.ndim - 1
    if dim != final_dim:
        inp = dim_compress(inp, dim)
        src = dim_compress(src, dim)

    # Clone input for output
    out = inp.clone()

    # Calculate grid with autotune
    grid = lambda meta: (
        triton.cdiv(M, meta["BLOCK_M"]),
        triton.cdiv(N, meta["BLOCK_N"]),
    )

    with torch_device_fn.device(inp.device):
        index_add_kernel[grid](out, index, src, M, N, alpha, inp_len)

    # Restore original dimension order if needed
    if dim != final_dim:
        order = list(range(out.ndim - 1))
        order.insert(dim, final_dim)
        return out.permute(order).contiguous()
    else:
        return out


@libentry()
@triton.jit
def _index_add_direct_suffix_kernel(
    out,
    index,
    src,
    row_count,
    index_len,
    out_rows,
    features,
    out_batch_stride,
    out_row_stride,
    src_batch_stride,
    src_row_stride,
    alpha,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_FEATURES: tl.constexpr,
):
    rows = (
        ext.program_id(0).to(tl.int64) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)[:, None]
    )
    cols = ext.program_id(1) * BLOCK_FEATURES + tl.arange(0, BLOCK_FEATURES)[None, :]
    edge = rows % index_len
    batch = rows // index_len
    row_mask = rows < row_count
    receiver = tl.load(index + edge, mask=row_mask, other=0).to(tl.int64)
    mask = row_mask & (cols < features) & (receiver >= 0) & (receiver < out_rows)
    src_offset = batch * src_batch_stride + edge * src_row_stride + cols
    out_offset = batch * out_batch_stride + receiver * out_row_stride + cols
    value = tl.load(src + src_offset, mask=mask, other=0.0)
    tl.atomic_add(out + out_offset, alpha * value, mask=mask)


def _has_disjoint_feature_rows(tensor):
    batches, rows, features = tensor.shape
    batch_stride, row_stride, feature_stride = tensor.stride()
    row_span = (rows - 1) * row_stride + features
    return (
        feature_stride == 1
        and row_stride >= features
        and (batches == 1 or batch_stride >= row_span)
    )


def _can_use_index_add_direct_suffix(inp, dim, index, src, alpha):
    if (
        inp.ndim != 3
        or src.ndim != 3
        or dim not in (1, -2)
        or type(alpha) not in (int, float)
        or inp.device.type != "musa"
        or not (inp.device == src.device == index.device)
        or inp.dtype != torch.float32
        or src.dtype != torch.float32
        or index.ndim != 1
        or index.dtype not in (torch.int32, torch.int64)
        or any(t.layout != torch.strided or t.is_neg() for t in (inp, src, index))
        or torch.are_deterministic_algorithms_enabled()
    ):
        return False
    batch, out_rows, features = inp.shape
    if (
        batch == 0
        or out_rows == 0
        or not 1 < features <= 2048
        or index.numel() == 0
        or src.shape != (batch, index.numel(), features)
        or not index.is_contiguous()
        or not _has_disjoint_feature_rows(inp)
        or not _has_disjoint_feature_rows(src)
        or torch._C._is_alias_of(inp, src)
        or torch._C._is_alias_of(inp, index)
    ):
        return False
    if torch.is_grad_enabled() and inp.requires_grad:
        base = inp._base
        if inp.is_leaf or (base is not None and base.requires_grad and base.is_leaf):
            return False
    return True


def _index_add_direct_suffix(inp, index, src, alpha):
    logger.debug("GEMS_MTHREADS INDEX_ADD_DIRECT_SUFFIX")
    batch, out_rows, features = inp.shape
    index_len = index.numel()
    row_count = batch * index_len
    block_rows = 4
    block_features = min(512, triton.next_power_of_2(features))
    grid = (triton.cdiv(row_count, block_rows), triton.cdiv(features, block_features))
    with torch_device_fn.device(inp.device):
        _index_add_direct_suffix_kernel[grid](
            inp,
            index,
            src,
            row_count,
            index_len,
            out_rows,
            features,
            inp.stride(0),
            inp.stride(1),
            src.stride(0),
            src.stride(1),
            alpha,
            BLOCK_ROWS=block_rows,
            BLOCK_FEATURES=block_features,
        )
    # The nonlast legacy route ends in copy_(), which updates the version.
    torch.autograd.graph.increment_version(inp)
    return inp


def index_add_(inp, dim, index, src, alpha=1):
    """
    In-place version of index_add.
    """
    logger.debug("GEMS_MTHREADS INDEX_ADD_")

    if inp.dtype == torch.bfloat16:
        return inp.copy_(index_add(inp, dim, index, src, alpha=alpha))

    use_direct = _can_use_index_add_direct_suffix(inp, dim, index, src, alpha)
    if not use_direct:
        index = index.contiguous()
        src = src.contiguous()

    # Normalize dimension
    dim = dim % inp.ndim
    inp_len = inp.size(dim)
    N = index.numel()
    if N == 0:
        if src.shape != (*inp.shape[:dim], 0, *inp.shape[dim + 1 :]):
            raise RuntimeError(
                "source shape must match the empty index and destination"
            )
        return inp
    M = src.numel() // N

    # Bounds check: the common op (src/flag_gems/ops/index_add.py) performs this
    # inside the Triton kernel. Other backends (kunlunxin, ascend, cambricon) do
    # it in Python instead, which we follow here.
    # Use min/max to avoid allocating full-size boolean tensors.
    if use_direct:
        idx_min, idx_max = index_bounds(index, separate=True)
    else:
        idx_min, idx_max = index.min().item(), index.max().item()
    if idx_min < 0 or idx_max >= inp_len:
        raise AssertionError("0 <= index < self.size(dim)")

    if use_direct:
        if alpha == 1 and grouped_index_accumulate(inp, index, src, dim=1):
            torch.autograd.graph.increment_version(inp)
            return inp
        return _index_add_direct_suffix(inp, index, src, alpha)

    # Move target dim to last position
    final_dim = inp.ndim - 1

    if dim != final_dim:
        # Need to work on a permuted copy
        inp_work = dim_compress(inp.clone().contiguous(), dim)
        src_work = dim_compress(src, dim)

        # Calculate grid with autotune
        grid = lambda meta: (
            triton.cdiv(M, meta["BLOCK_M"]),
            triton.cdiv(N, meta["BLOCK_N"]),
        )

        with torch_device_fn.device(inp.device):
            index_add_kernel[grid](inp_work, index, src_work, M, N, alpha, inp_len)

        # Restore original dimension order and copy back
        order = list(range(inp_work.ndim - 1))
        order.insert(dim, final_dim)
        inp_work = inp_work.permute(order).contiguous()
        inp.copy_(inp_work)
    else:
        # Can work directly on input if already contiguous
        inp_contig = inp.contiguous()

        # Calculate grid with autotune
        grid = lambda meta: (
            triton.cdiv(M, meta["BLOCK_M"]),
            triton.cdiv(N, meta["BLOCK_N"]),
        )

        with torch_device_fn.device(inp.device):
            index_add_kernel[grid](inp_contig, index, src, M, N, alpha, inp_len)

        # Copy back if input wasn't contiguous
        if not inp.is_contiguous():
            inp.copy_(inp_contig)

    return inp
