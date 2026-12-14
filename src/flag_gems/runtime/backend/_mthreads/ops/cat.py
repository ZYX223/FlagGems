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
from typing import List, Tuple, Union

import torch
import triton
import triton.language as tl

from flag_gems.ops.cat import _cat_build_working_list, cat as generic_cat
from flag_gems.runtime import torch_device_fn

from ._matrix import _ENABLED, _MATRIX90, offer_edge, round_tf32_rne, s5000_tf32

_FUSE_EDGE = _ENABLED and _MATRIX90

logger = logging.getLogger(__name__)


@triton.jit
def _cat_direct_rows_kernel(
    out,
    rounded,
    inputs,
    row_counts,
    row_strides,
    row_offsets,
    column_offsets,
    block_starts,
    WIDTHS: tl.constexpr,
    OUT_WIDTH: tl.constexpr,
    TILE_FEATURES: tl.constexpr,
    TILE_ROWS: tl.constexpr,
):
    pid = tl.program_id(0)
    for i in tl.static_range(len(WIDTHS)):
        if (pid >= block_starts[i]) & (pid < block_starts[i + 1]):
            tile = pid - block_starts[i]
            feature_blocks: tl.constexpr = (
                WIDTHS[i] + TILE_FEATURES[i] - 1
            ) // TILE_FEATURES[i]
            rows = (
                (tile // feature_blocks) * TILE_ROWS[i] + tl.arange(0, TILE_ROWS[i])
            ).to(tl.int64)
            cols = (tile % feature_blocks) * TILE_FEATURES[i] + tl.arange(
                0, TILE_FEATURES[i]
            )
            mask = (rows < row_counts[i])[:, None] & (cols < WIDTHS[i])[None, :]
            source = rows[:, None] * row_strides[i] + cols[None, :]
            target = (
                (rows[:, None] + row_offsets[i]) * OUT_WIDTH
                + cols[None, :]
                + column_offsets[i]
            )
            data = tl.load(inputs[i] + source, mask=mask, other=0)
            tl.store(out + target, data, mask=mask)
            if rounded is not None:
                tl.store(rounded + target, round_tf32_rne(data), mask=mask)


def _can_use_cat_direct_rows(tensors, dim):
    if dim not in (1, 2, -1, -2) or not 2 <= len(tensors) <= 4:
        return False
    device = tensors[0].device
    return device.type == "musa" and all(
        t.device == device
        and t.layout == torch.strided
        and t.dtype == torch.float32
        and not t.is_neg()
        and t.ndim == 3
        and t.shape[0] == 1
        and t.shape[1] > 0
        and 0 < t.shape[2] <= 2048
        and t.stride(2) == 1
        and t.stride(1) >= t.shape[2]
        for t in tensors
    )


def _cat_direct_rows(tensors, dim, out):
    logger.debug("GEMS CAT_DIRECT_ROWS")
    widths = tuple(t.shape[2] for t in tensors)
    row_counts = tuple(t.shape[1] for t in tensors)
    row_strides = tuple(t.stride(1) for t in tensors)
    tile_features = tuple(min(512, triton.next_power_of_2(w)) for w in widths)
    tile_rows = tuple(2048 // b for b in tile_features)
    block_starts = [0]
    row_offsets = [0]
    column_offsets = [0]
    for rows, width, tr, tf in zip(row_counts, widths, tile_rows, tile_features):
        block_starts.append(
            block_starts[-1] + triton.cdiv(rows, tr) * triton.cdiv(width, tf)
        )
        row_offsets.append(row_offsets[-1] + (rows if dim == 1 else 0))
        column_offsets.append(column_offsets[-1] + (width if dim == 2 else 0))
    rounded = None
    if (
        _FUSE_EDGE and dim == 2 and widths == (512, 512, 512)
        and row_counts[0] in (131072, 327660)
        and not torch.is_inference_mode_enabled()
        and s5000_tf32(*tensors)
    ):
        rounded = torch.empty_like(out)
    with torch_device_fn.device(out.device):
        _cat_direct_rows_kernel[(block_starts[-1],)](
            out,
            rounded,
            tuple(tensors),
            row_counts,
            row_strides,
            tuple(row_offsets[:-1]),
            tuple(column_offsets[:-1]),
            tuple(block_starts),
            WIDTHS=widths,
            OUT_WIDTH=out.shape[2],
            TILE_FEATURES=tile_features,
            TILE_ROWS=tile_rows,
        )
    if rounded is not None:
        offer_edge(out, rounded)
    return out


def cat(
    A: Union[Tuple[torch.Tensor, ...], List[torch.Tensor]], dim: int = 0
) -> torch.Tensor:
    A = list(A)
    if not _can_use_cat_direct_rows(A, dim):
        return generic_cat(A, dim)
    # The shared helper validates non-concatenated sizes and normalizes negative dims.
    _, (tensors, dim, out_shape, dtype, device) = _cat_build_working_list(A, dim)
    out = torch.empty(out_shape, dtype=dtype, device=device)
    return _cat_direct_rows(tensors, dim, out)
