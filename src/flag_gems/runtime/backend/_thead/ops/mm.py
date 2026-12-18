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

import torch
import triton
import triton.language as tl

from flag_gems.ops.mm import mm_kernel_general
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.matmul_precision import round_tf32_rne


@libentry()
@triton.jit
def _round_kernel(src, dst, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(src + i, i < n, other=0.0)
    tl.store(dst + i, round_tf32_rne(value), i < n)


def round_matrix_rne(x):
    """Stage a contiguous FP32 operand for reuse across products."""
    out = torch.empty_like(x)
    with torch_device_fn.device(x.device):
        _round_kernel[(triton.cdiv(x.numel(), 1024),)](
            x, out, x.numel(), 1024, num_warps=4
        )
    return out


_mm_rne_kernel = libentry()(mm_kernel_general.jit_function)


def mm_rne(a, b, *, b_rne):
    """Use the general MM kernel with a pre-rounded left operand."""
    m, k = a.shape
    n = b.size(1)
    if a.stride(0) != 1:
        bm, bn, stages = 128, 256, 3
    elif n > 1024:
        bm, bn, stages = 256, 128, 3
    else:
        bm, bn = 128, 128
        stages = 4 if n > 512 or k > 131072 else 5
    out = a.new_empty((m, n))
    with torch_device_fn.device(a.device):
        _mm_rne_kernel[(triton.cdiv(m, bm) * triton.cdiv(n, bn),)](
            a,
            b,
            out,
            m,
            n,
            k,
            *a.stride(),
            *b.stride(),
            *out.stride(),
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K=32,
            GROUP_M=8,
            IS_FP64=False,
            FLOAT32_PRECISION="tf32",
            A_RNE=True,
            B_RNE=b_rne,
            num_warps=8,
            num_stages=stages,
        )
    return out
