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

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.matmul_precision import round_tf32_rne


@libentry()
@triton.jit
def _silu_rne_pair_kernel(x, out, rounded, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(x + i, i < n, other=0.0)
    y = tl.fdiv(v, 1.0 + tl.exp(-v))
    tl.store(out + i, y, i < n)
    tl.store(rounded + i, round_tf32_rne(y), i < n)


def silu_rne_pair(x):
    """Return SiLU and its TF32-rounded copy in a single pass."""
    if x.dtype != torch.float32 or not x.is_contiguous() or x.is_neg():
        raise ValueError("expected a contiguous FP32 tensor")
    out, rounded = torch.empty_like(x), torch.empty_like(x)
    if x.numel():
        with torch_device_fn.device(x.device):
            _silu_rne_pair_kernel[(triton.cdiv(x.numel(), 1024),)](
                x, out, rounded, x.numel(), 1024, num_warps=4
            )
    return out, rounded
