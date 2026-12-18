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

from torch_musa import current_device, get_device_capability

from .cross_entropy_loss import cross_entropy_loss
from .matmul_bias_activation import matmul_bias_activation
from .matmuladd import matmuladd
from .sparse_attention import sparse_attn_triton

__all__ = [
    "cross_entropy_loss",
    "matmul_bias_activation",
    "sparse_attn_triton",
    "matmuladd",
]

if get_device_capability(current_device())[0] >= 3:
    from .add_add_silu_addmm import add_add_silu_addmm
    from .addmm_silu_addmm import addmm_silu_addmm
    from .gather_gather_add_silu_addmm import gather_gather_add_silu_addmm
    from .silu_addmm import silu_addmm

    __all__ += [
        "add_add_silu_addmm",
        "silu_addmm",
        "addmm_silu_addmm",
        "gather_gather_add_silu_addmm",
    ]
