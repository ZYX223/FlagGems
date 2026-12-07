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

import math

import torch

from flag_gems.ops.index_add import _index_add, _index_add_inplace, _launch_index_add
from flag_gems.utils.index_add_suffix import (
    _run_contiguous_suffix_flat_path,
    _run_contiguous_suffix_tile_path,
)


def _launch(out, dim, index, src, alpha):
    # Common validation has already promoted BF16 accumulation to FP32.
    width = math.prod(src.shape[dim + 1 :])
    if width <= 1 or src.dtype not in (torch.float16, torch.float32):
        return _launch_index_add(out, dim, index, src, alpha)
    # The MetaX flat path wins for leading indices and narrow feature tails.
    if dim == 0 or width < 80:
        return _run_contiguous_suffix_flat_path(
            out, dim, index, src, alpha, use_fp16_config=src.dtype == torch.float16
        )
    return _run_contiguous_suffix_tile_path(out, dim, index, src, alpha)


def index_add(inp, dim, index, src, alpha=1):
    return _index_add(inp, dim, index, src, alpha, _launch)


def index_add_(inp, dim, index, src, alpha=1):
    return _index_add_inplace(inp, dim, index, src, alpha, _launch)
