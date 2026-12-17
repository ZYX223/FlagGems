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
import random
import time

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg

if cfg.QUICK_MODE:
    DIM_LIST = [1]
    FLOAT_DTYPES = [torch.float32]
else:
    DIM_LIST = [0, 1]
    FLOAT_DTYPES = utils.FLOAT_DTYPES

random.seed(time.time() // 100)


@pytest.mark.index_select
@pytest.mark.parametrize("shape", utils.REDUCTION_SHAPES)
@pytest.mark.parametrize("dim", DIM_LIST)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_index_select(shape, dim, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    index_size = inp.size(dim)

    index = torch.randint(
        0, index_size, [math.floor(index_size * 0.8)], device=flag_gems.device
    )

    ref_inp = utils.to_reference(inp)
    ref_index = utils.to_reference(index)
    ref_out = torch.index_select(ref_inp, dim, ref_index)
    with flag_gems.use_gems():
        res_out = torch.index_select(inp, dim, index)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.index_select
@pytest.mark.skipif(
    flag_gems.vendor_name not in ("mthreads", "ascend"), reason="Backend feature rows"
)
@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("index_stride", [1, 2])
def test_index_select_row_views(padded, index_stride):
    # Vary the two strides independently. Adjacent storage holds valid but
    # different row numbers so a flat read of a strided index is observable.
    width = 512
    storage = torch.arange(7 * width * 3, dtype=torch.float32).reshape(1, 7, -1)
    x = storage[..., width : 2 * width]
    idx = torch.tensor([3, 0, 1, 2, 3, 6, 4, 5])
    source = storage.to(flag_gems.device)[..., width : 2 * width]
    if not padded:
        source = source.contiguous()
    index = idx.to(flag_gems.device)[::index_stride]
    actual = flag_gems.index_select(source, -2, index)
    expected = x.index_select(1, idx[::index_stride])
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)
