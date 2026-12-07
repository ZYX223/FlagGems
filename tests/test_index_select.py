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
    res_out = flag_gems.index_select(inp, dim, index)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.index_select
@pytest.mark.skipif(
    flag_gems.vendor_name not in ("hygon", "thead", "metax", "ascend", "mthreads"),
    reason="Feature-row dispatch is enabled only on these backends",
)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("shape", [(2, 11, 513), (2, 3, 11, 35)])
def test_index_select_feature_rows(shape, dtype, index_dtype):
    # Padded rows, a nonzero storage offset and a non-contiguous prefix.
    x = torch.randn(shape, device=flag_gems.device, dtype=dtype)[..., 1:]
    if x.ndim == 4:
        x = x.transpose(0, 1)
    indices = torch.tensor([10, 0, 2, 0, 10, 0, 0], device=x.device, dtype=index_dtype)
    index = indices[::2]
    expected = torch.index_select(
        utils.to_reference(x), -2, utils.to_reference(index).contiguous()
    )
    actual = flag_gems.index_select(x, -2, index)
    assert actual.is_contiguous()
    utils.gems_assert_equal(actual, expected)


@pytest.mark.index_select
@pytest.mark.skipif(
    flag_gems.vendor_name not in ("hygon", "thead", "metax", "ascend", "mthreads"),
    reason="Feature-row dispatch is enabled only on these backends",
)
def test_index_select_feature_row_boundaries():
    x = torch.randn((1, 5, 512), device=flag_gems.device)
    for values in ([], 2):
        index = torch.tensor(values, dtype=torch.long, device=x.device)
        actual = flag_gems.index_select(x, 1, index)
        expected = torch.index_select(
            utils.to_reference(x), 1, utils.to_reference(index)
        )
        utils.gems_assert_equal(actual, expected)
    for value in (-1, 5, 2**32):
        # Exercise a bad int64 index in the tail of the second validation block.
        index = torch.tensor([0] * 1024 + [value], device=x.device, dtype=torch.long)
        with pytest.raises(IndexError, match="out of range"):
            flag_gems.index_select(x, 1, index)


@pytest.mark.index_select
@pytest.mark.skipif(
    flag_gems.vendor_name not in ("ascend", "mthreads"), reason="Backend row kernels"
)
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_index_select_backend_rows(index_dtype):
    # Cross the Ascend grid limit with an odd tail. Exercise both row and
    # column tails on MUSA, including offsets between batches.
    cases = (
        [(1, 512, 65537)]
        if flag_gems.vendor_name == "ascend"
        else [(1, 512, 7), (2, 513, 7), (2, 2048, 5)]
    )
    for batch, width, count in cases:
        x = torch.randn(
            (batch, 11, width + 5), device=flag_gems.device, dtype=torch.float32
        )[..., 2 : width + 2]
        index = torch.randint(11, (2 * count,), device=x.device, dtype=index_dtype)[::2]
        expected = torch.index_select(
            utils.to_reference(x), 1, utils.to_reference(index).contiguous()
        )
        actual = flag_gems.index_select(x, -2, index)
        assert actual.is_contiguous()
        utils.gems_assert_equal(actual, expected)
