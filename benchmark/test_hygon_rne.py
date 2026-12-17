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

import pytest
import torch

import flag_gems

from . import base

pytestmark = pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon XF32")


def _torch_rne(x):
    # Round ties to even. Preserve infinities and keep truncated NaNs distinct.
    bits = x.view(torch.int32)
    rounded = bits + 0xFFF + ((bits >> 13) & 1)
    special = (bits & 0x7F800000) == 0x7F800000
    payload = ((bits & 0x1FFF) != 0).int() << 13
    return (
        torch.where(special, bits | payload, rounded)
        .bitwise_and_(-8192)
        .view(torch.float32)
    )


def torch_cat_rne(tensors):
    raw = torch.cat(tensors, dim=-1)
    return raw, _torch_rne(raw)


def torch_silu_rne(x):
    return _torch_rne(torch.nn.functional.silu(x))


class CatRneBenchmark(base.Benchmark):
    def get_input_iter(self, dtype):
        for shape in self.shapes:
            yield [
                torch.randn(shape, dtype=dtype, device=self.device) for _ in range(3)
            ],


class SiluRneBenchmark(base.Benchmark):
    def get_input_iter(self, dtype):
        for shape in self.shapes:
            yield torch.randn(shape, dtype=dtype, device=self.device),


@pytest.mark.cat_rne
def test_cat_rne():
    CatRneBenchmark(
        op_name="cat_rne",
        torch_op=torch_cat_rne,
        gems_op=flag_gems.cat_rne,
        dtypes=[torch.float32],
    ).run()


@pytest.mark.silu_rne
def test_silu_rne():
    SiluRneBenchmark(
        op_name="silu_rne",
        torch_op=torch_silu_rne,
        gems_op=flag_gems.silu_rne,
        dtypes=[torch.float32],
    ).run()
