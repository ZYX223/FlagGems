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


class FeatureRowsBenchmark(base.Benchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = [
            (40962, 327660, 512),
            (1038240, 131072, 512),
            (65536, 196608, 80),
        ]

    def get_input_iter(self, dtype):
        for rows, count, width in self.shapes:
            index = torch.arange(count, device=self.device)
            index = index // 3 if count == 3 * rows else index % rows
            if self.op_name == "index_add_":
                dst = torch.zeros((1, rows, width), device=self.device, dtype=dtype)
                src = torch.randn((1, count, width), device=self.device, dtype=dtype)
                yield dst, 1, index, src
            else:
                dst = torch.zeros((rows, 1, width), device=self.device, dtype=dtype)
                src = torch.randn(
                    (count, 1, 3 * width), device=self.device, dtype=dtype
                )
                yield dst, [index], src[:, :, width : 2 * width], True, True


@pytest.mark.index_add_
def test_index_add_rows():
    FeatureRowsBenchmark(
        op_name="index_add_",
        torch_op=torch.Tensor.index_add_,
        gems_op=flag_gems.index_add_,
        dtypes=[torch.float32],
    ).run()


@pytest.mark.index_put_impl_
def test_index_put_rows():
    FeatureRowsBenchmark(
        op_name="index_put_impl_",
        torch_op=torch._index_put_impl_,
        gems_op=flag_gems._index_put_impl_,
        dtypes=[torch.float32],
    ).run()
