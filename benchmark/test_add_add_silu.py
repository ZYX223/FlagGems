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


def torch_op(x, a, b):
    return torch.nn.functional.silu((x + a) + b)


class AddAddSiluBenchmark(base.Benchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = [(17, 513), (128, 512), (4096, 512), (2, 65532, 512)]

    def get_input_iter(self, dtype):
        for shape in self.shapes:
            yield tuple(
                torch.randn(shape, device=self.device, dtype=dtype) for _ in range(3)
            )


@pytest.mark.add_add_silu
def test_add_add_silu():
    AddAddSiluBenchmark(
        op_name="add_add_silu",
        torch_op=torch_op,
        gems_op=flag_gems.add_add_silu,
        dtypes=[torch.float32],
    ).run()
