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

import inspect

import pytest
import torch

import flag_gems

from . import base


def torch_op(hidden, src, senders, dst, receivers):
    def gather(x, index):
        return x.transpose(0, 1)[index].transpose(0, 1).contiguous()

    return torch.nn.functional.silu(
        (hidden + gather(src, senders)) + gather(dst, receivers)
    )


class GatherGatherAddSiluBenchmark(base.Benchmark):
    def get_input_iter(self, dtype):
        index_add = inspect.getmodule(flag_gems.index_add_)

        for batch, edges, src_rows, dst_rows, features in self.shapes:

            def matrix(rows):
                return torch.randn(
                    batch, rows, features, device=self.device, dtype=dtype
                )

            # Validate static indices during warmup, just as in repeated inference.
            with torch.no_grad(), index_add.use_trusted_index_add_inference():
                yield (
                    matrix(edges),
                    matrix(src_rows),
                    torch.randint(src_rows, (edges,), device=self.device),
                    matrix(dst_rows),
                    torch.randint(dst_rows, (edges,), device=self.device),
                )


@pytest.mark.gather_gather_add_silu
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon fusion")
def test_gather_gather_add_silu():
    GatherGatherAddSiluBenchmark(
        op_name="gather_gather_add_silu",
        torch_op=torch_op,
        gems_op=flag_gems.gather_gather_add_silu,
        dtypes=[torch.float32],
    ).run()
