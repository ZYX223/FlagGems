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


def silu_addmm(x, bias, weight):
    return torch.addmm(bias, torch.nn.functional.silu(x), weight)


def add_add_silu_addmm(x, a, b, bias, weight):
    return silu_addmm((x + a) + b, bias, weight)


def addmm_silu_addmm(bias, x, w, out_bias, weight):
    return silu_addmm(torch.addmm(bias, x, w), out_bias, weight)


def gather_gather_add_silu_addmm(x, src, send, dst, recv, bias, weight):
    return add_add_silu_addmm(
        x, src.index_select(0, send), dst.index_select(0, recv), bias, weight
    )


class SiluProjectionBenchmark(base.Benchmark):
    def get_input_iter(self, dtype):
        def tensor(*shape):
            return torch.randn(*shape, dtype=dtype, device=self.device)

        for rows, width in self.shapes:
            # Create the weight outside inference mode so it has a version counter.
            bias, weight = tensor(width), tensor(width, width).T
            with torch.inference_mode():
                if self.op_name == "addmm_silu_addmm":
                    yield tensor(width), tensor(rows, 4), tensor(
                        width, 4
                    ).T, bias, weight
                elif self.op_name == "gather_gather_add_silu_addmm":
                    nodes = min(rows, 40962)
                    src, dst = tensor(nodes, width), tensor(nodes, width)
                    send, recv = torch.randint(nodes, (2, rows), device=self.device)
                    yield tensor(rows, width), src, send, dst, recv, bias, weight
                elif self.op_name == "add_add_silu_addmm":
                    yield tensor(rows, width), tensor(rows, width), tensor(
                        rows, width
                    ), bias, weight
                else:
                    yield tensor(rows, width), bias, weight


@pytest.mark.parametrize(
    "op",
    [
        pytest.param(silu_addmm, marks=pytest.mark.silu_addmm),
        pytest.param(add_add_silu_addmm, marks=pytest.mark.add_add_silu_addmm),
        pytest.param(addmm_silu_addmm, marks=pytest.mark.addmm_silu_addmm),
        pytest.param(
            gather_gather_add_silu_addmm, marks=pytest.mark.gather_gather_add_silu_addmm
        ),
    ],
)
def test_silu_projections(op, monkeypatch):
    if flag_gems.vendor_name == "mthreads":
        # Use the same TF32 policy for TorchMUSA and the fused projection.
        monkeypatch.setattr(torch.backends.mudnn, "allow_tf32", True)
        monkeypatch.setattr(torch.backends.musa.matmul, "allow_tf32", True)
    SiluProjectionBenchmark(
        op_name=op.__name__,
        torch_op=op,
        gems_op=getattr(flag_gems, op.__name__),
        dtypes=[torch.float32],
    ).run()
