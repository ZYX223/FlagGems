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


def inputs(shape, dtype, device):
    batch, edges, nodes, width = shape
    x = torch.randn(batch, edges, width, device=device, dtype=dtype)
    src = torch.randn(batch, nodes, width, device=device, dtype=dtype)
    dst = torch.randn_like(src)
    send = torch.randint(nodes, (edges,), device=device)
    recv = torch.randint(nodes, (edges,), device=device)
    yield x, src, send, dst, recv


def torch_op(x, src, send, dst, recv):
    return (x + src.index_select(1, send)) + dst.index_select(1, recv)


@pytest.mark.gather_gather_add
def test_gather_gather_add():
    base.GenericBenchmark(
        op_name="gather_gather_add",
        torch_op=torch_op,
        gems_op=flag_gems.gather_gather_add,
        input_fn=inputs,
        dtypes=[torch.float32],
    ).run()
