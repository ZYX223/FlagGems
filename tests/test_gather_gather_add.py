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


@pytest.mark.gather_gather_add
@pytest.mark.parametrize("width", [512, 33])
@pytest.mark.parametrize("itype", [torch.int32, torch.int64])
def test_gather_gather_add(width, itype):
    def features(rows):
        return torch.randn(1, rows, width, device=flag_gems.device, requires_grad=True)

    x, src, dst = features(5), features(3), features(4)
    send = torch.tensor([1, 2, 2, 1, 0], device=x.device, dtype=itype)
    recv = torch.tensor([3, 1, 0, 0, 2], device=x.device, dtype=itype)
    expected = (x + src.index_select(1, send)) + dst.index_select(1, recv)
    actual = flag_gems.gather_gather_add(x, src, send, dst, recv)
    torch.testing.assert_close(actual, expected)
    grad = torch.randn(1, width, 5, device=x.device).transpose(1, 2)
    grads = torch.autograd.grad(actual, (x, src, dst), grad)
    refs = torch.autograd.grad(expected, (x, src, dst), grad)
    for value, ref in zip(grads, refs):
        torch.testing.assert_close(value, ref)


@pytest.mark.gather_gather_add
@pytest.mark.skipif(
    flag_gems.device not in ("npu", "musa", "cuda"), reason="fused index validation"
)
def test_gather_gather_add_rechecks_bounds_after_mutation():
    x = torch.ones(1, 3, 512, device=flag_gems.device)
    index = torch.arange(3, device=x.device)
    flag_gems.gather_gather_add(x, x, index, x, index)
    index[0] = 3
    with pytest.raises(IndexError):
        flag_gems.gather_gather_add(x, x, index, x, index)
