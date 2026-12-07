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

pytestmark = pytest.mark.add_add_silu


def check(x, a, b):
    expected = torch.nn.functional.silu((x + a) + b)
    actual = flag_gems.add_add_silu(x, a, b)
    torch.testing.assert_close(actual, expected, equal_nan=True)


@pytest.mark.parametrize("shape", [(), (0, 3), (13, 513), (65535,), (65536,), (65537,)])
def test_ordered_additions(shape):
    x = torch.full(shape, 2.0**25, device=flag_gems.device)
    # Reassociating the additions loses the final unit.
    check(x, -x, torch.ones_like(x))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_layout_and_broadcast(dtype):
    x = torch.randn((2, 17, 33), device=flag_gems.device, dtype=dtype)
    a, b = torch.randn_like(x), torch.randn_like(x)
    check(x, a, b)
    check(x.transpose(1, 2), a.transpose(1, 2), b.transpose(1, 2))
    check(x, a[:, :1], b[0])


def test_special_values():
    x = torch.tensor(
        [float("nan"), float("inf"), -float("inf"), -80.0, 0.0, 80.0],
        device=flag_gems.device,
    )
    check(x, torch.zeros_like(x), torch.zeros_like(x))


def test_grad_guard():
    x = torch.ones(7, device=flag_gems.device)
    y = x.clone().requires_grad_()
    with pytest.raises(RuntimeError, match="inference-only"):
        flag_gems.add_add_silu(x, y, x)
    with torch.no_grad():
        check(x, y, x)


def test_public_dispatch():
    module = flag_gems.add_add_silu.__module__
    if flag_gems.vendor_name == "ascend":
        assert module.endswith("_ascend.ops.add_add_silu")
    else:
        assert module == "flag_gems.fused.add_add_silu"
