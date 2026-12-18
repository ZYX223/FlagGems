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

pytestmark = pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon XF32")


def _rne_bits(x):
    bits = x.cpu().view(torch.int32)
    special = (bits & 0x7F800000) == 0x7F800000
    tail = (bits & 0x1FFF) != 0
    rounded = bits + 0xFFF + ((bits >> 13) & 1)
    return torch.where(special, bits | (tail.int() << 13), rounded) & -8192


@pytest.mark.cat
@pytest.mark.parametrize("batch", [(), (2,)])
def test_hygon_cat_rne(batch):
    # Halfway cases on both sides of an even mantissa, signed zero and NaNs.
    bits = [0x3F801000, 0x3F803000, -1086320640, -(2**31), 0x7F800000, 0x7F800001]
    x = torch.tensor(bits, dtype=torch.int32).view(torch.float32).to(flag_gems.device)
    x = x.expand(*batch, 33, -1)
    y = torch.randn(*batch, 33, 130, device=x.device)[..., 1::2]
    z = torch.randn(*batch, 17, 33, device=x.device).transpose(-1, -2)
    expected = torch.cat((x, y, z), dim=-1)
    raw, rounded = flag_gems.cat_rne((x, y, z))
    assert torch.equal(raw.cpu().view(torch.int32), expected.cpu().view(torch.int32))
    assert torch.equal(rounded.cpu().view(torch.int32), _rne_bits(expected))


@pytest.mark.silu
def test_hygon_silu_rne():
    x = torch.arange(-1025, 1026, dtype=torch.float32, device=flag_gems.device) / 128
    expected = torch.nn.functional.silu(x)
    result = flag_gems.silu_rne(x)
    assert torch.equal(result.cpu().view(torch.int32), _rne_bits(result))
    torch.testing.assert_close(result, expected, rtol=5e-4, atol=1e-7)


@pytest.mark.silu
def test_silu_projection_reuses_rounded_inputs(monkeypatch):
    from triton.compiler.compiler import make_backend
    from triton.runtime import driver

    backend = make_backend(driver.active.get_current_target())
    if "tf32" not in backend.parse_options({}).allowed_dot_input_precisions:
        pytest.skip("requires XF32 lowering")
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", True)
    x = torch.randn(16384, 512, device=flag_gems.device)
    w = torch.randn(512, 512, device=x.device)
    b = torch.randn(512, device=x.device)
    grad = torch.randn_like(x)
    y, rx, rw = flag_gems.silu_addmm_rne_forward(x, w, b)
    dx, dw, db = flag_gems.silu_addmm_rne_backward(grad, x, rx, rw)
    ref = flag_gems.silu_rne(x)
    da = flag_gems.mm(grad, w)
    torch.testing.assert_close(y, flag_gems.addmm(b, ref, w.T), rtol=0, atol=0)
    torch.testing.assert_close(dx, torch.ops.aten.silu_backward(da, x), rtol=0, atol=0)
    torch.testing.assert_close(dw, flag_gems.mm(grad.T, ref), rtol=0, atol=0)
    torch.testing.assert_close(db, grad.sum(0), rtol=0, atol=0)
