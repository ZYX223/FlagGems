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
from flag_gems import fused


@pytest.mark.silu_addmm
@pytest.mark.add_add_silu_addmm
@pytest.mark.addmm_silu_addmm
@pytest.mark.gather_gather_add_silu_addmm
@pytest.mark.parametrize("ops", [fused, flag_gems], ids=["common", "backend"])
@torch.no_grad()
def test_silu_projections(ops):
    # Non-unit scalars and short shapes exercise the composition path.
    x = torch.randn(17, 32, device=flag_gems.device) * 0.1
    a, b = torch.randn(2, 17, 32, device=x.device) * 0.1
    w = torch.eye(32, device=x.device)
    bias = torch.full((32,), 0.25, device=x.device)
    idx = torch.arange(17, device=x.device)
    rev = 16 - idx

    def ref(hidden, **kwargs):
        return torch.addmm(bias, torch.nn.functional.silu(hidden), w, **kwargs)

    def check(actual, expected):
        torch.testing.assert_close(actual, expected, atol=5e-4, rtol=1e-3)

    check(ops.silu_addmm(x, bias, w, beta=2, alpha=0.5), ref(x, beta=2, alpha=0.5))
    check(ops.add_add_silu_addmm(x, a, b, bias, w), ref((x + a) + b))
    check(ops.addmm_silu_addmm(bias, x, w, bias, w), ref(x + bias))
    check(
        ops.gather_gather_add_silu_addmm(x, a, idx, b, rev, bias, w),
        ref((x + a) + b[rev]),
    )


@pytest.mark.silu_addmm
@pytest.mark.add_add_silu_addmm
@pytest.mark.addmm_silu_addmm
@pytest.mark.gather_gather_add_silu_addmm
@pytest.mark.skipif(flag_gems.vendor_name != "mthreads", reason="MUSA descriptors")
@torch.no_grad()
def test_mthreads_tf32_fused_projections(monkeypatch):
    if not flag_gems.silu_addmm.__module__.endswith("_mthreads.fused.silu_addmm"):
        pytest.skip("requires MUSA descriptors")
    monkeypatch.setattr(torch.backends.mudnn, "allow_tf32", True)
    monkeypatch.setattr(torch.backends.musa.matmul, "allow_tf32", True)
    m = 4097
    bias = torch.zeros(512, device=flag_gems.device)
    x = torch.randint(-2, 3, (m, 4), device=bias.device).float()
    x[0].fill_(131072)
    w = torch.ones((512, 4), device=bias.device)
    rhs = torch.eye(512, device=bias.device)
    hidden = torch.addmm(bias, x, w.T)
    expected = flag_gems.silu_addmm(hidden, bias, rhs)
    assert torch.isfinite(expected).all()
    actual = flag_gems.addmm_silu_addmm(bias, x, w.T, bias, rhs)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    nodes = torch.randn(11, 512, device=bias.device)
    i = torch.arange(m, device=bias.device) % 11
    j = (i + 1).int() % 11
    actual = flag_gems.gather_gather_add_silu_addmm(
        hidden, nodes, i, nodes, j, bias, rhs
    )
    expected = flag_gems.add_add_silu_addmm(hidden, nodes[i], nodes[j], bias, rhs)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
