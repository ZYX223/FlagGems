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


@pytest.mark.foreach_add_scalar_
@pytest.mark.foreach_addcdiv_scalar_list_
@pytest.mark.foreach_addcmul_scalar_
@pytest.mark.foreach_div_scalar_list_
@pytest.mark.foreach_lerp_scalar_
@pytest.mark.foreach_mul_scalar_
@pytest.mark.foreach_sqrt
@pytest.mark.skipif(
    flag_gems.vendor_name not in ("hygon", "mthreads"),
    reason="Backend Foreach dispatch",
)
def test_foreach_optimizer_ops():
    schemas = (
        "_foreach_add_.Scalar",
        "_foreach_addcdiv_.ScalarList",
        "_foreach_addcmul_.Scalar",
        "_foreach_div_.ScalarList",
        "_foreach_lerp_.Scalar",
        "_foreach_mul_.Scalar",
        "_foreach_sqrt",
    )
    shapes = [(512, 512), (512,), (83,)]
    grads = [torch.randn(shape, device=flag_gems.device) for shape in shapes]

    def update():
        params = [torch.ones_like(g) for g in grads]
        mean = [torch.zeros_like(g) for g in grads]
        variance = [torch.ones_like(g) for g in grads]
        torch._foreach_mul_(variance, 0.95)
        torch._foreach_lerp_(mean, grads, 0.1)
        torch._foreach_addcmul_(variance, grads, grads, value=0.05)
        denom = torch._foreach_sqrt(variance)
        torch._foreach_div_(denom, [0.25, 0.5, 0.75])
        torch._foreach_add_(denom, 1e-4)
        torch._foreach_addcdiv_(params, mean, denom, [-0.1, -0.2, -0.3])
        return params, mean, variance, denom

    expected = update()
    with flag_gems.use_gems(include=[name.replace(".", "_") for name in schemas]):
        assert set(flag_gems.all_registered_keys()) == set(schemas)
        actual = update()
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.foreach_norm_scalar
@pytest.mark.skipif(flag_gems.vendor_name != "mthreads", reason="MUSA norm dispatch")
@pytest.mark.parametrize("order", [1, 2])
def test_foreach_norm(order):
    # Exercise a full group, the tail and a non-contiguous input.
    values = [torch.randn(512, device=flag_gems.device) for _ in range(17)]
    values += [
        torch.randn(83, device=flag_gems.device)[::2],
        torch.randn(65537, device=flag_gems.device),
    ]
    expected = torch._foreach_norm(values, order)
    with flag_gems.use_gems(include=["_foreach_norm"]):
        assert "_foreach_norm.Scalar" in flag_gems.all_registered_keys()
        actual = torch._foreach_norm(values, order)
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-5)
