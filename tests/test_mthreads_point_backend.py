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

pytestmark = pytest.mark.skipif(
    flag_gems.vendor_name != "mthreads", reason="MThreads backend"
)


def test_backend_registration():
    for name in (
        "cat",
        "pow_tensor_scalar",
        "silu",
        "silu_backward",
        "layer_norm_backward",
    ):
        assert "_mthreads.ops." in getattr(flag_gems, name).__module__


@pytest.mark.cat
@pytest.mark.parametrize("dim", [1, -1, 0])
def test_cat_padded_rows(dim):
    x = torch.randn((1, 17, 74), device=flag_gems.device)
    parts = [x[..., :33], x[..., 37:70]]
    if dim == -1:
        parts.append(x[..., 70:])
    torch.testing.assert_close(flag_gems.cat(parts, dim), torch.cat(parts, dim))
    with pytest.raises(RuntimeError):
        flag_gems.cat([parts[0], parts[1][:, :-1]], -1)


@pytest.mark.pow_tensor_scalar
@pytest.mark.parametrize("exponent", [1, 2, 3])
def test_pow_tail(exponent):
    x = torch.randn(1025, device=flag_gems.device)
    torch.testing.assert_close(
        flag_gems.pow_tensor_scalar(x, exponent), x.pow(exponent)
    )


@pytest.mark.silu
@pytest.mark.silu_backward
@pytest.mark.parametrize("stride", [1, 2])
def test_silu_endpoints_and_tail(stride):
    x = torch.linspace(-100, 100, 1025, device=flag_gems.device)[::stride]
    dy = torch.randn_like(x)
    torch.testing.assert_close(flag_gems.silu(x), torch.nn.functional.silu(x))
    torch.testing.assert_close(
        flag_gems.silu_backward(dy, x),
        torch.ops.aten.silu_backward.default(dy, x),
        atol=2e-6,
        rtol=2e-5,
    )


@pytest.mark.layer_norm_backward
@pytest.mark.parametrize(
    "rows,mask",
    [
        (17, (True, False, False)),
        (32771, (True, True, True)),
        (32771, (False, True, False)),
    ],
)
def test_layer_norm_backward_suffix(rows, mask):
    # Non-power-of-two width and partial row groups exercise both reduction tails.
    shape = (3, 11)
    x = torch.randn((1, rows, *shape), device=flag_gems.device)
    weight = torch.randn(shape, device=x.device)
    bias = torch.randn_like(weight)
    _, mean, rstd = torch.ops.aten.native_layer_norm.default(
        x, shape, weight, bias, 1e-5
    )
    args = (torch.randn_like(x), x, shape, mean, rstd, weight, bias, mask)
    expected = torch.ops.aten.native_layer_norm_backward.default(*args)
    actual = flag_gems.layer_norm_backward(*args)
    for i, enabled in enumerate(mask):
        if enabled:
            torch.testing.assert_close(
                actual[i], expected[i], rtol=2e-5, atol=1e-5 if i == 0 else 2e-3
            )
        else:
            assert actual[i] is None
