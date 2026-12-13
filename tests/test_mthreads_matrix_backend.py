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

import importlib

import pytest
import torch
import triton

import flag_gems

pytestmark = pytest.mark.skipif(flag_gems.vendor_name != "mthreads", reason="MUSA only")


@pytest.fixture
def matrix(monkeypatch):
    target = triton.runtime.driver.active.get_current_target()
    if target.arch != "ph1":
        pytest.skip("S5000 only")
    musa = getattr(torch.backends, "musa", None)
    policy = musa.matmul if musa is not None else torch.backends.mudnn
    monkeypatch.setattr(policy, "allow_tf32", True)
    # Resolve the same modules as the vendor loader, including its registration state.
    mm = importlib.import_module(flag_gems.mm.__module__)
    addmm = importlib.import_module(flag_gems.addmm.__module__)
    routes = importlib.import_module("._matrix", mm.__package__)
    for module in (mm, addmm, routes):
        monkeypatch.setattr(module, "_ENABLED", True)
    return mm, addmm, routes, policy


def test_four_feature_forward_and_gradient(matrix):
    mm, addmm, _, _ = matrix

    # Small integral inputs are exactly representable in both IEEE and TF32.
    def values(*shape):
        return torch.randint(-2, 3, shape, device="musa").float()

    x, weight, bias = values(45881, 4), values(512, 4), values(512)
    grad = values(45881, 512)
    y = addmm._four_feature_addmm_impl(bias, x, weight.T, 1, 1)
    dw = mm._four_feature_mm_impl(grad.T, x)
    torch.testing.assert_close(y, torch.addmm(bias, x, weight.T), rtol=0, atol=0)
    torch.testing.assert_close(dw, torch.mm(grad.T, x), rtol=0, atol=0)
    assert addmm._four_feature_addmm_impl(bias, x, weight.T, 0, 1) is None
    assert mm._four_feature_mm_impl(grad.T.contiguous(), x) is None


def test_native_routing_guards(matrix, monkeypatch):
    _, _, routes, policy = matrix
    monkeypatch.setattr(routes, "_MATRIX90", False)
    a = torch.randn((6048, 512), device="musa")
    b = torch.randn((512, 512), device="musa")
    bias = torch.randn((512,), device="musa")
    assert routes.route_mm(a, b.T) is None
    assert routes.route_addmm(bias, a, b, 1, 1) is None
    assert routes.route_addmm(bias, a, b.T, 1, 2) is None
    assert routes.route_mm(a[:-1], b) is None
    ref_mm, ref_addmm = torch.mm(a, b), torch.addmm(bias, a, b.T)
    grad = torch.randn_like(ref_addmm)
    # Compute the reference on the same autograd path. Priming muDNN with
    # grad.T @ a on the caller thread can change first-backward precision.
    ref_weight = b.detach().requires_grad_()
    # Warm the autograd worker before comparing steady-state routes. On
    # muDNN 4.3 its first backward may use IEEE despite TF32 being enabled.
    torch.autograd.grad(torch.addmm(bias, a, ref_weight.T), ref_weight, grad)
    torch.addmm(bias, a, ref_weight.T).backward(grad)
    with flag_gems.use_gems(include=["mm", "addmm"]):
        torch.testing.assert_close(routes.route_mm(a, b), ref_mm)
        torch.testing.assert_close(routes.route_addmm(bias, a, b.T, 1, 1), ref_addmm)
        b.requires_grad_()
        result = torch.addmm(bias, a, b.T)
        torch.testing.assert_close(result, ref_addmm)
        result.backward(grad)
        torch.testing.assert_close(b.grad, ref_weight.grad, rtol=0, atol=0)
    monkeypatch.setattr(routes, "_ENABLED", False)
    assert routes.route_mm(a, b) is None
    monkeypatch.setattr(routes, "_ENABLED", True)
    monkeypatch.setattr(policy, "allow_tf32", False)
    assert routes.dot_precision(a, b) == "ieee"
    assert routes.route_mm(a, b) is None


def test_split_k_tail_and_tall_addmm(matrix):
    mm, addmm, _, policy = matrix
    # Non-divisible K exercises the masked final tile and the fixed-order reduction.
    m, k, n = 512, 131073, 512
    a = torch.ones((k, m), device="musa").T
    b = torch.ones((k, n), device="musa")
    assert mm._can_use_mm_split_k(a, b, m, n, k)
    torch.testing.assert_close(
        mm.mm(a, b), torch.full((m, n), float(k), device="musa"), rtol=0, atol=0
    )
    x = torch.ones((16385, 512), device="musa")
    w = torch.ones((512, 512), device="musa").T
    bias = torch.arange(512, device="musa", dtype=torch.float32)
    assert addmm._can_use_addmm_fp32_tall(bias, x, w, 1, 1)
    torch.testing.assert_close(
        addmm.addmm(bias, x, w), (bias + 512).expand_as(x), rtol=0, atol=0
    )
    policy.allow_tf32 = False
    assert not mm._can_use_mm_split_k(a, b, m, n, k)
    assert not addmm._can_use_addmm_fp32_tall(bias, x, w, 1, 1)


def test_matrix90_rne(matrix, monkeypatch):
    _, _, routes, policy = matrix
    monkeypatch.setattr(routes, "_MATRIX90", True)
    # Even and odd halfway cases, including negative numbers and a block tail.
    x = torch.tensor([1, 3, -1, -3, 5, 7], dtype=torch.float32) / 2048
    x = (x + x.sign()).repeat(173, 1).to("musa")
    expected = torch.tensor([0, 4, 0, -4, 4, 8], dtype=torch.float32) / 2048
    expected = (expected + x[0].cpu().sign()).repeat(173, 1).to("musa")
    a, b = routes.matrix90_inputs(x, x.T)
    assert b.stride() == x.T.stride()
    assert torch.equal(a, expected) and torch.equal(b, expected.T)
    policy.allow_tf32 = False
    a, b = routes.matrix90_inputs(x, x)
    assert a is x and b is x


@pytest.mark.parametrize("rows,width", [(8194, 512), (6048, 83)])
def test_descriptor_training(matrix, monkeypatch, rows, width):
    _, _, routes, _ = matrix
    monkeypatch.setattr(routes, "_MATRIX90", True)

    def unexpected_native(*args):
        pytest.fail("the measured descriptor path must not call a vendor GEMM")

    monkeypatch.setattr(routes, "_native_out", unexpected_native)
    x = torch.randn(rows, 512, device="musa", requires_grad=True)
    w = torch.randn(width, 512, device="musa", requires_grad=True)
    bias = torch.randn(width, device="musa")

    def rne(t):
        # Independent reference for inputs drawn near unit scale.
        mantissa, exponent = torch.frexp(t.detach().cpu())
        return torch.ldexp(torch.round(mantissa * 2048) / 2048, exponent).to(t.device)

    rx, rw = rne(x), rne(w)
    ref = torch.addmm(bias, rx, rw.T)
    grad = torch.randn_like(ref)
    rg = rne(grad)
    ref_dx, ref_dw = rg @ rw, rg.T @ rx
    with flag_gems.use_gems(include=["mm", "addmm"]):
        out = torch.addmm(bias, x, w.T)
        dx, dw = torch.autograd.grad(out, (x, w), grad)
    for actual, expected in ((out, ref), (dx, ref_dx), (dw, ref_dw)):
        # Split-K changes the FP32 reduction order. Check the complete tensor.
        assert (actual - expected).norm() <= 1e-3 * expected.norm()


def test_descriptor_guards(matrix, monkeypatch):
    _, _, routes, policy = matrix
    monkeypatch.setattr(routes, "_MATRIX90", True)
    x = torch.empty((6048, 512), device="musa")
    w = torch.empty((512, 512), device="musa")
    bias = torch.empty(512, device="musa")
    assert routes.route_addmm(bias, x, w.T, 0, 1) is None
    assert routes.route_mm(x[:-1], w) is None
    policy.allow_tf32 = False
    assert routes.route_mm(x, w) is None
