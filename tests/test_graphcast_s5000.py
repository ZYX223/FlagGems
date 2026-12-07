# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

import flag_gems
from benchmark.feature_precision import fast_precision
from examples import graphcast_s5000 as hybrid

pytestmark = [pytest.mark.mm, pytest.mark.addmm]


def test_layout_and_shape():
    assert len(hybrid._MM_NN) == 20
    assert len(hybrid._MM_TN) == len(hybrid._ADDMM_NT) == 21

    def matrix(m, n):
        return torch.empty((m, n), device="meta")

    for m, n, k in hybrid._MM_NN:
        assert hybrid._matches(matrix(m, k), matrix(k, n))
    for m, n, k in hybrid._MM_TN:
        assert hybrid._matches(matrix(k, m).T, matrix(k, n))
    for m, n, k in hybrid._ADDMM_NT:
        bias = torch.empty(n, device="meta")
        assert hybrid._matches(matrix(m, k), matrix(n, k).T, bias)
        assert not hybrid._matches(matrix(m, k), matrix(k, n), bias)
    bias = torch.empty(512, device="meta")
    assert not hybrid._matches(matrix(16385, 1536), matrix(512, 1536).T, bias)
    assert not hybrid._matches(matrix(40962, 512), matrix(512, 184))


@pytest.mark.skipif(
    flag_gems.vendor_name != "mthreads"
    or torch.musa.device_count() != 1
    or "S5000" not in torch.musa.get_device_name(0),
    reason="requires one visible S5000",
)
@pytest.mark.parametrize("rows,width", [(6048, 512), (45881, 4)])
def test_scoped_projection(monkeypatch, rows, width):
    x = torch.randn((rows, width), device="musa")
    w = torch.randn((512, width), device="musa", requires_grad=True)
    b = torch.randn(512, device="musa", requires_grad=True)
    dy = torch.randn((rows, 512), device="musa")
    calls = []
    native = hybrid._native

    def record(op, *args):
        calls.append(op)
        return native(op, *args)

    monkeypatch.setattr(hybrid, "_native", record)

    def run():
        y = torch.addmm(b, x, w.T)
        return (y, *torch.autograd.grad(y, (w, b), dy))

    with fast_precision("musa"):
        expected = run()
        with hybrid.use_s5000():
            actual = run()
        assert calls == (
            [torch.ops.aten.addmm.out, torch.ops.aten.mm.out] if width == 512 else []
        )
        for value, ref in zip(actual, expected):
            assert (value - ref).norm() <= 0.005 * ref.norm()
        assert flag_gems.current_work_registrar is None
