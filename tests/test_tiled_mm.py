# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

import flag_gems
from benchmark.feature_precision import (
    check_integer_product,
    fast_precision,
    integer_fixture,
)
from flag_gems.utils.tiled_gemm import _prepare, fast_fp32, tiled_mm

pytestmark = pytest.mark.mm


@pytest.mark.parametrize("splits", [1, 4, 16])
@pytest.mark.parametrize("transpose", [False, True])
def test_tile_edges(splits, transpose):
    device = flag_gems.device
    m, n, k = 529, 129, 517
    a = integer_fixture(
        -2, 3, (k, m) if transpose else (m, k), dtype=torch.float32, device=device
    )
    if transpose:
        a = a.T
    b = integer_fixture(-2, 3, (n, k), dtype=a.dtype, device=device).T
    result = tiled_mm(a, b, tile=(64, 64, 32), splits=splits, rounding="hardware")
    check_integer_product(result.cpu(), a.cpu() @ b.cpu())


def test_round_ties_and_mutation():
    device = flag_gems.device
    x = (
        torch.tensor(
            [0x3F801000, 0x3F803000, 0x7F800000, 0x7FC00001], dtype=torch.int32
        )
        .view(torch.float32)
        .reshape(2, 2)
        .T.to(device)
    )
    y = _prepare(x)
    assert y.stride() == x.stride()
    assert y.T.cpu().view(torch.int32).tolist() == [
        [0x3F800000, 0x3F804000],
        [0x7F800000, 0x7FC00001],
    ]
    x.zero_()
    assert _prepare(x).cpu().count_nonzero() == 0


def test_reject_unsupported_layout(monkeypatch):
    monkeypatch.setenv("FLAGGEMS_EXPERIMENTAL_TILED_GEMM", "1")
    x = torch.empty((32, 64), device=flag_gems.device)
    assert not fast_fp32(x[:, ::2], x)
    assert not fast_fp32(x, x)
    assert not fast_fp32(x.half(), x.T.half())


@pytest.mark.parametrize("shape", [(4097, 512, 1536), (512, 1536, 4097)])
def test_public_feature_mm(shape):
    m, n, k = shape
    a = integer_fixture(
        -2, 3, (m, k) if m > k else (k, m), device=flag_gems.device, dtype=torch.float32
    )
    b = integer_fixture(
        -2, 3, (n, k) if m > k else (k, n), device=a.device, dtype=a.dtype
    )
    a, b = (a, b.T) if m > k else (a.T, b)
    with fast_precision(a.device):
        result = flag_gems.mm(a, b)
    check_integer_product(result, torch.mm(a, b))


def test_opt_in(monkeypatch):
    a = torch.empty((64, 64), device=flag_gems.device)
    with fast_precision(a.device):
        if flag_gems.vendor_name in {"metax", "hygon", "thead", "mthreads", "ascend"}:
            assert fast_fp32(a, a)
        with monkeypatch.context() as disabled:
            disabled.delenv("FLAGGEMS_EXPERIMENTAL_TILED_GEMM", raising=False)
            assert not fast_fp32(a, a)


def test_exact_tile_boundaries():
    # One nonzero product per output, including the last K tile and both tails.
    m, n, k = 529, 129, 517
    a = torch.zeros((m, k), device=flag_gems.device, dtype=torch.float32)
    b = torch.zeros((k, n), device=a.device, dtype=a.dtype)
    a[:, -1] = torch.arange(m, device=a.device, dtype=a.dtype) % 8
    b[-1, :] = torch.arange(n, device=a.device, dtype=a.dtype) % 16
    result = tiled_mm(a, b, tile=(64, 64, 32), splits=4, rounding="hardware")
    expected = a[:, -1:].cpu() * b[-1:, :].cpu()
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
