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
from flag_gems.utils.tiled_gemm import feature_bias

pytestmark = pytest.mark.addmm


@pytest.mark.parametrize("scale", [(1, 1), (2, 0), (-1, 0.5)])
def test_feature_addmm(scale):
    alpha, beta = scale
    device = flag_gems.device
    a = integer_fixture(-2, 3, (4097, 1536), device=device, dtype=torch.float32)
    b = integer_fixture(-2, 3, (512, 1536), device=device, dtype=a.dtype).T
    bias = torch.arange(512, device=device, dtype=a.dtype)
    if beta == 0:
        bias.fill_(float("nan"))
    with fast_precision(device):
        result = flag_gems.addmm(bias, a, b, alpha=alpha, beta=beta)
    expected = torch.addmm(bias, a, b, alpha=alpha, beta=beta)
    check_integer_product(result, expected)


def test_feature_bias_rejects_other_contracts():
    a = torch.empty((64, 64), device=flag_gems.device)
    for bias in (a, a[0, ::2], a[:, 0], a[0].half()):
        assert not feature_bias(bias, a, a, 1, 1)
    assert not feature_bias(a[0], a, a, 0, 1)
    assert not feature_bias(a[0], a, a, 1, 2)
