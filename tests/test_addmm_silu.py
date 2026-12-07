# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

import flag_gems
from benchmark.feature_precision import fast_precision, integer_fixture

pytestmark = pytest.mark.addmm_silu


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("case", ["vector", "broadcast", "beta_zero", "empty_k"])
def test_addmm_silu(dtype, case):
    m, n, k = (
        (4097, 512, 1536)
        if case == "vector" and dtype == torch.float32
        else (31, 65, 0 if case == "empty_k" else 33)
    )

    def rand(*shape):
        return integer_fixture(-1, 2, shape, device=flag_gems.device, dtype=dtype)

    a, b = rand(m, k), rand(n, k).T
    bias = rand(m, 1) if case == "broadcast" else rand(n)
    alpha, beta = (-0.5, 2) if case == "broadcast" else (1, 1)
    if case == "beta_zero":
        bias.fill_(float("nan"))
        beta = 0
    with fast_precision(a.device):
        result = flag_gems.addmm_silu(bias, a, b, alpha=alpha, beta=beta)
        reference = torch.nn.functional.silu(
            torch.addmm(bias, a, b, alpha=alpha, beta=beta)
        )
    torch.testing.assert_close(
        result, reference, atol=1e-5, rtol=0.01 if dtype != torch.float32 else 1e-5
    )


def test_inference_only():
    a = torch.ones((2, 2), device=flag_gems.device, requires_grad=True)
    with pytest.raises(RuntimeError, match="inference-only"):
        flag_gems.addmm_silu(a, a, a)
