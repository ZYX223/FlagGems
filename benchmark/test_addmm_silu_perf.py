# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

import flag_gems

from .feature_precision import fast_precision
from .test_feature_addmm import FeatureAddMM


def torch_op(bias, a, b):
    return torch.nn.functional.silu(torch.addmm(bias, a, b))


@pytest.mark.addmm_silu
def test_addmm_silu():
    with fast_precision(flag_gems.device):
        FeatureAddMM(
            op_name="addmm_silu",
            torch_op=torch_op,
            gems_op=flag_gems.addmm_silu,
            dtypes=[torch.float32],
        ).run()
