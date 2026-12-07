# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

import flag_gems

from . import base
from .feature_precision import fast_precision


class FeatureAddMM(base.Benchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = [
            (16385, 512, 1536),
            (4097, 512, 1536),
            (32766, 512, 512),
            (131072, 512, 1536),
            (327660, 512, 1536),
        ]

    def get_input_iter(self, dtype):
        for m, n, k in self.shapes:

            def rand(*shape):
                return torch.randn(shape, device=self.device, dtype=dtype)

            yield rand(n), rand(m, k), rand(n, k).T


@pytest.mark.addmm
def test_feature_addmm():
    with fast_precision(flag_gems.device):
        FeatureAddMM(
            op_name="addmm",
            torch_op=torch.addmm,
            gems_op=flag_gems.addmm,
            dtypes=[torch.float32],
        ).run()
