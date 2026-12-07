# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

import flag_gems

from . import base
from .feature_precision import fast_precision


class FeatureMM(base.Benchmark):
    def set_shapes(self, shape_file_path=None):
        # (M,N,K,transposed A) includes a partial final tile and long-K dW.
        self.shapes = [
            (16385, 512, 1536, False),
            (4097, 512, 1536, False),
            (131072, 512, 1536, False),
            (512, 1536, 131072, True),
            (512, 1536, 327660, True),
        ]

    def get_input_iter(self, dtype):
        for m, n, k, transposed in self.shapes:

            def rand(*shape):
                return torch.randn(shape, device=self.device, dtype=dtype)

            yield (
                (rand(k, m).T, rand(k, n)) if transposed else (rand(m, k), rand(n, k).T)
            )


@pytest.mark.mm
def test_feature_mm():
    with fast_precision(flag_gems.device):
        FeatureMM(
            op_name="mm",
            torch_op=torch.mm,
            gems_op=flag_gems.mm,
            dtypes=[torch.float32],
        ).run()
