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

import math

import pytest
import torch

import flag_gems
from flag_gems.utils import shape_utils

from . import base, consts, utils

FEATURE_SHAPES = ((1, 40962, 512), (2, 40962, 128))


class TensorSelectBenchmark(base.GenericBenchmark2DOnly):
    def set_more_metrics(self):
        return ["gbps"]

    def set_more_shapes(self):
        # Speed Up Benchmark Test, Big Shape Will Cause Timeout
        if flag_gems.vendor_name == "kunlunxin":
            return []

        shapes = super().set_more_shapes()
        shapes = [
            # this filter is for scatter
            shape
            for shape in shapes
            if len(shape) == 2 and shape[0] > 16 and shape[1] > 16
        ]
        if flag_gems.vendor_name in ("hygon", "thead", "metax", "ascend", "mthreads"):
            shapes.extend(FEATURE_SHAPES)
        return shapes


def _input_fn(shape, cur_dtype, device):
    if shape in FEATURE_SHAPES:
        # Gather repeated rows from both dense and padded feature views.
        batch, rows, width = shape
        index = torch.randint(rows, (131072,), device=device)
        for padding in (0, 16):
            x = utils.generate_tensor_input(
                (batch, rows, width + padding), cur_dtype, device
            )
            yield x[..., :width], 1, index
        return

    inp = utils.generate_tensor_input(shape, cur_dtype, device)
    threshold = 0.1
    dim = 0
    index_size = inp.size(dim)

    index = torch.randint(
        0, index_size, [math.floor(index_size * threshold)], device=device
    )
    yield inp, dim, index


def _get_gbps(bench_fn_args, latency):
    inp = bench_fn_args[0]
    dim = bench_fn_args[1]
    if dim == 1 and inp.ndim == 3:
        index = bench_fn_args[2]
        row_bytes = inp.size(0) * inp.size(2) * inp.element_size()
        io_amount = index.numel() * (2 * row_bytes + index.element_size())
        return io_amount * 1e-9 / (latency * 1e-3)
    io_amount = shape_utils.size_in_bytes(inp) * 2 // inp.size(dim)
    return io_amount * 1e-9 / (latency * 1e-3)


@pytest.mark.index_select
def test_index_select():
    bench = TensorSelectBenchmark(
        op_name="index_select",
        input_fn=_input_fn,
        torch_op=torch.index_select,
        dtypes=consts.FLOAT_DTYPES,
        get_gbps=_get_gbps,
    )
    bench.run()
