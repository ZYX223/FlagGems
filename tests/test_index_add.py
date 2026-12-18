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
import random
import time
from contextlib import nullcontext

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg

if cfg.QUICK_MODE:
    DIM_LIST = [1]
else:
    DIM_LIST = [0, 1]

random.seed(time.time() // 100)


CONTIGUOUS_SUFFIX_CASES = [
    ((1024, 4), 0),
    ((1, 2048, 8), 1),
    ((2, 8, 2048, 16), 2),
    ((2, 8, 2048, 32), 2),
    ((1024, 64), 0),
]


def _make_repeated_index(index_len):
    index_range = max(index_len // 2, 1)
    return torch.arange(index_len, device=flag_gems.device) % index_range


@pytest.mark.index_add
@pytest.mark.parametrize("shape", utils.REDUCTION_SHAPES)
@pytest.mark.parametrize("dim", DIM_LIST)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_index_add(shape, dim, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    src_shape = list(inp.shape)
    index_max = src_shape[dim]
    index_len = index_max
    index = torch.randperm(index_len, device=flag_gems.device)
    src_shape[dim] = index_len
    src = torch.randn(src_shape, dtype=dtype, device=flag_gems.device)
    alpha = 2

    ref_inp = utils.to_reference(inp)
    ref_src = utils.to_reference(src)
    ref_index = utils.to_reference(index)
    ref_out = torch.index_add(ref_inp, dim, ref_index, ref_src, alpha=alpha)
    with flag_gems.use_gems():
        res_out = torch.index_add(inp, dim, index, src, alpha=alpha)

    utils.gems_assert_close(res_out, ref_out, dtype=dtype, reduce_dim=dim)


@pytest.mark.index_add
@pytest.mark.parametrize("shape, dim", CONTIGUOUS_SUFFIX_CASES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_index_add_contiguous_suffix(shape, dim, dtype):
    inp = torch.zeros(shape, dtype=dtype, device=flag_gems.device)
    index = _make_repeated_index(inp.size(dim))
    src = torch.ones(shape, dtype=dtype, device=flag_gems.device)
    alpha = 2

    ref_inp = utils.to_reference(inp)
    ref_src = utils.to_reference(src)
    ref_index = utils.to_reference(index)
    ref_out = torch.index_add(ref_inp, dim, ref_index, ref_src, alpha=alpha)
    with flag_gems.use_gems():
        res_out = torch.index_add(inp, dim, index, src, alpha=alpha)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.index_add_
@pytest.mark.parametrize("shape", utils.REDUCTION_SHAPES)
@pytest.mark.parametrize("dim", DIM_LIST)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_index_add_(shape, dim, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    src_shape = list(inp.shape)
    index_max = src_shape[dim]
    index_len = index_max
    index = torch.randperm(index_len, device=flag_gems.device)
    src_shape[dim] = index_len
    src = torch.randn(src_shape, dtype=dtype, device=flag_gems.device)
    alpha = 2

    ref_inp = utils.to_reference(inp)
    ref_src = utils.to_reference(src)
    ref_index = utils.to_reference(index)
    ref_inp.index_add_(dim, ref_index, ref_src, alpha=alpha)
    with flag_gems.use_gems():
        inp.index_add_(dim, index, src, alpha=alpha)

    utils.gems_assert_close(inp, ref_inp, dtype=dtype, reduce_dim=dim)


@pytest.mark.index_add_
@pytest.mark.parametrize("shape, dim", CONTIGUOUS_SUFFIX_CASES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_index_add_inplace_contiguous_suffix(shape, dim, dtype):
    inp = torch.zeros(shape, dtype=dtype, device=flag_gems.device)
    index = _make_repeated_index(inp.size(dim))
    src = torch.ones(shape, dtype=dtype, device=flag_gems.device)
    alpha = 2

    ref_inp = utils.to_reference(inp)
    ref_src = utils.to_reference(src)
    ref_index = utils.to_reference(index)
    ref_inp.index_add_(dim, ref_index, ref_src, alpha=alpha)
    with flag_gems.use_gems():
        inp.index_add_(dim, index, src, alpha=alpha)

    utils.gems_assert_equal(inp, ref_inp)


@pytest.mark.index_add
@pytest.mark.index_add_
@pytest.mark.parametrize("inplace", [False, True])
def test_index_add_invalid_index(inplace):
    shape = (2, 4, 8)
    dim = 1
    inp = torch.zeros(shape, device=flag_gems.device)
    src = torch.ones((2, 2, 8), device=flag_gems.device)
    index = torch.tensor([0, shape[dim]], device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    with (
        flag_gems.use_gems(),
        pytest.raises(AssertionError, match=r"0 <= index < self\.size\(dim\)"),
    ):
        if inplace:
            inp.index_add_(dim, index, src)
        else:
            torch.index_add(inp, dim, index, src)

    utils.gems_assert_equal(inp, ref_inp)


@pytest.mark.index_add_
@pytest.mark.skipif(flag_gems.vendor_name != "metax", reason="MetaX row kernels")
@pytest.mark.parametrize(
    "batch,width,dim,alpha",
    [(1, 512, 1, 1), (1, 512, -2, 1), (1, 512, 1, 2), (2, 512, 1, 1), (1, 511, 1, 1)],
)
def test_index_add_metax_repeated_rows(batch, width, dim, alpha):
    inp = torch.ones((batch, 4, width), device=flag_gems.device, dtype=torch.float32)
    src = torch.arange(batch * 3 * width, device=inp.device, dtype=inp.dtype)
    src = src.reshape(batch, 3, width)
    index = torch.tensor([2, 2, 1], device=inp.device)
    expected = inp.index_add(dim, index, src, alpha=alpha)
    with flag_gems.use_gems(include=["index_add_"]):
        result = inp.index_add_(dim, index, src, alpha=alpha)
    assert result is inp
    torch.testing.assert_close(inp, expected, atol=0, rtol=0)


@pytest.mark.index_add
@pytest.mark.index_add_
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon static indices")
@pytest.mark.parametrize("offset", [0, 1, 2])
@torch.no_grad()
def test_index_add_hygon_sorted_view(offset):
    backend = importlib.import_module(flag_gems.index_add_.__module__)
    rows = 22000
    root = torch.arange(rows, device=flag_gems.device).repeat_interleave(3).clone()
    index = root[offset : offset + 65536]
    src = torch.randn((2, index.numel(), 7), device=root.device).round()
    inp = torch.ones((2, rows, 7), device=root.device)
    expected = torch.index_add(inp, 1, index, src, alpha=2)
    with backend.use_trusted_index_add_inference():
        result = flag_gems.index_add(inp, -2, index, src, alpha=2)
        assert flag_gems.index_add_(inp, 1, index, src, alpha=2) is inp
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    torch.testing.assert_close(inp, expected, rtol=0, atol=0)


@pytest.mark.index_add_
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon static indices")
@torch.no_grad()
def test_index_add_hygon_revalidates_static_index():
    backend = importlib.import_module(flag_gems.index_add_.__module__)
    index = torch.tensor([0, 2, 2], device=flag_gems.device)
    src = torch.ones((3, 4), device=index.device)
    out = torch.zeros_like(src)
    with backend.use_trusted_index_add_inference():
        # The first slice fits, but its root must be valid for all later slices.
        with pytest.raises(AssertionError):
            flag_gems.index_add_(out[:2], 0, index[:1], src[:1])
        flag_gems.index_add_(out, 0, index, src)
        expected = out.clone()
        with pytest.raises(AssertionError):
            flag_gems.index_add_(out[:2], 0, index, src)
        index[0] = -1
        with pytest.raises(AssertionError):
            flag_gems.index_add_(out, 0, index, src)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.index_add_
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend index validation")
def test_ascend_index_add_empty_and_overlap():
    inp = torch.ones((2, 3), device=flag_gems.device)
    empty = torch.empty(0, dtype=torch.int64, device=inp.device)
    src = inp.new_empty(2, 0)
    assert flag_gems.index_add_(inp, -1, empty, src) is inp
    copied = flag_gems.index_add(inp, -1, empty, src)
    assert copied.data_ptr() != inp.data_ptr()
    torch.testing.assert_close(copied, inp)

    index = torch.arange(2, device=inp.device)
    with pytest.raises(RuntimeError, match="overlaps"):
        flag_gems.index_add_(inp, 1, index, inp[:, :2])


@pytest.mark.index_add
@pytest.mark.index_add_
@pytest.mark.skipif(
    flag_gems.vendor_name not in ("mthreads", "ascend"), reason="Backend row scatter"
)
def test_index_add_repeated_padded_rows():
    idx = torch.tensor([2, 0, 2, 5, 0], dtype=torch.int32)
    storage = torch.arange(2 * 5 * 240, dtype=torch.float32).reshape(2, 5, -1)
    x = torch.ones((2, 6, 79))
    expected = x.index_add(1, idx, storage[..., 7:86], alpha=-0.5)
    dst = x.to(flag_gems.device)
    index = idx.to(dst.device)
    values = storage.to(dst.device)[..., 7:86]
    result = flag_gems.index_add(dst, -2, index, values, alpha=-0.5)
    torch.testing.assert_close(result.cpu(), expected, atol=0, rtol=0)
    torch.testing.assert_close(dst.cpu(), x, atol=0, rtol=0)
    assert flag_gems.index_add_(dst, -2, index, values, alpha=-0.5) is dst
    torch.testing.assert_close(dst.cpu(), expected, atol=0, rtol=0)


@pytest.mark.index_add_
@pytest.mark.skipif(flag_gems.vendor_name != "mthreads", reason="Static MUSA indices")
@torch.no_grad()
def test_index_add_mutated_index(monkeypatch):
    fn = flag_gems.index_add_
    cache = fn.__globals__["index_bounds"].__globals__
    monkeypatch.setitem(cache, "_STATIC", True)
    scope = fn.__globals__["use_trusted_index_add_inference"]
    x = torch.zeros((1, 7, 79), device=flag_gems.device)
    src = torch.ones((1, 5, 79), device=x.device)
    for trusted in (False, True):
        idx = torch.arange(5, device=x.device)
        with scope() if trusted else nullcontext():
            fn(x, 1, idx, src)
            before = x.clone()
            idx[-1] = 7
            with pytest.raises(AssertionError):
                fn(x, 1, idx, src)
            torch.testing.assert_close(x, before)


@pytest.mark.index_add_
@pytest.mark.skipif(flag_gems.vendor_name != "mthreads", reason="Static MUSA indices")
@pytest.mark.parametrize("ordered", [False, True])
@torch.no_grad()
def test_index_add_trusted_chunk(ordered):
    # The slice starts and ends inside a run of three. The unordered case
    # instead has eight contributions per destination and reuses its segments.
    ids = torch.arange(65544)
    ids = ids // 3 if ordered else ids % 8193
    index = ids.to(flag_gems.device)[1:-1]
    src = torch.ones((1, index.numel(), 8))
    x = torch.zeros((1, 21848, 8))
    expected = x.index_add(1, ids[1:-1], src, alpha=0.5)
    values = src.to(flag_gems.device)
    fn = flag_gems.index_add_
    with fn.__globals__["use_trusted_index_add_inference"]():
        for _ in range(2):
            out = fn(x.to(values.device), 1, index, values, alpha=0.5)
            torch.testing.assert_close(out.cpu(), expected, atol=0, rtol=0)


@pytest.mark.index_add_
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend grouped accumulation"
)
@pytest.mark.parametrize("width", [33, 512])
def test_index_add_grouped_(width):
    from flag_gems.runtime.backend._ascend.ops.index_add import index_add_grouped_

    device = flag_gems.device
    x = torch.randn(1, 5, width, device=device, requires_grad=True)
    values = torch.randn(1, 22, width, device=device)[:, ::2].requires_grad_()
    root = torch.arange(22, device=device) // 6
    index = root[1::2]
    for _ in range(2):
        expected = x.index_add(1, index, values, alpha=0.5)
        out = x.clone()
        actual = index_add_grouped_(out, 1, index, values, alpha=0.5)
        assert actual is out
        torch.testing.assert_close(actual, expected)
        grad = torch.randn_like(out)
        for v, ref in zip(
            torch.autograd.grad(actual, (x, values), grad),
            torch.autograd.grad(expected, (x, values), grad),
        ):
            torch.testing.assert_close(v, ref)
        root[1] = 4
    root[1] = 5
    out = x.detach().clone()
    with pytest.raises(IndexError):
        index_add_grouped_(out, 1, index, values)
    torch.testing.assert_close(out, x)
