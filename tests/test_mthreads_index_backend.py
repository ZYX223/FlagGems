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

pytestmark = pytest.mark.skipif(
    flag_gems.vendor_name != "mthreads", reason="MUSA indexing paths"
)


@pytest.mark.index_add
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_strided_index_add(dtype):
    # Check padding as well as the updated rows. Repeated indices must accumulate.
    storage = torch.zeros((2, 7, 66), device=flag_gems.device)
    dst = storage[..., 1:34]
    src = torch.ones_like(storage)[:, :5, 2:35]
    index = torch.tensor([6, 1, 6, 3, 1], device=dst.device, dtype=dtype)
    expected = storage.cpu().clone()
    expected[..., 1:34].index_add_(1, index.long().cpu(), src.cpu(), alpha=-2)
    with flag_gems.use_gems():
        result = dst.index_add_(-2, index, src, alpha=-2)
        assert result.data_ptr() == dst.data_ptr()
        dst.index_add_(1, index[:0], src[:, :0])
    torch.testing.assert_close(storage.cpu(), expected)


@pytest.mark.index_select
def test_strided_index_select():
    inp = torch.arange(2 * 7 * 1024, dtype=torch.float32, device=flag_gems.device)
    inp = inp.view(2, 7, 1024)[..., 512:]
    index = torch.tensor([6, 0, 6, 2, 1], device=inp.device)
    expected = inp.index_select(1, index)
    invalid = torch.tensor([7], device=inp.device)
    with flag_gems.use_gems():
        result = inp.index_select(-2, index)
        with pytest.raises(IndexError):
            inp.index_select(1, invalid)
    torch.testing.assert_close(result, expected)


@pytest.mark.index_put_impl_
def test_signed_index_backward():
    dst = torch.zeros((5, 1, 17), device=flag_gems.device)
    index = torch.tensor([-1, 4, -5], device=dst.device)
    src = torch.ones((3, 1, 17), device=dst.device)
    expected = dst.clone()
    expected[0] = 1
    expected[4] = 2
    with flag_gems.use_gems():
        torch.ops.aten._index_put_impl_(dst, [index], src, True, True)
    torch.testing.assert_close(dst, expected)


@pytest.mark.index_add
@pytest.mark.index_put_impl_
@pytest.mark.parametrize("backward", [False, True])
def test_grouped_index_accumulation(backward, monkeypatch):
    # Both measured layouts must work without any native fallback.
    monkeypatch.delenv("S5000_HYBRID_NATIVE_MATRIX", raising=False)
    rows, length, width = 40962, 327660, 512
    device = flag_gems.device
    index = torch.arange(length, device=device) % (rows - 1)
    dst = torch.ones((rows, 1, width), device=device)
    src = torch.ones((length, 1, width * (3 if backward else 1)), device=device)
    src = src[..., :width]
    counts = torch.bincount(index.cpu(), minlength=rows)
    expected = (counts.float() + 1).to(device)[:, None, None].expand_as(dst)
    with flag_gems.use_gems():
        if backward:
            torch.ops.aten._index_put_impl_(dst, [index], src, True, True)
        else:
            dst.transpose(0, 1).index_add_(1, index, src.transpose(0, 1))
    torch.testing.assert_close(dst, expected)


@pytest.mark.index_add
def test_native_index_add_opt_in(monkeypatch):
    if triton.runtime.driver.active.get_current_target().arch != "ph1":
        pytest.skip("S5000 only")
    backend = importlib.import_module(flag_gems.index_add_.__module__)
    routes = importlib.import_module(".grouped_index_accumulate", backend.__package__)
    if not routes._vendor_out_is_available():
        pytest.skip("TorchMUSA index_add.out is unavailable")
    device = flag_gems.device
    dst = torch.zeros((1, 40962, 512), device=device)
    src = torch.ones((1, 45881, 512), device=device)
    index = torch.arange(src.size(1), device=device) % dst.size(1)
    expected = dst.index_add(1, index, src)
    monkeypatch.delenv("S5000_HYBRID_NATIVE_MATRIX", raising=False)
    assert not routes.grouped_index_accumulate(dst, index, src, dim=1)
    monkeypatch.setenv("S5000_HYBRID_NATIVE_MATRIX", "1")
    assert routes.grouped_index_accumulate(dst, index, src, dim=1)
    torch.testing.assert_close(dst, expected)


@pytest.mark.index_add
def test_bfloat16_repeated_rows_preserve_view():
    storage = torch.ones((5, 10), dtype=torch.bfloat16, device=flag_gems.device)
    dst = storage[:, ::2]
    index = torch.tensor([1, 1, 3], device=dst.device)
    src = torch.arange(15, device=dst.device).reshape(3, 5).bfloat16() / 8
    expected = torch.index_add(dst, 0, index, src, alpha=-2)
    with flag_gems.use_gems(include=["index_add", "index_add_"]):
        result = torch.index_add(dst, 0, index, src, alpha=-2)
        updated = dst.index_add_(0, index, src, alpha=-2)
    assert updated.data_ptr() == dst.data_ptr()
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    torch.testing.assert_close(dst, expected, rtol=0, atol=0)
    assert torch.all(storage[:, 1::2] == 1)
    with flag_gems.use_gems(include=["index_add", "index_add_"]):
        dst.index_add_(0, index[:0], src[:0])
        with pytest.raises(RuntimeError):
            dst.index_add_(0, index, src[:, :2])
    torch.testing.assert_close(dst, expected, rtol=0, atol=0)


@pytest.mark.index_add
def test_static_indices_reuse_views_and_invalidate(monkeypatch):
    backend = importlib.import_module(flag_gems.index_add_.__module__)
    plans = importlib.import_module(".grouped_index_accumulate", backend.__package__)
    monkeypatch.setattr(plans, "_STATIC", True)
    x = torch.tensor([2, 0, 2, 1], device=flag_gems.device)

    def groups(view, rows=3):
        return plans._cached(view, rows, plans._groups)

    first = groups(x[:3])
    assert groups(x[:3]) is first
    assert groups(x[1:]) is not first
    assert groups(x[:3], 4) is not first
    assert plans.index_bounds(x[:3]) == (0, 2)
    x[0] = 0
    changed = groups(x[:3])
    assert changed is not first
    assert changed[1].tolist() == [2, 2, 3]
    x[1] = -1
    assert plans.index_bounds(x[:3]) == (-1, 2)
    with torch.inference_mode():
        y = x.clone()
        assert plans.index_bounds(y) == (-1, 2)
        y[1] = 1
        assert plans.index_bounds(y) == (0, 2)
