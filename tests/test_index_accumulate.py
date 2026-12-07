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

import pytest
import torch

import flag_gems


def record_reductions(monkeypatch, op, name):
    # Check the actual registered function, including vendor module aliases.
    namespace = op.__globals__
    original = namespace[name]
    results = []

    def record(*args, **kwargs):
        used = original(*args, **kwargs)
        results.append(used)
        return used

    monkeypatch.setitem(namespace, name, record)
    return results


@pytest.mark.index_add
@pytest.mark.index_add_
@pytest.mark.parametrize("width", [79, 80, 513])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_feature_rows(width, dtype):
    device = flag_gems.device
    index = torch.tensor([3, 0, 3, 2, 0], device=device, dtype=dtype)
    x = torch.ones((2, 5, width), device=device)
    src = torch.arange(2 * 5 * width, device=device, dtype=torch.float32).reshape(
        2, 5, width
    )
    padded = torch.empty((2, 5, 3 * width), device=device)
    padded[:, :, width : 2 * width] = src
    for values in (src, padded[:, :, width : 2 * width]):
        expected = torch.index_add(x, 1, index, values, alpha=-0.5)
        actual = flag_gems.index_add(x, -2, index, values, alpha=-0.5)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(x, torch.ones_like(x))
        dst = x.clone()
        assert flag_gems.index_add_(dst, 1, index, values, alpha=-0.5) is dst
        torch.testing.assert_close(dst, expected)


@pytest.mark.index_add_
@pytest.mark.skipif(
    flag_gems.vendor_name not in ("hygon", "mthreads"), reason="ordered triples"
)
def test_triples_tail_and_mutated_view(monkeypatch):
    routes = record_reductions(monkeypatch, flag_gems.index_add_, "try_add_triples")
    device = flag_gems.device
    count = 65537
    index = (torch.arange(count + 3, device=device) // 3)[3:]
    src = torch.ones((1, count, 65), device=device)
    x = torch.ones((1, count // 3 + 3, 65), device=device)
    for mutate in (False, True):
        if mutate:
            # A repeated destination in two different runs invalidates exclusive writes.
            index[6:9] = index[0].item()
            index[1] = 4
        expected = x.index_add(1, index, src)
        actual = flag_gems.index_add_(x.clone(), 1, index, src)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert routes[-1] is (not mutate)


@pytest.mark.index_put_impl_
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend prefix and row dispatch"
)
@pytest.mark.parametrize("shape", [(8, 1, 65), (8, 2, 7), (8, 1, 1)])
def test_put_negative_broadcast_and_bounds(shape):
    device = flag_gems.device
    index = torch.tensor([-1, 0, 7, 3, 2, 1], device=device)[::2]
    x = torch.ones(shape, device=device)
    for v in (
        torch.ones((3, *shape[1:]), device=device),
        torch.tensor(2.0, device=device),
    ):
        expected = x.index_put((index,), v, accumulate=True)
        dst = x.clone()
        assert flag_gems._index_put_impl_(dst, [index], v, True, False) is dst
        torch.testing.assert_close(dst, expected)
    dst = x.clone()
    with pytest.raises(IndexError):
        flag_gems._index_put_impl_(dst, [index + 10], v, True, False)
    torch.testing.assert_close(dst, x)
    unique = torch.tensor([0, 1, 2], device=device)
    values = torch.zeros((3, *shape[1:]), device=device)
    actual = flag_gems._index_put_impl_(dst, [unique], values, False, False)
    torch.testing.assert_close(actual, x.index_put((unique,), values))


@pytest.mark.index_add_
@pytest.mark.index_put_impl_
@pytest.mark.skipif(
    flag_gems.vendor_name != "mthreads", reason="MThreads grouped reduction"
)
def test_grouped_add_and_put(monkeypatch):
    adds = record_reductions(
        monkeypatch, flag_gems.index_add_, "grouped_index_accumulate"
    )
    puts = record_reductions(
        monkeypatch, flag_gems._index_put_impl_, "grouped_index_accumulate"
    )
    device = flag_gems.device
    count, rows, width = 65536, 8192, 512
    index = torch.arange(count, device=device) % (rows - 1)
    values = torch.ones((count, 1, width), device=device)
    x = torch.ones((rows, 1, width), device=device)
    expected = x.index_add(0, index, values)
    actual = flag_gems.index_add_(
        x.transpose(0, 1).clone(), 1, index, values.transpose(0, 1)
    )
    torch.testing.assert_close(actual, expected.transpose(0, 1), rtol=0, atol=0)
    padded = torch.empty((count, 1, 3 * width), device=device)
    view = padded[:, :, width : 2 * width]
    view.copy_(values)
    dst = flag_gems._index_put_impl_(x.clone(), [index], view, True, True)
    torch.testing.assert_close(dst, expected, rtol=0, atol=0)
    assert adds == puts == [True]


@pytest.mark.index_add
@pytest.mark.skipif(flag_gems.vendor_name != "metax", reason="MetaX suffix selection")
@pytest.mark.parametrize(
    "dim,width,route", [(0, 512, "flat"), (1, 79, "flat"), (1, 80, "tile")]
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_metax_suffix_selection(monkeypatch, dim, width, route, dtype):
    calls = record_reductions(
        monkeypatch, flag_gems.index_add, f"_run_contiguous_suffix_{route}_path"
    )
    shape = (5, width) if dim == 0 else (2, 5, width)
    x = torch.ones(shape, dtype=dtype, device=flag_gems.device)
    index = torch.tensor([3, 0, 3, 1, 0], device=flag_gems.device)
    src = torch.ones_like(x)
    expected = x.index_add(dim, index, src)
    actual = flag_gems.index_add(x, dim, index, src)
    assert len(calls) == 1
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
