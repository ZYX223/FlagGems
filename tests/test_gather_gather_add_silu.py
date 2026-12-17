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

import inspect

import pytest
import torch

import flag_gems

pytestmark = [
    pytest.mark.gather_gather_add_silu,
    pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon fusion"),
]


def _inputs(prefix, edges, width, index_dtype):
    def matrix(rows):
        return torch.randn(*prefix, rows, width, device=flag_gems.device)

    def index(rows):
        return torch.randint(
            rows, (2 * edges,), device=flag_gems.device, dtype=index_dtype
        )[1::2]

    return matrix(edges), matrix(11), index(11), matrix(7), index(7)


def _check(hidden, src, s, dst, d):
    expected = torch.nn.functional.silu(
        (hidden + src.index_select(-2, s)) + dst.index_select(-2, d)
    )
    actual = flag_gems.gather_gather_add_silu(hidden, src, s, dst, d)
    torch.testing.assert_close(actual, expected, equal_nan=True)


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize(
    "prefix,edges,width",
    [((), 0, 16), ((2,), 9, 0), ((), 5, 3), ((2,), 37, 513), ((2, 3), 17, 512)],
)
def test_gather_gather_add_silu(prefix, edges, width, index_dtype):
    _check(*_inputs(prefix, edges, width, index_dtype))


def test_ordered_additions():
    x, src, s, dst, d = _inputs((2,), 33, 17, torch.int64)
    _check(x.fill_(2.0**25), src.fill_(-(2.0**25)), s.zero_(), dst.fill_(1), d.zero_())


@pytest.mark.parametrize("bad_index", [-1, 7])
def test_static_indices_are_revalidated(bad_index, monkeypatch):
    index_add = inspect.getmodule(flag_gems.index_add_)

    validate = index_add._index_is_in_bounds_on_device
    checked = []

    def track(index, bound):
        checked.append(bound)
        return validate(index, bound)

    monkeypatch.setattr(index_add, "_index_is_in_bounds_on_device", track)
    x, src, s, dst, d = _inputs((1,), 9, 23, torch.int64)
    s, d = s.contiguous(), d.contiguous()
    with torch.no_grad(), index_add.use_trusted_index_add_inference():
        _check(x, src, s, dst, d)
        _check(x, src, s, dst, d)
        assert checked == [11, 7]
        d[0] = bad_index
        with pytest.raises(AssertionError):
            flag_gems.gather_gather_add_silu(x, src, s, dst, d)


def test_invalid_inputs():
    x, src, s, dst, d = _inputs((2,), 9, 32, torch.int64)
    op = flag_gems.gather_gather_add_silu
    with pytest.raises(TypeError, match="indices"):
        op(x, src, s.float(), dst, d)
    with pytest.raises(ValueError, match="per edge"):
        op(x, src, s[:-1], dst, d)
    with pytest.raises(ValueError, match="feature widths"):
        op(x, src, s, dst[..., :-1], d)
    with pytest.raises(RuntimeError, match="inference-only"):
        op(x.requires_grad_(), src, s, dst, d)
