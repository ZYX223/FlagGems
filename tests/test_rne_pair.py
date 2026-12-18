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


def _check_pair(pair, expected):
    out, rounded = (x.cpu() for x in pair)
    torch.testing.assert_close(out, expected.cpu(), equal_nan=True)
    bits = out.view(torch.int32)
    rne = (bits + 0xFFF + ((bits >> 13) & 1)) & -8192
    expected_bits = torch.where((bits & 0x7F800000) == 0x7F800000, bits, rne)
    assert torch.equal(rounded.view(torch.int32), expected_bits)


@pytest.mark.cat
@pytest.mark.parametrize("parts", [2, 3])
def test_cat_rne_pair(parts):
    x = torch.randn(7, 520)
    x[0, :4] = torch.tensor(
        [0x3F801000, 0x3F803000, 0x7F800000, 0x7FC00001], dtype=torch.int32
    ).view(torch.float32)
    inputs = [x.to(flag_gems.device)[:, :512]] + [
        torch.randn(7, 512, device=flag_gems.device) for _ in range(parts - 1)
    ]
    _check_pair(flag_gems.cat_rne_pair(inputs), torch.cat(inputs, dim=-1))


@pytest.mark.silu
def test_silu_rne_pair():
    x = torch.randn(3, 513, device=flag_gems.device)
    _check_pair(flag_gems.silu_rne_pair(x), torch.nn.functional.silu(x))
