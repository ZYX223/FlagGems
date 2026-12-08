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

pytestmark = pytest.mark.skipif(
    flag_gems.vendor_name != "mthreads" or not hasattr(flag_gems, "foreach_norm"),
    reason="requires TorchMUSA with native fallback handles",
)


def test_foreach_registration_and_strided_fallback():
    device = flag_gems.device
    values = [
        torch.arange(n, device=device, dtype=torch.float32) for n in (0, 17, 2051)
    ]
    storage = torch.ones(13, device=device)
    with flag_gems.use_gems(include=["foreach_add_scalar_", "foreach_sqrt", "zero_"]):
        torch._foreach_add_(values, 2.0)
        roots = torch._foreach_sqrt(values)
        torch._foreach_add_([storage[::2]], 3.0)
        storage[1::2].zero_()
    for result, n in zip(roots, (0, 17, 2051)):
        torch.testing.assert_close(result.cpu(), (torch.arange(n).float() + 2).sqrt())
    torch.testing.assert_close(storage.cpu(), torch.tensor([4.0, 0.0] * 6 + [4.0]))
