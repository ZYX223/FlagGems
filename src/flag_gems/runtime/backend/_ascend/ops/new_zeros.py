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

from .zeros import fill_created


def new_zeros(self, size, *, dtype=None, layout=None, device=None, pin_memory=None):
    # new_empty performs allocation only and preserves the factory inheritance rules.
    out = self.new_empty(
        size, dtype=dtype, layout=layout, device=device, pin_memory=pin_memory
    )
    return fill_created(out)
