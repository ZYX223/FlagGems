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


def add_add_silu_addmm(addend, residual_a, residual_b, bias, mat2, *, beta=1, alpha=1):
    """Add the two residuals in order before SiLU and the projection."""
    from flag_gems import add, silu_addmm

    hidden = add(add(addend, residual_a), residual_b)
    return silu_addmm(hidden, bias, mat2, beta=beta, alpha=alpha)
