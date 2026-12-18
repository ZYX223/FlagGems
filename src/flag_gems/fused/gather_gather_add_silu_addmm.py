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


def gather_gather_add_silu_addmm(x, src, send, dst, recv, bias, mat2):
    """Gather source and destination rows before the residual projection."""
    from flag_gems import add_add_silu_addmm, index_select

    return add_add_silu_addmm(
        x, index_select(src, 0, send), index_select(dst, 0, recv), bias, mat2
    )
