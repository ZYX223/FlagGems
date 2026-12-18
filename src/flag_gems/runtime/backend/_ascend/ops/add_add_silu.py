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


def add_add_silu(addend, residual_a, residual_b):
    """Use ordinary division and a larger tile for contiguous FP32 inputs."""
    from flag_gems.fused.add_add_silu import _run

    block = 8192 if addend.numel() >= 65536 else 1024
    return _run(addend, residual_a, residual_b, block=block, fast_div=False)
