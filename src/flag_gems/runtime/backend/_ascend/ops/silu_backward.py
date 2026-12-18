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

import logging

from flag_gems.ops.silu import silu_backward as _common_backward

from ._pointwise import equal_contiguous, run_pointwise

logger = logging.getLogger(__name__)


def silu_backward(grad_output, self):
    logger.debug("GEMS_ASCEND SILU_BACKWARD")
    # The bounded grid also handles tensors with more than 65535 tiles.
    if equal_contiguous(self, grad_output):
        return run_pointwise(self, grad_output, 2)
    return _common_backward(grad_output, self)
