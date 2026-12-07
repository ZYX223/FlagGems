# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
from flag_gems.utils.tiled_gemm import fast_fp32, is_ph1, tiled_mm


def mm(a, b):
    if fast_fp32(a, b):
        m, k = a.shape
        n = b.shape[1]
        if (
            131072 <= k <= 327680
            and 512 <= n <= 1536
            and 64 <= m <= 512
            and m % 64 == n % 64 == 0
            and 64 <= m * n // 4096 <= 192
            and a.stride() == (1, m)
            and b.stride() == (n, 1)
            and a.storage_offset() == b.storage_offset() == 0
            and is_ph1(a)
        ):
            return tiled_mm(a, b, tile=(64, 64, 64), splits=16, rounding="hardware")

    # Preserve the original descriptor gate on older MUSA installations.
    from . import _descriptor_mm

    if _descriptor_mm is not None:
        return _descriptor_mm(a, b)
    from flag_gems.ops.mm import mm as fallback

    return fallback(a, b)
