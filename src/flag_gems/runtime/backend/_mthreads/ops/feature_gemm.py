# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
from flag_gems.utils.tiled_gemm import fast_fp32, feature_bias, is_ph1, tiled_mm


def mm(a, b):
    if fast_fp32(a, b):
        if (
            b.shape[1] == 4
            and is_ph1(a)
            and not (a._is_zerotensor() or b._is_zerotensor())
        ):
            from .four_feature_matrix import four_feature_mm

            result = four_feature_mm(a, b)
            if result is not None:
                return result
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


def addmm(bias, mat1, mat2, *, beta=1, alpha=1):
    if feature_bias(bias, mat1, mat2, beta, alpha):
        if (
            mat1.shape[1] == 4
            and is_ph1(mat1)
            and not any(x._is_zerotensor() for x in (bias, mat1, mat2))
        ):
            from .four_feature_matrix import four_feature_addmm

            result = four_feature_addmm(bias, mat1, mat2, beta, alpha)
            if result is not None:
                return result
        m, k = mat1.shape
        n = mat2.shape[1]
        if (
            n == 512
            and k in (512, 1536)
            and 32 * n <= m <= 327660
            and mat1.stride() == (k, 1)
            and mat2.stride() == (1, k)
            and all(x.storage_offset() == 0 for x in (bias, mat1, mat2))
            and is_ph1(mat1)
        ):
            return tiled_mm(
                mat1,
                mat2.contiguous(),
                bias=bias,
                tile=(64, 64, 32),
                rounding="hardware",
                warps=8,
            )
    from . import _descriptor_addmm

    if _descriptor_addmm is not None:
        return _descriptor_addmm(bias, mat1, mat2, beta=beta, alpha=alpha)
    from flag_gems.ops.addmm import addmm as fallback

    return fallback(bias, mat1, mat2, beta=beta, alpha=alpha)
