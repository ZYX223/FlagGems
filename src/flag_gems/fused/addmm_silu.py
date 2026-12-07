# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import torch


def _inference_only(*inputs):
    if torch.is_grad_enabled() and any(x.requires_grad for x in inputs):
        raise RuntimeError("addmm_silu is inference-only")


def _compose(bias, mat1, mat2, beta, alpha):
    # Resolve public functions after vendor registration.
    from flag_gems import addmm, silu

    return silu(addmm(bias, mat1, mat2, beta=beta, alpha=alpha))


def addmm_silu(bias, mat1, mat2, *, beta=1, alpha=1):
    """Compute SiLU(beta * bias + alpha * (mat1 @ mat2)) for inference."""
    _inference_only(bias, mat1, mat2)
    return _compose(bias, mat1, mat2, beta, alpha)
