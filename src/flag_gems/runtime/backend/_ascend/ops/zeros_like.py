# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Preserve allocation semantics and clear the entire fresh dense storage."""
import torch
from .zeros import fill_created


def zeros_like(x, *, dtype=None, layout=None, device=None, pin_memory=None,
               memory_format=None):
    kwargs = dict(dtype=dtype, layout=layout, device=device, pin_memory=pin_memory)
    if memory_format is not None:
        kwargs['memory_format'] = memory_format
    out = torch.empty_like(x, **kwargs)
    return fill_created(out, 'zeros_like')
