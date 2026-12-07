# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Optional GraphCast S5000 routing. Native calls must be counted as native."""

import os
from contextlib import contextmanager
from functools import wraps

import torch

import flag_gems
from flag_gems.runtime.op_registrar import GeneralOpRegistrar

# Exact dual80-ln signatures, grouped by layout. Each tuple is (M, N, K).
# Source: ZYX223/FlagGems f00f25c4, shared/.../native_matrix_routing.py.
_MM_NN = {
    (6048, 512, 83),
    (6048, 512, 512),
    (6048, 1024, 512),
    (8194, 512, 512),
    (8194, 1024, 512),
    (16384, 512, 83),
    (16384, 512, 512),
    (16384, 1024, 512),
    (40962, 512, 512),
    (40962, 1024, 512),
    (45881, 512, 512),
    (45881, 1536, 512),
    (100064, 512, 512),
    (100064, 1536, 512),
    (131072, 512, 512),
    (131072, 1536, 512),
    (327660, 512, 512),
    (327660, 1536, 512),
    (1038240, 184, 512),
    (1038240, 512, 512),
}
_MM_TN = {
    (83, 512, 6048),
    (83, 512, 16384),
    (512, 184, 40962),
    (512, 184, 1038240),
    (512, 512, 6048),
    (512, 512, 8194),
    (512, 512, 16384),
    (512, 512, 40962),
    (512, 512, 45881),
    (512, 512, 100064),
    (512, 512, 131072),
    (512, 512, 327660),
    (512, 512, 1038240),
    (512, 1024, 6048),
    (512, 1024, 8194),
    (512, 1024, 16384),
    (512, 1024, 40962),
    (512, 1536, 45881),
    (512, 1536, 100064),
    (512, 1536, 131072),
    (512, 1536, 327660),
}
_ADDMM_NT = {
    (6048, 83, 512),
    (6048, 512, 512),
    (6048, 512, 1024),
    (8194, 512, 512),
    (8194, 512, 1024),
    (16384, 83, 512),
    (16384, 512, 512),
    (16384, 512, 1024),
    (40962, 512, 184),
    (40962, 512, 512),
    (40962, 512, 1024),
    (45881, 512, 512),
    (45881, 512, 1536),
    (100064, 512, 512),
    (100064, 512, 1536),
    (131072, 512, 512),
    (131072, 512, 1536),
    (327660, 512, 512),
    (327660, 512, 1536),
    (1038240, 512, 184),
    (1038240, 512, 512),
}


def _matches(a, b, bias=None):
    tensors = (a, b) if bias is None else (a, b, bias)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        return False
    if any(
        t.device != a.device
        or t.dtype != torch.float32
        or t.layout != torch.strided
        or t.is_neg()
        or t.is_conj()
        or t._is_zerotensor()
        for t in tensors
    ):
        return False
    m, k = a.shape
    n = b.shape[1]
    shape = (m, n, k)
    if bias is not None:
        return (
            shape in _ADDMM_NT
            and bias.shape == (n,)
            and bias.stride() == (1,)
            and a.stride() == (k, 1)
            and b.stride() == (1, k)
        )
    return b.stride() == (n, 1) and (
        (shape in _MM_NN and a.stride() == (k, 1))
        or (shape in _MM_TN and a.stride() == (1, m))
    )


def _native(op, a, b, *args):
    # The default overload owns autograd. Its device implementation uses
    # the untouched vendor out overload with a fresh destination.
    out = torch.empty((a.shape[0], b.shape[1]), dtype=a.dtype, device=a.device)
    return op(*args, out=out)


class _Hybrid(GeneralOpRegistrar):
    def register_impl(self, key, fn, extra_dispatch_keys=()):
        if key == "mm":

            @wraps(fn)
            def route(a, b):
                if _matches(a, b):
                    return _native(torch.ops.aten.mm.out, a, b, a, b)
                return fn(a, b)

        elif key == "addmm":

            @wraps(fn)
            def route(bias, a, b, *, beta=1, alpha=1):
                if (
                    type(alpha) in (float, int)
                    and type(beta) in (float, int)
                    and alpha == beta == 1
                    and _matches(a, b, bias)
                ):
                    return _native(torch.ops.aten.addmm.out, a, b, bias, a, b)
                return fn(bias, a, b, beta=beta, alpha=alpha)

        else:
            route = fn
        super().register_impl(key, route, extra_dispatch_keys)


@contextmanager
def use_s5000(include=("mm", "addmm")):
    """Use in place of use_gems for the scoped single-device training recipe."""
    if (
        flag_gems.vendor_name != "mthreads"
        or torch.musa.device_count() != 1
        or "S5000" not in torch.musa.get_device_name(0)
    ):
        raise RuntimeError("Requires S5000")
    if (
        os.environ.get("FLAGGEMS_EXPERIMENTAL_TILED_GEMM") != "1"
        or not torch.backends.musa.matmul.allow_tf32
    ):
        raise RuntimeError("Enable the experimental tiled kernels and MUSA TF32")
    if not include:
        raise ValueError("Pass the training allowlist, including mm and addmm")
    scope = flag_gems.use_gems(
        include=list(include) if isinstance(include, tuple) else include
    )
    scope.registrar = _Hybrid
    with scope:
        active = set(flag_gems.current_work_registrar.get_all_keys())
        if not {"mm", "addmm"} <= active:
            raise RuntimeError("Both matrix defaults must be registered")
        for op in ("mm", "addmm"):
            rows = torch._C._dispatch_dump(f"aten::{op}.out").splitlines()
            native = [line for line in rows if line.startswith("PrivateUse1: ")]
            if (
                len(native) != 1
                or "torch_musa_codegen/ATen/RegisterMUSA.cpp:" not in native[0]
            ):
                raise RuntimeError(f"Keep {op}.out on TorchMUSA")
        yield
