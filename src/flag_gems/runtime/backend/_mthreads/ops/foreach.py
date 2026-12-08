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

"""Batched FP32 optimizer kernels for the S5000. Other layouts use TorchMUSA."""

import math
import struct

import torch
import triton
import triton.language as tl

from flag_gems.utils import libentry


@libentry()
@triton.jit
def foreach_fp32_kernel(
    META, N, DEPTH: tl.constexpr, OP: tl.constexpr, BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    lo = tl.full((), 0, tl.int32)
    hi = N
    # Find the tensor that owns this block in the strictly ordered prefix sums.
    for _ in tl.static_range(DEPTH):
        mid = (lo + hi) // 2
        end = tl.load(META + tl.minimum(mid, N - 1) * 7 + 5)
        right = pid >= end
        active = lo < hi
        hi = tl.where(active & ~right, mid, hi)
        lo = tl.where(active & right, mid + 1, lo)
    row = lo
    meta = META + row * 7
    first = tl.load(meta - 7 + 5, mask=row > 0, other=0)
    pos = (pid - first) * BLOCK + tl.arange(0, BLOCK)
    valid = pos < tl.load(meta + 4)
    x = tl.load(tl.load(meta).to(tl.pointer_type(tl.float32)) + pos, valid, 0.0)
    scalar = tl.load(meta + 6).to(tl.int32).to(tl.float32, bitcast=True)
    if OP == "add":
        result = x + scalar
    elif OP == "mul":
        result = x * scalar
    elif OP == "div":
        result = tl.div_rn(x, scalar)
    elif OP == "sqrt":
        result = tl.sqrt(x)
    else:
        y = tl.load(tl.load(meta + 1).to(tl.pointer_type(tl.float32)) + pos, valid, 0.0)
        if OP == "lerp":
            diff = y - x
            result = tl.where(
                tl.abs(scalar) < 0.5,
                tl.fma(scalar, diff, x),
                tl.fma(-(1.0 - scalar), diff, y),
            )
        else:
            z = tl.load(
                tl.load(meta + 2).to(tl.pointer_type(tl.float32)) + pos, valid, 0.0
            )
            if OP == "addcmul":
                result = x + scalar * y * z
            elif OP == "addcdiv":
                result = x + tl.div_rn(scalar * y, z)
    dst = tl.load(meta + 3).to(tl.pointer_type(tl.float32))
    tl.store(dst + pos, result, valid)


_KEY = torch._C.DispatchKey.PrivateUse1
_KEYS = torch._C.DispatchKeySet(_KEY)
_BLOCK = 1024


def _original(name, *args, **kwargs):
    return _VENDOR[name].call_boxed(_KEYS, *args, **kwargs)


def _supported(tensor, device):
    return (
        type(tensor) in (torch.Tensor, torch.nn.Parameter)
        and tensor.device == device
        and tensor.dtype == torch.float32
        and tensor.layout == torch.strided
        and tensor.is_contiguous()
        and not tensor.is_conj()
        and not tensor.is_neg()
        and not tensor._is_zerotensor()
    )


def _batch(op, tensors, others=(), scalar=1):
    if not tensors or any(len(group) != len(tensors) for group in others):
        return None
    device = tensors[0].device
    if device.type != "musa":
        return None
    if isinstance(scalar, (tuple, list)):
        scalars = scalar
        if len(scalars) != len(tensors):
            return None
    else:
        scalars = [scalar] * len(tensors)
    if any(
        type(v) not in (float, int) or not math.isfinite(v) or abs(v) > 3.402823466e38
        for v in scalars
    ):
        return None
    writable = set()
    reads = set()
    for i, x in enumerate(tensors):
        if not _supported(x, device):
            return None
        if op != "sqrt" and x.numel():
            ptr = x.untyped_storage().data_ptr()
            if ptr in writable:
                return None
            writable.add(ptr)
        for group in others:
            y = group[i]
            if not _supported(y, device) or x.shape != y.shape:
                return None
            if y.numel():
                reads.add(y.untyped_storage().data_ptr())
    if writable.intersection(reads):
        return None
    outputs = [torch.empty_like(x) for x in tensors] if op == "sqrt" else tensors
    blocks, rows = 0, []
    for i, x in enumerate(tensors):
        size = x.numel()
        if not size:
            continue
        blocks += triton.cdiv(size, _BLOCK)
        pointers = [g[i].data_ptr() for g in others] + [0] * (2 - len(others))
        bits = struct.unpack("i", struct.pack("f", scalars[i]))[0]
        rows.append(
            (x.data_ptr(), *pointers, outputs[i].data_ptr(), size, blocks, bits)
        )
    if rows:
        meta = torch.tensor(rows, dtype=torch.int64, device=device)
        with torch.musa.device(device):
            foreach_fp32_kernel[(blocks,)](
                meta, len(rows), len(rows).bit_length(), op, _BLOCK
            )
    return outputs


def foreach_add_scalar_(self, scalar):
    if _batch("add", self, scalar=scalar) is None:
        _original("_foreach_add_.Scalar", self, scalar)


def foreach_mul_scalar_(self, scalar):
    if _batch("mul", self, scalar=scalar) is None:
        _original("_foreach_mul_.Scalar", self, scalar)


def foreach_div_scalarlist_(self, scalars):
    if _batch("div", self, scalar=scalars) is None:
        _original("_foreach_div_.ScalarList", self, scalars)


def foreach_lerp_scalar_(self, tensors1, weight):
    if _batch("lerp", self, (tensors1,), weight) is None:
        _original("_foreach_lerp_.Scalar", self, tensors1, weight)


def foreach_addcmul_scalar_(self, tensor1, tensor2, value=1):
    if _batch("addcmul", self, (tensor1, tensor2), value) is None:
        _original("_foreach_addcmul_.Scalar", self, tensor1, tensor2, value)


def foreach_addcdiv_scalarlist_(self, tensor1, tensor2, scalars):
    if _batch("addcdiv", self, (tensor1, tensor2), scalars) is None:
        _original("_foreach_addcdiv_.ScalarList", self, tensor1, tensor2, scalars)


def foreach_sqrt(self):
    out = _batch("sqrt", self)
    return _original("_foreach_sqrt", self) if out is None else out


def foreach_norm(self, ord=2, *, dtype=None):
    if (
        not self
        or type(ord) not in (int, float)
        or ord != 2
        or dtype not in (None, torch.float32)
        or any(not _supported(x, self[0].device) or not x.numel() for x in self)
    ):
        return _original("_foreach_norm.Scalar", self, ord, dtype=dtype)
    from flag_gems.ops.vector_norm import vector_norm

    return [vector_norm(x, ord=2, dtype=dtype) for x in self]


FOREACH_CONFIG = (
    ("_foreach_add_.Scalar", foreach_add_scalar_),
    ("_foreach_mul_.Scalar", foreach_mul_scalar_),
    ("_foreach_div_.ScalarList", foreach_div_scalarlist_),
    ("_foreach_lerp_.Scalar", foreach_lerp_scalar_),
    ("_foreach_addcmul_.Scalar", foreach_addcmul_scalar_),
    ("_foreach_addcdiv_.ScalarList", foreach_addcdiv_scalarlist_),
    ("_foreach_sqrt", foreach_sqrt),
    ("_foreach_norm.Scalar", foreach_norm),
)

# Capture before registering these overrides. A fallback keeps native validation and
# tensor-subclass, dtype, broadcast, overlap and noncontiguous semantics.
_VENDOR = {
    name: torch._C._dispatch_get_computed_kernel_for_dispatch_key("aten::" + name, _KEY)
    for name, _ in FOREACH_CONFIG
}
