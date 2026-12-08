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

"""PH1 TF32 matrix kernels for dense row-major and transposed inputs."""

import torch
import triton
import triton.language as tl
from flag_gems.runtime import torch_device_fn
from triton.tools.tensor_descriptor import TensorDescriptor


@triton.jit
def _tf32_addmm(
    A, B, C, Bias, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr
):
    pid = tl.program_id(0)
    m = pid // tl.cdiv(N, BN) * BM
    n = pid % tl.cdiv(N, BN) * BN
    acc = tl.zeros((BM, BN), tl.float32)
    for k in range(0, K, BK):
        a = tl.load_tensor_descriptor(A, [m, k])
        b = tl.trans(tl.load_tensor_descriptor(B, [n, k]))
        acc = tl.dot(a, b, acc=acc, input_precision="tf32")
    j = n + tl.arange(0, BN)
    acc += tl.load(Bias + j, j < N, other=0.0)[None, :]
    i = m + tl.arange(0, BM)
    tl.store(C + i[:, None] * N + j[None, :], acc, (i[:, None] < M) & (j[None, :] < N))


@triton.jit
def _tf32_weight_parts(A, B, P, M, N, K, SPLITS: tl.constexpr):
    pid = tl.program_id(0)
    split = tl.program_id(1)
    m = pid // tl.cdiv(N, 128) * 128
    n = pid % tl.cdiv(N, 128) * 128
    span = tl.cdiv(K, 32 * SPLITS) * 32
    lo = tl.zeros((64, 128), tl.float32)
    hi = tl.zeros((64, 128), tl.float32)
    # A single 128-row transposed descriptor gives incorrect results on PH1
    # with FlagTree 0.6. Reuse B across two independent 64-row products.
    for k in range(split * span, tl.minimum((split + 1) * span, K), 32):
        x = tl.load_tensor_descriptor(A, [k, m])
        y = tl.load_tensor_descriptor(A, [k, m + 64])
        b = tl.load_tensor_descriptor(B, [k, n])
        lo = tl.dot(tl.trans(x), b, acc=lo, input_precision="tf32")
        hi = tl.dot(tl.trans(y), b, acc=hi, input_precision="tf32")
    tl.store_tensor_descriptor(P, [split * M + m, n], lo)
    tl.store_tensor_descriptor(P, [split * M + m + 64, n], hi)


@triton.jit
def _mm_split_k_reduce_kernel(
    P, C, OUTPUT_ELEMENTS: tl.constexpr, SPLITS: tl.constexpr, BLOCK: tl.constexpr
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < OUTPUT_ELEMENTS
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for split in tl.static_range(SPLITS):
        acc += tl.load(P + split * OUTPUT_ELEMENTS + offsets, mask=mask, other=0.0)
    tl.store(C + offsets, acc, mask=mask)


@triton.jit
def _tf32_nn(A, B, C, N, K):
    pid = tl.program_id(0)
    m = pid // tl.cdiv(N, 128) * 128
    n = pid % tl.cdiv(N, 128) * 128
    lo = tl.zeros((64, 128), tl.float32)
    hi = tl.zeros((64, 128), tl.float32)
    for k in range(0, K, 32):
        x = tl.load_tensor_descriptor(A, [m, k])
        y = tl.load_tensor_descriptor(A, [m + 64, k])
        b = tl.load_tensor_descriptor(B, [k, n])
        lo = tl.dot(x, b, acc=lo, input_precision="tf32")
        hi = tl.dot(y, b, acc=hi, input_precision="tf32")
    tl.store_tensor_descriptor(C, [m, n], lo)
    tl.store_tensor_descriptor(C, [m + 64, n], hi)


@triton.jit
def _pad_rows(X, Y, Rows, Width: tl.constexpr, Pitch: tl.constexpr):
    i = tl.program_id(0) * 8 + tl.arange(0, 8)
    j = tl.arange(0, Pitch)
    x = tl.load(
        X + i[:, None] * Width + j[None, :],
        (i[:, None] < Rows) & (j[None, :] < Width),
        other=0.0,
    )
    tl.store(Y + i[:, None] * Pitch + j[None, :], x, i[:, None] < Rows)


def descriptor_mm(a, b, bias=None):
    """Called only for validated PH1 TF32 signatures with dense inputs."""
    m, k = a.shape
    n = b.size(1)
    ta = a.stride(0) == 1
    tb = b.stride(0) == 1
    if (k if tb else n) % 4 or a.data_ptr() % 16 or b.data_ptr() % 16:
        return None
    desc = TensorDescriptor.from_tensor
    with torch_device_fn.device(a.device):
        x = a.T if ta else a
        if x.size(1) % 4:
            # Tensor descriptors require aligned row strides. The narrow
            # projection and its gradient share the same physical layout.
            if x.size(1) > 128:
                return None
            padded = torch.empty((len(x), 128), device=a.device, dtype=a.dtype)
            _pad_rows[(triton.cdiv(len(x), 8),)](x, padded, len(x), x.size(1), 128)
            x = padded
        rows = x.size(1) if ta else m
        out = torch.empty((rows, n), device=a.device, dtype=a.dtype)
        grid = triton.cdiv(rows, 128) * triton.cdiv(n, 128)
        if ta:
            if rows % 128 or n % 8 or tb or bias is not None:
                return None
            splits = 16
            parts = torch.empty((splits * rows, n), device=a.device, dtype=a.dtype)
            _tf32_weight_parts[(grid, splits)](
                desc(x, [32, 64]),
                desc(b, [32, 128]),
                desc(parts, [64, 128]),
                rows,
                n,
                k,
                splits,
                num_warps=4,
                num_stages=2,
            )
            _mm_split_k_reduce_kernel[(triton.cdiv(rows * n, 1024),)](
                parts, out, rows * n, splits, 1024
            )
            return out[:m]
        if not tb:
            _tf32_nn[(grid,)](
                desc(x, [64, 32]),
                desc(b, [32, 128]),
                desc(out, [64, 128]),
                n,
                k,
                num_warps=4,
                num_stages=1,
            )
        else:
            _tf32_addmm[(grid,)](
                desc(x, [128, 32]),
                desc(b.T, [128, 32]),
                out,
                bias,
                m,
                n,
                k,
                128,
                128,
                32,
                num_warps=4,
                num_stages=3,
                enable_backend_opt=True,
                llc_options="-mtgpu-alloc-shared-memory-from-zero=1",
            )
        return out
