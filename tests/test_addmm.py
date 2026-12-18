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

import importlib

import pytest
import torch
from packaging import version

import flag_gems

from . import accuracy_utils as utils
from .conftest import QUICK_MODE

if QUICK_MODE:
    MNK_SHAPES = [
        (1, 1, 32),
    ]
    VECTOR_BIAS_MNK_SHAPES = [(64, 256, 184)]
    FLOAT_DTYPES = [torch.float32]
else:
    MNK_SHAPES = [
        (1, 1, 32),
        (15, 160, 1024),
        (495, 5333, 71),
    ]
    VECTOR_BIAS_MNK_SHAPES = [
        (64, 256, 184),
        (128, 512, 512),
        (256, 256, 1024),
        (512, 1024, 1024),
        (1024, 512, 1536),
    ]
    FLOAT_DTYPES = utils.FLOAT_DTYPES


_ADDMM_LAYOUT_BIAS_VENDORS = (
    "ascend",
    "nvidia",
    "hygon",
    "thead",
    "mthreads",
    "metax",
)
_ADDMM_BETA_ZERO_VENDORS = ("nvidia", "hygon", "thead", "metax")

# Extend this set as vendor implementations gain equivalent layout and bias support.
_addmm_layout_bias_only = pytest.mark.skipif(
    flag_gems.vendor_name not in _ADDMM_LAYOUT_BIAS_VENDORS,
    reason="Issue #5385: AddMM layout and bias coverage is pending on this backend",
)

_addmm_beta_zero_only = pytest.mark.skipif(
    flag_gems.vendor_name not in _ADDMM_BETA_ZERO_VENDORS,
    reason="Issue #5755: this backend does not yet preserve the AddMM beta-zero contract",
)


@pytest.mark.addmm
@pytest.mark.parametrize("M, N, K", MNK_SHAPES)
@pytest.mark.parametrize("scalar", utils.SCALARS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("b_column_major", [True, False])
def test_addmm(monkeypatch, M, N, K, scalar, dtype, b_column_major):
    if flag_gems.vendor_name == "tsingmicro" and dtype == torch.float32:
        pytest.skip("Issue #3794: not working")

    mat1 = torch.randn((M, K), dtype=dtype, device=flag_gems.device)
    if b_column_major:
        mat2 = torch.randn((N, K), dtype=dtype, device=flag_gems.device).t()
    else:
        mat2 = torch.randn((K, N), dtype=dtype, device=flag_gems.device)
    bias1 = torch.randn((N,), dtype=dtype, device=flag_gems.device)
    ref_mat1 = utils.to_reference(mat1, True)
    ref_mat2 = utils.to_reference(mat2, True)
    ref_bias1 = utils.to_reference(bias1, True)

    alpha = beta = scalar

    ref_out1 = torch.addmm(ref_bias1, ref_mat1, ref_mat2, alpha=alpha, beta=beta)
    res_out1 = flag_gems.addmm(bias1, mat1, mat2, alpha=alpha, beta=beta)

    utils.gems_assert_close(res_out1, ref_out1, dtype, reduce_dim=K)

    bias2 = torch.randn((M, N), dtype=dtype, device=flag_gems.device)
    ref_bias2 = utils.to_reference(bias2, True)

    ref_out2 = torch.addmm(ref_bias2, ref_mat1, ref_mat2, alpha=alpha, beta=beta)
    res_out2 = flag_gems.addmm(bias2, mat1, mat2, alpha=alpha, beta=beta)

    utils.gems_assert_close(res_out2, ref_out2, dtype, reduce_dim=K)


@pytest.mark.addmm
@_addmm_beta_zero_only
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_addmm_beta_zero_ignores_bias(dtype):
    M, N, K = 17, 19, 23
    mat1 = torch.randn((M, K), dtype=dtype, device=flag_gems.device)
    mat2 = torch.randn((K, N), dtype=dtype, device=flag_gems.device)
    bias = torch.full((N,), float("nan"), dtype=dtype, device=flag_gems.device)

    ref_out = torch.addmm(
        utils.to_reference(bias, True),
        utils.to_reference(mat1, True),
        utils.to_reference(mat2, True),
        beta=0,
    )
    result = flag_gems.addmm(bias, mat1, mat2, beta=0)

    assert torch.isfinite(result).all()
    utils.gems_assert_close(result, ref_out, dtype, reduce_dim=K)


@pytest.mark.addmm
@pytest.mark.skipif(flag_gems.vendor_name != "metax", reason="MetaX TF32 kernels")
def test_addmm_metax_rounding(monkeypatch):
    backend = importlib.import_module(flag_gems.addmm.__module__)
    monkeypatch.setattr(backend, "float32_dot_precision", lambda *_: "tf32")
    # The low bits just below and above a TF32 midpoint must round differently.
    a = torch.tensor(
        [1.0004, 1.0006], device=flag_gems.device, dtype=torch.float32
    ).repeat(64, 64)
    b = torch.eye(128, device=flag_gems.device, dtype=a.dtype).t()
    bias = torch.zeros(128, device=flag_gems.device, dtype=a.dtype)
    expected = a.half().float()
    torch.testing.assert_close(flag_gems.addmm(bias, a, b), expected, atol=0, rtol=0)

    # A transposed weight slice must round the same way as a contiguous input.
    weight = torch.cat((torch.zeros_like(a), a), dim=1)[:, 128:].t()
    result = flag_gems.addmm(bias[:64], b, weight)
    torch.testing.assert_close(result, expected.t(), atol=0, rtol=0)


@pytest.mark.addmm
@pytest.mark.skipif(flag_gems.vendor_name != "thead", reason="T-Head TF32 pipeline")
@pytest.mark.parametrize("m, use_stage2", [(1920, False), (2048, True)])
def test_addmm_tf32_pipeline(monkeypatch, m, use_stage2):
    backend = importlib.import_module(flag_gems.addmm.__module__)
    common = importlib.import_module("flag_gems.ops.addmm")
    monkeypatch.setattr(common, "float32_dot_precision", lambda *_: "tf32")

    # FP16 values are exactly representable in TF32 even with an IEEE reference.
    a = torch.randn((m, 128), device=flag_gems.device, dtype=torch.float16).float()
    b = (
        torch.randn((512, 128), device=flag_gems.device, dtype=torch.float16)
        .float()
        .t()
    )
    bias = torch.randn(512, device=flag_gems.device, dtype=torch.float32)
    expected = torch.addmm(bias, a, b)
    kernel = backend._select_kernel(a, b, expected, "tf32")
    assert (kernel is backend._pipeline_stage2_kernel) == use_stage2
    assert backend._select_kernel(a, b, expected, "ieee") is backend.addmm_kernel
    assert (
        backend._select_kernel(a, b.contiguous(), expected, "tf32")
        is backend.addmm_kernel
    )
    result = flag_gems.addmm(bias, a, b)
    utils.gems_assert_close(result, expected, torch.float32, reduce_dim=128)


@pytest.mark.addmm
@_addmm_layout_bias_only
@pytest.mark.parametrize("M, N, K", VECTOR_BIAS_MNK_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("b_column_major", [True, False])
def test_addmm_vector_bias_shapes(M, N, K, dtype, b_column_major):
    mat1 = torch.randn((M, K), dtype=dtype, device=flag_gems.device)
    if b_column_major:
        mat2 = torch.randn((N, K), dtype=dtype, device=flag_gems.device).t()
    else:
        mat2 = torch.randn((K, N), dtype=dtype, device=flag_gems.device)
    bias = torch.randn((N,), dtype=dtype, device=flag_gems.device)

    ref_out = torch.addmm(
        utils.to_reference(bias, True),
        utils.to_reference(mat1, True),
        utils.to_reference(mat2, True),
    )
    result = flag_gems.addmm(bias, mat1, mat2)

    utils.gems_assert_close(result, ref_out, dtype, reduce_dim=K)


@pytest.mark.addmm
@_addmm_layout_bias_only
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("b_column_major", [True, False])
def test_addmm_scalar_bias(dtype, b_column_major):
    M, N, K = 17, 29, 31
    mat1 = torch.randn((M, K), dtype=dtype, device=flag_gems.device)
    if b_column_major:
        mat2 = torch.randn((N, K), dtype=dtype, device=flag_gems.device).t()
    else:
        mat2 = torch.randn((K, N), dtype=dtype, device=flag_gems.device)
    bias = torch.randn((1, 1), dtype=dtype, device=flag_gems.device)

    ref_out = torch.addmm(
        utils.to_reference(bias, True),
        utils.to_reference(mat1, True),
        utils.to_reference(mat2, True),
    )
    result = flag_gems.addmm(bias, mat1, mat2)

    utils.gems_assert_close(result, ref_out, dtype, reduce_dim=K)


@pytest.mark.addmm
@_addmm_layout_bias_only
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("b_column_major", [True, False])
def test_addmm_padded_vector_bias(dtype, b_column_major):
    M, N, K, padding = 64, 128, 64, 7
    mat1 = torch.randn((M, K), dtype=dtype, device=flag_gems.device)
    if b_column_major:
        storage = torch.randn((N, K + padding), dtype=dtype, device=flag_gems.device)
        mat2 = storage[:, :K].t()
    else:
        storage = torch.randn((K, N + padding), dtype=dtype, device=flag_gems.device)
        mat2 = storage[:, :N]
    bias = torch.randn((N,), dtype=dtype, device=flag_gems.device)

    ref_out = torch.addmm(
        utils.to_reference(bias, True),
        utils.to_reference(mat1, True),
        utils.to_reference(mat2, True),
    )
    result = flag_gems.addmm(bias, mat1, mat2)

    utils.gems_assert_close(result, ref_out, dtype, reduce_dim=K)


@pytest.mark.addmm_out
@pytest.mark.parametrize("M, N, K", MNK_SHAPES)
@pytest.mark.parametrize("scalar", utils.SCALARS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_addmm_out(M, N, K, scalar, dtype):
    if flag_gems.vendor_name == "tsingmicro" and dtype == torch.float32:
        pytest.skip("Issue #3794: not working")

    mat1 = torch.randn((M, K), dtype=dtype, device=flag_gems.device)
    mat2 = torch.randn((K, N), dtype=dtype, device=flag_gems.device)
    bias1 = torch.randn((N,), dtype=dtype, device=flag_gems.device)
    out = torch.empty((M, N), dtype=dtype, device=flag_gems.device)
    ref_mat1 = utils.to_reference(mat1, True)
    ref_mat2 = utils.to_reference(mat2, True)
    ref_bias1 = utils.to_reference(bias1, True)
    ref_out = utils.to_reference(out, True)

    alpha = beta = scalar

    torch.addmm(ref_bias1, ref_mat1, ref_mat2, alpha=alpha, beta=beta, out=ref_out)
    flag_gems.addmm_out(bias1, mat1, mat2, alpha=alpha, beta=beta, out=out)

    utils.gems_assert_close(out, ref_out, dtype, reduce_dim=K)

    bias2 = torch.randn((M, N), dtype=dtype, device=flag_gems.device)
    ref_bias2 = utils.to_reference(bias2, True)

    torch.addmm(ref_bias2, ref_mat1, ref_mat2, alpha=alpha, beta=beta, out=ref_out)
    flag_gems.addmm_out(bias2, mat1, mat2, alpha=alpha, beta=beta, out=out)

    utils.gems_assert_close(out, ref_out, dtype, reduce_dim=K)


@pytest.mark.addmm_out
@_addmm_beta_zero_only
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_addmm_out_beta_zero_ignores_bias(dtype):
    M, N, K = 17, 19, 23
    mat1 = torch.randn((M, K), dtype=dtype, device=flag_gems.device)
    mat2 = torch.randn((K, N), dtype=dtype, device=flag_gems.device)
    bias = torch.full((N,), float("nan"), dtype=dtype, device=flag_gems.device)
    out = torch.empty((M, N), dtype=dtype, device=flag_gems.device)

    ref_out = torch.addmm(
        utils.to_reference(bias, True),
        utils.to_reference(mat1, True),
        utils.to_reference(mat2, True),
        beta=0,
    )
    flag_gems.addmm_out(bias, mat1, mat2, beta=0, out=out)

    assert torch.isfinite(out).all()
    utils.gems_assert_close(out, ref_out, dtype, reduce_dim=K)


@pytest.mark.addmm_out
@_addmm_layout_bias_only
@pytest.mark.parametrize("M, N, K", VECTOR_BIAS_MNK_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("b_column_major", [True, False])
def test_addmm_out_vector_bias_shapes(M, N, K, dtype, b_column_major):
    mat1 = torch.randn((M, K), dtype=dtype, device=flag_gems.device)
    if b_column_major:
        mat2 = torch.randn((N, K), dtype=dtype, device=flag_gems.device).t()
    else:
        mat2 = torch.randn((K, N), dtype=dtype, device=flag_gems.device)
    bias = torch.randn((N,), dtype=dtype, device=flag_gems.device)
    out = torch.empty((M, N), dtype=dtype, device=flag_gems.device)

    ref_out = torch.addmm(
        utils.to_reference(bias, True),
        utils.to_reference(mat1, True),
        utils.to_reference(mat2, True),
    )
    flag_gems.addmm_out(bias, mat1, mat2, out=out)

    utils.gems_assert_close(out, ref_out, dtype, reduce_dim=K)


@pytest.mark.addmm_out
@_addmm_layout_bias_only
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("b_column_major", [True, False])
def test_addmm_out_noncontiguous(dtype, b_column_major):
    M, N, K = 15, 17, 32
    mat1 = torch.randn((M, K), dtype=dtype, device=flag_gems.device)
    if b_column_major:
        mat2 = torch.randn((N, K), dtype=dtype, device=flag_gems.device).t()
    else:
        mat2 = torch.randn((K, N), dtype=dtype, device=flag_gems.device)
    bias = torch.randn((N,), dtype=dtype, device=flag_gems.device)
    out = torch.empty((N, M), dtype=dtype, device=flag_gems.device).t()

    ref_mat1 = utils.to_reference(mat1, True)
    ref_mat2 = utils.to_reference(mat2, True)
    ref_bias = utils.to_reference(bias, True)
    ref_out = utils.to_reference(out, True)

    torch.addmm(ref_bias, ref_mat1, ref_mat2, out=ref_out)
    flag_gems.addmm_out(bias, mat1, mat2, out=out)

    utils.gems_assert_close(out, ref_out, dtype, reduce_dim=K)


@pytest.mark.addmm
@_addmm_layout_bias_only
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("bias_shape", [(), (1, 128), (128, 1)])
def test_addmm_broadcast_bias(dtype, bias_shape):
    M, N, K = 128, 128, 128
    mat1 = torch.randn((M, K), dtype=dtype, device=flag_gems.device)
    mat2 = torch.randn((N, K), dtype=dtype, device=flag_gems.device).t()
    bias = torch.randn(bias_shape, dtype=dtype, device=flag_gems.device)

    ref_mat1 = utils.to_reference(mat1, True)
    ref_mat2 = utils.to_reference(mat2, True)
    ref_bias = utils.to_reference(bias, True)
    ref_out = torch.addmm(ref_bias, ref_mat1, ref_mat2)
    out = flag_gems.addmm(bias, mat1, mat2)

    utils.gems_assert_close(out, ref_out, dtype, reduce_dim=K)


@pytest.mark.addmm_dtype
@pytest.mark.parametrize("M, N, K", MNK_SHAPES)
@pytest.mark.skipif(
    version.parse(torch.__version__) < version.parse("2.8"),
    reason="The operator addmm.dtype was added starting from 2.8.0",
)
def test_addmm_dtype_fp32_accum(M, N, K):
    dtype = torch.float16
    mat1 = torch.randn((M, K), dtype=dtype, device=flag_gems.device)
    mat2 = torch.randn((K, N), dtype=dtype, device=flag_gems.device)
    bias = torch.randn((M, N), dtype=torch.float32, device=flag_gems.device)

    # CPU eager may not implement ``aten.addmm.dtype``; match fp32 accumulation explicitly.
    ref_out = torch.addmm(
        bias.detach().cpu().float(),
        mat1.detach().cpu().float(),
        mat2.detach().cpu().float(),
        beta=1.0,
        alpha=1.0,
    )

    res_out = flag_gems.addmm_dtype(
        bias, mat1, mat2, torch.float32, beta=1.0, alpha=1.0
    )

    if utils.TO_CPU:
        res_out = res_out.to("cpu")
    else:
        ref_out = ref_out.to(flag_gems.device)
    utils.gems_assert_close(res_out, ref_out, torch.float32, reduce_dim=K)


@pytest.mark.addmm_dtype
@_addmm_beta_zero_only
@pytest.mark.skipif(
    version.parse(torch.__version__) < version.parse("2.8"),
    reason="The operator addmm.dtype was added starting from 2.8.0",
)
def test_addmm_dtype_beta_zero_ignores_bias():
    M, N, K = 17, 19, 23
    mat1 = torch.randn((M, K), dtype=torch.float16, device=flag_gems.device)
    mat2 = torch.randn((K, N), dtype=torch.float16, device=flag_gems.device)
    bias = torch.full((N,), float("nan"), dtype=torch.float16, device=flag_gems.device)
    ref_out = mat1.detach().cpu().float() @ mat2.detach().cpu().float()

    result = flag_gems.addmm_dtype(bias, mat1, mat2, torch.float32, beta=0.0, alpha=1.0)

    if utils.TO_CPU:
        result = result.to("cpu")
    else:
        ref_out = ref_out.to(flag_gems.device)
    assert torch.isfinite(result).all()
    utils.gems_assert_close(result, ref_out, torch.float32, reduce_dim=K)


@pytest.mark.addmm_dtype_out
@pytest.mark.parametrize("M, N, K", MNK_SHAPES)
@pytest.mark.skipif(
    version.parse(torch.__version__) < version.parse("2.8"),
    reason="The operator addmm.dtype_out was added starting from 2.8.0",
)
def test_addmm_dtype_out_fp32_accum(M, N, K):
    dtype = torch.float16
    mat1 = torch.randn((M, K), dtype=dtype, device=flag_gems.device)
    mat2 = torch.randn((K, N), dtype=dtype, device=flag_gems.device)
    bias = torch.randn((M, N), dtype=torch.float32, device=flag_gems.device)
    out = torch.empty((M, N), dtype=torch.float32, device=flag_gems.device)

    ref_out = torch.addmm(
        bias.detach().cpu().float(),
        mat1.detach().cpu().float(),
        mat2.detach().cpu().float(),
        beta=1.0,
        alpha=1.0,
    )

    flag_gems.addmm_dtype_out(
        bias, mat1, mat2, torch.float32, beta=1.0, alpha=1.0, out=out
    )

    if utils.TO_CPU:
        out = out.to("cpu")
    else:
        ref_out = ref_out.to(flag_gems.device)
    utils.gems_assert_close(out, ref_out, torch.float32, reduce_dim=K)


@pytest.mark.addmm_dtype_out
@_addmm_beta_zero_only
@pytest.mark.skipif(
    version.parse(torch.__version__) < version.parse("2.8"),
    reason="The operator addmm.dtype_out was added starting from 2.8.0",
)
def test_addmm_dtype_out_beta_zero_ignores_bias():
    M, N, K = 17, 19, 23
    mat1 = torch.randn((M, K), dtype=torch.float16, device=flag_gems.device)
    mat2 = torch.randn((K, N), dtype=torch.float16, device=flag_gems.device)
    bias = torch.full((N,), float("nan"), dtype=torch.float16, device=flag_gems.device)
    out = torch.empty((M, N), dtype=torch.float32, device=flag_gems.device)
    ref_out = mat1.detach().cpu().float() @ mat2.detach().cpu().float()

    flag_gems.addmm_dtype_out(
        bias,
        mat1,
        mat2,
        torch.float32,
        beta=0.0,
        alpha=1.0,
        out=out,
    )

    if utils.TO_CPU:
        out = out.to("cpu")
    else:
        ref_out = ref_out.to(flag_gems.device)
    assert torch.isfinite(out).all()
    utils.gems_assert_close(out, ref_out, torch.float32, reduce_dim=K)


@pytest.mark.addmm
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend HF32 schedules")
@pytest.mark.parametrize("k", [4, 512])
def test_ascend_addmm_grouped(monkeypatch, k):
    from flag_gems.runtime.backend._ascend.ops.addmm import addmm_grouped

    monkeypatch.setattr(torch.npu.matmul, "allow_hf32", True)
    # Binary inputs keep the reference exact for both short K and HF32 Cube tiles.
    x = torch.randint(-2, 3, (4096, k), device=flag_gems.device).float() / 16
    w = torch.randint(-2, 3, (512, k), device=flag_gems.device).float().t() / 16
    bias = torch.ones(512, device=flag_gems.device) / 16
    ref = torch.addmm(bias, x, w)
    for op in (flag_gems.addmm, addmm_grouped):
        torch.testing.assert_close(op(bias, x, w), ref, atol=0, rtol=0)
    torch.testing.assert_close(
        flag_gems.addmm_silu(bias, x, w),
        torch.nn.functional.silu(ref),
        atol=1e-6,
        rtol=1e-5,
    )


@pytest.mark.addmm
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon fast FP32")
@pytest.mark.parametrize("m,k,n", [(17, 7, 64), (128, 512, 256), (8193, 1024, 256)])
def test_addmm_hygon_fused(monkeypatch, m, k, n):
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", True)
    # Exact binary inputs also exercise a partial output tile without a dtype tolerance.
    a = torch.randint(-2, 3, (m, k), device=flag_gems.device).float() / 16
    b = torch.randint(-2, 3, (n, k), device=flag_gems.device).float().t() / 16
    bias = torch.randn(n, device=flag_gems.device).round() / 16
    ref = torch.addmm(bias, a, b)
    with flag_gems.use_gems(include=["addmm"]):
        actual = torch.addmm(bias, a, b)
    torch.testing.assert_close(actual, ref, rtol=0, atol=0)
    fused = flag_gems.addmm_silu(bias, a, b)
    torch.testing.assert_close(
        fused, torch.nn.functional.silu(ref), rtol=1e-5, atol=1e-6
    )


@pytest.mark.addmm
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon fast FP32")
def test_addmm_hygon_sliced_weight(monkeypatch):
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", True)
    # The middle slice has both a storage offset and a gap between columns.
    a = torch.randn((8193, 512), device=flag_gems.device)
    w = torch.randn((512, 1536), device=flag_gems.device)
    b = w[:, 512:1024].t()
    bias = torch.randn(512, device=flag_gems.device)
    for op in (flag_gems.addmm, flag_gems.addmm_silu):
        expected = op(bias, a, b.t().contiguous().t())
        torch.testing.assert_close(op(bias, a, b), expected, rtol=0, atol=0)


@pytest.mark.addmm
@pytest.mark.skipif(flag_gems.vendor_name != "mthreads", reason="MUSA descriptors")
def test_mthreads_addmm_grad_modes():
    backend = importlib.import_module(flag_gems.addmm.__module__)
    if not hasattr(backend, "explain_mthreads_addmm_route"):
        pytest.skip("requires the MUSA descriptor backend")
    bias = torch.randn(512, device=flag_gems.device)
    x = torch.randn(16384, 4, device=flag_gems.device)
    w = torch.randn(512, 4, device=flag_gems.device).t()
    with torch.no_grad():
        expected = flag_gems.addmm(bias, x, w)
    with torch.inference_mode():
        actual = flag_gems.addmm(bias, x, w)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.addmm
@pytest.mark.skipif(flag_gems.vendor_name != "mthreads", reason="MUSA descriptors")
@pytest.mark.parametrize("op", ["cat", "silu"])
def test_mthreads_rne_side_output(op):
    package = flag_gems.addmm.__module__.rsplit(".", 1)[0]
    if not hasattr(
        importlib.import_module(flag_gems.addmm.__module__),
        "explain_mthreads_addmm_route",
    ):
        pytest.skip("requires the MUSA descriptor backend")
    common = importlib.import_module(f"{package}.gemm_common")
    module = importlib.import_module(f"{package}.{op}")
    x = torch.randn((1, 17, 512), device=flag_gems.device)
    if op == "cat":
        args = ([x, x, x], -1)
        raw, rounded = module._cat_impl(*args, with_rne=True)
    else:
        args = (x,)
        raw, rounded = module._silu_impl(*args, with_rne=True)
    torch.testing.assert_close(raw, getattr(flag_gems, op)(*args), atol=0, rtol=0)
    torch.testing.assert_close(rounded, common.round_one(raw), atol=0, rtol=0)


@pytest.mark.addmm
@pytest.mark.skipif(flag_gems.vendor_name != "mthreads", reason="MUSA descriptors")
@pytest.mark.parametrize("k", [512, 1024])
@torch.no_grad()
def test_mthreads_tf32_addmm_strided_rhs(monkeypatch, k):
    backend = importlib.import_module(flag_gems.addmm.__module__)
    if not hasattr(backend, "explain_mthreads_addmm_route"):
        pytest.skip("requires MUSA descriptors")
    monkeypatch.setattr(torch.backends.mudnn, "allow_tf32", True)
    monkeypatch.setattr(torch.backends.musa.matmul, "allow_tf32", True)
    # Strided slices share storage. A half conversion would overflow on the first row.
    x = torch.ones((4097, k), device=flag_gems.device)
    x[0] *= 131072
    weight = torch.ones((512, k * 2), device=x.device)
    bias = torch.arange(512, device=x.device, dtype=x.dtype)
    weight[:, k:] *= 2
    for offset, value in ((0, 1), (k, 2), (0, 3)):
        if value == 3:
            weight[:, :k].fill_(3)
        rhs = weight[:, offset : offset + k].T
        assert (
            backend.explain_mthreads_addmm_route(bias, x, rhs, None, x.dtype)
            == "tf32_sqmma"
        )
        actual = flag_gems.addmm(bias, x, rhs)
        torch.testing.assert_close(
            actual, x[:, :1] * (value * k) + bias, rtol=0, atol=0
        )


@pytest.mark.addmm
@pytest.mark.skipif(flag_gems.vendor_name != "mthreads", reason="MUSA TF32 cache")
def test_mthreads_tf32_rhs_cache():
    backend = importlib.import_module(flag_gems.addmm.__module__)
    if not hasattr(backend, "_TF32_RHS_CACHE"):
        pytest.skip("requires MUSA descriptors")
    weight = torch.ones(32, 64, device=flag_gems.device)
    cache = backend._TF32_RHS_CACHE
    with torch.inference_mode():
        first = cache.get(weight[:, :32])
        assert cache.get(weight[:, :32]) is first
        assert cache.get(weight[:, 32:]) is not first
        weight.add_(1)
        refreshed = cache.get(weight[:, :32])
        assert refreshed is not first
        torch.testing.assert_close(refreshed, weight[:, :32], atol=0, rtol=0)
    assert cache.get(weight[:, :32]) is not refreshed
