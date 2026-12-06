"""Explicit fast-FP32 policy shared only by MM and AddMM.

Storage, output and accumulation remain FP32. Backend compiler support is
validated separately; unsupported TF32 must fail rather than fall back to Torch.
"""

import torch
import triton
import triton.language as tl

from flag_gems.runtime import device

_HCU_RTZ_XF32 = tl.constexpr(False)  # isolated H100-RNE alignment diagnostic


def float32_dot_precision(dtype_a, dtype_b, device_type):
    if dtype_a != torch.float32 or dtype_b != torch.float32:
        return "ieee"
    if device_type == "npu":
        backend = getattr(getattr(torch, "npu", None), "matmul", None)
        flag = "allow_hf32"
        fast_mode = "hf32"
    elif device_type == "musa":
        musa = getattr(torch.backends, "musa", None)
        # Match the frozen trainer: older torch_musa exposes only mudnn,
        # while versions with a musa namespace require its matmul switch.
        backend = (
            getattr(musa, "matmul", None)
            if musa is not None
            else getattr(torch.backends, "mudnn", None)
        )
        flag = "allow_tf32"
        fast_mode = "tf32"
    elif device_type == "cuda":
        backend = torch.backends.cuda.matmul
        flag = "allow_tf32"
        fast_mode = "tf32"
    else:
        raise RuntimeError(f"No FP32 matrix precision policy for {device_type!r}")
    if backend is None:
        raise RuntimeError(f"Missing FP32 matrix precision backend for {device_type!r}")
    # Follow exactly the API selected by the frozen GraphCast trainer.
    # HIP and MUSA use legacy flags even when newer-looking names exist.
    # CUDA uses the new API only when both matmul and cuDNN-conv support it.
    if device_type == "cuda" and not getattr(torch.version, "hip", None):
        conv = getattr(torch.backends.cudnn, "conv", None)
        if hasattr(backend, "fp32_precision") and hasattr(conv, "fp32_precision"):
            mode = backend.fp32_precision
            if mode not in ("tf32", "ieee"):
                raise RuntimeError(f"Unsupported FP32 matrix precision: {mode!r}")
            return mode
    if not hasattr(backend, flag):
        raise RuntimeError(f"Missing FP32 matrix precision switch {device_type}.{flag}")
    return fast_mode if bool(getattr(backend, flag)) else "ieee"


@triton.jit
def round_tf32_rne(value):
    """Round FP32 to TF32, ties to even; retain infinities and NaN payloads."""
    bits = value.to(tl.uint32, bitcast=True)
    special = (bits & 0x7F800000) == 0x7F800000
    rounded = (bits + 0xFFF + ((bits >> 13) & 1)) & 0xFFFFE000
    return tl.where(special, value, rounded.to(tl.float32, bitcast=True))


@triton.jit
def round_tf32_rtz(value):
    """Truncate finite FP32 toward zero to TF32; retain non-finite payloads."""
    bits = value.to(tl.uint32, bitcast=True)
    special = (bits & 0x7F800000) == 0x7F800000
    truncated = bits & 0xFFFFE000
    return tl.where(special, value, truncated.to(tl.float32, bitcast=True))


@triton.jit
def matmul_dot(
    a,
    b,
    acc=None,
    input_precision: tl.constexpr = "ieee",
    out_dtype: tl.constexpr = tl.float32,
):
    # Nested static branches also work with vendor Triton versions whose
    # frontend cannot combine dtype-comparison booleans with Python ``and``.
    if a.dtype == tl.float32:
        if b.dtype == tl.float32:
            if input_precision == "tf32":
                if _HCU_RTZ_XF32:
                    # Match HCU Native fast-FP32 operand precision using one
                    # real XF32 dot. Compiler RNE is idempotent on this grid.
                    a = round_tf32_rtz(a)
                    b = round_tf32_rtz(b)
                else:
                    # Preserve the existing policy on every other backend.
                    a = round_tf32_rne(a)
                    b = round_tf32_rne(b)
    # Older vendor frontends pass a JIT default None as constexpr[None], while
    # their dot semantic expects Python None; omitting acc preserves its default.
    if acc is None:
        return tl.dot(a, b, input_precision=input_precision, out_dtype=out_dtype)
    else:
        return tl.dot(
            a, b, acc=acc, input_precision=input_precision, out_dtype=out_dtype
        )
