# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import os
from contextlib import contextmanager

import torch


@contextmanager
def fast_precision(device):
    kind = torch.device(device).type
    attr = "allow_tf32"
    value = True
    if kind == "npu":
        backend = torch.npu.matmul
        attr = "allow_hf32"
    elif kind == "musa":
        backend = (
            torch.backends.musa.matmul
            if hasattr(torch.backends, "musa")
            else torch.backends.mudnn
        )
    elif kind == "cuda":
        backend = torch.backends.cuda.matmul
        if (
            not getattr(torch.version, "hip", None)
            and hasattr(backend, "fp32_precision")
            and hasattr(getattr(torch.backends.cudnn, "conv", None), "fp32_precision")
        ):
            attr = "fp32_precision"
            value = "tf32"
    else:
        yield
        return
    key = "FLAGGEMS_EXPERIMENTAL_TILED_GEMM"
    previous = os.environ.get(key)
    old = getattr(backend, attr)
    try:
        os.environ[key] = "1"
        setattr(backend, attr, value)
        yield
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous
        setattr(backend, attr, old)


def integer_fixture(low, high, shape, *, device, dtype):
    # Construct exact integer fixtures before transferring to vendor devices.
    return torch.randint(low, high, shape, device="cpu").to(device=device, dtype=dtype)


def check_integer_product(actual, expected):
    import flag_gems

    # MetaX fast dot can round even exact integer dot products. Keep the
    # absolute bound below 1/1000 of one integer and check relative L2 too.
    if flag_gems.vendor_name == "metax":
        torch.testing.assert_close(actual, expected, rtol=0, atol=2**-12)
        diff = (actual - expected).float().norm()
        assert diff <= 1e-6 * expected.float().norm()
    else:
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
