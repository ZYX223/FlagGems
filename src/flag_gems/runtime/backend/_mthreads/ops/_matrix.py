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

"""Shared S5000 matrix precision and opt-in native routing."""

import os
import sys
import threading
import weakref
from contextlib import nullcontext

import torch
import triton
import triton.language as tl
from flag_gems.runtime import torch_device_fn

from ._tf32 import descriptor_mm

_ENABLED = os.environ.get("S5000_HYBRID_NATIVE_MATRIX") == "1"
_MATRIX90 = os.environ.get("S5000_MATRIX90") == "1"
_OBSERVE = os.environ.get("S5000_HYBRID_OBSERVE") == "1"
_NATIVE = threading.local()
_VERIFIED_REGISTRARS = {}

# Only measured (M, K, N) and exact layouts qualify. Keep the original
# signature IDs so archived profiler traces can be compared directly.
# fmt: off
_MM_NN = {
    (6048, 83, 512): "511c06fca70df486f5eaf6cd32b647602680912ba8a227248ad552ff1d144e9a",
    (6048, 512, 512): "f18067d0c442f9f7f7c4158c818c3044d17faaba64ad14f92357b1e2dc577a6e",
    (6048, 512, 1024): "5ebaecc5bc9e3b23f87c1ac1c1a8e42bac0e98953ea7783d4e18a5829fa6885a",
    (8194, 512, 512): "c6c1f73a256851f83cfa168a1cb7b5a8ed10beba637c8bc35886f45fc597ef31",
    (8194, 512, 1024): "2174c0f931a0039b8fc3a4a9ac0f4b786aca7299f0349610f3443e05aaa756a1",
    (16384, 83, 512): "e107ccc4c155cf275f1bb4059ed2f87614107fb40b434889a82b75907f282ed6",
    (16384, 512, 512): "88b8ab3c2dbfb22c83116ba59762b771587ae1134f5d76d8206673ea8cde60b9",
    (16384, 512, 1024): "8e90c3cda4378083e5ecb198f5cba90edaf481c6150178cd61cf1ec6efbb42a1",
    (40962, 512, 512): "b6c66274f13a2ce66085bc75708a1c212f5c7416c6e9bf7100b86c192e7b011b",
    (40962, 512, 1024): "6f4aee0f3814ab577c4d23ab3188d720f0428e00a108613c5bbe817f2c2ada77",
    (45881, 512, 512): "01b064d6c440f495bd742e751ef37c12d0c1462a85272d117e5333008368e012",
    (45881, 512, 1536): "1c44c22f4e1babb28845a4f886c29ca8f67a99e28486495d940ac05b9f19bbae",
    (100064, 512, 512): "8ae091669a8446d4a5d63d4d9591828d3bb99a096e4e3fe9bd3a0309458fb9d5",
    (100064, 512, 1536): "d643cf90315c64728e0b08893ed3764378ed5be5705012912638958348e16175",
    (131072, 512, 512): "2b806f1e63b30b9017b8e55dad5ad56e71d32d3fb5fcca36a6c552d7201e9486",
    (131072, 512, 1536): "57786969694d879a7142eaec49cfe66a9b6cf4f392832319aacd4dba1042eb72",
    (327660, 512, 512): "15ea48649a91369bbd1ffa914261dac872971f192dd10e0b54d895c0631daed4",
    (327660, 512, 1536): "71b82ca354c0a2fffd1efdbab03f4a42ab309438d3fed301e70264d7aba93bed",
    (1038240, 512, 184): "cfb86cbc159ddfabd79fd44f1374f9bd89c0253dea5f44b6242fd2459cd7ce8d",
    (1038240, 512, 512): "7f0fa6db4ceebde85e8f57fc6bee38d8b8ecec1e7a4c3c15cb7bd5425b70bf92",
}
_MM_TN = {
    (83, 6048, 512): "1a75709a9a007c8f21697bf6dafaad813e257bb5e879af4f360b2f76ab9d3a09",
    (83, 16384, 512): "e562d35c4ffba35ef36776424e6186a61c6806d5de1af543ca24c0d312b583fb",
    (512, 6048, 512): "14594787e16d9d62e0ed24a281f51e0c23aa2c0b9e84be6f369c3e3e08a7a6b6",
    (512, 6048, 1024): "2b60c8aacfd826f2ddfa999d8057663c7532cbdb2c1f87ef02cae1bf92a10fd3",
    (512, 8194, 512): "75891eddab6c1d7bdd091e0a68cb5c1cfb1e1ed4c03586371409b903b99b25e7",
    (512, 8194, 1024): "0039ba7dc33ace7770d3ef39db04f55315ef3560fe325bf8b1239d15f0d33bba",
    (512, 16384, 512): "d0c94bcec16e3177cec1ae6c9a54f5ac6fd7cfca83bcdeeae7e7c559bc75f4fb",
    (512, 16384, 1024): "5006c4df8118c293f508a764976ee9e1c3fa0bb1c3b73abcfaab51c3ff037ffd",
    (512, 40962, 184): "cac1650d2856296682c20f89e10380c950f2121e4354464c2a4025260e7efc66",
    (512, 40962, 512): "20ca260cf1719796470a251ea0522bb5b6d640b8895ea5a4cb5328d5707ffaea",
    (512, 40962, 1024): "ac944abcfc8f9fc832c5d154ab00246d7c4b9c4047754fd65c6ba78590cb9e5c",
    (512, 45881, 512): "9d2eec37d202f1a78a56c0826cd68dab6a2ae719eb17ad8975ae1ef730e4e78b",
    (512, 45881, 1536): "5dc12eef6cbd771e70141bb51528febd149cac36e572ba9d8697f47410f9bddd",
    (512, 100064, 512): "5910947abcb121691320c0c67f644f0bf929039e9344bf7bfe9636d101e3cf9d",
    (512, 100064, 1536): "6ca54dd4275489ef6a637272f25bf9f47bed216cb76444a4ef1366387059acb6",
    (512, 131072, 512): "fbadfe9f1ea0a26633b5b7a93bf96a7d22dd70e4e83a0105f66390c604db11a0",
    (512, 131072, 1536): "bc8c81d4db998fd33a37dbb937a7da079a43155da3a9c8c7d212c0ca010f32d7",
    (512, 327660, 512): "025418f998aca4795c91d348454602eda852dbac835689d7ecc47a207bce4c5c",
    (512, 327660, 1536): "51238697389acb9952dc8debe0adcdc48b24d89dd5f5783b3cb3c278eec0462a",
    (512, 1038240, 184): "ad92ee7ea0ebdabc74d13fe634a9ac532ef54296fd5cc90ac2761484f1e08a01",
    (512, 1038240, 512): "1f6df12a0298b37bcffbd970803b91f0bcba3f6d129d6a2f9216a890c7c5a00e",
}
_ADDMM_NT = {
    (6048, 512, 83): "23e37e39b2dfbbf60e9a0692159fb81e70badc260e8732c4c0292a346c1218c0",
    (6048, 512, 512): "8c26a5235145a215106c719d2216bdbe074a278d31f4f528da996eecca26452f",
    (6048, 1024, 512): "85e924c3aa5e53b5e83bfa8e4f20b259a22612f6bd82e264a203fee602c1e9ff",
    (8194, 512, 512): "a31ba6d88e6d391c8d2d0a562b5878dbf141f9b5fd8ab41d1faec8fe4a08159f",
    (8194, 1024, 512): "33261e4c02935792601efdf6861aeb688c79716d80c4a79c00b08bd27479f7d4",
    (16384, 512, 83): "9c7be53940ac31d3aefd0c8905903a0bb9243d30021ca8b313e12ebf5f2bcc42",
    (16384, 512, 512): "9af8892d09665c44f51c2535b1c1cd4d0b07c08031b0db5bb43622dc26ecbf60",
    (16384, 1024, 512): "d6ad52079e67a265d28cad45134938afd5dff8c64e6c573321cc8c4057cd4e00",
    (40962, 184, 512): "e21f7d7aedadc250d566a15ed3629921cfbfcc664d26dc60c13425ef8839589a",
    (40962, 512, 512): "220789ca22753a3fac5bea720900b6fedb839e69678f5ef6a351aac78f4127fa",
    (40962, 1024, 512): "45eb147d903a2f64ceb476f8a5bc0a8b57fece68c8fa3755a4fb65d1c7b4e2c4",
    (45881, 512, 512): "8df9ede2bf494958c3a2f3b70b09bb50e031c86020b47282e6edef9460d5719b",
    (45881, 1536, 512): "18a304fed82083f0cb1c6e5ed6513dbfcac8a5618feb7200f8e1f90c303030ba",
    (100064, 512, 512): "11f0e815d67518358ba8d52b01c5e6c4370f584550a745adb2251664eb247eab",
    (100064, 1536, 512): "aeafc26e0a1c05f4495377d87986b105ff7f169cad810b271c3aa6d845b92353",
    (131072, 512, 512): "6a5743439c0de53aeabc3fd02a972a6f92c5baa464c84da092d11e91a8fe3307",
    (131072, 1536, 512): "943a17a954829c011ca88a951bcfd89a147783432ede06db61f1f56f71026d24",
    (327660, 512, 512): "06d34966bc6aa2b67b8e5e33dfc9aba7ab55278479c9446cc0824ec873a48f45",
    (327660, 1536, 512): "c68897530390e6018b844c8dda11f71d4ac0b80c9b0b5cbdf2a2fd5db0be8d2d",
    (1038240, 184, 512): "1fd789b8aaae5c4859b3d762badc7a55082a68ad282537e4ad08b33f311596e4",
    (1038240, 512, 512): "695bb8f2556e491b0e6ea3addfb576c4c4ebb86bea872e1e6f784fe68d38f472",
}

# fmt: on

_GRAPH_ROWS = frozenset((45881, 100064, 131072, 327660))


@triton.jit
def _tf32_trunc(x):
    # Match the S5000 TF32 input conversion for the frozen training policy.
    bits = x.to(tl.uint32, bitcast=True)
    truncated = (bits & 0xFFFFE000).to(tl.float32, bitcast=True)
    return tl.where((bits & 0x7F800000) == 0x7F800000, x, truncated)


def s5000_tf32(a, b, *others):
    device = a.device
    if device.type != "musa" or any(
        t.device != device
        or t.dtype != torch.float32
        or t.layout != torch.strided
        or t.is_neg()
        or t.is_conj()
        or t._is_zerotensor()
        for t in (a, b, *others)
    ):
        return False
    # Older torch_musa exposes the TF32 switch only through mudnn.
    musa = getattr(torch.backends, "musa", None)
    matmul = (
        getattr(musa, "matmul", None)
        if musa is not None
        else getattr(torch.backends, "mudnn", None)
    )
    if not getattr(matmul, "allow_tf32", False):
        return False
    with torch_device_fn.device(device):
        target = triton.runtime.driver.active.get_current_target()
    return target.backend == "musa" and target.arch == "ph1" and target.warp_size == 32


@triton.jit
def round_tf32_rne(value):
    bits = value.to(tl.uint32, bitcast=True)
    special = (bits & 0x7F800000) == 0x7F800000
    rounded = (bits + 0xFFF + ((bits >> 13) & 1)) & 0xFFFFE000
    return tl.where(special, value, rounded.to(tl.float32, bitcast=True))


@triton.jit
def _rne_block(X, Y, start, length, BLOCK: tl.constexpr):
    i = start + tl.arange(0, BLOCK)
    x = tl.load(X + i, i < length, other=0.0)
    tl.store(Y + i, round_tf32_rne(x), i < length)


@triton.jit
def _rne_pair_kernel(A, B, RA, RB, na, nb, blocks_a, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    if pid < blocks_a:
        _rne_block(A, RA, pid * BLOCK, na, BLOCK)
    else:
        _rne_block(B, RB, (pid - blocks_a) * BLOCK, nb, BLOCK)


# Single-use handoff. The raw FP32 activation belongs to autograd.
_EDGE = threading.local()
EDGE_COUNTS = {"offers": 0, "hits": 0}


def _expired(ref):
    if getattr(_EDGE, "pending", None) and _EDGE.pending[0] is ref:
        _EDGE.pending = None


def offer_edge(raw, rounded):
    stream = torch.musa.current_stream(raw.device)
    _EDGE.pending = (weakref.ref(raw, _expired), raw._version, stream, rounded)
    EDGE_COUNTS["offers"] += 1


def edge_inputs(a, b):
    pair = getattr(_EDGE, "pending", None)
    if pair is not None:
        _EDGE.pending = None
        ref, version, stream, rounded = pair
        raw = ref()
        if (
            raw is not None
            and a.shape == rounded.shape[1:]
            and b.shape == (a.shape[1], 512)
            and a.is_contiguous() and b.T.is_contiguous()
            and raw.device == a.device and raw.data_ptr() == a.data_ptr()
            and raw._version == version and a._version == version
            and torch.musa.current_stream(a.device) == stream
            and s5000_tf32(a, b)
        ):
            EDGE_COUNTS["hits"] += 1
            return rounded.view_as(a), round_one(b)
    return matrix90_inputs(a, b)


def round_one(x):
    out = torch.empty_like(x)
    tiles = triton.cdiv(x.numel(), 1024)
    with torch_device_fn.device(x.device):
        _rne_pair_kernel[(tiles,)](x, x, out, out, x.numel(), 0, tiles, 1024)
    return out


_REUSE_DY = _ENABLED and _MATRIX90
_DY_KEY = "mthreads_matrix90_rne_dy"
DY_HITS = 0


def backward_inputs(a, b):
    # The two products of one linear backward consume dY and its transpose.
    global DY_HITS
    if not (_REUSE_DY and 512 in a.shape and max(a.shape) in (131072, 327660)
            and b.shape[1] in (512, 1536) and b.is_contiguous()
            and (a.is_contiguous() or a.T.is_contiguous())):
        return matrix90_inputs(a, b)
    node = torch._C._current_autograd_node()
    if node is None or node.name() != "AddmmBackward0" or not s5000_tf32(a, b):
        return matrix90_inputs(a, b)
    key = (torch._C._current_graph_task_id(), a.device, torch.musa.current_stream(a.device),
           a.data_ptr(), a._version, b.shape[1])
    meta = node.metadata
    previous = meta.pop(_DY_KEY, None)
    if previous is None:
        ra, rb = matrix90_inputs(a, b)
        meta[_DY_KEY] = (key, ra)
        # autograd.grad can request a single output, in which case discard the spare.
        node.register_hook(lambda *args: _clear_dy(meta))
        return ra, rb
    old_key, rounded = previous
    if old_key == key and rounded.T.shape == a.shape and rounded.T.stride() == a.stride():
        DY_HITS += 1
        return rounded.T, round_one(b)
    return matrix90_inputs(a, b)


def _clear_dy(meta):
    meta.pop(_DY_KEY, None)


def matrix90_inputs(a, b):
    """Round both multiplicands before either SQMMA or native TF32 truncation."""
    if not (_ENABLED and _MATRIX90 and s5000_tf32(a, b)):
        return a, b
    if not a.numel() or not b.numel():
        return a, b

    # Keep dense transposes in storage order for Matrix90 layout dispatch.
    if not (a.is_contiguous() or a.T.is_contiguous()):
        a = a.contiguous()
    if not (b.is_contiguous() or b.T.is_contiguous()):
        b = b.contiguous()
    ra, rb = torch.empty_like(a), torch.empty_like(b)
    block = 1024
    blocks_a = triton.cdiv(a.numel(), block)
    grid = (blocks_a + triton.cdiv(b.numel(), block),)
    with torch_device_fn.device(a.device):
        _rne_pair_kernel[grid](a, b, ra, rb, a.numel(), b.numel(), blocks_a, block)
    return ra, rb


def dot_precision(a, b):
    return "tf32" if s5000_tf32(a, b) else "ieee"


def _require_native_sibling(operator):
    flag_gems = sys.modules.get("flag_gems")
    registrar = getattr(flag_gems, "current_work_registrar", None)
    if registrar is None:
        raise RuntimeError(
            "S5000 hybrid routes require the scoped FlagGems registration"
        )
    prior = _VERIFIED_REGISTRARS.get(operator)
    if prior is not None and prior() is registrar:
        return
    schema = f"aten::{operator}.out"
    entries = torch._C._dispatch_dump(schema).splitlines()
    native = [line for line in entries if line.startswith("PrivateUse1: ")]
    if len(native) != 1 or "torch_musa_codegen/ATen/RegisterMUSA.cpp:" not in native[0]:
        raise RuntimeError(f"{schema} is not bound to the vendor MUSA kernel: {native}")
    _VERIFIED_REGISTRARS[operator] = weakref.ref(registrar)


def _hybrid_active():
    if getattr(_NATIVE, "active", False):
        raise RuntimeError("MUSA matrix .out redispatched to a FlagGems matrix route")
    return _ENABLED


def _native_out(operator, case, *args):
    a, b = args[-2:]
    _require_native_sibling(operator)
    out = torch.empty((a.shape[0], b.shape[1]), dtype=a.dtype, device=a.device)
    overload = getattr(torch.ops.aten, operator).out
    scope = (
        torch.profiler.record_function(f"graphcast.hybrid.native:{operator}:{case}")
        if _OBSERVE
        else nullcontext()
    )
    # This is the default overload's device implementation, below its existing
    # Autograd key. The fresh .out tensor is returned to that Autograd wrapper.
    _NATIVE.active = True
    try:
        with scope:
            return overload(*args, out=out)
    finally:
        _NATIVE.active = False


# Within the measured signature tables retain only the two largest
# 1536-wide projections and their two gradients on the native path.
def route_mm(a, b):
    if not _hybrid_active() or a.ndim != 2 or b.ndim != 2:
        return None
    m, k = a.shape
    n = b.shape[1]
    if b.shape[0] != k or b.stride() != (n, 1):
        return None
    if a.stride() == (k, 1):
        case = _MM_NN.get((m, k, n))
    elif a.stride() == (1, m):
        case = _MM_TN.get((m, k, n))
    else:
        return None
    if case and s5000_tf32(a, b):
        if _MATRIX90 and not (n == 1536 and max(m, k) >= 131072):
            return descriptor_mm(a, b)
        return _native_out("mm", case, a, b)
    return None


def unit_scalars(beta, alpha):
    return (
        type(beta) in (int, float)
        and type(alpha) in (int, float)
        and beta == alpha == 1
    )


def route_addmm(bias, a, b, beta, alpha):
    if (
        not _hybrid_active()
        or not unit_scalars(beta, alpha)
        or a.ndim != 2
        or b.ndim != 2
    ):
        return None
    m, k = a.shape
    n = b.shape[1]
    case = _ADDMM_NT.get((m, k, n))
    if (
        case
        and b.shape[0] == k
        and bias.shape == (n,)
        and bias.stride() == (1,)
        and a.stride() == (k, 1)
        and b.stride() == (1, k)
        and s5000_tf32(a, b, bias)
    ):
        if _MATRIX90 and not (k == 1536 and m >= 131072):
            return descriptor_mm(a, b, bias)
        return _native_out("addmm", case, bias, a, b)
    return None
