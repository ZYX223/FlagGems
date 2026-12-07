# Experimental matrix operators

Based on [FlagGems 9711a3e6](https://github.com/flagos-ai/FlagGems/tree/9711a3e65093cc6182454710563e336183acc09d).
The [GraphCast archive](https://github.com/ZYX223/FlagGems/blob/f00f25c48a4e2b5102349642a3cd11bae3409b2f/sources.csv)
records the original implementations and their provenance. Keep those pinned
commits for reproducing published results. These branches adapt selected paths
to the upstream layout and have independent performance characteristics.

Set `FLAGGEMS_EXPERIMENTAL_TILED_GEMM=1` and enable the device's fast FP32
mode to try the candidates. Otherwise existing matrix calls retain upstream
computation. Use the public `flag_gems` functions after vendor registration.
The tests and benchmarks temporarily enable the candidate and restore precision.
Compare against the same shapes, dtype, strides and precision on upstream.

## S5000 training routing

The [optional example](../examples/graphcast_s5000.py) owns the model's
native dispatch policy. Only the four-feature kernels and their guards live
under the [MUSA backend](../src/flag_gems/runtime/backend/_mthreads/ops/four_feature_matrix.py).
The original [routing table](https://github.com/ZYX223/FlagGems/blob/f00f25c48a4e2b5102349642a3cd11bae3409b2f/shared/src/flag_gems/runtime/backend/_mthreads/ops/native_matrix_routing.py)
and [four-feature implementation](https://github.com/ZYX223/FlagGems/blob/f00f25c48a4e2b5102349642a3cd11bae3409b2f/shared/src/flag_gems/runtime/backend/_mthreads/ops/four_feature_matrix.py)
are pinned for comparison.

Use one visible S5000, TorchMUSA 2.9 and FlagTree 0.6.0+mthreads3.6.
Set `FLAGTREE_BACKEND=mthreads` before importing Triton. Check that its
target reports MUSA PH1. From the repository root with this checkout on the
Python path, set `FLAGGEMS_EXPERIMENTAL_TILED_GEMM=1` and use the scope below.

```python
import torch
import torch_musa
from examples.graphcast_s5000 import use_s5000

torch.backends.musa.matmul.allow_tf32 = True
with use_s5000():
    y = torch.addmm(bias, x, weight.T)
```

For additional operators pass the existing allowlist as `include` instead of
nesting another registration scope. Keep both default matrix overloads in
the list and leave both out overloads native. Registration affects the
process for the lifetime of the scope. Calling FlagGems functions directly
bypasses this model policy. Run `python -m pytest -q tests/test_graphcast_s5000.py`.

For X[B,I] and W[O,I], B is the flattened row count. The forward AddMM
has (M,N,K) = (B,O,I), dX MM has (B,I,O), and dW MM has (O,I,B).
Only the listed FP32 layouts qualify. Forward uses row-major X, transposed W,
a contiguous vector bias and unit scales. Both dX operands are row-major.
For dW the left operand is transposed and the right operand is row-major.

| B | I | O | Native calls |
| --- | ---: | ---: | --- |
| 6048, 8194, 16384, 40962, 45881, 100064, 131072, 327660, 1038240 | 512 | 512 | forward, dX, dW |
| 6048, 8194, 16384, 40962 | 1024 | 512 | forward, dX, dW |
| 45881, 100064, 131072, 327660 | 1536 | 512 | forward, dX, dW |
| 6048, 16384 | 512 | 83 | forward, dX, dW |
| 1038240 | 184 | 512 | forward, dX, dW |
| 40962 | 184 | 512 | forward, dW |

Count these 41 MM and 21 AddMM signatures as TorchMUSA. The eight
four-feature cases (I=4, O=512, B in 45881, 100064, 131072, 327660,
forward and dW) run FlagGems. Unlisted calls retain the existing dispatch.
These counts describe matrix signatures only. Operator coverage needs
separate device evidence.

### Same-device replay on FlagTree

Median milliseconds for 11 synchronized groups of 3 calls after 4 warmups.
The first column of times uses the original dual80-ln runtime. The second
uses the initial combined candidate without model routing. The last uses
the scoped example. All three used the same compiler and inputs.

| Operation (M,N,K) | Original | Initial | Scoped |
| --- | ---: | ---: | ---: |
| MM (512,1536,131072) | 1.186 | 18.579 | 1.206 |
| AddMM (131072,512,1536) | 1.134 | 5.761 | 1.126 |
| MM (512,4,45881) | 0.169 | 0.389 | 0.196 |
| AddMM (45881,512,4) | 0.155 | 0.449 | 0.161 |
| Extra AddMM (16385,512,1536), outside the training list | 0.887 | 0.887 | 0.876 |

A separate same-seed replay checked all 70 archived signatures against
the original dual80-ln runtime. The original and scoped versions selected
the same 62 native and 8 four-feature routes. Of the 70 outputs, 59 were
bitwise identical. The largest relative L2 difference was 4.42e-8, within
the observed original repeat range (maximum 5.75e-8). Gradient checks
matched bitwise for dX, dW and bias at (B,I,O) = (6048,512,512), and
for dW and bias at (45881,4,512). This replay used generated inputs.
The four-feature MM still needs performance review. No end-to-end training
result or model source lock was updated.

## MM

`src/flag_gems/utils/tiled_gemm.py` implements grouped tiles, masked edges,
optional round-to-nearest-even inputs and ordered FP32 split reduction. Vendor
modules under `src/flag_gems/runtime/backend/_*/ops` select eligible shapes.

| Backend | Candidate |
| --- | --- |
| MetaX C550 | Long-K transposed gradients, four partials |
| Hygon BW1101 | Long-K transposed gradients, sixteen partials. Ordinary projections keep upstream MM |
| T-Head 810E | Dense projections with rounding inside the tile loop |
| Moore Threads S5000 | Selected long-K gradients on PH1, sixteen partials |
| Ascend 910C | Tall HF32 projections within the grid limit |

No persistent rounded weight cache. The model remains responsible for any
native overrides. Check the actual kernel trace before attributing a gain.

```sh
python -m pytest -q tests/test_tiled_mm.py
python -m pytest -s benchmark/test_tiled_mm.py
```

## AddMM

This branch includes MM. Eligible FP32 projections add a contiguous column
bias (one value per output feature) before storing the result. Both scales
must equal one. Other scales and broadcast forms retain the original path.

```sh
python -m pytest -q tests/test_feature_addmm.py
python -m pytest -s benchmark/test_feature_addmm.py
```

## AddMM with SiLU

This branch includes both preceding operators. Call
`flag_gems.addmm_silu(bias, a, b)` explicitly under inference mode.
Hygon and Ascend may fuse the activation into the final store. All other
cases compose the registered AddMM and SiLU. No automatic model rewrite
or backward implementation is included.

```sh
python -m pytest -q tests/test_addmm_silu.py
python -m pytest -s benchmark/test_addmm_silu_perf.py
```

## Earlier device spot checks without model routing

Development measurements on the combined branch, in milliseconds. FP32
inputs with fast matrix precision enabled. Projection uses contiguous A and
transposed B at (M,N,K) = (16385,512,1536). Weight gradient uses transposed A
and contiguous B at (512,1536,131072). Timings include preparation and reduction.
Each value is the median of 11 synchronized batches of 3 calls after 4 warmups.
These are direct operator calls. They do not predict end-to-end model speed.

| Device and operation | Upstream | Candidate | Torch |
| --- | ---: | ---: | ---: |
| BW1101 projection MM (kept upstream) | 0.947 | 0.946 | 0.481 |
| BW1101 weight gradient MM | 10.293 | 9.906 | 1.699 |
| C550 weight gradient MM | 7.294 | 8.253 | 2.338 |
| S5000 weight gradient MM (isolated) | unavailable | 16.819 | 1.204 |
| 810E projection MM | pending | 1.196 | 0.438 |
| BW1101 AddMM | 3.637 | 1.353 | 0.593 |
| C550 AddMM | 0.877 | 0.857 | 0.272 |
| S5000 AddMM (isolated) | unavailable | 3.849 | 0.204 |
| 810E AddMM | pending | 1.123 | 0.442 |
| BW1101 AddMM + SiLU (upstream composed) | 3.682 | 1.381 | 0.657 |
| C550 AddMM + SiLU (both composed) | 0.932 | 0.909 | 0.320 |

The first BW1101 projection candidate took 1.348 ms, so that route was removed.
Keep the experimental paths opt-in. C550 long-K and S5000 need more work.
On S5000 the installed Triton 3.2 lacks the upstream package's knobs API.
The isolated rows above used that system compiler. The scoped replay above used FlagTree. Ascend device validation
is pending. No model recipe or source lock changes are required to keep using
the original GraphCast reproduction.

C550 failed bitwise equality on dense signed integer dot products even with
CPU-generated inputs. The diagnostic checks absolute error up to 2^-12
and relative L2 up to 1e-6 on MetaX. A separate single-product boundary
test still requires exact equality. These limits apply only to the synthetic
tests. They do not change model acceptance criteria.
