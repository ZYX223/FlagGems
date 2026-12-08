# Moore Threads operator development

Start with the operator in [ops](ops). Export its implementation under the
same Python name in [ops/__init__.py](ops/__init__.py). FlagGems selects the
active vendor's implementation before building the ATen registration table.
Keep portable implementations in `flag_gems.ops`. New schemas implemented
only on this backend can be listed in `EXTRA_OP_CONFIG`, as for foreach.

| Operation | Implementation |
| --- | --- |
| MM, AddMM | [mm.py](ops/mm.py), [addmm.py](ops/addmm.py), [shared precision and routing checks](ops/_matrix.py) |
| Indexed reads, accumulation and backward writes | [index_select.py](ops/index_select.py), [index_add.py](ops/index_add.py), [index_put.py](ops/index_put.py), [grouped accumulation](ops/grouped_index_accumulate.py) |
| Concatenation, powers and activations | [cat.py](ops/cat.py), [pow.py](ops/pow.py), [silu.py](ops/silu.py) |
| LayerNorm backward | [layernorm.py](ops/layernorm.py) |
| Batched optimizer operations and zeroing | [foreach.py](ops/foreach.py), [zeros.py](ops/zeros.py) |

Keep device tuning in [tune_configs.yaml](tune_configs.yaml) and
[heuristics_config_utils.py](heuristics_config_utils.py).

## S5000 training

The GraphCast runner sets `S5000_HYBRID_NATIVE_MATRIX=1` before import.
This opts into measured matrix and index routes, including TorchMUSA calls.
Matrix routing also checks the device, TF32 policy, dtype, layout and shape.
Keep the native `mm.out`, `addmm.out` and `index_add.out` bindings available
when using this mode. Count native calls separately in coverage reports.

Run the focused tests from the repository root in the S5000 container with
PyTorch/MUSA 2.9, FlagTree 0.6.0 and pytest installed.

```sh
GEMS_VENDOR=mthreads FLAGTREE_BACKEND=mthreads S5000_HYBRID_NATIVE_MATRIX=1 \
  PYTHONPATH="$PWD/src:$PYTHONPATH" python -m pytest -q tests/test_mthreads_*backend.py
```

For the measured PH1 training signatures, set `S5000_MATRIX90=1` alongside
the hybrid switch before importing FlagGems. [The routing checks](ops/_matrix.py)
retain six native signatures. [The TF32 kernels](ops/_tf32.py) use tensor
descriptors, fuse the forward bias and split long weight reductions into 16
FP32 partials. Four-feature projections keep their existing specialized paths.
Unmatched inputs still use the ordinary backend. This mode requires the
MThreads FlagTree descriptor implementation. Verify both launch counts and
full training time when changing the routing table.

For immutable GraphCast edges only, `S5000_STATIC_INDICES=1` enables a
bounded per-thread cache in [grouped_index_accumulate.py](ops/grouped_index_accumulate.py).
It reuses checked bounds and stable row groups on the same stream. New owners,
slices and ordinary in-place mutations cause a fresh check. Leave this off
for tensors writable through external buffers, storage aliases or `.data`
because those writes can bypass version tracking. Inference tensors without
version counters always use fresh checks.
