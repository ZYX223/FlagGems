# GraphCast 910C training graph operations

This directory preserves the Apache-2.0 model-side source used by the V16 worker. It is outside the installed FlagGems package. Checking out this branch does not register the operations or reproduce a full training environment.

- Source repository `flagos-adaptation-lab/flagos-graphcast-adaptation`, revision `acd55985399e9257548eab73541f09a69ffbf824`.
- Original path `patches/graphcast/ascend-v16-static-gather/overlay/src/graphcast_compat/graph_index_fusion_v10.py`.
- [Unmodified source](graph_index_fusion_v10.py), SHA256 `5c268c7bb2499a8fb00dce24baa9250efda68e6d046c25260a3eef4647c3c5fc`. Keep the original notice and [license](../../LICENSE).
- Pair with the [V16 FlagGems snapshot](https://github.com/ZYX223/FlagGems/tree/17acb8102616d681c376e8ba8f8622d500720f46) and matching GraphCast worker. The surrounding checkout provides the archive location only.

The worker loads this file as `graphcast_compat.graph_index_fusion_v10`. Its edge path calls `gather_concat` and uses first-order autograd. Static index reuse requires model-owned topology and mutation tracking. The aggregation path separately calls `local_index_add`. Preserve the worker's device, dtype and layout guards when porting. Do not attribute these model launches to FlagGems based on their presence here.

Verify from the repository root with `shasum -a 256 docs/graphcast/graph_index_fusion_v10.py`. A matching digest verifies file identity only. A port still needs numerical, dispatch and timing tests.
