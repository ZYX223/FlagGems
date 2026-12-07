# foreach · 优化器批量张量更新

逐项核对 norm、sqrt、mul、add、addcmul、addcdiv、div 和 lerp。检查混合长度、别名、标量列表、原地语义、版本计数和优化器状态。810E 裁剪组合留在模型侧。

[tests/test_foreach_ops.py](https://github.com/flagos-ai/FlagGems/blob/9fa2c144ca70d2981e576eb6dd51a9675e478f00/tests/test_foreach_ops.py) · [benchmark/test_foreach_ops.py](https://github.com/flagos-ai/FlagGems/blob/9fa2c144ca70d2981e576eb6dd51a9675e478f00/benchmark/test_foreach_ops.py)

|配置|范围|算子入口|固定源码|
|---|---|---|
|s5000-dual80-ln|默认|foreach_add_scalar_, foreach_addcdiv_scalarlist_, foreach_addcmul_scalar_, foreach_div_scalarlist_, foreach_lerp_scalar_, foreach_mul_scalar_, foreach_norm, foreach_sqrt|[runtime/backend/_mthreads/ops/graphcast_foreach.py](https://github.com/ZYX223/FlagGems/blob/770c5b6007c2a7f0ec9caaae14b9c9a9fb85fd12/src/flag_gems/runtime/backend/_mthreads/ops/graphcast_foreach.py)|

表中包含官方基线和关联文件。源码路径不能单独证明运行时派发。完整来源及哈希见[逐项清单](operators.csv)。[返回目录](README.md)
