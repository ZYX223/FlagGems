# layernorm · LayerNorm backward

训练反向采用 #4916 合并实现。保留各端前向和调优，C550 只取合并稿的反向函数。推理仍按原锁。

[官方合并提交](https://github.com/flagos-ai/FlagGems/commit/feb68270d7caf8c42254c7820ef5631c0325c0c1)

相关上游改动或讨论，状态以链接为准。

[#4916](https://github.com/flagos-ai/FlagGems/pull/4916)

|配置|范围|算子入口|固定源码|
|---|---|---|
|810e inference|默认|native_layer_norm|[ops/layernorm.py](https://github.com/ZYX223/FlagGems/blob/a7fff12a625a4d03ff73f01679da6ffb0cd5e62a/src/flag_gems/ops/layernorm.py)|
|810e inference|默认|native_layer_norm|[ops/native_layer_norm.py](https://github.com/ZYX223/FlagGems/blob/a7fff12a625a4d03ff73f01679da6ffb0cd5e62a/src/flag_gems/ops/native_layer_norm.py)|
|810e-clip-six|默认|native_layer_norm, layer_norm_backward|[ops/layernorm.py](https://github.com/ZYX223/FlagGems/blob/1cd6908599675dbd4db00a50be14c74c1d9f9ec8/src/flag_gems/ops/layernorm.py)|
|810e-clip-six|默认|native_layer_norm|[ops/native_layer_norm.py](https://github.com/ZYX223/FlagGems/blob/1cd6908599675dbd4db00a50be14c74c1d9f9ec8/src/flag_gems/ops/native_layer_norm.py)|
|910c inference|默认|native_layer_norm|[ops/layernorm.py](https://github.com/ZYX223/FlagGems/blob/bff4b92e366f79a61daf6a791dd1dc0476b76aac/src/flag_gems/ops/layernorm.py)|
|910c inference|默认|native_layer_norm|[runtime/backend/_ascend/ops/layernorm.py](https://github.com/ZYX223/FlagGems/blob/bff4b92e366f79a61daf6a791dd1dc0476b76aac/src/flag_gems/runtime/backend/_ascend/ops/layernorm.py)|
|910c-source-mm|默认|native_layer_norm, layer_norm_backward|[ops/layernorm.py](https://github.com/ZYX223/FlagGems/blob/0ef061d4bfe745798041794a985cba0991c78717/src/flag_gems/ops/layernorm.py)|
|910c-source-mm|默认|native_layer_norm|[runtime/backend/_ascend/ops/layernorm.py](https://github.com/ZYX223/FlagGems/blob/0ef061d4bfe745798041794a985cba0991c78717/src/flag_gems/runtime/backend/_ascend/ops/layernorm.py)|
|910c-v16-hybrid-mm|对照|native_layer_norm, layer_norm_backward|[ops/layernorm.py](https://github.com/ZYX223/FlagGems/blob/17acb8102616d681c376e8ba8f8622d500720f46/src/flag_gems/ops/layernorm.py)|
|910c-v16-hybrid-mm|对照|native_layer_norm|[runtime/backend/_ascend/ops/layernorm.py](https://github.com/ZYX223/FlagGems/blob/17acb8102616d681c376e8ba8f8622d500720f46/src/flag_gems/runtime/backend/_ascend/ops/layernorm.py)|
|bw1101 inference|默认|native_layer_norm|[ops/layernorm.py](https://github.com/ZYX223/FlagGems/blob/e566b65d7c45cd5ededdbf38a7420bcefa91c3fc/src/flag_gems/ops/layernorm.py)|
|bw1101 inference|默认|native_layer_norm|[ops/native_layer_norm.py](https://github.com/ZYX223/FlagGems/blob/e566b65d7c45cd5ededdbf38a7420bcefa91c3fc/src/flag_gems/ops/native_layer_norm.py)|
|bw1101-mm-full-store|对照|native_layer_norm, layer_norm_backward|[ops/layernorm.py](https://github.com/ZYX223/FlagGems/blob/970217ef88f440020eddd9848238ed1a805b65e1/src/flag_gems/ops/layernorm.py)|
|bw1101-mm-full-store|对照|native_layer_norm|[ops/native_layer_norm.py](https://github.com/ZYX223/FlagGems/blob/970217ef88f440020eddd9848238ed1a805b65e1/src/flag_gems/ops/native_layer_norm.py)|
|bw1101-native-dw|默认|native_layer_norm, layer_norm_backward|[ops/layernorm.py](https://github.com/ZYX223/FlagGems/blob/970217ef88f440020eddd9848238ed1a805b65e1/src/flag_gems/ops/layernorm.py)|
|bw1101-native-dw|默认|native_layer_norm|[ops/native_layer_norm.py](https://github.com/ZYX223/FlagGems/blob/970217ef88f440020eddd9848238ed1a805b65e1/src/flag_gems/ops/native_layer_norm.py)|
|c550 inference|默认|native_layer_norm|[ops/layernorm.py](https://github.com/ZYX223/FlagGems/blob/f2ee0bbaaa959adfce55a5cba5d7f9ab79b7fa6c/src/flag_gems/ops/layernorm.py)|
|c550 inference|默认|native_layer_norm|[ops/native_layer_norm.py](https://github.com/ZYX223/FlagGems/blob/f2ee0bbaaa959adfce55a5cba5d7f9ab79b7fa6c/src/flag_gems/ops/native_layer_norm.py)|
|c550-c03e|默认|native_layer_norm|[ops/layernorm.py](https://github.com/ZYX223/FlagGems/blob/ccd46c13b900e7c9acf70bf66546b331cf04eeb1/src/flag_gems/ops/layernorm.py)|
|c550-c03e|默认|native_layer_norm|[ops/native_layer_norm.py](https://github.com/ZYX223/FlagGems/blob/ccd46c13b900e7c9acf70bf66546b331cf04eeb1/src/flag_gems/ops/native_layer_norm.py)|
|c550-c03e|默认|layer_norm_backward|[runtime/backend/_metax/ops/layernorm.py](https://github.com/ZYX223/FlagGems/blob/ccd46c13b900e7c9acf70bf66546b331cf04eeb1/src/flag_gems/runtime/backend/_metax/ops/layernorm.py)|
|s5000 inference|默认|native_layer_norm|[ops/layernorm.py](https://github.com/ZYX223/FlagGems/blob/3e5eb5bca62978697775792c7127a4d22d5fb7cc/src/flag_gems/ops/layernorm.py)|
|s5000 inference|默认|native_layer_norm|[ops/native_layer_norm.py](https://github.com/ZYX223/FlagGems/blob/3e5eb5bca62978697775792c7127a4d22d5fb7cc/src/flag_gems/ops/native_layer_norm.py)|
|s5000-0e8|对照|native_layer_norm|[ops/layernorm.py](https://github.com/ZYX223/FlagGems/blob/7c60d8e726863d3681983edafda1d19ec7d0144d/src/flag_gems/ops/layernorm.py)|
|s5000-0e8|对照|native_layer_norm|[ops/native_layer_norm.py](https://github.com/ZYX223/FlagGems/blob/7c60d8e726863d3681983edafda1d19ec7d0144d/src/flag_gems/ops/native_layer_norm.py)|
|s5000-0e8|对照|layer_norm_backward|[runtime/backend/_mthreads/ops/layernorm.py](https://github.com/ZYX223/FlagGems/blob/7c60d8e726863d3681983edafda1d19ec7d0144d/src/flag_gems/runtime/backend/_mthreads/ops/layernorm.py)|
|s5000-dual80-ln|默认|native_layer_norm|[ops/layernorm.py](https://github.com/ZYX223/FlagGems/blob/770c5b6007c2a7f0ec9caaae14b9c9a9fb85fd12/src/flag_gems/ops/layernorm.py)|
|s5000-dual80-ln|默认|native_layer_norm|[ops/native_layer_norm.py](https://github.com/ZYX223/FlagGems/blob/770c5b6007c2a7f0ec9caaae14b9c9a9fb85fd12/src/flag_gems/ops/native_layer_norm.py)|
|s5000-dual80-ln|默认|layer_norm_backward|[runtime/backend/_mthreads/ops/layernorm.py](https://github.com/ZYX223/FlagGems/blob/770c5b6007c2a7f0ec9caaae14b9c9a9fb85fd12/src/flag_gems/runtime/backend/_mthreads/ops/layernorm.py)|

表中包含官方基线和关联文件。源码路径不能单独证明运行时派发。完整来源及哈希见[逐项清单](operators.csv)。[返回目录](README.md)
