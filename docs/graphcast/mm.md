# mm · 训练矩阵乘法与分块写回

按真实 M、N、K 和 stride 对照长 K 分段、舍入顺序、完整块与尾块写回。记录临时显存和前后向差异。BW1101 两组 dW、910C V16 原生分流留在模型侧。

相关上游改动或讨论，状态以链接为准。

[#6811](https://github.com/flagos-ai/FlagGems/pull/6811) · [#8357](https://github.com/flagos-ai/FlagGems/pull/8357) · [#11109](https://github.com/flagos-ai/FlagGems/pull/11109) · [#9083](https://github.com/flagos-ai/FlagGems/pull/9083) · [#7773](https://github.com/flagos-ai/FlagGems/pull/7773)

[tests/test_mm.py](https://github.com/flagos-ai/FlagGems/blob/9fa2c144ca70d2981e576eb6dd51a9675e478f00/tests/test_mm.py) · [benchmark/test_mm.py](https://github.com/flagos-ai/FlagGems/blob/9fa2c144ca70d2981e576eb6dd51a9675e478f00/benchmark/test_mm.py)

|配置|范围|算子入口|固定源码|
|---|---|---|
|810e-clip-six|默认|mm|[ops/mm.py](https://github.com/ZYX223/FlagGems/blob/1cd6908599675dbd4db00a50be14c74c1d9f9ec8/src/flag_gems/ops/mm.py)|
|910c-source-mm|默认|mm|[runtime/backend/_ascend/ops/mm.py](https://github.com/ZYX223/FlagGems/blob/0ef061d4bfe745798041794a985cba0991c78717/src/flag_gems/runtime/backend/_ascend/ops/mm.py)|
|910c-v16-hybrid-mm|对照|mm|[runtime/backend/_ascend/ops/mm.py](https://github.com/ZYX223/FlagGems/blob/17acb8102616d681c376e8ba8f8622d500720f46/src/flag_gems/runtime/backend/_ascend/ops/mm.py)|
|bw1101-mm-full-store|对照|mm|[runtime/backend/_hygon/ops/mm.py](https://github.com/ZYX223/FlagGems/blob/970217ef88f440020eddd9848238ed1a805b65e1/src/flag_gems/runtime/backend/_hygon/ops/mm.py)|
|bw1101-native-dw|默认|mm|[runtime/backend/_hygon/ops/mm.py](https://github.com/ZYX223/FlagGems/blob/970217ef88f440020eddd9848238ed1a805b65e1/src/flag_gems/runtime/backend/_hygon/ops/mm.py)|
|c550-c03e|默认|mm|[runtime/backend/_metax/ops/mm.py](https://github.com/ZYX223/FlagGems/blob/ccd46c13b900e7c9acf70bf66546b331cf04eeb1/src/flag_gems/runtime/backend/_metax/ops/mm.py)|
|s5000-0e8|对照|mm|[runtime/backend/_mthreads/ops/mm.py](https://github.com/ZYX223/FlagGems/blob/7c60d8e726863d3681983edafda1d19ec7d0144d/src/flag_gems/runtime/backend/_mthreads/ops/mm.py)|
|s5000-dual80-ln|默认|mm|[runtime/backend/_mthreads/ops/mm.py](https://github.com/ZYX223/FlagGems/blob/770c5b6007c2a7f0ec9caaae14b9c9a9fb85fd12/src/flag_gems/runtime/backend/_mthreads/ops/mm.py)|

表中包含官方基线和关联文件。源码路径不能单独证明运行时派发。完整来源及哈希见[逐项清单](operators.csv)。[返回目录](README.md)
