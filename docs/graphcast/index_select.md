# index_select · 按行读取

五平台共用候选及厂商专用路径。非连续索引修复已包含。910C 和 810E 设备验证待补，尚未提交官方 PR。

[独立候选](https://github.com/ZYX223/FlagGems/tree/a40f478510537aff09dba4f242978f3ca19aed39) · [测试](https://github.com/ZYX223/FlagGems/blob/a40f478510537aff09dba4f242978f3ca19aed39/tests/test_index_select.py) · [基准](https://github.com/ZYX223/FlagGems/blob/a40f478510537aff09dba4f242978f3ca19aed39/benchmark/test_index_select.py)。下表为原训推版本，尚未切换到候选。

[tests/test_index_select.py](https://github.com/flagos-ai/FlagGems/blob/9fa2c144ca70d2981e576eb6dd51a9675e478f00/tests/test_index_select.py) · [benchmark/test_index_select.py](https://github.com/flagos-ai/FlagGems/blob/9fa2c144ca70d2981e576eb6dd51a9675e478f00/benchmark/test_index_select.py)

|配置|范围|算子入口|固定源码|
|---|---|---|
|810e-clip-six|默认|index_select|[ops/index_select.py](https://github.com/ZYX223/FlagGems/blob/1cd6908599675dbd4db00a50be14c74c1d9f9ec8/src/flag_gems/ops/index_select.py)|
|910c-source-mm|默认|index_select|[runtime/backend/_ascend/ops/index_select.py](https://github.com/ZYX223/FlagGems/blob/0ef061d4bfe745798041794a985cba0991c78717/src/flag_gems/runtime/backend/_ascend/ops/index_select.py)|
|910c-v16-hybrid-mm|对照|index_select|[runtime/backend/_ascend/ops/index_select.py](https://github.com/ZYX223/FlagGems/blob/17acb8102616d681c376e8ba8f8622d500720f46/src/flag_gems/runtime/backend/_ascend/ops/index_select.py)|
|bw1101-mm-full-store|对照|index_select|[ops/index_select.py](https://github.com/ZYX223/FlagGems/blob/970217ef88f440020eddd9848238ed1a805b65e1/src/flag_gems/ops/index_select.py)|
|bw1101-native-dw|默认|index_select|[ops/index_select.py](https://github.com/ZYX223/FlagGems/blob/970217ef88f440020eddd9848238ed1a805b65e1/src/flag_gems/ops/index_select.py)|
|c550-c03e|默认|index_select|[runtime/backend/_metax/ops/index_select.py](https://github.com/ZYX223/FlagGems/blob/ccd46c13b900e7c9acf70bf66546b331cf04eeb1/src/flag_gems/runtime/backend/_metax/ops/index_select.py)|
|s5000-0e8|对照|index_select|[runtime/backend/_mthreads/ops/index_select.py](https://github.com/ZYX223/FlagGems/blob/7c60d8e726863d3681983edafda1d19ec7d0144d/src/flag_gems/runtime/backend/_mthreads/ops/index_select.py)|
|s5000-dual80-ln|默认|index_select|[runtime/backend/_mthreads/ops/index_select.py](https://github.com/ZYX223/FlagGems/blob/770c5b6007c2a7f0ec9caaae14b9c9a9fb85fd12/src/flag_gems/runtime/backend/_mthreads/ops/index_select.py)|

表中包含官方基线和关联文件。源码路径不能单独证明运行时派发。完整来源及哈希见[逐项清单](operators.csv)。[返回目录](README.md)
