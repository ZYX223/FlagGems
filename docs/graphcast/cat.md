# cat · 连续行与跨步拼接

验证不同拼接维度、非连续源、空输入、尾块、out 和反向。海光模型特定的拼接与舍入融合单独维护。

[tests/test_cat.py](https://github.com/flagos-ai/FlagGems/blob/9fa2c144ca70d2981e576eb6dd51a9675e478f00/tests/test_cat.py) · [benchmark/test_cat.py](https://github.com/flagos-ai/FlagGems/blob/9fa2c144ca70d2981e576eb6dd51a9675e478f00/benchmark/test_cat.py)

|配置|范围|算子入口|固定源码|
|---|---|---|
|810e inference|默认|cat|[ops/cat.py](https://github.com/ZYX223/FlagGems/blob/a7fff12a625a4d03ff73f01679da6ffb0cd5e62a/src/flag_gems/ops/cat.py)|
|810e-clip-six|默认|cat|[ops/cat.py](https://github.com/ZYX223/FlagGems/blob/1cd6908599675dbd4db00a50be14c74c1d9f9ec8/src/flag_gems/ops/cat.py)|
|910c inference|默认|cat|[runtime/backend/_ascend/ops/cat.py](https://github.com/ZYX223/FlagGems/blob/bff4b92e366f79a61daf6a791dd1dc0476b76aac/src/flag_gems/runtime/backend/_ascend/ops/cat.py)|
|910c-source-mm|默认|cat|[runtime/backend/_ascend/ops/cat.py](https://github.com/ZYX223/FlagGems/blob/0ef061d4bfe745798041794a985cba0991c78717/src/flag_gems/runtime/backend/_ascend/ops/cat.py)|
|910c-v16-hybrid-mm|对照|cat|[runtime/backend/_ascend/ops/cat.py](https://github.com/ZYX223/FlagGems/blob/17acb8102616d681c376e8ba8f8622d500720f46/src/flag_gems/runtime/backend/_ascend/ops/cat.py)|
|bw1101 inference|默认|cat|[ops/cat.py](https://github.com/ZYX223/FlagGems/blob/e566b65d7c45cd5ededdbf38a7420bcefa91c3fc/src/flag_gems/ops/cat.py)|
|bw1101-mm-full-store|对照|cat|[ops/cat.py](https://github.com/ZYX223/FlagGems/blob/970217ef88f440020eddd9848238ed1a805b65e1/src/flag_gems/ops/cat.py)|
|bw1101-native-dw|默认|cat|[ops/cat.py](https://github.com/ZYX223/FlagGems/blob/970217ef88f440020eddd9848238ed1a805b65e1/src/flag_gems/ops/cat.py)|
|c550 inference|默认|cat|[ops/cat.py](https://github.com/ZYX223/FlagGems/blob/f2ee0bbaaa959adfce55a5cba5d7f9ab79b7fa6c/src/flag_gems/ops/cat.py)|
|c550-c03e|默认|cat|[ops/cat.py](https://github.com/ZYX223/FlagGems/blob/ccd46c13b900e7c9acf70bf66546b331cf04eeb1/src/flag_gems/ops/cat.py)|
|s5000 inference|默认|cat|[ops/cat.py](https://github.com/ZYX223/FlagGems/blob/3e5eb5bca62978697775792c7127a4d22d5fb7cc/src/flag_gems/ops/cat.py)|
|s5000-0e8|对照|cat|[ops/cat.py](https://github.com/ZYX223/FlagGems/blob/7c60d8e726863d3681983edafda1d19ec7d0144d/src/flag_gems/ops/cat.py)|
|s5000-dual80-ln|默认|cat|[ops/cat.py](https://github.com/ZYX223/FlagGems/blob/770c5b6007c2a7f0ec9caaae14b9c9a9fb85fd12/src/flag_gems/ops/cat.py)|

表中包含官方基线和关联文件。源码路径不能单独证明运行时派发。完整来源及哈希见[逐项清单](operators.csv)。[返回目录](README.md)
