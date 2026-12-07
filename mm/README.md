# mm

独立训练矩阵乘法。共用分块、舍入、写回只提一次。原生分流留模型侧。


[总表](../README.md) · [固定版本与 SHA256](../sources.csv)

|来源|本目录源码|完整版本中的文件|
|---|---|---|
|810e-train|[src/flag_gems/ops/mm.py](src/flag_gems/ops/mm.py)|[src/flag_gems/ops/mm.py](https://github.com/ZYX223/FlagGems/blob/1cd6908599675dbd4db00a50be14c74c1d9f9ec8/src/flag_gems/ops/mm.py)|
|910c-train|[variants/910c-train/src/flag_gems/runtime/backend/_ascend/ops/mm.py](variants/910c-train/src/flag_gems/runtime/backend/_ascend/ops/mm.py)|[src/flag_gems/runtime/backend/_ascend/ops/mm.py](https://github.com/ZYX223/FlagGems/blob/0ef061d4bfe745798041794a985cba0991c78717/src/flag_gems/runtime/backend/_ascend/ops/mm.py)|
|910c-v16-hybrid-mm|[variants/910c-v16-hybrid-mm/src/flag_gems/runtime/backend/_ascend/ops/mm.py](variants/910c-v16-hybrid-mm/src/flag_gems/runtime/backend/_ascend/ops/mm.py)|[src/flag_gems/runtime/backend/_ascend/ops/mm.py](https://github.com/ZYX223/FlagGems/blob/17acb8102616d681c376e8ba8f8622d500720f46/src/flag_gems/runtime/backend/_ascend/ops/mm.py)|
|bw1101-train|[src/flag_gems/runtime/backend/_hygon/ops/mm.py](src/flag_gems/runtime/backend/_hygon/ops/mm.py)|[src/flag_gems/runtime/backend/_hygon/ops/mm.py](https://github.com/ZYX223/FlagGems/blob/970217ef88f440020eddd9848238ed1a805b65e1/src/flag_gems/runtime/backend/_hygon/ops/mm.py)|
|c550-train|[src/flag_gems/runtime/backend/_metax/ops/mm.py](src/flag_gems/runtime/backend/_metax/ops/mm.py)|[src/flag_gems/runtime/backend/_metax/ops/mm.py](https://github.com/ZYX223/FlagGems/blob/ccd46c13b900e7c9acf70bf66546b331cf04eeb1/src/flag_gems/runtime/backend/_metax/ops/mm.py)|
|s5000-0e8|[variants/s5000-0e8/src/flag_gems/runtime/backend/_mthreads/ops/mm.py](variants/s5000-0e8/src/flag_gems/runtime/backend/_mthreads/ops/mm.py)|[src/flag_gems/runtime/backend/_mthreads/ops/mm.py](https://github.com/ZYX223/FlagGems/blob/7c60d8e726863d3681983edafda1d19ec7d0144d/src/flag_gems/runtime/backend/_mthreads/ops/mm.py)|
|s5000-train|[variants/s5000-train/src/flag_gems/runtime/backend/_mthreads/ops/mm.py](variants/s5000-train/src/flag_gems/runtime/backend/_mthreads/ops/mm.py)|[src/flag_gems/runtime/backend/_mthreads/ops/mm.py](https://github.com/ZYX223/FlagGems/blob/770c5b6007c2a7f0ec9caaae14b9c9a9fb85fd12/src/flag_gems/runtime/backend/_mthreads/ops/mm.py)|
