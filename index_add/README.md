# index_add

优先核对原地与非原地累加，共用一次分组实现。910C 模型侧 local_index_add 见 gather_concat。


[总表](../README.md) · [固定版本与 SHA256](../sources.csv)

|来源|本目录源码|完整版本中的文件|
|---|---|---|
|910c-infer|[src/flag_gems/runtime/backend/_ascend/ops/index_add.py](src/flag_gems/runtime/backend/_ascend/ops/index_add.py)|[src/flag_gems/runtime/backend/_ascend/ops/index_add.py](https://github.com/ZYX223/FlagGems/blob/bff4b92e366f79a61daf6a791dd1dc0476b76aac/src/flag_gems/runtime/backend/_ascend/ops/index_add.py)|
|bw1101-infer|[src/flag_gems/runtime/backend/_hygon/ops/index_add.py](src/flag_gems/runtime/backend/_hygon/ops/index_add.py)|[src/flag_gems/runtime/backend/_hygon/ops/index_add.py](https://github.com/ZYX223/FlagGems/blob/e566b65d7c45cd5ededdbf38a7420bcefa91c3fc/src/flag_gems/runtime/backend/_hygon/ops/index_add.py)|
|c550-infer|[src/flag_gems/runtime/backend/_metax/ops/index_add.py](src/flag_gems/runtime/backend/_metax/ops/index_add.py)|[src/flag_gems/runtime/backend/_metax/ops/index_add.py](https://github.com/ZYX223/FlagGems/blob/f2ee0bbaaa959adfce55a5cba5d7f9ab79b7fa6c/src/flag_gems/runtime/backend/_metax/ops/index_add.py)|
|s5000-infer|[variants/s5000-infer/src/flag_gems/runtime/backend/_mthreads/ops/index_add.py](variants/s5000-infer/src/flag_gems/runtime/backend/_mthreads/ops/index_add.py)|[src/flag_gems/runtime/backend/_mthreads/ops/index_add.py](https://github.com/ZYX223/FlagGems/blob/3e5eb5bca62978697775792c7127a4d22d5fb7cc/src/flag_gems/runtime/backend/_mthreads/ops/index_add.py)|
|s5000-train|[src/flag_gems/runtime/backend/_mthreads/ops/grouped_index_accumulate.py](src/flag_gems/runtime/backend/_mthreads/ops/grouped_index_accumulate.py)|[src/flag_gems/runtime/backend/_mthreads/ops/grouped_index_accumulate.py](https://github.com/ZYX223/FlagGems/blob/770c5b6007c2a7f0ec9caaae14b9c9a9fb85fd12/src/flag_gems/runtime/backend/_mthreads/ops/grouped_index_accumulate.py)|
|s5000-train|[variants/s5000-train/src/flag_gems/runtime/backend/_mthreads/ops/index_add.py](variants/s5000-train/src/flag_gems/runtime/backend/_mthreads/ops/index_add.py)|[src/flag_gems/runtime/backend/_mthreads/ops/index_add.py](https://github.com/ZYX223/FlagGems/blob/770c5b6007c2a7f0ec9caaae14b9c9a9fb85fd12/src/flag_gems/runtime/backend/_mthreads/ops/index_add.py)|
