# add_add_silu

优先融合。910C、BW1101 有推理记录。公共入口分步调用，专用内核保留有序加法。S5000 同名实现仅供对照。


[总表](../README.md) · [固定版本与 SHA256](../sources.csv)

|来源|本目录源码|完整版本中的文件|
|---|---|---|
|910c-infer|[src/flag_gems/runtime/backend/_ascend/fused/add_add_silu.py](src/flag_gems/runtime/backend/_ascend/fused/add_add_silu.py)|[src/flag_gems/runtime/backend/_ascend/fused/add_add_silu.py](https://github.com/ZYX223/FlagGems/blob/bff4b92e366f79a61daf6a791dd1dc0476b76aac/src/flag_gems/runtime/backend/_ascend/fused/add_add_silu.py)|
|910c-infer|[src/flag_gems/fused/add_add_silu.py](src/flag_gems/fused/add_add_silu.py)|[src/flag_gems/fused/add_add_silu.py](https://github.com/ZYX223/FlagGems/blob/bff4b92e366f79a61daf6a791dd1dc0476b76aac/src/flag_gems/fused/add_add_silu.py)|
|bw1101-infer|[src/flag_gems/runtime/backend/_hygon/fused/add_add_silu.py](src/flag_gems/runtime/backend/_hygon/fused/add_add_silu.py)|[src/flag_gems/runtime/backend/_hygon/fused/add_add_silu.py](https://github.com/ZYX223/FlagGems/blob/e566b65d7c45cd5ededdbf38a7420bcefa91c3fc/src/flag_gems/runtime/backend/_hygon/fused/add_add_silu.py)|
|bw1101-infer|[src/flag_gems/fused/add_add_silu.py](src/flag_gems/fused/add_add_silu.py)|[src/flag_gems/fused/add_add_silu.py](https://github.com/ZYX223/FlagGems/blob/e566b65d7c45cd5ededdbf38a7420bcefa91c3fc/src/flag_gems/fused/add_add_silu.py)|
|s5000-infer|[src/flag_gems/fused/add_add_silu.py](src/flag_gems/fused/add_add_silu.py)|[src/flag_gems/fused/add_add_silu.py](https://github.com/ZYX223/FlagGems/blob/3e5eb5bca62978697775792c7127a4d22d5fb7cc/src/flag_gems/fused/add_add_silu.py)|
|s5000-infer|[src/flag_gems/runtime/backend/_mthreads/fused/add_add_silu.py](src/flag_gems/runtime/backend/_mthreads/fused/add_add_silu.py)|[src/flag_gems/runtime/backend/_mthreads/fused/add_add_silu.py](https://github.com/ZYX223/FlagGems/blob/3e5eb5bca62978697775792c7127a4d22d5fb7cc/src/flag_gems/runtime/backend/_mthreads/fused/add_add_silu.py)|
