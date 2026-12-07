# GraphCast 训推融合算子

以实际运行过的实现为移植起点。复现使用下方固定提交。准备 PR 时从官方主线单独提取一个可复用操作，保留模型调用和历史配置作为对照。这里没有更改默认派发。

## 多平台候选

[公共实现](https://github.com/ZYX223/FlagGems/blob/3384d87195b111596dce785a2d7952f2706d0bb6/src/flag_gems/fused/add_add_silu.py) · [昇腾适配](https://github.com/ZYX223/FlagGems/blob/3384d87195b111596dce785a2d7952f2706d0bb6/src/flag_gems/runtime/backend/_ascend/ops/add_add_silu.py) · [设备测试](https://github.com/ZYX223/FlagGems/blob/3384d87195b111596dce785a2d7952f2706d0bb6/tests/test_add_add_silu.py) · [PyTorch 对照基准](https://github.com/ZYX223/FlagGems/blob/3384d87195b111596dce785a2d7952f2706d0bb6/benchmark/test_add_add_silu.py)

检出 Fork 的 `zyx/add-add-silu` 固定提交 `3384d871`，从包顶层显式调用 `flag_gems.add_add_silu(x, a, b)`。按顺序计算 `SiLU((x + a) + b)`。同形连续 FP32 走公共内核，昇腾保留专用分块与除法。其他支持的布局和广播组合两次 Add 和一次 SiLU。需要梯度时拒绝。没有自动改写模型图。

本地只核对源码、接口和 CPU 模拟结果。按目标平台准备环境并确认导入该提交后，分别执行以下命令。下表耗时来自历史实现，不能作为候选实测。

```bash
python -m pytest tests/test_add_add_silu.py
python -m pytest benchmark/test_add_add_silu.py -s
```

## 推理

[历史工作簿](https://github.com/ZYX223/ai4s_graphcast/blob/176ae07bacbe6b3a28fb6b573f512f526ec71d0f/docs/graphcast-operators-and-coverage-20261023.xlsx) 的“推理总览”给出 40 步设备累计时间，单位 ms。这些数字只能定位实际执行过的路径。计算节省量还需要同输入的未融合对照。不同平台的形状、次数不同。不要把同一内核的时间重复分给多个算子。

|计算|历史设备记录|源码与处理建议|
|---|---|---|
|按原顺序计算 SiLU((x + a) + b)|910C 2807.73，BW1101 8.44|优先整理一个跨平台 PR。[公共组合](https://github.com/ZYX223/FlagGems/blob/bff4b92e366f79a61daf6a791dd1dc0476b76aac/src/flag_gems/fused/add_add_silu.py)、[昇腾](https://github.com/ZYX223/FlagGems/blob/bff4b92e366f79a61daf6a791dd1dc0476b76aac/src/flag_gems/runtime/backend/_ascend/fused/add_add_silu.py)、[海光](https://github.com/ZYX223/FlagGems/blob/e566b65d7c45cd5ededdbf38a7420bcefa91c3fc/src/flag_gems/runtime/backend/_hygon/fused/add_add_silu.py)。公共实现逐项调用。连续 FP32 推理有专用内核。S5000 也有同名源码，表中打包路径另列。|
|两次索引读取、两次加法、SiLU|BW1101 1753.79|[海光实现](https://github.com/ZYX223/FlagGems/blob/e566b65d7c45cd5ededdbf38a7420bcefa91c3fc/src/flag_gems/runtime/backend/_hygon/fused/gather_gather_add_silu.py)。输出是激活后的边特征。当前仅推理，先验证索引边界和通用图形状。|
|LayerNorm(x) + residual|S5000 493.94，BW1101 692.74|[官方已有同语义接口](https://github.com/flagos-ai/FlagGems/blob/9fa2c144ca70d2981e576eb6dd51a9675e478f00/src/flag_gems/fused/post_layer_norm_residual.py)。先对照[摩尔线程](https://github.com/ZYX223/FlagGems/blob/3e5eb5bca62978697775792c7127a4d22d5fb7cc/src/flag_gems/runtime/backend/_mthreads/fused/post_layernorm_residual.py)和[海光](https://github.com/ZYX223/FlagGems/blob/e566b65d7c45cd5ededdbf38a7420bcefa91c3fc/src/flag_gems/runtime/backend/_hygon/fused/post_layernorm_residual.py)，仅提交有收益的差异。与先加残差再归一化的语义不同。|
|AddMM 后接 SiLU|910C、BW1101 的计时混有普通 AddMM|[昇腾](https://github.com/ZYX223/FlagGems/blob/bff4b92e366f79a61daf6a791dd1dc0476b76aac/src/flag_gems/runtime/backend/_ascend/ops/addmm.py#L421)、[海光](https://github.com/ZYX223/FlagGems/blob/e566b65d7c45cd5ededdbf38a7420bcefa91c3fc/src/flag_gems/runtime/backend/_hygon/ops/addmm.py#L438)。先拆分计时，再决定是否作为 AddMM 输出阶段优化。|
|SiLU 后舍入并打包，另有先做两次加法的变体|S5000 分别为 849.13 和 1990.92|[两种打包内核](https://github.com/ZYX223/FlagGems/blob/3e5eb5bca62978697775792c7127a4d22d5fb7cc/src/flag_gems/runtime/backend/_mthreads/fused/packed_mlp.py)。后续 AddMM 单独执行。两种变体共用一个后端改动，检查舍入、溢出及回退。|

C550、810E 在这张表里没有单列上述融合。历史模型和当前模型可能采用不同调用路径。[模型调用](https://github.com/ZYX223/ai4s_graphcast/blob/176ae07bacbe6b3a28fb6b573f512f526ec71d0f/ai4s/graphcast/src/graphcast_compat/google_small.py#L724)仅对符合条件的节点更新提供残差融合开关。边更新还要消费归一化结果。源码存在、开关启用和设备命中需要分别核查。

## 训练

|路径|实现与边界|建议|
|---|---|---|
|BW1101 拼接同时生成原值和 RNE 舍入值|[cat_rne_pair](https://github.com/ZYX223/FlagGems/blob/970217ef88f440020eddd9848238ed1a805b65e1/src/flag_gems/runtime/backend/_hygon/ops/cat_rne_pair.py) 一次读取三份特征，写出两份结果。反向保留原值。后续 AddMM 核对张量身份、版本和布局后可消费舍入副本。|先留在 Fork。仅考虑提取双输出内核。模型侧限定边投影作用域、管理副本生命周期。需要单独核对峰值显存和反向梯度。|
|910C V16 两次 Gather 后与边特征拼接|[模型侧原始源码](https://github.com/ZYX223/FlagGems/blob/02f291c6771aacbfab3965f579083f7916f5eab3/docs/graphcast/graph_index_fusion_v10.py#L342)包含一阶反向。与海光推理的相加激活不同，输出为拼接特征。|可提取通用 GatherConcat。图拓扑缓存和模型调用保留在模型侧。验证重复、负数、跨步索引和原地修改后的缓存失效。|
|按索引分组累加|同一 910C 文件还有 local_index_add。[S5000](https://github.com/ZYX223/FlagGems/blob/770c5b6007c2a7f0ec9caaae14b9c9a9fb85fd12/src/flag_gems/runtime/backend/_mthreads/ops/grouped_index_accumulate.py)为索引累加提供后端实现。|归入 [IndexAdd](index_add.md) 和 [IndexPut](index_put.md) 的适用路径，避免重复立项。|

910C 归档只保留该文件，详见[来源和哈希](https://github.com/ZYX223/FlagGems/blob/02f291c6771aacbfab3965f579083f7916f5eab3/docs/graphcast/README.md)。海光需匹配原模型 worker 的 fusion_routing.py（SHA256 为 `07f4a099340e40e5c8899f926458893aff904303142d68bd83a5b505e1cab3d8`）。这两项均需额外的模型调用代码。归档位置不改变设备执行归属。

## 提交顺序

1. 先验证 AddAddSiLU 候选。对照 PyTorch 顺序表达式、原项目内核和候选，覆盖空输入、非连续、广播、梯度与回退。仅在有证据的后端启用专用路径。
2. 单独评估 GatherGatherAddSiLU 和 GatherConcat 的公共接口。分别验证推理和一阶反向。对残差归一化先测官方版本。
3. 对矩阵相关路径拆分设备计时，记录中间读写、精度及峰值显存。仅在目标形状和端到端均有收益时考虑切换模型配方。

每个候选从官方基线独立建分支，公共实现放在 src/flag_gems/fused，平台特化放在对应后端。补齐导出、元数据、正确性测试和 benchmark。记录实际导入提交、设备派发和回退。只有模型侧调用、派发与计时都核对后，才能更新复现版本。覆盖率沿用原有逻辑算子分母。
