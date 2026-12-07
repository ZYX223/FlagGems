# GraphCast · FlagGems 算子与复现版本

**本地复现请使用[多平台算子源码分支](https://github.com/ZYX223/FlagGems/tree/f00f25c48a4e2b5102349642a3cd11bae3409b2f)。** 该分支按算子整理公共实现和厂商实现，保留 12 个运行版本的 Git 对象。完整克隆这一条分支后，将仓库路径传给 GraphCast 的 `--reproduction-repo`。H100 参考使用 Native。

本地已从远端单分支克隆，离线导出 8 套训练和 5 套推理配置，逐项核对 37,380 个文件记录，并检查对应启动命令的 `--dry-run` 选择。推理使用 smoke 检查版本选择。未启动设备，模型 worker 和数据仍需另备。修改展示目录不改变锁定版本。

## 多平台候选

目前可单独检出的整合候选有两项，各自基于官方代码独立开发。历史复现锁保持不变。

|候选|共用与平台差异|验证范围|
|---|---|---|
|[IndexSelect](index_select.md)|C550、BW1101、810E 共用行读取，910C、S5000 保留专用路径|已有部分设备对照，S5000 部分形状退化，910C 和 810E 待补|
|[AddAddSiLU](fusion.md#多平台候选)|海光和摩尔线程共用推理主核，昇腾调整分块和除法|本地模拟，待设备正确性、派发和性能对照|

## 其他算子

下表链接指向历史源码或官方实现。仍需逐项提取可复用改动，尚未整合成上述形式的独立候选。

|安排|源码与对照|提交范围|
|---|---|---|
|优先|[IndexAdd](index_add.md)、[IndexPut](index_put.md)|优先对齐 IndexAdd 与原地接口。仅在索引和累加语义一致时复用分组归约，IndexPut 覆盖写、负索引和广播独立验证|
|分别整理|[Cat](cat.md)、[SiLU](silu.md)|S5000 跨步拼接与 SiLU 反向各自有独立调用|
|矩阵|[MM](mm.md)、[AddMM](addmm.md)|对照舍入、分块和累加顺序，共用部分只提交一次。偏置和输出激活随 AddMM 评估，模型特定的原生 dW 分流留在模型侧|
|融合评估|[双索引加法与激活](https://github.com/ZYX223/FlagGems/tree/f00f25c48a4e2b5102349642a3cd11bae3409b2f/gather_gather_add_silu)、[双索引拼接](https://github.com/ZYX223/FlagGems/tree/f00f25c48a4e2b5102349642a3cd11bae3409b2f/gather_concat)|推理激活与训练拼接分别验证|
|先核差异|[Pow](pow.md)、[Foreach](foreach.md)、[Mul](mul.md)、[Add](add.md)|按实际独立调用决定是否提交|
|复用官方|[LayerNorm](layernorm.md)|反向 #4916、残差融合 #4930 已合入，切换前核对平台差异|
|保留项目|[Cat 与舍入](https://github.com/ZYX223/FlagGems/tree/f00f25c48a4e2b5102349642a3cd11bae3409b2f/cat_rne)、[激活与打包](https://github.com/ZYX223/FlagGems/tree/f00f25c48a4e2b5102349642a3cd11bae3409b2f/packed_mlp)|保留模型作用域及平台精度约束|

复现分支保存历史实现及依赖，不能直接整分支合入上游。提交时从官方主线提取单项差异，补正确性、实际派发和性能对照。

## 训推融合

[融合算子、设备记录与提交建议](fusion.md) 单列跨算子优化。910C 模型侧源码另有独立归档，不改变下方 12 个 FlagGems 版本。

## 固定源码

13 套配置共用 12 个提交。BW1101 两套训练的 FlagGems 相同，模型侧 dW 路由不同。S5000 0e8 和 910C V16 单列为对照。810E 训推分开。各提交保留原仓库目录和版本身份。早期提交说明中的本地审查状态属于当时记录。

|复现分支|固定提交|
|---|---|
|[zyx/graphcast-repro/810e-infer](https://github.com/ZYX223/FlagGems/tree/a7fff12a625a4d03ff73f01679da6ffb0cd5e62a)|a7fff12a625a4d03ff73f01679da6ffb0cd5e62a|
|[zyx/graphcast-repro/810e-train](https://github.com/ZYX223/FlagGems/tree/1cd6908599675dbd4db00a50be14c74c1d9f9ec8)|1cd6908599675dbd4db00a50be14c74c1d9f9ec8|
|[zyx/graphcast-repro/910c-infer](https://github.com/ZYX223/FlagGems/tree/bff4b92e366f79a61daf6a791dd1dc0476b76aac)|bff4b92e366f79a61daf6a791dd1dc0476b76aac|
|[zyx/graphcast-repro/910c-train](https://github.com/ZYX223/FlagGems/tree/0ef061d4bfe745798041794a985cba0991c78717)|0ef061d4bfe745798041794a985cba0991c78717|
|[zyx/graphcast-repro/910c-v16-hybrid-mm](https://github.com/ZYX223/FlagGems/tree/17acb8102616d681c376e8ba8f8622d500720f46)|17acb8102616d681c376e8ba8f8622d500720f46|
|[zyx/graphcast-repro/bw1101-infer](https://github.com/ZYX223/FlagGems/tree/e566b65d7c45cd5ededdbf38a7420bcefa91c3fc)|e566b65d7c45cd5ededdbf38a7420bcefa91c3fc|
|[zyx/graphcast-repro/bw1101-train](https://github.com/ZYX223/FlagGems/tree/970217ef88f440020eddd9848238ed1a805b65e1)|970217ef88f440020eddd9848238ed1a805b65e1|
|[zyx/graphcast-repro/c550-infer](https://github.com/ZYX223/FlagGems/tree/f2ee0bbaaa959adfce55a5cba5d7f9ab79b7fa6c)|f2ee0bbaaa959adfce55a5cba5d7f9ab79b7fa6c|
|[zyx/graphcast-repro/c550-train](https://github.com/ZYX223/FlagGems/tree/ccd46c13b900e7c9acf70bf66546b331cf04eeb1)|ccd46c13b900e7c9acf70bf66546b331cf04eeb1|
|[zyx/graphcast-repro/s5000-0e8](https://github.com/ZYX223/FlagGems/tree/7c60d8e726863d3681983edafda1d19ec7d0144d)|7c60d8e726863d3681983edafda1d19ec7d0144d|
|[zyx/graphcast-repro/s5000-infer](https://github.com/ZYX223/FlagGems/tree/3e5eb5bca62978697775792c7127a4d22d5fb7cc)|3e5eb5bca62978697775792c7127a4d22d5fb7cc|
|[zyx/graphcast-repro/s5000-train](https://github.com/ZYX223/FlagGems/tree/770c5b6007c2a7f0ec9caaae14b9c9a9fb85fd12)|770c5b6007c2a7f0ec9caaae14b9c9a9fb85fd12|

例如，在新目录检出 C550 训练源码。

```bash
git clone --branch zyx/graphcast-repro/c550-train https://github.com/ZYX223/FlagGems.git FlagGems-c550
cd FlagGems-c550
git checkout --detach ccd46c13b900e7c9acf70bf66546b331cf04eeb1
git rev-parse HEAD
```

已有匹配 GraphCast 版本锁的用户可将完整克隆传给准备入口的 `--reproduction-repo`。浅克隆单分支时其他提交可能缺失。执行前核对实际导入路径。模型适配、数据、检查点、设备环境和独立 worker 包另行准备。本目录只交付 FlagGems 算子源码。

## 来源和适用范围

[逐项清单](operators.csv) 含固定文件链接、SHA256 和原始来源或同内容副本。对照主线为 [9fa2c144](https://github.com/flagos-ai/FlagGems/tree/9fa2c144ca70d2981e576eb6dd51a9675e478f00)。训练及 810E 推理以 v5.4.0 为底版，其余推理以 v5.3.5 为底版。历史来源可能需要权限，FlagGems 文件可从本 Fork 的固定提交取得。模型侧适配单独标识。C550 LayerNorm 文件由原前向与官方反向组合，复现以文件哈希为准。

保留 FlagOS Contributors 及各文件原始版权和许可。项目修改按仓库 [Apache-2.0](../../LICENSE) 分发。项目复现版本包含相对官方底版修改的文件，见[变更清单](changes.csv)。感谢 [YUANXIGUREN/FlagGems](https://github.com/YUANXIGUREN/FlagGems/tree/0518e51f320e1fde35e88246eff91a06e9d6698a) 的训推适配，以及 GraphCast 维护者的移植和调优工作。模型专属融合、原生分流和裁剪编排保留在模型侧。
