# GraphCast · FlagGems 算子与复现版本

按算子查看源码和上游进展。每个链接固定到提交。当前分支只维护索引，运行时请切换到下方对应的源码提交。H100 参考使用 Native。

|阶段|算子|范围|
|---|---|---|
|Merged|[layernorm](layernorm.md)|LayerNorm backward|
|Candidate|[index_select](index_select.md)|按行读取|
|P0|[index_add](index_add.md)|连续特征与重复索引累加|
|P1|[index_put](index_put.md)|重复索引与分段累加|
|P1|[mm](mm.md)|训练矩阵乘法与分块写回|
|P1|[addmm](addmm.md)|训推矩阵乘加与舍入优化|
|P2|[cat](cat.md)|连续行与跨步拼接|
|P2|[silu](silu.md)|连续激活与反向|
|P2|[pow](pow.md)|小整数幂|
|P2|[foreach](foreach.md)|优化器批量张量更新|
|P2|[mul](mul.md)|矩形广播乘法|
|P2|[add](add.md)|广播加法与原地语义|

P0–P2 表示准备顺序。复现分支保存历史实现及依赖，不能直接整分支合入上游。提交时从官方主线提取单项差异，补正确性、实际派发和性能对照。比较 PyTorch、官方与候选，分开记录官方输入和模型补充输入。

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
