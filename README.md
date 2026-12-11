# GraphCast 训练与推理算子源码

本分支按拟提交范围集中展示项目差异，直接打开目录即可阅读 Python 源码。每份文件保持原字节，同内容只存一份。目录表逐行链接到对应固定提交。同路径存在多个版本时放在 variants 下，以清单中的提交为准。IndexSelect 的主路径保留现有候选。

[完整运行版本与配置](https://github.com/ZYX223/FlagGems/tree/zyx/graphcast-operators/docs/graphcast) · [融合设备记录](https://github.com/ZYX223/FlagGems/blob/3d0ae9dcbe344437affdaf61d3e59ad69debcb0c/docs/graphcast/fusion.md) · [来源清单](sources.csv) · [官方对照](https://github.com/flagos-ai/FlagGems/tree/9042dad90e73c2fa57d4f79ab7589528c7177bdc)

本目录用于代码审阅。不同提交依赖各自的导出、配置、调用方和运行环境。复现请检出对应完整提交，勿直接安装本目录或批量覆盖官方源码。文件出现只说明有该实现。实际派发、性能和上游合并状态分别核对。

## 本地训推复现

本分支的 Git 历史包含 13 个已发布的完整源码提交，另关联 IndexSelect 候选和 910C 模型侧归档。普通单分支克隆即可取到全部对象。不要用浅克隆或网页 ZIP。目录按算子分组，组内沿用 src/flag_gems/ops、fused 和 runtime/backend/_厂商 的原始路径。路径表示原文件位置，平台适用范围看各组来源表。

1. 克隆本分支并验证。已有完整 Fork 可直接使用对应本地仓库路径。

```bash
git clone --single-branch -b zyx/graphcast-operator-sources https://github.com/ZYX223/FlagGems.git FlagGems-sources
export GEMS_REPO="$(cd FlagGems-sources && pwd)"
python3 "$GEMS_REPO/verify.py" "$GEMS_REPO"
```

2. 在具有版本锁和 scripts/prepare.sh 的 GraphCast 模型目录下执行。以下为 C550 示例，输出目录必须全新。

```bash
bash scripts/prepare.sh train --platform c550 --offline --reproduction-repo "$GEMS_REPO" --flaggems-source-root "$PWD/runtime/c550-train"
bash scripts/prepare.sh infer --platform c550 --smoke --offline --reproduction-repo "$GEMS_REPO" --flaggems-source-root "$PWD/runtime/c550-infer"
```

3. 将两个输出目录分别填入机器设置的 training_flaggems_source_root 和 inference_flaggems_source_root。沿用原 train.sh / infer.sh。准备工具按本地 GraphCast 配置读取固定 Git 对象，逐文件校验后输出完整源码。它不会读取本分支的工作区改动，也不会自动切换候选。要采用新候选，另建版本并在模型端更新对应锁和派发证据。

[配置与提交对应表](reproduction.json)只供核对。实际选择由 GraphCast 端的 configs/flaggems/sources/reproduction.json 决定。五平台有 9 套训练和 5 套推理锁。BW1101 两套训练共用 FlagGems 提交。BW1101、910C V16 的模型 worker、硬件环境、输入和权重需要另备。H100 Native 不经过本仓库。此分支不能直接向官方发起合并。

## S5000 Matrix90 训练

在 [sources.csv](sources.csv) 中筛选 `source = s5000-matrix90`。50 条记录按源码文件去重，包含 [52 个配置名称](https://github.com/ZYX223/ai4s_graphcast/blob/88a600dc7c3bfa557c46dee170ddfb563dab0877/ai4s/graphcast/configs/flaggems/training/s5000_dual80_ln_training.yaml) 的入口，以及它们引用的通用实现和共用内核。每行的 `file` 可直接打开 Fork 固定提交中的原文件，`sha256` 与[模型仓库的逐文件锁](https://github.com/ZYX223/ai4s_graphcast/blob/88a600dc7c3bfa557c46dee170ddfb563dab0877/ai4s/graphcast/configs/flaggems/locks/training/s5000-matrix90.json) 对应。

- MM 和 AddMM 的分流见 [\_matrix.py](https://github.com/ZYX223/FlagGems/blob/f10fcd867b526c791047718b3b8bdb63ddbe853d/src/flag_gems/runtime/backend/_mthreads/ops/_matrix.py)。[\_tf32.py](https://github.com/ZYX223/FlagGems/blob/f10fcd867b526c791047718b3b8bdb63ddbe853d/src/flag_gems/runtime/backend/_mthreads/ops/_tf32.py) 包含矩阵乘加偏置、权重梯度的分段计算及归并。特定形状走 TorchMUSA 原生分支。
- [IndexAdd](https://github.com/ZYX223/FlagGems/blob/f10fcd867b526c791047718b3b8bdb63ddbe853d/src/flag_gems/runtime/backend/_mthreads/ops/index_add.py) 和 [IndexPut](https://github.com/ZYX223/FlagGems/blob/f10fcd867b526c791047718b3b8bdb63ddbe853d/src/flag_gems/runtime/backend/_mthreads/ops/index_put.py) 共用[分组累加](https://github.com/ZYX223/FlagGems/blob/f10fcd867b526c791047718b3b8bdb63ddbe853d/src/flag_gems/runtime/backend/_mthreads/ops/grouped_index_accumulate.py)。[foreach.py](https://github.com/ZYX223/FlagGems/blob/f10fcd867b526c791047718b3b8bdb63ddbe853d/src/flag_gems/runtime/backend/_mthreads/ops/foreach.py) 提供八个批量更新或梯度处理入口。
- 模型的 [Matrix90 算子配置](https://github.com/ZYX223/ai4s_graphcast/blob/88a600dc7c3bfa557c46dee170ddfb563dab0877/ai4s/graphcast/configs/flaggems/training/s5000_matrix90.json) 单列六个绑定入口及其 SHA-256。实际接管率以设备记录为准。S5000 推理使用独立版本，在清单中筛选 `s5000-infer`。

## 优先准备

- [index_add](index_add/) · 优先核对原地与非原地累加，共用一次分组实现。910C 模型侧 local_index_add 见 gather_concat。
- [add_add_silu](add_add_silu/) · 优先融合。910C、BW1101 有推理记录。公共入口分步调用，专用内核保留有序加法。S5000 同名实现仅供对照。

## 独立候选与共用实现

- [index_select](index_select/) · 保留[五平台候选及测试](https://github.com/ZYX223/FlagGems/tree/a40f478510537aff09dba4f242978f3ca19aed39)。候选目录与历史版本分开。
- [cat](cat/) · 保留独立跨步拼接。S5000 训练五步较上一版降低 2.70%，还要对照当前官方。
- [silu](silu/) · 保留独立反向。S5000 训练五步较上一版降低 5.36%。单独核对快速除法与极值。
- [mm](mm/) · 独立训练矩阵乘法。共用分块、舍入、写回只提一次。原生分流留模型侧。
- [addmm](addmm/) · 普通 AddMM 与输出 SiLU 一起评估。910C、BW1101 的历史混合计时需要拆开。输入激活打包见 packed_mlp。

## 先评估再决定提交范围

- [gather_gather_add_silu](gather_gather_add_silu/) · 海光推理。两次索引读取后依次相加并激活。与仅融合加法激活的实现比较。
- [gather_concat](gather_concat/) · 910C V16 模型侧源码。按特征拼接，包含一阶反向及独立 local_index_add。图拓扑缓存留模型侧。
- [index_put](index_put/) · 与 index_add 复用分组累加。覆盖写入、广播或前缀累加若有独立改动再拆分。
- [pow](pow/) · 先核实际指数、类型与官方差异。
- [foreach](foreach/) · S5000 按实际重载评估共用批处理。训练梯度裁剪编排留在模型侧。
- [add](add/) · 仅评估独立广播和原地写回。两次加法接激活另见 add_add_silu。
- [mul](mul/) · 910C 推理优先复用官方。训练矩形广播按实际布局评估，关联除法见同目录。

## 保留对照或复用官方

- [cat_rne](cat_rne/) · 海光训练同时写原值和舍入副本。保留在项目，模型控制生存期，后续 AddMM 另行执行。
- [packed_mlp](packed_mlp/) · S5000 推理两种激活与打包共用一项。后续矩阵单独执行，暂留项目。
- [post_layer_norm_residual](post_layer_norm_residual/) · 优先复用[官方 #4930](https://github.com/flagos-ai/FlagGems/pull/4930)。保留旧实现用于对照。
- [shared](shared/) · 跨算子辅助文件。按原版本使用，不单独计划 PR。

LayerNorm backward 已合入 [#4916](https://github.com/flagos-ai/FlagGems/pull/4916)，沿用[原版本记录](https://github.com/ZYX223/FlagGems/blob/96ad1f3eacbb8a0d154a48311941530c9a60e7bd/docs/graphcast/layernorm.md)。准备上游改动时从最新官方主线单独提取，补正确性、设备派发、回退和性能证据。不要直接将本归档分支合入主线。

## 校验与来源

在完整克隆中运行 `python3 verify.py` 检查文件及清单。固定链接从本地 Git 历史读取原始字节。可加一个包含固定提交的本地 FlagGems Git 仓库路径，逐项对比原始 Git 对象。单分支浅克隆可能缺少这些提交。910C 模型源码的原始出处见[归档说明](https://github.com/ZYX223/FlagGems/blob/02f291c6771aacbfab3965f579083f7916f5eab3/docs/graphcast/README.md)。

保留原文件版权与许可。项目改动沿用 [Apache-2.0](LICENSE)。感谢 FlagOS Contributors、YUANXIGUREN 及 GraphCast 各平台贡献者。更多上游出处见[原始清单](https://github.com/ZYX223/FlagGems/blob/96ad1f3eacbb8a0d154a48311941530c9a60e7bd/docs/graphcast/operators.csv)。
