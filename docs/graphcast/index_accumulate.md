# IndexAdd 与 IndexPut

[Fork 候选 ad531753](https://github.com/ZYX223/FlagGems/commit/ad531753f130da02953c76dae916f3dd572699d6) 基于[官方 04de2214](https://github.com/flagos-ai/FlagGems/tree/04de2214ce307bfe6a0983f4b9c7d09f6d402762)。历史 [IndexAdd](index_add.md) 和 [IndexPut](index_put.md) 复现锁不变。

|平台|IndexAdd / IndexAdd_ |IndexPut 系列|
|---|---|---|
|810E|沿用官方通用路径|沿用官方通用路径|
|C550|[选择分块](https://github.com/ZYX223/FlagGems/blob/ad531753f130da02953c76dae916f3dd572699d6/src/flag_gems/runtime/backend/_metax/ops/index_add.py)，保留原调优表|沿用官方|
|BW1101|沿用官方分块，增加有序三连索引归约|沿用官方|
|910C|沿用官方，包括 TensorView|仅补 [内部累加入口](https://github.com/ZYX223/FlagGems/blob/ad531753f130da02953c76dae916f3dd572699d6/src/flag_gems/runtime/backend/_ascend/ops/index_put.py#L371)|
|S5000|保留官方 BF16，补 FP32 跨步读取、三连及分组累加|内部入口与 IndexAdd 共用[分组累加](https://github.com/ZYX223/FlagGems/blob/ad531753f130da02953c76dae916f3dd572699d6/src/flag_gems/runtime/backend/_mthreads/ops/grouped_index_accumulate.py)|

## 复用依据

- 对照历史海光推理版本与官方代码，连续特征的三种内核及两个启动函数的 Python 语法树一致。将官方实现移到[公共模块](https://github.com/ZYX223/FlagGems/blob/ad531753f130da02953c76dae916f3dd572699d6/src/flag_gems/utils/index_add_suffix.py)，海光和 C550 直接引用。迁移前后这五个函数和体积计算函数逐项一致。两平台分别核对三组调优表，与各自历史推理配置一致。
- 810E 没有需要单独迁移的厂商实现。历史通用代码与新官方代码并非逐文件相同。910C 的官方 IndexAdd 已覆盖连续特征，保留新版边界检查、分块和 TensorView。
- 官方已提供通用 `_index_put_impl_`。910C 候选只在单整数索引、FP32、累加且满足设备、布局和安全条件时进入行或前缀累加内核。重复目标使用原子加法。其他情形回到官方通用入口。公开的 `index_put` 和 `index_put_` 保持原派发。
- [三连归约](https://github.com/ZYX223/FlagGems/blob/ad531753f130da02953c76dae916f3dd572699d6/src/flag_gems/utils/index_accumulate.py) 每次校验分组和目标严格递增，避免索引原地修改后复用过期信息。S5000 分组使用 FlagGems 排序和区间查找，未移植旧版按固定形状转原生的策略。额外校验、排序、同步和浮点累加顺序均需实机评估。

## 验证

抽取九个内核，经 Triton 3.7.1 CPU 解释器与 PyTorch 样例对照并生成 TTIR。未验证目标设备编译、真实派发、性能或 GraphCast 端到端。未提交官方 PR。

切到候选并确认实际导入路径后运行[测试](https://github.com/ZYX223/FlagGems/blob/ad531753f130da02953c76dae916f3dd572699d6/tests/test_index_accumulate.py)和[基准](https://github.com/ZYX223/FlagGems/blob/ad531753f130da02953c76dae916f3dd572699d6/benchmark/test_index_accumulate.py)。比较官方时用同一份新增基准和相同设备环境。

```bash
python -c 'import flag_gems as g; print(g.__file__, g.vendor_name, g.index_add_.__module__, g._index_put_impl_.__module__)'
python -m pytest tests/test_index_accumulate.py tests/test_index_add.py tests/test_index_put.py tests/test_index_put_impl_.py
python -m pytest benchmark/test_index_accumulate.py -s
```
