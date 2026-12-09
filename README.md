# AppWorld 上验证实验设置

以 [ScholarEvolve 官方代码](https://github.com/UCSB-NLP-Chang/ScholarEvolve/tree/3ff3c73ac4849f0693a11e64a27e4048f5743bb7) 的 Initial Harness 为基础，使用 Qwen3.6-27B 模型，在 Appworld 上跑验证实验。

## AppWorld 任务介绍 
一个 场景（scenario） 是同一种任务的模板；每个场景有 3 个任务变体，会改变指令中的参数、初始数据库状态等。比如三个变体都要求购买商品，但尺码或偏好颜色不同。三个变体算作三道独立题、一组题。

本实验在 Test-Normal 、 Test-Challenge 上各均匀抽样约 10 % 的样本。（后续扩增为 30 % 均匀抽样）

Dev：	          60 题 / 20 组 本实验抽样 14 题用于检查并修复代码

Test-Normal：	  168 题 / 56 组 本实验抽样 18 题 / 6 组 （现已扩增为 54 题 / 18 组）

Test-Challenge：417 题 / 139 组 本实验抽样 42 题 / 14 组 （现已扩增为 126 题 / 42 组）

每个任务变体独立初始化 AppWorld。第一次请求发送 ScholarEvolve 沿用的 AppWorld 最小提示词和当前任务指令，随后 agent 每轮生成一个 Python 代码块，runner 抽取并执行代码，把**模型可见回答和真实执行输出**按顺序追加到历史。下一轮发送初始提示和截至当时的完整可见历史，直到任务结束或触发停止条件。每题 runner 的上限为 100 步，单次生成上限 65,536。 

工具接口、上下文管理、技能、记忆和工作流均使用默认实现。任务内的 Python 变量和模拟世界状态随该任务持续，下一道题重新初始化。默认上下文管理直接拼接 `policy + history`，Thinking 开启，历史 thinking 保留关闭。

## 指标

- **TGC（Task Goal Completion）** 成功任务数除以任务总数，每题由 AppWorld 官方 evaluator 给出成功或失败。
- **SGC（Scenario Goal Completion）** 三个变体**全部成功**的场景数除以完整场景数。

## 与原论文对比

| 项目 | 原论文 | 当前实验 |
|---|---|---|
| 基线 | AppWorld Initial Harness | 沿用论文默认 Harness 和完整可见历史 ReAct 循环 |
| 骨干 | Qwen3.5-27B | **Qwen3.6-27B**，固定官方 revision（选择 3.6 的原因是一开始的参考论文使用的是 3.6 ，但是该参考论文开源的 GitHub 仓库一直无法访问，对比两篇论文后发现测出来的结果几乎一样（ScholarEvolve 的 3.5 是 69.0% / 49.6%，DRACO Base 的 3.6 是 69.4% / 49.7%（Normal / Challenge TGC）），故直接使用下载好的 Qwen3.6-27B 权重使用本论文的开源代码进行任务测试） |
| 生成配置 | vLLM `0.27.1`、TP 4、温度 0、单次生成上限 65,536 | 沿用论文设置|
| 评测规模 | 全量 Normal 168 题和 Challenge 417 题，各跑三次并报告均值与标准差 | 固定抽样 18 和 42 题，各跑一次 |

## 不确定的地方
1. 论文明确写出 **Telecom** 数据集上测试的服务总窗口（一次调用里能容纳的 输入 + 本轮生成 的 token 总数上限）为 262,144，没给出 **AppWorld** 服务总窗口。现在的**AppWorld** 服务总窗口使用的是 262,144 。

2. 论文没给出是否保留跨轮 thinking ，目前的实验设置为不跨轮保留。

## 代码更新说明
v2 版本：

固定修复版数据库依赖：AppWorld 环境固定 SQLModel 0.0.44、SQLAlchemy 2.0.52 和 greenlet 3.5.6，解决已复现的日期字段写入失败和状态变更计数未保存问题。
