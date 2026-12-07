# ScholarEvolve AppWorld 完整历史基线

以 [ScholarEvolve 官方代码](https://github.com/UCSB-NLP-Chang/ScholarEvolve/tree/3ff3c73ac4849f0693a11e64a27e4048f5743bb7) 的 Initial Harness 为基础，使用 Qwen3.6-27B，按 2、12、18、42 题依次完成冒烟、开发集验证、Normal 和 Challenge 抽样测试。每题运行一次，同一场景的任务变体独立启动。任务内历史沿用原版 ReAct 逻辑。

## 一次性准备

- ScholarEvolve 源码固定为 `3ff3c73ac4849f0693a11e64a27e4048f5743bb7`。若从实验 GitHub 仓库获取代码，先运行 `python prepare_source.py --out work/scholarevolve`，再进入该目录。该步骤只拉取官方源码、应用 runner 补丁并复制实验文件。
- 独立准备 AppWorld commit `3f2d53c1a096805adc86bd05227463683cdc5154` 和数据 `0.2.0`。参照 [固定版本安装说明](https://github.com/StonyBrookNLP/appworld/blob/3f2d53c1a096805adc86bd05227463683cdc5154/README.md) 安装 `appworld` 和仓库资源。为 AppWorld Python 环境安装 `openai` 与 `httpx`。在新的数据根目录运行 `appworld download data --root <APPWORLD_ROOT> --mode minimal --version 0.2.0`，已有数据可直接复用。
- 在 ScholarEvolve 源码目录执行 `python -m pip install -e .` 安装实验代码。推理环境单独安装 `vllm==0.27.1`，按 GPU 与驱动选用兼容的 PyTorch/CUDA 构建。
- 模型是 [Qwen/Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B/tree/6a9e13bd6fc8f0983b9b99948120bc37f49c13e9)，固定 revision `6a9e13bd6fc8f0983b9b99948120bc37f49c13e9`。`serve` 将检查模型目录和 JSON 清单。若需生成本地清单，可用 `python model_manifest.py <MODEL_DIR> --out <MODEL_MANIFEST>` 按 Hugging Face 的文件校验值核对同一 revision。

## 固定名单

从官方 dev 的两个不同场景挑各一题作为冒烟题，其中至少一题预计需要多个交互。准备阶段把这两个场景从 dev 抽样池排除，再按固定种子与 split 抽取其余场景，并保存输入名单和子集清单的哈希。若任何官方划分的规模或场景结构不匹配，先检查数据版本。

```bash
python appworld_qwen36.py prepare --appworld-root <APPWORLD_ROOT> --run-root runs/initial-qwen36 \
  --smoke-id <DEV_TASK_A> --smoke-id <DEV_TASK_B>
```

## 在已分配的空闲 GPU 上运行

在符合课题组资源安排的服务器上，为 TP=4 明确传入四个 GPU UUID。脚本在启动前核对当前进程和显存，并仅启动本进程的本地推理服务。推理窗口固定为 262,144，单次生成上限为 65,536，thinking 开启，`temperature=0.0`，每题最多 100 个环境步。

```bash
python appworld_qwen36.py serve --vllm-python <VLLM_PYTHON> --model-dir <MODEL_DIR> \
  --model-manifest <MODEL_MANIFEST> --gpus <GPU_UUID_1> <GPU_UUID_2> <GPU_UUID_3> <GPU_UUID_4>
```

确认服务就绪后，在同一主机的另一个终端执行以下命令。`APPWORLD_PYTHON` 是安装 AppWorld 的 Python 可执行文件。若推理端口改了，运行各阶段时传入相同的 `--port`。

```bash
python appworld_qwen36.py run smoke --appworld-root <APPWORLD_ROOT> \
  --appworld-python <APPWORLD_PYTHON> --run-root runs/initial-qwen36
```

把 `smoke` 依次替换为 `dev`、`normal`、`challenge`。每阶段只有在上一阶段写入通过验收的 `complete.json` 后才能运行。每次失败的尝试都留在原目录。查明故障后用 `--retry-incomplete` 保留旧尝试并创建新尝试。任务本身答错仍由 AppWorld 正常评分。

```bash
python appworld_qwen36.py report --run-root runs/initial-qwen36
```

开发集的 `request_traces` 保留过去的可见消息、执行反馈和实际出站请求，供人工检查。测试阶段关闭额外请求记录，汇总仅发布每个子集的 TGC、SGC、覆盖率、步数和终止统计。测试子集各执行一次。论文使用 Qwen3.5-27B 全量评测三次，并未披露 AppWorld 服务总窗口。当前版本使用公开 AppWorld 的兼容参数。
