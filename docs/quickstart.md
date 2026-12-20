# 快速开始

需 Python 3.10+ 与运行中的 OpenAI 兼容推理服务（默认 `http://127.0.0.1:30000`）。核心压测、本地小数据集评测、Logits 对齐与离线版本对比仅需 CPU 和基础依赖，无需 PyTorch、NumPy 或外网。

## 1. 安装

::: code-group

```bash [pip]
pip install ai-infra-bench
# 可选：隐藏状态对比（NumPy）
pip install 'ai-infra-bench[numerical]'
# 可选：内置数据集 / 分词 / 权重参数统计
pip install 'ai-infra-bench[data,weight]'
```

```bash [uv]
uv tool install ai-infra-bench
uv pip install 'ai-infra-bench[numerical,data,weight]'
```

```bash [Agent Skill]
# 为 Claude Code / Codex / Cursor / Antigravity 等 Agent 平台安装 Skill
npx skills add Muqi1029/ai-infra-bench --skill ai-infra-bench
```

:::

> Agent Skill 源码位于仓库 [`skills/ai-infra-bench/`](https://github.com/Muqi1029/ai-infra-bench/tree/main/skills/ai-infra-bench)，也可直接复制到目标平台的 `.agents/skills/`（或 `~/.agents/skills/`）目录离线使用。

## 2. 用同一份配置对比两个推理服务版本

即使基线服务在测试后下线，也能基于本地文件完成性能与正确性对比：

```bash
# 如需在无 GPU 机器上本地体验流程，可先启动两个模拟端点（模拟数字仅验证流程，不代表真实引擎性能）：
# python examples/mock_server.py --port 30000 --profile baseline &
# python examples/mock_server.py --port 30001 --profile candidate &

aib run examples/suite.yaml --base-url http://127.0.0.1:30000 --label baseline
aib run examples/suite.yaml --base-url http://127.0.0.1:30001 --label candidate

# 终端摘要 / 机器可读 JSON / 单文件离线 HTML
aib compare baseline candidate
aib compare baseline candidate --format json -o comparison.json
aib compare baseline candidate --format html -o comparison.html
```

## 3. 指标口径、可比性与退出码

- **指标单位**：吞吐为 `tokens/s`（`output_throughput_tps`）和 `req/s`（`request_throughput_rps`、`request_goodput_rps`）；延迟为 `ms`（默认关注 `P95`，`--verbose` 补充 `P50`/`P99` 与各轮明细）；准确率与失败率存 `0..1` 比例，变化以百分点（`pp`）展示。多轮测试默认取**各轮指标的中位数**（例如各轮 P95 的中位数，不同于合并全部请求后的 P95）。
- **可比性规则**：性能对比要求模型、数据集、输入输出长度、请求数、并发/QPS、到达分布、seed、预热与清缓存策略一致（Goodput 还要求相同 SLO）；服务版本、量化、硬件与并行配置作为实验差异单列。历史 `--metric-path` 产出的 YAML/JSON/JSONL 文件仍可直接用 `aib compare` 查看，但缺失条件会标为 `unknown`，总判定标记为不完整并返回 `2`。
- **退出码**：
  - `0`：执行完成且无已配置阈值或数值校验失败。
  - `1`：明确违反已配置的退化阈值（如 `--max-throughput-drop-pct`、`--max-accuracy-drop-pp`）或 Logits 数值容差。阈值边界相等时通过。
  - `2`：参数错误、文件解析错误、空输入/服务全失败、部分失败、单边缺失或缺少可比条件（多种情况并存时 `2` 优先）。

## 4. 单项快速命令

```bash
# 连通性验证
aib req --base-url http://127.0.0.1:30000 --model your-model --prompt "Explain prefix caching in one sentence."

# 单次压测同时导出结构化 JSONL 结果与交互图表
aib bench \
  --base-url http://127.0.0.1:30000 \
  --model your-model \
  --dataset random --input-len 1024 --output-len 256 \
  --num-requests 100 --max-concurrency 1 8 32 \
  --goodput ttft:500 tpot:50 \
  --disable-flush-cache \
  --metric-path metrics.yaml \
  --result-path baseline.jsonl

aib plot-metrics metrics.yaml -o metrics.html
```

## 下一步

- [压测与 SLO](/benchmark)：随机负载、前缀缓存、多轮会话回放与 SLO 二分搜索
- [正确性评测](/evaluation)：数据集评测、Logits 与 Hidden States 对齐
- [请求与诊断工具](/tools)：管道请求调试、监控看板、多卡通信压测与 GPU / 权重检查
- [命令与指标参考](/reference)：全部子命令、指标公式与常见问题
