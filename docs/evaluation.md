# 正确性评测

涵盖基准数据集准确率评测、思维链剥离与跨引擎 / 跨精度 Logits & Hidden States 数值对齐。

## 数据集评测 (`aib eval-dataset`)

::: code-group

```bash [GSM8K / GPQA / AIME25]
aib eval-dataset \
  --evals gsm8k \
  --base-url http://127.0.0.1:30000 \
  --model your-model \
  --num-questions 50
```

```bash [HLE (本地数据集)]
aib eval-dataset \
  --evals hle \
  --dataset-path ./hle.jsonl \
  --base-url http://127.0.0.1:30000 \
  --model your-model
```

```bash [Constrained / DeepSWE]
aib eval-dataset --evals constrained_decoding --base-url http://127.0.0.1:30000 --model your-model
aib eval-dataset --evals deepswe --base-url http://127.0.0.1:30000 --model your-model
```

:::

| `--evals` | 数据集说明 | 额外依赖 |
| --- | --- | --- |
| `gsm8k` | 小学数学推理（自动剥离 `<think>` 与 `\boxed{}` / `####` 提取） | `ai-infra-bench[data]` |
| `gpqa` | GPQA Diamond 科学多项选择 | `ai-infra-bench[data]` |
| `aime25` | AIME 2025 竞赛数学 | `ai-infra-bench[data]` |
| `hle` | Humanity's Last Exam 纯文本子集 | `ai-infra-bench[data]` |
| `constrained_decoding` | Function Call 与 JSON Schema 结构化输出 | `ai-infra-bench[data]` |
| `deepswe` | 软件工程终端评测（Pier） | `ai-infra-bench[deepswe]` |

- 输出自动统计截断比例（`finish_reason == "length"`）；传入 `--repeat > 1` 时追加 `Multi-Round Summary`（均值、标准差与最值）。

## Logits 与 Hidden States 对齐

以第一个端点为基准，验证新量化方案、并行配置或推理后端的数值一致性：

::: code-group

```bash [eval-logits]
# 双端点在线对齐（支持不同 --models / --api-keys，省略时自动探测 /v1/models）
aib eval-logits \
  --base-urls http://127.0.0.1:30000 http://127.0.0.1:30001 \
  --models model-bf16 model-fp8 \
  --probe-suite --max-tokens 16 --disable-thinking --prob-atol 0.01

# Teacher-forcing + 长上下文（echo=true 强制同序列逐位对比，压测 RoPE / PagedAttention）
aib eval-logits \
  --base-urls http://127.0.0.1:30000 http://127.0.0.1:30001 \
  --teacher-forcing --input-len 4096 --prob-atol 0.01 --kl-tol 0.005

# 离线 Golden Reference（单机分时切换 BF16 与 FP8/NVFP4，支持单条与批量套件）
aib eval-logits --base-url http://127.0.0.1:30000 --probe-suite --teacher-forcing --save-ref golden.yaml
aib eval-logits --ref-file golden.yaml --base-url http://127.0.0.1:30000 --prob-atol 0.01

# 单端点自检：KV Prefix Cache 一致性 & 并发 Batch 不变性
aib eval-logits --base-url http://127.0.0.1:30000 --check-cache-consistency --input-len 2048 --max-tokens 16
aib eval-logits --base-url http://127.0.0.1:30000 --check-batch-invariance --batch-size 4 --probe-suite
```

```bash [eval-hidden-states]
aib eval-hidden-states \
  --base-urls http://127.0.0.1:30000 http://127.0.0.1:30001 \
  --model your-model \
  --prompt "Hello" \
  --atol 0.01
```

:::

- `eval-logits` 默认按 token（含 UTF-8 `bytes`）对齐 Top-K 候选（可用 `--strict-rank` 开启严格 rank 校验），输出 `|Δlp|`、`|Δp|`、Top-K `KL` / `JS` 散度、首次发散位置（`first_divergence_pos`）、异常 `finish_reason` 与 `NaN/Inf` 检测；支持 `--models` / `--api-keys`、`/v1/models` 自动探测、`--probe-suite` / `--payload-path` / `--input-len` / `--raw-prompt`、`--enable-thinking` / `--disable-thinking`、`--save-ref` / `--ref-file`、`--teacher-forcing`，以及单端点 `--check-cache-consistency` 与 `--check-batch-invariance` 自检；`eval-hidden-states` 需服务端返回扩展 hidden states 字段。
