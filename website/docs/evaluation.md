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
# 双端点在线对齐（默认按 token 对齐 Top-K，支持概率误差与 KL 散度）
aib eval-logits \
  --base-urls http://127.0.0.1:30000 http://127.0.0.1:30001 \
  --model your-model \
  --prompt "The capital of France is" \
  --max-tokens 16 --atol 0.01

# Teacher-forcing（echo=true 强制同序列逐位对比，消除多 token 自回归发散）
aib eval-logits \
  --base-urls http://127.0.0.1:30000 http://127.0.0.1:30001 \
  --teacher-forcing --max-tokens 32 --prob-atol 0.01 --kl-tol 0.005

# 离线 Golden Reference（单机分时切换 BF16 与 FP8/NVFP4）
aib eval-logits --base-url http://127.0.0.1:30000 --teacher-forcing --max-tokens 32 --save-ref golden.yaml
aib eval-logits --ref-file golden.yaml --base-url http://127.0.0.1:30000 --prob-atol 0.01
```

```bash [eval-hidden-states]
aib eval-hidden-states \
  --base-urls http://127.0.0.1:30000 http://127.0.0.1:30001 \
  --model your-model \
  --prompt "Hello" \
  --atol 0.01
```

:::

- `eval-logits` 默认按 token（含 UTF-8 `bytes`）对齐 Top-K 候选（可用 `--strict-rank` 开启严格 rank 校验），同时输出 `|Δlp|`、`|Δp|`、Top-K `KL` / `JS` 散度、首次发散位置（`first_divergence_pos`）与 `NaN/Inf` 检测，支持 `--save-ref` / `--ref-file` 离线基线与 `--teacher-forcing` 强制同序列对比；`eval-hidden-states` 需服务端返回扩展 hidden states 字段。
