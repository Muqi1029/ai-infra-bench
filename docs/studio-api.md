# Studio HTTP & Agent API 指南

AIB Studio 提供轻量级单进程 HTTP 控制面（SQLite + JSONL + SSE，零外部数据库或 Node.js 运行时依赖）。页面 UI 与外部 Agent 共享同一套 JSON 接口和记录 ID（`session_id`、`job_id`、`run_id`、`eval_id`），Agent 无需阅读前端代码即可完成服务发现、版本对比、样本下钻、离线报告导出与授权任务提交。

## 1. 启动方式与能力发现

仅使用性能压测、正确性评测与 A/B 对比时，无需 Prometheus / Grafana 即可启动：

```bash
aib studio --no-prometheus --headless --port 9091
```

Agent 在发起任何查询或任务前，应先调用 `GET /api/platform/info` 确认 API 版本、支持的任务类型及当前环境可选依赖状态：

```bash
studio=http://127.0.0.1:9091
curl -sS "$studio/api/platform/info"
```

示例响应：

```json
{
  "status": "ok",
  "version": "0.x.y",
  "api_version": "1.0",
  "registry_port": 9091,
  "prometheus_port": null,
  "grafana_port": null,
  "prometheus_enabled": false,
  "grafana_enabled": false,
  "supported_job_types": [
    "bench",
    "slo",
    "eval_dataset",
    "eval_logits",
    "eval_hidden_states",
    "badcase",
    "stress",
    "suite"
  ],
  "capabilities": {
    "compare_summary": true,
    "case_pagination": true,
    "idempotent_jobs": true,
    "yaml_suite": true,
    "offline_export": true,
    "eval_logits": true,
    "eval_hidden_states": false,
    "badcase": true,
    "stress": true,
    "request_drilldown": true,
    "trend": true,
    "suite_ingest": true,
    "prometheus": false,
    "grafana": false,
    "auth_enabled": false,
    "auth_scopes": ["read", "execute", "admin"]
  },
  "auth_scope": "admin"
}
```

> 当环境中缺少可选数值依赖（如 `numpy`）时，`capabilities.eval_hidden_states` 返回 `false`，其余接口（`bench`、`slo`、`eval_dataset`、`eval_logits`、`suite`、A/B 对比）仍正常可用。

## 2. 单位、空值、状态与安全约定

### 单位约定

| 字段类型 | 单位 | 示例 |
|---|---|---|
| 时间戳 (`*_ts`, `*_at`, `created_at`, `started_at`, `finished_at`) | Unix 秒 (`float`) | `1734250000.12` |
| 延迟 (`ttft_*_ms`, `tpot_*_ms`, `e2e_*_ms`) | 毫秒 (`ms`) | `120.5` |
| 吞吐 (`output_throughput_tps`, `total_throughput_tps`, `request_throughput_rps`) | `tokens/s` 或 `req/s` | `1120.0` |
| 准确率 (`accuracy`) | `0.0` – `1.0` | `0.89`（表示 89.0%） |
| 准确率差值 (`accuracy_delta_pp`) | 百分点 (`pp`) | `-1.0`（表示下降 1.0 pp） |
| 百分比变化 (`delta_pct`) | 百分比 (`%`)；基线为 `0` 时为 `null` | `12.0`（表示 +12.0%） |

### 执行状态 vs 结果判定（Agent 必读）

HTTP `200`（以及示例脚本 `--json` 输出中的 `"ok": true` 和退出码 `0`）**仅表示本次查询请求本身执行成功**，不代表版本对比通过。自动化与门禁脚本**必须读取 `comparison.verdict` 和 `comparison.exit_code`**（优先级 `2 > 1 > 0`）：

| `comparison.verdict` | `comparison.passed` | `comparison.exit_code` | 语义 |
| --- | --- | ---: | --- |
| `observed` | `null` | `0` | 仅观察差异，未设置判定规则且证据完整 |
| `pass` | `true` | `0` | 证据完整且全部已设规则 / 已核实参考的数值校验均通过 |
| `fail` | `false` | `1` | 存在明确触发的退化阈值或可核实参考的数值超差（且无不完整阻断） |
| `incomplete` | `null` | `2` | 证据不足、存在未匹配负载点、实验条件缺失/冲突、缺失样本/轮次或数值参考未经核实（绝不会静默判为 `pass`） |

- **任务执行状态**（`job.status`）：`queued` | `running` | `succeeded` | `failed` | `cancelled`。仅 `succeeded`、`failed`、`cancelled` 为终态。
- **单次结果判定**（`job.result_passed`、`eval.passed`）：`true` 表示规则/容差通过，`false` 表示超差或触发阈值，`null` 表示未配置判定规则或仅采集（如未传 `ref_base_url` 的 `eval_logits` 采集模式）。
- **数值校验参考约束**：`eval_logits` 省略 `ref_base_url` 时仅执行离线采集（`passed=null`，后续可跨会话离线比对）；`eval_hidden_states` 必须显式提供 `ref_base_url`，不会把被测目标静默当作参考。

### 脱敏与可选分级鉴权

- 所有凭据字段（`api_key`、`authorization`、`token`、`password`、`secret` 等）在持久化、API 响应、日志、SSE 事件和离线导出中统一脱敏为 `***`，不会回显明文。
- 本地默认免鉴权启动。如需在共享环境限制写操作，可通过环境变量开启可选令牌鉴权（`admin` > `execute` > `read` 向下兼容）：
  - `AIB_STUDIO_READ_TOKEN`：只读查询（`GET /api/*`、`POST /api/probe`、`POST /api/jobs/validate`、`POST /api/jobs` 且 `validate_only=true`）
  - `AIB_STUDIO_EXEC_TOKEN`：任务提交、取消与结果写入（`POST /api/jobs`、`POST /api/jobs/{id}/cancel`、`POST /api/ingest`）
  - `AIB_STUDIO_ADMIN_TOKEN`：目标注册/注销、会话创建/修改/固定基线/删除
  - 请求头传 `Authorization: Bearer <token>` 或 `X-AIB-Token: <token>`；浏览器 Web UI 可调用 `POST /api/auth/session`（传入 `{"token": "..."}`）换取 `HttpOnly; SameSite=Strict` 会话 Cookie，或调用 `DELETE /api/auth/session` 清除。CLI 工具也会自动读取 `AIB_STUDIO_TOKEN` / `AIB_STUDIO_ADMIN_TOKEN` / `AIB_STUDIO_EXEC_TOKEN` / `AIB_STUDIO_READ_TOKEN`。

## 3. 分页与错误响应格式

### 游标分页

列表与样本接口统一使用 `limit` + `cursor` 游标翻页：

```json
{
  "items": [],
  "next_cursor": "eyJ0cyI6MTczNDI1MDAwMH0=",
  "has_more": true
}
```

- `GET /api/sessions` 返回 `sessions`、`next_cursor`、`has_more`
- `GET /api/jobs` 返回 `jobs`、`next_cursor`、`has_more`
- `GET /api/evals/{eval_id}/cases` 返回 `cases`、`next_cursor`、`has_more`、`total`（其中 `total` 为**基于全量样本过滤后的匹配总数**，而非当前页条数）

### 结构化错误响应

所有 4xx/5xx 错误统一返回 JSON，Agent 应按 `code` 分支处理，UI 直接展示可读的 `error`：

```json
{
  "error": "基线会话不存在: sess_missing",
  "code": "session_not_found",
  "field": "sessions[0]"
}
```

| HTTP 状态 | 典型 `code` | 含义 |
|---|---|---|
| `400` | `missing_field` / `invalid_param` / `invalid_limit` / `invalid_cursor` / `invalid_job_type` / `invalid_yaml` / `unknown_field` / `missing_inference_url` | 请求参数非法、字段缺失或校验失败（不会入队） |
| `401` | `unauthorized` | 已启用令牌鉴权且凭据缺失或权限不足 |
| `404` | `session_not_found` / `job_not_found` / `run_not_found` / `eval_not_found` / `target_not_found` / `not_found` | 请求资源不存在（不会把候选静默提升为基线） |
| `409` | `job_already_terminal` / `idempotency_conflict` | 取消已结束的任务，或相同 `Idempotency-Key` 携带了不同的请求体 |

## 4. 接口总览

### 平台与实时监控

| 方法与路径 | 说明 | 主要查询参数 / 请求体 |
|---|---|---|
| `GET /health` | 存活探测 | 无 |
| `GET /api/platform/info` | 版本、`api_version`、支持任务类型与 `capabilities` | 无 |
| `GET /api/targets` | 已注册在线目标列表 | `model`, `revision`, `cluster`, `q` |
| `GET /api/monitor/live` | 实时遥测快照（含 `last_sample_at`, `telemetry_age_s`, `telemetry_freshness`, `inference_reachable`） | `model`, `revision`, `cluster`, `q` |
| `GET /api/monitor/timeseries` | 单目标遥测时序及覆盖窗口（`sample_count`, `window_start_ts`, `window_end_ts`） | `target`（必填）, `minutes` (1–180) |
| `POST /api/probe` | 探测推理服务连通性与模型信息 | `{"base_url": "...", "api_key": "...", "headers": {"X-API-Key": "..."}}`（凭据与敏感 Header 仅用于实时探测，不入库） |
| `POST /api/register` | 注册监控目标（Pull）并异步探测元信息 | 可选传入 `api_key`、`headers` 仅用于首次探测模型元数据，不持久化 |

### 会话、任务与明细记录

| 方法与路径 | 说明 | 主要参数 |
|---|---|---|
| `GET /api/sessions` | 分页查询服务会话（在线及离线历史） | `status`, `model`, `revision`, `cluster`, `q`, `since`, `until`, `limit` (1–500, 默认 200), `cursor`, `view` (`full` \| `summary`) |
| `GET /api/sessions/{session_id}` | 会话详情，含关联 `bench_run_ids`, `eval_ids`, `job_ids` 与运行明细 | `view` (`full` \| `summary`) |
| `PATCH /api/sessions/{session_id}` | 修改名称、版本标签、备注或共享固定基线 (`is_baseline`) | `name`, `revision`, `model`, `notes`, `labels`, `is_baseline` |
| `DELETE /api/sessions/{session_id}` | 删除指定会话及其关联记录 | 无 |
| `GET /api/jobs` | 分页查询任务列表（默认不带原始日志） | `session_id`, `status`, `job_type`, `model`, `revision`, `q`, `since`, `until`, `limit` (1–500, 默认 50), `cursor`, `include_logs`, `include_params` |
| `GET /api/jobs/{job_id}` | 任务详情，含 `name`, `notes`, `run_ids`, `eval_ids`, `progress.steps`, `effective_params`（已脱敏）, `result_status`, `result_passed` | `include_logs` (默认 `true`) |
| `PATCH /api/jobs/{job_id}` | 编辑任务显示名称或备注（需 `execute` 权限） | `name`, `notes` |
| `DELETE /api/jobs/{job_id}` | 永久删除已结束或已取消的任务及其关联压测/评测与明细文件（需 `execute` 权限） | 对 `queued` / `running` 任务返回 `409 job_active`（需先取消再删除） |
| `GET /api/runs/{run_id}` | 单条性能压测记录摘要与配置快照 | 无 |
| `GET /api/runs/{run_id}/requests` | A08 分页查询单次运行的慢请求明细与缓存/成功分组汇总（历史无明细返回 `historical_no_details: true`） | `sort_by` (`e2e_ms` \| `ttft_ms` \| `max_chunk_gap_ms`), `order` (`desc` \| `asc`), `offset`, `limit` (1–500), `cache_status` (`hit` \| `miss` \| `unknown`), `success` (`true` \| `false`), `min_input_tokens`, `max_input_tokens`, `role`, `load_point` |
| `GET /api/runs/{run_id}/requests/{request_id}` | 单请求分阶段耗时拆分（客户端排队、发出后 TTFT、后续流式解码 / chunk 间隔）与同时段服务遥测窗口对齐 | 无 |
| `GET /api/evals/{eval_id}` | 单条正确性评测摘要（数据集 / logits / hidden states） | 无 |
| `GET /api/evals/{eval_id}/cases` | 分页查看逐题结果或与基线配对后的变更样本（支持多轮 `eval_ids` / `baseline_eval_ids` 聚合下钻） | `eval_ids`（逗号分隔多轮候选 ID）, `baseline_eval_id`, `baseline_eval_ids`（逗号分隔多轮基线 ID）, `change` (`all` \| `regressed` \| `improved` \| `changed` \| `both_wrong` \| `both_correct` \| `unpaired`), `round`, `case_name`, `limit` (1–2000, 默认 500), `cursor` |
| `GET /api/badcases` | A01 列出已保存的自定义 Badcase 回归套件（仅内置规则，不含任意自定义 Python 脚本） | 无 |
| `POST /api/badcases` | 导入或新建 Badcase 套件（传入自定义 Python `custom_checker` 将明确返回 `400 custom_checker_forbidden`） | `name`, `cases` 或 `badcase_yaml`, `required_priorities`, `required_case_ids` |
| `GET /api/badcases/{suite_id}` | 查看指定 Badcase 套件详情或导出脱敏 YAML | `format` (`json` \| `yaml`) |
| `POST /api/badcases/{suite_id}/cases` | 向已有 Badcase 套件追加或更新用例 | `cases` (JSON 数组) |
| `DELETE /api/badcases/{suite_id}` | 删除指定 Badcase 套件 | 无 |
| `POST /api/badcases/draft-from-case` | 从评测失败样本一键生成可编辑 Badcase 草案 | `eval_id`, `case_id`, `raw_case` |

### 版本 A/B 对比、多版本趋势与离线导出

| 方法与路径 | 说明 | 主要查询参数 |
|---|---|---|
| `GET /api/compare` | 同负载点 A/B 对比与正确性摘要（`sessions=A,B` 跨会话对比；同会话传入不同 `baseline_job_id` 与 `candidate_job_id` 时支持同会话 A/B 对比） | `sessions`（必填）, `view` (`full` \| `summary`), `stat` (`p95` 默认 \| `p50` \| `p99` \| `mean`), `baseline_job_id`, `candidate_job_id`, `workload`, 以及可选门禁规则：`max_throughput_drop_pct`, `max_goodput_drop_pct`, `max_ttft_increase_pct`, `max_tpot_increase_pct`, `max_e2e_increase_pct`, `max_latency_increase_pct`, `max_failure_rate_increase_pp`, `max_accuracy_drop_pp` |
| `GET /api/trend` | A09 多版本历史趋势与每卡效率/百万 token 成本分析（按模型与归一化负载分组，支持定位首次触发退化的 A/B 任务对） | `sessions`（必填，逗号分隔有序 `session_id`）, `baseline`, `sort_by` (`input_order` \| `time`), `compare_mode` (`both` \| `fixed_baseline` \| `adjacent`), `stat` (`p95` \| `p50` \| `p99` \| `mean`), `job_ids` (`sid:jid,...`), `required_rounds`, `gpu_price_per_hour`, `currency`, `gpu_count_override`, `require_case_id`, 以及可选门禁规则（同 `/api/compare`） |
| `GET /api/compare/export` | 导出当前筛选条件的自包含离线报告（无外链、无凭据、无原始日志和逐题正文；与 `ui_path` 和 `GET /api/compare` 共用完全一致的参数） | 同 `GET /api/compare`，外加 `format` (`html` 默认 \| `json`) |

### 任务校验、提交、取消与 CLI 结果入库

| 方法与路径 | 说明 | 关键行为 |
|---|---|---|
| `POST /api/jobs/validate` | 仅校验参数并返回生效配置与预计负载点预览，不入队 | 等价于 `POST /api/jobs` 且 `validate_only: true`；支持 `params.headers` 与 CR/LF 合法性检查 |
| `POST /api/jobs` | 校验并提交异步任务（支持 `bench`, `slo`, `eval_dataset`, `eval_logits`, `eval_hidden_states`, `badcase`, `stress`, `suite` 及 `yaml_config`） | 支持请求头 `Idempotency-Key`（或请求体 `idempotency_key`）：相同键+相同请求体返回原任务（`idempotent_replay: true`）；相同键+不同请求体返回 `409 idempotency_conflict`。支持可选 `name`、`notes` 及 `params.headers`（大小写不敏感的 `Authorization` 优先于 `api_key`，敏感 Header 仅在内存中透传，不落盘、不记日志、不在 SSE/API 回显） |
| `POST /api/jobs/{job_id}/cancel` | 取消 `queued` 或 `running` 状态的任务 | 对已 `cancelled` 任务幂等返回 `200`；对 `succeeded` / `failed` 任务返回 `409 job_already_terminal` 且不覆盖终态 |
| `POST /api/auth/session` / `DELETE /api/auth/session` | 浏览器会话令牌登录 / 登出 | 校验 `token` 并写入 `HttpOnly; SameSite=Strict; Path=/` 会话 Cookie（使 `fetch`、SSE `/api/events` 与导出下载自动带权）；`DELETE` 清除 Cookie |
| `POST /api/ingest` | 写入离线 CLI 结果（`bench` / `slo` / `eval_dataset` / `eval_logits` / `eval_hidden_states` / `badcase` / `suite`） | 支持显式 `session_id`、`revision`、`model`、`force_new_session` 与 `offline://` 会话；`kind="suite"` 支持直接上传 `bench_runs`、`correctness_runs` 或原始 schema v1 `records` 并自动创建关联 `jobs` 记录（配套 CLI：`aib run ... --report-to <studio_url>` 与 `aib monitor --import-dir <dir> --server <studio_url>`） |

### 实时事件流（SSE）

`GET /api/events` 推送增量通知事件，仅用于唤醒刷新，**最终状态应始终通过对应 `GET` 接口读取**。断线后直接重连并重新 `GET` 当前资源即可恢复：

- `job_updated`：任务排队、进度、步进、名称/备注或终态变更
- `job_deleted`：任务被删除（随后可结合 `session_updated` 更新统计）
- `job_log`：任务日志增量（已自动脱敏）
- `session_updated`：会话新增、更新、固定或删除
- `target_changed`：监控目标注册或注销
- `telemetry`：单目标遥测采样点到达

## 5. 可复制的 `curl` 示例

### 示例 A：只读查询 — 按版本定位 A/B、汇总差异并下钻退化样本

```bash
studio=http://127.0.0.1:9091

# 1. 检查服务与能力
curl -sS "$studio/api/platform/info"

# 2. 按模型和版本标签搜索基线与候选会话
curl -sS "$studio/api/sessions?model=demo-model&revision=rev-a&limit=20"
curl -sS "$studio/api/sessions?model=demo-model&revision=rev-b&limit=20"

# 3. 获取同负载点 A/B 对比摘要（默认 P95，可选叠加门禁规则）
curl -sS "$studio/api/compare?sessions=sess_a,sess_b&view=summary&stat=p95&max_ttft_increase_pct=15"

# 4. 仅取回退化样本（后端在全量样本配对后筛选，直接返回第 1 页）
curl -sS "$studio/api/evals/eval_b/cases?baseline_eval_id=eval_a&change=regressed&limit=20"

# 5. 导出离线可读的 HTML 或 JSON 对比报告
curl -sS "$studio/api/compare/export?sessions=sess_a,sess_b&format=html" -o compare.html
curl -sS "$studio/api/compare/export?sessions=sess_a,sess_b&format=json" -o compare.json
```

### 示例 B：授权提交 — 预检、幂等提交、轮询终态与取消

```bash
studio=http://127.0.0.1:9091

# 1. 提交前校验（不入队，确认 0 值保留与负载点数量）
curl -sS -X POST "$studio/api/jobs/validate" \
  -H "Content-Type: application/json" \
  -d '{
    "job_type": "bench",
    "params": {
      "model": "demo-model",
      "dataset": "random",
      "input_len": 1024,
      "output_len": 256,
      "num_requests": 24,
      "num_warmup_requests": 0,
      "max_concurrency": [1, 8],
      "repeat": 3,
      "seed": 42
    }
  }'

# 2. 使用 Idempotency-Key 提交任务（超时重试安全）
curl -sS -X POST "$studio/api/jobs" \
  -H "Content-Type: application/json" \
  -H "Idempotency-Key: ci-rev-b-short-001" \
  -d '{
    "session_id": "sess_b",
    "job_type": "bench",
    "params": {
      "model": "demo-model",
      "dataset": "random",
      "input_len": 1024,
      "output_len": 256,
      "num_requests": 24,
      "num_warmup_requests": 0,
      "max_concurrency": [1, 8],
      "repeat": 3,
      "seed": 42
    }
  }'

# 3. 轮询至终态（succeeded / failed / cancelled）
curl -sS "$studio/api/jobs/job_xxx?include_logs=false"

# 4. 按 job 返回的 run_ids / eval_ids 读取明细
curl -sS "$studio/api/runs/run_xxx"

# 5. 取消运行中或排队中的任务
curl -sS -X POST "$studio/api/jobs/job_xxx/cancel"
```

### 轮询终止规则（Agent 必读）

1. 保存 `POST /api/jobs` 返回的 `job_id`。
2. 间隔 1–5 秒调用 `GET /api/jobs/{job_id}?include_logs=false`。
3. 如遇瞬时网络错误或 5xx，重试 `GET` 而不是重复 `POST`（若必须重发 `POST`，务必复用同一个 `Idempotency-Key`）。
4. 当 `status` 变为 `succeeded`、`failed` 或 `cancelled` 时停止轮询；超过业务超时上限时可调用 `POST /api/jobs/{job_id}/cancel`。
5. 任务结束后同时读取 `status` 与 `result_passed`：若 `result_passed` 为 `null`，明确报告“未配置判定阈值 / 未判定”。

## 6. 可运行的 Python 标准库示例

仓库内置两个零第三方依赖（仅使用 Python 标准库）的完整示例脚本，可直接运行或作为 Agent 工具封装模板：

- **只读查询与退化下钻**：[`examples/studio_agent/query_compare.py`](https://github.com/Muqi1029/ai-infra-bench/blob/main/examples/studio_agent/query_compare.py)
  ```bash
  python3 examples/studio_agent/query_compare.py \
    --studio http://127.0.0.1:9091 \
    --model demo-model \
    --baseline-rev rev-a \
    --candidate-rev rev-b \
    --stat p99 \
    --max-ttft-increase-pct 15 \
    --json
  ```
  > 提示：查询成功时该脚本退出码为 `0` 且 JSON 返回 `"ok": true`；自动化判定请检查返回的 `comparison.verdict`（`observed`/`pass`/`fail`/`incomplete`）和 `comparison.exit_code`（`0`/`1`/`2`）。
- **预检、幂等提交、轮询结果与取消演示**：[`examples/studio_agent/submit_and_poll.py`](https://github.com/Muqi1029/ai-infra-bench/blob/main/examples/studio_agent/submit_and_poll.py)
  ```bash
  python3 examples/studio_agent/submit_and_poll.py \
    --studio http://127.0.0.1:9091 \
    --base-url http://127.0.0.1:30000 \
    --model demo-model \
    --revision rev-b \
    --idempotency-key demo-run-001 \
    --demo-cancel
  ```

## 7. 架构走查：沿着一次对比读懂代码

以一条典型回归用例为例——在负载 `short` 上比较 `v1` 与 `v2`，请求口径 `stat=p99` 与规则 `max_ttft_increase_pct=15`，基线与候选的 TTFT P99 分别为 `110 ms` 与 `198 ms`（`+80.0%`）：

| 层次 | 文件与核心函数 | 职责与产出字段 |
| --- | --- | --- |
| 1. 结果记录 | [`ai_infra_bench/result.py`](https://github.com/Muqi1029/ai-infra-bench/blob/main/ai_infra_bench/result.py)（`build_performance_result_record`）与 [`ai_infra_bench/monitor/storage.py`](https://github.com/Muqi1029/ai-infra-bench/blob/main/ai_infra_bench/monitor/storage.py)（`add_bench_run`） | 持久化单轮原始统计（`metrics.ttft_ms.{mean,p50,p95,p99}`）与实验条件快照（`model`、`dataset`、`input_len`、`output_len`、`payload_digest`、`override_payload_digest`、`seed` 等） |
| 2. 核心纯函数（无 HTTP / SQLite） | [`ai_infra_bench/compare.py`](https://github.com/Muqi1029/ai-infra-bench/blob/main/ai_infra_bench/compare.py)（`normalize_performance_conditions`、`summarize_round_values`、`analyze_round_coverage`、`evaluate_metric_rule`、`resolve_verdict`） | 规范化配对条件、对多轮取中位数与轮次完整性检查、使用未舍入全精度评估规则（`80.0% > 15%` → `fail`），按 `2 > 1 > 0` 产出 `(verdict="fail", passed=False, exit_code=1)`；CLI 与 Studio 共同调用 |
| 3. Studio 装配与 API 响应 | [`ai_infra_bench/monitor/compare_engine.py`](https://github.com/Muqi1029/ai-infra-bench/blob/main/ai_infra_bench/monitor/compare_engine.py)（`compare_sessions_summary`）与 [`ai_infra_bench/monitor/registry_server.py`](https://github.com/Muqi1029/ai-infra-bench/blob/main/ai_infra_bench/monitor/registry_server.py)（`GET /api/compare`、`/api/compare/export`） | 选择会话/任务（支持同会话两任务）、以流式轻量索引聚合数据集逐题证据（`case_pairing.py`），返回 `matched[0].ttft_ms.p99`（`delta_pct: 80.0`）、`triggered_rules`、`verdict: "fail"`、`exit_code: 1` 及带完整参数的 `ui_path` |
| 4. 前端同步与页面展示 | [`studio-ui/src/lib/urlState.ts`](https://github.com/Muqi1029/ai-infra-bench/blob/main/studio-ui/src/lib/urlState.ts) → [`studio-ui/src/lib/useCompareState.ts`](https://github.com/Muqi1029/ai-infra-bench/blob/main/studio-ui/src/lib/useCompareState.ts) → [`studio-ui/src/views/CompareView.tsx`](https://github.com/Muqi1029/ai-infra-bench/blob/main/studio-ui/src/views/CompareView.tsx) | `useCompareState` 统一解析/回写地址栏与拉取 `/api/compare`（区分作用域 `workload` 与仅高亮行 `load_key`）；`CompareView` 在首行元数据栏展示版本/范围/口径/`verdict` 与触发原因，在折叠规则抽屉中编辑或清除阈值，并在导出链接中复用完全相同的参数 |

> 维护提示：新增一条回归规则时，只需在 `ai_infra_bench/compare.py` 的规则定义与 `evaluate_metric_rule` 中维护一份计算逻辑，再将该参数透传到 CLI 参数、API 规则白名单及 `COMPARE_RULE_KEYS` 即可，无需在 CLI 与 Studio 中各自重写判定公式。
