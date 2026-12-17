# AIB 开发完成报告 · A01–A11

**交付建议**　**限定范围交付**（所有本地自动化测试、三阶段集成场景、CPython 3.10/3.12 最小依赖集、CLI/Studio HTTP API 及对抗核验均已复测通过；但**真实 GPU/SGLang/vLLM 引擎实测、12 小时真实墙钟长稳及人工浏览器交互截图未在当前环境执行**，仅支持以模拟验收范围交付，真实服务性能与容量结论需在真机环境复核）

**验收结果**　已通过 **11**/11（[A01](./A01.md)–[A11](./A11.md)，均为本地模拟服务/合成数据/假时钟验收范围），未通过 **0**/11，受阻 **0**/11，真机 GPU/12h 墙钟/交互浏览器 **未执行**（单列边界）

**验收范围**　2026-12-17（首轮验收 + 修复后复测）· 独立验收 Agent（未参与 A01–A11 任何编码、测试、修复或子报告编写，仅撰写与更新本报告）· 基线 Git HEAD `31d5be7` + 当前工作区全量集成与修复改动（`.venv/bin/python` CPython 3.12.13 / pytest 9.1.1；最小依赖核验另使用真实 CPython 3.10.20；无 GPU/真实推理引擎/交互式浏览器环境）。

用户现在在本地与模拟服务环境下可通过统一入口 `aib`（[cli.py](file:///data/muqi/projects/ai-infra-bench/ai_infra_bench/cli.py#L17-L130)）执行 A01–A11 全部 11 项子命令（`badcase`、`flaky`、`specialty`、`stress`、`replay`、`soak`、`minimize`、`trend`、`bisect`、`tune`、`studio`）及 Studio 离线单文件界面（[studio.html](file:///data/muqi/projects/ai-infra-bench/ai_infra_bench/monitor/assets/studio.html)，`1,208,199` 字节、无外链脚本/样式）。此前首轮验收阻断的 2 项缺陷（P1 集成测试 `aib soak` 亚毫秒 TPOT 舍入假退化、Studio `assert_no_custom_checker` 嵌套字段校验绕过）及 7 份子报告状态同步均已修复并经独立复测确认解决：修复后全量 `.venv/bin/python -m pytest -q` 取得 **635 passed, 1 skipped**（仅 [test_check_weight.py:6](file:///data/muqi/projects/ai-infra-bench/tests/test_check_weight.py#L6) 因 `.venv` 缺可选 `torch` 跳过），P1 集成 `5/5` 连续通过，Studio 对 5 种 `custom_checker` 注入路径均返回 `400 custom_checker_forbidden`。仍需人在真机上线前决策/补测的范围为：真实 GPU（SGLang/vLLM）硬件性能与缓存/投机/KV 回收实测、12 小时墙钟压测及真实浏览器视觉交互检查。

## 功能验收总表

> 说明：**独立复测**指由本验收 Agent 在最终修复版本上直接执行命令、脚本或 pytest 观察的结果；**引用实现者/主 Agent 记录**指沿用 `Axx.md` 或修复交付说明中的记录；**未执行**指受限于无真机/浏览器环境无法覆盖的条目。

| 任务 | 交付给用户的能力 | 结论 | 独立复测结果及证据链接 | 缺口或限制 |
|---|---|---|---|---|
| [A01](./A01.md) | Badcase 和断言 | **已通过（模拟范围）** | **独立复测**：[test_badcase.py](file:///data/muqi/projects/ai-infra-bench/tests/test_badcase.py) 与 [test_request_drilldown.py](file:///data/muqi/projects/ai-infra-bench/tests/test_request_drilldown.py) 合跑 **26 passed**（8.81s）；[test_p0_integration.py](file:///data/muqi/projects/ai-infra-bench/tests/test_p0_integration.py) 通过；对抗验证同准确率 P0 失败返 `1`、删明细返 `2`、API Key 不入盘；复测 `POST /api/badcases` 对 `cases[0].custom_checker`、`cases[0].assert.custom_checker`、`cases[0].turns[0].custom_checker`、`cases[0].turns[0].assert.custom_checker`、`allow_custom_checker=true` 全部拦截为 **HTTP 400 `custom_checker_forbidden`**（见 [suite_config.py](file:///data/muqi/projects/ai-infra-bench/ai_infra_bench/monitor/suite_config.py#L715-L743)、[runner.py](file:///data/muqi/projects/ai-infra-bench/ai_infra_bench/monitor/runner.py#L2021-L2029)）。 | 1. 未在真实 SGLang/vLLM 服务执行；2. 未在真实浏览器点击 UI 草稿流程。 |
| [A02](./A02.md) | 引擎专项测试 | **已通过（模拟范围）** | **独立复测**：`tests/test_specialty.py` 随全量 `pytest -q`（**635 passed, 1 skipped**）及 13 项专项套（**163 passed**）通过；`aib specialty --list-groups` 正确区分 `A04-compatible`（3 组）与 `isolated-only`（4 组）；[cli.py](file:///data/muqi/projects/ai-infra-bench/ai_infra_bench/cli.py#L84-L87) 已集成且过 `test_cli.py` 惰性加载；[A02.md](./A02.md#L3) 状态已同步。 | **未在真实 GPU 引擎执行**（前缀缓存/投机解码/KV 回收均为本地模拟 HTTP/离线产物）。 |
| [A03](./A03.md) | 偶现故障检测 | **已通过（模拟范围）** | **独立复测**：`tests/test_flaky.py` 随全量 `pytest -q`（**635 passed**）及专项套（**163 passed**）通过；对抗调用 `count_faults_by_type` 10 尝试（2 HTTP 错 + 8 有效含 2 断言错）返回 `2/8`、`0.25`、`request_errors=2`；`token_match_rate([1,2,3],[1,2])==2/3`、`first_divergence_pos==2`、`token_length_diff([1,2],[1,2,3])==-1`、`token_match_rate([],[]) is None`；`aib flaky --help` 屏蔽重依赖返回 `0`；[A03.md](./A03.md#L3) 状态已同步。 | 未在真实推理后端验证随机采样与 logprob 漂移。 |
| [A04](./A04.md) | 带压正确性 | **已通过（模拟范围）** | **独立复测**：`tests/test_stress.py` 与 [test_p0_integration.py](file:///data/muqi/projects/ai-infra-bench/tests/test_p0_integration.py#L331-L390) 通过（含 `635 passed` 与 P0+P2 `3 passed`）；对抗验证 `total_inflight_cap=1` 无重叠触发 `exit_code=2`、`cancel_event` 取消返回 `2` 并保留 `summary.json`、Studio `stress` 传 `cancel_recovery` 返回 `400 invalid_param`。 | 未在真实 GPU 服务验证带压排队与显存/KV 变化。 |
| [A05](./A05.md) | 真实流量回放 | **已通过（模拟范围）** | **独立复测**：`tests/test_replay.py` 与 [test_p1_integration.py](file:///data/muqi/projects/ai-infra-bench/tests/test_p1_integration.py#L216-L258) 通过；`aib replay` 回放 4 条双会话轨迹（含慢请求与 503）返回 `status="partial"`、`http_failures=1`、`exit_code=2`；`aib replay --help` 屏蔽重依赖返回 `0`；[A05.md](./A05.md#L3) 状态已同步。**引用实现者记录**：[A05.md](./A05.md#L40-L41) 假时钟验证 0.5/1/2/5x 偏移及排队等待。 | 未在真实服务验证前缀命中与线上真实流量分布。 |
| [A06](./A06.md) | 长时间稳定性 | **已通过（模拟/假时钟范围）** | **独立复测**：`tests/test_soak.py` 随全量 `pytest -q` 通过；修复后 [test_p1_integration.py](file:///data/muqi/projects/ai-infra-bench/tests/test_p1_integration.py#L150-L297) **5/5 次连续通过**（`2.08s–2.13s`），`aib soak` 4 窗口对账 `reconciled=True` 返回 `exit_code=0`；对抗验证缺遥测与缺稳态窗返回 `status="incomplete", passed=None, exit_code=2` 且重启状态保持 `"unknown"`；[A06.md](./A06.md#L3) 状态已同步。 | 12 小时平稳/退化/恢复/断档仅在 `DiscreteFakeClock` 虚拟时钟实测，**未在真实 GPU/12h 真实墙钟执行**。 |
| [A07](./A07.md) | Badcase 最小化 | **已通过（模拟范围）** | **独立复测**：`tests/test_minimize.py` 与 [test_p1_integration.py](file:///data/muqi/projects/ai-infra-bench/tests/test_p1_integration.py#L437-L481) 通过；对抗验证多轮噪声 + `Bearer sk-TOPSECRET-...` 经 `minimize_badcase` 缩减至 1 轮保留 `MUST_KEEP_TRIGGER`（`exit_code=0`），空 `messages` 触发 HTTP 400 不冒充目标失败，输出目录无密钥明文；`aib minimize --help` 屏蔽重依赖返回 `0`；[A07.md](./A07.md#L3) 状态已同步。 | 未在真实推理后端验证缩减复现。 |
| [A08](./A08.md) | 逐请求下钻 | **已通过（模拟范围）** | **独立复测**：`tests/test_request_drilldown.py`（含在 `26 passed` 与 `635 passed` 中）通过，新增 `--metric-path` 隔离至 `tmp_path` 后仓库无残留文件；对抗验证 `build_request_event_from_metric` + `query_request_events` 严格隔离 `unknown`（`_cache_tokens_known=False`）、`miss`、`hit` 三组各为 `1`；P1 集成精准定位 `SLOW_REQ`（`e2e_ms >= 150.0`）与 `503 http_error`。 | 未在真实浏览器点击下钻抽屉截图；真实集群百万级并发盘占用未实测（[A08.md](./A08.md#L39) 引用千条本地耗时 `62.69 ms`）。 |
| [A09](./A09.md) | 历史趋势 | **已通过（模拟/离线范围）** | **独立复测**：`tests/test_trend.py` 与 [test_p2_integration.py](file:///data/muqi/projects/ai-infra-bench/tests/test_p2_integration.py#L203-L377) 通过；`aib trend examples/trend/v1..v4 --baseline v1 --max-throughput-drop-pct 5 --gpu-price-per-hour 1.8 --currency CNY` 复测返回 `TREND_RC=1`，`v3` (`91.0`, `-9.00%`) 首次触发、`v4` (`101.0`) 恢复、`swapped_regressions` 检出 `case-1`/`case-2` 对错互换；`2 GPU × 1.8 CNY/h @ 1000 tok/s` 精确算出 `500.0 tok/s/GPU` 与 `1.0 CNY/1M`；Studio `/api/trend` 与离线一致。 | 未在真实多机集群历史数据与浏览器视觉截图验证。 |
| [A10](./A10.md) | 自动回归定位 | **已通过（模拟/离线范围）** | **独立复测**：`tests/test_bisect.py` 与 [test_p2_integration.py](file:///data/muqi/projects/ai-infra-bench/tests/test_p2_integration.py#L237-L256) 通过；对抗验证双通过边界返回 `exit_code=2, verdict="invalid_boundary", status="incomplete"`，缺元数据返回 `exit_code=2, verdict="boundary_unverified"`；`aib bisect examples/bisect/versions.yaml` 因示例为占位路径返回 `exit_code=2`（预期缺测防护）；[A10.md](./A10.md#L3) 状态已同步。 | 仅用本地 mock 服务与临时 Git 仓库验证，未连接真实 GPU 构建脚本。 |
| [A11](./A11.md) | 配置搜索 | **已通过（模拟/离线范围）** | **独立复测**：`tests/test_tune.py` 与 [test_p2_integration.py](file:///data/muqi/projects/ai-infra-bench/tests/test_p2_integration.py#L378-L539) 通过；`aib tune examples/tune/search.yaml --dry-run` 复测返回 `TUNE_DRY_RC=0`、零副作用输出 `raw=16, invalid=4, unique_valid=12, scheduled=8, over_budget=4` 且对抗验证不创建 `--output-dir`；P2 集成淘汰更快但 P0 失败的 `cfg-fast-buggy` 并推荐 `cfg-safe`（`exit 0`），全不合规返回 `exit 1` (`recommended=None`)；[A11.md](./A11.md#L3) 状态已同步。 | 未在真实 GPU 上测量并发收益与 `/get_server_info` 硬件参数。 |

## 关键场景与复核方法

### 阶段 P0 · 正确性门禁、带压触发与 Studio 一致性

- **场景输入与复现命令**：
  ```bash
  /data/muqi/projects/ai-infra-bench/.venv/bin/python -m pytest tests/test_p0_integration.py -v
  ```
  - 另独立构造同准确率对错互换（`v1`: `case-1` P0 过、`case-2` P1 错，50%；`v2`: `case-1` P0 错、`case-2` P1 过，50%，含 `sk-TOPSECRET-99998888`）通过 `aib run` 与 `compare` 复核，并针对 Studio `POST /api/badcases` 注入 5 种 `custom_checker` 向量对抗核验。
- **预期与独立复测结果**：
  - `tests/test_p0_integration.py` **通过**（含在 P0+P2 `3 passed in 5.73s` 与全量 `635 passed` 中）：基线服务停机后离线 `compare` 与 Studio `/api/compare` 对“候选新错 P0、修好 P1（均 50%）”均返回 `exit_code == 1`；删除候选明细行/artifact 后两侧均退化为 `exit_code == 2`；全通过返回 `exit_code == 0`；带压 `cand_load_bug` 下 `c=1` 过、`c=8`（`bg_inflight >= 4`）触发 P0 失败并返回 `1`；Studio 拒绝 `stress` 内置隔离组 `cancel_recovery`（`400 invalid_param`）。
  - 对抗复核确认 5 种 `custom_checker` 向量（`cases[0].custom_checker`、`cases[0].assert.custom_checker`、`cases[0].turns[0].custom_checker`、`cases[0].turns[0].assert.custom_checker`、`allow_custom_checker=true`）在 `POST /api/badcases` 全部返回 **HTTP 400 `custom_checker_forbidden`**，产物目录零明文密钥泄露。

### 阶段 P1 · 流量回放、长稳窗口、下钻与自动最小化

- **场景输入与复现命令**：
  ```bash
  /data/muqi/projects/ai-infra-bench/.venv/bin/python -m pytest tests/test_p1_integration.py -v
  ```
- **预期与独立复测结果**：
  - **5/5 次连续复测全部通过**（`2.09s`、`2.13s`、`2.13s`、`2.08s`、`2.08s`）：
    1. `aib replay` 回放 4 条双会话轨迹返回 `exit_code == 2`（`status="partial"`, `http_failures=1`）；
    2. `query_request_events` 与 `get_request_event_detail` 精准定位 `SLOW_REQ`（`e2e_ms >= 150.0`）与 `503 http_error`；
    3. `aib soak` 短跑在分片 SSE 节拍（12ms）下完成 4 窗统计与对账（`reconciled=True`）并返回 `exit_code == 0`；
    4. `aib minimize` 剥离无关多轮与 `unused_weather_tool`，保留 `BUG_TRIGGER`（`exit_code == 0`），再由 `aib badcase` 重跑缩减 YAML 精确复现 `exit_code == 1`。
  - **对抗与模拟边界**：独立验证空 `messages` 触发 HTTP 400 不冒充目标失败、`evaluate_soak_windows` 缺遥测/缺稳态窗判 `incomplete` (`exit 2`) 且未知字段保持 `"unknown"`。12h 长稳仍仅由 `tests/test_soak.py` 假时钟验证，真实 12h 墙钟未执行。

### 阶段 P2 · 多版本趋势、二分定位、配置搜索与 Studio 联调

- **场景输入与复现命令**：
  ```bash
  /data/muqi/projects/ai-infra-bench/.venv/bin/python -m pytest tests/test_p2_integration.py -v
  /data/muqi/projects/ai-infra-bench/.venv/bin/python -m ai_infra_bench.cli trend examples/trend/v1 examples/trend/v2 examples/trend/v3 examples/trend/v4 --baseline v1 --max-throughput-drop-pct 5 --gpu-price-per-hour 1.8 --currency CNY
  /data/muqi/projects/ai-infra-bench/.venv/bin/python -m ai_infra_bench.cli tune examples/tune/search.yaml --dry-run
  ```
- **预期与独立复测结果**：
  - `tests/test_p2_integration.py` **2 passed**（含在 P0+P2 `3 passed in 5.73s` 中）：独立子进程 `aib studio --no-prometheus --headless` 服务 `/api/platform/info`（`capabilities.badcase/stress/request_drilldown/trend` 均为 `true`）与 `/`（`200`）；`trend` 与 `bisect` 在 `[100, 98, 86, 85]` 序列均锁定 `v3`（`exit 1`），缺一轮退化 `exit 2`；Studio `/api/trend` 跳转 ID 与离线一致；`aib tune` 淘汰更快但 P0 失败的 `cfg-fast-buggy` 并推荐 `cfg-safe`（`exit 0`），全不合规返回 `exit 1`。
  - 独立复测 `examples/trend/v1..v4` 返回 `TREND_RC=1`（`v3` 触发、`v4` 恢复、`case-1`/`case-2` 互换检出）；`examples/tune/search.yaml --dry-run` 返回 `TUNE_DRY_RC=0` 且无副作用。

## 测试、性能与兼容性

| 验证项目 | 版本、环境、命令 | 实测结果 | 未执行或跳过的原因 |
|---|---|---|---|
| Python 全量回归 | `.venv/bin/python` (3.12.13, pytest 9.1.1)：`.venv/bin/python -m pytest -q` | **独立复测**：**635 passed, 1 skipped**（耗时 167.23s，0 failed） | 1 skipped 为 [test_check_weight.py:6](file:///data/muqi/projects/ai-infra-bench/tests/test_check_weight.py#L6) 因 `.venv` 未安装可选 `torch` 跳过 |
| 最小安装依赖集（Python 3.10 与 3.12） | CPython 3.12.13 `.venv`：`pytest tests/test_cli.py tests/test_t07_t08_refactor_and_deps.py tests/test_result.py tests/test_compare.py tests/test_t01_t02_status_warmup.py -q`；CPython 3.10.20（`uv run --offline --no-project --with aiohttp --with PyYAML --with tqdm --with pytest` 无 `numpy`/`torch`）运行同一 5 项套件；`py_compile` + `ast.parse(..., feature_version=(3, 10))`；屏蔽重依赖 CLI `--help` | **独立复测**：3.12.13 **65 passed**（12.05s）；真实 CPython 3.10.20 仅核心依赖 **65 passed**（12.09s）；CPython 3.10.20 `py_compile` 与 AST 3.10 均 **107/107** 通过；屏蔽重依赖下 11 个新子命令 `--help` 返回 `0`。**引用主 Agent 记录**：主 Agent 另在完整 3.10/3.12 CI 矩阵均跑通 `635 passed, 1 skipped` 与 `pre-commit` | 本独立复测未另建含 `numpy`/`safetensors` 的全量 3.10 venv（仅用真实 CPython 3.10.20 复测了最小安装 CI 套件与全部 107 文件字节码编译） |
| Studio、UI、Docs 构建及 API | `tsc -p studio-ui/tsconfig.json --noEmit`；检查 [studio.html](file:///data/muqi/projects/ai-infra-bench/ai_infra_bench/monitor/assets/studio.html)；`npm --prefix docs run build`；`tests/test_p2_integration.py`、`tests/monitor/test_platform.py`（含在 `635 passed` 中） | **独立复测**：TypeScript 类型检查通过（`0`）；[studio.html](file:///data/muqi/projects/ai-infra-bench/ai_infra_bench/monitor/assets/studio.html) 为 `1,208,199` 字节单文件且无外链 `<script>`/`<link>`；VitePress `docs` 构建通过（`4.89s`, 0 死链）；`aib studio --no-prometheus --headless` HTTP `/api/platform/info` 与 `/` 返回 `200` | 未在真实浏览器中手工打开并截图交互界面（无浏览器驱动/手工视觉验证） |
| 历史结果读取、凭据脱敏、取消和资源回收 | `tests/test_result.py`、`tests/test_compare.py`（均含在 `65 passed` 与 `635 passed` 内）；对抗脱敏与取消核验 | **独立复测**：历史 v1 与 legacy 读取及不可比降级 (`exit 2`) 正常；`sk-TOPSECRET-99998888` 未在 `badcase`/`minimize`/`trend` 产物泄露；`stress` `cancel_event` 取消排空并保留证据；`bisect` 临时 worktree 与进程组在隔离测试清理；仓库根无 `.aib-metric.yaml`/`results` 残留 | 真实 SGLang/vLLM 服务进程与多节点拉起清理未实测 |
| 真实服务、持续时间、采集开销 | **未连接真实 GPU 服务**；核对 [pyproject.toml](file:///data/muqi/projects/ai-infra-bench/pyproject.toml#L11-L15)（核心依赖仅 `aiohttp`、`PyYAML`、`tqdm`） | **引用实现者记录**：[A08.md](./A08.md#L39) 本地千条采集开销 `62.69 ms`（`1,215.9 bytes/req`）；[A06.md](./A06.md#L57) 本地 2s 短测 `2.001228s` | 无 GPU / SGLang / vLLM 实机、无真实 12h 墙钟长跑，模拟计时不能作为真实吞吐或部署容量依据 |

**对现有用户的影响、迁移与回退**：[pyproject.toml](file:///data/muqi/projects/ai-infra-bench/pyproject.toml) 核心依赖保持严格精简（`aiohttp`、`PyYAML`、`tqdm`）；现有 `aib bench` / `aib run` / `aib compare` / `aib studio` 兼容历史 JSONL 与 legacy 记录；新增 11 个子命令为增量扩展，若需回退只需回滚工作区改动并重新打包 `studio.html`。

## 遗留问题与复测

| 严重程度 | 影响和复现方法 | 处理人及修复版本 | 复测证据与当前状态 |
|---|---|---|---|
| **高（曾阻断 P1 集成与全量 pytest）** | 首轮验收发现 `tests/test_p1_integration.py` 中 `_P1IntegrationServer` 单次写出 SSE 导致 `tpot_ms` 在 `0.01–0.02 ms` 间舍入跳变（`+100%`），触发 `aib soak` `tpot_degradation` 与 `non_recovery` 返回 `1`（`4/4` 次失败）。最短复现：`.venv/bin/python -m pytest tests/test_p1_integration.py -q`。 | 主 Agent 修复（分块写出 SSE 间隔 `0.012s` 并补充 `--result-dir`，见 [test_p1_integration.py](file:///data/muqi/projects/ai-infra-bench/tests/test_p1_integration.py#L150-L165)） | **已解决（独立复测通过）**：`tests/test_p1_integration.py` **5/5 次连续通过**（`2.08s–2.13s`），全量 `pytest -q` 取得 **635 passed, 1 skipped**。 |
| **中-高（曾存在 Studio `custom_checker` 入口校验绕过）** | 首轮对抗测试发现 [suite_config.py](file:///data/muqi/projects/ai-infra-bench/ai_infra_bench/monitor/suite_config.py#L715-L743) 的 `assert_no_custom_checker` 仅检查顶层 `cases[*].custom_checker` 与 `steps[*]`，漏检 `cases[*].assert.custom_checker`、`cases[*].turns[*].custom_checker` 与 `turns[*].assert.custom_checker`，导致 `POST /api/badcases` 返回 `201` 而非 `400 custom_checker_forbidden`。 | 主 Agent 修复（递归扫描嵌套 `Mapping`/`list` 全部节点，同步更新 [runner.py](file:///data/muqi/projects/ai-infra-bench/ai_infra_bench/monitor/runner.py#L2021-L2029) 与 `tests/test_badcase.py`） | **已解决（独立复测通过）**：独立对抗脚本向 `POST /api/badcases` 提交全部 5 种向量均返回 **400 `custom_checker_forbidden`**，`tests/test_badcase.py` + `tests/test_request_drilldown.py` **26 passed**。 |
| **低（文档与格式化同步）** | 首轮发现 `A02.md`、`A03.md`、`A05.md`、`A06.md`、`A07.md`、`A10.md`、`A11.md` 仍保留集成前“待集成至 `cli.py`/`result.py`”措辞；另主 Agent 同步修复 `docs/studio-api.md` 外链与 `test_request_drilldown.py` 临时文件参数。 | 主 Agent 修复并执行 `pre-commit` | **已解决（独立复测通过）**：核对 7 份子报告状态行均已同步；`npm --prefix docs run build` 返回 `0`（`4.89s`）；仓库无 `.aib-metric.yaml`/`results` 残留。 |
| **验证边界（未在当前环境执行）** | 1. 真实 GPU / SGLang / vLLM 服务端与 12 小时真实墙钟压测未执行（12h 仅在假时钟测试）；2. 真实浏览器手工打开 Studio UI 视觉及交互截图未执行；3. 全量安装集未在 Python 3.10 环境复跑（已用真实 CPython 3.10.20 复跑最小依赖 65 项 + 全文件字节码编译，引用主 Agent 完整 3.10 测试通过记录）。 | 需具备真机 GPU 与浏览器环境时补测 | **未执行（保留在限定范围交付说明中，不影响本地/模拟范围交付决策）** |
