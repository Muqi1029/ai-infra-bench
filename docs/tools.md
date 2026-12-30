# 请求与诊断工具

覆盖单请求管道调试、本地实时监控面板、零 PyTorch 多卡通信压测、GPU 检测与模型权重审计。

## 单次请求调试 (`aib req`)

::: code-group

```bash [文本 Prompt]
aib req \
  --base-url http://127.0.0.1:30000 \
  --model your-model \
  --prompt "What is prefix caching?"
```

```bash [文件与管道 Stdin]
# 从 JSON 文件发送
aib req --payload-path request.json

# 从 stdin 读取 JSON 请求体（以下等价）
cat request.json | aib req --payload-path - --model your-model
cat request.json | aib req

# 从 stdin 读取纯文本 prompt
cat prompt.txt | aib req --prompt - --max-tokens 128
```

```bash [覆盖参数 / 思考模式]
aib req \
  --prompt "Solve x + 2 = 5" \
  --disable-thinking \
  --override-payload '{"temperature":0,"seed":42}'
```

:::

- 默认流式输出；支持 `--disable-stream`（单次 JSON）、`--raw`（原始 SSE）与 `--no-print`（仅打印指标）。含 `prompt` 且不含 `messages` 的请求自动路由至 `/v1/completions`。
- 进程退出码与请求成功与否绑定：`0` 表示收到完整正常响应，`1` 表示连接失败、非 200 状态、流异常中断或生成被中止（可用于探活脚本），`2` 表示 CLI 参数或输入文件错误。

## 实时监控与压测对比平台 (`aib monitor` / `aib studio`)

单命令在固定 CPU 服务器或开发机上启动 **Prometheus（`:9090`）+ Grafana（`:3000`）+ 跨集群注册中心与 Web 压测/正确性工作台（`:9091`）**：支持所有推理服务启动自动注册上线持续监控，并在网页端一键发起 `bench` / `slo` / `eval-dataset` / `eval-logits` / `eval-hidden-states`、固化窗口监控切片至 SQLite 进行跨版本对比。

::: code-group

```bash [1. 启动监控与压测平台]
# 部署在固定 IP 节点（后台自动进入无头模式，访问 http://<ip>:9091 打开 Studio Web 界面）
aib monitor --listen-address 0.0.0.0 --allow-remote
# 等价别名：aib studio --listen-address 0.0.0.0 --allow-remote
```

```bash [2. 零侵入包裹启动自动注册 (推荐)]
# 任意 GPU 节点启动推理服务时自动提取端口/模型/硬件规格，就绪后自动注册监控（直连 Pull 或跨 NAT Push），停机自动下线
aib monitor --server http://<monitor-ip>:9091 --labels cluster=bj -- \
  python3 -m sglang.launch_server --model-path /models/Qwen3-8B --port 30000 --enable-metrics

# 也可预设环境变量
export AIB_MONITOR_URL=http://<monitor-ip>:9091
aib monitor -- vllm serve /models/Qwen3-8B --port 8000
```

```bash [3. CLI 主动上报 / 独立注册]
# 终端执行压测或正确性校验并同步持久化至中心平台对比
aib bench --base-url http://127.0.0.1:30000 --dataset random --report-to http://<monitor-ip>:9091
aib eval-dataset --evals gsm8k --base-url http://127.0.0.1:30000 --report-to http://<monitor-ip>:9091

# Python 内嵌或已运行实例手动上报监控
python3 -c 'from ai_infra_bench.monitor import auto_register; auto_register("http://<monitor-ip>:9091", port=30000)'
curl -X POST http://<monitor-ip>:9091/api/register -d '{"url":"http://10.12.8.5:30000","labels":{"cluster":"bj"}}'
```

:::

| 选项 | 说明 |
| --- | --- |
| `--server URL -- <cmd>` | 包裹推理进程启动并自动完成就绪探测、硬件/参数上报、Pull/Push 协商注册与停机注销（支持 `$AIB_MONITOR_URL`） |
| `--registry-port` / `--port 9091` | Studio Web 界面、`/api/register`、`/api/push` 与压测对比 API 端口 |
| `--labels KEY=VALUE ...` | 为目标附加维度标签（如 `cluster`、`model`，支持 `$AIB_MONITOR_LABELS` 与大盘下拉筛选） |
| `--dashboard PATH` | 导入自定义 Grafana JSON 文件或目录；浏览器内修改保存后重启不丢失 |
| `--runtime auto\|system\|download` | 自动复用系统二进制或下载经 SHA256 校验的 Prometheus / Grafana |
| `--no-prometheus` / `--no-grafana` | 仅启动轻量 Web 工作台与注册中心（无需外部二进制）/ 仅关闭 Grafana |

## 多卡互联通信压测 (`aib comm-bench` / `aib gpu-comm`)

纯标准库 + CUDA Driver (`libcuda.so.1`) + 原生 `libnccl.so.2`（无需 PyTorch，亦可按需切换 `--backend torch`）的一键多卡通信诊断工具，覆盖环境拓扑体检、卡间物理 P2P 拷贝、NCCL 集合通信与跨 NUMA 部署决策：

::: code-group

```bash [1. 一键全套诊断 (推荐)]
# 自动体检 GPU 负载/PCIe 带宽位宽/SHM/拓扑/P2P，并对比同 NUMA vs 跨 NUMA vs 全卡 NCCL 性能
aib comm-bench suite
aib comm-bench suite --op all_reduce,all_to_all --sizes 64K,2M,128M --h2d -o comm-report.json
```

```bash [2. 只读环境与拓扑体检]
# 零显存分配，可安全运行于线上业务节点
aib comm-bench info
aib comm-bench info --json
```

```bash [3. 卡间物理 P2P & H2D/D2H]
# 测单向/双向 P2P 物理带宽，对比 P2P 开关差异并检查 Host<->Device PCIe DMA
aib comm-bench p2p --pairs 0:1,0:2,0:4 --p2p compare --h2d

# 输出完整 N x N 物理带宽矩阵
aib comm-bench p2p --gpus 0-3 --matrix --sizes 128M

# 单卡按指定大小和轮次测试 H2D/D2H
aib comm-bench p2p --gpus 0 --h2d --sizes 64K,2M --iters 30
```

```bash [4. NCCL 集合通信压测]
# 模拟 TP (all_reduce) 与 MoE EP (all_to_all)，输出 Min/P50/P95/Avg 延迟与 AlgBW/BusBW
aib comm-bench nccl --gpus 0-3 --op all_reduce,all_to_all --dtype bf16 --sizes 64K,2M,128M

# 支持透传 NCCL 调优/调试变量（默认注入 NCCL_CUMEM_HOST_ENABLE=0 防跨 NUMA 崩溃）
aib comm-bench nccl --gpus all --cumem 0 --env NCCL_DEBUG=WARN
```

:::

- 支持算子：`all_reduce`、`all_gather`、`reduce_scatter`、`all_to_all`、`broadcast`、`reduce`、`send_recv`；带宽统一采用十进制 `GB/s = 10^9 bytes/s` 与 `nccl-tests` / `nvbandwidth` 口径一致。
- 默认优先加载系统或虚拟环境内的原生 `libnccl.so.2`（不导入 PyTorch），若未找到则自动回退到 `torch.distributed`，也可通过 `--backend nccl|torch` 显式指定。
- `--gpus` 使用当前进程可见的 CUDA 序号，`--pairs` 中的两张卡都要包含在所选范围内。请在启动命令前设置 `CUDA_VISIBLE_DEVICES` 和 `CUDA_DEVICE_ORDER`。
- `--matrix` 默认测单向传输，按最大尺寸展示 P50 带宽。未测方向显示 `N/A`，`--p2p compare` 分表展示开关两种结果。双向带宽按两个方向的总字节数除以两次拷贝全部完成的耗时计算。
- NCCL 的 JSON 记录同时包含请求大小 `requested_size_bytes` 和实际大小 `size_bytes`。仅 `all_gather`、`reduce_scatter` 和 `all_to_all` 要求元素数能被卡数整除。
- `suite` 在单卡上仍可通过 `--h2d` 测试主机传输。若 P2P 或某个 NCCL 组测试失败，命令保留其余结果并返回退出码 1。

| 子命令 / 选项 | 说明 |
| --- | --- |
| `info` | 只读体检：GPU 负载/显存/PCIe 当前与最大位宽、`/dev/shm`、拓扑矩阵、NUMA 分组与 CUDA P2P 访问矩阵 |
| `p2p` | 直连 `libcuda` 测量单向/双向 P2P 带宽与延迟；支持 `--pairs`、`--mode unidir\|bidir\|both`、`--p2p enable\|disable\|compare`、`--matrix`、`--h2d` |
| `nccl` | 多进程 NCCL 集合通信压测；支持 `--gpus 0-3\|all`、`--op`（逗号多选）、`--dtype fp16\|bf16\|fp32\|int8`、`--cumem 0\|1\|auto`、`--env KEY=VALUE`、`--timeout` |
| `suite` | 一键串联 `info` + 代表性 `p2p` + 同 NUMA/跨 NUMA/全卡 `nccl` 对比，并输出 TP 切分建议 |
| `--sizes` / `--iters` / `--warmup` | 数据大小列表（如 `64K,2M,128M` 或纯 MiB 数字 `2,128`）、统计轮次与预热次数 |
| `--json` / `-o PATH` | 向标准输出打印或持久化保存完整结构化 JSON 诊断报告 |

## 硬件、权重与辅助工具

::: code-group

```bash [GPU 与权重检查]
# 纯标准库 + NVIDIA 驱动直检显卡规格与拓扑
aib check-device --json

# 轻量统计 safetensors / .bin 模型参数量
aib check-weight /path/to/model

# 查看分片编号，或用数字/区间/首尾快捷方式只检查指定 safetensors
aib check-weight /path/to/model -l
aib check-weight /path/to/model -s 1
aib check-weight /path/to/model -s 1-3,16
aib check-weight /path/to/model -s first,last
```

```bash [Tokenizer 编解码]
aib token --tokenizer /path/to/tokenizer "Hello world"
echo '[1, 2, 3]' | aib token --tokenizer /path/to/tokenizer --decode -
```

```bash [SGLang 权重逐张量校验]
# 1. 导出基线权重（默认包含 target、Engram 和 Draft）
aib verify-weights http://127.0.0.1:30000 -o baseline.json -k check123

# 2. 文件 vs 在线服务 / 离线双文件 / 双在线服务对比
aib verify-weights baseline.json http://127.0.0.1:30000 -k check123 --require-engram --require-draft
aib verify-weights baseline.json candidate.json
aib verify-weights http://10.0.0.1:30000 http://10.0.0.2:30000 -k check123
```

```bash [SGLang Profile & Token ID 导出]
aib profile-sgl --base-url http://127.0.0.1:30000 --num-steps 5
aib reply --base-url http://127.0.0.1:30000 --payload-path requests.jsonl -o reply.jsonl
```

:::
