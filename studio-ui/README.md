# AIB Studio UI (`studio-ui/`)

Frontend workspace for **AI Infra Bench Studio** (`aib monitor` / `aib studio` / `aib platform`), built with:

- **React 19 + TypeScript**
- **Radix UI** (`Select`, `Dialog` / Slide-over `Sheet`, `Switch`, `Tabs`, `Label`)
- **Tailwind CSS v4**
- **Lucide React** (1.75px vector icon system)
- **Recharts** (live telemetry curves, Pareto frontiers, and load-sweep charts)
- **Vite + `vite-plugin-singlefile`** (bundles JS and CSS into a 100% offline-capable single HTML asset served directly by `ai_infra_bench/monitor/registry_server.py`)

## Using Studio

Open `/studio` on the running registry to land on the workspace overview (**主页**) with live KPIs
and quick access to all five views. In **服务监控**, click any service row to open its dedicated
real-time telemetry dashboard with built-in anomaly detection rules (KV Cache, queue backlog,
retracted requests, and heartbeat timeout), alert acknowledgement/silencing, and chart spotlighting.
Choose **测试** on a row to review the target, configure the workload, and submit a test.
Push-only registrations need a reachable inference address; changing the address clears temporary
credentials.

Open the task log from the sidebar or **任务与历史**, and switch between live logs and extracted
**CLI 汇总表**. In **版本对比**, compare baseline A against candidate B with headline delta metrics,
load-sweep charts, full **CLI 完整输出**, side-by-side word-level diff in **正确性对比**, and
release-gate checks. Clear the candidate to inspect a single version.

## Build

Requires Node.js >= 20 (for example `nvm use 22`):

```bash
cd studio-ui
npm ci
npm test
npm run build
```

`npm run build` outputs directly to `../ai_infra_bench/monitor/assets/studio.html`. End users installing `ai-infra-bench` do not need Node.js or external internet access at runtime.


`npm test` checks telemetry updates, service selection, launch plans, history filters and
single-version results using the Node test runner and Vite. From the repository root, run
`python -m pytest -q tests/monitor` to verify the server and the packaged interface.
