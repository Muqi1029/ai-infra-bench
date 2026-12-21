# AIB Studio UI (`studio-ui/`)

Frontend workspace for **AI Infra Bench Studio** (`aib monitor` / `aib studio` / `aib platform`), built with:

- **React 19 + TypeScript**
- **Radix UI** (`Select`, `Dialog` / Slide-over `Sheet`, `Switch`, `Tabs`, `Label`)
- **Tailwind CSS v4**
- **Lucide React** (1.75px vector icon system)
- **Recharts** (live telemetry curves, Pareto frontiers, and load-sweep charts)
- **Vite + `vite-plugin-singlefile`** (bundles JS and CSS into a 100% offline-capable single HTML asset served directly by `ai_infra_bench/monitor/registry_server.py`)

## Using Studio

Open `/studio` on the running registry. Select a service to inspect throughput and cache history.
The arrow keys move between services when a service name has focus. Pausing the charts keeps
the list live. Choose **测试** on a row or **发起测试** in the selected service to review the
target, configure the workload and submit a test. Push-only registrations need a reachable
inference address. Changing the address clears temporary credentials.

Open the task log from the navigation bar or **任务与历史**. Scrolling up freezes the log while
you read. In history, choose a baseline A, then a candidate B to compare measurements.
Clear the candidate to inspect a single version.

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
