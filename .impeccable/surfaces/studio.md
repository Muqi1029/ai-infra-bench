# Surface Brief: AI Infra Bench Studio (`ai_infra_bench/monitor/assets/studio.html`)

- **Scope**: Whole single-page operational workbench (`studio-ui/` -> `ai_infra_bench/monitor/assets/studio.html`)
- **Visitor Mode**: `Operate` (`code-led`)
- **Audience & Scene**: LLM inference engineers operating GPU backends across internal clusters over SSH tunnels, switching rapidly between terminal sessions and the browser to verify throughput, KV cache pressure, and numerical alignment.
- **Primary Tasks**:
  1. Monitor auto-registered and manually added inference backends in real time (`tok/s`, `KV Cache %`, `Prefix Hit %`, `Running/Waiting` requests).
  2. Configure and launch serialized `bench`, `eval-dataset`, `eval-logits`, `eval-hidden-states`, and `slo` jobs without form clutter.
  3. Compare Candidate vs. pinned Baseline sessions across configuration diffs, Pareto frontiers, load-sweep curves, and windowed server KV peaks.
  4. Audit dataset accuracy, `length` truncation rates, `<think>`-stripped answers, and token-position Top-K logprobs.
- **Confirmed Structural Constraints**:
  - Compact left navigation rail + flat single-layer main workspace + right slide-over Sheets (Drawers) for secondary configuration, live job console logs, CLI onboarding commands, and case/logits diff inspection.
  - Zero nested cards, zero Unicode/emoji icon substitutes, 100% offline bundle.

## Direction contract

THESIS: See inference reachability and recent workload first. Pick a service and launch a test with the same target.

OWN-WORLD: Graphite navigation rail, mineral canvas, white or midnight panels. Cobalt ties the selected service to its throughput trace. Teal distinguishes cache hits. Geist for controls, tabular Geist Mono for measurements.

STORY: Inspect live services, open a prefilled test, verify the plan, follow the job, then compare its results against a baseline. Secondary controls open in context.

FIRST VIEWPORT: A compact rail beside the service list. Each row pairs status and load with a test action. Selecting a row links its real samples to two synchronized charts below. On small screens the list stacks measurements and keeps testing within reach. With no services, show one direct connection form and a CLI alternative.

FORM: Fleet telemetry ledger, position 1, seed: none (unavailable).

FINISH: unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, DESIGN.md, and every shipping raster carrying its provenance
