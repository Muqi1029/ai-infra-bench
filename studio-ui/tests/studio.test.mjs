import { after, test } from "node:test";
import assert from "node:assert/strict";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer } from "vite";

// Use the project's TS/JSX compiler without opening a server or adding a test runtime.
const vite = await createServer({
  configFile: false,
  server: { middlewareMode: true, watch: null, hmr: false },
  optimizeDeps: { noDiscovery: true },
});
after(() => vite.close());

const { LiveSnapshot, appendPoint, serviceStatus, launchTarget } = await vite.ssrLoadModule("/src/lib/telemetry.ts");
const { buildLaunchPlan, createDefaultLaunchForm, chooseLaunchPreset } = await vite.ssrLoadModule("/src/lib/launchForm.ts");
const { PagedListController, canonicalQueryKey } = await vite.ssrLoadModule("/src/lib/pagedQuery.ts");
const { PerformanceMetrics } = await vite.ssrLoadModule("/src/components/PerformanceMetrics.tsx");

const service = {
  label: "worker-3",
  session_id: "session-a",
  base_url: "http://127.0.0.1:30000",
  mode: "pull",
  labels: { model: "test-model", revision: "fp8" },
  inference_reachable: "unknown",
};

test("a probe and a newer sample arriving before the first live response are retained", () => {
  const snapshot = new LiveSnapshot();
  snapshot.sessions.set(service.session_id, { session_id: service.session_id, server_info: { reachable: true } });
  snapshot.points.set(service.label, { point: { ts: 111, gen_throughput_tps: 0 }, receivedAt: 2_000 });
  const result = snapshot.merge({ ...service, last_sample_at: 110, series: [{ ts: 110 }] }, 3_000);
  assert.equal(result.inference_reachable, true);
  assert.equal(result.latest.gen_throughput_tps, 0);
  assert.equal(result.series.length, 2);
  assert.equal(serviceStatus(result, 32_000).stale, false);
  assert.equal(serviceStatus(result, 32_001).stale, true);
  assert.equal(snapshot.merge({ ...service, session_id: "b" }, 3_000).inference_reachable, "unknown");
});

test("delayed or duplicate ticks cannot move a service backwards or grow the chart unbounded", () => {
  let row = service;
  for (let ts = 1; ts <= 70; ts++) row = appendPoint(row, { ts }, 500);
  assert.equal(row.series.length, 60);
  assert.equal(row.series[0].ts, 11);
  assert.equal(appendPoint(row, { ts: 68 }, 600), row);
  const next = appendPoint(row, { ts: 70, kv_cache_pct: 91 }, 800);
  assert.equal(next.series.length, 60);
  assert.equal(next.series.at(-1).kv_cache_pct, 91);
  assert.equal(serviceStatus(next, 800).attention, true);
});

test("launch carries the selected service and validates a replacement address", () => {
  const target = launchTarget(service);
  const form = { ...createDefaultLaunchForm(), bConc: "1, 8 16" };
  const plan = buildLaunchPlan(target, form, service.base_url);
  assert.equal(plan.ok, true);
  assert.equal(plan.payload.target, service.label);
  assert.equal(plan.payload.base_url, service.base_url);
  assert.equal(plan.payload.model, "test-model");
  assert.equal(plan.payload.revision, "fp8");
  assert.deepEqual(plan.payload.params.max_concurrency, [1, 8, 16]);
  for (const url of [undefined, "http://localhost:30002"]) {
    const changed = buildLaunchPlan(target, form, url);
    assert.equal(changed.ok, false);
    assert.equal(changed.firstErrorField, "job-online-trigger");
    assert.equal(changed.payload, undefined);
  }
  assert.equal(buildLaunchPlan(target, { ...form, bConc: ",," }, service.base_url).firstErrorField, "b-conc");
});

test("push-only monitoring cannot produce a runnable plan without an inference URL", () => {
  const push = { ...service, base_url: "push://worker-3", mode: "push" };
  const preset = launchTarget(push);
  const form = createDefaultLaunchForm();
  assert.equal(preset.baseUrl, "");
  assert.equal(buildLaunchPlan(preset, form, push.base_url).firstErrorField, "job-base-url");
  const corrected = buildLaunchPlan({ ...preset, baseUrl: service.base_url }, form, push.base_url);
  assert.equal(corrected.ok, true);
  assert.equal(corrected.payload.base_url, service.base_url);
});

test("switching presets keeps the original suite available and correctness omits bench", () => {
  const preservedSteps = [{ type: "bench", params: { max_concurrency: [5] } }];
  const prev = { ...createDefaultLaunchForm(), preservedStepMode: true, preservedSteps };
  const next = chooseLaunchPreset(prev, "correctness");
  assert.deepEqual(next.preservedSteps, preservedSteps);
  assert.equal(next.preservedStepMode, false);
  assert.equal(next.enableBench, false);
  assert.equal(next.enableEvalDs, true);
});

test("clearing search restores the same query key used for unfiltered job events", () => {
  const query = new PagedListController({ getId: (job) => job.job_id });
  assert.equal(canonicalQueryKey({ q: " ", status: undefined }), query.getState().queryKey);
  assert.notEqual(canonicalQueryKey({ status: "failed" }), query.getState().queryKey);
});

test("one measurement shows once and zero baselines retain absolute units", () => {
  const point = {
    output_throughput_tps: { baseline: 0, candidate: 22, delta: 22, delta_pct: null, direction: "improved" },
    failure_rate: { baseline: 0, candidate: 0, delta_pp: 0, direction: "unchanged" },
  };
  const metrics = (single) => renderToStaticMarkup(createElement(PerformanceMetrics, { point, single, stat: "p95" }));
  const single = metrics(true);
  assert.match(single, /实测值/);
  assert.equal(single.match(/22.0 tok\/s/g)?.length, 1);
  assert.doesNotMatch(single, /候选 B|基线 A|改善/);
  const dual = metrics(false);
  assert.match(dual, /\+22.0 tok\/s/);
  assert.match(dual, /基线为 0/);
  assert.match(dual, /0.00 pp/);
  assert.doesNotMatch(dual, /NaN|Infinity/);
});
