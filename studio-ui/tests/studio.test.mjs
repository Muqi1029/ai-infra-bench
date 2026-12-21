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
const { HomeView } = await vite.ssrLoadModule("/src/views/HomeView.tsx");
const {
  DEFAULT_ALERT_RULES,
  evaluateTargetAlerts,
  getAlertFingerprint,
  partitionAlertsByState,
} = await vite.ssrLoadModule("/src/lib/anomalyDetection.ts");
const { computeSideBySideDiff } = await vite.ssrLoadModule("/src/lib/textDiff.ts");
const {
  extractCliTablesFromLogs,
  formatCompareCliReport,
  formatSingleLoadPointCliReport,
} = await vite.ssrLoadModule("/src/lib/cliReport.ts");
const { computeWorkspaceOverview } = await vite.ssrLoadModule("/src/lib/workspaceOverview.ts");
const { buildMonitorCommand, buildRegisterCurlCommand } = await vite.ssrLoadModule("/src/lib/podRegisterCmd.ts");
const { parseStudioUrl, serializeStudioUrl } = await vite.ssrLoadModule("/src/lib/urlState.ts");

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

test("anomalyDetection detects KV, queue, retracted, and stale alerts with ack/silence expiry", () => {
  const now = 200_000;
  const hot = {
    ...service,
    receivedAt: now - 1000,
    telemetry_age_s: 1,
    telemetry_freshness: "fresh",
    inference_reachable: true,
    latest: {
      ts: 199,
      kv_cache_pct: 94.5,
      waiting_reqs: 18,
      retracted_reqs: 2,
      running_reqs: 40,
      gen_throughput_tps: 1200,
    },
    series: [
      {
        ts: 199,
        kv_cache_pct: 94.5,
        waiting_reqs: 18,
        retracted_reqs: 2,
        running_reqs: 40,
        gen_throughput_tps: 1200,
      },
    ],
  };

  const evalRes = evaluateTargetAlerts(hot, DEFAULT_ALERT_RULES, now);
  assert.equal(evalRes.activeAlerts.length, 3);
  assert.equal(evalRes.criticalCount, 2);
  assert.equal(evalRes.warningCount, 1);

  const states = {
    [getAlertFingerprint(evalRes.activeAlerts[0])]: { status: "acknowledged", updatedAt: now },
    [getAlertFingerprint(evalRes.activeAlerts[1])]: {
      status: "silenced",
      updatedAt: now,
      silencedUntil: now + 15 * 60_000,
    },
  };
  const partNow = partitionAlertsByState(evalRes.activeAlerts, states, now);
  assert.equal(partNow.unhandledAlerts.length, 1);
  assert.equal(partNow.acknowledgedCount, 1);
  assert.equal(partNow.silencedCount, 1);

  const partExpired = partitionAlertsByState(evalRes.activeAlerts, states, now + 16 * 60_000);
  assert.equal(partExpired.unhandledAlerts.length, 2);

  const stale = { ...hot, telemetry_age_s: 45, receivedAt: now };
  const staleEval = evaluateTargetAlerts(stale, DEFAULT_ALERT_RULES, now);
  assert.ok(staleEval.activeAlerts.some((a) => a.ruleKey === "heartbeat_timeout"));
});

test("computeSideBySideDiff handles identical, JSON, and CJK strings", () => {
  const same = computeSideBySideDiff("hello world", "hello world");
  assert.equal(same.similarityPct, 100);
  assert.equal(same.removedCount, 0);
  assert.equal(same.addedCount, 0);

  const jsonDiff = computeSideBySideDiff('{"graceful_sec":30}', '{"graceful_sec":"30"}');
  assert.ok(jsonDiff.similarityPct > 50 && jsonDiff.similarityPct < 100);
  assert.ok(jsonDiff.candidateSegments.some((s) => s.kind === "added" && s.text.includes('"')));

  const cjk = computeSideBySideDiff("最终变化为 +5%", "最终变化为 0%");
  assert.ok(cjk.baselineSegments.some((s) => s.kind === "removed"));
  assert.ok(cjk.candidateSegments.some((s) => s.kind === "added"));
});

test("cliReport formats aib compare, Benchmark Summary, and extracts log tables", () => {
  const compareData = {
    baseline_session_id: "s-a",
    candidate_session_id: "s-b",
    baseline_session: { model: "Qwen3-32B", revision: "v1.0" },
    candidate_session: { model: "Qwen3-32B", revision: "v1.4" },
    config_diffs: [],
  };
  const point = {
    load_key: "c=32",
    display_load_key: "random 1024/256 · c=32",
    mode: "concurrency",
    max_concurrency: 32,
    request_rate: null,
    rounds: 1,
    baseline_rounds: 1,
    candidate_rounds: 1,
    output_throughput_tps: { baseline: 1000, candidate: 1250, delta: 250, delta_pct: 25, direction: "improved" },
    total_token_throughput_tps: { baseline: 2000, candidate: 2500, delta: 500, delta_pct: 25, direction: "improved" },
    request_throughput_rps: { baseline: 4, candidate: 5, delta: 1, delta_pct: 25, direction: "improved" },
    goodput_rps: { configured: false, baseline: null, candidate: null, delta: null, direction: "unknown" },
    ttft_ms: {
      mean: { baseline: 100, candidate: 80 },
      p50: { baseline: 95, candidate: 75 },
      p95: { baseline: 120, candidate: 96, delta_pct: -20, direction: "improved" },
      p99: { baseline: 150, candidate: 120 },
    },
    tpot_ms: {
      mean: { baseline: 12, candidate: 10 },
      p50: { baseline: 11, candidate: 9 },
      p95: { baseline: 15, candidate: 12, delta_pct: -20, direction: "improved" },
      p99: { baseline: 18, candidate: 14 },
    },
    itl_ms: {
      mean: { baseline: 11, candidate: 9 },
      p50: { baseline: 10, candidate: 8 },
      p95: { baseline: 14, candidate: 11, delta_pct: -21.4, direction: "improved" },
      p99: { baseline: 17, candidate: 13 },
    },
    latency_ms: {
      mean: { baseline: 3000, candidate: 2500 },
      p50: { baseline: 2900, candidate: 2400 },
      p95: { baseline: 3800, candidate: 3100, delta_pct: -18.4, direction: "improved" },
      p99: { baseline: 4200, candidate: 3500 },
    },
    failure_rate: { baseline: 0, candidate: 0, delta_pp: 0, direction: "unchanged" },
    telemetry: { kv_cache_peak_pct: { baseline: 70, candidate: 62, delta_pp: -8, direction: "improved" } },
  };

  const cmp = formatCompareCliReport(compareData, point, "p95");
  assert.match(cmp, /aib compare/);
  assert.match(cmp, /IMPROVED/);
  assert.match(cmp, /ITL P95/);

  const single = formatSingleLoadPointCliReport(compareData, point, "candidate");
  assert.match(single, /Benchmark Summary/);
  assert.match(single, /Latency & Token Metrics/);
  assert.match(single, /TPOT\(ecl the ttft\)/);

  const sampleLog = "info line\n+--------+-------+\n| Metric | Value |\n+--------+-------+\n| TPS    | 1250  |\n+--------+-------+\ndone\n";
  const extracted = extractCliTablesFromLogs(sampleLog);
  assert.match(extracted, /\| Metric \| Value \|/);
  assert.doesNotMatch(extracted, /info line/);
});

test("workspaceOverview, podRegisterCmd, urlState, and HomeView SSR work together", () => {
  const sessions = [
    { session_id: "s1", model: "Qwen3", revision: "v1", started_at: 100, is_baseline: true, peak_output_tps: 1000, bench_count: 1, eval_count: 0 },
    { session_id: "s2", model: "Qwen3", revision: "v2", started_at: 200, is_baseline: false, peak_output_tps: 1250, bench_count: 1, eval_count: 1 },
  ];
  const overview = computeWorkspaceOverview(
    [{ ...service, labels: { cluster: "hz-a" }, latest: { ts: 10, gen_throughput_tps: 800, kv_cache_pct: 50, running_reqs: 8 }, receivedAt: 1000, telemetry_age_s: 1 }],
    sessions,
    [{ job_id: "j1", status: "running" }],
    1500
  );
  assert.equal(overview.onlineServices, 1);
  assert.equal(overview.clusterCount, 1);
  assert.equal(overview.totalThroughputTps, 800);
  assert.equal(overview.runningJobs, 1);
  assert.equal(overview.throughputGainPct, 25);

  const sglangCmd = buildMonitorCommand({ studioUrl: "http://127.0.0.1:9091", engine: "SGLang", cluster: "hz-a" });
  assert.match(sglangCmd, /^aib monitor --server http:\/\/127\.0\.0\.1:9091/);
  assert.match(sglangCmd, /sglang\.launch_server/);
  const vllmCmd = buildMonitorCommand({ studioUrl: "http://127.0.0.1:9091", engine: "vLLM", cluster: "sh-b" });
  assert.match(vllmCmd, /vllm serve/);
  assert.match(buildRegisterCurlCommand({ studioUrl: "http://127.0.0.1:9091" }), /\/api\/register/);

  const def = parseStudioUrl("");
  assert.equal(def.view, "home");
  const cli = parseStudioUrl("?view=compare&tab=cli&base=s1&candidate=s2");
  assert.equal(cli.view, "compare");
  assert.equal(cli.compareTab, "cli");
  assert.match(serializeStudioUrl(cli, "/studio"), /tab=cli/);

  const html = renderToStaticMarkup(
    createElement(HomeView, {
      targets: [],
      sessions,
      jobs: [{ job_id: "j1", status: "running" }],
      baseSessionId: "s1",
      candSessionId: "s2",
      onNavigate: () => {},
    })
  );
  assert.match(html, /性能压测、实时监控与版本验证/);
  assert.match(html, /v1 vs v2/);
  assert.match(html, /\+25\.0%/);
});
