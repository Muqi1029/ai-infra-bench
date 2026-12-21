/** Pure form parsing, strict zero-preserving validation, config reuse, and CLI/curl builders. */

export const MANUAL_TARGET_VALUE = "__manual__";

export type LoadMode = "concurrency" | "qps";
export type QuickPresetId = "perf" | "correctness" | "combined" | "release" | "stress" | "custom";
export type ThinkingMode = "default" | "enable" | "disable";

export interface LaunchTargetPreset {
  onlineTarget: string;
  baseUrl: string;
  sessionName: string;
  model: string;
  revision: string;
}

export interface PreservedSuiteStep {
  type: string;
  params: Record<string, any>;
}

export interface CustomHeaderRow {
  id: string;
  key: string;
  value: string;
}

export interface LaunchFormState {
  forceNew: boolean;
  // Capability switches
  enableBench: boolean;
  enableEvalDs: boolean;
  enableLogits: boolean;
  enableHidden: boolean;
  enableBadcase: boolean;
  enableSlo: boolean;
  enableStress: boolean;
  // Bench
  loadMode: LoadMode;
  bDataset: string;
  bWorkloadName: string;
  bConc: string;
  bQps: string;
  bQpsCapEnabled: boolean;
  bQpsConcCap: string;
  bNumReq: string;
  bInLen: string;
  bOutLen: string;
  bWarmup: string;
  bRepeat: string;
  bSeed: string;
  bCacheRatio: string;
  bRangeRatio: string;
  bBurstiness: string;
  bGoodput: string;
  bNoFlush: boolean;
  bOverridePayload: string;
  // Eval dataset
  dsSelected: string[];
  edNumQ: string;
  edNumShots: string;
  edConc: string;
  edRepeat: string;
  edDatasetPath: string;
  // Logits / hidden states
  elRefUrl: string;
  elPrompt: string;
  elAtol: string;
  elRtol: string;
  elMaxTok: string;
  elTopk: string;
  elThinkingMode: ThinkingMode;
  // Badcase regression suite
  bcSuiteId: string;
  bcYaml: string;
  bcRepeat: string;
  bcConc: string;
  // SLO
  sloParam: string;
  sloMin: string;
  sloMax: string;
  sloNumReq: string;
  sloWarmup: string;
  sloTtft: string;
  // Stress + probes
  stressConcurrency: string;
  stressDuration: string;
  stressProbeInterval: string;
  stressProbeConcurrency: string;
  stressSpecialtyGroups: string[];
  stressCasesYaml: string;
  // Optional transient runtime credentials (never stored when reusing config!)
  apiKey: string;
  customHeaders: CustomHeaderRow[];
  // Optional YAML suite mode
  yamlMode: boolean;
  yamlText: string;
  // Preserved full-step reuse mode (F07)
  preservedSteps: PreservedSuiteStep[] | null;
  preservedStepMode: boolean;
  preservedReasons: string[];
  simpleFormLossWarnings: string[];
}

export function createDefaultLaunchForm(): LaunchFormState {
  return {
    forceNew: false,
    enableBench: true,
    enableEvalDs: false,
    enableLogits: false,
    enableHidden: false,
    enableBadcase: false,
    enableSlo: false,
    enableStress: false,
    loadMode: "concurrency",
    bDataset: "random",
    bWorkloadName: "",
    bConc: "1 8 32",
    bQps: "2 4",
    bQpsCapEnabled: false,
    bQpsConcCap: "",
    bNumReq: "64",
    bInLen: "1024",
    bOutLen: "256",
    bWarmup: "5",
    bRepeat: "1",
    bSeed: "42",
    bCacheRatio: "0",
    bRangeRatio: "1",
    bBurstiness: "1",
    bGoodput: "",
    bNoFlush: false,
    bOverridePayload: "",
    dsSelected: ["gsm8k"],
    edNumQ: "50",
    edNumShots: "5",
    edConc: "32",
    edRepeat: "1",
    edDatasetPath: "",
    elRefUrl: "",
    elPrompt: "The capital of France is",
    elAtol: "0.01",
    elRtol: "0",
    elMaxTok: "8",
    elTopk: "3",
    elThinkingMode: "default",
    bcSuiteId: "__yaml__",
    bcYaml: "",
    bcRepeat: "1",
    bcConc: "1",
    sloParam: "qps",
    sloMin: "1",
    sloMax: "32",
    sloNumReq: "50",
    sloWarmup: "3",
    sloTtft: "800",
    stressConcurrency: "1 8",
    stressDuration: "30s",
    stressProbeInterval: "5s",
    stressProbeConcurrency: "1",
    stressSpecialtyGroups: ["long_context_boundary", "streaming_thinking_tools"],
    stressCasesYaml: "",
    apiKey: "",
    customHeaders: [],
    yamlMode: false,
    yamlText: "",
    preservedSteps: null,
    preservedStepMode: false,
    preservedReasons: [],
    simpleFormLossWarnings: [],
  };
}

export function applyQuickPreset(
  prev: LaunchFormState,
  preset: QuickPresetId
): LaunchFormState {
  const clearPreserved = {
    preservedSteps: null,
    preservedStepMode: false,
    preservedReasons: [] as string[],
    simpleFormLossWarnings: [] as string[],
  };
  if (preset === "perf") {
    return {
      ...prev,
      ...clearPreserved,
      yamlMode: false,
      enableBench: true,
      enableEvalDs: false,
      enableLogits: false,
      enableHidden: false,
      enableBadcase: false,
      enableSlo: false,
      enableStress: false,
    };
  }
  if (preset === "correctness") {
    // Only correctness — NEVER implicitly attach default bench!
    return {
      ...prev,
      ...clearPreserved,
      yamlMode: false,
      enableBench: false,
      enableEvalDs: true,
      enableLogits: false,
      enableHidden: false,
      enableBadcase: false,
      enableSlo: false,
      enableStress: false,
    };
  }
  if (preset === "combined") {
    return {
      ...prev,
      ...clearPreserved,
      yamlMode: false,
      enableBench: true,
      enableEvalDs: true,
      enableLogits: false,
      enableHidden: false,
      enableBadcase: false,
      enableSlo: false,
      enableStress: false,
    };
  }
  if (preset === "release") {
    return {
      ...prev,
      ...clearPreserved,
      yamlMode: false,
      enableBench: true,
      enableEvalDs: true,
      enableLogits: true,
      enableHidden: false,
      enableBadcase: prev.bcSuiteId !== "__yaml__" || Boolean(prev.bcYaml.trim()),
      enableSlo: false,
      enableStress: false,
    };
  }
  if (preset === "stress") {
    return {
      ...prev,
      ...clearPreserved,
      yamlMode: false,
      enableBench: false,
      enableEvalDs: false,
      enableLogits: false,
      enableHidden: false,
      enableBadcase: false,
      enableSlo: false,
      enableStress: true,
    };
  }
  return prev;
}

/** Keep the imported suite available when temporarily editing a simple preset. */
export function chooseLaunchPreset(prev: LaunchFormState, preset: QuickPresetId): LaunchFormState {
  const next = applyQuickPreset(prev, preset);
  if (prev.preservedSteps?.length) {
    next.preservedSteps = prev.preservedSteps;
    next.preservedReasons = prev.preservedReasons;
    next.simpleFormLossWarnings = prev.simpleFormLossWarnings;
  }
  return next;
}

export function detectActivePreset(form: LaunchFormState): QuickPresetId {
  if (form.yamlMode || form.preservedStepMode) return "custom";
  if (
    form.enableBench &&
    !form.enableEvalDs &&
    !form.enableLogits &&
    !form.enableHidden &&
    !form.enableBadcase &&
    !form.enableSlo &&
    !form.enableStress
  ) {
    return "perf";
  }
  if (
    !form.enableBench &&
    form.enableEvalDs &&
    !form.enableLogits &&
    !form.enableHidden &&
    !form.enableBadcase &&
    !form.enableSlo &&
    !form.enableStress
  ) {
    return "correctness";
  }
  if (
    form.enableBench &&
    form.enableEvalDs &&
    !form.enableLogits &&
    !form.enableHidden &&
    !form.enableBadcase &&
    !form.enableSlo &&
    !form.enableStress
  ) {
    return "combined";
  }
  if (
    form.enableBench &&
    form.enableEvalDs &&
    form.enableLogits &&
    !form.enableHidden &&
    !form.enableSlo &&
    !form.enableStress
  ) {
    return "release";
  }
  if (
    !form.enableBench &&
    !form.enableEvalDs &&
    !form.enableLogits &&
    !form.enableHidden &&
    !form.enableBadcase &&
    !form.enableSlo &&
    form.enableStress
  ) {
    return "stress";
  }
  return "custom";
}

/** Strict integer parser that preserves 0 and rejects malformed tokens. */
export function parseStrictInt(
  raw: string,
  opts: { min?: number; max?: number; allowEmpty?: boolean } = {}
): { ok: true; value: number | null } | { ok: false; error: string } {
  const trimmed = String(raw ?? "").trim();
  if (!trimmed) {
    if (opts.allowEmpty) return { ok: true, value: null };
    return { ok: false, error: "不能为空" };
  }
  if (!/^-?\d+$/.test(trimmed)) {
    return { ok: false, error: `必须为整数（收到 "${trimmed}"）` };
  }
  const val = Number.parseInt(trimmed, 10);
  if (!Number.isSafeInteger(val)) {
    return { ok: false, error: "整数超出范围" };
  }
  if (opts.min !== undefined && val < opts.min) {
    return { ok: false, error: `必须 >= ${opts.min}` };
  }
  if (opts.max !== undefined && val > opts.max) {
    return { ok: false, error: `必须 <= ${opts.max}` };
  }
  return { ok: true, value: val };
}

/** Strict finite float parser that preserves 0 and rejects NaN/Inf/garbage. */
export function parseStrictFloat(
  raw: string,
  opts: { min?: number; exclusiveMin?: number; max?: number; allowEmpty?: boolean } = {}
): { ok: true; value: number | null } | { ok: false; error: string } {
  const trimmed = String(raw ?? "").trim();
  if (!trimmed) {
    if (opts.allowEmpty) return { ok: true, value: null };
    return { ok: false, error: "不能为空" };
  }
  if (!/^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/.test(trimmed)) {
    return { ok: false, error: `必须为数值（收到 "${trimmed}"）` };
  }
  const val = Number(trimmed);
  if (!Number.isFinite(val)) {
    return { ok: false, error: "必须为有限数值" };
  }
  if (opts.min !== undefined && val < opts.min) {
    return { ok: false, error: `必须 >= ${opts.min}` };
  }
  if (opts.exclusiveMin !== undefined && val <= opts.exclusiveMin) {
    return { ok: false, error: `必须 > ${opts.exclusiveMin}` };
  }
  if (opts.max !== undefined && val > opts.max) {
    return { ok: false, error: `必须 <= ${opts.max}` };
  }
  return { ok: true, value: val };
}

/** Strict list parser: NEVER silently drops invalid tokens! */
export function parseStrictNumList(
  raw: string,
  opts: { isFloat?: boolean; min?: number; exclusiveMin?: number; allowEmpty?: boolean } = {}
): { ok: true; values: number[] } | { ok: false; error: string } {
  const trimmed = String(raw ?? "").trim();
  if (!trimmed) {
    if (opts.allowEmpty) return { ok: true, values: [] };
    return { ok: false, error: "请至少填写一个数值" };
  }
  const tokens = trimmed.split(/[\s,]+/).filter(Boolean);
  if (!tokens.length) return { ok: false, error: "请至少填写一个数值" };
  const out: number[] = [];
  for (const tok of tokens) {
    const parsed = opts.isFloat
      ? parseStrictFloat(tok, { min: opts.min, exclusiveMin: opts.exclusiveMin })
      : parseStrictInt(tok, { min: opts.min });
    if (!parsed.ok || parsed.value === null) {
      return {
        ok: false,
        error: `列表项 "${tok}" 无效：${!parsed.ok ? parsed.error : "无效值"}`,
      };
    }
    out.push(parsed.value);
  }
  return { ok: true, values: out };
}

export interface BuildSubmissionResult {
  ok: boolean;
  errors: Record<string, string>;
  firstErrorField?: string;
  payload?: Record<string, any>;
  previewLines: string[];
  warnings?: string[];
}

export function formatPreservedStepSummary(step: PreservedSuiteStep, index: number): string {
  const p = step.params || {};
  const labelPrefix = `[${index + 1}] `;
  if (step.type === "bench") {
    const wl = p.workload_name || p.name || p.dataset || "bench";
    const lenTxt =
      p.dataset === "random" || p.input_len != null
        ? p.input_len != null || p.output_len != null
          ? ` ${p.input_len ?? "?"}/${p.output_len ?? "?"}`
          : ""
        : p.output_len != null
        ? ` 最大输出=${p.output_len}`
        : "";
    const qpsTxt = Array.isArray(p.qps) && p.qps.length ? `QPS=[${p.qps.join(", ")}]` : "";
    const concVals = Array.isArray(p.max_concurrency)
      ? p.max_concurrency.filter((x: any) => x !== null && x !== undefined)
      : typeof p.max_concurrency === "number"
      ? [p.max_concurrency]
      : [];
    const concTxt = concVals.length ? `并发=[${concVals.join(", ")}]` : qpsTxt ? "不限并发" : "";
    const loadTxt = [qpsTxt, concTxt].filter(Boolean).join(" + ");
    const reqTxt = p.num_requests != null ? `请求=${p.num_requests}` : "";
    const repTxt = p.repeat != null ? `轮次=${p.repeat}` : "";
    const seedTxt = p.seed != null ? `seed=${p.seed}` : "";
    return `${labelPrefix}性能压测 (${wl}${lenTxt}) · ${[loadTxt, reqTxt, repTxt, seedTxt].filter(Boolean).join(" · ")}`;
  }
  if (step.type === "eval_dataset") {
    const evals = Array.isArray(p.evals) ? p.evals.join(", ") : String(p.evals || p.dataset || "dataset");
    const nameTxt = p.name ? ` (${p.name})` : "";
    const qTxt = p.num_questions != null ? `题数=${p.num_questions}` : "全量";
    const shotsTxt = p.num_shots != null ? `shots=${p.num_shots}` : "";
    const repTxt = p.repeat != null ? `轮次=${p.repeat}` : "";
    return `${labelPrefix}数据集评测${nameTxt} · ${[evals, qTxt, shotsTxt, repTxt].filter(Boolean).join(" · ")}`;
  }
  if (step.type === "eval_logits") {
    const nameTxt = p.name ? ` (${p.name})` : "";
    const modeTxt = p.ref_base_url ? `Ref=${p.ref_base_url}` : "仅采集 (capture)";
    const promptTxt = p.prompt ? `prompt="${String(p.prompt).slice(0, 32)}${String(p.prompt).length > 32 ? "…" : ""}"` : "";
    const tolTxt = `atol=${p.atol ?? 0.01} · rtol=${p.rtol ?? 0}`;
    const tokTxt = `max_tokens=${p.max_tokens ?? 8} · top_k=${p.top_logprobs ?? 3}`;
    const seedTxt = p.seed != null ? `seed=${p.seed}` : "";
    return `${labelPrefix}Logits${nameTxt} · ${[modeTxt, promptTxt, tokTxt, tolTxt, seedTxt].filter(Boolean).join(" · ")}`;
  }
  if (step.type === "eval_hidden_states") {
    const nameTxt = p.name ? ` (${p.name})` : "";
    const modeTxt = p.ref_base_url ? `Ref=${p.ref_base_url}` : "缺参考地址";
    const tolTxt = `atol=${p.atol ?? 0.01} · rtol=${p.rtol ?? 0.01}`;
    return `${labelPrefix}Hidden States${nameTxt} · ${modeTxt} · max_tokens=${p.max_tokens ?? 1} · ${tolTxt}`;
  }
  if (step.type === "badcase") {
    const src = p.suite_id ? `suite=${p.suite_id}` : "自定义 YAML/用例";
    return `${labelPrefix}Badcase 回归 (${p.name || src}) · 轮次=${p.repeat ?? 1} · 并发=${p.max_concurrency ?? 1}`;
  }
  if (step.type === "slo") {
    return `${labelPrefix}SLO 搜索 · ${p.parameter || "qps"} [${p.min ?? "?"}..${p.max ?? "?"}]`;
  }
  return `${labelPrefix}${step.type} · ${JSON.stringify(p)}`;
}

function mergeHeadersCi(
  base: Record<string, string> | undefined,
  override: Record<string, string> | undefined
): Record<string, string> | undefined {
  if (!base && !override) return undefined;
  const out: Record<string, string> = {};
  const ciMap = new Map<string, string>();
  for (const src of [base, override]) {
    if (!src) continue;
    for (const [k, v] of Object.entries(src)) {
      const trimmed = k.trim();
      if (!trimmed) continue;
      const lk = trimmed.toLowerCase();
      const prevKey = ciMap.get(lk);
      if (prevKey) delete out[prevKey];
      ciMap.set(lk, trimmed);
      out[trimmed] = v;
    }
  }
  return Object.keys(out).length ? out : undefined;
}

const HEADER_NAME_RE = /^[A-Za-z0-9!#$%&'*+\-.^_`|~]+$/;

export function parseCustomHeaders(
  rows: CustomHeaderRow[] | undefined
): { ok: true; headers: Record<string, string> } | { ok: false; error: string } {
  const headers: Record<string, string> = {};
  const seen = new Map<string, string>();
  for (const row of rows || []) {
    const key = (row.key || "").trim();
    const val = row.value ?? "";
    if (!key && !val) continue;
    if (!key) {
      return { ok: false, error: "自定义 Header 名称不能为空" };
    }
    if (!HEADER_NAME_RE.test(key)) {
      return { ok: false, error: `Header 名称包含非法字符: ${key}` };
    }
    if (/[\r\n]/.test(val)) {
      return { ok: false, error: `Header "${key}" 的值不能包含换行符` };
    }
    const lk = key.toLowerCase();
    const dup = seen.get(lk);
    if (dup) {
      return { ok: false, error: `Header "${key}" 重复定义（与 "${dup}" 冲突）` };
    }
    seen.set(lk, key);
    headers[key] = val;
  }
  return { ok: true, headers };
}

/** Guard the registered service the operator actually picked, even across
 * a live registry update. A push target can still accept an explicit URL. */
export function buildLaunchPlan(
  target: LaunchTargetPreset,
  form: LaunchFormState,
  registeredUrl?: string
): BuildSubmissionResult {
  const plan = buildJobSubmission(target, form);
  if (target.onlineTarget === MANUAL_TARGET_VALUE) return plan;
  const push = registeredUrl?.startsWith("push://");
  const entered = target.baseUrl.trim().replace(/\/+$/, "");
  const changed = !registeredUrl || (!push && registeredUrl.replace(/\/+$/, "") !== entered);
  if (!changed && (!push || entered)) return plan;
  const field = changed ? "job-online-trigger" : "job-base-url";
  const message = changed
    ? "服务已移除或地址有变，请重新选择服务或手动输入地址。"
    : "此服务仅推送指标，请补充推理地址。";
  return {
    ok: false, firstErrorField: field, errors: { ...plan.errors, [field]: message }, previewLines: [],
  };
}

export function buildJobSubmission(
  target: LaunchTargetPreset,
  form: LaunchFormState
): BuildSubmissionResult {
  const errors: Record<string, string> = {};
  const addError = (field: string, msg: string) => {
    if (!errors[field]) errors[field] = msg;
  };

  const onlineLbl =
    target.onlineTarget && target.onlineTarget !== MANUAL_TARGET_VALUE
      ? target.onlineTarget
      : "";
  const baseUrl = target.baseUrl.trim();
  const sessionName = target.sessionName.trim();
  const model = target.model.trim() || undefined;
  const revision = target.revision.trim() || undefined;

  if (!onlineLbl && !baseUrl) {
    addError("job-base-url", "请选择已注册在线服务或填写可达的 Backend URL");
  }
  if (baseUrl && baseUrl.startsWith("push://")) {
    addError("job-base-url", "Push 目标不能直接作为推理地址，请填写可直连的 HTTP(S) URL");
  }

  const parsedHdrs = parseCustomHeaders(form.customHeaders);
  let extraHeadersObj: Record<string, string> | undefined;
  if (!parsedHdrs.ok) {
    addError("job-headers", parsedHdrs.error);
  } else if (Object.keys(parsedHdrs.headers).length > 0) {
    extraHeadersObj = parsedHdrs.headers;
  }

  if (form.yamlMode) {
    if (!form.yamlText.trim()) {
      addError("job-yaml-config", "请粘贴 YAML 套件配置");
    }
    const errKeys = Object.keys(errors);
    if (errKeys.length) {
      return { ok: false, errors, firstErrorField: errKeys[0], previewLines: [] };
    }
    return {
      ok: true,
      errors: {},
      payload: {
        target: onlineLbl || undefined,
        base_url: baseUrl || undefined,
        session_name: sessionName || undefined,
        model,
        revision,
        force_new_session: form.forceNew,
        job_type: "suite",
        params: {
          yaml_config: form.yamlText,
          ...(form.apiKey.trim() ? { api_key: form.apiKey.trim() } : {}),
          ...(extraHeadersObj ? { headers: extraHeadersObj } : {}),
        },
      },
      previewLines: ["按 YAML 套件配置执行（提交前由服务端完成字段校验并展开为共享步骤）"],
      warnings: [],
    };
  }

  // Preserved full-step passthrough mode (F07): preserves exact step count, order, and all non-secret params!
  if (form.preservedStepMode && Array.isArray(form.preservedSteps) && form.preservedSteps.length > 0) {
    const cleanSteps: PreservedSuiteStep[] = [];
    const previewLines: string[] = [];
    const freshApiKey = form.apiKey.trim();

    form.preservedSteps.forEach((rawStep, idx) => {
      const cleanParams = stripSensitiveKeys(rawStep.params || {}) as Record<string, any>;
      if (model !== undefined && cleanParams.model !== undefined && cleanParams.model !== null) {
        cleanParams.model = model;
      }
      if (freshApiKey) {
        cleanParams.api_key = freshApiKey;
      }
      const stepHeaders =
        cleanParams.headers && typeof cleanParams.headers === "object"
          ? (cleanParams.headers as Record<string, string>)
          : undefined;
      const mergedHdrs = mergeHeadersCi(stepHeaders, extraHeadersObj);
      if (mergedHdrs) {
        cleanParams.headers = mergedHdrs;
      }
      if (rawStep.type === "eval_hidden_states") {
        const ref = typeof cleanParams.ref_base_url === "string" ? cleanParams.ref_base_url.trim() : "";
        if (!ref) {
          addError("preserved-steps", `第 ${idx + 1} 步 (eval_hidden_states) 必须指定参考服务 URL (ref_base_url)`);
        }
      }
      cleanSteps.push({ type: rawStep.type, params: cleanParams });
      previewLines.push(formatPreservedStepSummary({ type: rawStep.type, params: cleanParams }, idx));
    });

    const errKeys = Object.keys(errors);
    if (errKeys.length) {
      return { ok: false, errors, firstErrorField: errKeys[0], previewLines };
    }
    return {
      ok: true,
      errors: {},
      payload: {
        target: onlineLbl || undefined,
        base_url: baseUrl || undefined,
        session_name: sessionName || undefined,
        model,
        revision,
        force_new_session: form.forceNew,
        job_type: cleanSteps.length === 1 ? cleanSteps[0].type : "suite",
        params:
          cleanSteps.length === 1
            ? cleanSteps[0].params
            : {
                steps: cleanSteps,
                ...(freshApiKey ? { api_key: freshApiKey } : {}),
                ...(extraHeadersObj ? { headers: extraHeadersObj } : {}),
              },
      },
      previewLines,
      warnings: [],
    };
  }

  const steps: Array<{ type: string; params: Record<string, any> }> = [];
  const previewLines: string[] = [];

  if (form.enableLogits) {
    const refUrl = form.elRefUrl.trim();
    const atol = parseStrictFloat(form.elAtol, { min: 0 });
    if (!atol.ok) addError("el-atol", atol.error);
    const rtol = parseStrictFloat(form.elRtol, { min: 0 });
    if (!rtol.ok) addError("el-rtol", rtol.error);
    const maxTok = parseStrictInt(form.elMaxTok, { min: 1 });
    if (!maxTok.ok) addError("el-max-tok", maxTok.error);
    const topk = parseStrictInt(form.elTopk, { min: 1, max: 20 });
    if (!topk.ok) addError("el-topk", topk.error);

    if (atol.ok && rtol.ok && maxTok.ok && topk.ok) {
      steps.push({
        type: "eval_logits",
        params: {
          ...(refUrl ? { ref_base_url: refUrl } : {}),
          model,
          atol: atol.value,
          rtol: rtol.value,
          max_tokens: maxTok.value,
          top_logprobs: topk.value,
          prompt: form.elPrompt,
          ...(form.elThinkingMode === "enable" ? { enable_thinking: true } : {}),
          ...(form.elThinkingMode === "disable" ? { disable_thinking: true } : {}),
          ...(form.apiKey.trim() ? { api_key: form.apiKey.trim() } : {}),
          ...(extraHeadersObj ? { headers: extraHeadersObj } : {}),
        },
      });
      const thinkTag =
        form.elThinkingMode === "enable"
          ? " · enable_thinking"
          : form.elThinkingMode === "disable"
          ? " · disable_thinking"
          : "";
      previewLines.push(
        refUrl
          ? `Logits 对齐 · Ref=${refUrl} · max_tokens=${maxTok.value} · top_k=${topk.value} · atol=${atol.value} · rtol=${rtol.value}${thinkTag}`
          : `Logits 仅采集 (capture) · max_tokens=${maxTok.value} · top_k=${topk.value} · atol=${atol.value} · rtol=${rtol.value}${thinkTag}`
      );
    }
  }

  if (form.enableHidden) {
    const refUrl = form.elRefUrl.trim();
    if (!refUrl) {
      addError("el-ref-url", "启用 Hidden States 对齐时请填写 Reference 参考服务 URL");
    }
    const atol = parseStrictFloat(form.elAtol, { min: 0 });
    if (!atol.ok) addError("el-atol", atol.error);
    const rtol = parseStrictFloat(form.elRtol, { min: 0 });
    if (!rtol.ok) addError("el-rtol", rtol.error);
    const maxTok = parseStrictInt(form.elMaxTok, { min: 1 });
    if (!maxTok.ok) addError("el-max-tok", maxTok.error);

    if (refUrl && atol.ok && rtol.ok && maxTok.ok) {
      steps.push({
        type: "eval_hidden_states",
        params: {
          ref_base_url: refUrl,
          model,
          atol: atol.value,
          rtol: rtol.value,
          max_tokens: maxTok.value,
          prompt: form.elPrompt,
          ...(form.apiKey.trim() ? { api_key: form.apiKey.trim() } : {}),
          ...(extraHeadersObj ? { headers: extraHeadersObj } : {}),
        },
      });
      previewLines.push(
        `Hidden States 对齐 · Ref=${refUrl} · atol=${atol.value} · rtol=${rtol.value}`
      );
    }
  }

  if (form.enableEvalDs) {
    if (!form.dsSelected.length) {
      addError("ed-datasets", "请至少选择一个评测数据集");
    }
    const numQ = parseStrictInt(form.edNumQ, { min: 1, allowEmpty: true });
    if (!numQ.ok) addError("ed-num-q", numQ.error);
    const numShots = parseStrictInt(form.edNumShots, { min: 0 });
    if (!numShots.ok) addError("ed-num-shots", numShots.error);
    const conc = parseStrictInt(form.edConc, { min: 1 });
    if (!conc.ok) addError("ed-conc", conc.error);
    const rep = parseStrictInt(form.edRepeat, { min: 1 });
    if (!rep.ok) addError("ed-repeat", rep.error);

    if (form.dsSelected.length && numQ.ok && numShots.ok && conc.ok && rep.ok) {
      steps.push({
        type: "eval_dataset",
        params: {
          evals: form.dsSelected,
          model,
          num_questions: numQ.value,
          num_shots: numShots.value,
          max_concurrency: conc.value,
          repeat: rep.value,
          ...(form.edDatasetPath.trim() ? { dataset_path: form.edDatasetPath.trim() } : {}),
          ...(form.apiKey.trim() ? { api_key: form.apiKey.trim() } : {}),
          ...(extraHeadersObj ? { headers: extraHeadersObj } : {}),
        },
      });
      previewLines.push(
        `正确性评测 · 数据集=${form.dsSelected.join(", ")} · 题数=${numQ.value ?? "全量"} · shots=${numShots.value} · 并发=${conc.value} · 轮次=${rep.value}`
      );
    }
  }

  if (form.enableBadcase) {
    const rep = parseStrictInt(form.bcRepeat, { min: 1 });
    if (!rep.ok) addError("bc-repeat", rep.error);
    const conc = parseStrictInt(form.bcConc, { min: 1 });
    if (!conc.ok) addError("bc-conc", conc.error);
    const useSaved = form.bcSuiteId && form.bcSuiteId !== "__yaml__";
    const yamlText = form.bcYaml.trim();
    if (!useSaved && !yamlText) {
      addError("bc-yaml", "请选择已保存的 Badcase 回归集，或粘贴/上传 Badcase YAML");
    }
    if (rep.ok && conc.ok && (useSaved || yamlText)) {
      steps.push({
        type: "badcase",
        params: {
          model,
          ...(useSaved ? { suite_id: form.bcSuiteId } : { badcase_yaml: yamlText }),
          repeat: rep.value,
          max_concurrency: conc.value,
          ...(form.apiKey.trim() ? { api_key: form.apiKey.trim() } : {}),
          ...(extraHeadersObj ? { headers: extraHeadersObj } : {}),
        },
      });
      previewLines.push(
        `Badcase 回归 · ${useSaved ? `回归集 ${form.bcSuiteId}` : "自定义 YAML"} · 并发=${conc.value} · 轮次=${rep.value}`
      );
    }
  }

  if (form.enableBench) {
    const isRandomDataset = form.bDataset === "random";
    const inLen = isRandomDataset
      ? parseStrictInt(form.bInLen, { min: 1 })
      : { ok: true as const, value: null as number | null };
    if (isRandomDataset && !inLen.ok) addError("b-in-len", inLen.error);
    const outLen = parseStrictInt(form.bOutLen, { min: isRandomDataset ? 0 : 1 });
    if (!outLen.ok) addError("b-out-len", outLen.error);
    const numReq = parseStrictInt(form.bNumReq, { min: 1, allowEmpty: !isRandomDataset });
    if (!numReq.ok) addError("b-num-req", numReq.error);
    const warmup = parseStrictInt(form.bWarmup, { min: 0 });
    if (!warmup.ok) addError("b-warmup", warmup.error);
    const repeat = parseStrictInt(form.bRepeat, { min: 1 });
    if (!repeat.ok) addError("b-repeat", repeat.error);
    const seed = parseStrictInt(form.bSeed);
    if (!seed.ok) addError("b-seed", seed.error);
    const cacheRatio = isRandomDataset
      ? parseStrictFloat(form.bCacheRatio, { min: 0, max: 1 })
      : { ok: true as const, value: 0 };
    if (isRandomDataset && !cacheRatio.ok) addError("b-cache-ratio", cacheRatio.error);
    const rangeRatio = isRandomDataset
      ? parseStrictFloat(form.bRangeRatio, { min: 0, max: 1 })
      : { ok: true as const, value: 1 };
    if (isRandomDataset && !rangeRatio.ok) addError("b-range-ratio", rangeRatio.error);
    const burstiness = parseStrictFloat(form.bBurstiness, { min: 0 });
    if (!burstiness.ok) addError("b-burstiness", burstiness.error);

    let overrideObj: string | undefined;
    if (form.bOverridePayload.trim()) {
      try {
        const parsed = JSON.parse(form.bOverridePayload.trim());
        if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
          addError("b-override", "必须是 JSON 对象");
        } else {
          overrideObj = form.bOverridePayload.trim();
        }
      } catch {
        addError("b-override", "JSON 格式不正确");
      }
    }

    let maxConcurrency: Array<number | null> | null = null;
    let qps: number[] | null = null;
    let loadSummary = "";

    if (form.loadMode === "concurrency") {
      const concRes = parseStrictNumList(form.bConc, { min: 1 });
      if (!concRes.ok) {
        addError("b-conc", concRes.error);
      } else {
        maxConcurrency = concRes.values;
        qps = null;
        loadSummary = `闭环并发 [${concRes.values.join(", ")}]`;
      }
    } else {
      const qpsRes = parseStrictNumList(form.bQps, { isFloat: true, exclusiveMin: 0 });
      if (!qpsRes.ok) {
        addError("b-qps", qpsRes.error);
      } else {
        qps = qpsRes.values;
        if (form.bQpsCapEnabled && form.bQpsConcCap.trim()) {
          const capRes = parseStrictNumList(form.bQpsConcCap, { min: 1 });
          if (!capRes.ok) {
            addError("b-qps-cap", capRes.error);
          } else {
            maxConcurrency = capRes.values;
            loadSummary = `开环 QPS [${qpsRes.values.join(", ")}] + 并发上限 [${capRes.values.join(", ")}]`;
          }
        } else {
          // Explicit unlimited concurrency when QPS mode is selected without cap!
          maxConcurrency = [null];
          loadSummary = `开环 QPS [${qpsRes.values.join(", ")}]（不限并发）`;
        }
      }
    }

    if (
      inLen.ok &&
      outLen.ok &&
      numReq.ok &&
      warmup.ok &&
      repeat.ok &&
      seed.ok &&
      cacheRatio.ok &&
      rangeRatio.ok &&
      burstiness.ok &&
      maxConcurrency !== null &&
      !errors["b-override"]
    ) {
      const benchParams: Record<string, any> = {
        model,
        label: sessionName || undefined,
        workload_name: form.bWorkloadName.trim() || undefined,
        dataset: form.bDataset,
        max_concurrency: maxConcurrency,
        qps,
        ...(isRandomDataset ? { input_len: inLen.value } : {}),
        output_len: outLen.value,
        ...(numReq.value != null ? { num_requests: numReq.value } : {}),
        num_warmup_requests: warmup.value,
        disable_warmup: warmup.value === 0,
        repeat: repeat.value,
        seed: seed.value,
        ...(isRandomDataset
          ? { cache_ratio: cacheRatio.value, random_range_ratio: rangeRatio.value }
          : {}),
        burstiness: burstiness.value,
        goodput: form.bGoodput.trim() || null,
        disable_flush_cache: form.bNoFlush,
        ...(overrideObj ? { override_payload: overrideObj } : {}),
        ...(form.apiKey.trim() ? { api_key: form.apiKey.trim() } : {}),
        ...(extraHeadersObj ? { headers: extraHeadersObj } : {}),
      };
      steps.push({ type: "bench", params: benchParams });
      const lenDesc = isRandomDataset
        ? `${inLen.value}/${outLen.value}`
        : `最大输出 ${outLen.value}`;
      const reqDesc = numReq.value != null ? `每轮 ${numReq.value} 请求` : "每轮全量数据集";
      previewLines.push(
        `性能压测 · ${form.bDataset} ${lenDesc} · ${loadSummary} · ${reqDesc} × ${repeat.value} 轮 · 预热 ${warmup.value} · ${form.bNoFlush ? "不清缓存" : "每轮清缓存"}`
      );
    }
  }

  if (form.enableSlo) {
    const sMin = parseStrictInt(form.sloMin, { min: 1 });
    if (!sMin.ok) addError("slo-min", sMin.error);
    const sMax = parseStrictInt(form.sloMax, { min: 1 });
    if (!sMax.ok) addError("slo-max", sMax.error);
    const sNum = parseStrictInt(form.sloNumReq, { min: 1 });
    if (!sNum.ok) addError("slo-num-req", sNum.error);
    const sWarm = parseStrictInt(form.sloWarmup, { min: 0 });
    if (!sWarm.ok) addError("slo-warmup", sWarm.error);
    const sTtft = parseStrictFloat(form.sloTtft, { exclusiveMin: 0 });
    if (!sTtft.ok) addError("slo-ttft", sTtft.error);
    const inLen = parseStrictInt(form.bInLen, { min: 1 });
    const outLen = parseStrictInt(form.bOutLen, { min: 1 });
    if (sMin.ok && sMax.ok && sMin.value !== null && sMax.value !== null && sMin.value > sMax.value) {
      addError("slo-min", "下界不能大于上界");
    }
    if (sMin.ok && sMax.ok && sNum.ok && sWarm.ok && sTtft.ok && !errors["slo-min"]) {
      steps.push({
        type: "slo",
        params: {
          model,
          parameter: form.sloParam,
          min: sMin.value,
          max: sMax.value,
          input_len: inLen.ok && inLen.value ? inLen.value : 1024,
          output_len: outLen.ok && outLen.value ? outLen.value : 256,
          num_requests: sNum.value,
          warmup_requests: sWarm.value,
          conditions: [
            { metric: "success_rate", operator: ">=", value: 0.99 },
            { metric: "p99_ttft_ms", operator: "<=", value: sTtft.value },
          ],
          ...(form.apiKey.trim() ? { api_key: form.apiKey.trim() } : {}),
          ...(extraHeadersObj ? { headers: extraHeadersObj } : {}),
        },
      });
      previewLines.push(
        `SLO 容量搜索 · ${form.sloParam} [${sMin.value}..${sMax.value}] · P99 TTFT <= ${sTtft.value} ms`
      );
    }
  }

  if (form.enableStress) {
    const mcTokens = form.stressConcurrency
      .split(/[\s,]+/)
      .map((s) => s.trim())
      .filter(Boolean);
    const mcVals: number[] = [];
    for (const tok of mcTokens) {
      const parsed = parseStrictInt(tok, { min: 1 });
      if (!parsed.ok || parsed.value === null) {
        addError("stress-concurrency", `并发档位无效: ${tok}`);
        break;
      }
      mcVals.push(parsed.value);
    }
    if (!mcVals.length) {
      addError("stress-concurrency", "请至少输入一个并发档位（例如 1 8）");
    }
    const probeConc = parseStrictInt(form.stressProbeConcurrency, { min: 1 });
    if (!probeConc.ok) addError("stress-probe-conc", probeConc.error);
    if (!form.stressDuration.trim()) addError("stress-duration", "请填写每档持续时长（如 30s、5m）");
    if (!form.stressProbeInterval.trim()) addError("stress-probe-interval", "请填写探测间隔（如 5s）");
    if (!form.stressSpecialtyGroups.length && !form.stressCasesYaml.trim()) {
      addError("stress-cases-yaml", "请选择内置探测组或粘贴 Badcase YAML");
    }
    if (probeConc.ok && !errors["stress-concurrency"] && !errors["stress-probe-conc"] && !errors["stress-duration"] && !errors["stress-probe-interval"] && !errors["stress-cases-yaml"]) {
      steps.push({
        type: "stress",
        params: {
          model,
          max_concurrency: mcVals,
          duration: form.stressDuration.trim(),
          probe_interval: form.stressProbeInterval.trim(),
          probe_concurrency: probeConc.value,
          ...(form.stressSpecialtyGroups.length ? { specialty_groups: form.stressSpecialtyGroups } : {}),
          ...(form.stressCasesYaml.trim() ? { badcase_yaml: form.stressCasesYaml } : {}),
          ...(form.apiKey.trim() ? { api_key: form.apiKey.trim() } : {}),
          ...(extraHeadersObj ? { headers: extraHeadersObj } : {}),
        },
      });
      previewLines.push(
        `带压正确性探测 · 并发=[${mcVals.join(", ")}] · 时长=${form.stressDuration.trim()} · 探测间隔=${form.stressProbeInterval.trim()}`
      );
    }
  }

  if (
    !form.enableBench &&
    !form.enableEvalDs &&
    !form.enableLogits &&
    !form.enableHidden &&
    !form.enableBadcase &&
    !form.enableSlo &&
    !form.enableStress
  ) {
    addError("suite-switches", "请至少开启一项测试能力");
  }

  const errKeys = Object.keys(errors);
  if (errKeys.length > 0 || !steps.length) {
    return {
      ok: false,
      errors,
      firstErrorField: errKeys[0],
      previewLines,
    };
  }

  return {
    ok: true,
    errors: {},
    payload: {
      target: onlineLbl || undefined,
      base_url: baseUrl || undefined,
      session_name: sessionName || undefined,
      model,
      revision,
      force_new_session: form.forceNew,
      job_type: steps.length === 1 ? steps[0].type : "suite",
      params:
        steps.length === 1
          ? steps[0].params
          : {
              steps,
              ...(form.apiKey.trim() ? { api_key: form.apiKey.trim() } : {}),
              ...(extraHeadersObj ? { headers: extraHeadersObj } : {}),
            },
    },
    previewLines,
    warnings: form.simpleFormLossWarnings.length ? [...form.simpleFormLossWarnings] : [],
  };
}

const SIMPLE_FORM_STEP_ORDER = [
  "eval_logits",
  "eval_hidden_states",
  "eval_dataset",
  "badcase",
  "bench",
  "slo",
  "stress",
];
const SIMPLE_BENCH_DATASETS = new Set(["random", "gsm8k", "gpqa", "sharegpt"]);
const SIMPLE_EVAL_DATASETS = new Set(["gsm8k", "gpqa", "aime25", "constrained_decoding"]);

/** Detect any steps, ordering, or fields that the simple single-step-per-type form cannot faithfully represent (F07). */
export function analyzeSimpleFormLoss(steps: PreservedSuiteStep[]): string[] {
  const reasons: string[] = [];
  if (!steps.length) return reasons;

  const counts = new Map<string, number>();
  for (const s of steps) {
    counts.set(s.type, (counts.get(s.type) || 0) + 1);
  }
  for (const [t, c] of counts.entries()) {
    if (c > 1) {
      reasons.push(`包含 ${c} 个 ${t} 步骤（普通表单每种类型仅保留 1 步，切换会丢失其余 ${c - 1} 步）`);
    }
  }

  // Check step order vs simple form fixed emission order
  const uniqueTypes = steps.map((s) => s.type);
  if (steps.length > 1 && counts.size === steps.length) {
    const expectedOrder = [...uniqueTypes].sort(
      (a, b) => SIMPLE_FORM_STEP_ORDER.indexOf(a) - SIMPLE_FORM_STEP_ORDER.indexOf(b)
    );
    if (uniqueTypes.some((t, i) => t !== expectedOrder[i])) {
      reasons.push(`步骤执行顺序 [${uniqueTypes.join(" → ")}] 与普通表单固定顺序不同`);
    }
  }

  // Check conflicting shared fields between eval_logits and eval_hidden_states
  const logitsStep = steps.find((s) => s.type === "eval_logits");
  const hiddenStep = steps.find((s) => s.type === "eval_hidden_states");
  if (logitsStep && hiddenStep) {
    const lp = logitsStep.params || {};
    const hp = hiddenStep.params || {};
    const sharedDiffs = ["ref_base_url", "prompt", "atol", "rtol", "max_tokens"].filter(
      (k) => String(lp[k] ?? "") !== String(hp[k] ?? "")
    );
    if (sharedDiffs.length > 0) {
      reasons.push(`eval_logits 与 eval_hidden_states 在字段 [${sharedDiffs.join(", ")}] 上配置不同`);
    }
  }

  // Check per-step unrepresented fields
  const benchStep = steps.find((s) => s.type === "bench");
  steps.forEach((step, idx) => {
    const p = step.params || {};
    const prefix = `步骤 #${idx + 1} (${step.type})`;
    if (step.type === "bench") {
      const extra: string[] = [];
      for (const k of ["payload_path", "prompt", "request_timeout", "name"]) {
        if (p[k] !== undefined && p[k] !== null && p[k] !== "") extra.push(k);
      }
      if (p.dataset && !SIMPLE_BENCH_DATASETS.has(String(p.dataset))) {
        extra.push(`dataset=${p.dataset}`);
      }
      if (extra.length) reasons.push(`${prefix} 含普通表单未涵盖字段：${extra.join(", ")}`);
    } else if (step.type === "eval_dataset") {
      const extra: string[] = [];
      for (const k of ["seed", "override_payload", "dataset_version", "config", "name"]) {
        if (p[k] !== undefined && p[k] !== null && p[k] !== "") extra.push(k);
      }
      if (Array.isArray(p.evals)) {
        const unknownDs = p.evals.map(String).filter((d) => !SIMPLE_EVAL_DATASETS.has(d));
        if (unknownDs.length) extra.push(`evals=${unknownDs.join(",")}`);
      }
      if (extra.length) reasons.push(`${prefix} 含普通表单未涵盖字段：${extra.join(", ")}`);
    } else if (step.type === "eval_logits") {
      const extra: string[] = [];
      for (const k of ["seed", "override_payload", "name", "ref_session_id", "ref_revision", "ref_eval_id", "ref_file_digest"]) {
        if (p[k] !== undefined && p[k] !== null && p[k] !== "") extra.push(k);
      }
      if (extra.length) reasons.push(`${prefix} 含普通表单未涵盖字段：${extra.join(", ")}`);
    } else if (step.type === "eval_hidden_states") {
      const extra: string[] = [];
      for (const k of ["override_payload", "name", "ref_session_id", "ref_revision", "ref_eval_id", "ref_file_digest"]) {
        if (p[k] !== undefined && p[k] !== null && p[k] !== "") extra.push(k);
      }
      if (extra.length) reasons.push(`${prefix} 含普通表单未涵盖字段：${extra.join(", ")}`);
    } else if (step.type === "slo") {
      const extra: string[] = [];
      if (Array.isArray(p.conditions)) {
        const isDefaultCond =
          p.conditions.length === 2 &&
          p.conditions[0]?.metric === "success_rate" &&
          p.conditions[0]?.operator === ">=" &&
          Number(p.conditions[0]?.value) === 0.99 &&
          p.conditions[1]?.metric === "p99_ttft_ms" &&
          p.conditions[1]?.operator === "<=";
        if (!isDefaultCond) extra.push("conditions");
      }
      if (p.seed !== undefined && p.seed !== null) extra.push("seed");
      if (
        benchStep &&
        ((p.input_len != null &&
          benchStep.params?.input_len != null &&
          p.input_len !== benchStep.params?.input_len) ||
          p.output_len !== benchStep.params?.output_len)
      ) {
        extra.push("input_len/output_len");
      }
      if (extra.length) reasons.push(`${prefix} 含普通表单未涵盖字段：${extra.join(", ")}`);
    } else {
      reasons.push(`${prefix} 为普通表单不支持的步骤类型`);
    }
  });

  return reasons;
}

/** Hydrate form state from a historical job's redacted effective_params (NEVER carries secrets, preserves all steps!). */
export function hydrateFormFromJob(
  jobType: string,
  effectiveParams: Record<string, any> | undefined
): LaunchFormState {
  const base = createDefaultLaunchForm();
  base.enableBench = false;
  base.apiKey = ""; // Explicitly never carry old credentials!
  base.customHeaders = [];

  const cleanRoot = stripSensitiveKeys(effectiveParams || {}) as Record<string, any>;
  if (cleanRoot.headers && typeof cleanRoot.headers === "object") {
    base.customHeaders = Object.entries(cleanRoot.headers as Record<string, unknown>)
      .filter(([k]) => !isSensitiveHeaderName(k))
      .map(([k, v], idx) => ({ id: `hdr-reuse-${idx}`, key: k, value: String(v ?? "") }));
  }

  // Raw YAML suite without expanded steps -> preserve verbatim in YAML mode
  if (jobType === "suite" && typeof cleanRoot.yaml_config === "string" && !Array.isArray(cleanRoot.steps)) {
    base.yamlMode = true;
    base.yamlText = cleanRoot.yaml_config;
    return base;
  }

  const steps: PreservedSuiteStep[] =
    jobType === "suite" && Array.isArray(cleanRoot.steps)
      ? cleanRoot.steps.map((s: any) => ({
          type: String(s?.type || ""),
          params: stripSensitiveKeys(s?.params || {}) as Record<string, any>,
        }))
      : [{ type: jobType, params: cleanRoot }];

  if (base.customHeaders.length === 0) {
    const firstStepHdrs = steps[0]?.params?.headers;
    if (firstStepHdrs && typeof firstStepHdrs === "object") {
      base.customHeaders = Object.entries(firstStepHdrs as Record<string, unknown>)
        .filter(([k]) => !isSensitiveHeaderName(k))
        .map(([k, v], idx) => ({ id: `hdr-reuse-step-${idx}`, key: k, value: String(v ?? "") }));
    }
  }

  for (const step of steps) {
    const p = step.params || {};
    if (step.type === "bench") {
      base.enableBench = true;
      base.bDataset = String(p.dataset ?? "random");
      base.bWorkloadName = String(p.workload_name ?? "");
      if (Array.isArray(p.qps) && p.qps.length > 0) {
        base.loadMode = "qps";
        base.bQps = p.qps.join(" ");
        const caps = Array.isArray(p.max_concurrency)
          ? p.max_concurrency.filter((x: any) => x !== null && x !== undefined)
          : [];
        base.bQpsCapEnabled = caps.length > 0;
        base.bQpsConcCap = caps.join(" ");
      } else {
        base.loadMode = "concurrency";
        const mc = Array.isArray(p.max_concurrency)
          ? p.max_concurrency.filter((x: any) => x !== null && x !== undefined)
          : typeof p.max_concurrency === "number"
          ? [p.max_concurrency]
          : [32];
        base.bConc = mc.join(" ");
      }
      if (p.input_len !== undefined && p.input_len !== null) base.bInLen = String(p.input_len);
      if (p.output_len !== undefined && p.output_len !== null) base.bOutLen = String(p.output_len);
      if (p.num_requests !== undefined && p.num_requests !== null) {
        base.bNumReq = String(p.num_requests);
      } else if (base.bDataset !== "random") {
        base.bNumReq = "";
      }
      if (p.num_warmup_requests !== undefined && p.num_warmup_requests !== null) {
        base.bWarmup = String(p.num_warmup_requests);
      } else if (p.disable_warmup === true) {
        base.bWarmup = "0";
      }
      if (p.repeat !== undefined && p.repeat !== null) base.bRepeat = String(p.repeat);
      if (p.seed !== undefined && p.seed !== null) base.bSeed = String(p.seed);
      if (p.cache_ratio !== undefined && p.cache_ratio !== null) base.bCacheRatio = String(p.cache_ratio);
      if (p.random_range_ratio !== undefined && p.random_range_ratio !== null) {
        base.bRangeRatio = String(p.random_range_ratio);
      }
      if (p.burstiness !== undefined && p.burstiness !== null) base.bBurstiness = String(p.burstiness);
      if (Array.isArray(p.goodput)) base.bGoodput = p.goodput.join(" ");
      else if (typeof p.goodput === "string") base.bGoodput = p.goodput;
      base.bNoFlush = Boolean(p.disable_flush_cache);
      if (typeof p.override_payload === "string") base.bOverridePayload = p.override_payload;
      else if (p.override_payload && typeof p.override_payload === "object") {
        base.bOverridePayload = JSON.stringify(p.override_payload);
      }
    } else if (step.type === "eval_dataset") {
      base.enableEvalDs = true;
      if (Array.isArray(p.evals) && p.evals.length) {
        base.dsSelected = p.evals.map(String);
      }
      base.edNumQ = p.num_questions != null ? String(p.num_questions) : "";
      if (p.num_shots !== undefined && p.num_shots !== null) base.edNumShots = String(p.num_shots);
      if (p.max_concurrency !== undefined && p.max_concurrency !== null) {
        base.edConc = String(p.max_concurrency);
      }
      if (p.repeat !== undefined && p.repeat !== null) base.edRepeat = String(p.repeat);
      if (typeof p.dataset_path === "string") base.edDatasetPath = p.dataset_path;
    } else if (step.type === "eval_logits") {
      base.enableLogits = true;
      base.elRefUrl = p.ref_base_url ? String(p.ref_base_url) : "";
      if (p.prompt) base.elPrompt = String(p.prompt);
      if (p.atol !== undefined && p.atol !== null) base.elAtol = String(p.atol);
      if (p.rtol !== undefined && p.rtol !== null) base.elRtol = String(p.rtol);
      if (p.max_tokens !== undefined && p.max_tokens !== null) base.elMaxTok = String(p.max_tokens);
      if (p.top_logprobs !== undefined && p.top_logprobs !== null) base.elTopk = String(p.top_logprobs);
      if (p.enable_thinking === true) base.elThinkingMode = "enable";
      else if (p.disable_thinking === true) base.elThinkingMode = "disable";
    } else if (step.type === "badcase") {
      base.enableBadcase = true;
      if (p.suite_id) base.bcSuiteId = String(p.suite_id);
      if (typeof p.badcase_yaml === "string") base.bcYaml = p.badcase_yaml;
      if (p.repeat !== undefined && p.repeat !== null) base.bcRepeat = String(p.repeat);
      if (p.max_concurrency !== undefined && p.max_concurrency !== null) {
        base.bcConc = String(p.max_concurrency);
      }
    } else if (step.type === "eval_hidden_states") {
      base.enableHidden = true;
      if (p.ref_base_url) base.elRefUrl = String(p.ref_base_url);
      if (p.prompt) base.elPrompt = String(p.prompt);
      if (p.atol !== undefined && p.atol !== null) base.elAtol = String(p.atol);
      if (p.rtol !== undefined && p.rtol !== null) base.elRtol = String(p.rtol);
      if (p.max_tokens !== undefined && p.max_tokens !== null) base.elMaxTok = String(p.max_tokens);
    } else if (step.type === "slo") {
      base.enableSlo = true;
      if (p.parameter) base.sloParam = String(p.parameter);
      if (p.min !== undefined) base.sloMin = String(p.min);
      if (p.max !== undefined) base.sloMax = String(p.max);
      if (p.num_requests !== undefined) base.sloNumReq = String(p.num_requests);
      if (p.warmup_requests !== undefined) base.sloWarmup = String(p.warmup_requests);
      if (Array.isArray(p.conditions)) {
        const ttftCond = p.conditions.find((c: any) => c?.metric === "p99_ttft_ms");
        if (ttftCond && ttftCond.value !== undefined) {
          base.sloTtft = String(ttftCond.value);
        }
      }
    }
  }

  const lossWarnings = analyzeSimpleFormLoss(steps);
  if (lossWarnings.length > 0) {
    base.preservedSteps = steps;
    base.preservedStepMode = true;
    base.preservedReasons = lossWarnings;
    base.simpleFormLossWarnings = lossWarnings;
  }
  return base;
}

/** Generate a redacted HTTP curl snippet matching the exact submission payload. */
export function buildRedactedCurlSnippet(payload: Record<string, any>, origin: string): string {
  const safe = stripSensitiveKeys(payload);
  return `curl -sS -X POST "${origin}/api/jobs" \\\n  -H "Content-Type: application/json" \\\n  -d '${JSON.stringify(safe, null, 2)}'`;
}

/** Generate a redacted CLI command snippet for the primary benchmark / eval configuration. */
export function buildRedactedCliSnippet(
  payload: Record<string, any>,
  origin: string
): string {
  const baseUrl = payload.base_url || "http://127.0.0.1:30000";
  const jtype = payload.job_type;
  const p = payload.params || {};
  if (jtype === "bench") {
    const parts = [
      "aib bench",
      `--base-url ${baseUrl}`,
      p.model ? `--model ${p.model}` : "",
      p.dataset ? `--dataset ${p.dataset}` : "",
      p.input_len != null ? `--input-len ${p.input_len}` : "",
      p.output_len != null ? `--output-len ${p.output_len}` : "",
      p.num_requests != null ? `--num-requests ${p.num_requests}` : "",
      p.num_warmup_requests != null ? `--num-warmup-requests ${p.num_warmup_requests}` : "",
      Array.isArray(p.qps) && p.qps.length ? `--qps ${p.qps.join(" ")}` : "",
      Array.isArray(p.max_concurrency) && p.max_concurrency.some((x: any) => x != null)
        ? `--max-concurrency ${p.max_concurrency.filter((x: any) => x != null).join(" ")}`
        : "",
      p.repeat && p.repeat > 1 ? `--repeat ${p.repeat}` : "",
      p.seed != null ? `--seed ${p.seed}` : "",
      p.cache_ratio ? `--cache-ratio ${p.cache_ratio}` : "",
      p.disable_flush_cache ? "--disable-flush-cache" : "",
      `--report-to ${origin}`,
    ].filter(Boolean);
    return parts.join(" ");
  }
  if (jtype === "eval_dataset") {
    const parts = [
      "aib eval-dataset",
      `--base-url ${baseUrl}`,
      p.model ? `--model ${p.model}` : "",
      Array.isArray(p.evals) ? `--evals ${p.evals.join(" ")}` : "",
      p.num_questions != null ? `--num-questions ${p.num_questions}` : "",
      p.num_shots != null ? `--num-shots ${p.num_shots}` : "",
      p.max_concurrency != null ? `--max-concurrency ${p.max_concurrency}` : "",
      p.repeat && p.repeat > 1 ? `--repeat ${p.repeat}` : "",
      `--report-to ${origin}`,
    ].filter(Boolean);
    return parts.join(" ");
  }
  if (jtype === "stress") {
    const parts = [
      "aib stress",
      `--base-url ${baseUrl}`,
      p.model ? `--model ${p.model}` : "",
      Array.isArray(p.max_concurrency) ? `--max-concurrency ${p.max_concurrency.join(" ")}` : "",
      p.duration ? `--duration ${p.duration}` : "",
      p.probe_interval ? `--probe-interval ${p.probe_interval}` : "",
      Array.isArray(p.specialty_groups) && p.specialty_groups.length
        ? `--specialty-groups ${p.specialty_groups.join(" ")}`
        : "",
    ].filter(Boolean);
    return parts.join(" ");
  }
  return buildRedactedCurlSnippet(payload, origin);
}

const SENSITIVE_KEY_MARKERS = [
  "api_key",
  "apikey",
  "authorization",
  "secret",
  "password",
  "passwd",
  "cookie",
  "bearer",
  "credential",
  "access_token",
  "refresh_token",
  "auth_token",
  "private_key",
];
const EXACT_SENSITIVE_KEYS = new Set(["token", "auth", "x-api-key", "x_api_key"]);
const HEADER_SENSITIVE_MARKERS = [
  "api-key",
  "api_key",
  "apikey",
  "auth",
  "token",
  "secret",
  "key",
  "pass",
  "cookie",
  "cred",
  "sig",
  "bearer",
];

function isSensitiveKey(key: string): boolean {
  const lowered = String(key).trim().toLowerCase();
  if (EXACT_SENSITIVE_KEYS.has(lowered)) return true;
  return SENSITIVE_KEY_MARKERS.some((marker) => lowered.includes(marker));
}

export function isSensitiveHeaderName(key: string): boolean {
  if (isSensitiveKey(key)) return true;
  const lowered = String(key).trim().toLowerCase();
  return HEADER_SENSITIVE_MARKERS.some((marker) => lowered.includes(marker));
}

export function stripSensitiveKeys(val: any): any {
  if (Array.isArray(val)) return val.map(stripSensitiveKeys);
  if (val && typeof val === "object") {
    const out: Record<string, any> = {};
    for (const [k, v] of Object.entries(val)) {
      if (isSensitiveKey(k)) continue;
      if (v === undefined) continue;
      if (k.toLowerCase() === "headers" && v && typeof v === "object" && !Array.isArray(v)) {
        const safeHeaders: Record<string, any> = {};
        for (const [hk, hv] of Object.entries(v as Record<string, unknown>)) {
          if (isSensitiveHeaderName(hk) || hv === undefined) continue;
          safeHeaders[hk] = stripSensitiveKeys(hv);
        }
        if (Object.keys(safeHeaders).length > 0) {
          out[k] = safeHeaders;
        }
        continue;
      }
      if (k === "override_payload" && typeof v === "string" && v.trim()) {
        try {
          const parsed = JSON.parse(v);
          if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
            out[k] = JSON.stringify(stripSensitiveKeys(parsed));
            continue;
          }
        } catch {
          // keep original non-JSON text
        }
      }
      out[k] = stripSensitiveKeys(v);
    }
    return out;
  }
  return val;
}
