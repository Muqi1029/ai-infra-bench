import { COMPARE_RULE_KEYS, type CompareRuleKey, type CompareRules, type CompareStat } from "../types";

export type ViewId = "home" | "monitor" | "launch" | "history" | "compare" | "trend";
export type CompareTabId = "perf" | "cli" | "correctness";
export type HistoryTabId = "jobs" | "sessions";

export interface StudioUrlState {
  view: ViewId;
  compareTab: CompareTabId;
  historyTab: HistoryTabId;
  base: string | null;
  candidate: string | null;
  baseJob: string | null;
  candJob: string | null;
  workload: string | null;
  loadKey: string | null;
  stat: CompareStat;
  rules: CompareRules;
  job: string | null;
  evalId: string | null;
  change: string | null;
}

const VALID_STATS = new Set<CompareStat>(["mean", "p50", "p95", "p99"]);

export function parseCompareStat(raw: string | null | undefined): CompareStat {
  const norm = (raw || "").trim().toLowerCase() as CompareStat;
  return VALID_STATS.has(norm) ? norm : "p95";
}

export function normalizeCompareRules(rules?: CompareRules | Record<string, unknown> | null): CompareRules {
  const out: CompareRules = {};
  if (!rules) return out;
  for (const key of COMPARE_RULE_KEYS) {
    const raw = (rules as Record<string, unknown>)[key];
    if (raw === undefined || raw === null || raw === "") continue;
    const num = typeof raw === "number" ? raw : Number(raw);
    if (Number.isFinite(num) && num >= 0) {
      out[key] = num;
    }
  }
  return out;
}

export function formatRuleNumber(val: number): string {
  return Number.isFinite(val) ? String(val === 0 ? 0 : val) : "";
}

export function parseStudioUrl(search: string = window.location.search): StudioUrlState {
  const sp = new URLSearchParams(search);
  const rawView = (sp.get("view") || "").trim().toLowerCase();
  let view: ViewId = "home";
  let compareTab: CompareTabId = "perf";
  let historyTab: HistoryTabId = "jobs";

  if (rawView === "correctness") {
    view = "compare";
    compareTab = "correctness";
  } else if (
    rawView === "home" ||
    rawView === "launch" ||
    rawView === "history" ||
    rawView === "compare" ||
    rawView === "trend" ||
    rawView === "monitor"
  ) {
    view = rawView;
  }

  const rawTab = (sp.get("tab") || "").trim().toLowerCase();
  if (view === "compare" && (rawTab === "correctness" || rawTab === "perf" || rawTab === "cli")) {
    compareTab = rawTab;
  }
  if (view === "history" && (rawTab === "jobs" || rawTab === "sessions")) {
    historyTab = rawTab;
  }

  const getOpt = (k: string) => {
    const v = sp.get(k);
    return v && v.trim() ? v.trim() : null;
  };

  const rules: CompareRules = {};
  for (const key of COMPARE_RULE_KEYS) {
    const raw = sp.get(key);
    if (raw !== null && raw.trim() !== "") {
      const num = Number(raw.trim());
      if (Number.isFinite(num) && num >= 0) {
        rules[key as CompareRuleKey] = num;
      }
    }
  }

  return {
    view,
    compareTab,
    historyTab,
    base: getOpt("base"),
    candidate: getOpt("candidate"),
    baseJob: getOpt("base_job"),
    candJob: getOpt("cand_job"),
    workload: getOpt("workload"),
    loadKey: getOpt("load_key"),
    stat: parseCompareStat(sp.get("stat")),
    rules,
    job: getOpt("job"),
    evalId: getOpt("eval"),
    change: getOpt("change"),
  };
}

export function serializeStudioUrl(
  state: StudioUrlState,
  pathname: string = typeof window !== "undefined" ? window.location.pathname || "/studio" : "/studio"
): string {
  const sp = new URLSearchParams();
  sp.set("view", state.view);
  if (state.view === "compare") {
    if (state.compareTab !== "perf") sp.set("tab", state.compareTab);
    if (state.base) sp.set("base", state.base);
    if (state.candidate) sp.set("candidate", state.candidate);
    if (state.baseJob) sp.set("base_job", state.baseJob);
    if (state.candJob) sp.set("cand_job", state.candJob);
    if (state.workload) sp.set("workload", state.workload);
    if (state.loadKey) sp.set("load_key", state.loadKey);
    if (state.stat && state.stat !== "p95") sp.set("stat", state.stat);
    const cleanRules = normalizeCompareRules(state.rules);
    for (const key of [...COMPARE_RULE_KEYS].sort()) {
      if (cleanRules[key] !== undefined) {
        sp.set(key, formatRuleNumber(cleanRules[key]!));
      }
    }
    if (state.evalId) sp.set("eval", state.evalId);
    if (state.change && state.change !== "all") sp.set("change", state.change);
  } else if (state.view === "history") {
    if (state.historyTab !== "jobs") sp.set("tab", state.historyTab);
  }
  if (state.job) {
    sp.set("job", state.job);
  }
  const qs = sp.toString();
  return qs ? `${pathname}?${qs}` : pathname;
}
