import * as React from "react";
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  ClipboardCopy,
  Download,
  ShieldCheck,
  SlidersHorizontal,
  XCircle,
} from "lucide-react";
import type {
  CompareResponse,
  CompareRules,
  CompareStat,
  CorrectnessComparisonItem,
  MatchedLoadPoint,
} from "../types";
import { cn, copyTextWithFallback, fmtNum } from "../lib/utils";
import { Button } from "./ui/button";
import { Badge } from "./ui/badge";

export type GatePresetId = "observe" | "standard" | "strict" | "custom";

export const GATE_PRESETS: Record<
  Exclude<GatePresetId, "custom">,
  { label: string; description: string; rules: CompareRules }
> = {
  observe: {
    label: "仅观察",
    description: "不设阈值",
    rules: {},
  },
  standard: {
    label: "常规发版门禁",
    description: "吞吐≤5% · TTFT≤15% · TPOT≤10% · 失败率≤1pp · 准确率≤1pp",
    rules: {
      max_throughput_drop_pct: 5,
      max_ttft_increase_pct: 15,
      max_tpot_increase_pct: 10,
      max_failure_rate_increase_pp: 1,
      max_accuracy_drop_pp: 1,
    },
  },
  strict: {
    label: "严格上线门禁",
    description: "吞吐≤3% · TTFT≤10% · TPOT≤5% · 失败率≤0.5pp · 准确率≤0.5pp",
    rules: {
      max_throughput_drop_pct: 3,
      max_ttft_increase_pct: 10,
      max_tpot_increase_pct: 5,
      max_failure_rate_increase_pp: 0.5,
      max_accuracy_drop_pp: 0.5,
    },
  },
};

export const DEFAULT_GATE_STORAGE_KEY = "aib.studio.defaultGatePreset";

export function loadSavedDefaultGatePreset(): Exclude<GatePresetId, "custom"> | null {
  try {
    const val = localStorage.getItem(DEFAULT_GATE_STORAGE_KEY);
    if (val === "standard" || val === "strict" || val === "observe") return val;
  } catch {
    // ignore storage errors
  }
  return null;
}

function rulesEqual(a: CompareRules, b: CompareRules): boolean {
  const ka = Object.keys(a).filter((k) => (a as any)[k] !== undefined).sort();
  const kb = Object.keys(b).filter((k) => (b as any)[k] !== undefined).sort();
  if (ka.length !== kb.length) return false;
  return ka.every((k, i) => k === kb[i] && Number((a as any)[k]) === Number((b as any)[k]));
}

function detectGatePreset(rules: CompareRules): GatePresetId {
  if (rulesEqual(rules, GATE_PRESETS.observe.rules)) return "observe";
  if (rulesEqual(rules, GATE_PRESETS.standard.rules)) return "standard";
  if (rulesEqual(rules, GATE_PRESETS.strict.rules)) return "strict";
  return "custom";
}

function buildMarkdownReleaseReport(
  compareData: CompareResponse,
  statKey: CompareStat,
  rules: CompareRules,
  singleExecution: boolean
): string {
  const baseName = compareData.baseline_session?.name || compareData.baseline_session_id || "Baseline";
  const baseRev = compareData.baseline_session?.revision || "-";
  const candName = compareData.candidate_session?.name || compareData.candidate_session_id || "Candidate";
  const candRev = compareData.candidate_session?.revision || "-";
  const verdict = compareData.verdict || "observed";
  const statLabel = statKey === "mean" ? "Mean" : statKey.toUpperCase();

  const lines: string[] = [];
  lines.push(`# AI Infra Bench 上线前验收报告`);
  lines.push("");
  lines.push(`- **对比模式**：${singleExecution ? "单版本验收" : "A/B 版本对比"}`);
  lines.push(`- **基线 (Baseline)**：\`${baseName}\`（版本：\`${baseRev}\`）`);
  if (!singleExecution) {
    lines.push(`- **候选 (Candidate)**：\`${candName}\`（版本：\`${candRev}\`）`);
  }
  lines.push(`- **总体判定 (Verdict)**：\`${verdict.toUpperCase()}\`（exit_code=${compareData.exit_code ?? 0}，延迟口径：${statLabel}）`);

  const rulePairs = Object.entries(rules).filter(([, v]) => v !== undefined);
  if (rulePairs.length > 0) {
    lines.push(
      `- **生效门禁规则**：${rulePairs.map(([k, v]) => `\`${k}=${v}\``).join("，")}`
    );
  }

  const triggered = compareData.triggered_rules || [];
  if (triggered.length > 0) {
    lines.push("");
    lines.push("## 未通过项");
    for (const tr of triggered) {
      lines.push(`- ❌ ${tr.message}`);
    }
  }

  const matched = compareData.matched || [];
  if (matched.length > 0) {
    lines.push("");
    lines.push(`## 性能对比（${statLabel}）`);
    lines.push("| 负载点 | 输出吞吐 (tok/s) | TTFT (ms) | TPOT (ms) | E2E (ms) | 失败率 |");
    lines.push("| --- | --- | --- | --- | --- | --- |");
    for (const p of matched) {
      const ttft = p.ttft_ms?.[statKey] || p.ttft_p95_ms;
      const tpot = p.tpot_ms?.[statKey] || p.tpot_p95_ms;
      const e2e = p.latency_ms?.[statKey] || p.e2e_p95_ms;
      const fmtCell = (d: any, pct = true) => {
        if (!d) return "—";
        const b = d.baseline != null ? fmtNum(d.baseline, 2) : "—";
        const c = d.candidate != null ? fmtNum(d.candidate, 2) : "—";
        if (singleExecution) return b;
        const chg =
          pct && d.delta_pct != null
            ? ` (${d.delta_pct > 0 ? "+" : ""}${d.delta_pct.toFixed(1)}%)`
            : d.delta_pp != null
            ? ` (${d.delta_pp > 0 ? "+" : ""}${d.delta_pp.toFixed(2)} pp)`
            : "";
        return `${b} → ${c}${chg}`;
      };
      lines.push(
        `| ${p.display_load_key || p.load_key} | ${fmtCell(p.output_throughput_tps)} | ${fmtCell(ttft)} | ${fmtCell(tpot)} | ${fmtCell(e2e)} | ${fmtCell(p.failure_rate, false)} |`
      );
    }
  }

  const corr = compareData.correctness || [];
  if (corr.length > 0) {
    lines.push("");
    lines.push("## 正确性与数值对齐");
    lines.push("| 类型 | 套件 | 基线 | 候选 | 变化 / 结论 |");
    lines.push("| --- | --- | --- | --- | --- |");
    for (const c of corr) {
      const bVal =
        c.baseline_accuracy != null
          ? `${(c.baseline_accuracy * 100).toFixed(2)}%`
          : c.baseline_passed === true
          ? "PASS"
          : c.baseline_passed === false
          ? "FAIL"
          : "—";
      const cVal =
        c.candidate_accuracy != null
          ? `${(c.candidate_accuracy * 100).toFixed(2)}%`
          : c.candidate_passed === true
          ? "PASS"
          : c.candidate_passed === false
          ? "FAIL"
          : "—";
      const note =
        c.accuracy_delta_pp != null
          ? `${c.accuracy_delta_pp > 0 ? "+" : ""}${c.accuracy_delta_pp.toFixed(2)} pp`
          : c.passed === true
          ? "PASS"
          : c.passed === false
          ? "FAIL"
          : c.status || "—";
      lines.push(`| ${c.eval_type} | ${c.suite_name} | ${bVal} | ${singleExecution ? "—" : cVal} | ${note} |`);
    }
  }

  const diffs = compareData.config_diffs || [];
  if (diffs.length > 0 && !singleExecution) {
    lines.push("");
    lines.push("## SGLang / 运行配置差异");
    lines.push("| 参数 | 基线 | 候选 |");
    lines.push("| --- | --- | --- |");
    for (const d of diffs.slice(0, 20)) {
      lines.push(`| \`${d.key}\` | \`${String(d.baseline ?? "—")}\` | \`${String(d.candidate ?? "—")}\` |`);
    }
  }

  return lines.join("\n") + "\n";
}

interface ReleaseReadinessCardProps {
  compareData: CompareResponse;
  statKey: CompareStat;
  rules: CompareRules;
  singleExecution: boolean;
  onApplyRules: (next: CompareRules) => void;
  onSwitchTab: (tab: "perf" | "correctness") => void;
  onToggleConfigDiffs: () => void;
  onToggleRulesEditor: () => void;
}

export function ReleaseReadinessCard({
  compareData,
  statKey,
  rules,
  singleExecution,
  onApplyRules,
  onSwitchTab,
  onToggleConfigDiffs,
  onToggleRulesEditor,
}: ReleaseReadinessCardProps) {
  const activePreset = detectGatePreset(rules);
  const [savedDefault, setSavedDefault] = React.useState<Exclude<GatePresetId, "custom"> | null>(() =>
    loadSavedDefaultGatePreset()
  );
  const [copyState, setCopyState] = React.useState<"idle" | "copied" | "failed">("idle");
  const [liveStatus, setLiveStatus] = React.useState("");
  const lastMsgRef = React.useRef("");
  const copyTimerRef = React.useRef<number | null>(null);

  React.useEffect(() => {
    return () => {
      if (copyTimerRef.current !== null) window.clearTimeout(copyTimerRef.current);
    };
  }, []);

  const matched: MatchedLoadPoint[] = compareData.matched || [];
  const corrItems: CorrectnessComparisonItem[] = compareData.correctness || [];
  const configDiffs = compareData.config_diffs || [];
  const triggered = compareData.triggered_rules || [];

  const datasetItems = corrItems.filter((c) => c.eval_type === "dataset");
  const badcaseItems = corrItems.filter((c) => c.eval_type === "badcase");
  const numericalItems = corrItems.filter(
    (c) => c.eval_type === "logits" || c.eval_type === "hidden_states"
  );

  // Performance summary status
  const perfTriggered = triggered.filter((t) =>
    ["max_throughput_drop_pct", "max_goodput_drop_pct", "max_ttft_increase_pct", "max_tpot_increase_pct", "max_e2e_increase_pct", "max_latency_increase_pct", "max_failure_rate_increase_pp"].includes(
      t.rule || ""
    )
  );
  const perfState: "pass" | "fail" | "empty" | "observed" =
    matched.length === 0
      ? "empty"
      : perfTriggered.length > 0
      ? "fail"
      : Object.keys(rules).some((k) => k !== "max_accuracy_drop_pp" && (rules as any)[k] !== undefined)
      ? "pass"
      : "observed";

  const worstTpsDelta = matched.reduce<number | null>((acc, p) => {
    const dp = p.output_throughput_tps?.delta_pct;
    if (typeof dp !== "number") return acc;
    return acc === null ? dp : Math.min(acc, dp);
  }, null);

  // Dataset summary status
  const accTriggered = triggered.filter((t) => t.rule === "max_accuracy_drop_pp");
  const worstAccDelta = datasetItems.reduce<number | null>((acc, item) => {
    const dpp = item.accuracy_delta_pp;
    if (typeof dpp !== "number") return acc;
    return acc === null ? dpp : Math.min(acc, dpp);
  }, null);
  const dsState: "pass" | "fail" | "empty" | "observed" =
    datasetItems.length === 0
      ? "empty"
      : accTriggered.length > 0 || datasetItems.some((c) => c.passed === false)
      ? "fail"
      : rules.max_accuracy_drop_pp !== undefined
      ? "pass"
      : "observed";

  // Badcase & numerical status
  const bcState: "pass" | "fail" | "empty" | "observed" =
    badcaseItems.length === 0
      ? "empty"
      : badcaseItems.some((c) => c.passed === false || c.candidate_passed === false)
      ? "fail"
      : badcaseItems.every((c) => c.passed === true || c.candidate_passed === true)
      ? "pass"
      : "observed";

  const numState: "pass" | "fail" | "empty" | "observed" =
    numericalItems.length === 0
      ? "empty"
      : numericalItems.some((c) => c.passed === false || c.candidate_passed === false)
      ? "fail"
      : numericalItems.some((c) => c.passed === true || c.candidate_passed === true)
      ? "pass"
      : "observed";

  const handleSaveDefaultPreset = (presetId: Exclude<GatePresetId, "custom">) => {
    try {
      localStorage.setItem(DEFAULT_GATE_STORAGE_KEY, presetId);
      setSavedDefault(presetId);
    } catch {
      // ignore
    }
  };

  const handleCopyMarkdown = async () => {
    const md = buildMarkdownReleaseReport(compareData, statKey, rules, singleExecution);
    const ok = await copyTextWithFallback(md);
    if (copyTimerRef.current !== null) window.clearTimeout(copyTimerRef.current);
    setCopyState(ok ? "copied" : "failed");
    let msg = ok ? "已复制 Markdown 验收报告" : "复制失败，请使用下载";
    if (msg === lastMsgRef.current) msg += "\u00A0";
    lastMsgRef.current = msg;
    setLiveStatus(msg);
    copyTimerRef.current = window.setTimeout(() => {
      setCopyState("idle");
      setLiveStatus("");
    }, 2200);
  };

  const handleDownloadMarkdown = () => {
    const md = buildMarkdownReleaseReport(compareData, statKey, rules, singleExecution);
    const blob = new Blob([md], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `aib-release-report-${compareData.candidate_session?.revision || compareData.baseline_session?.revision || "summary"}.md`;
    document.body.append(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  };

  const renderStateIcon = (st: "pass" | "fail" | "empty" | "observed") => {
    if (st === "pass") {
      return <CheckCircle2 className="w-3.5 h-3.5 text-[var(--emerald)] shrink-0" strokeWidth={2} aria-hidden="true" />;
    }
    if (st === "fail") {
      return <XCircle className="w-3.5 h-3.5 text-[var(--crimson)] shrink-0" strokeWidth={2} aria-hidden="true" />;
    }
    if (st === "observed") {
      return <AlertTriangle className="w-3.5 h-3.5 text-[var(--amber)] shrink-0" strokeWidth={1.75} aria-hidden="true" />;
    }
    return <span className="inline-block w-2 h-2 rounded-full bg-[var(--control-border)] shrink-0" aria-hidden="true" />;
  };

  return (
    <div className="px-4 py-3 border-t border-[var(--border)] bg-[var(--surface)] flex flex-col gap-3">
      {/* Row 1: Gate Presets + Copy/Download Release Report */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <fieldset className="m-0 border-0 p-0 flex flex-wrap items-center gap-1.5 text-xs">
          <legend className="sr-only">上线前门禁预设</legend>
          <span className="inline-flex items-center gap-1 font-bold text-[var(--text)] mr-1">
            <ShieldCheck className="w-3.5 h-3.5 text-[var(--brand)]" strokeWidth={1.75} aria-hidden="true" />
            <span>上线门禁预设：</span>
          </span>
          {(["observe", "standard", "strict"] as const).map((pid) => {
            const spec = GATE_PRESETS[pid];
            const active = activePreset === pid;
            return (
              <button
                key={pid}
                type="button"
                aria-pressed={active}
                title={spec.description}
                onClick={() => onApplyRules({ ...spec.rules })}
                className={cn(
                  "px-2.5 py-1 rounded-[7px] border text-xs font-semibold cursor-pointer transition-colors",
                  active
                    ? "border-[var(--brand)] bg-[var(--brand-soft)] text-[var(--brand)]"
                    : "border-[var(--control-border)] bg-[var(--control-bg)] text-[var(--text-sec)] hover:border-[var(--control-border-hover)]"
                )}
              >
                {spec.label}
                {savedDefault === pid ? " (默认)" : ""}
              </button>
            );
          })}
          {activePreset !== "custom" && savedDefault !== activePreset && (
            <button
              type="button"
              onClick={() => handleSaveDefaultPreset(activePreset)}
              className="px-2 py-1 rounded-[6px] border-0 bg-transparent text-[11px] font-medium text-[var(--brand)] hover:underline cursor-pointer"
            >
              设为默认
            </button>
          )}
          <button
            type="button"
            onClick={onToggleRulesEditor}
            className="inline-flex items-center gap-1 px-2 py-1 rounded-[6px] border-0 bg-transparent text-[11px] font-medium text-[var(--text-muted)] hover:text-[var(--text)] cursor-pointer"
          >
            <SlidersHorizontal className="w-3 h-3" strokeWidth={1.75} aria-hidden="true" />
            <span>自定义阈值</span>
          </button>
        </fieldset>

        <div className="flex flex-wrap items-center gap-1.5">
          <Button
            type="button"
            variant="secondary"
            size="sm"
            data-copied={copyState === "copied" ? "" : undefined}
            data-failed={copyState === "failed" ? "" : undefined}
            onClick={() => void handleCopyMarkdown()}
          >
            {copyState === "copied" ? (
              <Check className="w-3.5 h-3.5 text-[var(--emerald)]" strokeWidth={2} aria-hidden="true" />
            ) : (
              <ClipboardCopy className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
            )}
            <span>复制 Markdown 验收结论</span>
          </Button>
          <span role="status" aria-live="polite" className="text-[11px] font-medium text-[var(--emerald)]">
            {liveStatus}
          </span>
          <Button type="button" variant="ghost" size="sm" onClick={handleDownloadMarkdown}>
            <Download className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
            <span>.md</span>
          </Button>
        </div>
      </div>

      {/* Row 2: 1-Screen Pre-Release Readiness Checklist */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-2 text-xs">
        <button
          type="button"
          onClick={() => onSwitchTab("perf")}
          className="text-left rounded-[8px] border border-[var(--border)] bg-[var(--surface-subtle)]/50 hover:border-[var(--brand)] px-3 py-2 flex flex-col gap-1 cursor-pointer transition-colors"
        >
          <div className="flex items-center justify-between gap-1.5">
            <span className="font-semibold text-[var(--text-sec)]">1. E2E 性能</span>
            {renderStateIcon(perfState)}
          </div>
          <div className="tabular-mono text-[11px] text-[var(--text-muted)] truncate">
            {matched.length === 0
              ? "暂无匹配负载点"
              : perfTriggered.length > 0
              ? `${perfTriggered.length} 项触发退化`
              : worstTpsDelta != null && !singleExecution
              ? `${matched.length} 负载点 · 最差吞吐 ${worstTpsDelta > 0 ? "+" : ""}${worstTpsDelta.toFixed(1)}%`
              : `${matched.length} 个负载点已采集`}
          </div>
        </button>

        <button
          type="button"
          onClick={() => onSwitchTab("correctness")}
          className="text-left rounded-[8px] border border-[var(--border)] bg-[var(--surface-subtle)]/50 hover:border-[var(--brand)] px-3 py-2 flex flex-col gap-1 cursor-pointer transition-colors"
        >
          <div className="flex items-center justify-between gap-1.5">
            <span className="font-semibold text-[var(--text-sec)]">2. 数据集准确率</span>
            {renderStateIcon(dsState)}
          </div>
          <div className="tabular-mono text-[11px] text-[var(--text-muted)] truncate">
            {datasetItems.length === 0
              ? "未跑数据集评测"
              : worstAccDelta != null && !singleExecution
              ? `${datasetItems.length} 套件 · 最大变化 ${worstAccDelta > 0 ? "+" : ""}${worstAccDelta.toFixed(2)} pp`
              : `${datasetItems.length} 个数据集已采集`}
          </div>
        </button>

        <button
          type="button"
          onClick={() => onSwitchTab("correctness")}
          className="text-left rounded-[8px] border border-[var(--border)] bg-[var(--surface-subtle)]/50 hover:border-[var(--brand)] px-3 py-2 flex flex-col gap-1 cursor-pointer transition-colors"
        >
          <div className="flex items-center justify-between gap-1.5">
            <span className="font-semibold text-[var(--text-sec)]">3. Badcase 门禁</span>
            {renderStateIcon(bcState)}
          </div>
          <div className="tabular-mono text-[11px] text-[var(--text-muted)] truncate">
            {badcaseItems.length === 0
              ? "未跑 Badcase 回归"
              : bcState === "fail"
              ? "存在必过用例失败"
              : `${badcaseItems.length} 组回归已通过`}
          </div>
        </button>

        <button
          type="button"
          onClick={() => onSwitchTab("correctness")}
          className="text-left rounded-[8px] border border-[var(--border)] bg-[var(--surface-subtle)]/50 hover:border-[var(--brand)] px-3 py-2 flex flex-col gap-1 cursor-pointer transition-colors"
        >
          <div className="flex items-center justify-between gap-1.5">
            <span className="font-semibold text-[var(--text-sec)]">4. Logits / 数值</span>
            {renderStateIcon(numState)}
          </div>
          <div className="tabular-mono text-[11px] text-[var(--text-muted)] truncate">
            {numericalItems.length === 0
              ? "未跑数值对齐"
              : numState === "fail"
              ? "数值超差"
              : numState === "pass"
              ? `${numericalItems.length} 项容差通过`
              : `${numericalItems.length} 项已采集`}
          </div>
        </button>

        <button
          type="button"
          onClick={onToggleConfigDiffs}
          className="text-left rounded-[8px] border border-[var(--border)] bg-[var(--surface-subtle)]/50 hover:border-[var(--brand)] px-3 py-2 flex flex-col gap-1 cursor-pointer transition-colors"
        >
          <div className="flex items-center justify-between gap-1.5">
            <span className="font-semibold text-[var(--text-sec)]">5. SGLang 配置 Diff</span>
            <Badge tone={configDiffs.length > 0 ? "brand" : "neutral"} className="text-[10px] px-1.5 py-0">
              {configDiffs.length} 项
            </Badge>
          </div>
          <div className="tabular-mono text-[11px] text-[var(--text-muted)] truncate">
            {configDiffs.length === 0
              ? "参数一致或未采集"
              : configDiffs
                  .slice(0, 2)
                  .map((d) => d.key)
                  .join(", ")}
          </div>
        </button>
      </div>
    </div>
  );
}
