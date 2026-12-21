import * as React from "react";
import { CheckCircle2, Play, Server, Upload, XCircle } from "lucide-react";
import {
  buildRedactedCliSnippet,
  buildRedactedCurlSnippet,
  MANUAL_TARGET_VALUE,
  type BuildSubmissionResult,
  type LaunchTargetPreset,
} from "../lib/launchForm";
import { Button } from "./ui/button";
import { Card } from "./ui/card";
import { CopyButton } from "./ui/copy-button";
import { SegmentedControl } from "./ui/primitives";

interface ExecutionPlanProps {
  target: LaunchTargetPreset;
  plan: BuildSubmissionResult;
  submitting: boolean;
  validating: boolean;
  onValidate: () => void;
  validation: { ok: boolean; msg: string } | null;
  submitError: string | null;
  queueLength: number;
  onOpenImportResults?: () => void;
}

function PlanSteps({ plan }: { plan: BuildSubmissionResult }) {
  if (!plan.previewLines.length) {
    return <p className="text-xs text-[var(--ink-muted)]">完成配置后可预览执行顺序。</p>;
  }
  const payload = plan.payload;
  const steps =
    payload?.job_type === "suite"
      ? payload.params?.steps
      : payload
      ? [{ type: payload.job_type, params: payload.params }]
      : undefined;
  return (
    <ol className="plan-steps">
      {plan.previewLines.map((line, index) => {
        const step = steps?.[index];
        const p = step?.params;
        const bench = step?.type === "bench" && p?.dataset && Array.isArray(p.max_concurrency);
        const [name, ...summary] = line.replace(/^\[\d+\]\s*/, "").split(" · ");
        return (
          <li key={index}>
            <strong className="flex items-center gap-1.5 text-xs font-semibold text-[var(--ink)]">
              <span className="font-mono text-[var(--accent)]">0{index + 1}.</span>
              <span>{bench ? "性能压测" : name}</span>
            </strong>
            {bench ? (
              <dl>
                <dt>数据集</dt>
                <dd className="font-mono">{p.dataset}</dd>
                <dt>{p.qps?.length ? "目标 QPS" : "并发度"}</dt>
                <dd className="font-mono">
                  {(p.qps?.length ? p.qps : p.max_concurrency).join(" / ")}
                </dd>
                {p.qps?.length > 0 && (
                  <>
                    <dt>并发上限</dt>
                    <dd className="font-mono">
                      {p.max_concurrency[0] == null ? "不限" : p.max_concurrency.join(" / ")}
                    </dd>
                  </>
                )}
                <dt>{p.input_len != null ? "输入 / 输出" : "最大输出"}</dt>
                <dd className="font-mono">
                  {p.input_len != null ? `${p.input_len} / ` : ""}
                  {p.output_len} tok
                </dd>
                <dt>每档请求</dt>
                <dd className="font-mono">
                  {p.num_requests ?? "全量"} × {p.repeat ?? 1} 轮
                </dd>
                <dt>预热请求</dt>
                <dd className="font-mono">{p.num_warmup_requests ?? "默认"}</dd>
                <dt>缓存</dt>
                <dd>{p.disable_flush_cache ? "保留缓存" : "每轮清空"}</dd>
              </dl>
            ) : (
              <p className="mt-1 text-xs leading-relaxed text-[var(--ink-muted)]">
                {summary.join("，")}
              </p>
            )}
          </li>
        );
      })}
    </ol>
  );
}

export function ExecutionPlan({
  target,
  plan,
  submitting,
  validating,
  onValidate,
  validation,
  submitError,
  queueLength,
  onOpenImportResults,
}: ExecutionPlanProps) {
  const [snippetTab, setSnippetTab] = React.useState<"cli" | "curl">("cli");
  const registered = target.onlineTarget !== MANUAL_TARGET_VALUE;
  const enabled = plan.ok && !!plan.payload;
  const message = submitError || validation?.msg;
  const failed = Boolean(submitError || (validation && !validation.ok));
  const origin = typeof window !== "undefined" ? window.location.origin : "http://127.0.0.1:9091";
  const snippetText = enabled
    ? snippetTab === "cli"
      ? buildRedactedCliSnippet(plan.payload!, origin)
      : buildRedactedCurlSnippet(plan.payload!, origin)
    : "";

  return (
    <Card className="execution-plan" id="execution-plan" tabIndex={-1}>
      <h2 className="font-display text-sm font-semibold text-[var(--ink)]">执行计划预览</h2>
      <div className="plan-target">
        <Server className="mt-0.5 size-4 text-[var(--accent)]" aria-hidden="true" />
        <div className="min-w-0">
          <p className="font-mono text-xs font-semibold text-[var(--ink)] break-all">
            {registered ? target.onlineTarget : target.baseUrl || "待填写服务地址"}
          </p>
          <p className="mt-1 text-xs text-[var(--ink-muted)]">
            {[target.model, target.revision].filter(Boolean).join(" / ") || "自动探测模型"}
          </p>
        </div>
      </div>

      <div className="plan-content">
        <PlanSteps plan={plan} />
        <p className="mt-4 text-xs leading-relaxed text-[var(--ink-muted)]">
          {queueLength > 0
            ? `该地址已有 ${queueLength} 个运行中或排队任务，新任务将依次执行。`
            : "同一服务的任务会按提交顺序执行。"}
        </p>

        {enabled && (
          <div className="mt-4 pt-4 border-t border-[var(--border)]">
            <div className="mb-2 flex items-center justify-between gap-2">
              <SegmentedControl
                ariaLabel="命令格式切换"
                value={snippetTab}
                onChange={setSnippetTab}
                options={[
                  { value: "cli", label: "CLI 命令" },
                  { value: "curl", label: "脱敏 cURL" },
                ]}
              />
              <CopyButton
                variant="ghost"
                label="复制"
                disabled={!enabled}
                getText={() => snippetText}
              />
            </div>
            <pre className="max-h-44 overflow-auto rounded-xl border border-[var(--border)] bg-[var(--code-bg)] p-3 font-mono text-[11px] leading-relaxed text-[var(--code-ink)] select-text">
              {snippetText}
            </pre>
          </div>
        )}
      </div>

      <div className="plan-actions">
        {message && (
          <p
            role={failed ? "alert" : "status"}
            className={
              failed
                ? "text-xs text-[var(--danger)]"
                : "text-xs text-[var(--nominal)]"
            }
          >
            {failed ? (
              <XCircle className="size-4 shrink-0" aria-hidden="true" />
            ) : (
              <CheckCircle2 className="size-4 shrink-0" aria-hidden="true" />
            )}
            <span>{message}</span>
          </p>
        )}
        <Button type="submit" size="lg" variant="primary" loading={submitting} disabled={validating}>
          {!submitting && <Play className="size-4" aria-hidden="true" />}
          {submitting ? "正在提交" : "提交测试任务"}
        </Button>
        <Button loading={validating} disabled={submitting} onClick={onValidate}>
          提交前校验
        </Button>
        {onOpenImportResults && (
          <Button type="button" variant="ghost" size="sm" onClick={onOpenImportResults}>
            <Upload className="size-3.5" aria-hidden="true" />
            <span>导入离线 JSONL 结果</span>
          </Button>
        )}
      </div>
    </Card>
  );
}
