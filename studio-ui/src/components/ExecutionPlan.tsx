import { CheckCircle2, Play, Server, XCircle } from "lucide-react";
import {
  buildRedactedCliSnippet, buildRedactedCurlSnippet, MANUAL_TARGET_VALUE,
  type BuildSubmissionResult, type LaunchTargetPreset,
} from "../lib/launchForm";
import { Button } from "./ui/button";
import { Card } from "./ui/card";
import { CopyButton } from "./ui/copy-button";

interface ExecutionPlanProps {
  target: LaunchTargetPreset;
  plan: BuildSubmissionResult;
  submitting: boolean;
  validating: boolean;
  onValidate: () => void;
  validation: { ok: boolean; msg: string } | null;
  submitError: string | null;
  queueLength: number;
}

function PlanSteps({ plan }: { plan: BuildSubmissionResult }) {
  if (!plan.previewLines.length) {
    return <p className="text-[13px] text-[var(--text-muted)]">完成配置后可预览执行顺序。</p>;
  }
  const payload = plan.payload;
  const steps = payload?.job_type === "suite"
    ? payload.params?.steps
    : payload ? [{ type: payload.job_type, params: payload.params }] : undefined;
  return (
    <ol className="plan-steps">
      {plan.previewLines.map((line, index) => {
        const step = steps?.[index];
        const p = step?.params;
        const bench = step?.type === "bench" && p?.dataset && Array.isArray(p.max_concurrency);
        const [name, ...summary] = line.replace(/^\[\d+\]\s*/, "").split(" · ");
        return (
          <li key={index}>
            <strong className="text-sm font-semibold">{bench ? "性能压测" : name}</strong>
            {bench ? (
              <dl>
                <dt>数据集</dt><dd>{p.dataset}</dd>
                <dt>{p.qps?.length ? "目标 QPS" : "并发度"}</dt>
                <dd>{(p.qps?.length ? p.qps : p.max_concurrency).join(" / ")}</dd>
                {p.qps?.length > 0 && (
                  <><dt>并发上限</dt><dd>{p.max_concurrency[0] == null ? "不限" : p.max_concurrency.join(" / ")}</dd></>
                )}
                <dt>{p.input_len != null ? "输入 / 输出" : "最大输出"}</dt>
                <dd>{p.input_len != null ? `${p.input_len} / ` : ""}{p.output_len} tokens</dd>
                <dt>每档请求</dt><dd>{p.num_requests ?? "全量"} × {p.repeat ?? 1} 轮</dd>
                <dt>预热请求</dt><dd>{p.num_warmup_requests ?? "默认"}</dd>
                <dt>缓存</dt><dd>{p.disable_flush_cache ? "保留缓存" : "每轮清空"}</dd>
              </dl>
            ) : (
              <p className="mt-1 text-[13px] leading-relaxed text-[var(--text-muted)]">{summary.join("，")}</p>
            )}
          </li>
        );
      })}
    </ol>
  );
}

export function ExecutionPlan({
  target, plan, submitting, validating, onValidate, validation, submitError, queueLength,
}: ExecutionPlanProps) {
  const registered = target.onlineTarget !== MANUAL_TARGET_VALUE;
  const enabled = plan.ok && !!plan.payload;
  const message = submitError || validation?.msg;
  const failed = submitError || (validation && !validation.ok);
  return (
    <Card className="execution-plan" id="execution-plan" tabIndex={-1}>
      <h2 className="text-base font-semibold">执行计划</h2>
      <div className="plan-target">
        <Server className="mt-0.5 size-4 text-[var(--brand)]" aria-hidden="true" />
        <div className="min-w-0">
          <p className="font-semibold">{registered ? target.onlineTarget : target.baseUrl || "待填写服务地址"}</p>
          <p className="mt-1 text-xs text-[var(--text-muted)]">{[target.model, target.revision].filter(Boolean).join(" / ") || "自动探测模型"}</p>
        </div>
      </div>
      <div className="plan-content">
        <PlanSteps plan={plan} />
        <p className="mt-4 text-xs leading-relaxed text-[var(--text-muted)]">
          {queueLength > 0 ? `该地址已有 ${queueLength} 个运行中或排队任务，新任务将依次执行。` : "同一服务的任务会按提交顺序执行。"}
        </p>
      </div>
      <div className="plan-actions">
        {message && (
          <p role={failed ? "alert" : "status"} className={failed ? "text-[var(--crimson)]" : "text-[var(--emerald)]"}>
            {failed ? <XCircle className="size-4" aria-hidden="true" /> : <CheckCircle2 className="size-4" aria-hidden="true" />}
            {message}
          </p>
        )}
        <Button type="submit" size="lg" variant="primary" loading={submitting} disabled={validating}>
          {!submitting && <Play className="size-4" aria-hidden="true" />}
          {submitting ? "正在提交" : "提交测试任务"}
        </Button>
        <Button loading={validating} disabled={submitting} onClick={onValidate}>提交前校验</Button>
        <div className="flex flex-wrap justify-center gap-1">
          <CopyButton variant="ghost" label="复制 CLI" disabled={!enabled}
            getText={() => buildRedactedCliSnippet(plan.payload!, window.location.origin)} />
          <CopyButton variant="ghost" label="复制 HTTP 请求" disabled={!enabled}
            getText={() => buildRedactedCurlSnippet(plan.payload!, window.location.origin)} />
        </div>
      </div>
    </Card>
  );
}
