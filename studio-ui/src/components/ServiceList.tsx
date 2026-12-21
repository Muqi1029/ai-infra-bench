import * as React from "react";
import { ChartNoAxesCombined, Ellipsis, Play } from "lucide-react";
import type { LiveTarget } from "../types";
import { cn, fmtNum } from "../lib/utils";
import { serviceInfo, serviceStatus } from "../lib/telemetry";
import { ServiceName } from "./ServiceName";
import { Badge } from "./ui/badge";
import { Button } from "./ui/button";

type ServiceStatus = ReturnType<typeof serviceStatus>;

export function Reachability({ status }: { status: ServiceStatus }) {
  return (
    <span className="flex items-center gap-1.5 font-medium" style={{ color: `var(--${status.tone})` }}>
      <span className="size-[7px] rounded-full bg-current" aria-hidden="true" />
      {status.inference}
    </span>
  );
}

function ThroughputTrace({ target }: { target: LiveTarget }) {
  const points = target.series || [];
  const values = points.map((p) => p.gen_throughput_tps);
  const valid = values.filter((v): v is number => v != null && Number.isFinite(v));
  if (valid.length < 2) return null;
  const high = Math.max(...valid);
  const low = Math.min(...valid);
  const span = Math.max(high - low, high * 0.15, 1);
  let start = true;
  const path = values.map((v, i) => {
    if (v == null || !Number.isFinite(v)) {
      start = true;
      return "";
    }
    const command = start ? "M" : "L";
    start = false;
    const x = (i / (points.length - 1)) * 70;
    const y = 13 - ((v - (high + low) / 2) / span) * 20;
    return command + x.toFixed(1) + " " + y.toFixed(1);
  }).join("");
  return (
    <svg viewBox="0 0 70 26" className="throughput-trace" fill="none" aria-hidden="true">
      <path d={path} stroke="currentColor" strokeWidth={1.65} strokeLinejoin="round" strokeLinecap="round" />
    </svg>
  );
}

interface ServiceListProps {
  rows: { target: LiveTarget; status: ServiceStatus }[];
  active: string;
  onSelect: (label: string) => void;
  onLaunch: (label: string) => void;
  onDetails: (label: string) => void;
  onTrends: (label: string) => void;
}

export function ServiceList({ rows, active, onSelect, onLaunch, onDetails, onTrends }: ServiceListProps) {
  const handleKey = (event: React.KeyboardEvent<HTMLButtonElement>, index: number) => {
    const next = event.key === "ArrowDown" ? index + 1 : event.key === "ArrowUp" ? index - 1 : null;
    if (next == null || !rows[next]) return;
    event.preventDefault();
    const table = event.currentTarget.closest("table");
    table?.querySelectorAll<HTMLButtonElement>(".service-pick")[next]?.focus();
    onSelect(rows[next].target.label);
  };
  return (
    <div className="service-scroll">
      <table className="service-list" aria-label="在线推理服务">
        <thead>
          <tr>
            <th scope="col">服务 / 地址</th>
            <th scope="col">模型 / 版本</th>
            <th scope="col">推理接口</th>
            <th scope="col">生成吞吐 <span className="font-normal">tok/s</span></th>
            <th scope="col">KV Cache</th>
            <th scope="col">运行 / 等待</th>
            <th scope="col">操作</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(({ target, status }, i) => {
            const { label, base_url, mode } = target;
            const { model, revision, cluster } = serviceInfo(target);
            const latest = status.sampled ? target.latest : undefined;
            const kv = latest?.kv_cache_pct;
            const selected = active === label;
            return (
              <tr key={label} data-selected={selected} data-stale={status.stale}
                onClick={(event) => {
                  if ((event.target as Element).closest("button, a") || window.getSelection()?.toString()) return;
                  onSelect(label);
                }}>
                <td className="service-identity">
                  <button type="button" aria-pressed={selected} aria-controls="service-trends"
                    className="service-pick" onKeyDown={(event) => handleKey(event, i)}
                    aria-label={label} title={`查看 ${label} 的实时趋势`} onClick={() => onSelect(label)}>
                    <ServiceName value={label} />
                  </button>
                  <span className="service-meta tabular-mono" title={base_url}><ServiceName value={base_url} /></span>
                </td>
                <td className="service-model">
                  <span title={model} className="block min-w-0 truncate font-medium"><ServiceName value={model || "模型未识别"} /></span>
                  <span className="service-meta" title={[revision, cluster].filter(Boolean).join(" / ")}>
                    {[revision, cluster].filter(Boolean).join(" / ") || "—"}
                  </span>
                </td>
                <td className="service-status">
                  <Reachability status={status} />
                  <span className={cn("service-meta", status.stale && "sample-stale")}>
                    {mode === "pull" ? "Pull" : "Push"} · {status.sample}
                  </span>
                </td>
                <td className="service-tps">
                  <span className="compact-label">吞吐 tok/s</span>
                  <div className="flex items-center justify-end gap-3">
                    {status.sampled && <ThroughputTrace target={target} />}
                    <span className="service-value">{fmtNum(latest?.gen_throughput_tps, 1)}</span>
                  </div>
                </td>
                <td className="service-kv">
                  <span className="compact-label">KV Cache</span>
                  <div>
                    {kv != null && (
                      <span className="kv-track" aria-hidden="true">
                        <span style={{
                          width: Math.min(Math.max(kv, 0), 100) + "%",
                          backgroundColor: kv > 85 ? "var(--crimson)" : kv > 68 ? "var(--amber)" : "var(--chart-line)",
                        }} />
                      </span>
                    )}
                    <span className={cn("service-value", kv != null && kv > 85 && "text-[var(--crimson)]")}>
                      {kv != null ? fmtNum(kv, 1) + "%" : "—"}
                    </span>
                  </div>
                </td>
                <td className="service-queue">
                  <span className="compact-label">运行 / 等待</span>
                  <span className="service-value">
                    {latest?.running_reqs ?? "—"} <span className="text-[var(--text-muted)]">/</span> {latest?.waiting_reqs ?? "—"}
                  </span>
                  {((latest?.retracted_reqs ?? 0) > 0 || (latest?.paused_reqs ?? 0) > 0) && (
                    <div className="mt-1 flex items-center justify-end gap-1 flex-wrap">
                      {(latest?.retracted_reqs ?? 0) > 0 && (
                        <Badge
                          tone="danger"
                          className="text-[10px] px-1.5 py-0"
                          title="SGLang KV Cache 发生请求驱逐 (sglang:num_retracted_reqs)"
                        >
                          驱逐 {latest?.retracted_reqs}
                        </Badge>
                      )}
                      {(latest?.paused_reqs ?? 0) > 0 && (
                        <Badge
                          tone="warning"
                          className="text-[10px] px-1.5 py-0"
                          title="SGLang 队列请求暂停 (sglang:num_paused_reqs)"
                        >
                          暂停 {latest?.paused_reqs}
                        </Badge>
                      )}
                    </div>
                  )}
                </td>
                <td className="service-actions">
                  <div>
                    <Button variant="ghost" size="sm" onClick={() => onTrends(label)} className="compact-trend"
                      aria-label={`查看 ${label} 的趋势`}>
                      <ChartNoAxesCombined aria-hidden="true" className="size-4" />趋势
                    </Button>
                    <Button variant="ghost" size="sm" onClick={() => onLaunch(label)}
                      aria-label={`对 ${label} 发起测试`} className="service-launch">
                      <Play aria-hidden="true" className="size-3.5" />测试
                    </Button>
                    <Button variant="ghost" size="icon" onClick={() => onDetails(label)}
                      title="服务详情与管理" aria-label={`管理 ${label}`}>
                      <Ellipsis className="size-[18px]" aria-hidden="true" />
                    </Button>
                  </div>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
