import * as React from "react";
import {
  AlertCircle, CheckCircle2, ExternalLink, ListFilter, Play, Plus, Search,
  SearchX, Trash2, X,
} from "lucide-react";
import type { LiveTarget } from "../types";
import { serviceInfo, serviceStatus } from "../lib/telemetry";
import { fmtAgeSeconds, fmtTimestamp } from "../lib/utils";
import { ServiceConnection, type RegisterService } from "../components/ServiceConnection";
import { Reachability, ServiceList } from "../components/ServiceList";
import { ServiceTrends } from "../components/ServiceTrends";
import { Button } from "../components/ui/button";
import { Card } from "../components/ui/card";
import { ViewToggle } from "../components/ui/view-toggle";
import { PageHeader } from "../components/ui/page-header";
import { EmptyState } from "../components/ui/empty-state";
import { Input } from "../components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "../components/ui/select";
import { Sheet, SheetContent, SheetDescription, SheetHeader, SheetTitle } from "../components/ui/sheet";

interface MonitorViewProps {
  targets: LiveTarget[];
  loading: boolean;
  error: string | null;
  onRetry: () => void;
  focusedTarget: string | null;
  onSelectTarget: (label: string) => void;
  onJumpToBench: (label: string) => void;
  onRequestDeregister: (label: string) => void;
  onRegisterManual: RegisterService;
  onOpenCliSheet: () => void;
  grafanaBaseUrl: string | null;
}

const filters = [
  { key: "model", label: "模型" },
  { key: "revision", label: "版本" },
  { key: "cluster", label: "集群" },
] as const;
const all = { model: "", revision: "", cluster: "" };

export function MonitorView({
  targets, loading, error, onRetry, focusedTarget, onSelectTarget,
  onJumpToBench, onRequestDeregister, onRegisterManual, onOpenCliSheet, grafanaBaseUrl,
}: MonitorViewProps) {
  const [adding, setAdding] = React.useState(false);
  const [added, setAdded] = React.useState("");
  const [detailLabel, setDetailLabel] = React.useState<string | null>(null);
  const [query, setQuery] = React.useState("");
  const [attentionOnly, setAttentionOnly] = React.useState(false);
  const [showFilters, setShowFilters] = React.useState(false);
  const [criteria, setCriteria] = React.useState(all);
  const [now, setNow] = React.useState(Date.now);
  const trend = React.useRef<HTMLDivElement>(null);
  const hasServices = targets.length > 0;

  React.useEffect(() => {
    if (!hasServices) return;
    const timer = window.setInterval(() => setNow(Date.now()), 5000);
    return () => window.clearInterval(timer);
  }, [hasServices]);

  const records = React.useMemo(() => targets.map((target) => ({
    target, info: serviceInfo(target), status: serviceStatus(target, now),
  })), [targets, now]);
  const attention = records.filter((row) => row.status.attention).length;
  const filterCount = Object.values(criteria).filter(Boolean).length;
  const search = query.trim().toLowerCase();
  const filtered = records.filter(({ target, info, status }) => {
    if (attentionOnly && !status.attention) return false;
    if (filters.some(({ key }) => criteria[key] && info[key] !== criteria[key])) return false;
    return !search || [target.label, target.base_url, target.session_name, ...Object.values(info)]
      .some((value) => value?.toLowerCase().includes(search));
  });
  const active = filtered.find(({ target }) => target.label === focusedTarget) || filtered[0];
  const detail = records.find(({ target }) => target.label === detailLabel);
  const reset = () => {
    setCriteria(all);
    setAttentionOnly(false);
    setQuery("");
  };
  const connected = (url: string) => {
    reset();
    setAdding(false);
    setAdded(url);
  };
  const openTrends = (label: string) => {
    onSelectTarget(label);
    window.requestAnimationFrame(() => {
      trend.current?.focus({ preventScroll: true });
      trend.current?.scrollIntoView({ block: "start" });
    });
  };
  const openCli = () => {
    setAdding(false);
    onOpenCliSheet();
  };

  return (
    <div className="monitor-view">
      <PageHeader title="服务监控">
        {hasServices && (
          <Button onClick={() => setAdding(true)}>
            <Plus className="size-4" aria-hidden="true" />接入服务
          </Button>
        )}
      </PageHeader>
      {error && (
        <div role="alert" className="service-feedback text-[var(--crimson)] bg-[var(--crimson-soft)]">
          <AlertCircle className="size-4" aria-hidden="true" />
          <span className="min-w-0 flex-1">未能更新服务列表。{error}</span>
          <Button size="sm" onClick={onRetry} loading={loading}>重试</Button>
        </div>
      )}
      {added && (
        <div role="status" className="service-feedback bg-[var(--emerald-soft)] text-[var(--emerald)]">
          <CheckCircle2 className="size-4" aria-hidden="true" />
          <span className="min-w-0 flex-1">已接入 {added}</span>
          <Button size="icon" variant="ghost" aria-label="关闭接入提示" onClick={() => setAdded("")}>
            <X className="size-4" aria-hidden="true" />
          </Button>
        </div>
      )}
      {!hasServices && !error && (loading ? (
        <Card className="p-5" aria-busy="true" role="status">
          <span className="sr-only">正在加载服务</span>
          <div className="flex flex-col gap-4 motion-safe:animate-pulse" aria-hidden="true">
            <div className="h-6 w-36 rounded bg-[var(--surface-subtle)]" />
            {[1, 2, 3].map((i) => <div key={i} className="h-12 rounded bg-[var(--surface-subtle)]" />)}
          </div>
        </Card>
      ) : (
        <ServiceConnection first onRegister={onRegisterManual} onOpenCli={openCli} onConnected={connected} />
      ))}
      {hasServices && (
        <Card className="service-panel">
          <div className="service-toolbar">
            <ViewToggle label="服务状态" value={attentionOnly ? "attention" : "all"}
              onChange={(id) => setAttentionOnly(id === "attention")}
              options={[
                { id: "all", label: "全部服务", count: targets.length },
                { id: "attention", label: "需关注", count: attention, title: "推理不可达、缺少地址、指标过期或缺失，或 KV Cache 超过 85%" },
              ]} />
            <search className="service-search">
              <div className="relative min-w-0 flex-1">
                <Search aria-hidden="true" className="absolute left-3 top-1/2 size-4 -translate-y-1/2 text-[var(--text-muted)]" />
                <Input type="search" aria-label="搜索服务、模型或地址" placeholder="搜索服务、模型或地址"
                  value={query} onChange={(event) => setQuery(event.target.value)} className="min-h-9 pl-9 text-[13px]" />
              </div>
              <Button size="sm" className="min-h-9" aria-expanded={showFilters} aria-controls="service-filters"
                onClick={() => setShowFilters(!showFilters)}>
                <ListFilter className="size-4" aria-hidden="true" />
                筛选{filterCount ? ` (${filterCount})` : ""}
              </Button>
            </search>
          </div>
          {showFilters && (
            <div className="service-filters" id="service-filters">
              {filters.map(({ key, label }) => {
                const values = [...new Set([...records.map(({ info }) => info[key]), criteria[key]].filter(Boolean))].sort();
                return (
                  <Select key={key} value={criteria[key] || "__all__"}
                    onValueChange={(value) => setCriteria({ ...criteria, [key]: value === "__all__" ? "" : value })}>
                    <SelectTrigger aria-label={`按${label}筛选`} className="min-h-9 text-[13px]">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value="__all__">全部{label}</SelectItem>
                      {values.map((value) => <SelectItem key={value} value={value}>{value}</SelectItem>)}
                    </SelectContent>
                  </Select>
                );
              })}
              <Button variant="ghost" size="sm" onClick={reset}>清空筛选</Button>
            </div>
          )}
          {active ? (
            <ServiceList rows={filtered} active={active.target.label} onSelect={onSelectTarget}
              onDetails={setDetailLabel} onLaunch={onJumpToBench} onTrends={openTrends} />
          ) : (
            <EmptyState icon={attentionOnly && !attention ? CheckCircle2 : SearchX}
              title={attentionOnly && !attention ? "没有需要关注的服务" : "没有匹配的服务"}
              description={attentionOnly && !attention ? undefined : "换个关键词，或清空筛选条件查看全部服务。"}>
              <Button size="sm" className="mt-3" onClick={reset}>查看全部服务</Button>
            </EmptyState>
          )}
        </Card>
      )}
      {active && (
        <Card id="service-trends" tabIndex={-1} ref={trend} className="overflow-hidden">
          <ServiceTrends key={active.target.label} target={active.target} status={active.status}
            onLaunch={() => onJumpToBench(active.target.label)} onDetails={() => setDetailLabel(active.target.label)} />
        </Card>
      )}
      <Sheet open={adding} onOpenChange={setAdding}>
        <SheetContent className="max-w-lg">
          <SheetHeader>
            <SheetTitle>接入服务</SheetTitle>
            <SheetDescription>输入 Studio 可以访问的推理服务地址。</SheetDescription>
          </SheetHeader>
          <div className="flex-1 overflow-y-auto p-5">
            <ServiceConnection onRegister={onRegisterManual} onOpenCli={openCli} onConnected={connected} />
          </div>
        </SheetContent>
      </Sheet>
      <Sheet open={!!detail} onOpenChange={(next) => { if (!next) setDetailLabel(null); }}>
        {detail && (
          <SheetContent className="max-w-lg">
            <SheetHeader>
              <SheetTitle>服务详情</SheetTitle>
              <SheetDescription>{detail.target.label}</SheetDescription>
            </SheetHeader>
            <div className="min-h-0 flex-1 overflow-auto px-5 py-3">
              <dl className="service-info">
                <dt>推理接口</dt><dd><Reachability status={detail.status} /></dd>
                <dt>服务地址</dt><dd>{detail.target.base_url}</dd>
                <dt>接入方式</dt><dd>{detail.target.mode === "push" ? "Push 推送" : "Pull 拉取"}</dd>
                <dt>最近采样</dt><dd>{detail.status.sampled
                  ? `${fmtTimestamp(detail.target.last_sample_at)}（${fmtAgeSeconds(detail.status.age)}）` : "暂无指标"}</dd>
                <dt>模型</dt><dd>{detail.info.model || "未识别"}</dd>
                <dt>版本</dt><dd>{detail.info.revision || "—"}</dd>
                <dt>硬件</dt><dd>{detail.target.hardware_info?.summary || "—"}</dd>
                <dt>引擎</dt><dd>{[detail.target.server_info?.engine, detail.target.server_info?.version].filter(Boolean).join(" ") || "—"}</dd>
                <dt>会话</dt><dd>{detail.target.session_name || detail.target.session_id || "—"}</dd>
                <dt>标签</dt><dd>{Object.entries(detail.target.labels || {}).map(([k,v]) => k + "=" + v).join(", ") || "—"}</dd>
              </dl>
              {detail.target.server_info?.launch_command && (
                <div className="mt-4">
                  <h3 className="mb-2 font-semibold">启动命令</h3>
                  <pre className="whitespace-pre-wrap break-all text-xs">{detail.target.server_info.launch_command}</pre>
                </div>
              )}
              {Object.keys(detail.target.server_info?.server_args || {}).length > 0 && (
                <div className="mt-5">
                  <h3 className="mb-2 font-semibold">启动参数</h3>
                  <pre className="whitespace-pre-wrap break-all text-xs">{JSON.stringify(detail.target.server_info?.server_args, null, 2)}</pre>
                </div>
              )}
              {grafanaBaseUrl && (
                <Button asChild variant="secondary" size="sm" className="mt-5">
                  <a target="_blank" rel="noopener noreferrer"
                    href={`${grafanaBaseUrl}/d/sglang-dashboard/sglang-overview?orgId=1&var-aib_target=${encodeURIComponent(detail.target.label)}&refresh=5s`}>
                    在 Grafana 中查看<ExternalLink className="size-3.5" aria-hidden="true" />
                  </a>
                </Button>
              )}
            </div>
            <div className="flex items-center justify-between gap-2 border-t border-[var(--border)] p-5">
              <Button variant="danger" onClick={() => onRequestDeregister(detail.target.label)}>
                <Trash2 aria-hidden="true" className="size-4" />注销监控
              </Button>
              <Button variant="primary" onClick={() => onJumpToBench(detail.target.label)}>
                <Play aria-hidden="true" className="size-4" />发起测试
              </Button>
            </div>
          </SheetContent>
        )}
      </Sheet>
    </div>
  );
}
