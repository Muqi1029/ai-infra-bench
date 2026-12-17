import * as React from "react";
import { Download, ExternalLink } from "lucide-react";
import type { CompareStat } from "../types";
import { buildPlotMetricsUrl } from "../lib/api";
import { Card } from "./ui/card";
import { Button } from "./ui/button";

export interface PlotMetricsFrameProps {
  sessionIds: string[];
  baselineJobId?: string | null;
  candidateJobId?: string | null;
  baselineSessionId?: string | null;
  workload?: string | null;
  stat?: CompareStat;
  title?: string;
  subtitle?: string;
  minHeight?: number;
}

function resolveStudioTheme(): "light" | "dark" {
  if (typeof document === "undefined") return "light";
  const content = document
    .querySelector('meta[name="color-scheme"]')
    ?.getAttribute("content");
  if (content === "dark") return "dark";
  if (content === "light") return "light";
  if (typeof window !== "undefined" && window.matchMedia) {
    return window.matchMedia("(prefers-color-scheme: dark)").matches
      ? "dark"
      : "light";
  }
  return "light";
}

export function PlotMetricsFrame({
  sessionIds,
  baselineJobId,
  candidateJobId,
  baselineSessionId,
  workload,
  stat = "p95",
  title = "plot-metrics 性能全景与 Pareto 交互图表",
  subtitle = "复用 aib plot-metrics 引擎 · 支持吞吐/延迟/Pareto/基线偏差对比、SLO 阈值线与多轮中位数汇总",
  minHeight = 480,
}: PlotMetricsFrameProps) {
  const frameId = React.useId();
  const iframeRef = React.useRef<HTMLIFrameElement>(null);
  const initialThemeRef = React.useRef<"light" | "dark">(resolveStudioTheme());
  const [iframeHeight, setIframeHeight] = React.useState<number>(minHeight);
  const [loading, setLoading] = React.useState<boolean>(true);

  const sessionKey = sessionIds.join(",");
  const embedUrl = React.useMemo(
    () =>
      buildPlotMetricsUrl({
        sessionIds,
        baselineJobId,
        candidateJobId,
        baselineSessionId,
        workload,
        stat,
        embed: true,
        theme: initialThemeRef.current,
        frameId,
      }),
    [sessionKey, baselineJobId, candidateJobId, baselineSessionId, workload, stat, frameId]
  );

  const standaloneUrl = React.useMemo(
    () =>
      buildPlotMetricsUrl({
        sessionIds,
        baselineJobId,
        candidateJobId,
        baselineSessionId,
        workload,
        stat,
        embed: false,
      }),
    [sessionKey, baselineJobId, candidateJobId, baselineSessionId, workload, stat]
  );

  const downloadUrl = React.useMemo(
    () =>
      buildPlotMetricsUrl({
        sessionIds,
        baselineJobId,
        candidateJobId,
        baselineSessionId,
        workload,
        stat,
        download: true,
      }),
    [sessionKey, baselineJobId, candidateJobId, baselineSessionId, workload, stat]
  );

  // Reset height/loading indicator when the report target changes.
  React.useEffect(() => {
    setLoading(true);
    setIframeHeight(minHeight);
  }, [embedUrl, minHeight]);

  const syncThemeToIframe = React.useCallback(() => {
    const win = iframeRef.current?.contentWindow;
    if (!win || typeof window === "undefined") return;
    const theme = resolveStudioTheme();
    try {
      win.postMessage({ type: "aib-studio-theme", theme }, window.location.origin);
    } catch {
      // Ignore postMessage failure before iframe document finishes mounting.
    }
  }, []);

  React.useEffect(() => {
    if (typeof document === "undefined" || typeof window === "undefined") return;
    const meta = document.querySelector('meta[name="color-scheme"]');
    const observer =
      meta && typeof MutationObserver !== "undefined"
        ? new MutationObserver(() => syncThemeToIframe())
        : null;
    if (meta && observer) {
      observer.observe(meta, { attributes: true, attributeFilter: ["content"] });
    }
    const mq = window.matchMedia
      ? window.matchMedia("(prefers-color-scheme: dark)")
      : null;
    mq?.addEventListener("change", syncThemeToIframe);
    return () => {
      observer?.disconnect();
      mq?.removeEventListener("change", syncThemeToIframe);
    };
  }, [syncThemeToIframe]);

  React.useEffect(() => {
    if (typeof window === "undefined") return;
    const onMessage = (event: MessageEvent) => {
      if (event.origin !== window.location.origin || !event.data) return;
      if (
        event.data.type === "aib-plot-metrics-height" &&
        event.data.frameId === frameId &&
        typeof event.data.height === "number" &&
        Number.isFinite(event.data.height)
      ) {
        const clamped = Math.min(6000, Math.max(minHeight, Math.ceil(event.data.height)));
        setIframeHeight(clamped);
      }
    };
    window.addEventListener("message", onMessage);
    return () => window.removeEventListener("message", onMessage);
  }, [frameId, minHeight]);

  return (
    <Card className="overflow-hidden">
      <div className="px-5 py-3 border-b border-[var(--border)] flex flex-wrap items-center justify-between gap-2.5">
        <div className="min-w-0">
          <h3 className="text-sm font-bold m-0 text-[var(--text)]">{title}</h3>
          {subtitle && (
            <p className="text-xs text-[var(--text-muted)] m-0 mt-0.5">{subtitle}</p>
          )}
        </div>
        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <Button asChild variant="secondary" size="sm" className="min-h-[30px] px-2.5">
            <a href={standaloneUrl} target="_blank" rel="noopener noreferrer">
              <ExternalLink className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
              <span>新窗口打开</span>
            </a>
          </Button>
          <Button asChild variant="secondary" size="sm" className="min-h-[30px] px-2.5">
            <a href={downloadUrl}>
              <Download className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
              <span>导出 HTML</span>
            </a>
          </Button>
        </div>
      </div>

      <div className="relative w-full bg-[var(--surface)]">
        {loading && (
          <div className="px-5 py-3 text-xs text-[var(--text-muted)] border-b border-[var(--border)] bg-[var(--surface-subtle)]/50">
            正在加载 plot-metrics 交互图表...
          </div>
        )}
        <iframe
          ref={iframeRef}
          src={embedUrl}
          title={title}
          onLoad={() => {
            setLoading(false);
            syncThemeToIframe();
          }}
          className="w-full border-0 block bg-[var(--surface)]"
          style={{ height: `${iframeHeight}px` }}
        />
      </div>
    </Card>
  );
}
