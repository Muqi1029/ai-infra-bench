import * as React from "react";
import { ExternalLink } from "lucide-react";
import { buildMonitorCommand, buildRegisterCurlCommand } from "../lib/podRegisterCmd";
import { Badge } from "./ui/badge";
import { CopyButton } from "./ui/copy-button";
import { Input, Label } from "./ui/input";
import { SegmentedControl } from "./ui/primitives";
import { Sheet, SheetContent, SheetDescription, SheetHeader, SheetTitle } from "./ui/sheet";

interface CliSheetProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  studioDomain: string;
  onStudioDomainChange: (next: string) => void;
  apiVersion: string;
  hiddenStatesAvailable: boolean;
  promBaseUrl: string | null;
  grafanaBaseUrl: string | null;
}

export function CliSheet({
  open,
  onOpenChange,
  studioDomain,
  onStudioDomainChange,
  apiVersion,
  hiddenStatesAvailable,
  promBaseUrl,
  grafanaBaseUrl,
}: CliSheetProps) {
  const [enginePreset, setEnginePreset] = React.useState<"SGLang" | "vLLM">("SGLang");

  const effectiveDomain =
    studioDomain.trim().replace(/\/+$/, "") ||
    (typeof window !== "undefined" ? window.location.origin : "http://127.0.0.1:9091");

  const monitorCmd = buildMonitorCommand({
    studioUrl: effectiveDomain,
    engine: enginePreset,
    cluster: "gpu",
  });

  const registerCurl = buildRegisterCurlCommand({
    studioUrl: effectiveDomain,
    cluster: "gpu",
  });

  return (
    <Sheet open={open} onOpenChange={onOpenChange}>
      <SheetContent className="max-w-xl">
        <SheetHeader>
          <SheetTitle>内网接入与 CLI 命令</SheetTitle>
          <SheetDescription>
            在 GPU 节点运行 aib monitor 包装启动推理服务，进程启动时自动接入 Studio，退出后会话自动归档。
          </SheetDescription>
        </SheetHeader>
        <div className="px-7 py-6 flex-1 overflow-y-auto flex flex-col gap-5">
          <div className="flex flex-col gap-1.5">
            <Label htmlFor="cli-studio-domain">AIB Studio 服务地址（同步至下方命令）</Label>
            <Input
              id="cli-studio-domain"
              value={studioDomain}
              onChange={(e) => onStudioDomainChange(e.target.value)}
              placeholder="http://127.0.0.1:9091"
              className="font-mono text-xs"
            />
          </div>

          <div>
            <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
              <span className="text-xs font-semibold text-[var(--ink)]">
                Pod 一体化启动命令
              </span>
              <div className="flex items-center gap-2">
                <SegmentedControl
                  ariaLabel="推理引擎模板"
                  value={enginePreset}
                  onChange={setEnginePreset}
                  options={[
                    { value: "SGLang", label: "SGLang" },
                    { value: "vLLM", label: "vLLM" },
                  ]}
                />
                <CopyButton label="复制命令" getText={() => monitorCmd} />
              </div>
            </div>
            <pre
              tabIndex={0}
              role="region"
              aria-label="GPU 服务启动自动注册命令"
              className="m-0 rounded-xl border border-[var(--border)] bg-[var(--code-bg)] p-3.5 text-xs text-[var(--code-ink)] overflow-x-auto whitespace-pre-wrap break-all font-mono leading-relaxed"
            >
              <code>{monitorCmd}</code>
            </pre>
            <p className="mt-2 text-xs text-[var(--ink-muted)] leading-relaxed">
              请将 <code className="font-mono">/path/to/model</code> 替换为模型路径；使用 SSH 转发时将地址改为 GPU 节点可访问的 Studio URL。
            </p>
          </div>

          <div>
            <div className="flex items-center justify-between mb-2">
              <span className="text-xs font-semibold text-[var(--ink)]">
                HTTP 注册接口示例 (POST /api/register)
              </span>
              <CopyButton label="复制 curl" getText={() => registerCurl} />
            </div>
            <pre className="m-0 rounded-xl border border-[var(--border)] bg-[var(--code-bg)] p-3.5 text-xs text-[var(--code-ink)] overflow-x-auto whitespace-pre-wrap break-all font-mono leading-relaxed">
              <code>{registerCurl}</code>
            </pre>
          </div>

          <div className="border-t border-[var(--border)] pt-4 flex flex-col gap-2 text-xs">
            <div className="font-semibold text-[var(--ink)]">平台能力与端点</div>
            <div className="flex items-center justify-between py-1">
              <span className="text-[var(--ink-muted)]">Studio API 版本</span>
              <Badge tone="brand" className="font-mono">
                v{apiVersion || "1.0"}
              </Badge>
            </div>
            <div className="flex items-center justify-between py-1">
              <span className="text-[var(--ink-muted)]">Hidden States (numpy)</span>
              <Badge tone={!hiddenStatesAvailable ? "warning" : "success"}>
                {!hiddenStatesAvailable ? "未安装可选依赖" : "可用"}
              </Badge>
            </div>
            <div className="flex items-center justify-between py-1">
              <span className="text-[var(--ink-muted)]">Prometheus 时序采集</span>
              {promBaseUrl ? (
                <a
                  href={promBaseUrl}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-flex items-center gap-1 font-semibold text-[var(--accent)] font-mono"
                >
                  <span>{promBaseUrl}</span>
                  <ExternalLink className="w-3 h-3" strokeWidth={1.75} aria-hidden="true" />
                </a>
              ) : (
                <Badge tone="neutral" className="font-mono">
                  未启用
                </Badge>
              )}
            </div>
            <div className="flex items-center justify-between py-1">
              <span className="text-[var(--ink-muted)]">Grafana 看板</span>
              {grafanaBaseUrl ? (
                <a
                  href={`${grafanaBaseUrl}/d/sglang-dashboard/sglang-overview?orgId=1&refresh=5s`}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-flex items-center gap-1 font-semibold text-[var(--accent)] font-mono"
                >
                  <span>{grafanaBaseUrl}</span>
                  <ExternalLink className="w-3 h-3" strokeWidth={1.75} aria-hidden="true" />
                </a>
              ) : (
                <Badge tone="neutral" className="font-mono">
                  未启用
                </Badge>
              )}
            </div>
          </div>
        </div>
      </SheetContent>
    </Sheet>
  );
}
