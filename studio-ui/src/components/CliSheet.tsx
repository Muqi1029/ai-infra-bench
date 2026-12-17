import * as React from "react";
import { Check, Copy, ExternalLink } from "lucide-react";
import { Badge } from "./ui/badge";
import { Button } from "./ui/button";
import { Sheet, SheetContent, SheetDescription, SheetHeader, SheetTitle } from "./ui/sheet";

interface CliSheetProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  command: string;
  apiVersion: string;
  hiddenStatesAvailable: boolean;
  promBaseUrl: string | null;
  grafanaBaseUrl: string | null;
}

export function CliSheet({
  open,
  onOpenChange,
  command,
  apiVersion,
  hiddenStatesAvailable,
  promBaseUrl,
  grafanaBaseUrl,
}: CliSheetProps) {
  const [copied, setCopied] = React.useState(false);

  return (
      <Sheet open={open} onOpenChange={onOpenChange}>
        <SheetContent className="max-w-lg">
          <SheetHeader>
            <SheetTitle>GPU 服务自动注册命令与平台能力</SheetTitle>
            <SheetDescription>
              在推理节点启动命令前包裹此命令即可自动注册上线，进程退出自动下线归档
            </SheetDescription>
          </SheetHeader>
          <div className="p-5 flex-1 overflow-y-auto flex flex-col gap-4">
            <div>
              <div className="flex items-center justify-between mb-2">
                <span className="text-xs font-semibold text-[var(--text-sec)]">启动包裹命令</span>
                <Button
                  variant="secondary"
                  size="sm"
                  onClick={() => {
                    navigator.clipboard?.writeText(command);
                    setCopied(true);
                    setTimeout(() => setCopied(false), 1500);
                  }}
                >
                  {copied ? (
                    <>
                      <Check className="w-3.5 h-3.5 text-[var(--emerald)]" strokeWidth={2} aria-hidden="true" />
                      <span>已复制</span>
                    </>
                  ) : (
                    <>
                      <Copy className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                      <span>复制命令</span>
                    </>
                  )}
                </Button>
              </div>
              <pre
                tabIndex={0}
                role="region"
                aria-label="GPU 服务启动自动注册命令"
                className="m-0 rounded-[8px] border border-[var(--border)] bg-[#0c0c14] p-3.5 text-xs text-[#e6e6f0] overflow-x-auto whitespace-pre-wrap break-all tabular-mono"
              >
                <code>{command}</code>
              </pre>
            </div>

            <div className="border-t border-[var(--border)] pt-4 flex flex-col gap-2 text-xs">
              <div className="font-semibold text-[var(--text-sec)]">平台组件与 API 能力</div>
              <div className="flex items-center justify-between py-1">
                <span className="text-[var(--text-muted)]">Studio API 版本</span>
                <Badge tone="brand" className="tabular-mono">
                  v{apiVersion || "1.0"}
                </Badge>
              </div>
              <div className="flex items-center justify-between py-1">
                <span className="text-[var(--text-muted)]">Hidden States (numpy)</span>
                <Badge tone={!hiddenStatesAvailable ? "warning" : "success"}>
                  {!hiddenStatesAvailable ? "未安装可选依赖" : "可用"}
                </Badge>
              </div>
              <div className="flex items-center justify-between py-1">
                <span className="text-[var(--text-muted)]">Prometheus 时序采集</span>
                {promBaseUrl ? (
                  <a
                    href={promBaseUrl}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex items-center gap-1 font-semibold text-[var(--brand)] tabular-mono"
                  >
                    <span>{promBaseUrl}</span>
                    <ExternalLink className="w-3 h-3" strokeWidth={1.75} aria-hidden="true" />
                  </a>
                ) : (
                  <Badge tone="neutral" className="tabular-mono">
                    按需关闭 (--no-prometheus)
                  </Badge>
                )}
              </div>
              <div className="flex items-center justify-between py-1">
                <span className="text-[var(--text-muted)]">Grafana 看板</span>
                {grafanaBaseUrl ? (
                  <a
                    href={`${grafanaBaseUrl}/d/sglang-dashboard/sglang-overview?orgId=1&refresh=5s`}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex items-center gap-1 font-semibold text-[var(--brand)] tabular-mono"
                  >
                    <span>{grafanaBaseUrl}</span>
                    <ExternalLink className="w-3 h-3" strokeWidth={1.75} aria-hidden="true" />
                  </a>
                ) : (
                  <Badge tone="neutral" className="tabular-mono">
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
