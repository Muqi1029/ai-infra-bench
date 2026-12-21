import { ExternalLink } from "lucide-react";
import { Badge } from "./ui/badge";
import { CopyButton } from "./ui/copy-button";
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
  return (
      <Sheet open={open} onOpenChange={onOpenChange}>
        <SheetContent className="max-w-lg">
          <SheetHeader>
            <SheetTitle>自动注册服务</SheetTitle>
            <SheetDescription>
              在 GPU 节点运行，服务启动时自动接入，进程退出后会话归档。
            </SheetDescription>
          </SheetHeader>
          <div className="p-5 flex-1 overflow-y-auto flex flex-col gap-4">
            <div>
              <div className="flex items-center justify-between mb-2">
                <span className="text-xs font-semibold text-[var(--text-sec)]">SGLang 启动示例</span>
                <CopyButton label="复制命令" getText={() => command} />
              </div>
              <pre
                tabIndex={0}
                role="region"
                aria-label="GPU 服务启动自动注册命令"
                className="m-0 rounded-[8px] border border-[var(--border)] bg-[#101a2b] p-3.5 text-xs text-[#e6e6f0] overflow-x-auto whitespace-pre-wrap break-all tabular-mono"
              >
                <code>{command}</code>
              </pre>
              <p className="mt-3 text-[13px] text-[var(--text-muted)]">
                请将 <code>/path/to/model</code> 换成模型路径。使用 SSH 转发时，将 <code>--server</code> 换成 GPU 节点可以访问的 Studio 地址。
              </p>
            </div>

            <div className="border-t border-[var(--border)] pt-4 flex flex-col gap-2 text-xs">
              <div className="font-semibold text-[var(--text-sec)]">平台信息</div>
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
                    未启用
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
