import * as React from "react";
import { ChevronDown, ChevronUp, Eye, EyeOff, KeyRound, Plus, Trash2 } from "lucide-react";
import { isSensitiveHeaderName, type CustomHeaderRow } from "../lib/launchForm";
import { cn } from "../lib/utils";
import { Button } from "./ui/button";
import { Input, Label } from "./ui/input";
import { Badge } from "./ui/sheet";

interface BackendAuthHeadersEditorProps {
  apiKey: string;
  onApiKeyChange: (next: string) => void;
  headers: CustomHeaderRow[];
  onHeadersChange: (next: CustomHeaderRow[]) => void;
  error?: string;
  apiKeyInputId?: string;
  heading?: string;
  hint?: string;
  defaultOpen?: boolean;
}

function nextRowId(): string {
  return `hdr_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 7)}`;
}

export function BackendAuthHeadersEditor({
  apiKey,
  onApiKeyChange,
  headers,
  onHeadersChange,
  error,
  apiKeyInputId = "job-api-key",
  heading = "Backend 鉴权与请求 Header (可选)",
  hint = "支持 API Key / Authorization / 自定义 Header；仅在内存透传，不落盘不记日志",
  defaultOpen = false,
}: BackendAuthHeadersEditorProps) {
  const hasAny = Boolean(apiKey.trim()) || headers.some((h) => h.key.trim() || h.value);
  const [open, setOpen] = React.useState(defaultOpen || hasAny || Boolean(error));
  const [showApiKey, setShowApiKey] = React.useState(false);
  const [revealedRows, setRevealedRows] = React.useState<Record<string, boolean>>({});

  React.useEffect(() => {
    if (error || hasAny) {
      setOpen(true);
    }
  }, [error, hasAny]);

  const addHeaderRow = (presetKey = "") => {
    setOpen(true);
    onHeadersChange([...headers, { id: nextRowId(), key: presetKey, value: "" }]);
  };

  const updateRow = (id: string, patch: Partial<CustomHeaderRow>) => {
    onHeadersChange(headers.map((r) => (r.id === id ? { ...r, ...patch } : r)));
  };

  const removeRow = (id: string) => {
    onHeadersChange(headers.filter((r) => r.id !== id));
  };

  const nonEmptyHeaderCount = headers.filter((h) => h.key.trim() || h.value).length;

  return (
    <div
      className={cn(
        "rounded-[10px] border bg-[var(--surface-subtle)]/40 transition-colors",
        error ? "border-[var(--crimson)]" : "border-[var(--border)]"
      )}
    >
      <div className="px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2 min-w-0">
          <KeyRound className="w-3.5 h-3.5 text-[var(--text-sec)] shrink-0" strokeWidth={1.75} aria-hidden="true" />
          <span className="text-xs font-semibold text-[var(--text)]">{heading}</span>
          {apiKey.trim() && (
            <Badge tone="brand" className="text-[10.5px]">
              API Key
            </Badge>
          )}
          {nonEmptyHeaderCount > 0 && (
            <Badge tone="brand" className="text-[10.5px] tabular-mono">
              {nonEmptyHeaderCount} 个 Header
            </Badge>
          )}
          <span className="text-[11px] text-[var(--text-muted)] hidden sm:inline">{hint}</span>
        </div>

        <div className="flex items-center gap-1.5">
          <Button
            type="button"
            variant="secondary"
            size="sm"
            onClick={() => addHeaderRow("")}
            className="min-h-[28px] px-2.5 text-xs"
          >
            <Plus className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
            <span>添加 Header</span>
          </Button>
          <Button
            type="button"
            variant="ghost"
            size="sm"
            aria-expanded={open}
            onClick={() => setOpen((prev) => !prev)}
            className="min-h-[28px] px-2 text-xs text-[var(--text-sec)]"
          >
            <span>{open ? "收起" : "配置 API Key / Header"}</span>
            {open ? (
              <ChevronUp className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
            ) : (
              <ChevronDown className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
            )}
          </Button>
        </div>
      </div>

      {open && (
        <div className="px-3.5 pb-3.5 pt-2 border-t border-[var(--border)] flex flex-col gap-3">
          <div className="flex flex-col gap-1.5">
            <Label htmlFor={apiKeyInputId} className="text-xs">
              API Key (自动生成 Authorization: Bearer &lt;API Key&gt;)
            </Label>
            <div className="flex items-center gap-1.5">
              <Input
                id={apiKeyInputId}
                type={showApiKey ? "text" : "password"}
                autoComplete="off"
                value={apiKey}
                onChange={(e) => onApiKeyChange(e.target.value)}
                placeholder="可选，例如 sk-...；如同时配置自定义 Authorization Header 则以自定义为准"
                className="tabular-mono flex-1 min-h-[34px] text-xs"
              />
              <Button
                type="button"
                variant="secondary"
                size="icon"
                aria-label={showApiKey ? "隐藏 API Key" : "显示 API Key"}
                title={showApiKey ? "隐藏" : "显示"}
                onClick={() => setShowApiKey((v) => !v)}
                className="h-[34px] w-[34px] shrink-0"
              >
                {showApiKey ? (
                  <EyeOff className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                ) : (
                  <Eye className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                )}
              </Button>
            </div>
          </div>

          <div className="flex flex-col gap-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-medium text-[var(--text-sec)]">自定义 HTTP Headers</span>
              {headers.length === 0 && (
                <div className="flex flex-wrap items-center gap-1.5">
                  <Button
                    type="button"
                    variant="ghost"
                    size="sm"
                    onClick={() => addHeaderRow("X-API-Key")}
                    className="min-h-[24px] px-2 text-[11px] text-[var(--brand)]"
                  >
                    + X-API-Key
                  </Button>
                  <Button
                    type="button"
                    variant="ghost"
                    size="sm"
                    onClick={() => addHeaderRow("Authorization")}
                    className="min-h-[24px] px-2 text-[11px] text-[var(--brand)]"
                  >
                    + Authorization
                  </Button>
                </div>
              )}
            </div>

            {headers.map((row, idx) => {
              const sensitive = isSensitiveHeaderName(row.key);
              const revealed = Boolean(revealedRows[row.id]);
              return (
                <div
                  key={row.id}
                  className="grid grid-cols-1 sm:grid-cols-[minmax(150px,0.85fr)_minmax(180px,1.4fr)_auto] gap-2 items-center"
                >
                  <Input
                    aria-label={`自定义 Header 名称 #${idx + 1}`}
                    placeholder="Header 名称，如 X-API-Key"
                    value={row.key}
                    onChange={(e) => updateRow(row.id, { key: e.target.value })}
                    autoCorrect="off"
                    autoCapitalize="none"
                    spellCheck={false}
                    className="tabular-mono min-h-[34px] text-xs"
                  />
                  <div className="flex items-center gap-1.5">
                    <Input
                      aria-label={`自定义 Header 值 #${idx + 1}`}
                      type={sensitive && !revealed ? "password" : "text"}
                      autoComplete="off"
                      placeholder={
                        row.key.trim().toLowerCase() === "authorization"
                          ? "Bearer sk-..."
                          : "Header 值"
                      }
                      value={row.value}
                      onChange={(e) => updateRow(row.id, { value: e.target.value })}
                      autoCorrect="off"
                      autoCapitalize="none"
                      spellCheck={false}
                      className="tabular-mono flex-1 min-h-[34px] text-xs"
                    />
                    {sensitive && (
                      <Button
                        type="button"
                        variant="secondary"
                        size="icon"
                        aria-label={revealed ? "隐藏 Header 值" : "显示 Header 值"}
                        onClick={() =>
                          setRevealedRows((prev) => ({ ...prev, [row.id]: !prev[row.id] }))
                        }
                        className="h-[34px] w-[34px] shrink-0"
                      >
                        {revealed ? (
                          <EyeOff className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                        ) : (
                          <Eye className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                        )}
                      </Button>
                    )}
                  </div>
                  <Button
                    type="button"
                    variant="ghost"
                    size="icon"
                    aria-label={`删除 Header #${idx + 1}`}
                    onClick={() => removeRow(row.id)}
                    className="h-[34px] w-[34px] text-[var(--crimson)]"
                  >
                    <Trash2 className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                  </Button>
                </div>
              );
            })}
          </div>

          {error && (
            <div role="alert" className="text-xs font-medium text-[var(--crimson)]">
              {error}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
