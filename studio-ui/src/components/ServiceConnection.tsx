import * as React from "react";
import { ChevronDown, Plus, Terminal, XCircle } from "lucide-react";
import { parseCustomHeaders, type CustomHeaderRow } from "../lib/launchForm";
import { BackendAuthHeadersEditor } from "./BackendAuthHeadersEditor";
import { Button } from "./ui/button";
import { Input, Label } from "./ui/input";
import { Card } from "./ui/card";

export type RegisterService = (
  url: string,
  labels: string[],
  revision?: string,
  apiKey?: string,
  headers?: Record<string, string>
) => Promise<void>;

interface ConnectionProps {
  onRegister: RegisterService;
  onOpenCli: () => void;
  onConnected: (url: string) => void;
}

// A diagram of three metrics paths converging on a single Studio instance.
function ConnectionDiagram() {
  return (
    <svg viewBox="0 0 320 208" fill="none" aria-hidden="true" className="connection-diagram">
      <g stroke="currentColor" strokeWidth="1.4">
        <path d="M91 40h31q10 0 10 10v18q0 12 12 12h59M91 104h112M91 168h31q10 0 10-10v-18q0-12 12-12h59" opacity=".46" />
        <g stroke="var(--chart-line)" fill="var(--surface)" strokeWidth="2">
          <circle cx="132" cy="60" r="3.2" />
          <circle cx="162" cy="104" r="3.2" />
          <circle cx="132" cy="148" r="3.2" />
        </g>
        {[19, 83, 147].map((y) => (
          <g key={y} transform={`translate(16 ${y})`}>
            <rect width="78" height="42" rx="8" fill="var(--well)" strokeOpacity=".55" />
            <path d="M0 21h78" strokeOpacity=".4" />
            <path d="M12 10.5h19m-19 21h19" strokeLinecap="round" strokeWidth="3" strokeOpacity=".65" />
            <circle cx="65" cy="10.5" r="2.5" stroke="none" fill="var(--chart-alt)" />
            <circle cx="65" cy="31.5" r="2.5" stroke="none" fill="var(--chart-line)" />
          </g>
        ))}
        <rect x="198" y="54" width="100" height="100" rx="22" fill="var(--brand-soft)" strokeOpacity=".35" />
        <rect x="208" y="64" width="80" height="80" rx="15" fill="var(--surface)" stroke="var(--chart-line)" />
        <path d="M208 104h21l8-13 11 27 9-19 5 5h26" stroke="var(--chart-line)" strokeWidth="3" strokeLinejoin="round" />
      </g>
    </svg>
  );
}

export function ServiceConnection({ onRegister, onOpenCli, onConnected, first = false }: ConnectionProps & { first?: boolean }) {
  const [url, setUrl] = React.useState("");
  const [revision, setRevision] = React.useState("");
  const [labels, setLabels] = React.useState("");
  const [apiKey, setApiKey] = React.useState("");
  const [headers, setHeaders] = React.useState<CustomHeaderRow[]>([]);
  const [headerError, setHeaderError] = React.useState<string>();
  const [error, setError] = React.useState("");
  const [options, setOptions] = React.useState(false);
  const [busy, setBusy] = React.useState(false);
  const input = React.useRef<HTMLInputElement>(null);

  const submit = async (event: React.FormEvent) => {
    event.preventDefault();
    if (busy) return;
    const trimmed = url.trim();
    let valid = false;
    try {
      const parsed = new URL(trimmed);
      valid = ["http:", "https:"].includes(parsed.protocol) && !parsed.username && !parsed.password;
    } catch { /* Use a single, actionable address error below. */ }
    if (!valid) {
      setError("请输入完整的 HTTP 或 HTTPS 地址。请在鉴权设置中填写凭据。");
      input.current?.focus();
      return;
    }
    const parsedHeaders = parseCustomHeaders(headers);
    if (!parsedHeaders.ok) {
      setHeaderError(parsedHeaders.error);
      return;
    }
    setError("");
    setBusy(true);
    try {
      await onRegister(
        trimmed, labels.split(",").map((label) => label.trim()).filter(Boolean),
        revision.trim() || undefined, apiKey.trim() || undefined,
        Object.keys(parsedHeaders.headers).length ? parsedHeaders.headers : undefined
      );
      setUrl("");
      setRevision("");
      setLabels("");
      setApiKey("");
      setHeaders([]);
      onConnected(trimmed);
    } catch (err) {
      setError(err instanceof Error ? err.message : "接入失败，请检查地址后重试。");
    } finally {
      setBusy(false);
    }
  };

  const content = (
    <div className="min-w-0">
      {first && (
        <div className="mb-6">
          <h2 className="text-xl font-semibold tracking-tight">接入推理服务</h2>
          <p className="mt-2 text-sm text-[var(--text-muted)]">
            填写服务地址，查看实时负载并发起测试。
          </p>
        </div>
      )}
      <form onSubmit={submit} noValidate aria-label="手动注册推理后端" className="flex flex-col gap-3">
        <div>
          <Label htmlFor="reg-url-input" className="mb-2 block">服务地址</Label>
          <div className="flex flex-wrap gap-2">
            <Input ref={input} id="reg-url-input" name="url" type="url" required
              placeholder="http://10.0.0.1:30000"
              value={url} onChange={(event) => { setUrl(event.target.value); setError(""); }}
              autoCorrect="off" autoCapitalize="none" spellCheck={false}
              aria-invalid={!!error} aria-describedby={error ? "reg-error" : undefined}
              className="tabular-mono flex-1 basis-52" />
            <Button type="submit" variant="primary" loading={busy} className="max-sm:grow">
              {!busy && <Plus className="size-4" aria-hidden="true" />}
              {busy ? "正在接入" : "接入服务"}
            </Button>
          </div>
          {error && (
            <p role="alert" id="reg-error" className="mt-2 flex items-start gap-1.5 text-[13px] text-[var(--crimson)]">
              <XCircle className="size-4 mt-0.5" aria-hidden="true" />{error}
            </p>
          )}
        </div>
        <div className="flex flex-wrap gap-x-5 gap-y-1.5 items-start">
          <button type="button" className="disclosure" aria-expanded={options}
            aria-controls="registration-labels" onClick={() => setOptions(!options)}>
            版本与标签{!options && (labels || revision) ? "（已填写）" : ""}
            <ChevronDown aria-hidden="true" />
          </button>
          <div id="registration-labels" hidden={!options} className="w-full">
            <div className="grid gap-3 sm:grid-cols-2 py-2">
              <div className="flex flex-col gap-1.5">
                <Label htmlFor="reg-rev-input">版本标识</Label>
                <Input id="reg-rev-input" name="revision" placeholder="fp8-tp4" value={revision}
                  onChange={(e) => setRevision(e.target.value)} className="tabular-mono" />
              </div>
              <div className="flex flex-col gap-1.5">
                <Label htmlFor="reg-labels-input">标签（用逗号分隔）</Label>
                <Input id="reg-labels-input" name="labels" placeholder="cluster=bj,model=qwen3" value={labels}
                  onChange={(e) => setLabels(e.target.value)} className="tabular-mono" />
              </div>
            </div>
          </div>
          <BackendAuthHeadersEditor
            apiKey={apiKey} onApiKeyChange={setApiKey}
            headers={headers} onHeadersChange={(rows) => { setHeaders(rows); setHeaderError(undefined); }}
            error={headerError} apiKeyInputId="reg-api-key"
            hint="仅用于首次探测服务信息，凭据不会保存。"
          />
        </div>
      </form>
      <div className="mt-5 flex flex-wrap items-center gap-x-2 gap-y-1 border-t border-[var(--border)] pt-4 text-[13px]">
        <span className="text-[var(--text-muted)]">从 GPU 节点启动服务？</span>
        <Button variant="ghost" size="sm" onClick={onOpenCli} className="px-1.5 text-[var(--brand)]">
          <Terminal className="size-4" aria-hidden="true" />查看自动注册命令
        </Button>
      </div>
    </div>
  );
  if (!first) return content;
  return (
    <Card className="connection-start">
      {content}
      <ConnectionDiagram />
    </Card>
  );
}
