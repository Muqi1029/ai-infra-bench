import * as React from "react";
import { CheckCircle2, FileUp, GitCompareArrows, Upload } from "lucide-react";
import { ingestSuitePayload } from "../lib/api";
import { Button } from "./ui/button";
import { Input, Label } from "./ui/input";
import { Switch } from "./ui/switch";
import { Badge } from "./ui/badge";
import {
  Sheet,
  SheetContent,
  SheetDescription,
  SheetHeader,
  SheetTitle,
} from "./ui/sheet";

interface ImportResultsSheetProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  onImported: (result: { sessionId: string; jobId?: string }) => Promise<void>;
  onJumpToCompare: (sessionId: string, jobId?: string) => void;
}

interface ParsedSummary {
  files: string[];
  records: Array<Record<string, unknown>>;
  perfCount: number;
  evalCount: number;
  detectedModel: string;
  detectedRevision: string;
  detectedLabel: string;
}

function parseResultFiles(fileTexts: Array<{ name: string; content: string }>): ParsedSummary {
  const records: Array<Record<string, unknown>> = [];
  for (const f of fileTexts) {
    const trimmed = f.content.trim();
    if (!trimmed) continue;
    if (trimmed.startsWith("[")) {
      const arr = JSON.parse(trimmed);
      if (Array.isArray(arr)) {
        for (const item of arr) {
          if (item && typeof item === "object" && !Array.isArray(item)) {
            records.push(item as Record<string, unknown>);
          }
        }
      }
      continue;
    }
    for (const rawLine of trimmed.split(/\r?\n/)) {
      const line = rawLine.trim();
      if (!line) continue;
      const obj = JSON.parse(line);
      if (obj && typeof obj === "object" && !Array.isArray(obj)) {
        records.push(obj as Record<string, unknown>);
      }
    }
  }

  let perfCount = 0;
  let evalCount = 0;
  let detectedModel = "";
  let detectedRevision = "";
  let detectedLabel = "";

  for (const r of records) {
    const kind = String(r.kind || "");
    if (kind === "performance") perfCount++;
    else if (kind) evalCount++;
    if (!detectedModel && typeof r.model === "string" && r.model.trim()) {
      detectedModel = r.model.trim();
    }
    if (
      !detectedRevision &&
      typeof r.service_version === "string" &&
      r.service_version.trim() &&
      r.service_version.trim() !== "unknown"
    ) {
      detectedRevision = r.service_version.trim();
    }
    if (!detectedLabel && typeof r.label === "string" && r.label.trim()) {
      detectedLabel = r.label.trim();
    }
  }

  return {
    files: fileTexts.map((f) => f.name),
    records,
    perfCount,
    evalCount,
    detectedModel,
    detectedRevision,
    detectedLabel,
  };
}

export function ImportResultsSheet({
  open,
  onOpenChange,
  onImported,
  onJumpToCompare,
}: ImportResultsSheetProps) {
  const fileInputId = React.useId();
  const [parsed, setParsed] = React.useState<ParsedSummary | null>(null);
  const [rawText, setRawText] = React.useState("");
  const [parseError, setParseError] = React.useState<string | null>(null);
  const [sessionName, setSessionName] = React.useState("");
  const [model, setModel] = React.useState("");
  const [revision, setRevision] = React.useState("");
  const [notes, setNotes] = React.useState("");
  const [forceNew, setForceNew] = React.useState(true);
  const [busy, setBusy] = React.useState(false);
  const [submitError, setSubmitError] = React.useState<string | null>(null);
  const [importedRes, setImportedRes] = React.useState<{
    sessionId: string;
    jobId?: string;
  } | null>(null);

  const applySummary = (summary: ParsedSummary) => {
    setParsed(summary);
    if (!model && summary.detectedModel) setModel(summary.detectedModel);
    if (!revision && (summary.detectedRevision || summary.detectedLabel)) {
      setRevision(summary.detectedRevision || summary.detectedLabel);
    }
    if (!sessionName && summary.detectedLabel) setSessionName(summary.detectedLabel);
  };

  const handleFilesSelected = async (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) return;
    setParseError(null);
    setSubmitError(null);
    setImportedRes(null);
    try {
      const reads = await Promise.all(
        Array.from(fileList).map(
          (file) =>
            new Promise<{ name: string; content: string }>((resolve, reject) => {
              const reader = new FileReader();
              reader.onload = () =>
                resolve({ name: file.name, content: String(reader.result || "") });
              reader.onerror = () => reject(new Error(`读取文件失败: ${file.name}`));
              reader.readAsText(file, "utf-8");
            })
        )
      );
      const summary = parseResultFiles(reads);
      if (summary.records.length === 0) {
        setParseError("未在所选文件中解析到有效的 schema v1 JSONL 结果记录");
        setParsed(null);
        return;
      }
      setRawText(reads.map((r) => r.content).join("\n"));
      applySummary(summary);
    } catch (err: any) {
      setParseError(err?.message || "JSONL 文件解析失败");
      setParsed(null);
    }
  };

  const handleTextChange = (next: string) => {
    setRawText(next);
    setSubmitError(null);
    setImportedRes(null);
    if (!next.trim()) {
      setParsed(null);
      setParseError(null);
      return;
    }
    try {
      const summary = parseResultFiles([{ name: "pasted.jsonl", content: next }]);
      if (summary.records.length === 0) {
        setParsed(null);
        setParseError("未解析到有效的 JSONL 对象");
        return;
      }
      setParseError(null);
      applySummary(summary);
    } catch (err: any) {
      setParsed(null);
      setParseError(err?.message || "JSONL 格式有误");
    }
  };

  const handleImportSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!parsed || parsed.records.length === 0) {
      setSubmitError("请先选择或粘贴由 aib run / aib bench / aib eval-dataset 产出的 JSONL 内容");
      return;
    }
    setBusy(true);
    setSubmitError(null);
    try {
      const label =
        sessionName.trim() || parsed.detectedLabel || revision.trim() || "offline-import";
      const res = await ingestSuitePayload({
        base_url: `offline://${label}`,
        session_name: label,
        job_name: `离线导入 · ${label}`,
        model: model.trim() || undefined,
        revision: revision.trim() || undefined,
        notes: notes.trim() || undefined,
        force_new_session: forceNew,
        records: parsed.records,
      });
      const result = { sessionId: res.session_id, jobId: res.job_id };
      setImportedRes(result);
      await onImported(result);
    } catch (err: any) {
      setSubmitError(err?.message || "导入失败");
    } finally {
      setBusy(false);
    }
  };

  const origin = typeof window !== "undefined" ? window.location.origin : "http://127.0.0.1:9091";

  return (
    <Sheet open={open} onOpenChange={onOpenChange}>
      <SheetContent className="max-w-xl">
        <SheetHeader>
          <SheetTitle className="inline-flex items-center gap-2">
            <Upload className="w-4 h-4 text-[var(--accent)]" strokeWidth={1.75} aria-hidden="true" />
            <span>导入离线 E2E 结果 (JSONL)</span>
          </SheetTitle>
          <SheetDescription>
            上传或粘贴 <code className="font-mono">aib run</code> /{" "}
            <code className="font-mono">aib bench</code> /{" "}
            <code className="font-mono">aib eval-dataset</code> 产出的 JSONL 结果文件，直接入库参与版本对比和趋势追踪。
          </SheetDescription>
        </SheetHeader>

        <form onSubmit={handleImportSubmit} className="px-7 py-6 flex flex-col gap-4 overflow-y-auto flex-1">
          <div className="flex flex-col gap-2">
            <input
              id={fileInputId}
              type="file"
              accept=".jsonl,.json,.txt"
              multiple
              className="sr-only"
              onChange={(e) => void handleFilesSelected(e.target.files)}
            />
            <label
              htmlFor={fileInputId}
              className="flex flex-col items-center justify-center gap-1.5 rounded-xl border border-dashed border-[var(--border-strong)] bg-[var(--surface-subtle)]/50 px-4 py-5 text-center cursor-pointer hover:border-[var(--accent)] transition-colors"
            >
              <FileUp className="w-5 h-5 text-[var(--accent)]" strokeWidth={1.75} aria-hidden="true" />
              <span className="text-xs font-semibold text-[var(--ink)]">
                点击选择 JSONL 文件（支持同时多选 performance.jsonl + correctness.jsonl）
              </span>
              <span className="text-[11px] text-[var(--ink-muted)]">
                CLI 直传：<code className="font-mono">aib run suite.yaml --report-to {origin}</code>
              </span>
            </label>

            <div className="flex flex-col gap-1.5 mt-1">
              <Label htmlFor="jsonl-paste-textarea">或直接粘贴 JSONL 内容</Label>
              <textarea
                id="jsonl-paste-textarea"
                rows={4}
                value={rawText}
                onChange={(e) => handleTextChange(e.target.value)}
                placeholder='{"kind":"performance","model":"Qwen3-32B","service_version":"v1.5"}'
                className="w-full rounded-[10px] border border-[var(--border-strong)] bg-[var(--surface)] p-3 font-mono text-xs text-[var(--ink)] shadow-[var(--shadow-xs)] focus:border-[var(--accent)] focus:outline-none"
              />
            </div>

            {parseError && (
              <span role="alert" className="text-xs text-[var(--danger)]">
                {parseError}
              </span>
            )}

            {parsed && (
              <div className="rounded-xl border border-[var(--border)] bg-[var(--surface-subtle)]/60 px-3.5 py-2.5 text-xs flex flex-wrap items-center gap-1.5">
                <Badge tone="brand">{parsed.perfCount} 条性能记录</Badge>
                <Badge tone="success">{parsed.evalCount} 条正确性记录</Badge>
                <span className="text-[var(--ink-muted)] font-mono">
                  来源：{parsed.files.join(", ")}
                </span>
              </div>
            )}
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <div className="flex flex-col gap-1.5">
              <Label htmlFor="imp-model">模型名称</Label>
              <Input
                id="imp-model"
                name="model"
                placeholder="自动识别或手动填写"
                value={model}
                onChange={(e) => setModel(e.target.value)}
                autoCorrect="off"
                autoCapitalize="none"
                spellCheck={false}
                className="font-mono"
              />
            </div>
            <div className="flex flex-col gap-1.5">
              <Label htmlFor="imp-revision">版本标识 (Revision)</Label>
              <Input
                id="imp-revision"
                name="revision"
                placeholder="例如: sglang-v0.4.6-fp8"
                value={revision}
                onChange={(e) => setRevision(e.target.value)}
                autoCorrect="off"
                autoCapitalize="none"
                spellCheck={false}
                className="font-mono"
              />
            </div>
          </div>

          <div className="flex flex-col gap-1.5">
            <Label htmlFor="imp-session-name">归档会话名称</Label>
            <Input
              id="imp-session-name"
              name="session_name"
              placeholder="留空按标签/版本自动命名"
              value={sessionName}
              onChange={(e) => setSessionName(e.target.value)}
            />
          </div>

          <div className="flex flex-col gap-1.5">
            <Label htmlFor="imp-notes">优化变更备注（可选）</Label>
            <Input
              id="imp-notes"
              name="notes"
              placeholder="例如: 开启 torch.compile + chunked_prefill=4096"
              value={notes}
              onChange={(e) => setNotes(e.target.value)}
            />
          </div>

          <div className="flex items-center gap-2.5">
            <Switch id="imp-force-new" checked={forceNew} onCheckedChange={setForceNew} />
            <Label htmlFor="imp-force-new" className="cursor-pointer font-normal">
              创建独立离线归档会话（推荐，避免混入旧会话）
            </Label>
          </div>

          {submitError && (
            <span role="alert" className="text-xs text-[var(--danger)]">
              {submitError}
            </span>
          )}

          {importedRes && (
            <div
              role="status"
              className="rounded-xl border border-[var(--nominal)]/30 bg-[var(--nominal-soft)] px-3.5 py-2.5 text-xs text-[var(--nominal)] flex flex-wrap items-center justify-between gap-2"
            >
              <span className="inline-flex items-center gap-1.5 font-semibold">
                <CheckCircle2 className="w-4 h-4 shrink-0" strokeWidth={1.75} aria-hidden="true" />
                <span>导入成功（会话 {importedRes.sessionId}）</span>
              </span>
              <Button
                type="button"
                variant="primary"
                size="sm"
                onClick={() => {
                  onOpenChange(false);
                  onJumpToCompare(importedRes.sessionId, importedRes.jobId);
                }}
              >
                <GitCompareArrows className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                <span>前往版本对比</span>
              </Button>
            </div>
          )}

          <div className="flex justify-end gap-2.5 pt-4 mt-auto border-t border-[var(--border)]">
            <Button type="button" variant="secondary" onClick={() => onOpenChange(false)}>
              关闭
            </Button>
            <Button type="submit" variant="primary" loading={busy} disabled={!parsed}>
              确认导入
            </Button>
          </div>
        </form>
      </SheetContent>
    </Sheet>
  );
}
