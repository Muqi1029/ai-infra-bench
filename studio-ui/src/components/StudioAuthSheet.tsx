import * as React from "react";
import { Eye, EyeOff, KeyRound, LogOut, ShieldCheck } from "lucide-react";
import { clearStudioAuthSession, setStudioAuthSession } from "../lib/api";
import { Button } from "./ui/button";
import { Input, Label } from "./ui/input";
import { StatusLabel } from "./ui/primitives";
import {
  Sheet,
  SheetContent,
  SheetDescription,
  SheetHeader,
  SheetTitle,
} from "./ui/sheet";

interface StudioAuthSheetProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  authEnabled: boolean;
  authScope: "read" | "execute" | "admin" | null | undefined;
  onAuthenticated: () => Promise<void>;
}

const SCOPE_LABELS: Record<string, string> = {
  admin: "Admin（完全控制）",
  execute: "Execute（发起与导入）",
  read: "Read（只读查询）",
};

export function StudioAuthSheet({
  open,
  onOpenChange,
  authEnabled,
  authScope,
  onAuthenticated,
}: StudioAuthSheetProps) {
  const [token, setToken] = React.useState("");
  const [showToken, setShowToken] = React.useState(false);
  const [busy, setBusy] = React.useState(false);
  const [error, setError] = React.useState<string | null>(null);
  const [statusMsg, setStatusMsg] = React.useState<string | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const cleaned = token.trim();
    if (!cleaned) {
      setError("请输入 Studio 访问令牌");
      return;
    }
    setBusy(true);
    setError(null);
    setStatusMsg(null);
    try {
      const res = await setStudioAuthSession(cleaned);
      setToken("");
      setStatusMsg(
        `已解锁权限：${SCOPE_LABELS[res.auth_scope || ""] || res.auth_scope || "ok"}`
      );
      await onAuthenticated();
      onOpenChange(false);
    } catch (err: any) {
      setError(err?.message || "令牌验证失败");
    } finally {
      setBusy(false);
    }
  };

  const handleLogout = async () => {
    setBusy(true);
    setError(null);
    setStatusMsg(null);
    try {
      await clearStudioAuthSession();
      setStatusMsg("已清除当前浏览器会话令牌");
      await onAuthenticated();
    } catch (err: any) {
      setError(err?.message || "清除失败");
    } finally {
      setBusy(false);
    }
  };

  return (
    <Sheet open={open} onOpenChange={onOpenChange}>
      <SheetContent className="max-w-md">
        <SheetHeader>
          <SheetTitle className="inline-flex items-center gap-2">
            <KeyRound className="w-4 h-4 text-[var(--accent)]" strokeWidth={1.75} aria-hidden="true" />
            <span>Studio 访问鉴权</span>
          </SheetTitle>
          <SheetDescription>
            共享 Server 启用令牌鉴权后，在此输入 Read / Execute / Admin Token（HttpOnly Cookie 会话生效，自动覆盖 API、SSE 实时流与报告下载）。
          </SheetDescription>
        </SheetHeader>

        <div className="px-7 py-6 flex flex-col gap-5">
          <div className="rounded-xl border border-[var(--border)] bg-[var(--surface-subtle)]/60 px-4 py-3 flex items-center justify-between gap-2 text-xs">
            <span className="text-[var(--ink-secondary)] font-medium">当前权限状态</span>
            {!authEnabled ? (
              <StatusLabel tone="neutral" label="免鉴权模式" />
            ) : authScope ? (
              <span className="inline-flex items-center gap-1.5 font-medium text-[var(--nominal)]">
                <ShieldCheck className="w-3.5 h-3.5" strokeWidth={1.85} aria-hidden="true" />
                <span>{SCOPE_LABELS[authScope] || authScope}</span>
              </span>
            ) : (
              <StatusLabel tone="warning" label="未解锁" />
            )}
          </div>

          <form onSubmit={handleSubmit} method="POST" className="flex flex-col gap-3">
            <div className="flex flex-col gap-1.5">
              <Label htmlFor="studio-auth-token">Studio Token（支持直接粘贴）</Label>
              <div className="flex gap-2">
                <Input
                  id="studio-auth-token"
                  name="token"
                  type={showToken ? "text" : "password"}
                  autoComplete="current-password"
                  autoCorrect="off"
                  autoCapitalize="none"
                  spellCheck={false}
                  placeholder="粘贴 AIB_STUDIO_READ / EXEC / ADMIN_TOKEN"
                  value={token}
                  onChange={(e) => {
                    setToken(e.target.value);
                    if (error) setError(null);
                  }}
                  aria-invalid={error ? "true" : "false"}
                  aria-describedby={error ? "studio-auth-error" : "studio-auth-help"}
                  className="font-mono flex-1"
                  required
                />
                <Button
                  type="button"
                  variant="secondary"
                  size="icon"
                  aria-pressed={showToken}
                  aria-label={showToken ? "隐藏令牌" : "显示令牌"}
                  onClick={() => setShowToken((v) => !v)}
                  className="min-h-10 min-w-10"
                >
                  {showToken ? (
                    <EyeOff className="w-4 h-4" strokeWidth={1.75} aria-hidden="true" />
                  ) : (
                    <Eye className="w-4 h-4" strokeWidth={1.75} aria-hidden="true" />
                  )}
                </Button>
              </div>
              <span id="studio-auth-help" className="text-[11px] text-[var(--ink-muted)]">
                CLI 端可通过环境变量 <code className="font-mono">AIB_STUDIO_TOKEN</code> 或{" "}
                <code className="font-mono">--studio-token</code> 透传。
              </span>
              {error && (
                <span id="studio-auth-error" role="alert" className="text-xs text-[var(--danger)]">
                  {error}
                </span>
              )}
            </div>

            <div className="flex items-center gap-2 pt-1">
              <Button type="submit" variant="primary" loading={busy} className="flex-1">
                验证并解锁
              </Button>
              {authEnabled && authScope && (
                <Button type="button" variant="secondary" disabled={busy} onClick={handleLogout}>
                  <LogOut className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                  <span>清除</span>
                </Button>
              )}
            </div>
          </form>

          <div role="status" aria-live="polite" className="text-xs text-[var(--nominal)] min-h-[1rem]">
            {statusMsg || ""}
          </div>
        </div>
      </SheetContent>
    </Sheet>
  );
}
