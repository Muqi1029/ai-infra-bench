import * as React from "react";
import { Eye, EyeOff, KeyRound, LogOut, ShieldCheck } from "lucide-react";
import { clearStudioAuthSession, setStudioAuthSession } from "../lib/api";
import { Button } from "./ui/button";
import { Input, Label } from "./ui/input";
import { Badge } from "./ui/badge";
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
  execute: "Execute（发起与导入任务）",
  read: "Read（只读查询与对比）",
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
      setStatusMsg(`已解锁权限：${SCOPE_LABELS[res.auth_scope || ""] || res.auth_scope || "ok"}`);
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
      <SheetContent>
        <SheetHeader>
          <SheetTitle className="inline-flex items-center gap-2">
            <KeyRound className="w-4 h-4 text-[var(--brand)]" strokeWidth={1.75} aria-hidden="true" />
            <span>Studio 访问鉴权</span>
          </SheetTitle>
          <SheetDescription>
            共享 Server 启用令牌鉴权后，在此输入 Read / Execute / Admin Token。令牌保存在 HttpOnly 会话 Cookie 中，自动覆盖 API、SSE 实时流与离线报告下载。
          </SheetDescription>
        </SheetHeader>

        <div className="p-5 flex flex-col gap-4">
          <div className="rounded-[10px] border border-[var(--border)] bg-[var(--surface-subtle)]/60 p-3.5 flex items-center justify-between gap-2 text-xs">
            <span className="text-[var(--text-sec)] font-medium">当前权限状态</span>
            {!authEnabled ? (
              <Badge tone="neutral">免鉴权模式</Badge>
            ) : authScope ? (
              <Badge tone="success">
                <ShieldCheck className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                <span>{SCOPE_LABELS[authScope] || authScope}</span>
              </Badge>
            ) : (
              <Badge tone="warning">未解锁</Badge>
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
                  className="tabular-mono flex-1"
                  required
                />
                <Button
                  type="button"
                  variant="secondary"
                  size="icon"
                  aria-pressed={showToken}
                  aria-label={showToken ? "隐藏令牌" : "显示令牌"}
                  onClick={() => setShowToken((v) => !v)}
                >
                  {showToken ? (
                    <EyeOff className="w-4 h-4" strokeWidth={1.75} aria-hidden="true" />
                  ) : (
                    <Eye className="w-4 h-4" strokeWidth={1.75} aria-hidden="true" />
                  )}
                </Button>
              </div>
              <span id="studio-auth-help" className="text-[11px] text-[var(--text-muted)]">
                CLI 端可通过环境变量 <code className="tabular-mono">AIB_STUDIO_TOKEN</code> 或{" "}
                <code className="tabular-mono">--studio-token</code> 透传。
              </span>
              {error && (
                <span id="studio-auth-error" role="alert" className="text-xs text-[var(--crimson)]">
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

          <div role="status" aria-live="polite" className="text-xs text-[var(--emerald)] min-h-[1rem]">
            {statusMsg || ""}
          </div>
        </div>
      </SheetContent>
    </Sheet>
  );
}
