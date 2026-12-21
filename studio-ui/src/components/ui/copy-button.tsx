import * as React from "react";
import { Check, Copy, type LucideIcon } from "lucide-react";
import { Button, type ButtonProps } from "./button";
import { Sheet, SheetContent, SheetDescription, SheetHeader, SheetTitle } from "./sheet";

interface CopyButtonProps extends Pick<ButtonProps, "size" | "variant" | "className" | "disabled"> {
  label: string;
  getText: () => string;
  icon?: LucideIcon;
}

/** Plain HTTP deployments may lack clipboard access. Keep the actual text available. */
export function CopyButton({ label, getText, icon: Icon = Copy, size = "sm", ...props }: CopyButtonProps) {
  const [copied, setCopied] = React.useState(false);
  const [manual, setManual] = React.useState<string | null>(null);
  const timer = React.useRef<number | undefined>(undefined);
  const textRef = React.useRef<HTMLTextAreaElement>(null);
  React.useEffect(() => () => window.clearTimeout(timer.current), []);

  // A fallback opened from the job drawer can receive Escape before the
  // parent's dismissal layer has registered the new one.
  React.useLayoutEffect(() => {
    if (manual === null) return;
    const dismiss = (event: KeyboardEvent) => {
      if (event.key !== "Escape" || !textRef.current?.closest('[role="dialog"]')?.contains(event.target as Node)) return;
      event.preventDefault();
      event.stopPropagation();
      setManual(null);
    };
    window.addEventListener("keydown", dismiss, true);
    return () => window.removeEventListener("keydown", dismiss, true);
  }, [manual]);

  const copy = async () => {
    const text = getText();
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      window.clearTimeout(timer.current);
      timer.current = window.setTimeout(() => setCopied(false), 1800);
    } catch {
      setManual(text);
    }
  };

  return (
    <>
      <Button {...props} size={size} onClick={copy}>
        {copied
          ? <Check className="size-3.5 text-[var(--emerald)]" aria-hidden="true" />
          : <Icon className="size-3.5" aria-hidden="true" />}
        <span aria-live="polite">{copied ? "已复制" : label}</span>
      </Button>
      <Sheet open={manual !== null} onOpenChange={(open) => { if (!open) setManual(null); }}>
        <SheetContent onOpenAutoFocus={(event) => {
          event.preventDefault();
          textRef.current?.focus();
          textRef.current?.select();
        }}>
          <SheetHeader>
            <SheetTitle>{label}</SheetTitle>
            <SheetDescription>浏览器无法直接写入剪贴板，请手动复制下方内容。</SheetDescription>
          </SheetHeader>
          <textarea readOnly ref={textRef} aria-label="待复制内容" value={manual || ""}
            className="m-5 flex-1 rounded-lg border border-[var(--control-border)] p-4 tabular-mono text-[13px]" />
        </SheetContent>
      </Sheet>
    </>
  );
}
