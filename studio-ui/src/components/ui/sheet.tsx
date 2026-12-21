import * as React from "react";
import * as DialogPrimitive from "@radix-ui/react-dialog";
import { X } from "lucide-react";
import { cn } from "../../lib/utils";
import { Button } from "./button";

export const Sheet = DialogPrimitive.Root;
export const SheetTrigger = DialogPrimitive.Trigger;
export const SheetClose = DialogPrimitive.Close;

interface SheetContentProps
  extends React.ComponentPropsWithoutRef<typeof DialogPrimitive.Content> {
  side?: "right";
}

export const SheetContent = React.forwardRef<
  React.ComponentRef<typeof DialogPrimitive.Content>,
  SheetContentProps
>(({ side: _side = "right", className, children, onOpenAutoFocus, onCloseAutoFocus, ...props }, ref) => {
  // Most sheets are opened programmatically (service rows, history and deep links).
  // Radix has no Dialog.Trigger to return to in that case.
  const returnFocus = React.useRef<HTMLElement | null>(null);
  return (
    <DialogPrimitive.Portal>
      <DialogPrimitive.Overlay className="sheet-overlay fixed inset-0 z-40 bg-[#091528]/40 overscroll-contain" />
      <DialogPrimitive.Content
        ref={ref}
        onOpenAutoFocus={(event) => {
          const opener = document.activeElement;
          returnFocus.current = opener instanceof HTMLElement ? opener : null;
          onOpenAutoFocus?.(event);
        }}
        onCloseAutoFocus={(event) => {
          onCloseAutoFocus?.(event);
          const opener = returnFocus.current;
          if (!event.defaultPrevented && opener?.isConnected && opener !== document.body) {
            event.preventDefault();
            opener.focus({ preventScroll: true });
          }
        }}
        className={cn(
          "sheet-right fixed inset-y-0 right-0 z-50 flex w-full max-w-xl flex-col border-l border-[var(--border)] bg-[var(--surface)] text-[var(--text)] shadow-[var(--overlay-shadow)] overscroll-contain focus:outline-none",
          className
        )}
        {...props}
      >
        {children}
        <DialogPrimitive.Close className="absolute right-3 top-3 inline-flex h-10 w-10 items-center justify-center rounded-[7px] border border-transparent text-[var(--text-muted)] transition-colors hover:bg-[var(--surface-subtle)] hover:text-[var(--text)] cursor-pointer">
          <X className="h-4 w-4" strokeWidth={1.75} aria-hidden="true" />
          <span className="sr-only">关闭抽屉</span>
        </DialogPrimitive.Close>
      </DialogPrimitive.Content>
    </DialogPrimitive.Portal>
  );
});
SheetContent.displayName = "SheetContent";

export function SheetHeader({ className, ...props }: React.HTMLAttributes<HTMLDivElement>) {
  return <div className={cn("px-5 py-5 border-b border-[var(--border)] pr-14", className)} {...props} />;
}

export const SheetTitle = React.forwardRef<
  React.ComponentRef<typeof DialogPrimitive.Title>,
  React.ComponentPropsWithoutRef<typeof DialogPrimitive.Title>
>(({ className, ...props }, ref) => (
  <DialogPrimitive.Title ref={ref} className={cn("text-lg font-semibold text-[var(--text)] m-0", className)} {...props} />
));
SheetTitle.displayName = DialogPrimitive.Title.displayName;

export const SheetDescription = React.forwardRef<
  React.ComponentRef<typeof DialogPrimitive.Description>,
  React.ComponentPropsWithoutRef<typeof DialogPrimitive.Description>
>(({ className, ...props }, ref) => (
  <DialogPrimitive.Description
    ref={ref}
    className={cn("text-[13px] text-[var(--text-muted)] mt-1 mb-0 [overflow-wrap:anywhere]", className)}
    {...props}
  />
));
SheetDescription.displayName = DialogPrimitive.Description.displayName;

export interface ConfirmDialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  title: string;
  description: string;
  confirmLabel?: string;
  onConfirm: () => void | Promise<void>;
}

export function ConfirmDialog({
  open,
  onOpenChange,
  title,
  description,
  confirmLabel = "确认删除",
  onConfirm,
}: ConfirmDialogProps) {
  const [busy, setBusy] = React.useState(false);
  const [error, setError] = React.useState("");
  const returnFocus = React.useRef<HTMLElement | null>(null);
  React.useEffect(() => { if (open) setError(""); }, [open]);

  const handleConfirm = async () => {
    setError("");
    setBusy(true);
    try {
      await onConfirm();
      onOpenChange(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : "操作失败，请重试。");
    } finally {
      setBusy(false);
    }
  };

  return (
    <DialogPrimitive.Root open={open} onOpenChange={(next) => { if (!busy) onOpenChange(next); }}>
      <DialogPrimitive.Portal>
        <DialogPrimitive.Overlay className="dialog-overlay fixed inset-0 z-50 bg-[#091528]/50 overscroll-contain" />
        <DialogPrimitive.Content
          onOpenAutoFocus={() => {
            returnFocus.current = document.activeElement instanceof HTMLElement ? document.activeElement : null;
          }}
          onCloseAutoFocus={(event) => {
            if (returnFocus.current?.isConnected) {
              event.preventDefault();
              returnFocus.current.focus({ preventScroll: true });
            }
          }}
          className="dialog-content fixed left-1/2 top-1/2 z-[60] max-h-[90dvh] overflow-auto w-[calc(100%-2rem)] max-w-md -translate-x-1/2 -translate-y-1/2 rounded-[12px] border border-[var(--border)] bg-[var(--surface)] p-5 text-[var(--text)] shadow-[var(--overlay-shadow)] overscroll-contain">
          <DialogPrimitive.Title className="text-base font-bold m-0 [overflow-wrap:anywhere]">{title}</DialogPrimitive.Title>
          <DialogPrimitive.Description className="text-[13px] text-[var(--text-muted)] mt-2 mb-5 [overflow-wrap:anywhere]">
            {description}
          </DialogPrimitive.Description>
          {error && <p role="alert" className="mb-4 text-[13px] text-[var(--crimson)]">{error}</p>}
          <div className="flex justify-end gap-2">
            <DialogPrimitive.Close asChild>
              <Button variant="secondary" disabled={busy}>
                取消
              </Button>
            </DialogPrimitive.Close>
            <Button variant="danger-solid" loading={busy} onClick={handleConfirm}>
              {confirmLabel}
            </Button>
          </div>
        </DialogPrimitive.Content>
      </DialogPrimitive.Portal>
    </DialogPrimitive.Root>
  );
}
