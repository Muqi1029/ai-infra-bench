import * as React from "react";
import { createPortal } from "react-dom";
import { Check, MoreHorizontal, type LucideIcon } from "lucide-react";
import { Button } from "./button";
import { cn } from "../../lib/utils";

export type RowAction = {
  label: string;
  icon?: LucideIcon;
  selected?: boolean;
  danger?: boolean;
  disabled?: boolean;
} & ({ run: () => void; href?: never } | { href: string; run?: never });

interface RowActionsProps {
  label: string;
  actions: Array<RowAction | false>;
  children?: React.ReactNode;
}

/** A native light-dismiss popover, with a portal for browsers without popovers. */
export function RowActions({ label, actions, children }: RowActionsProps) {
  const id = React.useId();
  const native = typeof HTMLElement === "undefined" || "popover" in HTMLElement.prototype;
  const trigger = React.useRef<HTMLButtonElement>(null);
  const panel = React.useRef<HTMLDivElement>(null);
  const [open, setOpen] = React.useState(false);

  function close() {
    panel.current?.hidePopover?.();
    setOpen(false);
    trigger.current?.focus({ preventScroll: true });
  }

  React.useLayoutEffect(() => {
    if (!open) return;
    const position = () => {
      const element = panel.current;
      const anchor = trigger.current;
      if (!element || !anchor) return;
      const { bottom, right, top } = anchor.getBoundingClientRect();
      const width = element.offsetWidth;
      const height = element.offsetHeight;
      const preferredTop = bottom + 6 + height <= window.innerHeight - 8
        ? bottom + 6 : top - height - 6;
      element.style.top = Math.max(8, Math.min(preferredTop, window.innerHeight - height - 8)) + "px";
      element.style.left = Math.max(8, Math.min(right - width, window.innerWidth - width - 8)) + "px";
    };
    const outside = (event: Event) => {
      const node = event.target as Node;
      if (!panel.current?.contains(node) && !trigger.current?.contains(node)) {
        panel.current?.hidePopover?.();
        setOpen(false);
      }
    };
    const escape = (event: KeyboardEvent) => {
      if (event.key === "Escape") close();
    };
    position();
    panel.current?.querySelector<HTMLElement>("button:not(:disabled),a[href]")?.focus({ preventScroll: true });
    window.addEventListener("scroll", position, true);
    window.addEventListener("resize", position);
    document.addEventListener("focusin", outside);
    if (!native) {
      document.addEventListener("pointerdown", outside);
      document.addEventListener("keydown", escape);
    }
    return () => {
      window.removeEventListener("scroll", position, true);
      window.removeEventListener("resize", position);
      document.removeEventListener("focusin", outside);
      document.removeEventListener("pointerdown", outside);
      document.removeEventListener("keydown", escape);
    };
  }, [open, native]);

  const content = (
    <div ref={panel} id={id} popover={native ? "auto" : undefined} className="row-actions"
      onToggle={(event) => setOpen(event.newState === "open")} role="group" aria-label={label}>
      {actions.map((action) => {
        if (!action) return null;
        const { label, icon: Icon, selected, disabled, danger } = action;
        if (action.href !== undefined) {
          return (
            <a key={label} href={action.href} onClick={close}>
              {Icon && <Icon aria-hidden="true" />}{label}
            </a>
          );
        }
        return (
          <button type="button" key={label} disabled={disabled}
            className={cn(danger && "row-danger", selected && "row-selected")}
            onClick={() => { close(); action.run(); }}>
            {Icon && <Icon aria-hidden="true" />}
            {label}
            {selected && <Check aria-hidden="true" className="ml-auto" />}
          </button>
        );
      })}
    </div>
  );
  return (
    <>
      <Button type="button" variant={children ? "secondary" : "ghost"} size={children ? "sm" : "icon"} ref={trigger} title={label} aria-label={label}
        aria-expanded={open} popoverTarget={native ? id : undefined}
        onClick={native ? undefined : () => setOpen(!open)}>
        {children || <MoreHorizontal className="size-[18px]" aria-hidden="true" />}
      </Button>
      {native ? content : open && createPortal(content, document.body)}
    </>
  );
}
