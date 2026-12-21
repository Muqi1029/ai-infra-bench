import * as React from "react";
import * as LabelPrimitive from "@radix-ui/react-label";
import { cn } from "../../lib/utils";

export const Input = React.forwardRef<HTMLInputElement, React.InputHTMLAttributes<HTMLInputElement>>(
  ({ className, type = "text", ...props }, ref) => (
    <input
      ref={ref}
      type={type}
      className={cn(
        "ui-field w-full min-w-0 min-h-[40px] px-3.5 py-1.5 rounded-[10px] text-[13.5px] bg-[var(--surface)] text-[var(--ink)] border border-[var(--border-strong)] shadow-[var(--shadow-xs)] placeholder:text-[var(--ink-muted)]/75 hover:border-[var(--control-border-hover)] transition-all duration-150 disabled:opacity-55 disabled:cursor-not-allowed disabled:bg-[var(--surface-subtle)]",
        className
      )}
      {...props}
    />
  )
);
Input.displayName = "Input";

export const Label = React.forwardRef<
  React.ComponentRef<typeof LabelPrimitive.Root>,
  React.ComponentPropsWithoutRef<typeof LabelPrimitive.Root>
>(({ className, ...props }, ref) => (
  <LabelPrimitive.Root
    ref={ref}
    className={cn("text-xs font-medium text-[var(--ink-secondary)] leading-snug select-none", className)}
    {...props}
  />
));
Label.displayName = "Label";
