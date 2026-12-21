import * as React from "react";
import { AlertTriangle, RotateCcw } from "lucide-react";

interface ErrorBoundaryProps {
  scopeLabel?: string;
  children: React.ReactNode;
}

interface ErrorBoundaryState {
  hasError: boolean;
  errorMessage: string;
}

export class ErrorBoundary extends React.Component<ErrorBoundaryProps, ErrorBoundaryState> {
  constructor(props: ErrorBoundaryProps) {
    super(props);
    this.state = { hasError: false, errorMessage: "" };
  }

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return {
      hasError: true,
      errorMessage: error?.message || "页面渲染出现未预期异常",
    };
  }

  componentDidCatch(error: Error) {
    console.error(`[AIB Studio ErrorBoundary:${this.props.scopeLabel || "root"}]`, error);
  }

  handleReset = () => {
    this.setState({ hasError: false, errorMessage: "" });
  };

  render() {
    if (this.state.hasError) {
      return (
        <div
          role="alert"
          className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] shadow-[var(--shadow-card)] p-8 text-center max-w-lg mx-auto my-12"
        >
          <AlertTriangle
            className="w-7 h-7 text-[var(--danger)] mx-auto mb-3"
            strokeWidth={1.75}
            aria-hidden="true"
          />
          <h2 className="font-display text-base font-semibold text-[var(--ink)]">
            {this.props.scopeLabel ? `${this.props.scopeLabel}渲染异常` : "工作台渲染异常"}
          </h2>
          <p className="mt-2 text-sm text-[var(--ink-muted)]">{this.state.errorMessage}</p>
          <button
            type="button"
            onClick={this.handleReset}
            className="mt-5 inline-flex items-center gap-2 rounded-[10px] bg-[var(--cta)] px-4 py-2 text-sm font-medium text-[var(--cta-fg)] hover:bg-[var(--cta-hover)] transition-colors cursor-pointer"
          >
            <RotateCcw className="w-4 h-4" strokeWidth={1.75} aria-hidden="true" />
            重新加载视图
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}
