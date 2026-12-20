import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

export class ApiError extends Error {
  status: number;
  code: string;
  field?: string;
  payload?: Record<string, any>;

  constructor(
    message: string,
    status: number,
    code = "request_failed",
    field?: string,
    payload?: Record<string, any>
  ) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.field = field;
    this.payload = payload;
  }
}

export async function api<T = any>(path: string, opts: RequestInit = {}): Promise<T> {
  const res = await fetch(path, {
    credentials: "same-origin",
    ...opts,
    headers: {
      "Content-Type": "application/json",
      ...(opts.headers || {}),
    },
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    if (res.status === 401 && typeof window !== "undefined") {
      window.dispatchEvent(new CustomEvent("aib:unauthorized", { detail: { path, data } }));
    }
    throw new ApiError(
      data.error || `HTTP ${res.status}`,
      res.status,
      data.code || `http_${res.status}`,
      data.field,
      data
    );
  }
  return data as T;
}

function legacyCopyText(text: string): boolean {
  const previousFocus = document.activeElement as HTMLElement | null;
  const field = Object.assign(document.createElement("textarea"), { value: text });
  field.setAttribute("readonly", "");
  field.style.cssText = "position:fixed;inset-block-start:0;opacity:0";
  document.body.append(field);
  field.select();
  try {
    return document.execCommand("copy");
  } catch {
    return false;
  } finally {
    field.remove();
    previousFocus?.focus?.({ preventScroll: true });
  }
}

export async function copyTextWithFallback(text: string): Promise<boolean> {
  if (!text) return false;
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    // Fallback for non-HTTPS internal cluster / SSH tunnel origins
  }
  return legacyCopyText(text);
}

export function fmtNum(val: unknown, digits = 2): string {
  if (typeof val === "number" && Number.isFinite(val)) {
    return val.toLocaleString("en-US", {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    });
  }
  return "—";
}

export function fmtPct(ratio: unknown, digits = 2): string {
  if (typeof ratio === "number" && Number.isFinite(ratio)) {
    return `${(ratio * 100).toFixed(digits)}%`;
  }
  return "—";
}

export function shortId(id: string | null | undefined, maxLen = 14): string {
  if (!id) return "—";
  if (id.length <= maxLen) return id;
  return `${id.slice(0, 6)}…${id.slice(-6)}`;
}

export function fmtTimestamp(unixSec: number | null | undefined): string {
  if (typeof unixSec !== "number" || !Number.isFinite(unixSec) || unixSec <= 0) {
    return "—";
  }
  try {
    const d = new Date(unixSec * 1000);
    const mm = String(d.getMonth() + 1).padStart(2, "0");
    const dd = String(d.getDate()).padStart(2, "0");
    const hh = String(d.getHours()).padStart(2, "0");
    const mi = String(d.getMinutes()).padStart(2, "0");
    const ss = String(d.getSeconds()).padStart(2, "0");
    return `${mm}-${dd} ${hh}:${mi}:${ss}`;
  } catch {
    return "—";
  }
}

export function fmtAgeSeconds(ageSec: number | null | undefined): string {
  if (typeof ageSec !== "number" || !Number.isFinite(ageSec)) return "无采样";
  if (ageSec < 2) return "刚刚";
  if (ageSec < 60) return `${Math.round(ageSec)}s 前`;
  if (ageSec < 3600) return `${Math.floor(ageSec / 60)}m 前`;
  return `${Math.floor(ageSec / 3600)}h 前`;
}

export function formatDirectionLabel(
  direction: string | undefined,
  higherIsBetter = true
): string {
  if (direction === "improved") return "改善";
  if (direction === "regressed") return higherIsBetter ? "下降" : "变慢";
  if (direction === "unchanged") return "不变";
  return "未判定";
}
