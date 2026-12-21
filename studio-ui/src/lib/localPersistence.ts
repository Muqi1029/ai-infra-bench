/**
 * SSR-safe browser localStorage helpers for AIB Studio UI preferences
 * (alert rules, alert acknowledgement/silence state, and fixed Studio domain).
 */

const STORAGE_PREFIX = "aib-studio:v1:";

export const STORAGE_KEYS = {
  alertRules: `${STORAGE_PREFIX}alert_rules`,
  alertStates: `${STORAGE_PREFIX}alert_states`,
  studioDomain: `${STORAGE_PREFIX}studio_domain`,
} as const;

export function loadLocalState<T>(
  key: string,
  fallback: T,
  validate?: (value: unknown) => value is T
): T {
  if (typeof window === "undefined") return fallback;
  try {
    const raw = window.localStorage.getItem(key);
    if (raw === null) return fallback;
    const parsed: unknown = JSON.parse(raw);
    if (validate && !validate(parsed)) return fallback;
    return parsed as T;
  } catch {
    return fallback;
  }
}

export function saveLocalState<T>(key: string, value: T): boolean {
  if (typeof window === "undefined") return false;
  try {
    window.localStorage.setItem(key, JSON.stringify(value));
    return true;
  } catch {
    return false;
  }
}
