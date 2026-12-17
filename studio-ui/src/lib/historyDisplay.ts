import { shortId } from "./utils";

export interface TargetIdentityInput {
  session_name?: string | null;
  name?: string | null;
  model?: string | null;
  revision?: string | null;
  session_id?: string | null;
  target_label?: string | null;
  base_url?: string | null;
}

export interface TargetIdentityDisplay {
  primary: string;
  revisionBadge: string | null;
  metaParts: string[];
  fullTitle: string;
}

export function compactHostPort(url: string | null | undefined): string {
  const raw = (url || "").trim();
  if (!raw) return "";
  try {
    const parsed = new URL(raw);
    if (parsed.host) return parsed.host;
  } catch {
    // Fall through to string normalization for partial/non-standard URLs.
  }
  const stripped = raw.replace(/^[a-zA-Z][a-zA-Z0-9+.-]*:\/\//, "").split("/")[0]?.trim() || "";
  return stripped;
}

function cleanStr(value: string | null | undefined): string {
  return typeof value === "string" ? value.trim() : "";
}

function appendUniqueCaseInsensitive(target: string[], candidate: string, seen: Set<string>): void {
  const trimmed = candidate.trim();
  if (!trimmed) return;
  const key = trimmed.toLowerCase();
  if (seen.has(key)) return;
  seen.add(key);
  target.push(trimmed);
}

export function formatTargetIdentity(
  input: TargetIdentityInput,
  opts?: { includeHost?: boolean }
): TargetIdentityDisplay {
  const rawName = cleanStr(input.session_name) || cleanStr(input.name);
  const model = cleanStr(input.model);
  const rawRev = cleanStr(input.revision);
  const targetLabel = cleanStr(input.target_label);
  const hostPort = opts?.includeHost ? compactHostPort(input.base_url) : "";

  // Treat revision as empty if missing or identical to the model name.
  const revision =
    rawRev && (!model || rawRev.toLowerCase() !== model.toLowerCase()) ? rawRev : "";

  const nameSegments = rawName
    ? rawName
        .split(/\s*·\s*/)
        .map((s) => s.trim())
        .filter(Boolean)
    : [];

  const modelKey = model.toLowerCase();
  const rawRevKey = rawRev.toLowerCase();
  const revKey = revision.toLowerCase();
  const hasModelInName = Boolean(
    model && nameSegments.some((seg) => seg.toLowerCase() === modelKey)
  );

  let primary = "";
  let revisionBadge: string | null = null;
  const metaParts: string[] = [];
  const seenMeta = new Set<string>();

  if (model && hasModelInName) {
    primary = model;
    revisionBadge = revision || null;
    seenMeta.add(modelKey);
    if (revKey) seenMeta.add(revKey);
    if (rawRevKey) seenMeta.add(rawRevKey);

    for (const seg of nameSegments) {
      appendUniqueCaseInsensitive(metaParts, seg, seenMeta);
    }
    if (targetLabel) {
      appendUniqueCaseInsensitive(metaParts, targetLabel, seenMeta);
    }
    if (hostPort) {
      appendUniqueCaseInsensitive(metaParts, hostPort, seenMeta);
    }
  } else {
    primary = rawName || model || shortId(input.session_id, 16);
    const primaryKey = primary.toLowerCase();
    const segmentKeys = new Set(nameSegments.map((s) => s.toLowerCase()));
    if (revision && revision.toLowerCase() !== primaryKey && !segmentKeys.has(revKey)) {
      revisionBadge = revision;
    }

    seenMeta.add(primaryKey);
    for (const sk of segmentKeys) seenMeta.add(sk);
    if (revisionBadge) seenMeta.add(revisionBadge.toLowerCase());
    if (rawRevKey && (!model || rawRevKey === modelKey)) seenMeta.add(rawRevKey);

    if (model) {
      appendUniqueCaseInsensitive(metaParts, model, seenMeta);
    }
    if (targetLabel) {
      appendUniqueCaseInsensitive(metaParts, targetLabel, seenMeta);
    }
    if (hostPort) {
      appendUniqueCaseInsensitive(metaParts, hostPort, seenMeta);
    }
  }

  const titleParts = [primary, ...(revisionBadge ? [revisionBadge] : []), ...metaParts];
  return {
    primary,
    revisionBadge,
    metaParts,
    fullTitle: titleParts.join(" · "),
  };
}

export function formatSessionShortLabel(session: {
  name?: string | null;
  model?: string | null;
  revision?: string | null;
  session_id?: string | null;
}): string {
  const display = formatTargetIdentity({
    name: session.name,
    model: session.model,
    revision: session.revision,
    session_id: session.session_id,
  });
  return display.revisionBadge ? `${display.primary} · ${display.revisionBadge}` : display.primary;
}
