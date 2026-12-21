/**
 * Pure side-by-side text diff utility for Correctness / Badcase inspection.
 * Tokenizes by words, punctuation, CJK characters, and newlines so both JSON/code
 * and Chinese/English natural-language LLM outputs diff cleanly with zero dependencies.
 */

export type DiffSegmentKind = "equal" | "removed" | "added";

export interface DiffSegment {
  kind: DiffSegmentKind;
  text: string;
}

export interface SideBySideDiffResult {
  baselineSegments: DiffSegment[];
  candidateSegments: DiffSegment[];
  removedCount: number;
  addedCount: number;
  similarityPct: number;
}

function tokenizeForDiff(input: string): string[] {
  if (!input) return [];
  const matches = input.match(/\n|[ \t]+|[\u4e00-\u9fff]|[A-Za-z0-9_]+|./g);
  return matches || [];
}

function coalesceSegments(segments: DiffSegment[]): DiffSegment[] {
  const merged: DiffSegment[] = [];
  for (const seg of segments) {
    if (!seg.text) continue;
    const prev = merged[merged.length - 1];
    if (prev && prev.kind === seg.kind) {
      prev.text += seg.text;
    } else {
      merged.push({ ...seg });
    }
  }
  return merged;
}

export function computeSideBySideDiff(
  baselineText: string,
  candidateText: string
): SideBySideDiffResult {
  if (baselineText === candidateText) {
    const eq: DiffSegment[] = baselineText ? [{ kind: "equal", text: baselineText }] : [];
    return {
      baselineSegments: eq,
      candidateSegments: eq,
      removedCount: 0,
      addedCount: 0,
      similarityPct: 100,
    };
  }

  const a = tokenizeForDiff(baselineText);
  const b = tokenizeForDiff(candidateText);
  const n = a.length;
  const m = b.length;

  // Guard against overly huge inputs
  if (n * m > 200000) {
    return {
      baselineSegments: baselineText ? [{ kind: "removed", text: baselineText }] : [],
      candidateSegments: candidateText ? [{ kind: "added", text: candidateText }] : [],
      removedCount: n,
      addedCount: m,
      similarityPct: 0,
    };
  }

  const dp: Uint16Array[] = Array.from({ length: n + 1 }, () => new Uint16Array(m + 1));
  for (let i = n - 1; i >= 0; i--) {
    for (let j = m - 1; j >= 0; j--) {
      if (a[i] === b[j]) {
        dp[i][j] = dp[i + 1][j + 1] + 1;
      } else {
        dp[i][j] = dp[i + 1][j] >= dp[i][j + 1] ? dp[i + 1][j] : dp[i][j + 1];
      }
    }
  }

  const baseRaw: DiffSegment[] = [];
  const candRaw: DiffSegment[] = [];
  let equalTokens = 0;
  let removedCount = 0;
  let addedCount = 0;

  let i = 0;
  let j = 0;
  while (i < n && j < m) {
    if (a[i] === b[j]) {
      baseRaw.push({ kind: "equal", text: a[i] });
      candRaw.push({ kind: "equal", text: b[j] });
      equalTokens += 1;
      i += 1;
      j += 1;
    } else if (dp[i + 1][j] >= dp[i][j + 1]) {
      baseRaw.push({ kind: "removed", text: a[i] });
      removedCount += 1;
      i += 1;
    } else {
      candRaw.push({ kind: "added", text: b[j] });
      addedCount += 1;
      j += 1;
    }
  }
  while (i < n) {
    baseRaw.push({ kind: "removed", text: a[i] });
    removedCount += 1;
    i += 1;
  }
  while (j < m) {
    candRaw.push({ kind: "added", text: b[j] });
    addedCount += 1;
    j += 1;
  }

  const denom = Math.max(1, n + m);
  const similarityPct = Math.round(((2 * equalTokens) / denom) * 100);

  return {
    baselineSegments: coalesceSegments(baseRaw),
    candidateSegments: coalesceSegments(candRaw),
    removedCount,
    addedCount,
    similarityPct,
  };
}
