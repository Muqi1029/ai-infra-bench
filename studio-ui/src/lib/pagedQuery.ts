/**
 * Race-condition-safe paginated query controller (F09).
 *
 * Binds every request (`replace`, `append`, and `refresh_head`) to an active
 * `(epoch, queryKey)` token and tracks all in-flight AbortControllers so:
 * - Switching filters aborts all in-flight requests (including slow `append` calls).
 * - Late responses/errors from an older filter can NEVER append stale rows,
 *   overwrite the new filter's cursor/hasMore, or clear the new filter's loading state.
 * - Same-filter `refresh_head` preserves appended pages, cursor, and hasMore.
 */

export type PagedLoadMode = "replace" | "append" | "refresh_head";

export interface PagedListState<T> {
  items: T[];
  cursor: string | null;
  hasMore: boolean;
  loading: boolean;
  error: string | null;
  queryKey: string;
}

export interface PagedPageResult<T> {
  items: T[];
  nextCursor: string | null;
  hasMore: boolean;
}

interface InFlightEntry {
  ctrl: AbortController;
  mode: PagedLoadMode;
  epoch: number;
  queryKey: string;
}

export function canonicalQueryKey(filters: unknown): string {
  if (!filters || typeof filters !== "object") return "{}";
  const entries = Object.entries(filters as Record<string, unknown>)
    .filter(([, v]) => v !== undefined && v !== null && String(v).trim() !== "")
    .map(([k, v]) => [k, typeof v === "string" ? v.trim() : v] as const)
    .sort(([a], [b]) => a.localeCompare(b));
  // Empty filters must match the controller's initial key and SSE checks.
  return entries.length ? JSON.stringify(entries) : "{}";
}

export class PagedListController<T, F = Record<string, unknown>> {
  private readonly getId: (item: T) => string;
  private readonly onStateChange?: (state: PagedListState<T>) => void;
  private readonly onItemsReceived?: (items: T[], mode: PagedLoadMode) => void;

  private seq = 0;
  private epoch = 0;
  private loadedPages = 1;
  private inFlight = new Map<number, InFlightEntry>();
  private state: PagedListState<T>;

  constructor(opts: {
    getId: (item: T) => string;
    initialQueryKey?: string;
    onStateChange?: (state: PagedListState<T>) => void;
    onItemsReceived?: (items: T[], mode: PagedLoadMode) => void;
  }) {
    this.getId = opts.getId;
    this.onStateChange = opts.onStateChange;
    this.onItemsReceived = opts.onItemsReceived;
    this.state = {
      items: [],
      cursor: null,
      hasMore: false,
      loading: false,
      error: null,
      queryKey: opts.initialQueryKey ?? "{}",
    };
  }

  getState(): PagedListState<T> {
    return this.state;
  }

  private emit(patch: Partial<PagedListState<T>>): void {
    this.state = { ...this.state, ...patch };
    this.onStateChange?.(this.state);
  }

  private computeLoading(): boolean {
    for (const entry of this.inFlight.values()) {
      if (
        entry.epoch === this.epoch &&
        entry.queryKey === this.state.queryKey &&
        entry.mode !== "refresh_head"
      ) {
        return true;
      }
    }
    return false;
  }

  private abortAll(): void {
    for (const entry of this.inFlight.values()) {
      entry.ctrl.abort();
    }
    this.inFlight.clear();
  }

  private abortByMode(mode: PagedLoadMode): void {
    for (const [id, entry] of this.inFlight.entries()) {
      if (entry.mode === mode) {
        entry.ctrl.abort();
        this.inFlight.delete(id);
      }
    }
  }

  /** Reset list (e.g. when clearing a search box) and cancel all in-flight requests. */
  clear(nextQueryKey = "{}"): void {
    this.abortAll();
    this.epoch += 1;
    this.loadedPages = 1;
    this.emit({
      items: [],
      cursor: null,
      hasMore: false,
      loading: false,
      error: null,
      queryKey: nextQueryKey,
    });
  }

  /** Local optimistic item update (e.g. SSE job_updated / cancelJob) without disturbing pagination. */
  updateItems(updater: (prev: T[]) => T[]): void {
    this.emit({ items: updater(this.state.items) });
  }

  async load(opts: {
    mode: PagedLoadMode;
    filters: F;
    cursor?: string | null;
    defaultError: string;
    fetcher: (signal: AbortSignal, cursor: string | null) => Promise<PagedPageResult<T>>;
  }): Promise<T[]> {
    const { mode, filters, defaultError, fetcher } = opts;
    const reqQueryKey = canonicalQueryKey(filters);

    if (mode === "replace") {
      this.abortAll();
      this.epoch += 1;
      this.loadedPages = 1;
      this.state = {
        ...this.state,
        queryKey: reqQueryKey,
        cursor: null,
        error: null,
      };
    } else {
      // Append or refresh_head MUST belong to the active queryKey!
      if (reqQueryKey !== this.state.queryKey) {
        return [];
      }
      if (mode === "append") {
        this.abortByMode("append");
      } else if (mode === "refresh_head") {
        this.abortByMode("refresh_head");
      }
    }

    const reqEpoch = this.epoch;
    const reqId = ++this.seq;
    const ctrl = new AbortController();
    this.inFlight.set(reqId, {
      ctrl,
      mode,
      epoch: reqEpoch,
      queryKey: reqQueryKey,
    });
    this.emit({ loading: this.computeLoading() });

    const reqCursor = mode === "append" ? opts.cursor ?? this.state.cursor : null;

    try {
      const res = await fetcher(ctrl.signal, reqCursor);
      this.inFlight.delete(reqId);

      // Strict staleness guard for ALL modes (replace, append, AND refresh_head)!
      if (
        ctrl.signal.aborted ||
        reqEpoch !== this.epoch ||
        reqQueryKey !== this.state.queryKey
      ) {
        this.emit({ loading: this.computeLoading() });
        return [];
      }

      const list = res.items || [];
      let nextItems: T[];
      let nextCursor = this.state.cursor;
      let nextHasMore = this.state.hasMore;

      if (mode === "append") {
        this.loadedPages += 1;
        const seen = new Set(this.state.items.map((x) => this.getId(x)));
        nextItems = [...this.state.items, ...list.filter((x) => !seen.has(this.getId(x)))];
        nextCursor = res.nextCursor;
        nextHasMore = Boolean(res.hasMore);
      } else if (mode === "refresh_head" && this.loadedPages > 1) {
        const freshMap = new Map(list.map((x) => [this.getId(x), x]));
        const prevIds = new Set(this.state.items.map((x) => this.getId(x)));
        const newHead = list.filter((x) => !prevIds.has(this.getId(x)));
        const updatedPrev = this.state.items.map((x) => freshMap.get(this.getId(x)) || x);
        nextItems = [...newHead, ...updatedPrev];
      } else {
        this.loadedPages = 1;
        nextItems = list;
        nextCursor = res.nextCursor;
        nextHasMore = Boolean(res.hasMore);
      }

      this.emit({
        items: nextItems,
        cursor: nextCursor,
        hasMore: nextHasMore,
        loading: this.computeLoading(),
        error: null,
      });
      this.onItemsReceived?.(list, mode);
      return list;
    } catch (err: any) {
      this.inFlight.delete(reqId);
      const isStale =
        err?.name === "AbortError" ||
        ctrl.signal.aborted ||
        reqEpoch !== this.epoch ||
        reqQueryKey !== this.state.queryKey;
      if (isStale) {
        this.emit({ loading: this.computeLoading() });
        return [];
      }
      this.emit({
        loading: this.computeLoading(),
        error: err?.message || defaultError,
      });
      throw err;
    }
  }
}
