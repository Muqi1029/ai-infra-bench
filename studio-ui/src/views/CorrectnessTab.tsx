import * as React from "react";
import {
  AlertTriangle,
  ArrowDownRight,
  ArrowRight,
  ArrowUpRight,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Eye,
  Play,
  ShieldCheck,
  XCircle,
} from "lucide-react";
import type {
  CompareResponse,
  CorrectnessComparisonItem,
  EvalCasesDoc,
  PlatformInfo,
} from "../types";
import { fetchEvalCases } from "../lib/api";
import { cn, fmtPct, shortId } from "../lib/utils";
import { Button } from "../components/ui/button";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "../components/ui/select";
import { Tabs, TabsList, TabsTrigger } from "../components/ui/tabs";
import {
  Badge,
  Sheet,
  SheetContent,
  SheetDescription,
  SheetHeader,
  SheetTitle,
} from "../components/ui/sheet";

interface CorrectnessTabProps {
  compareData: CompareResponse;
  platformInfo: PlatformInfo;
  initialInspect?: {
    evalId: string;
    baseEvalId?: string | null;
    change?: string;
    key: number;
  } | null;
  onSyncUrlEval: (evalId: string | null, change: string | null) => void;
  onJumpToLaunch: () => void;
}

const PAGE_LIMIT = 50;

export function CorrectnessTab({
  compareData,
  platformInfo,
  initialInspect,
  onSyncUrlEval,
  onJumpToLaunch,
}: CorrectnessTabProps) {
  const [drawerOpen, setDrawerOpen] = React.useState(false);
  const [activeCandEvalId, setActiveCandEvalId] = React.useState<string | null>(null);
  const [activeBaseEvalId, setActiveBaseEvalId] = React.useState<string | null>(null);
  const [activeCandEvalIds, setActiveCandEvalIds] = React.useState<string[] | null>(null);
  const [activeBaseEvalIds, setActiveBaseEvalIds] = React.useState<string[] | null>(null);
  const [activeRefWarning, setActiveRefWarning] = React.useState<string | null>(null);

  const [caseFilter, setCaseFilter] = React.useState<string>("all");
  const [roundFilter, setRoundFilter] = React.useState<string>("all");
  const [cursorStack, setCursorStack] = React.useState<Array<string | null>>([null]);
  const [pageIdx, setPageIdx] = React.useState(0);

  const [evalDoc, setEvalDoc] = React.useState<EvalCasesDoc | null>(null);
  const [loadingCases, setLoadingCases] = React.useState(false);
  const [casesError, setCasesError] = React.useState<string | null>(null);

  // Logits state (supports both single-case and multi-case)
  const [selectedCaseName, setSelectedCaseName] = React.useState<string | null>(null);
  const [logitPosIdx, setLogitPosIdx] = React.useState(0);

  const reqSeqRef = React.useRef(0);
  const abortRef = React.useRef<AbortController | null>(null);

  const items = compareData.correctness || [];
  const singleExecution = Boolean(
    compareData.single_execution ??
      (compareData.comparison_mode === "single" || compareData.same_session)
  );
  const baseName =
    compareData.baseline_session?.name || compareData.baseline_session_id || "Baseline";
  const candName =
    compareData.candidate_session?.name || compareData.candidate_session_id || "Candidate";

  const loadCasesPage = React.useCallback(
    async (opts: {
      candEvalId: string;
      baseEvalId: string | null;
      candEvalIds?: string[] | null;
      baseEvalIds?: string[] | null;
      change: string;
      round: string;
      caseName: string | null;
      cursor: string | null;
    }) => {
      abortRef.current?.abort();
      const ctrl = new AbortController();
      abortRef.current = ctrl;
      const seq = ++reqSeqRef.current;

      setLoadingCases(true);
      setCasesError(null);
      try {
        const doc = await fetchEvalCases(
          opts.candEvalId,
          {
            eval_ids: opts.candEvalIds && opts.candEvalIds.length > 0 ? opts.candEvalIds : null,
            baseline_eval_id:
              opts.baseEvalId && opts.baseEvalId !== opts.candEvalId
                ? opts.baseEvalId
                : null,
            baseline_eval_ids:
              opts.baseEvalIds && opts.baseEvalIds.length > 0 ? opts.baseEvalIds : null,
            change: opts.change,
            round: opts.round !== "all" ? Number(opts.round) : null,
            case_name: opts.caseName,
            limit: PAGE_LIMIT,
            cursor: opts.cursor,
          },
          ctrl.signal
        );
        if (seq !== reqSeqRef.current) return;
        setEvalDoc(doc);
        // Auto-select first case for multi-case logits if none selected yet
        if (
          doc.eval_type === "logits" &&
          Array.isArray(doc.case_names) &&
          doc.case_names.length > 0 &&
          !opts.caseName
        ) {
          const firstCase = doc.case_names[0];
          setSelectedCaseName(firstCase);
          // Fetch positions for the first case
          const caseDoc = await fetchEvalCases(
            opts.candEvalId,
            { case_name: firstCase, limit: 500 },
            ctrl.signal
          );
          if (seq === reqSeqRef.current) {
            setEvalDoc(caseDoc);
            setLogitPosIdx(0);
          }
        } else {
          setLogitPosIdx(0);
        }
      } catch (err: any) {
        if (err?.name === "AbortError") return;
        if (seq !== reqSeqRef.current) return;
        setCasesError(err?.message || "加载评测明细失败");
        setEvalDoc(null);
      } finally {
        if (seq === reqSeqRef.current) {
          setLoadingCases(false);
        }
      }
    },
    []
  );

  const openInspector = React.useCallback(
    (
      candEvalId: string,
      baseEvalId?: string | null,
      initialChange = "all",
      refWarn?: string | null,
      candEvalIds?: string[] | null,
      baseEvalIds?: string[] | null
    ) => {
      const resolvedBase =
        baseEvalId && baseEvalId !== candEvalId ? baseEvalId : null;
      const resolvedCandIds = candEvalIds && candEvalIds.length > 0 ? candEvalIds : null;
      const resolvedBaseIds =
        resolvedBase && baseEvalIds && baseEvalIds.length > 0 ? baseEvalIds : null;
      setActiveCandEvalId(candEvalId);
      setActiveBaseEvalId(resolvedBase);
      setActiveCandEvalIds(resolvedCandIds);
      setActiveBaseEvalIds(resolvedBaseIds);
      setActiveRefWarning(refWarn || null);
      setCaseFilter(initialChange);
      setRoundFilter("all");
      setSelectedCaseName(null);
      setCursorStack([null]);
      setPageIdx(0);
      setDrawerOpen(true);
      onSyncUrlEval(candEvalId, initialChange === "all" ? null : initialChange);
      loadCasesPage({
        candEvalId,
        baseEvalId: resolvedBase,
        candEvalIds: resolvedCandIds,
        baseEvalIds: resolvedBaseIds,
        change: initialChange,
        round: "all",
        caseName: null,
        cursor: null,
      });
    },
    [loadCasesPage, onSyncUrlEval]
  );

  // Trigger inspector from URL or CompareView clickable counts
  React.useEffect(() => {
    if (!initialInspect?.evalId) return;
    const matchItem = items.find(
      (i) =>
        i.candidate_eval_id === initialInspect.evalId ||
        i.baseline_eval_id === initialInspect.evalId ||
        (i.candidate_eval_ids || []).includes(initialInspect.evalId) ||
        (i.baseline_eval_ids || []).includes(initialInspect.evalId)
    );
    openInspector(
      initialInspect.evalId,
      initialInspect.baseEvalId ?? matchItem?.baseline_eval_id ?? null,
      initialInspect.change || "all",
      matchItem?.reference_warning,
      matchItem?.candidate_eval_ids,
      singleExecution ? null : matchItem?.baseline_eval_ids
    );
  }, [initialInspect?.key]);

  const handleChangeFilter = (nextChange: string) => {
    if (!activeCandEvalId) return;
    setCaseFilter(nextChange);
    setCursorStack([null]);
    setPageIdx(0);
    onSyncUrlEval(activeCandEvalId, nextChange === "all" ? null : nextChange);
    loadCasesPage({
      candEvalId: activeCandEvalId,
      baseEvalId: activeBaseEvalId,
      candEvalIds: activeCandEvalIds,
      baseEvalIds: activeBaseEvalIds,
      change: nextChange,
      round: roundFilter,
      caseName: selectedCaseName,
      cursor: null,
    });
  };

  const handleRoundChange = (nextRound: string) => {
    if (!activeCandEvalId) return;
    setRoundFilter(nextRound);
    setCursorStack([null]);
    setPageIdx(0);
    loadCasesPage({
      candEvalId: activeCandEvalId,
      baseEvalId: activeBaseEvalId,
      candEvalIds: activeCandEvalIds,
      baseEvalIds: activeBaseEvalIds,
      change: caseFilter,
      round: nextRound,
      caseName: selectedCaseName,
      cursor: null,
    });
  };

  const handleSelectLogitCase = (nextCase: string) => {
    if (!activeCandEvalId) return;
    setSelectedCaseName(nextCase);
    setLogitPosIdx(0);
    loadCasesPage({
      candEvalId: activeCandEvalId,
      baseEvalId: activeBaseEvalId,
      candEvalIds: activeCandEvalIds,
      baseEvalIds: activeBaseEvalIds,
      change: "all",
      round: "all",
      caseName: nextCase,
      cursor: null,
    });
  };

  const handleNextPage = () => {
    if (!activeCandEvalId || !evalDoc?.has_more || !evalDoc.next_cursor) return;
    const nextCursor = evalDoc.next_cursor;
    const nextStack = [...cursorStack.slice(0, pageIdx + 1), nextCursor];
    setCursorStack(nextStack);
    setPageIdx(pageIdx + 1);
    loadCasesPage({
      candEvalId: activeCandEvalId,
      baseEvalId: activeBaseEvalId,
      candEvalIds: activeCandEvalIds,
      baseEvalIds: activeBaseEvalIds,
      change: caseFilter,
      round: roundFilter,
      caseName: selectedCaseName,
      cursor: nextCursor,
    });
  };

  const handlePrevPage = () => {
    if (!activeCandEvalId || pageIdx <= 0) return;
    const prevIdx = pageIdx - 1;
    const prevCursor = cursorStack[prevIdx] ?? null;
    setPageIdx(prevIdx);
    loadCasesPage({
      candEvalId: activeCandEvalId,
      baseEvalId: activeBaseEvalId,
      candEvalIds: activeCandEvalIds,
      baseEvalIds: activeBaseEvalIds,
      change: caseFilter,
      round: roundFilter,
      caseName: selectedCaseName,
      cursor: prevCursor,
    });
  };

  const renderVerdictBadge = (item: CorrectnessComparisonItem) => {
    if (item.status === "error") {
      return (
        <Badge tone="danger">
          <XCircle className="w-3 h-3" strokeWidth={1.75} aria-hidden="true" />
          <span>执行失败</span>
        </Badge>
      );
    }
    if (item.status === "partial") {
      return (
        <Badge tone="warning">
          <AlertTriangle className="w-3 h-3" strokeWidth={1.75} aria-hidden="true" />
          <span>部分失败</span>
        </Badge>
      );
    }
    if (item.passed === true) {
      return (
        <Badge tone="success">
          <CheckCircle2 className="w-3 h-3" strokeWidth={1.75} aria-hidden="true" />
          <span>通过</span>
        </Badge>
      );
    }
    if (item.passed === false) {
      return (
        <Badge tone="danger">
          <XCircle className="w-3 h-3" strokeWidth={1.75} aria-hidden="true" />
          <span>校验未通过</span>
        </Badge>
      );
    }
    return <Badge tone="neutral">未判定</Badge>;
  };

  if (!items.length) {
    return (
      <div className="rounded-[12px] border border-dashed border-[var(--control-border)] bg-[var(--surface)] px-6 py-12 text-center">
        <div className="mx-auto mb-3 flex h-10 w-10 items-center justify-center rounded-[10px] bg-[var(--surface-subtle)] text-[var(--brand)]">
          <ShieldCheck className="w-5 h-5" strokeWidth={1.75} aria-hidden="true" />
        </div>
        <h3 className="text-[15px] font-bold text-[var(--text)] m-0">
          当前所选会话暂无正确性评测记录
        </h3>
        <p className="text-[13px] text-[var(--text-muted)] max-w-lg mx-auto mt-1.5 mb-4">
          支持数据集精度评测（逐题对→错/错→对追踪）、Logits 逐位置对数概率对齐与 Hidden States 张量对比；单会话也可直接查看成绩与样本。
        </p>
        <Button variant="primary" size="sm" onClick={onJumpToLaunch}>
          <Play className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
          <span>去发起正确性评测</span>
        </Button>
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-5">
      <div className="rounded-[12px] border border-[var(--border)] bg-[var(--surface)] overflow-hidden">
        <div className="px-5 py-3.5 border-b border-[var(--border)] flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 id="corr-table-heading" className="text-sm font-bold m-0 text-[var(--text)]">
              {singleExecution
                ? `单次执行正确性成绩单（${candName}）`
                : `正确性对比成绩单（${baseName} vs ${candName}）`}
            </h3>
            <p className="text-xs text-[var(--text-muted)] m-0 mt-0.5">
              点击变化题数直接进入已筛选的后端分页样本抽屉；未设规则时显示「未判定」，颜色仅表示变化方向
            </p>
          </div>
          {platformInfo.capabilities?.eval_hidden_states === false && (
            <Badge tone="warning">未安装 numpy：Hidden States 不可用</Badge>
          )}
        </div>

        <div tabIndex={0} role="region" aria-labelledby="corr-table-heading" className="overflow-x-auto">
          <table className="w-full border-collapse text-[12.5px] tabular-nums whitespace-nowrap">
            <thead className="bg-[var(--surface-subtle)] text-[var(--text-muted)] text-[11px] uppercase tracking-wider border-b border-[var(--border)]">
              <tr>
                <th scope="col" className="py-2.5 pl-4 pr-3 text-left font-semibold">评测套件 / 类型</th>
                <th scope="col" className="py-2.5 px-2.5 text-right font-semibold">基线 A</th>
                <th scope="col" className="py-2.5 px-2.5 text-right font-semibold">候选 B</th>
                <th scope="col" className="py-2.5 px-2.5 text-right font-semibold">差值 / 数值误差</th>
                <th scope="col" className="py-2.5 px-3 text-left font-semibold">样本变化 / 失败 / 截断</th>
                <th scope="col" className="py-2.5 px-2.5 text-left font-semibold">判定</th>
                <th scope="col" className="py-2.5 pl-2.5 pr-4 text-right font-semibold">明细</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border)]">
              {items.map((item, idx) => {
                const targetEvalId = item.candidate_eval_id || item.baseline_eval_id;
                const isDs = item.eval_type === "dataset";
                const dpp = item.accuracy_delta_pp;

                return (
                  <tr
                    key={`${item.eval_type}-${item.suite_name}-${targetEvalId || idx}`}
                    className="hover:bg-[var(--surface-subtle)]"
                  >
                    <td className="py-3 pl-4 pr-3">
                      <div className="flex items-center gap-1.5">
                        <span className="font-bold tabular-mono text-[var(--text)]">{item.suite_name}</span>
                        <Badge tone="neutral" className="tabular-mono">
                          {item.eval_type}
                        </Badge>
                      </div>
                      <div className="text-[11px] text-[var(--text-muted)] tabular-mono mt-0.5">
                        {item.candidate_eval_id ? `Cand: ${shortId(item.candidate_eval_id)}` : "候选缺失"}
                        {!singleExecution && item.baseline_eval_id ? ` · Base: ${shortId(item.baseline_eval_id)}` : ""}
                        {item.rounds && item.rounds.length > 1 ? ` · ${item.rounds.length} 轮` : ""}
                      </div>
                      {item.reference_warning && (
                        <div className="mt-1 inline-flex items-center gap-1 text-[11px] text-[var(--amber)]">
                          <AlertTriangle className="w-3 h-3 shrink-0" strokeWidth={1.75} aria-hidden="true" />
                          <span>{item.reference_warning}</span>
                        </div>
                      )}
                      {item.pairing_warning && (
                        <div className="mt-1 inline-flex items-center gap-1 text-[11px] text-[var(--amber)]">
                          <AlertTriangle className="w-3 h-3 shrink-0" strokeWidth={1.75} aria-hidden="true" />
                          <span>{item.pairing_warning}</span>
                        </div>
                      )}
                    </td>

                    <td className="py-3 px-2.5 text-right tabular-mono">
                      {isDs ? (
                        <div>
                          <div>{fmtPct(item.baseline_accuracy)}</div>
                          {item.baseline_total != null && (
                            <div className="text-[11px] text-[var(--text-muted)]">{item.baseline_total} 题</div>
                          )}
                        </div>
                      ) : item.baseline_passed != null ? (
                        item.baseline_passed ? "通过" : "未通过"
                      ) : (
                        "—"
                      )}
                    </td>

                    <td className="py-3 px-2.5 text-right font-bold tabular-mono">
                      {isDs ? (
                        <div>
                          <div>{fmtPct(item.candidate_accuracy)}</div>
                          {item.candidate_total != null && (
                            <div className="text-[11px] text-[var(--text-muted)] font-normal">
                              {item.candidate_total} 题
                            </div>
                          )}
                        </div>
                      ) : item.candidate_passed != null ? (
                        item.candidate_passed ? "通过" : "未通过"
                      ) : (
                        "—"
                      )}
                    </td>

                    <td className="py-3 px-2.5 text-right tabular-mono">
                      {isDs ? (
                        dpp != null ? (
                          <span
                            className={cn(
                              "inline-flex items-center justify-end gap-0.5 font-semibold",
                              dpp > 0
                                ? "text-[var(--emerald)]"
                                : dpp < 0
                                ? "text-[var(--crimson)]"
                                : "text-[var(--text-muted)]"
                            )}
                          >
                            {dpp > 0 ? (
                              <ArrowUpRight className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                            ) : dpp < 0 ? (
                              <ArrowDownRight className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                            ) : null}
                            <span>
                              {dpp > 0 ? "+" : ""}
                              {dpp.toFixed(2)} pp
                            </span>
                          </span>
                        ) : (
                          <span className="text-[var(--text-muted)]">—</span>
                        )
                      ) : item.eval_type === "logits" ? (
                        <div className="text-xs">
                          <div>max|Δ|={item.summary?.max_abs_diff ?? "—"}</div>
                          <div className="text-[11px] text-[var(--text-muted)]">
                            {item.summary?.tokens_match === true && item.passed === false
                              ? "同 token 但 logprob 超差"
                              : item.summary?.first_divergence_pos != null
                              ? `首次分歧 @pos ${item.summary.first_divergence_pos}`
                              : item.is_multi_case
                              ? `${item.cases_count} 个案例`
                              : "—"}
                          </div>
                        </div>
                      ) : item.eval_type === "hidden_states" ? (
                        <div className="text-xs">
                          {item.summary?.shape_match === false ? (
                            <span className="text-[var(--crimson)]">
                              形状不匹配 ({JSON.stringify(item.summary?.reference_shape)} vs{" "}
                              {JSON.stringify(item.summary?.target_shape)})
                            </span>
                          ) : (
                            <>
                              <div>
                                cos=
                                {item.summary?.cosine_similarity != null
                                  ? Number(item.summary.cosine_similarity).toFixed(6)
                                  : "—"}
                              </div>
                              <div className="text-[11px] text-[var(--text-muted)]">
                                max|Δ|={item.summary?.max_abs_diff ?? "—"} · rmse=
                                {item.summary?.rmse != null
                                  ? Number(item.summary.rmse).toExponential(2)
                                  : "—"}
                              </div>
                            </>
                          )}
                        </div>
                      ) : (
                        "—"
                      )}
                    </td>

                    <td className="py-3 px-3">
                      {isDs && targetEvalId ? (
                        item.coverage_scope === "summary_only" ? (
                          <Badge tone="neutral">仅汇总（无逐题明细）</Badge>
                        ) : item.coverage_scope === "missing_cases_artifact" ? (
                          <Badge tone="warning">明细文件缺失</Badge>
                        ) : (
                        <div className="flex flex-wrap items-center gap-1.5">
                          {!singleExecution && item.baseline_eval_id && item.candidate_eval_id && (
                            <>
                              <button
                                type="button"
                                onClick={() =>
                                  openInspector(
                                    item.candidate_eval_id!,
                                    item.baseline_eval_id,
                                    "regressed",
                                    null,
                                    item.candidate_eval_ids,
                                    item.baseline_eval_ids
                                  )
                                }
                                className={cn(
                                  "px-2 py-0.5 rounded-[6px] text-[11.5px] font-semibold tabular-mono border cursor-pointer transition-colors",
                                  (item.regressed || 0) > 0
                                    ? "border-[var(--crimson)]/40 bg-[var(--crimson-soft)] text-[var(--crimson)] hover:border-[var(--crimson)]"
                                    : "border-[var(--border)] bg-[var(--surface-subtle)] text-[var(--text-muted)]"
                                )}
                              >
                                对→错 {item.regressed ?? 0}
                              </button>
                              <button
                                type="button"
                                onClick={() =>
                                  openInspector(
                                    item.candidate_eval_id!,
                                    item.baseline_eval_id,
                                    "improved",
                                    null,
                                    item.candidate_eval_ids,
                                    item.baseline_eval_ids
                                  )
                                }
                                className={cn(
                                  "px-2 py-0.5 rounded-[6px] text-[11.5px] font-semibold tabular-mono border cursor-pointer transition-colors",
                                  (item.improved || 0) > 0
                                    ? "border-[var(--emerald)]/40 bg-[var(--emerald-soft)] text-[var(--emerald)] hover:border-[var(--emerald)]"
                                    : "border-[var(--border)] bg-[var(--surface-subtle)] text-[var(--text-muted)]"
                                )}
                              >
                                错→对 {item.improved ?? 0}
                              </button>
                              <button
                                type="button"
                                onClick={() =>
                                  openInspector(
                                    item.candidate_eval_id!,
                                    item.baseline_eval_id,
                                    "both_wrong",
                                    null,
                                    item.candidate_eval_ids,
                                    item.baseline_eval_ids
                                  )
                                }
                                className="px-2 py-0.5 rounded-[6px] text-[11.5px] font-semibold tabular-mono border border-[var(--border)] bg-[var(--surface-subtle)] text-[var(--text-sec)] cursor-pointer hover:border-[var(--control-border)]"
                              >
                                均错 {item.both_wrong ?? 0}
                              </button>
                            </>
                          )}
                          {(item.failed_candidate || 0) > 0 && (
                            <button
                              type="button"
                              onClick={() =>
                                openInspector(
                                  targetEvalId,
                                  item.baseline_eval_id,
                                  "failed",
                                  null,
                                  item.candidate_eval_ids,
                                  singleExecution ? null : item.baseline_eval_ids
                                )
                              }
                              className="px-2 py-0.5 rounded-[6px] text-[11.5px] font-semibold tabular-mono border border-[var(--crimson)]/40 bg-[var(--crimson-soft)] text-[var(--crimson)] cursor-pointer"
                            >
                              失败 {item.failed_candidate}
                            </button>
                          )}
                          {(item.truncated_candidate || 0) > 0 && (
                            <button
                              type="button"
                              onClick={() =>
                                openInspector(
                                  targetEvalId,
                                  item.baseline_eval_id,
                                  "truncated",
                                  null,
                                  item.candidate_eval_ids,
                                  singleExecution ? null : item.baseline_eval_ids
                                )
                              }
                              className="px-2 py-0.5 rounded-[6px] text-[11.5px] font-semibold tabular-mono border border-[var(--amber)]/40 bg-[var(--amber-soft)] text-[var(--amber)] cursor-pointer"
                            >
                              截断 {item.truncated_candidate}
                            </button>
                          )}
                          {(item.missing || 0) > 0 && (
                            <button
                              type="button"
                              onClick={() =>
                                openInspector(
                                  targetEvalId,
                                  item.baseline_eval_id,
                                  "missing",
                                  null,
                                  item.candidate_eval_ids,
                                  singleExecution ? null : item.baseline_eval_ids
                                )
                              }
                              className="px-2 py-0.5 rounded-[6px] text-[11.5px] font-semibold tabular-mono border border-[var(--border)] bg-[var(--surface-subtle)] text-[var(--text-sec)] cursor-pointer"
                            >
                              缺失 {item.missing}
                            </button>
                          )}
                        </div>
                        )
                      ) : (
                        <span className="text-xs text-[var(--text-muted)] tabular-mono">
                          {item.ref_base_url ? `Ref: ${item.ref_base_url}` : "—"}
                        </span>
                      )}
                    </td>

                    <td className="py-3 px-2.5">{renderVerdictBadge(item)}</td>

                    <td className="py-3 pl-2.5 pr-4 text-right">
                      {targetEvalId ? (
                        <Button
                          variant="secondary"
                          size="sm"
                          onClick={() =>
                            openInspector(
                              targetEvalId,
                              singleExecution ? null : item.baseline_eval_id,
                              "all",
                              item.reference_warning,
                              item.candidate_eval_ids,
                              singleExecution ? null : item.baseline_eval_ids
                            )
                          }
                        >
                          <Eye className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                          <span>查看明细</span>
                        </Button>
                      ) : (
                        <span className="text-xs text-[var(--text-muted)]">无记录</span>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Right Slide-Over Drawer: Full Backend-Filtered Paginated Inspector */}
      <Sheet
        open={drawerOpen}
        onOpenChange={(open) => {
          setDrawerOpen(open);
          if (!open) onSyncUrlEval(null, null);
        }}
      >
        <SheetContent side="right" className="max-w-3xl">
          <SheetHeader>
            <SheetTitle>
              {evalDoc ? `${evalDoc.suite_name || evalDoc.eval_type} 校验明细` : "正确性明细检视"}
            </SheetTitle>
            <SheetDescription>
              后端全量筛选后分页返回，支持逐题并排对比、Logits 首次分歧定位与 Hidden States 张量指标
            </SheetDescription>
          </SheetHeader>

          <div className="p-5 flex-1 overflow-y-auto flex flex-col gap-4">
            {activeRefWarning && (
              <div className="rounded-[8px] border border-[var(--amber)] bg-[var(--amber-soft)] px-3.5 py-2.5 text-xs text-[var(--amber)] flex items-center gap-2">
                <AlertTriangle className="w-4 h-4 shrink-0" strokeWidth={1.75} aria-hidden="true" />
                <span>{activeRefWarning}</span>
              </div>
            )}

            {loadingCases ? (
              <div className="py-12 text-center text-xs text-[var(--text-muted)]">
                正在从服务端加载明细...
              </div>
            ) : casesError ? (
              <div role="alert" className="py-10 text-center text-xs text-[var(--crimson)]">
                加载失败：{casesError}
              </div>
            ) : !evalDoc ? (
              <div className="py-12 text-center text-xs text-[var(--text-muted)]">未找到明细记录</div>
            ) : evalDoc.eval_type === "hidden_states" ? (
              <div className="rounded-[10px] border border-[var(--border)] bg-[var(--surface-subtle)] p-4 text-xs tabular-mono flex flex-col gap-2">
                <div>
                  <b>实际参考来源 (Reference):</b> {evalDoc.ref_base_url || "—"}
                </div>
                <div>
                  <b>判定状态:</b>{" "}
                  {evalDoc.passed === true ? "通过" : evalDoc.passed === false ? "未通过" : "未判定"}
                </div>
                <div>
                  <b>形状匹配:</b> {String(evalDoc.summary?.shape_match ?? "—")} (
                  {JSON.stringify(evalDoc.summary?.reference_shape ?? null)} vs{" "}
                  {JSON.stringify(evalDoc.summary?.target_shape ?? null)})
                </div>
                {evalDoc.summary?.shape_match === false ? (
                  <div className="text-[var(--crimson)]">
                    两侧 Hidden States 张量形状不一致，无法逐元素计算误差。
                  </div>
                ) : (
                  <>
                    <div>
                      <b>Cosine Similarity:</b>{" "}
                      {evalDoc.summary?.cosine_similarity != null
                        ? Number(evalDoc.summary.cosine_similarity).toFixed(6)
                        : "—"}
                    </div>
                    <div>
                      <b>RMSE:</b> {evalDoc.summary?.rmse ?? "—"} · <b>Mean |Δ|:</b>{" "}
                      {evalDoc.summary?.mean_abs_diff ?? "—"} · <b>Max |Δ|:</b>{" "}
                      {evalDoc.summary?.max_abs_diff ?? "—"} @{" "}
                      {JSON.stringify(evalDoc.summary?.max_diff_index ?? null)}
                    </div>
                    <div>
                      <b>容差:</b> atol={evalDoc.summary?.atol ?? "—"} · rtol=
                      {evalDoc.summary?.rtol ?? "—"}
                    </div>
                  </>
                )}
              </div>
            ) : evalDoc.eval_type === "logits" ? (
              (() => {
                const positions = evalDoc.cases || [];
                const cur = positions[logitPosIdx] || positions[0];
                const firstDivIdx = positions.findIndex((p: any) => p.token_match === false);
                const firstFailIdx = positions.findIndex((p: any) => p.passed === false);
                const sameTokFailCount = positions.filter(
                  (p: any) => p.token_match === true && p.logprob_close === false
                ).length;

                return (
                  <>
                    <div className="rounded-[8px] bg-[var(--surface-subtle)] px-3.5 py-2.5 text-xs tabular-mono flex flex-col gap-1">
                      <div>
                        <b>参考端点:</b> {evalDoc.ref_base_url || "—"} · <b>atol:</b>{" "}
                        {evalDoc.summary?.atol ?? "—"} · <b>rtol:</b> {evalDoc.summary?.rtol ?? "—"}
                      </div>
                      {sameTokFailCount > 0 && (
                        <div className="text-[var(--crimson)] font-semibold">
                          检测到 {sameTokFailCount} 个位置 token 一致但 logprob 超出容差
                        </div>
                      )}
                    </div>

                    {/* Multi-case selector when present */}
                    {Array.isArray(evalDoc.case_names) && evalDoc.case_names.length > 0 && (
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="text-xs font-semibold text-[var(--text-sec)]">选择案例：</span>
                        <div className="w-56">
                          <Select
                            value={selectedCaseName || evalDoc.case_names[0]}
                            onValueChange={handleSelectLogitCase}
                          >
                            <SelectTrigger className="min-h-[32px] text-xs tabular-mono py-1">
                              <SelectValue />
                            </SelectTrigger>
                            <SelectContent>
                              {evalDoc.case_names.map((cnName) => (
                                <SelectItem key={cnName} value={cnName} className="tabular-mono text-xs">
                                  {cnName}
                                </SelectItem>
                              ))}
                            </SelectContent>
                          </Select>
                        </div>
                      </div>
                    )}

                    {/* Quick Jump Buttons */}
                    <div className="flex flex-wrap items-center gap-2">
                      {firstDivIdx >= 0 && (
                        <Button
                          variant="danger"
                          size="sm"
                          onClick={() => setLogitPosIdx(firstDivIdx)}
                        >
                          定位首次 Token 分歧 (pos {positions[firstDivIdx]?.position ?? firstDivIdx})
                        </Button>
                      )}
                      {firstFailIdx >= 0 && (
                        <Button
                          variant="secondary"
                          size="sm"
                          onClick={() => setLogitPosIdx(firstFailIdx)}
                        >
                          定位首个超差位置 (pos {positions[firstFailIdx]?.position ?? firstFailIdx})
                        </Button>
                      )}
                    </div>

                    {!cur ? (
                      <div className="text-xs text-[var(--text-muted)]">无逐位置 Logprobs 明细</div>
                    ) : (
                      <>
                        <div className="flex flex-wrap gap-1.5">
                          {positions.map((p: any, idx: number) => (
                            <button
                              key={idx}
                              type="button"
                              aria-pressed={idx === logitPosIdx}
                              onClick={() => setLogitPosIdx(idx)}
                              className={cn(
                                "inline-flex flex-col items-center px-2.5 py-1.5 rounded-[7px] border cursor-pointer min-w-[74px] transition-colors",
                                idx === logitPosIdx
                                  ? "border-[var(--brand)] bg-[var(--brand-soft)]"
                                  : "border-[var(--control-border)] bg-[var(--control-bg)]"
                              )}
                            >
                              <span className="tabular-mono text-xs font-bold">
                                #{p.position ?? idx} {JSON.stringify(p.tgt_token ?? p.ref_token)}
                              </span>
                              <span
                                className={cn(
                                  "tabular-mono text-[10.5px]",
                                  p.passed === true
                                    ? "text-[var(--emerald)]"
                                    : p.passed === false
                                    ? "text-[var(--crimson)]"
                                    : "text-[var(--text-muted)]"
                                )}
                              >
                                {p.token_match === false
                                  ? "分歧"
                                  : p.logprob_close === false
                                  ? "同词超差"
                                  : `|Δ|=${p.abs_diff != null ? Number(p.abs_diff).toExponential(1) : "—"}`}
                              </span>
                            </button>
                          ))}
                        </div>

                        <div className="rounded-[10px] border border-[var(--border)] overflow-hidden">
                          <div className="px-3.5 py-2.5 bg-[var(--surface-subtle)] border-b border-[var(--border)] text-xs tabular-mono">
                            <b>Position {cur.position}</b> · Ref={JSON.stringify(cur.ref_token)} (
                            {cur.ref_logprob ?? "—"}) vs Tgt={JSON.stringify(cur.tgt_token)} (
                            {cur.tgt_logprob ?? "—"}) · |Δ|={cur.abs_diff ?? "—"}
                          </div>
                          <div tabIndex={0} role="region" aria-label="Top-K Logprobs 对比表" className="overflow-x-auto">
                            <table className="w-full border-collapse text-xs tabular-nums">
                              <thead className="bg-[var(--surface-subtle)] text-[var(--text-muted)] border-b border-[var(--border)]">
                                <tr>
                                  <th scope="col" className="py-2 px-3 text-left">Rank</th>
                                  <th scope="col" className="py-2 px-3 text-left">Ref Token</th>
                                  <th scope="col" className="py-2 px-3 text-right">Ref LP</th>
                                  <th scope="col" className="py-2 px-3 text-left">Tgt Token</th>
                                  <th scope="col" className="py-2 px-3 text-right">Tgt LP</th>
                                  <th scope="col" className="py-2 px-3 text-right">|Δ|</th>
                                  <th scope="col" className="py-2 px-3 text-left">状态</th>
                                </tr>
                              </thead>
                              <tbody className="divide-y divide-[var(--border)]">
                                {(cur.top_k || []).map((k: any) => (
                                  <tr key={k.rank}>
                                    <td className="py-2 px-3 tabular-mono">#{k.rank}</td>
                                    <td className="py-2 px-3 tabular-mono">{JSON.stringify(k.ref_token)}</td>
                                    <td className="py-2 px-3 text-right tabular-mono">{k.ref_logprob ?? "—"}</td>
                                    <td className="py-2 px-3 tabular-mono">{JSON.stringify(k.tgt_token)}</td>
                                    <td className="py-2 px-3 text-right tabular-mono">{k.tgt_logprob ?? "—"}</td>
                                    <td className="py-2 px-3 text-right tabular-mono">{k.abs_diff ?? "—"}</td>
                                    <td className="py-2 px-3">
                                      <Badge
                                        tone={
                                          k.passed === true
                                            ? "success"
                                            : k.passed === false
                                            ? "danger"
                                            : "neutral"
                                        }
                                      >
                                        {k.passed === true ? "PASS" : k.passed === false ? "FAIL" : "—"}
                                      </Badge>
                                    </td>
                                  </tr>
                                ))}
                              </tbody>
                            </table>
                          </div>
                        </div>
                      </>
                    )}
                  </>
                );
              })()
            ) : (
              /* Dataset Case Inspector (Backend-Filtered + Paginated) */
              <>
                {evalDoc.pairing_warning && (
                  <div className="rounded-[8px] border border-[var(--amber)] bg-[var(--amber-soft)] px-3 py-2 text-xs text-[var(--amber)] flex items-center gap-2">
                    <AlertTriangle className="w-3.5 h-3.5 shrink-0" strokeWidth={1.75} aria-hidden="true" />
                    <span>{evalDoc.pairing_warning}</span>
                  </div>
                )}

                <div className="flex flex-wrap items-center justify-between gap-2">
                  <Tabs value={caseFilter} onValueChange={handleChangeFilter}>
                    <TabsList aria-label="样本变化筛选" className="flex-wrap h-auto">
                      <TabsTrigger value="all">全部 ({evalDoc.total_cases ?? evalDoc.total ?? 0})</TabsTrigger>
                      {activeBaseEvalId && (
                        <>
                          <TabsTrigger value="regressed">
                            对→错 ({evalDoc.counts?.regressed ?? 0})
                          </TabsTrigger>
                          <TabsTrigger value="improved">
                            错→对 ({evalDoc.counts?.improved ?? 0})
                          </TabsTrigger>
                          <TabsTrigger value="both_wrong">
                            两版均错 ({evalDoc.counts?.both_wrong ?? 0})
                          </TabsTrigger>
                        </>
                      )}
                      <TabsTrigger value="failed">
                        请求失败 ({evalDoc.counts?.failed ?? 0})
                      </TabsTrigger>
                      <TabsTrigger value="truncated">
                        截断 ({evalDoc.counts?.truncated ?? 0})
                      </TabsTrigger>
                      {activeBaseEvalId && (
                        <TabsTrigger value="missing">
                          缺失 ({evalDoc.counts?.missing ?? 0})
                        </TabsTrigger>
                      )}
                    </TabsList>
                  </Tabs>

                  {Array.isArray(evalDoc.available_rounds) && evalDoc.available_rounds.length > 1 && (
                    <div className="w-28">
                      <Select value={roundFilter} onValueChange={handleRoundChange}>
                        <SelectTrigger aria-label="按轮次筛选" className="min-h-[30px] text-xs py-1">
                          <SelectValue />
                        </SelectTrigger>
                        <SelectContent>
                          <SelectItem value="all">全部轮次</SelectItem>
                          {evalDoc.available_rounds.map((r) => (
                            <SelectItem key={r} value={String(r)}>
                              第 {r} 轮
                            </SelectItem>
                          ))}
                        </SelectContent>
                      </Select>
                    </div>
                  )}
                </div>

                <div className="flex items-center justify-between text-xs text-[var(--text-muted)] tabular-mono">
                  <span>
                    当前筛选共匹配 {evalDoc.total ?? 0} 条（第 {pageIdx + 1} 页，每页 {PAGE_LIMIT} 条）
                  </span>
                  <div className="inline-flex items-center gap-1.5">
                    <Button
                      variant="secondary"
                      size="sm"
                      disabled={pageIdx <= 0}
                      onClick={handlePrevPage}
                    >
                      <ChevronLeft className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                      <span>上一页</span>
                    </Button>
                    <Button
                      variant="secondary"
                      size="sm"
                      disabled={!evalDoc.has_more}
                      onClick={handleNextPage}
                    >
                      <span>下一页</span>
                      <ChevronRight className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                    </Button>
                  </div>
                </div>

                {!evalDoc.cases?.length ? (
                  <div className="py-10 text-center text-xs text-[var(--text-muted)]">
                    当前筛选条件下无匹配样本
                  </div>
                ) : (
                  <div className="divide-y divide-[var(--border)] border border-[var(--border)] rounded-[10px]">
                    {evalDoc.cases.map((c: any, idx: number) => {
                      const bSide = c.baseline;
                      const cSide = c.candidate;
                      return (
                        <div key={`${c.sample_id || c.index}-${c.round || 1}-${idx}`} className="p-3.5 text-xs flex flex-col gap-2">
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <strong className="tabular-mono text-[var(--text)]">
                              #{c.index ?? idx}
                              {c.round && c.round > 1 ? ` · R${c.round}` : ""} · 期望答案:{" "}
                              {c.expected != null ? String(c.expected) : "—"}
                            </strong>
                            <div className="inline-flex flex-wrap items-center gap-1.5">
                              {bSide && (
                                <>
                                  <Badge
                                    tone={
                                      bSide.is_failed
                                        ? "danger"
                                        : bSide.is_right
                                        ? "success"
                                        : "danger"
                                    }
                                  >
                                    基线: {bSide.is_failed ? "请求失败" : bSide.is_right ? "正确" : "错误"}
                                  </Badge>
                                  <ArrowRight className="w-3 h-3 text-[var(--text-muted)]" strokeWidth={1.75} aria-hidden="true" />
                                </>
                              )}
                              {cSide ? (
                                <Badge
                                  tone={
                                    cSide.is_failed
                                      ? "danger"
                                      : cSide.is_right
                                      ? "success"
                                      : "danger"
                                  }
                                >
                                  候选: {cSide.is_failed ? "请求失败" : cSide.is_right ? "正确" : "错误"}
                                </Badge>
                              ) : (
                                <Badge tone="neutral">候选缺失</Badge>
                              )}
                              {c.change === "regressed" && <Badge tone="danger">退化 (对→错)</Badge>}
                              {c.change === "improved" && <Badge tone="success">改善 (错→对)</Badge>}
                              {c.change === "both_wrong" && <Badge tone="neutral">两版均错</Badge>}
                              {(cSide?.is_truncated || cSide?.finish_reason === "length") && (
                                <Badge tone="warning">候选截断 (length)</Badge>
                              )}
                              {(bSide?.is_truncated || bSide?.finish_reason === "length") && (
                                <Badge tone="warning">基线截断</Badge>
                              )}
                            </div>
                          </div>

                          <div className="text-[var(--text-muted)] break-words">
                            <b>问题:</b> {c.prompt || "—"}
                          </div>

                          {/* Side-by-side Baseline vs Candidate final answer & finish_reason */}
                          <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
                            {bSide && (
                              <div className="rounded-[8px] border border-[var(--border)] bg-[var(--surface-subtle)]/60 p-2.5 flex flex-col gap-1">
                                <div className="flex items-center justify-between text-[11px] font-semibold text-[var(--text-sec)]">
                                  <span>基线最终答案</span>
                                  <span className="tabular-mono text-[var(--text-muted)]">
                                    finish={bSide.finish_reason ?? "—"}
                                  </span>
                                </div>
                                <div className="tabular-mono text-[var(--text)] break-words whitespace-pre-wrap">
                                  {bSide.answer_text ? String(bSide.answer_text).slice(0, 600) : "—"}
                                </div>
                              </div>
                            )}
                            {cSide && (
                              <div className="rounded-[8px] border border-[var(--border)] bg-[var(--surface-subtle)]/60 p-2.5 flex flex-col gap-1">
                                <div className="flex items-center justify-between text-[11px] font-semibold text-[var(--text-sec)]">
                                  <span>候选最终答案</span>
                                  <span className="tabular-mono text-[var(--text-muted)]">
                                    finish={cSide.finish_reason ?? "—"}
                                  </span>
                                </div>
                                <div className="tabular-mono text-[var(--text)] break-words whitespace-pre-wrap">
                                  {cSide.answer_text ? String(cSide.answer_text).slice(0, 600) : "—"}
                                </div>
                                {cSide.thinking_snippet && (
                                  <details className="mt-1 text-[11px] text-[var(--text-muted)]">
                                    <summary className="cursor-pointer">查看思考链摘要 (&lt;think&gt;)</summary>
                                    <div className="mt-1 whitespace-pre-wrap break-words">
                                      {String(cSide.thinking_snippet).slice(0, 500)}
                                    </div>
                                  </details>
                                )}
                              </div>
                            )}
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}
              </>
            )}
          </div>
        </SheetContent>
      </Sheet>
    </div>
  );
}
