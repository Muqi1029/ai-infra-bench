import * as React from "react";
import {
  AlertTriangle,
  ArrowDownRight,
  ArrowRight,
  ArrowUpRight,
  BookmarkPlus,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Download,
  Eye,
  Play,
  Plus,
  ShieldCheck,
  Trash2,
  Upload,
  XCircle,
} from "lucide-react";
import type {
  BadcaseDraftResponse,
  BadcaseSuite,
  CompareResponse,
  CorrectnessComparisonItem,
  EvalCasesDoc,
  PlatformInfo,
} from "../types";
import {
  addCasesToBadcaseSuite,
  buildBadcaseDraftFromCase,
  buildBadcaseSuiteExportUrl,
  createBadcaseSuite,
  deleteBadcaseSuite,
  fetchEvalCases,
  listBadcaseSuites,
  submitJobPayload,
} from "../lib/api";
import { cn, fmtPct, shortId } from "../lib/utils";
import { computeSideBySideDiff } from "../lib/textDiff";
import { Button } from "../components/ui/button";
import { Card } from "../components/ui/card";
import { SegmentedControl } from "../components/ui/primitives";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "../components/ui/select";
import { Tabs, TabsList, TabsTrigger } from "../components/ui/tabs";
import { Badge } from "../components/ui/badge";
import {
  ConfirmDialog,
  Sheet,
  SheetContent,
  SheetDescription,
  SheetHeader,
  SheetTitle,
} from "../components/ui/sheet";

interface CorrectnessTabProps {
  compareData: CompareResponse;
  singleExecution: boolean;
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
  singleExecution,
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
  const [diffHighlight, setDiffHighlight] = React.useState(true);

  // Badcase regression suites & "Add to Regression Set" draft flow
  const [badcaseSuites, setBadcaseSuites] = React.useState<BadcaseSuite[]>([]);
  const [deletingSuite, setDeletingSuite] = React.useState<BadcaseSuite | null>(null);
  const [runningSuite, setRunningSuite] = React.useState<string | null>(null);
  const [importing, setImporting] = React.useState(false);
  const [loadingSuites, setLoadingSuites] = React.useState(false);
  const [suiteActionMsg, setSuiteActionMsg] = React.useState<string | null>(null);
  const [suiteActionErr, setSuiteActionErr] = React.useState<string | null>(null);
  const [importOpen, setImportOpen] = React.useState(false);
  const [importName, setImportName] = React.useState("studio-regression");
  const [importYaml, setImportYaml] = React.useState(
    "version: 1\ncases:\n  - case_id: sample-01\n    priority: P0\n    payload:\n      messages:\n        - role: user\n          content: \"只输出 42\"\n      temperature: 0\n    assert:\n      exact: \"42\"\n"
  );
  const [draftOpen, setDraftOpen] = React.useState(false);
  const [draftLoading, setDraftLoading] = React.useState(false);
  const [draftInfo, setDraftInfo] = React.useState<BadcaseDraftResponse | null>(null);
  const [draftJsonText, setDraftJsonText] = React.useState("");
  const [targetSuiteId, setTargetSuiteId] = React.useState<string>("__new__");
  const [newSuiteName, setNewSuiteName] = React.useState("dataset-badcases");
  const [draftSaveErr, setDraftSaveErr] = React.useState<string | null>(null);
  const [draftSaving, setDraftSaving] = React.useState(false);

  const reloadBadcaseSuites = React.useCallback(async () => {
    setLoadingSuites(true);
    try {
      const res = await listBadcaseSuites();
      setBadcaseSuites(res.suites || []);
    } catch (err: any) {
      setSuiteActionErr(err?.message || "加载回归集失败");
    } finally {
      setLoadingSuites(false);
    }
  }, []);

  React.useEffect(() => {
    reloadBadcaseSuites();
  }, [reloadBadcaseSuites]);

  async function openAddToRegressionDraft(sample: any) {
    setDraftOpen(true);
    setDraftLoading(true);
    setDraftSaveErr(null);
    setSuiteActionMsg(null);
    try {
      const candSide = sample?.candidate;
      const baseSide = sample?.baseline;
      const rawCase: Record<string, unknown> = {
        case_id: sample?.case_id || sample?.question_id || `sample-${sample?.index ?? 0}`,
        prompt: sample?.prompt ?? sample?.question ?? null,
        payload: sample?.payload ?? null,
        gold: sample?.gold ?? sample?.reference ?? null,
        baseline_prediction: baseSide?.answer_text ?? sample?.baseline_prediction ?? null,
        prediction: candSide?.answer_text ?? sample?.prediction ?? null,
      };
      const res = await buildBadcaseDraftFromCase({
        eval_id: activeCandEvalId || evalDoc?.eval_id || null,
        case_id: String(rawCase.case_id),
        raw_case: rawCase,
      });
      setDraftInfo(res);
      setDraftJsonText(JSON.stringify(res.draft, null, 2));
      if (badcaseSuites.length > 0 && targetSuiteId === "__new__") {
        setTargetSuiteId(badcaseSuites[0].suite_id);
      }
    } catch (err: any) {
      setDraftSaveErr(err?.message || "生成 Badcase 草稿失败");
    } finally {
      setDraftLoading(false);
    }
  }

  async function handleSaveDraftToSuite() {
    setDraftSaving(true);
    setDraftSaveErr(null);
    try {
      const parsed = JSON.parse(draftJsonText);
      if (targetSuiteId === "__new__") {
        const created = await createBadcaseSuite({
          name: newSuiteName.trim() || "studio-regression",
          cases: [parsed],
        });
        setTargetSuiteId(created.suite_id);
        setSuiteActionMsg(`已新建回归集「${created.name}」并加入用例 ${parsed.case_id}`);
      } else {
        const res = await addCasesToBadcaseSuite(targetSuiteId, [parsed]);
        setSuiteActionMsg(
          `已写入回归集「${res.suite.name}」（新增 ${res.added_case_ids.length} / 更新 ${res.updated_case_ids.length}）`
        );
      }
      setDraftOpen(false);
      await reloadBadcaseSuites();
    } catch (err: any) {
      setDraftSaveErr(err?.message || "保存回归用例失败");
    } finally {
      setDraftSaving(false);
    }
  }

  async function handleImportSuite() {
    if (importing) return;
    setImporting(true);
    setSuiteActionErr(null);
    setSuiteActionMsg(null);
    try {
      const created = await createBadcaseSuite({
        name: importName.trim() || "imported-badcases",
        badcase_yaml: importYaml,
      });
      setImportOpen(false);
      setSuiteActionMsg(`已导入回归集「${created.name}」(${created.cases_count} 条用例)`);
      await reloadBadcaseSuites();
    } catch (err: any) {
      setSuiteActionErr(err?.message || "导入失败");
    } finally {
      setImporting(false);
    }
  }

  async function handleRunBadcaseSuite(suite: BadcaseSuite) {
    setSuiteActionErr(null);
    setSuiteActionMsg(null);
    const targetSessionId =
      compareData.candidate_session_id || compareData.baseline_session_id;
    if (!targetSessionId) {
      setSuiteActionErr("当前无可用目标会话");
      return;
    }
    if (runningSuite) return;
    setRunningSuite(suite.suite_id);
    try {
      const job = await submitJobPayload({
        job_type: "badcase",
        session_id: targetSessionId,
        params: {
          suite_id: suite.suite_id,
          name: suite.name,
          repeat: 1,
          max_concurrency: 1,
        },
      });
      setSuiteActionMsg(`已提交 Badcase 回归任务 ${shortId(job.job_id)}，请在任务进度中查看执行结果。`);
    } catch (err: any) {
      setSuiteActionErr(err?.message || "提交回归任务失败");
    } finally {
      setRunningSuite(null);
    }
  }

  const reqSeqRef = React.useRef(0);
  const abortRef = React.useRef<AbortController | null>(null);

  const items = compareData.correctness || [];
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
      singleExecution ? null : initialInspect.baseEvalId ?? matchItem?.baseline_eval_id ?? null,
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

  const renderRegressionSuitesSection = () => (
    <div className="border border-[var(--border)] rounded-[12px] bg-[var(--surface)] overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 border-b border-[var(--border)] bg-[var(--surface-subtle)]/50">
        <div>
          <h3 className="text-[13.5px] font-bold text-[var(--text)] m-0">
            Badcase 回归集管理
          </h3>
          <p className="text-[12px] text-[var(--text-muted)] m-0 mt-0.5">
            可从样本明细添加用例，或导入 YAML。共享 Studio 不支持自定义 Python 检查器。
          </p>
        </div>
        <div className="flex items-center gap-2">
          <Button variant="secondary" size="sm" onClick={() => setImportOpen((v) => !v)}>
            <Upload className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
            <span>导入 YAML</span>
          </Button>
        </div>
      </div>

      {suiteActionErr && (
        <div role="alert" className="mx-4 mt-3 rounded-[8px] border border-[var(--crimson)] bg-[var(--crimson-soft)] px-3 py-2 text-xs text-[var(--crimson)]">
          {suiteActionErr}
        </div>
      )}
      {suiteActionMsg && (
        <div className="mx-4 mt-3 rounded-[8px] border border-[var(--emerald)] bg-[var(--emerald-soft)] px-3 py-2 text-xs text-[var(--emerald)]">
          {suiteActionMsg}
        </div>
      )}

      {importOpen && (
        <div className="p-4 border-b border-[var(--border)] bg-[var(--surface-subtle)]/40 flex flex-col gap-2.5 text-xs">
          <div className="flex flex-wrap items-center gap-2">
            <label className="font-semibold text-[var(--text-sec)]" htmlFor="bc-import-name">
              名称
            </label>
            <input
              id="bc-import-name"
              value={importName}
              onChange={(e) => setImportName(e.target.value)}
              className="px-2.5 py-1.5 rounded-[8px] border border-[var(--control-border)] bg-[var(--surface)] text-[var(--text)] text-xs"
            />
          </div>
          <textarea
            rows={7}
            aria-label="回归集 YAML 内容"
            value={importYaml}
            onChange={(e) => setImportYaml(e.target.value)}
            className="w-full p-2.5 rounded-[8px] border border-[var(--control-border)] bg-[var(--surface)] text-[var(--text)] font-mono text-[11.5px]"
          />
          <div className="flex items-center justify-end gap-2">
            <Button variant="secondary" size="sm" onClick={() => setImportOpen(false)}>
              取消
            </Button>
            <Button variant="primary" size="sm" loading={importing} onClick={handleImportSuite}>
              <Plus className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
              <span>确认导入</span>
            </Button>
          </div>
        </div>
      )}

      {loadingSuites ? (
        <div className="p-4 text-xs text-[var(--text-muted)]">正在加载回归集...</div>
      ) : badcaseSuites.length === 0 ? (
        <div className="p-4 text-xs text-[var(--text-muted)]">
          暂无已保存的回归集。
        </div>
      ) : (
        <div className="divide-y divide-[var(--border)]">
          {badcaseSuites.map((suite) => (
            <div
              key={suite.suite_id}
              className="px-4 py-3 flex flex-wrap items-center justify-between gap-3 text-xs hover:bg-[var(--surface-subtle)]/40"
            >
              <div>
                <div className="flex flex-wrap items-center gap-2">
                  <span className="font-bold text-[var(--text)]">{suite.name}</span>
                  <span className="tabular-mono text-[11px] text-[var(--text-muted)]">
                    {suite.suite_id}
                  </span>
                  <Badge tone="neutral" className="tabular-mono">
                    {suite.cases_count} 用例
                  </Badge>
                  <Badge tone="brand" className="tabular-mono">
                    必测: {(suite.required_priorities || ["P0"]).join(",")}
                  </Badge>
                </div>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <Button asChild variant="secondary" size="sm">
                  <a href={buildBadcaseSuiteExportUrl(suite.suite_id)} download={`${suite.suite_id}.yaml`}>
                    <Download className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                    <span>导出 YAML</span>
                  </a>
                </Button>
                <Button variant="secondary" size="sm" loading={runningSuite === suite.suite_id}
                  disabled={!!runningSuite} onClick={() => handleRunBadcaseSuite(suite)}>
                  <Play className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                  <span>在当前会话复跑</span>
                </Button>
                <Button
                  variant="danger"
                  size="sm"
                  onClick={() => setDeletingSuite(suite)}
                >
                  <Trash2 className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                  <span>删除</span>
                </Button>
              </div>
            </div>
          ))}
        </div>
      )}
      <ConfirmDialog open={!!deletingSuite} onOpenChange={(open) => { if (!open) setDeletingSuite(null); }}
        title={`删除回归集「${deletingSuite?.name || ""}」？`} description="删除后无法恢复此回归集。"
        onConfirm={async () => {
          if (!deletingSuite) return;
          await deleteBadcaseSuite(deletingSuite.suite_id);
          setSuiteActionMsg("已删除回归集「" + deletingSuite.name + "」。");
          setSuiteActionErr(null);
          await reloadBadcaseSuites();
        }} />
    </div>
  );

  if (!items.length) {
    return (
      <div className="flex flex-col gap-5">
        <div className="rounded-[12px] border border-dashed border-[var(--control-border)] bg-[var(--surface)] px-6 py-12 text-center">
          <div className="mx-auto mb-3 flex h-10 w-10 items-center justify-center rounded-[10px] bg-[var(--surface-subtle)] text-[var(--brand)]">
            <ShieldCheck className="w-5 h-5" strokeWidth={1.75} aria-hidden="true" />
          </div>
          <h3 className="text-sm font-bold text-[var(--text)] m-0">
            当前所选会话暂无正确性评测记录
          </h3>
          <p className="text-[13px] text-[var(--text-muted)] max-w-lg mx-auto mt-1.5 mb-4">
            完成数据集、Badcase、Logits 或 Hidden States 评测后，可以在这里查看结论和逐条明细。
          </p>
          <Button variant="primary" size="sm" onClick={onJumpToLaunch}>
            <Play className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
            <span>去发起正确性评测</span>
          </Button>
        </div>
        {renderRegressionSuitesSection()}
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-5">
      <Card className="overflow-hidden">
        <div className="px-5 py-3.5 border-b border-[var(--border)] flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 id="corr-table-heading" className="text-sm font-bold m-0 text-[var(--text)]">
              {singleExecution ? "正确性评测结果" : "正确性对比结果"}
            </h3>
            {!singleExecution && (
              <p className="mt-1 text-xs text-[var(--text-muted)]">点击变化题数查看对应样本。</p>
            )}
          </div>
          {platformInfo.capabilities?.eval_hidden_states === false && (
            <Badge tone="warning">未安装 numpy：Hidden States 不可用</Badge>
          )}
        </div>

        <div tabIndex={0} role="region" aria-labelledby="corr-table-heading" className="overflow-x-auto">
          <table data-single={singleExecution} className="compare-evals w-full border-collapse text-[13px] tabular-nums whitespace-nowrap">
            <thead className="bg-[var(--surface-subtle)] text-[var(--text-muted)] text-[11px] uppercase tracking-wider border-b border-[var(--border)]">
              <tr>
                <th scope="col" className="py-2.5 pl-4 pr-3 text-left font-semibold">评测套件 / 类型</th>
                <th scope="col" className="py-2.5 px-2.5 text-right font-semibold">基线 A</th>
                <th scope="col" className="py-2.5 px-2.5 text-right font-semibold">{singleExecution ? "实测值" : "候选 B"}</th>
                <th scope="col" className="py-2.5 px-2.5 text-right font-semibold">{singleExecution ? "样本 / 误差" : "差值 / 误差"}</th>
                <th scope="col" className="py-2.5 px-3 text-left font-semibold">{singleExecution ? "样本详情" : "样本变化"}</th>
                <th scope="col" className="py-2.5 px-2.5 text-left font-semibold">判定</th>
                <th scope="col" className="py-2.5 pl-2.5 pr-4 text-right font-semibold">明细</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border)]">
              {items.map((item, idx) => {
                const targetEvalId = item.candidate_eval_id || item.baseline_eval_id;
                const isDs = item.eval_type === "dataset";
                const isBc = item.eval_type === "badcase";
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
                        {singleExecution ? shortId(targetEvalId) : (
                          <span className="inline-flex flex-wrap gap-x-2">
                            <span>A {shortId(item.baseline_eval_id)}</span>
                            <span>B {shortId(item.candidate_eval_id)}</span>
                          </span>
                        )}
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
                      {isDs || isBc ? (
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
                      {isDs || isBc ? (
                        <div>
                          <div>{fmtPct(item.candidate_accuracy)}</div>
                          {!singleExecution && item.candidate_total != null && (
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
                      {singleExecution && (isDs || isBc) ? (
                        item.candidate_total != null ? item.candidate_total + " 题" : "—"
                      ) : isBc ? (
                        item.baseline_accuracy != null && item.candidate_accuracy != null ? (
                          <span
                            className={cn(
                              "font-semibold",
                              item.candidate_accuracy - item.baseline_accuracy > 0
                                ? "text-[var(--emerald)]"
                                : item.candidate_accuracy - item.baseline_accuracy < 0
                                ? "text-[var(--crimson)]"
                                : "text-[var(--text-muted)]"
                            )}
                          >
                            {item.candidate_accuracy - item.baseline_accuracy > 0 ? "+" : ""}
                            {((item.candidate_accuracy - item.baseline_accuracy) * 100).toFixed(1)} pp
                          </span>
                        ) : (
                          <span className="text-[var(--text-muted)]">—</span>
                        )
                      ) : isDs ? (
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
                      {isBc ? (
                        <div className="flex flex-wrap items-center gap-1.5 text-[11.5px]">
                          <Badge
                            tone={(item.required_failures?.length || 0) > 0 ? "danger" : "success"}
                            className="tabular-mono"
                          >
                            P0失败 {item.required_failures?.length || 0}
                          </Badge>
                          <Badge
                            tone={(item.non_required_regressions?.length || 0) > 0 ? "warning" : "neutral"}
                            className="tabular-mono"
                          >
                            非必测退化 {item.non_required_regressions?.length || 0}
                          </Badge>
                        </div>
                      ) : isDs && targetEvalId ? (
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
      </Card>

      {renderRegressionSuitesSection()}

      {/* Right Slide-Over Drawer: Full Backend-Filtered Paginated Inspector */}
      <Sheet
        open={drawerOpen}
        onOpenChange={(open) => {
          setDrawerOpen(open);
          if (!open) onSyncUrlEval(null, null);
        }}
      >
        <SheetContent className="max-w-3xl">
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
            ) : evalDoc.eval_type === "badcase" ? (
              <div className="flex flex-col gap-3">
                <div className="rounded-[10px] border border-[var(--border)] bg-[var(--surface-subtle)] p-3 text-xs tabular-mono flex flex-wrap gap-4">
                  <span><b>总尝试:</b> {evalDoc.summary?.counts?.total_attempts ?? evalDoc.total ?? 0}</span>
                  <span><b>通过:</b> {evalDoc.summary?.counts?.passed_attempts ?? "—"}</span>
                  <span><b>失败:</b> {evalDoc.summary?.counts?.failed_attempts ?? "—"}</span>
                  <span><b>请求错:</b> {evalDoc.summary?.counts?.request_errors ?? 0}</span>
                  <span><b>无法验证:</b> {evalDoc.summary?.counts?.unverifiable_attempts ?? 0}</span>
                </div>
                <div className="divide-y divide-[var(--border)] border border-[var(--border)] rounded-[10px]">
                  {(evalDoc.cases || []).map((c: any, idx: number) => (
                    <div key={`${c.case_id}-${c.round}-${c.attempt}-${idx}`} className="p-3 text-xs flex flex-col gap-2">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex items-center gap-2">
                          <span className="font-bold tabular-mono text-[var(--text)]">{c.case_id}</span>
                          <Badge tone="neutral" className="tabular-mono">{c.priority}</Badge>
                          <Badge tone={c.passed === true ? "success" : c.passed === false ? "danger" : "warning"}>
                            {c.passed === true ? "PASS" : c.passed === false ? c.failure_type || "FAIL" : c.failure_type || "UNVERIFIABLE"}
                          </Badge>
                        </div>
                        <Button variant="secondary" size="sm" onClick={() => openAddToRegressionDraft(c)}>
                          <BookmarkPlus className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                          <span>加入回归集</span>
                        </Button>
                      </div>
                      {Array.isArray(c.rules) && c.rules.length > 0 && (
                        <div className="flex flex-col gap-1 pl-2 border-l-2 border-[var(--border)]">
                          {c.rules.map((r: any, rIdx: number) => (
                            <div key={rIdx} className="tabular-mono text-[11px] text-[var(--text-sec)]">
                              <b>{r.rule}</b> [{r.passed === true ? "PASS" : r.passed === false ? "FAIL" : "N/A"}] · expected={String(r.expected)} · actual={String(r.actual)}
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              </div>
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

                <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-[var(--text-muted)] tabular-mono">
                  <span>
                    当前筛选共匹配 {evalDoc.total ?? 0} 条（第 {pageIdx + 1} 页，每页 {PAGE_LIMIT} 条）
                  </span>
                  <div className="flex flex-wrap items-center gap-2">
                    {activeBaseEvalId && (
                      <SegmentedControl
                        ariaLabel="样本对比视图模式"
                        value={diffHighlight ? "diff" : "raw"}
                        onChange={(v) => setDiffHighlight(v === "diff")}
                        options={[
                          { value: "diff", label: "差异高亮" },
                          { value: "raw", label: "原始全文" },
                        ]}
                      />
                    )}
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
                </div>

                {!evalDoc.cases?.length ? (
                  <div className="py-10 text-center text-xs text-[var(--text-muted)]">
                    当前筛选条件下无匹配样本
                  </div>
                ) : (
                  <div className="divide-y divide-[var(--border)] border border-[var(--border)] rounded-xl overflow-hidden">
                    {evalDoc.cases.map((c: any, idx: number) => {
                      const bSide = c.baseline;
                      const cSide = c.candidate;
                      const bText = bSide?.answer_text ? String(bSide.answer_text).slice(0, 600) : "";
                      const cText = cSide?.answer_text ? String(cSide.answer_text).slice(0, 600) : "";
                      const diffRes =
                        bSide && cSide && (bText || cText)
                          ? computeSideBySideDiff(bText, cText)
                          : null;
                      return (
                        <div key={`${c.sample_id || c.index}-${c.round || 1}-${idx}`} className="p-3.5 text-xs flex flex-col gap-2">
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <div className="flex flex-wrap items-center gap-2">
                              <strong className="tabular-mono text-[var(--text)]">
                                #{c.index ?? idx}
                                {c.round && c.round > 1 ? ` · R${c.round}` : ""} · 期望答案:{" "}
                                {c.expected != null ? String(c.expected) : "—"}
                              </strong>
                              {diffRes && (
                                <span className="font-mono text-[11px] text-[var(--ink-muted)]">
                                  相似度 {diffRes.similarityPct}%
                                </span>
                              )}
                            </div>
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
                              <Button
                                variant="secondary"
                                size="sm"
                                onClick={() => openAddToRegressionDraft(c)}
                              >
                                <BookmarkPlus className="w-3.5 h-3.5" strokeWidth={1.75} aria-hidden="true" />
                                <span>加入回归集</span>
                              </Button>
                            </div>
                          </div>

                          <div className="text-[var(--text-muted)] break-words">
                            <b>问题:</b> {c.prompt || "—"}
                          </div>

                          {/* Side-by-side Baseline vs Candidate final answer with word-level diff */}
                          <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
                            {bSide && (
                              <div className="rounded-xl border border-[var(--border)] bg-[var(--surface-subtle)]/55 p-3 flex flex-col gap-1">
                                <div className="flex items-center justify-between text-[11px] font-semibold text-[var(--text-sec)]">
                                  <span>基线最终答案</span>
                                  <span className="tabular-mono text-[var(--text-muted)]">
                                    finish={bSide.finish_reason ?? "—"}
                                  </span>
                                </div>
                                <pre className="m-0 font-mono text-[11.5px] leading-relaxed text-[var(--ink-secondary)] break-words whitespace-pre-wrap">
                                  {diffHighlight && diffRes
                                    ? diffRes.baselineSegments.map((seg, si) => (
                                        <span
                                          key={si}
                                          className={cn(
                                            seg.kind === "removed" &&
                                              "rounded-xs bg-[var(--danger-soft)] text-[var(--danger)] underline decoration-[var(--danger)]/50"
                                          )}
                                        >
                                          {seg.text}
                                        </span>
                                      ))
                                    : bText || "—"}
                                </pre>
                              </div>
                            )}
                            {cSide && (
                              <div className="rounded-xl border border-[var(--border)] bg-[var(--surface-subtle)]/55 p-3 flex flex-col gap-1">
                                <div className="flex items-center justify-between text-[11px] font-semibold text-[var(--text-sec)]">
                                  <span>候选最终答案</span>
                                  <span className="tabular-mono text-[var(--text-muted)]">
                                    finish={cSide.finish_reason ?? "—"}
                                  </span>
                                </div>
                                <pre className="m-0 font-mono text-[11.5px] leading-relaxed text-[var(--ink)] break-words whitespace-pre-wrap">
                                  {diffHighlight && diffRes
                                    ? diffRes.candidateSegments.map((seg, si) => (
                                        <span
                                          key={si}
                                          className={cn(
                                            seg.kind === "added" &&
                                              "rounded-xs bg-[var(--nominal-soft)] text-[var(--nominal)] font-medium"
                                          )}
                                        >
                                          {seg.text}
                                        </span>
                                      ))
                                    : cText || "—"}
                                </pre>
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

      {/* Slide-Over Sheet: Edit & Redact Badcase Draft before Saving */}
      <Sheet open={draftOpen} onOpenChange={setDraftOpen}>
        <SheetContent className="max-w-2xl">
          <SheetHeader>
            <SheetTitle>加入回归集（脱敏预览与规则确认）</SheetTitle>
            <SheetDescription>
              保存前自动脱敏密钥与凭据；不会自动把基线输出设为预期正确答案，请确认 assert 规则后保存。
            </SheetDescription>
          </SheetHeader>
          <div className="p-5 flex-1 overflow-y-auto flex flex-col gap-3 text-xs">
            {draftLoading ? (
              <div className="py-8 text-center text-[var(--text-muted)]">正在生成脱敏草稿...</div>
            ) : (
              <>
                {draftInfo?.missing_request_body && (
                  <div className="rounded-[8px] border border-[var(--amber)] bg-[var(--amber-soft)] px-3 py-2 text-[var(--amber)] flex items-center gap-2">
                    <AlertTriangle className="w-4 h-4 shrink-0" strokeWidth={1.75} aria-hidden="true" />
                    <span>{draftInfo.missing_request_warning || "历史数据缺少完整请求正文，请手动补充 payload 或关联原始文件。"}</span>
                  </div>
                )}
                {draftInfo?.notice && (
                  <div className="rounded-[8px] border border-[var(--border)] bg-[var(--surface-subtle)] px-3 py-2 text-[var(--text-sec)]">
                    {draftInfo.notice}
                  </div>
                )}
                {draftInfo?.baseline_output_preview && (
                  <div className="rounded-[8px] border border-[var(--border)] bg-[var(--surface-subtle)]/50 px-3 py-2">
                    <div className="font-semibold text-[var(--text-sec)] mb-1">
                      基线参考输出（仅供查看，未写入 assert）
                    </div>
                    <div className="tabular-mono whitespace-pre-wrap break-words text-[var(--text-muted)]">
                      {draftInfo.baseline_output_preview}
                    </div>
                  </div>
                )}

                <div className="flex flex-wrap items-center gap-2">
                  <label className="font-semibold text-[var(--text-sec)]" htmlFor="bc-target-suite">
                    目标回归集
                  </label>
                  <select
                    id="bc-target-suite"
                    value={targetSuiteId}
                    onChange={(e) => setTargetSuiteId(e.target.value)}
                    className="px-2.5 py-1.5 rounded-[8px] border border-[var(--control-border)] bg-[var(--surface)] text-[var(--text)] text-xs"
                  >
                    <option value="__new__">+ 新建回归集</option>
                    {badcaseSuites.map((s) => (
                      <option key={s.suite_id} value={s.suite_id}>
                        {s.name} ({s.cases_count} 用例)
                      </option>
                    ))}
                  </select>
                  {targetSuiteId === "__new__" && (
                    <input
                      value={newSuiteName}
                      onChange={(e) => setNewSuiteName(e.target.value)}
                      placeholder="新回归集名称"
                      className="px-2.5 py-1.5 rounded-[8px] border border-[var(--control-border)] bg-[var(--surface)] text-[var(--text)] text-xs"
                    />
                  )}
                </div>

                <div>
                  <div className="font-semibold text-[var(--text-sec)] mb-1">
                    用例 JSON 草稿（可编辑）
                  </div>
                  <textarea
                    rows={14}
                    value={draftJsonText}
                    onChange={(e) => setDraftJsonText(e.target.value)}
                    className="w-full p-2.5 rounded-[8px] border border-[var(--control-border)] bg-[var(--surface)] text-[var(--text)] font-mono text-[11.5px]"
                  />
                </div>

                {draftSaveErr && (
                  <div role="alert" className="rounded-[8px] border border-[var(--crimson)] bg-[var(--crimson-soft)] px-3 py-2 text-[var(--crimson)]">
                    {draftSaveErr}
                  </div>
                )}

                <div className="flex items-center justify-end gap-2 pt-2">
                  <Button variant="secondary" size="sm" onClick={() => setDraftOpen(false)}>
                    取消
                  </Button>
                  <Button variant="primary" size="sm" disabled={draftSaving} onClick={handleSaveDraftToSuite}>
                    <span>{draftSaving ? "保存中..." : "保存到回归集"}</span>
                  </Button>
                </div>
              </>
            )}
          </div>
        </SheetContent>
      </Sheet>
    </div>
  );
}
