import { useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowRight,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Code2,
  Copy,
  MessageSquareCode,
  Sparkles,
  X,
} from 'lucide-react';
import {
  BONUS_QUERY_TIMING_ROWS,
  CODE_REVIEW_MODULES,
  MISCLASSIFIED_MARGIN_ROWS,
  PIPELINE_REVIEW_OVERVIEW,
  QUERY_PIPELINE_TRACE_STEPS,
  TOY_TFIDF_TRACE_STEPS,
  type CodeReviewModule,
  type CodeReviewModuleId,
} from '../data/codeReviewData';
import type { DeepLinkIntent, NavigatePageFn, PageId, PageSubTarget } from '../data/navigationData';

interface CodeReviewExplorerProps {
  onNavigate?: NavigatePageFn;
  deepLinkIntent?: DeepLinkIntent | null;
}

interface ModuleDeepLink {
  label: string;
  page: PageId;
  subTarget?: PageSubTarget;
}

const MODULE_DEEP_LINKS: Record<CodeReviewModuleId, ModuleDeepLink[]> = {
  m1: [{ label: '02 아키텍처 파이프라인', page: 'architecture' }],
  m2: [
    { label: '03 TF-IDF 수학 원리', page: 'math' },
    { label: '04 TF-IDF 시뮬레이터 체험', page: 'simulator' },
  ],
  m3: [
    { label: '04 시뮬레이터로 검증', page: 'simulator' },
    { label: '05 검색 노드 그래프', page: 'node-graph', subTarget: 'search' },
  ],
  m4: [
    { label: '05 분류 노드 그래프', page: 'node-graph', subTarget: 'classify' },
    { label: '07 오분류 5건 실측', page: 'benchmarks', subTarget: 'misclassified' },
  ],
  bonus: [
    { label: '07 역색인·BM25 실측', page: 'benchmarks', subTarget: 'tf-bm25' },
    { label: '08 BM25 포화 심화', page: 'engineering', subTarget: 'scaling' },
  ],
};

interface HighlightSelection {
  blockId: string;
  range: [number, number];
  label: string;
}

const PYTHON_KEYWORDS = new Set([
  'import',
  'from',
  'class',
  'def',
  'return',
  'if',
  'elif',
  'else',
  'for',
  'in',
  'not',
  'and',
  'or',
  'is',
  'None',
  'True',
  'False',
  'raise',
  'assert',
  'with',
  'as',
  'continue',
  'pass',
]);

const PYTHON_BUILTINS = new Set([
  'self',
  'cls',
  'len',
  'list',
  'set',
  'dict',
  'frozenset',
  'sorted',
  'enumerate',
  'range',
  'zip',
  'int',
  'float',
  'sum',
  'max',
  'isinstance',
  'ValueError',
  'TypeError',
]);

function splitInlineComment(line: string): { codePart: string; commentPart: string } {
  let inSingle = false;
  let inDouble = false;
  let escaped = false;

  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (escaped) {
      escaped = false;
      continue;
    }
    if (ch === '\\') {
      escaped = true;
      continue;
    }
    if (ch === "'" && !inDouble) {
      inSingle = !inSingle;
      continue;
    }
    if (ch === '"' && !inSingle) {
      inDouble = !inDouble;
      continue;
    }
    if (ch === '#' && !inSingle && !inDouble) {
      return {
        codePart: line.slice(0, i),
        commentPart: line.slice(i),
      };
    }
  }
  return { codePart: line, commentPart: '' };
}

interface TokenSpan {
  text: string;
  tone: 'plain' | 'keyword' | 'builtin' | 'string' | 'number' | 'numpy' | 'decorator' | 'operator';
}

function tokenizePythonLine(codePart: string): TokenSpan[] {
  const spans: TokenSpan[] = [];
  const trimmed = codePart.trimStart();
  if (trimmed.startsWith('"""') || trimmed.startsWith("'''")) {
    return [{ text: codePart, tone: 'string' }];
  }

  let i = 0;
  const len = codePart.length;

  const push = (text: string, tone: TokenSpan['tone']) => {
    if (!text) return;
    const last = spans[spans.length - 1];
    if (last && last.tone === tone) {
      last.text += text;
    } else {
      spans.push({ text, tone });
    }
  };

  while (i < len) {
    const ch = codePart[i];

    // Decorator
    if (ch === '@' && codePart.slice(0, i).trim() === '') {
      const start = i;
      i += 1;
      while (i < len && /[A-Za-z0-9_.]/.test(codePart[i])) i += 1;
      push(codePart.slice(start, i), 'decorator');
      continue;
    }

    // Matrix multiplication operator @
    if (ch === '@') {
      push('@', 'operator');
      i += 1;
      continue;
    }

    // String literals (including r"...", f"...")
    if (
      ch === '"' ||
      ch === "'" ||
      ((ch === 'r' || ch === 'f' || ch === 'u' || ch === 'b') &&
        i + 1 < len &&
        (codePart[i + 1] === '"' || codePart[i + 1] === "'"))
    ) {
      const start = i;
      if (ch !== '"' && ch !== "'") i += 1;
      const quote = codePart[i];
      i += 1;
      let esc = false;
      while (i < len) {
        const c = codePart[i];
        i += 1;
        if (esc) {
          esc = false;
          continue;
        }
        if (c === '\\') {
          esc = true;
          continue;
        }
        if (c === quote) break;
      }
      push(codePart.slice(start, i), 'string');
      continue;
    }

    // Numbers
    if (/[0-9]/.test(ch)) {
      const start = i;
      while (i < len && /[0-9._eE+-]/.test(codePart[i])) {
        if ((codePart[i] === '+' || codePart[i] === '-') && i > start && !/[eE]/.test(codePart[i - 1])) {
          break;
        }
        i += 1;
      }
      push(codePart.slice(start, i), 'number');
      continue;
    }

    // Identifiers
    if (/[A-Za-z_]/.test(ch)) {
      const start = i;
      while (i < len && /[A-Za-z0-9_]/.test(codePart[i])) i += 1;
      const word = codePart.slice(start, i);
      if (PYTHON_KEYWORDS.has(word)) {
        push(word, 'keyword');
      } else if (word === 'np') {
        push(word, 'numpy');
      } else if (PYTHON_BUILTINS.has(word)) {
        push(word, 'builtin');
      } else {
        push(word, 'plain');
      }
      continue;
    }

    push(ch, 'plain');
    i += 1;
  }

  return spans;
}

function getToneClass(tone: TokenSpan['tone']): string {
  switch (tone) {
    case 'keyword':
      return 'text-sky-400 font-medium';
    case 'builtin':
      return 'text-emerald-300';
    case 'numpy':
      return 'text-amber-300 font-semibold';
    case 'string':
      return 'text-emerald-200/90';
    case 'number':
      return 'text-amber-200';
    case 'decorator':
      return 'text-violet-300';
    case 'operator':
      return 'text-amber-300 font-bold';
    default:
      return 'text-slate-200';
  }
}

export function CodeReviewExplorer({ onNavigate, deepLinkIntent }: CodeReviewExplorerProps) {
  const [activeModuleId, setActiveModuleId] = useState<CodeReviewModuleId>('m2');
  const [activeBlockId, setActiveBlockId] = useState<string>('m2-vectorizer');
  const [highlight, setHighlight] = useState<HighlightSelection | null>(null);
  const [showComments, setShowComments] = useState(true);
  const [wrapLines, setWrapLines] = useState(false);
  const [copied, setCopied] = useState(false);
  const [showOverview, setShowOverview] = useState(false);
  const [showModuleMeta, setShowModuleMeta] = useState(false);
  const [reviewTab, setReviewTab] = useState<'methods' | 'points'>('methods');

  // Module-specific interactive walkthrough states
  const [toyStepIdx, setToyStepIdx] = useState(0);
  const [queryStepIdx, setQueryStepIdx] = useState(0);

  const codeContainerRef = useRef<HTMLDivElement | null>(null);

  const activeModule: CodeReviewModule = useMemo(
    () => CODE_REVIEW_MODULES.find((m) => m.id === activeModuleId) ?? CODE_REVIEW_MODULES[1],
    [activeModuleId]
  );

  const activeBlock = useMemo(
    () => activeModule.blocks.find((b) => b.id === activeBlockId) ?? activeModule.blocks[0],
    [activeModule, activeBlockId]
  );

  // Switch active module ONLY when explicitly navigated via deep link (preserving comments/wrap/tab state)
  useEffect(() => {
    if (!deepLinkIntent || deepLinkIntent.page !== 'code-review') return;
    const target = deepLinkIntent.subTarget;
    if (
      target === 'm1' ||
      target === 'm2' ||
      target === 'm3' ||
      target === 'm4' ||
      target === 'bonus'
    ) {
      const nextModule = CODE_REVIEW_MODULES.find((m) => m.id === target);
      if (nextModule) {
        setActiveModuleId(target);
        setActiveBlockId(nextModule.blocks[0].id);
        setHighlight(null);
        setCopied(false);
      }
    }
  }, [deepLinkIntent]);

  const handleSelectModule = (moduleId: CodeReviewModuleId) => {
    const nextModule = CODE_REVIEW_MODULES.find((m) => m.id === moduleId) ?? CODE_REVIEW_MODULES[0];
    setActiveModuleId(moduleId);
    setActiveBlockId(nextModule.blocks[0].id);
    setHighlight(null);
    setShowModuleMeta(false);
    setCopied(false);
  };

  const handleHighlightLines = (blockId: string, range: [number, number], label: string) => {
    setActiveBlockId(blockId);
    setHighlight({ blockId, range, label });
    setCopied(false);
  };

  // Smoothly scroll highlighted code line into view (both viewport and code box)
  useEffect(() => {
    if (!highlight || highlight.blockId !== activeBlock.id) return;
    const container = codeContainerRef.current;
    if (!container) return;
    const lineEl = container.querySelector<HTMLElement>(`[data-line="${highlight.range[0]}"]`);
    if (lineEl) {
      lineEl.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }
  }, [highlight, activeBlock.id]);

  const codeLines = useMemo(() => activeBlock.code.split('\n'), [activeBlock.code]);

  const handleCopyCode = async () => {
    try {
      const textToCopy = showComments
        ? activeBlock.code
        : codeLines
            .map((line) => {
              const { codePart } = splitInlineComment(line);
              return codePart.trimEnd();
            })
            .filter((line, idx) => line !== '' || codeLines[idx].trim() === '')
            .join('\n');
      await navigator.clipboard.writeText(textToCopy);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1600);
    } catch {
      // Clipboard unavailable in restricted context
    }
  };

  const activeHighlightMatchesBlock =
    highlight && highlight.blockId === activeBlock.id ? highlight : null;

  return (
    <div className="min-h-[calc(100vh-4rem)] bg-[#090E1A] pb-16 pt-4 text-slate-100">
      <div className="mx-auto max-w-[1360px] px-6">
        {/* Compact Workspace Header (single row on desktop) */}
        <div className="flex flex-wrap items-center justify-between gap-x-6 gap-y-2 border-b border-slate-800/80 pb-3">
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
            <span className="font-mono text-xs font-medium text-sky-400 whitespace-nowrap shrink-0">
              06 / 08 · 구현 분석
            </span>

            <span aria-hidden="true" className="text-slate-700">/</span>

            <h1 className="text-base font-bold tracking-tight text-slate-100 sm:text-lg whitespace-nowrap">
              NumPy 코드 리뷰
            </h1>

            <div className="hidden lg:flex items-center gap-x-2 text-[11px] text-slate-400">
              <span aria-hidden="true" className="text-slate-700">·</span>
              <span className="font-mono text-slate-300">A4_1_mission.ipynb</span>
              <span aria-hidden="true" className="text-slate-700">·</span>
              <span className="font-mono tabular-nums">Python 3.14.7</span>
              <span aria-hidden="true" className="text-slate-700">·</span>
              <span className="font-mono tabular-nums">NumPy 2.5.4</span>
              <span aria-hidden="true" className="text-slate-700">·</span>
              <span className="font-mono tabular-nums">SEED=42</span>
            </div>
          </div>

          <button
            type="button"
            onClick={() => setShowOverview((prev) => !prev)}
            aria-expanded={showOverview}
            className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-md border border-slate-700/90 bg-[#111827] px-3 py-1.5 text-xs font-medium text-slate-200 hover:border-sky-500/50 hover:text-sky-200 transition-colors cursor-pointer"
          >
            <Sparkles className="h-3.5 w-3.5 text-sky-400" aria-hidden="true" />
            <span>5단계 파이프라인 요약</span>
            <ChevronDown
              className={`h-3.5 w-3.5 text-slate-400 transition-transform duration-200 ${
                showOverview ? 'rotate-180' : ''
              }`}
              aria-hidden="true"
            />
          </button>
        </div>

        {/* Collapsible 5-Stage Pipeline Quick Review Drawer */}
        {showOverview && (
          <section
            aria-label="전체 파이프라인 복습 요약"
            className="mt-3 rounded-xl border border-slate-800 bg-[#0E1525] p-4"
          >
            <div className="flex flex-wrap items-baseline justify-between gap-2 pb-3">
              <h2 className="text-xs font-semibold text-slate-100">
                전체 구현 흐름 한눈에 복습하기 (단계 클릭 시 이동)
              </h2>
              <span className="font-mono text-[11px] text-slate-400">
                float64 정밀도 · sklearn 최대 오차 2.33e-15
              </span>
            </div>

            <div className="grid gap-2.5 md:grid-cols-5">
              {PIPELINE_REVIEW_OVERVIEW.map((item) => {
                const isCurrent = item.moduleId === activeModuleId;
                return (
                  <button
                    key={item.step}
                    type="button"
                    onClick={() => {
                      handleSelectModule(item.moduleId);
                      setShowOverview(false);
                    }}
                    className={`group flex flex-col justify-between rounded-lg border p-3 text-left transition-colors cursor-pointer ${
                      isCurrent
                        ? 'border-sky-500/60 bg-sky-500/10'
                        : 'border-slate-800 bg-[#111827]/90 hover:border-slate-700 hover:bg-[#151E32]'
                    }`}
                  >
                    <div>
                      <div className="flex items-center justify-between text-[11px] font-mono">
                        <span className={isCurrent ? 'text-sky-300 font-semibold' : 'text-slate-500'}>
                          {item.step}. {item.moduleId.toUpperCase()}
                        </span>
                        <ChevronRight
                          className="h-3.5 w-3.5 text-slate-500 group-hover:text-sky-300 transition-colors"
                          aria-hidden="true"
                        />
                      </div>
                      <div className="mt-1 text-xs font-semibold text-slate-100">
                        {item.component}
                      </div>
                      <p className="mt-1 text-[11px] leading-relaxed text-slate-400 break-keep">
                        {item.role}
                      </p>
                    </div>
                    <div className="mt-2.5 border-t border-slate-800/80 pt-1.5 font-mono text-[10px] text-emerald-300/90 tabular-nums">
                      {item.shapeOrOutput}
                    </div>
                  </button>
                );
              })}
            </div>
          </section>
        )}

        {/* Compact 5-Module Tab Bar + Active Module 1-Line Summary */}
        <div className="mt-3 flex flex-col gap-2.5 lg:flex-row lg:items-center lg:justify-between">
          <div
            role="tablist"
            aria-label="코드 리뷰 모듈 선택"
            className="flex items-center gap-1 overflow-x-auto rounded-lg border border-slate-800 bg-[#0D1424] p-1"
          >
            {CODE_REVIEW_MODULES.map((mod) => {
              const selected = mod.id === activeModuleId;
              return (
                <button
                  key={mod.id}
                  type="button"
                  role="tab"
                  aria-selected={selected}
                  onClick={() => handleSelectModule(mod.id)}
                  className={`whitespace-nowrap shrink-0 rounded-md px-3.5 py-1.5 text-xs font-semibold transition-colors cursor-pointer ${
                    selected
                      ? 'bg-sky-500 text-slate-950'
                      : 'text-slate-300 hover:bg-slate-800/70 hover:text-white'
                  }`}
                >
                  {mod.shortLabel}
                </button>
              );
            })}
          </div>

          <button
            type="button"
            onClick={() => setShowModuleMeta((prev) => !prev)}
            aria-expanded={showModuleMeta}
            className="inline-flex items-center justify-between gap-2 whitespace-nowrap shrink-0 rounded-lg border border-slate-800 bg-[#111827] px-3 py-1.5 text-xs font-medium text-slate-300 hover:border-slate-700 hover:text-sky-200 transition-colors cursor-pointer"
          >
            <span>설계 의도 · Shape 흐름 {showModuleMeta ? '접기' : '보기'}</span>
            <ChevronDown
              className={`h-3.5 w-3.5 text-slate-400 transition-transform duration-200 ${
                showModuleMeta ? 'rotate-180' : ''
              }`}
              aria-hidden="true"
            />
          </button>
        </div>

        {/* Compressed Module Title Bar (1-line summary; rationale & shape flow collapsed by default) */}
        <div className="mt-2.5 rounded-lg border border-slate-800/90 bg-[#111827] px-4 py-2.5">
          <div className="flex flex-col gap-1 sm:flex-row sm:items-baseline sm:justify-between sm:gap-4">
            <h2 className="text-sm font-bold text-slate-100 break-keep sm:text-[15px]">
              {activeModule.title}
            </h2>
            <span className="font-mono text-[11px] text-sky-400 shrink-0">
              {activeModule.notebookRef}
            </span>
          </div>
          <div className="mt-1 flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between sm:gap-4">
            <p className="text-xs leading-relaxed text-slate-400 break-keep">
              {activeModule.subtitle}
            </p>
            {onNavigate && (
              <div className="flex flex-wrap items-center gap-1.5 shrink-0">
                {MODULE_DEEP_LINKS[activeModuleId].map((link) => (
                  <button
                    key={`${activeModuleId}-${link.page}-${link.subTarget ?? 'base'}`}
                    type="button"
                    onClick={() => onNavigate(link.page, link.subTarget)}
                    className="inline-flex items-center gap-1 rounded-md border border-slate-700/90 bg-[#0B1120] px-2.5 py-1 text-[11px] font-medium text-sky-300 hover:border-sky-500/60 hover:bg-sky-500/10 transition-colors cursor-pointer whitespace-nowrap"
                  >
                    <span>{link.label}</span>
                    <ArrowRight className="h-3 w-3" aria-hidden="true" />
                  </button>
                ))}
              </div>
            )}
          </div>

          {showModuleMeta && (
            <div className="mt-3 space-y-2.5 border-t border-slate-800/80 pt-3">
              <div className="text-xs leading-relaxed text-slate-300 break-keep">
                <span className="font-semibold text-emerald-300">왜 NumPy로 깔끔한가: </span>
                {activeModule.whyNumpyClean}
              </div>

              <div className="flex flex-wrap items-center gap-y-1.5 font-mono text-xs text-slate-300">
                <span className="mr-2.5 text-[11px] font-sans font-semibold text-slate-400">
                  데이터·Shape 흐름
                </span>
                {activeModule.shapeFlow.map((step, idx) => (
                  <span key={step} className="inline-flex items-center">
                    <span className="text-sky-200 tabular-nums">{step}</span>
                    {idx < activeModule.shapeFlow.length - 1 && (
                      <ChevronRight
                        className="mx-1.5 h-3.5 w-3.5 text-slate-600 shrink-0"
                        aria-hidden="true"
                      />
                    )}
                  </span>
                ))}
              </div>
            </div>
          )}
        </div>

        {/* PRIMARY TOP ZONE (100% Full Width): Line-Numbered Python Code Panel */}
        <div className="mt-3 overflow-hidden rounded-xl border border-slate-800 bg-[#0B1120]">
          {/* Code Panel Toolbar */}
          <div className="flex flex-wrap items-center justify-between gap-2.5 border-b border-slate-800 bg-[#0F172A] px-4 py-2.5">
            <div className="flex flex-wrap items-center gap-2">
              {activeModule.blocks.length > 1 ? (
                <div
                  role="tablist"
                  aria-label="코드 블록 전환"
                  className="inline-flex flex-wrap items-center gap-1 rounded-lg border border-slate-800 bg-[#090E1A] p-0.5"
                >
                  {activeModule.blocks.map((block) => {
                    const isSelected = block.id === activeBlock.id;
                    return (
                      <button
                        key={block.id}
                        type="button"
                        role="tab"
                        aria-selected={isSelected}
                        onClick={() => {
                          setActiveBlockId(block.id);
                          setCopied(false);
                        }}
                        className={`whitespace-nowrap shrink-0 rounded-md px-2.5 py-1 text-xs font-medium transition-colors cursor-pointer ${
                          isSelected
                            ? 'bg-sky-500/20 text-sky-300'
                            : 'text-slate-400 hover:text-slate-200'
                        }`}
                      >
                        {block.label}
                      </button>
                    );
                  })}
                </div>
              ) : (
                <div className="inline-flex items-center gap-2 text-xs font-semibold text-slate-200">
                  <Code2 className="h-4 w-4 text-sky-400" aria-hidden="true" />
                  <span>{activeBlock.label}</span>
                </div>
              )}
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <span className="hidden font-mono text-[11px] text-slate-400 md:inline">
                {activeBlock.cellRef} · {codeLines.length}줄
              </span>

              <button
                type="button"
                onClick={() => setWrapLines((prev) => !prev)}
                className={`whitespace-nowrap shrink-0 rounded-md border px-2.5 py-1 text-[11px] font-medium transition-colors cursor-pointer ${
                  wrapLines
                    ? 'border-emerald-500/40 bg-emerald-500/10 text-emerald-200'
                    : 'border-slate-700 bg-[#090E1A] text-slate-400 hover:text-slate-200'
                }`}
              >
                {wrapLines ? '줄바꿈 ON' : '줄바꿈 OFF'}
              </button>

              <button
                type="button"
                onClick={() => setShowComments((prev) => !prev)}
                className={`inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-md border px-2.5 py-1 text-[11px] font-medium transition-colors cursor-pointer ${
                  showComments
                    ? 'border-sky-500/40 bg-sky-500/10 text-sky-200'
                    : 'border-slate-700 bg-[#090E1A] text-slate-400 hover:text-slate-200'
                }`}
              >
                <MessageSquareCode className="h-3.5 w-3.5" aria-hidden="true" />
                <span>{showComments ? '주석 표시' : '코드만 보기'}</span>
              </button>

              <button
                type="button"
                onClick={handleCopyCode}
                className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-md border border-slate-700 bg-[#090E1A] px-2.5 py-1 font-mono text-[11px] text-slate-300 hover:border-slate-600 hover:text-white transition-colors cursor-pointer"
              >
                {copied ? (
                  <>
                    <Check className="h-3.5 w-3.5 text-emerald-400" aria-hidden="true" />
                    <span className="text-emerald-300">복사됨</span>
                  </>
                ) : (
                  <>
                    <Copy className="h-3.5 w-3.5 text-slate-400" aria-hidden="true" />
                    <span>복사</span>
                  </>
                )}
              </button>
            </div>
          </div>

          {/* Active Highlight Indicator Bar */}
          {activeHighlightMatchesBlock && (
            <div className="flex items-center justify-between gap-3 border-b border-sky-500/30 bg-sky-500/10 px-4 py-1.5 text-xs">
              <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5 text-sky-200">
                <span className="font-semibold">선택 강조 구간:</span>
                <span>{activeHighlightMatchesBlock.label}</span>
                <span className="font-mono text-[11px] text-sky-300 tabular-nums">
                  (L{activeHighlightMatchesBlock.range[0]}
                  {activeHighlightMatchesBlock.range[1] !== activeHighlightMatchesBlock.range[0]
                    ? `–L${activeHighlightMatchesBlock.range[1]}`
                    : ''}
                  )
                </span>
              </div>
              <button
                type="button"
                onClick={() => setHighlight(null)}
                className="inline-flex items-center gap-1 whitespace-nowrap shrink-0 rounded px-2 py-0.5 text-[11px] font-medium text-sky-200 hover:bg-sky-500/20 transition-colors cursor-pointer"
              >
                <X className="h-3 w-3" aria-hidden="true" />
                <span>해제</span>
              </button>
            </div>
          )}

          {/* Full-Width Code Viewport (fits ~37+ lines immediately at desktop 1440px) */}
          <div
            ref={codeContainerRef}
            className="max-h-[760px] overflow-auto bg-[#070B14] px-3 py-3"
          >
            <pre className="font-mono text-[12px] leading-[1.58] tabular-nums">
              <code>
                {codeLines.map((line, index) => {
                  const lineNumber = index + 1;
                  const { codePart, commentPart } = splitInlineComment(line);
                  const tokens = codePart ? tokenizePythonLine(codePart) : [];
                  const isHighlighted =
                    activeHighlightMatchesBlock !== null &&
                    lineNumber >= activeHighlightMatchesBlock.range[0] &&
                    lineNumber <= activeHighlightMatchesBlock.range[1];

                  return (
                    <div
                      key={`${activeBlock.id}-l${lineNumber}`}
                      data-line={lineNumber}
                      className={`flex rounded px-2 transition-colors ${
                        isHighlighted
                          ? 'bg-sky-500/15 ring-1 ring-inset ring-sky-400/30'
                          : 'hover:bg-slate-800/35'
                      }`}
                    >
                      <span
                        aria-hidden="true"
                        className={`mr-4 inline-block w-6 shrink-0 select-none text-right ${
                          isHighlighted ? 'font-semibold text-sky-300' : 'text-slate-600'
                        }`}
                      >
                        {lineNumber}
                      </span>
                      <span
                        className={
                          wrapLines ? 'whitespace-pre-wrap break-words min-w-0 flex-1' : 'whitespace-pre'
                        }
                      >
                        {tokens.map((span, sIdx) => (
                          <span key={sIdx} className={getToneClass(span.tone)}>
                            {span.text}
                          </span>
                        ))}
                        {showComments && commentPart && (
                          <span className="text-slate-400/85 italic">{commentPart}</span>
                        )}
                        {!codePart && (!showComments || !commentPart) && ' '}
                      </span>
                    </div>
                  );
                })}
              </code>
            </pre>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-800 bg-[#0B1120] px-4 py-2 text-[11px] text-slate-400">
            <span className="break-keep">
              아래 메서드 흐름 또는 설계 포인트 카드를 클릭하면 위 코드의 해당 구간이 강조·스크롤됩니다.
            </span>
            <span className="font-mono text-slate-500">{activeBlock.filenameHint}</span>
          </div>
        </div>

        {/* SECOND ROW: Unified Tabbed Review Panel (Methods | Design Points) + Assertions */}
        <div className="mt-5 grid grid-cols-1 gap-5 lg:grid-cols-12 lg:items-start">
          {/* Unified Tabbed Panel (8 cols): Method Flow 1-Column Card List OR NumPy Design Points */}
          <section className="lg:col-span-8 rounded-xl border border-slate-800 bg-[#111827] p-5">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800/80 pb-3.5">
              <div
                role="tablist"
                aria-label="코드 분석 패널 전환"
                className="inline-flex items-center gap-1 rounded-lg border border-slate-800 bg-[#0B1120] p-0.5"
              >
                <button
                  type="button"
                  role="tab"
                  aria-selected={reviewTab === 'methods'}
                  onClick={() => setReviewTab('methods')}
                  className={`whitespace-nowrap shrink-0 rounded-md px-3.5 py-1.5 text-xs font-semibold transition-colors cursor-pointer ${
                    reviewTab === 'methods'
                      ? 'bg-sky-500/20 text-sky-300'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  메서드 흐름 ({activeModule.methodRoles.length})
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={reviewTab === 'points'}
                  onClick={() => setReviewTab('points')}
                  className={`whitespace-nowrap shrink-0 rounded-md px-3.5 py-1.5 text-xs font-semibold transition-colors cursor-pointer ${
                    reviewTab === 'points'
                      ? 'bg-sky-500/20 text-sky-300'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  설계 포인트 ({activeModule.numpyPoints.length})
                </button>
              </div>

              <span className="text-[11px] text-slate-400">
                항목 클릭 시 상단 코드 해당 줄로 이동
              </span>
            </div>

            {reviewTab === 'methods' ? (
              <div className="mt-4 space-y-2.5">
                {activeModule.methodRoles.map((row) => {
                  const isRowActive =
                    highlight?.blockId === row.blockId &&
                    highlight.range[0] === row.lineRange[0] &&
                    highlight.range[1] === row.lineRange[1];

                  return (
                    <button
                      key={row.name}
                      type="button"
                      onClick={() => handleHighlightLines(row.blockId, row.lineRange, row.name)}
                      className={`w-full rounded-lg border p-3.5 text-left transition-colors cursor-pointer ${
                        isRowActive
                          ? 'border-sky-400/70 bg-sky-500/10'
                          : 'border-slate-800 bg-[#0B1120] hover:border-slate-700 hover:bg-[#0E1629]'
                      }`}
                    >
                      {/* Top row: Method Name + Input | Output/Shape + Line Range */}
                      <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
                        <div className="flex flex-wrap items-baseline gap-x-2.5 gap-y-0.5">
                          <span className="font-mono text-xs font-semibold text-sky-300">
                            {row.name}
                          </span>
                          <span className="font-mono text-[11px] text-slate-500">
                            입력: {row.input}
                          </span>
                        </div>

                        <div className="flex items-center gap-2.5 font-mono text-[11px] tabular-nums">
                          <span className="font-medium text-emerald-300">{row.output}</span>
                          <span aria-hidden="true" className="text-slate-700">·</span>
                          <span className="text-slate-400">
                            L{row.lineRange[0]}
                            {row.lineRange[1] !== row.lineRange[0] ? `–${row.lineRange[1]}` : ''}
                          </span>
                        </div>
                      </div>

                      {/* Bottom row: Action Description with word-break: keep-all */}
                      <p className="mt-2 text-xs leading-relaxed text-slate-300 break-keep">
                        {row.action}
                      </p>
                    </button>
                  );
                })}
              </div>
            ) : (
              <div className="mt-4 space-y-3">
                {activeModule.numpyPoints.map((pt) => {
                  const isPointActive =
                    highlight?.blockId === pt.blockId &&
                    highlight.range[0] === pt.lineRange[0] &&
                    highlight.range[1] === pt.lineRange[1];

                  return (
                    <button
                      key={pt.id}
                      type="button"
                      onClick={() => handleHighlightLines(pt.blockId, pt.lineRange, pt.title)}
                      className={`w-full rounded-lg border p-3.5 text-left transition-colors cursor-pointer ${
                        isPointActive
                          ? 'border-sky-400/70 bg-sky-500/10'
                          : 'border-slate-800 bg-[#0B1120] hover:border-slate-700 hover:bg-[#0E1629]'
                      }`}
                    >
                      <div className="flex items-start justify-between gap-3">
                        <span className="text-xs font-semibold text-slate-100 break-keep">
                          {pt.title}
                        </span>
                        <span className="font-mono text-[11px] text-sky-300 shrink-0 tabular-nums">
                          L{pt.lineRange[0]}
                          {pt.lineRange[1] !== pt.lineRange[0] ? `–${pt.lineRange[1]}` : ''}
                        </span>
                      </div>

                      <div className="mt-2 overflow-x-auto rounded border border-slate-800/90 bg-[#070B14] px-2.5 py-1.5 font-mono text-[11px] text-amber-200">
                        {pt.idiom}
                      </div>

                      <p className="mt-2 text-xs leading-relaxed text-slate-300 break-keep">
                        {pt.summary}
                      </p>
                      <p className="mt-1.5 text-[11px] leading-relaxed text-slate-400 break-keep">
                        <span className="font-semibold text-emerald-300">리뷰 요점: </span>
                        {pt.whyClean}
                      </p>
                    </button>
                  );
                })}
              </div>
            )}
          </section>

          {/* Unit Verification Checklist from Notebook (4 cols) */}
          <section className="lg:col-span-4 rounded-xl border border-slate-800 bg-[#111827] p-5">
            <div className="flex items-center justify-between gap-2">
              <h3 className="text-sm font-bold text-slate-100">노트북 단위 검증 (assert)</h3>
              <span className="font-mono text-[11px] font-semibold text-emerald-400">
                ALL PASS
              </span>
            </div>
            <p className="mt-1 text-xs text-slate-400 break-keep">
              A4_1_mission.ipynb 실행 시 자동으로 통과를 확인한 수치·경계 조건 불변식입니다.
            </p>

            <div className="mt-4 space-y-2.5">
              {activeModule.assertions.map((item) => (
                <div
                  key={item.label}
                  className="rounded-lg border border-slate-800/90 bg-[#0B1120] p-3"
                >
                  <div className="flex items-start gap-2">
                    <CheckCircle2
                      className="mt-0.5 h-4 w-4 shrink-0 text-emerald-400"
                      aria-hidden="true"
                    />
                    <div className="min-w-0 flex-1">
                      <div className="text-xs font-semibold text-slate-100 break-keep">
                        {item.label}
                      </div>
                      <div className="mt-1.5 overflow-x-auto rounded bg-[#070B14] px-2 py-1 font-mono text-[11px] text-slate-300">
                        {item.code}
                      </div>
                      <div className="mt-1.5 font-mono text-[11px] font-medium text-emerald-300 tabular-nums">
                        {item.result}
                      </div>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          </section>
        </div>

        {/* THIRD ROW: Full-Width Interactive Walkthrough / Empirical Evidence */}
        <section className="mt-5 rounded-xl border border-slate-800 bg-[#111827] p-5">
          {activeModuleId === 'm1' && <M1WalkthroughPanel />}
          {activeModuleId === 'm2' && (
            <M2ToyWalkthroughPanel
              activeStep={toyStepIdx}
              onSelectStep={setToyStepIdx}
            />
          )}
          {activeModuleId === 'm3' && (
            <M3QueryWalkthroughPanel
              activeStep={queryStepIdx}
              onSelectStep={setQueryStepIdx}
            />
          )}
          {activeModuleId === 'm4' && <M4MisclassifiedPanel />}
          {activeModuleId === 'bonus' && <BonusComparisonPanel />}
        </section>
      </div>
    </div>
  );
}

function M1WalkthroughPanel() {
  const stats = [
    { label: '원본 4개 카테고리 문서', value: '3,894건', note: 'headers·footers·quotes 제거' },
    { label: '빈 문서 제외 후 정제 코퍼스', value: '3,787건', note: '본문 공백 107건 제외' },
    { label: 'Stratified 8:2 분할', value: '3,029 / 758', note: 'SEED=42 · 원문 중복 0건' },
    { label: 'PII 마스킹 잔여 검사', value: '0건', note: '[EMAIL] · [PHONE] 치환 완료' },
  ];

  const examples = [
    {
      input: '"The GRAPHICS system and orbit."',
      output: '["graphics", "system", "orbit"]',
      rule: '소문자화 후 불용어(the, and) 제외',
    },
    {
      input: '"the and"',
      output: '[]',
      rule: '불용어 전용 문장은 빈 토큰 리스트 → 영벡터 안전 처리',
    },
    {
      input: '"C C++ 3d_x"',
      output: '["3d_x"]',
      rule: '1글자·기호(C, ++) 제거, 2글자 이상 밑줄·숫자 포함 단어 유지',
    },
  ];

  return (
    <div>
      <h3 className="text-sm font-bold text-slate-100">
        전처리 규칙 실측 결과 및 코퍼스 분할 무결성
      </h3>
      <p className="mt-1 text-xs text-slate-400">
        M1에서 확정한 토큰화·마스킹·8:2 분할 결과가 이후 M2~Bonus 전 구간의 공통 기반이 됩니다.
      </p>

      <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-4">
        {stats.map((item) => (
          <div
            key={item.label}
            className="rounded-lg border border-slate-800 bg-[#0B1120] p-3"
          >
            <div className="text-[11px] text-slate-400">{item.label}</div>
            <div className="mt-1 font-mono text-base font-bold text-slate-100 tabular-nums">
              {item.value}
            </div>
            <div className="mt-1 text-[10px] text-slate-500">{item.note}</div>
          </div>
        ))}
      </div>

      <div className="mt-4 overflow-x-auto">
        <table className="w-full border-collapse text-left text-xs">
          <thead>
            <tr className="border-b border-slate-800 text-[11px] text-slate-400">
              <th className="py-2 pr-3 font-medium">입력 문자열</th>
              <th className="py-2 pr-3 font-medium">tokenize() 출력</th>
              <th className="py-2 font-medium">적용 규칙</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/70">
            {examples.map((ex) => (
              <tr key={ex.input}>
                <td className="py-2.5 pr-3 font-mono text-[11px] text-slate-200">{ex.input}</td>
                <td className="py-2.5 pr-3 font-mono text-[11px] text-emerald-300">{ex.output}</td>
                <td className="py-2.5 text-slate-400">{ex.rule}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function M2ToyWalkthroughPanel({
  activeStep,
  onSelectStep,
}: {
  activeStep: number;
  onSelectStep: (idx: number) => void;
}) {
  const current = TOY_TFIDF_TRACE_STEPS[activeStep] ?? TOY_TFIDF_TRACE_STEPS[0];

  return (
    <div>
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <div>
          <h3 className="text-sm font-bold text-slate-100">
            2×2 NumPy 손계산 단계별 추적 (tf → df → idf → 브로드캐스팅 → L2)
          </h3>
          <p className="mt-1 text-xs text-slate-400">
            단계를 클릭하며 2개 문서·2개 단어 행렬이 NumPy 연산 3줄로 어떻게 단위 벡터 행렬로 변환되는지 확인하세요.
          </p>
        </div>
        <span className="font-mono text-[11px] text-emerald-300 tabular-nums">
          sklearn 대조 최대 오차: Train 2.33e-15 · Test 8.33e-16
        </span>
      </div>

      {/* Step Selector Buttons */}
      <div className="mt-4 flex flex-wrap items-center gap-1.5">
        {TOY_TFIDF_TRACE_STEPS.map((step, idx) => {
          const isSelected = idx === activeStep;
          return (
            <button
              key={step.step}
              type="button"
              onClick={() => onSelectStep(idx)}
              className={`whitespace-nowrap shrink-0 rounded-md border px-3 py-1.5 font-mono text-xs transition-colors cursor-pointer ${
                isSelected
                  ? 'border-sky-400/70 bg-sky-500/20 font-semibold text-sky-200'
                  : 'border-slate-800 bg-[#0B1120] text-slate-400 hover:border-slate-700 hover:text-slate-200'
              }`}
            >
              Step {step.step}
            </button>
          );
        })}
      </div>

      {/* Active Step Detail Stage */}
      <div className="mt-4 rounded-lg border border-slate-800 bg-[#0B1120] p-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="text-sm font-semibold text-slate-100">
            Step {current.step}. {current.title}
          </div>
          <span className="font-mono text-xs text-sky-300 tabular-nums">{current.shape}</span>
        </div>

        <div className="mt-2.5 overflow-x-auto rounded border border-slate-800 bg-[#070B14] px-3 py-2 font-mono text-xs text-amber-200">
          {current.expression}
        </div>

        <p className="mt-3 text-xs leading-relaxed text-slate-300">{current.explanation}</p>

        <div className="mt-3 rounded-md border border-slate-800/80 bg-[#070B14] p-3 font-mono text-xs leading-relaxed text-emerald-300 tabular-nums">
          {current.matrixLines.map((line) => (
            <div key={line} className="whitespace-pre overflow-x-auto">
              {line}
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

function M3QueryWalkthroughPanel({
  activeStep,
  onSelectStep,
}: {
  activeStep: number;
  onSelectStep: (idx: number) => void;
}) {
  const current = QUERY_PIPELINE_TRACE_STEPS[activeStep] ?? QUERY_PIPELINE_TRACE_STEPS[0];

  return (
    <div>
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <div>
          <h3 className="text-sm font-bold text-slate-100">
            질의 1건 End-to-End 4단계 추적 (&quot;space satellite launch orbit&quot;)
          </h3>
          <p className="mt-1 text-xs text-slate-400">
            검색어 문자열이 전처리 → 단위 벡터 → 내적(@) → rank_scores Top-5로 흘러가는 전체 과정을 단계별로 확인합니다.
          </p>
        </div>
        <span className="font-mono text-[11px] text-slate-400">
          PII 보호 규칙: 원문 스니펫 대신 score · doc_id · class 표기
        </span>
      </div>

      {/* Step Selector */}
      <div className="mt-4 flex flex-wrap items-center gap-1.5">
        {QUERY_PIPELINE_TRACE_STEPS.map((step, idx) => {
          const isSelected = idx === activeStep;
          return (
            <button
              key={step.step}
              type="button"
              onClick={() => onSelectStep(idx)}
              className={`whitespace-nowrap shrink-0 rounded-md border px-3 py-1.5 font-mono text-xs transition-colors cursor-pointer ${
                isSelected
                  ? 'border-sky-400/70 bg-sky-500/20 font-semibold text-sky-200'
                  : 'border-slate-800 bg-[#0B1120] text-slate-400 hover:border-slate-700 hover:text-slate-200'
              }`}
            >
              {step.step}단계
            </button>
          );
        })}
      </div>

      <div className="mt-4 rounded-lg border border-slate-800 bg-[#0B1120] p-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="text-sm font-semibold text-slate-100">
            {current.step}단계. {current.title}
          </div>
          <span className="font-mono text-xs text-sky-300 tabular-nums">{current.shape}</span>
        </div>

        <div className="mt-2.5 overflow-x-auto rounded border border-slate-800 bg-[#070B14] px-3 py-2 font-mono text-xs text-amber-200">
          {current.call}
        </div>

        <p className="mt-3 text-xs leading-relaxed text-slate-300">{current.explanation}</p>

        <div className="mt-3 rounded-md border border-slate-800/80 bg-[#070B14] p-3 font-mono text-xs leading-relaxed text-emerald-300 tabular-nums">
          {current.outputPreview.map((line) => (
            <div key={line} className="whitespace-pre overflow-x-auto">
              {line}
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

function M4MisclassifiedPanel() {
  return (
    <div>
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <div>
          <h3 className="text-sm font-bold text-slate-100">
            실제 오분류 상위 5건 결정 마진 분해 (A4_1_mission.ipynb Cell 16 실측)
          </h3>
          <p className="mt-1 text-xs text-slate-400">
            margin = Σ x_i · (w_pred,i − w_actual,i) + (b_pred − b_actual). 양수일수록 예측 클래스 쪽으로 밀린 정도를 뜻합니다.
          </p>
        </div>
        <span className="font-mono text-[11px] text-emerald-300 tabular-nums">
          총 오분류 57 / 758건 (정확도 92.4802%)
        </span>
      </div>

      <div className="mt-4 overflow-x-auto">
        <table className="w-full border-collapse text-left text-xs tabular-nums">
          <thead>
            <tr className="border-b border-slate-800 text-[11px] text-slate-400">
              <th className="py-2 pr-3 font-medium">Test ID</th>
              <th className="py-2 pr-3 font-medium">실제 → 예측</th>
              <th className="py-2 pr-3 font-medium text-right">결정 마진</th>
              <th className="py-2 pr-3 font-medium text-right">절편 차 (Δb)</th>
              <th className="py-2 pr-3 font-medium">최대 오분류 기여 특성</th>
              <th className="py-2 font-medium">최대 정답 지지 특성</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/70">
            {MISCLASSIFIED_MARGIN_ROWS.map((row) => (
              <tr key={row.testDocId} className="hover:bg-slate-800/30">
                <td className="py-2.5 pr-3 font-mono font-semibold text-sky-300">
                  #{row.testDocId}
                </td>
                <td className="py-2.5 pr-3 font-mono text-[11px]">
                  <span className="text-slate-300">{row.actual}</span>
                  <span className="mx-1.5 text-slate-500">→</span>
                  <span className="text-amber-300">{row.predicted}</span>
                </td>
                <td className="py-2.5 pr-3 text-right font-mono text-rose-300">
                  +{row.margin.toFixed(4)}
                </td>
                <td className="py-2.5 pr-3 text-right font-mono text-slate-300">
                  +{row.interceptDiff.toFixed(4)}
                </td>
                <td className="py-2.5 pr-3 font-mono text-[11px] text-amber-200">
                  {row.topPredFeature}
                </td>
                <td className="py-2.5 font-mono text-[11px] text-emerald-300">
                  {row.topActualFeature}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <p className="mt-3 text-[11px] leading-relaxed text-slate-400">
        <span className="font-semibold text-slate-200">핵심 관찰: </span>
        doc_id=#25는 오분류 방향 단어 기여가 0건인데도 클래스 절편 차(+0.2461)가 정답 지지 특성(-0.1325)을 넘어서면서 오분류되었습니다. 짧은 문서에서 BoW 선형 모델의 사전 편향(intercept)이 크게 작용함을 수치로 보여줍니다.
      </p>
    </div>
  );
}

function BonusComparisonPanel() {
  const [subTab, setSubTab] = useState<'timing' | 'compare'>('timing');

  return (
    <div>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 className="text-sm font-bold text-slate-100">
            보너스 실측 결과 — 역색인 7개 질의 동치성·지연 시간 &amp; TF-IDF vs BM25 비교
          </h3>
          <p className="mt-1 text-xs text-slate-400">
            노트북 Cell 27 실행 기준(BLAS=2, 워밍업 1회 후 3회 중앙값). 전체 스캔과 역색인 오차는 7개 질의 모두 0.0000e+00입니다.
          </p>
        </div>

        <div
          role="tablist"
          aria-label="보너스 비교 표 전환"
          className="inline-flex rounded-lg border border-slate-800 bg-[#0B1120] p-0.5"
        >
          <button
            type="button"
            role="tab"
            aria-selected={subTab === 'timing'}
            onClick={() => setSubTab('timing')}
            className={`whitespace-nowrap shrink-0 rounded-md px-3 py-1 text-xs font-medium transition-colors cursor-pointer ${
              subTab === 'timing' ? 'bg-sky-500/20 text-sky-300' : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            7개 질의 역색인 실측
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={subTab === 'compare'}
            onClick={() => setSubTab('compare')}
            className={`whitespace-nowrap shrink-0 rounded-md px-3 py-1 text-xs font-medium transition-colors cursor-pointer ${
              subTab === 'compare' ? 'bg-sky-500/20 text-sky-300' : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            Smooth TF-IDF vs BM25
          </button>
        </div>
      </div>

      {subTab === 'timing' ? (
        <div className="mt-4 overflow-x-auto">
          <table className="w-full border-collapse text-left text-xs tabular-nums">
            <thead>
              <tr className="border-b border-slate-800 text-[11px] text-slate-400">
                <th className="py-2 pr-3 font-medium">테스트 질의 (7종)</th>
                <th className="py-2 pr-3 font-medium text-right">TF-IDF Full</th>
                <th className="py-2 pr-3 font-medium text-right">TF-IDF 역색인</th>
                <th className="py-2 pr-3 font-medium text-right">BM25 Full</th>
                <th className="py-2 pr-3 font-medium text-right">BM25 역색인</th>
                <th className="py-2 font-medium text-right">가속 배수</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {BONUS_QUERY_TIMING_ROWS.map((row) => {
                const tfidfSpeedup = Math.round(row.tfidfFullMs / row.tfidfInvMs);
                return (
                  <tr key={row.query} className="hover:bg-slate-800/30">
                    <td className="py-2 pr-3 font-mono text-[11px] text-slate-200">{row.query}</td>
                    <td className="py-2 pr-3 text-right font-mono text-slate-400">
                      {row.tfidfFullMs.toFixed(2)}ms
                    </td>
                    <td className="py-2 pr-3 text-right font-mono font-semibold text-emerald-300">
                      {row.tfidfInvMs.toFixed(4)}ms
                    </td>
                    <td className="py-2 pr-3 text-right font-mono text-slate-400">
                      {row.bm25FullMs.toFixed(4)}ms
                    </td>
                    <td className="py-2 pr-3 text-right font-mono font-semibold text-sky-300">
                      {row.bm25InvMs.toFixed(4)}ms
                    </td>
                    <td className="py-2 text-right font-mono text-amber-300">
                      TF-IDF {tfidfSpeedup}×
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          <div className="mt-3 flex flex-wrap gap-x-4 gap-y-1 font-mono text-[11px] text-slate-400">
            <span>TF-IDF 역색인 구축: 0.6869s</span>
            <span>·</span>
            <span>BM25 구축(토큰화 포함): 0.4639s</span>
            <span>·</span>
            <span className="text-emerald-300">7/7 Top-5 완전 일치 · max_error = 0.0000e+00</span>
          </div>
        </div>
      ) : (
        <div className="mt-4 overflow-x-auto">
          <table className="w-full border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-slate-800 text-[11px] text-slate-400">
                <th className="py-2 pr-3 font-medium">구분</th>
                <th className="py-2 pr-3 font-medium">Smooth TF-IDF (M2/M3)</th>
                <th className="py-2 font-medium">Okapi BM25 (Bonus)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70 text-slate-300">
              <tr>
                <td className="py-2.5 pr-3 font-semibold text-slate-200 whitespace-nowrap">TF 처리 방식</td>
                <td className="py-2.5 pr-3">Raw 빈도 그대로 사용 (선형 증가, 보너스 Log는 ln(1+tf))</td>
                <td className="py-2.5">분수식 포화 곡선: k₁=1.5일 때 상한선 k₁+1 = 2.5에 수렴</td>
              </tr>
              <tr>
                <td className="py-2.5 pr-3 font-semibold text-slate-200 whitespace-nowrap">문서 길이 보정</td>
                <td className="py-2.5 pr-3">행 벡터 전체 크기를 1로 맞추는 L2 정규화 (‖d‖₂ = 1)</td>
                <td className="py-2.5">평균 문서 길이 대비 비율 b·(|d|/avgdl)을 분모(penalty)에 반영 (b=0.75)</td>
              </tr>
              <tr>
                <td className="py-2.5 pr-3 font-semibold text-slate-200 whitespace-nowrap">IDF 공식</td>
                <td className="py-2.5 pr-3 font-mono text-[11px] text-sky-300">ln((1+N)/(1+df)) + 1</td>
                <td className="py-2.5 font-mono text-[11px] text-emerald-300">ln(1 + (N - df + 0.5)/(df + 0.5))</td>
              </tr>
              <tr>
                <td className="py-2.5 pr-3 font-semibold text-slate-200 whitespace-nowrap">중복 질의어 처리</td>
                <td className="py-2.5 pr-3">질의 벡터 TF가 증가해 해당 단어 비중 상승</td>
                <td className="py-2.5">dict.fromkeys()로 중복 제거해 순서를 유지하며 1회씩만 합산</td>
              </tr>
              <tr>
                <td className="py-2.5 pr-3 font-semibold text-slate-200 whitespace-nowrap">분류 vs 검색 적합성</td>
                <td className="py-2.5 pr-3">Raw 92.48% / Log 92.48% / Double 91.95% (선형 분류기 입력 적합)</td>
                <td className="py-2.5">긴 문서·반복어 편향을 줄이는 전용 정보검색 랭킹 공식</td>
              </tr>
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
