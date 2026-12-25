import { useMemo, useState } from 'react';
import {
  RotateCcw,
  Search,
  AlertTriangle,
  ArrowDown,
  ArrowRight,
  Database,
  Lock,
  Code2,
} from 'lucide-react';
import {
  DEFAULT_ENGLISH_DOCS,
  DEFAULT_ENGLISH_QUERY,
  DEFAULT_KOREAN_DOCS,
  DEFAULT_KOREAN_QUERY,
  LanguageMode,
  KoreanPipelineStrategy,
  runPipelineSimulation,
} from '../utils/nlpEngine';
import {
  ALL_SIMULATOR_STEP_KEYS,
  SimulatorStepKey,
  buildStepCodeSpecs,
} from '../utils/stepLibraryCode';
import { buildVariableInspectors } from '../utils/stepVariableInspector';
import type { NavigatePageFn } from '../data/navigationData';
import { LiveCosineChart } from './LiveCosineChart';
import { StepCodeAccordion } from './StepCodeAccordion';
import { FormulaTooltip, MathFrac, MathParen } from './FormulaTooltip';

function formatSqSumTerms(values: number[]): { expr: string; sumSq: number } {
  const nonZero = values.filter((v) => v > 0);
  const sumSq = nonZero.reduce((acc, v) => acc + v * v, 0);
  if (nonZero.length === 0) return { expr: '0', sumSq: 0 };
  const preview = nonZero.slice(0, 3).map((v) => `${v.toFixed(2)}²`).join(' + ');
  return {
    expr: nonZero.length > 3 ? `${preview} + … (${nonZero.length}항)` : preview,
    sumSq,
  };
}

type MatrixLayoutMode = 'horizontal' | 'vertical';
type TermHeaderStyle = 'vertical' | 'angled';

function CompactTermHeaderCell({
  index,
  term,
  inQuery,
  headerStyle,
}: {
  index: number;
  term: string;
  inQuery: boolean;
  headerStyle: TermHeaderStyle;
}) {
  return (
    <th
      title={`${index}: ${term}`}
      className="w-[56px] min-w-[56px] max-w-[56px] p-0 align-bottom border-l border-slate-800/50 bg-[#0D1424]"
    >
      {headerStyle === 'vertical' ? (
        <div className="flex flex-col items-center justify-end gap-1.5 px-1 py-2">
          <span className="text-[9px] font-normal text-slate-500 leading-none">{index}</span>
          <span
            className={`max-h-[78px] overflow-hidden text-ellipsis whitespace-nowrap text-[11px] leading-none [writing-mode:vertical-rl] ${
              inQuery ? 'text-sky-300 font-semibold' : 'text-slate-300 font-medium'
            }`}
          >
            {term}
          </span>
        </div>
      ) : (
        <div className="relative mx-auto h-[88px] w-[56px]">
          <span className="absolute bottom-1 left-1/2 -translate-x-1/2 text-[9px] font-normal text-slate-500 leading-none">
            {index}
          </span>
          <span
            className={`absolute bottom-[18px] left-[22px] max-w-[92px] origin-bottom-left -rotate-45 overflow-hidden text-ellipsis whitespace-nowrap text-[11px] leading-none ${
              inQuery ? 'text-sky-300 font-semibold' : 'text-slate-300 font-medium'
            }`}
          >
            {term}
          </span>
        </div>
      )}
    </th>
  );
}

function MatrixLayoutControls({
  matrixLayout,
  onChangeLayout,
  headerStyle,
  onChangeHeaderStyle,
  horizontalLabel,
  verticalLabel,
}: {
  matrixLayout: MatrixLayoutMode;
  onChangeLayout: (next: MatrixLayoutMode) => void;
  headerStyle: TermHeaderStyle;
  onChangeHeaderStyle: (next: TermHeaderStyle) => void;
  horizontalLabel: string;
  verticalLabel: string;
}) {
  return (
    <div className="flex flex-wrap items-center gap-1.5">
      <div className="inline-flex rounded-lg bg-[#090E1A] p-1 border border-slate-800">
        <button
          type="button"
          onClick={() => onChangeLayout('horizontal')}
          className={`whitespace-nowrap rounded-md px-2.5 py-1 text-[11px] font-medium transition-colors cursor-pointer ${
            matrixLayout === 'horizontal'
              ? 'bg-emerald-500/20 text-emerald-300'
              : 'text-slate-400 hover:text-slate-200'
          }`}
        >
          {horizontalLabel}
        </button>
        <button
          type="button"
          onClick={() => onChangeLayout('vertical')}
          className={`whitespace-nowrap rounded-md px-2.5 py-1 text-[11px] font-medium transition-colors cursor-pointer ${
            matrixLayout === 'vertical'
              ? 'bg-slate-800 text-slate-100'
              : 'text-slate-400 hover:text-slate-200'
          }`}
        >
          {verticalLabel}
        </button>
      </div>

      {matrixLayout === 'horizontal' && (
        <div className="inline-flex rounded-lg bg-[#090E1A] p-1 border border-slate-800">
          <button
            type="button"
            onClick={() => onChangeHeaderStyle('vertical')}
            className={`whitespace-nowrap rounded-md px-2 py-1 text-[11px] font-medium transition-colors cursor-pointer ${
              headerStyle === 'vertical'
                ? 'bg-slate-800 text-slate-100'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            수직 헤더
          </button>
          <button
            type="button"
            onClick={() => onChangeHeaderStyle('angled')}
            className={`whitespace-nowrap rounded-md px-2 py-1 text-[11px] font-medium transition-colors cursor-pointer ${
              headerStyle === 'angled'
                ? 'bg-slate-800 text-slate-100'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            45° 헤더
          </button>
        </div>
      )}
    </div>
  );
}

interface PipelineSimulatorProps {
  onNavigate?: NavigatePageFn;
}

export function PipelineSimulator({ onNavigate }: PipelineSimulatorProps) {
  const [mode, setMode] = useState<LanguageMode>('en');
  const [koreanStrategy, setKoreanStrategy] = useState<KoreanPipelineStrategy>('morpheme');

  const [enDocs, setEnDocs] = useState<string[]>([...DEFAULT_ENGLISH_DOCS]);
  const [enQuery, setEnQuery] = useState<string>(DEFAULT_ENGLISH_QUERY);

  const [koDocs, setKoDocs] = useState<string[]>([...DEFAULT_KOREAN_DOCS]);
  const [koQuery, setKoQuery] = useState<string>(DEFAULT_KOREAN_QUERY);

  const [matrixLayout, setMatrixLayout] = useState<MatrixLayoutMode>('horizontal');
  const [headerStyle, setHeaderStyle] = useState<TermHeaderStyle>('vertical');
  const [onlyMatchedInStep2, setOnlyMatchedInStep2] = useState<boolean>(false);
  const [onlyMatchedInStep3, setOnlyMatchedInStep3] = useState<boolean>(false);
  const [onlyMatchedInStep4, setOnlyMatchedInStep4] = useState<boolean>(false);
  const [showAllInStep22, setShowAllInStep22] = useState<boolean>(false);
  const [showAllInStep23, setShowAllInStep23] = useState<boolean>(false);
  const [hoveredDocId, setHoveredDocId] = useState<number | null>(null);
  const [selectedDocId, setSelectedDocId] = useState<number | null>(null);
  const [openCodeSteps, setOpenCodeSteps] = useState<Record<SimulatorStepKey, boolean>>({
    'step1-1': false,
    'step1-2': false,
    'step1-3': false,
    'step1-4': false,
    'step2-1': false,
    'step2-2': false,
    'step2-3': false,
  });

  const toggleCodeStep = (step: SimulatorStepKey) => {
    setOpenCodeSteps((prev) => ({ ...prev, [step]: !prev[step] }));
  };

  const openCodeCount = ALL_SIMULATOR_STEP_KEYS.filter((k) => openCodeSteps[k]).length;
  const allCodeOpen = openCodeCount === ALL_SIMULATOR_STEP_KEYS.length;

  const handleToggleAllCodes = () => {
    const nextState = !allCodeOpen;
    setOpenCodeSteps({
      'step1-1': nextState,
      'step1-2': nextState,
      'step1-3': nextState,
      'step1-4': nextState,
      'step2-1': nextState,
      'step2-2': nextState,
      'step2-3': nextState,
    });
  };

  const activeDocs = mode === 'en' ? enDocs : koDocs;
  const activeQuery = mode === 'en' ? enQuery : koQuery;

  const handleDocChange = (index: number, value: string) => {
    if (mode === 'en') {
      setEnDocs((prev) => prev.map((d, i) => (i === index ? value : d)));
    } else {
      setKoDocs((prev) => prev.map((d, i) => (i === index ? value : d)));
    }
  };

  const handleQueryChange = (value: string) => {
    if (mode === 'en') {
      setEnQuery(value);
    } else {
      setKoQuery(value);
    }
  };

  const handleReset = () => {
    if (mode === 'en') {
      setEnDocs([...DEFAULT_ENGLISH_DOCS]);
      setEnQuery(DEFAULT_ENGLISH_QUERY);
    } else {
      setKoDocs([...DEFAULT_KOREAN_DOCS]);
      setKoQuery(DEFAULT_KOREAN_QUERY);
      setKoreanStrategy('morpheme');
    }
  };

  const sim = useMemo(
    () => runPipelineSimulation(activeDocs, activeQuery, mode, koreanStrategy),
    [activeDocs, activeQuery, mode, koreanStrategy]
  );

  // In Korean mode, also compute the alternate strategy so Phase 2 shows live impact comparison
  const koAltSim = useMemo(() => {
    if (mode !== 'ko') return null;
    const alt: KoreanPipelineStrategy = koreanStrategy === 'morpheme' ? 'whitespace' : 'morpheme';
    return runPipelineSimulation(activeDocs, activeQuery, 'ko', alt);
  }, [activeDocs, activeQuery, mode, koreanStrategy]);

  const trainNegationLoss =
    mode === 'en' && Boolean(sim.englishDocTraces?.some((t) => t.hasNegationLoss));
  const queryNegationLoss =
    mode === 'en' && Boolean(sim.englishQueryTrace?.hasNegationLoss);

  const vocabSet = useMemo(() => new Set(sim.vocab), [sim.vocab]);

  const matchedQueryTermCount = useMemo(
    () => sim.termStats.filter((t) => t.inQuery).length,
    [sim.termStats]
  );

  const visibleTermStats = useMemo(() => {
    if (!onlyMatchedInStep2) return sim.termStats;
    const filtered = sim.termStats.filter((t) => t.inQuery);
    return filtered.length > 0 ? filtered : sim.termStats;
  }, [sim.termStats, onlyMatchedInStep2]);

  const visibleStep3Terms = useMemo(
    () => (onlyMatchedInStep3 ? sim.termStats.filter((t) => t.inQuery) : sim.termStats),
    [sim.termStats, onlyMatchedInStep3]
  );

  const visibleStep4Terms = useMemo(
    () => (onlyMatchedInStep4 ? sim.termStats.filter((t) => t.inQuery) : sim.termStats),
    [sim.termStats, onlyMatchedInStep4]
  );

  const step3NonZeroTotal = useMemo(
    () =>
      sim.documents.reduce(
        (acc, doc) => acc + doc.rawTfidf.filter((v) => v > 0).length,
        0
      ),
    [sim.documents]
  );

  const maxRawTfidf = useMemo(() => {
    let max = 0.0001;
    for (const doc of sim.documents) {
      for (const v of doc.rawTfidf) {
        if (v > max) max = v;
      }
    }
    return max;
  }, [sim.documents]);

  const queryActiveTerms = useMemo(
    () =>
      sim.termStats
        .filter((s) => s.inQuery)
        .map((s) => ({
          term: s.term,
          index: s.index,
          queryTf: s.queryTf,
          df: s.df,
          fixedIdf: s.idf,
          rawTfidf: sim.queryRawTfidf[s.index] ?? 0,
          l2Weight: sim.queryL2Vector[s.index] ?? 0,
          inQuery: true,
        }))
        .sort((a, b) => b.l2Weight - a.l2Weight),
    [sim.termStats, sim.queryRawTfidf, sim.queryL2Vector]
  );

  const step22Rows = useMemo(() => {
    if (!showAllInStep22) return queryActiveTerms;
    return sim.termStats.map((s) => ({
      term: s.term,
      index: s.index,
      queryTf: s.queryTf,
      df: s.df,
      fixedIdf: s.idf,
      rawTfidf: sim.queryRawTfidf[s.index] ?? 0,
      l2Weight: sim.queryL2Vector[s.index] ?? 0,
      inQuery: s.inQuery,
    }));
  }, [showAllInStep22, queryActiveTerms, sim.termStats, sim.queryRawTfidf, sim.queryL2Vector]);

  const step23Rows = useMemo(() => {
    const source = showAllInStep23 ? sim.termStats : sim.termStats.filter((s) => s.inQuery);
    return source.map((s) => {
      const qWeight = sim.queryL2Vector[s.index] ?? 0;
      const docContribs = sim.documents.map((doc) => {
        const docWeight = doc.l2Vector[s.index] ?? 0;
        return {
          docId: doc.docId,
          label: doc.label,
          docWeight,
          product: docWeight * qWeight,
        };
      });
      return {
        index: s.index,
        term: s.term,
        inQuery: s.inQuery,
        qWeight,
        docContribs,
      };
    });
  }, [showAllInStep23, sim.termStats, sim.queryL2Vector, sim.documents]);

  const topRankedPositiveDocId =
    sim.rankedDocuments[0] && sim.rankedDocuments[0].cosineScore > 0
      ? sim.rankedDocuments[0].docId
      : null;

  const stepCodeSpecs = useMemo(
    () =>
      buildStepCodeSpecs({
        mode,
        koreanStrategy,
        docCount: activeDocs.length,
        vocabSize: sim.vocab.length,
        matchedCount: queryActiveTerms.length,
        oovCount: sim.queryOovTokens.length,
        queryRawNorm: sim.queryRawNorm,
      }),
    [
      mode,
      koreanStrategy,
      activeDocs.length,
      sim.vocab.length,
      queryActiveTerms.length,
      sim.queryOovTokens.length,
      sim.queryRawNorm,
    ]
  );

  const variableInspectors = useMemo(
    () => buildVariableInspectors(sim, activeDocs, activeQuery),
    [sim, activeDocs, activeQuery]
  );

  return (
    <section id="simulator" className="pt-5 pb-12 lg:pt-7 lg:pb-14">
      <div className="mx-auto max-w-[1360px] px-6">
        {/* Section Header */}
        <div className="flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between">
          <div className="max-w-3xl">
            <p className="font-mono text-xs font-medium text-emerald-400">
              04 / 08 · 체험 1 · 인터랙티브 2-Phase 실시간 연산 시뮬레이터
            </p>
            <h1 className="mt-1.5 text-2xl font-bold tracking-tight text-slate-50 sm:text-3xl break-keep">
              Train 인덱싱 구축과 Query 실시간 검색 분리 실험
            </h1>
            <p className="mt-2 text-sm leading-relaxed text-slate-400 break-keep sm:text-[15px]">
              실제 검색 시스템(<code className="font-mono text-slate-300">fit_transform</code> vs{' '}
              <code className="font-mono text-slate-300">transform</code>)과 동일하게, 1단계에서
              Train 문서 5건으로 어휘·IDF·문서 행렬을 고정 구축하고 2단계에서 Query를 실시간
              변환해 코사인 유사도를 계산합니다.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2 shrink-0">
            {onNavigate && (
              <>
                <button
                  type="button"
                  onClick={() => onNavigate('node-graph', 'search')}
                  className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-lg border border-slate-700 bg-[#111827] px-3 py-2 text-xs font-medium text-slate-200 hover:border-sky-500/60 hover:text-sky-200 transition-colors cursor-pointer"
                >
                  <span>노드 그래프로 시각화</span>
                  <ArrowRight className="h-3.5 w-3.5 text-sky-400" aria-hidden="true" />
                </button>
                <button
                  type="button"
                  onClick={() => onNavigate('code-review', 'm2')}
                  className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-lg border border-slate-700 bg-[#111827] px-3 py-2 text-xs font-medium text-slate-200 hover:border-emerald-500/60 hover:text-emerald-200 transition-colors cursor-pointer"
                >
                  <Code2 className="h-3.5 w-3.5 text-emerald-400" aria-hidden="true" />
                  <span>M2 TF-IDF 코드</span>
                </button>
              </>
            )}
            <button
              type="button"
              onClick={handleReset}
              className="inline-flex items-center gap-2 whitespace-nowrap shrink-0 rounded-lg border border-slate-700 bg-[#111827] px-3.5 py-2 text-xs font-medium text-slate-200 hover:border-sky-500/60 hover:text-white focus-visible:outline-2 focus-visible:outline-sky-400 transition-colors cursor-pointer"
            >
              <RotateCcw className="h-3.5 w-3.5 text-sky-400" aria-hidden="true" />
              <span>초기화</span>
            </button>
          </div>
        </div>

        {/* Global Simulator Toolbar: Language Switch + Phase Jump */}
        <div className="mt-8 rounded-xl border border-slate-800 bg-[#111827] px-5 py-4">
          <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
            <div className="flex flex-wrap items-center gap-3">
              <span className="text-xs font-medium text-slate-400">언어 전처리 모드</span>
              <div
                role="radiogroup"
                aria-label="언어 모드 전환"
                className="inline-flex rounded-lg bg-[#090E1A] p-1 border border-slate-800"
              >
                <button
                  type="button"
                  role="radio"
                  aria-checked={mode === 'en'}
                  onClick={() => setMode('en')}
                  className={`whitespace-nowrap rounded-md px-3.5 py-1.5 text-xs font-semibold transition-colors ${
                    mode === 'en'
                      ? 'bg-sky-500 text-slate-950'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  영어 모드 (Regex + Stopwords)
                </button>
                <button
                  type="button"
                  role="radio"
                  aria-checked={mode === 'ko'}
                  onClick={() => setMode('ko')}
                  className={`whitespace-nowrap rounded-md px-3.5 py-1.5 text-xs font-semibold transition-colors ${
                    mode === 'ko'
                      ? 'bg-emerald-500 text-slate-950'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  한국어 모드 (공백 vs 형태소 비교)
                </button>
              </div>
            </div>

            {mode === 'ko' ? (
              <div className="flex flex-wrap items-center gap-2.5">
                <span className="text-xs text-slate-400">벡터화 적용 기준:</span>
                <div className="inline-flex rounded-lg bg-[#090E1A] p-1 border border-slate-800">
                  <button
                    type="button"
                    onClick={() => setKoreanStrategy('morpheme')}
                    className={`whitespace-nowrap rounded-md px-3 py-1 text-xs font-medium transition-colors ${
                      koreanStrategy === 'morpheme'
                        ? 'bg-emerald-500/20 text-emerald-300 ring-1 ring-inset ring-emerald-500/40'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    형태소 어근 추출
                  </button>
                  <button
                    type="button"
                    onClick={() => setKoreanStrategy('whitespace')}
                    className={`whitespace-nowrap rounded-md px-3 py-1 text-xs font-medium transition-colors ${
                      koreanStrategy === 'whitespace'
                        ? 'bg-amber-500/20 text-amber-300 ring-1 ring-inset ring-amber-500/40'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    단순 공백 분리
                  </button>
                </div>
              </div>
            ) : (
              <div className="font-mono text-xs text-slate-400">
                regex: (?u)\b\w\w+\b · stopwords: a4-1-en-v1 (123개)
              </div>
            )}
          </div>

          <div className="mt-4 flex flex-wrap items-center justify-between gap-x-4 gap-y-2 border-t border-slate-800/80 pt-3.5 text-xs">
            <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
              <a
                href="#phase-1-indexing"
                className="inline-flex items-center gap-1.5 whitespace-nowrap font-semibold text-emerald-400 hover:text-emerald-300 transition-colors"
              >
                <span>1단계: Train 코퍼스(D1~D5) 인덱싱 구축</span>
              </a>
              <span aria-hidden="true" className="text-slate-700">|</span>
              <a
                href="#phase-2-query"
                className="inline-flex items-center gap-1.5 whitespace-nowrap font-semibold text-sky-400 hover:text-sky-300 transition-colors"
              >
                <span>2단계: Query 실시간 벡터화 및 검색</span>
              </a>
            </div>

            <button
              type="button"
              onClick={handleToggleAllCodes}
              className={`inline-flex items-center gap-1.5 whitespace-nowrap rounded-md border px-2.5 py-1 font-mono text-[11px] font-medium transition-colors ${
                allCodeOpen
                  ? 'border-sky-500/40 bg-sky-500/15 text-sky-300 hover:bg-sky-500/20'
                  : 'border-slate-800 bg-[#090E1A] text-slate-300 hover:border-slate-700 hover:text-white'
              }`}
            >
              <Code2 className="h-3.5 w-3.5" aria-hidden="true" />
              <span>
                {allCodeOpen
                  ? '단계별 라이브러리 코드 모두 접기'
                  : `단계별 라이브러리 코드 모두 펼치기 (${openCodeCount}/${ALL_SIMULATOR_STEP_KEYS.length})`}
              </span>
            </button>
          </div>
        </div>

        {/* =================================================================== */}
        {/* PHASE 1: TRAIN CORPUS (D1~D5) INDEXING BUILD (fit_transform)        */}
        {/* =================================================================== */}
        <div
          id="phase-1-indexing"
          className="mt-8 scroll-mt-20 overflow-hidden rounded-xl border border-emerald-500/30 bg-[#0D1422]"
        >
          {/* Phase 1 Header Banner */}
          <div className="flex flex-col gap-3 border-b border-emerald-500/20 bg-emerald-950/25 px-6 py-5 sm:flex-row sm:items-center sm:justify-between">
            <div>
              <div className="flex items-center gap-2 text-xs font-mono text-emerald-400">
                <Database className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Phase 1 · Offline Indexing (fit_transform)</span>
              </div>
              <h3 className="mt-1.5 text-xl font-bold text-slate-50">
                1단계: Train 코퍼스(D1~D5) 인덱싱 구축
              </h3>
              <p className="mt-1 text-xs leading-relaxed text-slate-300">
                오직 학습 문서 D1~D5만을 사용해 어휘 사전(Vocabulary), Smooth IDF 가중치, 그리고 L2
                정규화된 문서 행렬 <code className="font-mono text-emerald-300">D̂</code>를 사전에
                구축합니다.
              </p>
            </div>
            <div className="flex flex-col items-start gap-2 shrink-0 sm:items-end">
              <div className="text-left font-mono text-xs tabular-nums sm:text-right">
                <div className="text-slate-400">인덱스 크기</div>
                <div className="mt-0.5 text-sm font-semibold text-emerald-300">
                  D̂ shape ({activeDocs.length}, {sim.vocab.length})
                </div>
              </div>
              {onNavigate && (
                <button
                  type="button"
                  onClick={() => onNavigate('code-review', 'm2')}
                  className="inline-flex items-center gap-1.5 whitespace-nowrap rounded-md border border-emerald-500/35 bg-emerald-500/10 px-2.5 py-1 text-[11px] font-medium text-emerald-200 hover:bg-emerald-500/20 transition-colors cursor-pointer"
                >
                  <Code2 className="h-3 w-3" aria-hidden="true" />
                  <span>M2 TF-IDF 실제 코드 보기</span>
                  <ArrowRight className="h-3 w-3" aria-hidden="true" />
                </button>
              )}
            </div>
          </div>

          <div className="divide-y divide-slate-800/80">
            {/* Phase 1 Input: 5 Train Documents */}
            <div className="p-6">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <div className="text-sm font-semibold text-slate-100">
                  학습 문서 코퍼스 입력 (Train Corpus · N = 5)
                </div>
                <span className="text-xs text-slate-400">
                  문서를 수정하면 아래 어휘 사전·IDF·인덱스 행렬이 즉시 재구축됩니다.
                </span>
              </div>
              <div className="mt-3 grid grid-cols-1 gap-2.5 lg:grid-cols-2">
                {activeDocs.map((doc, idx) => (
                  <div
                    key={`${mode}-doc-${idx}`}
                    className={`flex items-center gap-3 rounded-lg border border-slate-800 bg-[#090E1A] px-3.5 py-2.5 focus-within:border-emerald-500/60 ${
                      idx === 4 ? 'lg:col-span-2' : ''
                    }`}
                  >
                    <label
                      htmlFor={`sim-doc-${idx}`}
                      className="font-mono text-xs font-semibold text-emerald-400 shrink-0"
                    >
                      D{idx + 1}
                    </label>
                    <input
                      id={`sim-doc-${idx}`}
                      type="text"
                      value={doc}
                      onChange={(e) => handleDocChange(idx, e.target.value)}
                      className="w-full bg-transparent text-sm text-slate-200 focus:outline-none"
                    />
                  </div>
                ))}
              </div>
            </div>

            {/* Step 1-1: Train Tokenization & Vocabulary Extraction */}
            <div id="step-1" className="p-6">
              <div className="flex flex-col gap-1 sm:flex-row sm:items-center sm:justify-between">
                <div>
                  <div className="font-mono text-xs font-semibold text-emerald-400">
                    Step 1-1 · Tokenization &amp; Vocabulary
                  </div>
                  <h4 className="mt-1 text-base font-semibold text-slate-50">
                    {mode === 'en'
                      ? 'Train 문서 영어 토큰화 및 불용어 필터링'
                      : 'Train 문서 한국어 토큰화 비교 (공백 분리 vs 형태소 어근 추출)'}
                  </h4>
                  <p className="mt-1 text-xs leading-relaxed text-slate-400">
                    {mode === 'en'
                      ? '학습 문서를 소문자로 통일한 뒤 2글자 이상 영문·숫자 단어만 추출하고, 의미 변별력이 낮은 고정 불용어(123개)를 걸러내 어휘 사전(Vocabulary)을 구성합니다.'
                      : '한국어는 조사·어미가 붙어 단순 공백 분리 시 같은 단어가 별도 어휘로 쪼개집니다. 공백 분리와 형태소 어근 추출의 어휘 크기 차이를 직접 비교합니다.'}
                  </p>
                </div>
                <div className="font-mono text-xs text-slate-400 tabular-nums shrink-0">
                  추출 어휘 |V| = <span className="font-semibold text-emerald-400">{sim.vocab.length}</span>개
                </div>
              </div>

              {mode === 'en' && sim.englishDocTraces ? (
                <div className="mt-4 space-y-4">
                  {/* Legend */}
                  <div className="flex flex-wrap items-center gap-x-5 gap-y-2 text-xs text-slate-400">
                    <span className="inline-flex items-center gap-1.5">
                      <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 font-mono text-emerald-300 ring-1 ring-inset ring-emerald-500/30">
                        ✓ 유지
                      </span>
                      <span>2글자 이상 유효 토큰 (3d_x 포함)</span>
                    </span>
                    <span className="inline-flex items-center gap-1.5">
                      <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-slate-400 line-through">
                        × 1글자
                      </span>
                      <span>\b\w\w+\b 미충족 탈락 (예: a)</span>
                    </span>
                    <span className="inline-flex items-center gap-1.5">
                      <span className="rounded bg-rose-500/10 px-1.5 py-0.5 font-mono text-rose-300/90 line-through ring-1 ring-inset ring-rose-500/25">
                        × 불용어
                      </span>
                      <span>a4-1-en-v1 기능어 제거</span>
                    </span>
                    <span className="inline-flex items-center gap-1.5">
                      <span className="rounded bg-amber-500/15 px-1.5 py-0.5 font-mono text-amber-300 ring-1 ring-inset ring-amber-500/40">
                        ⚠ 부정어 손실
                      </span>
                      <span>no / nor / not 제거 주의</span>
                    </span>
                  </div>

                  {trainNegationLoss && (
                    <div className="flex items-start gap-3 rounded-lg border border-amber-500/35 bg-amber-500/10 px-4 py-3 text-xs leading-relaxed text-amber-200">
                      <AlertTriangle
                        className="mt-0.5 h-4 w-4 shrink-0 text-amber-400"
                        aria-hidden="true"
                      />
                      <div>
                        <span className="font-semibold text-amber-300">
                          Train 문서 부정어 손실 감지 (QnA Q4/Q5):{' '}
                        </span>
                        <code className="font-mono">a4-1-en-v1</code> 불용어 규칙에 따라{' '}
                        <code className="font-mono font-semibold text-amber-200">not</code>이 제거되어
                        부정 문맥이 긍정 표현과 동일한 토큰으로 색인됩니다.
                      </div>
                    </div>
                  )}

                  <div className="space-y-2.5">
                    {sim.englishDocTraces.map((trace, i) => (
                      <div
                        key={`en-train-${i}`}
                        className="rounded-lg border border-slate-800 bg-[#090E1A] p-3.5"
                      >
                        <div className="flex flex-wrap items-baseline justify-between gap-2">
                          <div className="flex items-baseline gap-2.5 min-w-0">
                            <span className="font-mono text-xs font-semibold text-emerald-400 shrink-0">
                              D{i + 1}
                            </span>
                            <span className="text-xs text-slate-400 truncate">
                              {trace.raw || '(빈 문서)'}
                            </span>
                          </div>
                          <span className="font-mono text-[11px] text-slate-500 tabular-nums shrink-0">
                            유지 {trace.finalTokens.length} · 1글자 {trace.droppedShortCount} ·
                            불용어 {trace.removedStopwordCount}
                          </span>
                        </div>

                        <div className="mt-2.5 flex flex-wrap gap-1.5">
                          {trace.items.length === 0 ? (
                            <span className="font-mono text-xs text-slate-500">추출된 토큰 없음</span>
                          ) : (
                            trace.items.map((item, idx) => {
                              if (item.status === 'kept') {
                                const hasSpecial =
                                  item.normalized.includes('_') || /\d/.test(item.normalized);
                                return (
                                  <span
                                    key={`d${i}-tok-${idx}`}
                                    title={item.reason}
                                    className="inline-flex items-center gap-1 rounded-md bg-emerald-500/12 px-2 py-0.5 font-mono text-xs text-emerald-300 ring-1 ring-inset ring-emerald-500/30"
                                  >
                                    <span>{item.normalized}</span>
                                    {hasSpecial && (
                                      <span className="text-[10px] text-sky-300">유지</span>
                                    )}
                                  </span>
                                );
                              }
                              if (item.status === 'dropped_short') {
                                return (
                                  <span
                                    key={`d${i}-tok-${idx}`}
                                    title={item.reason}
                                    className="inline-flex items-center gap-1 rounded-md bg-slate-800/90 px-2 py-0.5 font-mono text-xs text-slate-400 ring-1 ring-inset ring-slate-700"
                                  >
                                    <span className="line-through">{item.normalized}</span>
                                    <span className="text-[10px] text-slate-500">1글자 탈락</span>
                                  </span>
                                );
                              }
                              if (item.status === 'negation_stopword') {
                                return (
                                  <span
                                    key={`d${i}-tok-${idx}`}
                                    title={item.reason}
                                    className="inline-flex items-center gap-1 rounded-md bg-amber-500/15 px-2 py-0.5 font-mono text-xs text-amber-200 ring-1 ring-inset ring-amber-500/45"
                                  >
                                    <span className="line-through">{item.normalized}</span>
                                    <span className="text-[10px] font-semibold text-amber-300">
                                      ⚠ 부정어 제거
                                    </span>
                                  </span>
                                );
                              }
                              return (
                                <span
                                  key={`d${i}-tok-${idx}`}
                                  title={item.reason}
                                  className="inline-flex items-center gap-1 rounded-md bg-rose-500/10 px-2 py-0.5 font-mono text-xs text-rose-300/80 ring-1 ring-inset ring-rose-500/20"
                                >
                                  <span className="line-through">{item.normalized}</span>
                                  <span className="text-[10px] text-rose-400/80">불용어</span>
                                </span>
                              );
                            })
                          )}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              ) : (
                sim.koreanDocComparisons &&
                sim.koreanVocabStats && (
                  <div className="mt-4 space-y-4">
                    {/* Korean Vocabulary Size Comparison */}
                    <div className="grid grid-cols-1 gap-4 rounded-lg border border-slate-800 bg-[#090E1A] p-4 lg:grid-cols-12">
                      <div className="lg:col-span-7">
                        <div className="text-xs font-semibold text-slate-200">
                          Train 코퍼스 어휘 사전 크기(Vocabulary Size) 비교
                        </div>
                        <div className="mt-3 space-y-3">
                          <div>
                            <div className="flex items-center justify-between text-xs">
                              <span className="text-amber-300 font-medium">
                                단순 공백/정규식 분리 (조사 미분리)
                              </span>
                              <span className="font-mono font-semibold text-amber-300 tabular-nums">
                                {sim.koreanVocabStats.whitespaceVocab.length}개 어휘
                              </span>
                            </div>
                            <div className="mt-1.5 h-2 w-full overflow-hidden rounded bg-slate-800">
                              <div className="h-full rounded bg-amber-500/80" style={{ width: '100%' }} />
                            </div>
                          </div>

                          <div>
                            <div className="flex items-center justify-between text-xs">
                              <span className="text-emerald-300 font-medium">
                                형태소 어근/조사·어미 분리 시뮬레이션
                              </span>
                              <span className="font-mono font-semibold text-emerald-300 tabular-nums">
                                {sim.koreanVocabStats.morphemeVocab.length}개 어휘 (
                                {sim.koreanVocabStats.reductionPercent >= 0 ? '−' : '+'}
                                {Math.abs(sim.koreanVocabStats.reductionPercent).toFixed(1)}%)
                              </span>
                            </div>
                            <div className="mt-1.5 h-2 w-full overflow-hidden rounded bg-slate-800">
                              <div
                                className="h-full rounded bg-emerald-500 transition-all duration-200"
                                style={{
                                  width: `${
                                    sim.koreanVocabStats.whitespaceVocab.length > 0
                                      ? Math.min(
                                          100,
                                          (sim.koreanVocabStats.morphemeVocab.length /
                                            sim.koreanVocabStats.whitespaceVocab.length) *
                                            100
                                        )
                                      : 0
                                  }%`,
                                }}
                              />
                            </div>
                          </div>
                        </div>
                      </div>

                      <div className="border-t border-slate-800 pt-3 lg:col-span-5 lg:border-t-0 lg:border-l lg:pt-0 lg:pl-5">
                        <div className="text-xs font-semibold text-emerald-400">
                          공통 어근으로 통합된 Train 어휘
                        </div>
                        <div className="mt-2 space-y-1.5">
                          {sim.koreanVocabStats.unifiedRootGroups.slice(0, 5).map((group) => (
                            <div
                              key={group.root}
                              className="flex flex-wrap items-center gap-1.5 font-mono text-xs"
                            >
                              <span className="rounded bg-emerald-500/15 px-2 py-0.5 font-semibold text-emerald-300 ring-1 ring-inset ring-emerald-500/30">
                                {group.root}
                              </span>
                              <span className="text-slate-500">←</span>
                              <span className="text-slate-300">{group.variants.join(', ')}</span>
                            </div>
                          ))}
                        </div>
                      </div>
                    </div>

                    {/* Korean Train Docs Side-by-Side */}
                    <div className="space-y-2.5">
                      {sim.koreanDocComparisons.map((comp, i) => (
                        <div
                          key={`ko-train-${i}`}
                          className="rounded-lg border border-slate-800 bg-[#090E1A] p-3.5"
                        >
                          <div className="flex items-baseline gap-2.5">
                            <span className="font-mono text-xs font-semibold text-emerald-400 shrink-0">
                              D{i + 1}
                            </span>
                            <span className="text-xs text-slate-400">{activeDocs[i]}</span>
                          </div>
                          <div className="mt-2.5 grid grid-cols-1 gap-3 md:grid-cols-2">
                            <div className="rounded-md border border-slate-800/90 bg-[#111827] p-2.5">
                              <div className="flex items-center justify-between text-[11px]">
                                <span className="font-medium text-amber-300">단순 공백 분리</span>
                                <span className="font-mono text-slate-500 tabular-nums">
                                  {comp.whitespaceTokens.length}토큰
                                </span>
                              </div>
                              <div className="mt-1.5 flex flex-wrap gap-1.5">
                                {comp.whitespaceTokens.map((tok, ti) => (
                                  <span
                                    key={`ko-ws-${i}-${ti}`}
                                    className="rounded bg-amber-500/10 px-2 py-0.5 font-mono text-xs text-amber-200 ring-1 ring-inset ring-amber-500/25"
                                  >
                                    {tok}
                                  </span>
                                ))}
                              </div>
                            </div>

                            <div className="rounded-md border border-slate-800/90 bg-[#111827] p-2.5">
                              <div className="flex items-center justify-between text-[11px]">
                                <span className="font-medium text-emerald-300">
                                  형태소 어근 추출
                                </span>
                                <span className="font-mono text-slate-500 tabular-nums">
                                  {comp.morphemeTokens.length}토큰
                                </span>
                              </div>
                              <div className="mt-1.5 flex flex-wrap gap-1.5">
                                {comp.morphemeItems.map((item, ti) =>
                                  item.status === 'dropped_stopword' ? (
                                    <span
                                      key={`ko-mp-${i}-${ti}`}
                                      className="rounded bg-slate-800 px-2 py-0.5 font-mono text-xs text-slate-500 line-through"
                                    >
                                      {item.surface}
                                    </span>
                                  ) : (
                                    <span
                                      key={`ko-mp-${i}-${ti}`}
                                      className="inline-flex items-center gap-1 rounded bg-emerald-500/12 px-2 py-0.5 font-mono text-xs text-emerald-300 ring-1 ring-inset ring-emerald-500/30"
                                    >
                                      <span>{item.stem}</span>
                                      {item.strippedSuffix && (
                                        <span className="text-[10px] text-slate-400 line-through">
                                          -{item.strippedSuffix}
                                        </span>
                                      )}
                                    </span>
                                  )
                                )}
                              </div>
                            </div>
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                )
              )}

              {/* Locked Train Vocabulary */}
              <div className="mt-4 border-t border-slate-800/80 pt-4">
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                  <span className="inline-flex items-center gap-1.5 font-semibold text-slate-200">
                    <Lock className="h-3.5 w-3.5 text-emerald-400" aria-hidden="true" />
                    <span>고정 학습 어휘 사전 (Train Vocabulary · 알파벳/가나다 순 인덱스)</span>
                  </span>
                  <span className="font-mono text-slate-400 tabular-nums">
                    총 {sim.vocab.length}개 차원
                  </span>
                </div>
                <div className="mt-2.5 flex flex-wrap gap-1.5">
                  {sim.vocab.map((term, idx) => (
                    <span
                      key={`train-vocab-${term}`}
                      className="inline-flex items-center gap-1 rounded bg-[#090E1A] px-2 py-0.5 font-mono text-[11px] text-slate-300 ring-1 ring-inset ring-slate-800 tabular-nums"
                    >
                      <span className="text-slate-500">{idx}:</span>
                      <span>{term}</span>
                    </span>
                  ))}
                </div>
              </div>

              <StepCodeAccordion
                stepId="step1-1"
                phase={1}
                librariesSummary={stepCodeSpecs['step1-1'].librariesSummary}
                isOpen={openCodeSteps['step1-1']}
                onToggle={() => toggleCodeStep('step1-1')}
                variants={stepCodeSpecs['step1-1'].variants}
                inspectors={variableInspectors}
              />
            </div>

            {/* Step 1-2: Train TF, DF, Smooth IDF Table */}
            <div id="step-2" className="p-6">
              <div className="flex flex-col gap-3 md:flex-row md:items-center md:justify-between">
                <div>
                  <div className="font-mono text-xs font-semibold text-emerald-400">
                    Step 1-2 · Train TF · DF · Smooth IDF
                  </div>
                  <h4 className="mt-1 text-base font-semibold text-slate-50">
                    Train 문서 기준 단어별 TF, DF, Smooth IDF 학습 표
                  </h4>
                  <p className="mt-1 text-xs leading-relaxed text-slate-400">
                    각 문서 내 출현 횟수(<strong className="font-medium text-slate-300">TF</strong>)와 등장 문서 수(<strong className="font-medium text-slate-300">DF</strong>)를 집계해, 여러 문서에 흔히 나오는 단어는 낮추고 소수 문서의 핵심어는 높이는 <strong className="font-medium text-emerald-300">Smooth IDF</strong>를 계산합니다.
                    <span className="ml-1.5 font-mono text-[11px] text-slate-500">
                      idf(t) = ln((1+{activeDocs.length})/(1+df)) + 1 · Query 미포함
                    </span>
                  </p>
                </div>

                <div className="inline-flex rounded-lg bg-[#090E1A] p-1 border border-slate-800 self-start md:self-auto">
                  <button
                    type="button"
                    onClick={() => setOnlyMatchedInStep2(false)}
                    className={`whitespace-nowrap rounded-md px-3 py-1 text-xs font-medium transition-colors ${
                      !onlyMatchedInStep2
                        ? 'bg-slate-800 text-slate-100'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    전체 어휘 ({sim.termStats.length})
                  </button>
                  <button
                    type="button"
                    onClick={() => setOnlyMatchedInStep2(true)}
                    className={`whitespace-nowrap rounded-md px-3 py-1 text-xs font-medium transition-colors ${
                      onlyMatchedInStep2
                        ? 'bg-sky-500/20 text-sky-300'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    현재 Query 관련 어휘만 ({sim.termStats.filter((t) => t.inQuery).length})
                  </button>
                </div>
              </div>

              <div className="mt-4 max-h-[300px] overflow-auto rounded-lg border border-slate-800">
                <table className="w-full border-collapse text-left font-mono text-xs tabular-nums">
                  <thead className="sticky top-0 z-10 bg-[#0D1424] text-slate-400">
                    <tr className="border-b border-slate-800">
                      <th className="px-3 py-2.5 font-medium">Idx</th>
                      <th className="px-3 py-2.5 font-medium">Term</th>
                      {activeDocs.map((_, i) => (
                        <th key={`th-tr-d-${i}`} className="px-2.5 py-2.5 text-right font-medium">
                          D{i + 1} TF
                        </th>
                      ))}
                      <th className="px-2.5 py-2.5 text-right font-medium">DF(t)</th>
                      <th className="px-3 py-2.5 text-right font-medium text-emerald-400">
                        Smooth IDF (고정)
                      </th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70">
                    {visibleTermStats.map((stat) => {
                      const ratio = (1 + activeDocs.length) / (1 + stat.df);
                      const lnVal = Math.log(ratio);
                      const matchedDocLabels = stat.docTfs
                        .map((tf, di) => (tf > 0 ? `D${di + 1}` : null))
                        .filter(Boolean)
                        .join(', ');

                      return (
                        <tr
                          key={`tr-stat-${stat.term}`}
                          className="bg-[#090E1A] text-slate-300 hover:bg-slate-900/60"
                        >
                          <td className="px-3 py-2 text-slate-500">{stat.index}</td>
                          <td className="px-3 py-2 font-semibold text-slate-200">{stat.term}</td>
                          {stat.docTfs.map((tf, di) => (
                            <td
                              key={`tr-${stat.term}-d${di}`}
                              className={`px-2.5 py-2 text-right ${
                                tf > 0 ? 'text-slate-100 font-medium' : 'text-slate-600'
                              }`}
                            >
                              {tf}
                            </td>
                          ))}
                          <td className="px-2.5 py-2 text-right text-slate-300">
                            <FormulaTooltip
                              label="문서 빈도 DF(t)"
                              formula={
                                <span>
                                  df({stat.term}) = 등장 문서 수 ({matchedDocLabels || '없음'})
                                </span>
                              }
                              result={`= ${stat.df} / ${activeDocs.length}개 문서`}
                              accent="emerald"
                            >
                              {stat.df}
                            </FormulaTooltip>
                          </td>
                          <td className="px-3 py-2 text-right font-semibold text-emerald-300">
                            <FormulaTooltip
                              label="Smooth IDF 계산식"
                              formula={
                                <span className="inline-flex items-center gap-1">
                                  <span>idf({stat.term}) = ln</span>
                                  <MathParen>
                                    <MathFrac
                                      num={`1 + ${activeDocs.length}`}
                                      den={`1 + ${stat.df}`}
                                    />
                                  </MathParen>
                                  <span>+ 1</span>
                                </span>
                              }
                              steps={`= ln(${1 + activeDocs.length} / ${1 + stat.df}) + 1 = ${lnVal.toFixed(4)} + 1`}
                              result={`= ${stat.idf.toFixed(6)}`}
                              accent="emerald"
                            >
                              {stat.idf.toFixed(6)}
                            </FormulaTooltip>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              <StepCodeAccordion
                stepId="step1-2"
                phase={1}
                librariesSummary={stepCodeSpecs['step1-2'].librariesSummary}
                isOpen={openCodeSteps['step1-2']}
                onToggle={() => toggleCodeStep('step1-2')}
                variants={stepCodeSpecs['step1-2'].variants}
                inspectors={variableInspectors}
              />
            </div>

            {/* Step 1-3: Train Raw TF-IDF Matrix (DTM) */}
            <div id="step-3" className="p-6">
              <div className="flex flex-col gap-3 xl:flex-row xl:items-end xl:justify-between">
                <div>
                  <div className="font-mono text-xs font-semibold text-emerald-400">
                    Step 1-3 · Train Raw TF-IDF Matrix (DTM)
                  </div>
                  <h4 className="mt-1 text-base font-semibold text-slate-50">
                    문서별 Raw TF-IDF 행렬 (X[d, t] = tf × idf)
                  </h4>
                  <p className="mt-1 text-xs leading-relaxed text-slate-400 break-keep">
                    Step 1-2의 TF 행렬에 Smooth IDF 열 벡터를 브로드캐스팅 곱해 전체 어휘 차원의 Raw TF-IDF 행렬을 계산합니다. 문서에 없는 단어 칸은 <code className="font-mono text-slate-300">0</code>으로 채워지는 희소 행렬입니다.
                  </p>
                  <div className="mt-1.5 flex flex-wrap items-center gap-x-3 gap-y-1 font-mono text-[11px] text-slate-400 tabular-nums">
                    <span>
                      {matrixLayout === 'horizontal'
                        ? `NumPy 실제 shape: X (${activeDocs.length}×${sim.vocab.length}) · 열 폭 56px 압축`
                        : `표시: Xᵀ (${sim.vocab.length}×${activeDocs.length}) · NumPy 실제 shape: (${activeDocs.length}, ${sim.vocab.length})`}
                    </span>
                    <span aria-hidden="true" className="text-slate-700">·</span>
                    <span className="text-emerald-300/90">raw = counts * idf</span>
                    <span aria-hidden="true" className="text-slate-700">·</span>
                    <span>
                      비영 {step3NonZeroTotal}/{activeDocs.length * sim.vocab.length}
                    </span>
                  </div>
                </div>

                <div className="flex flex-wrap items-center gap-2 self-start xl:self-auto shrink-0">
                  <MatrixLayoutControls
                    matrixLayout={matrixLayout}
                    onChangeLayout={setMatrixLayout}
                    headerStyle={headerStyle}
                    onChangeHeaderStyle={setHeaderStyle}
                    horizontalLabel={`가로 (${activeDocs.length}×${sim.vocab.length})`}
                    verticalLabel={`세로 (${sim.vocab.length}×${activeDocs.length})`}
                  />

                  <div className="inline-flex rounded-lg bg-[#090E1A] p-1 border border-slate-800">
                    <button
                      type="button"
                      onClick={() => setOnlyMatchedInStep3(false)}
                      className={`whitespace-nowrap rounded-md px-2.5 py-1 text-[11px] font-medium transition-colors cursor-pointer ${
                        !onlyMatchedInStep3
                          ? 'bg-slate-800 text-slate-100'
                          : 'text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      전체 어휘 ({sim.termStats.length})
                    </button>
                    <button
                      type="button"
                      onClick={() => setOnlyMatchedInStep3(true)}
                      className={`whitespace-nowrap rounded-md px-2.5 py-1 text-[11px] font-medium transition-colors cursor-pointer ${
                        onlyMatchedInStep3
                          ? 'bg-sky-500/20 text-sky-300'
                          : 'text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      Query 관련 ({matchedQueryTermCount})
                    </button>
                  </div>
                </div>
              </div>

              {matrixLayout === 'horizontal' ? (
                <div className="mt-4 overflow-x-auto rounded-lg border border-slate-800">
                  {visibleStep3Terms.length === 0 ? (
                    <div className="bg-[#090E1A] px-4 py-6 text-center font-mono text-xs text-slate-500">
                      현재 Query와 매칭된 어휘가 없습니다. 상단에서 [전체 어휘]를 선택하면 전체{' '}
                      {sim.vocab.length}차원을 확인할 수 있습니다.
                    </div>
                  ) : (
                    <table className="w-max min-w-full border-collapse text-right font-mono text-[11px] tabular-nums">
                      <thead>
                        <tr className="border-b border-slate-800 bg-[#0D1424] text-slate-400">
                          <th className="sticky left-0 z-20 w-[64px] min-w-[64px] bg-[#0D1424] px-3 py-2 text-left align-bottom font-semibold text-slate-200 border-r border-slate-800">
                            문서
                          </th>
                          {visibleStep3Terms.map((stat) => (
                            <CompactTermHeaderCell
                              key={`s3h-th-${stat.term}`}
                              index={stat.index}
                              term={stat.term}
                              inQuery={stat.inQuery}
                              headerStyle={headerStyle}
                            />
                          ))}
                          {headerStyle === 'angled' && (
                            <th aria-hidden="true" className="w-8 min-w-8 bg-[#0D1424]" />
                          )}
                          <th className="sticky right-0 z-20 w-[86px] min-w-[86px] bg-[#0D1424] px-3 py-2 text-right align-bottom font-semibold text-emerald-300 border-l border-slate-800 shadow-[-6px_0_12px_-6px_rgba(0,0,0,0.65)]">
                            ||d||₂
                          </th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800/70">
                        {sim.documents.map((doc) => {
                          const isZero = doc.rawNorm === 0;
                          const rawSq = formatSqSumTerms(doc.rawTfidf);
                          return (
                            <tr
                              key={`s3h-row-${doc.docId}`}
                              className="bg-[#090E1A] hover:bg-slate-900/50"
                            >
                              <td className="sticky left-0 z-10 bg-[#0D1424] px-3 py-2 text-left font-semibold text-emerald-300 border-r border-slate-800 whitespace-nowrap">
                                {doc.label}
                              </td>
                              {visibleStep3Terms.map((stat) => {
                                const val = doc.rawTfidf[stat.index] ?? 0;
                                const tf = stat.docTfs[doc.docId - 1] ?? 0;
                                const intensity = val > 0 ? Math.max(0.1, val / maxRawTfidf) : 0;
                                return (
                                  <td
                                    key={`s3h-${doc.docId}-${stat.index}`}
                                    className="w-[56px] min-w-[56px] px-1.5 py-2 whitespace-nowrap border-l border-slate-800/40"
                                    style={
                                      val > 0
                                        ? {
                                            backgroundColor: `rgba(16, 185, 129, ${(intensity * 0.22).toFixed(3)})`,
                                          }
                                        : undefined
                                    }
                                  >
                                    {val > 0 ? (
                                      <FormulaTooltip
                                        label={`Raw TF-IDF (${doc.label}, ${stat.term})`}
                                        formula={
                                          <span>
                                            X[{doc.label}, {stat.term}] = tf × idf = {tf} ×{' '}
                                            {stat.idf.toFixed(4)}
                                          </span>
                                        }
                                        result={`= ${val.toFixed(4)}`}
                                        accent="emerald"
                                        className="font-semibold text-emerald-200"
                                      >
                                        {val.toFixed(4)}
                                      </FormulaTooltip>
                                    ) : (
                                      <span className="text-slate-700">0</span>
                                    )}
                                  </td>
                                );
                              })}
                              {headerStyle === 'angled' && <td aria-hidden="true" className="w-8" />}
                              <td
                                className={`sticky right-0 z-10 bg-[#0D1424] px-3 py-2 font-semibold whitespace-nowrap border-l border-slate-800 shadow-[-6px_0_12px_-6px_rgba(0,0,0,0.65)] ${
                                  isZero ? 'text-rose-400' : 'text-emerald-300'
                                }`}
                              >
                                <FormulaTooltip
                                  label={`${doc.label} L2 노름 계산식`}
                                  formula={
                                    <span>
                                      ||d{doc.docId}||₂ = √({rawSq.expr})
                                    </span>
                                  }
                                  steps={`= √(${rawSq.sumSq.toFixed(4)})`}
                                  result={`= ${doc.rawNorm.toFixed(4)}`}
                                  accent="emerald"
                                >
                                  {doc.rawNorm.toFixed(4)}
                                </FormulaTooltip>
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  )}
                </div>
              ) : (
                <div className="mt-4 max-h-[340px] overflow-auto rounded-lg border border-slate-800">
                  <table className="w-full border-collapse text-left font-mono text-xs tabular-nums">
                    <thead className="sticky top-0 z-10 bg-[#0D1424] text-slate-400">
                      <tr className="border-b border-slate-800">
                        <th className="px-3 py-2.5 font-medium">Idx</th>
                        <th className="px-3 py-2.5 font-medium">Term</th>
                        {sim.documents.map((doc) => (
                          <th
                            key={`s3-th-${doc.docId}`}
                            className="px-2.5 py-2.5 text-right font-medium text-emerald-300/90"
                          >
                            {doc.label}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/70">
                      {visibleStep3Terms.length === 0 ? (
                        <tr className="bg-[#090E1A]">
                          <td
                            colSpan={2 + sim.documents.length}
                            className="px-4 py-6 text-center text-xs text-slate-500"
                          >
                            현재 Query와 매칭된 어휘가 없습니다. 상단에서 [전체 어휘]를 선택하면 전체{' '}
                            {sim.vocab.length}차원을 확인할 수 있습니다.
                          </td>
                        </tr>
                      ) : (
                        visibleStep3Terms.map((stat) => (
                          <tr
                            key={`s3-row-${stat.term}`}
                            className="bg-[#090E1A] text-slate-300 hover:bg-slate-900/60"
                          >
                            <td className="px-3 py-2 text-slate-500">{stat.index}</td>
                            <td
                              className={`px-3 py-2 font-semibold ${
                                stat.inQuery ? 'text-sky-300' : 'text-slate-200'
                              }`}
                            >
                              {stat.term}
                            </td>
                            {sim.documents.map((doc, di) => {
                              const val = doc.rawTfidf[stat.index] ?? 0;
                              const tf = stat.docTfs[di] ?? 0;
                              const intensity = val > 0 ? Math.max(0.1, val / maxRawTfidf) : 0;
                              return (
                                <td
                                  key={`s3-${stat.term}-d${doc.docId}`}
                                  className="px-2.5 py-2 text-right"
                                  style={
                                    val > 0
                                      ? {
                                          backgroundColor: `rgba(16, 185, 129, ${(intensity * 0.16).toFixed(3)})`,
                                        }
                                      : undefined
                                  }
                                >
                                  {val > 0 ? (
                                    <FormulaTooltip
                                      label={`Raw TF-IDF (${doc.label}, ${stat.term})`}
                                      formula={
                                        <span>
                                          X[{doc.label}, {stat.term}] = tf × idf = {tf} ×{' '}
                                          {stat.idf.toFixed(4)}
                                        </span>
                                      }
                                      result={`= ${val.toFixed(4)}`}
                                      accent="emerald"
                                      className="font-semibold text-emerald-200"
                                    >
                                      {val.toFixed(4)}
                                    </FormulaTooltip>
                                  ) : (
                                    <span className="text-slate-700">0</span>
                                  )}
                                </td>
                              );
                            })}
                          </tr>
                        ))
                      )}
                    </tbody>
                    <tfoot className="sticky bottom-0 z-10 bg-[#0D1424] text-slate-200 shadow-[0_-1px_0_0_rgba(51,65,85,0.8)]">
                      <tr>
                        <td colSpan={2} className="px-3 py-2.5 font-semibold text-emerald-300">
                          L2 노름 ||d||₂ = √Σ(x²)
                        </td>
                        {sim.documents.map((doc) => {
                          const isZero = doc.rawNorm === 0;
                          const rawSq = formatSqSumTerms(doc.rawTfidf);
                          return (
                            <td
                              key={`s3-norm-${doc.docId}`}
                              className={`px-2.5 py-2.5 text-right font-semibold ${
                                isZero ? 'text-rose-400' : 'text-emerald-300'
                              }`}
                            >
                              <FormulaTooltip
                                label={`${doc.label} L2 노름 계산식`}
                                formula={
                                  <span>
                                    ||d{doc.docId}||₂ = √({rawSq.expr})
                                  </span>
                                }
                                steps={`= √(${rawSq.sumSq.toFixed(4)})`}
                                result={`= ${doc.rawNorm.toFixed(4)}`}
                                accent="emerald"
                              >
                                {doc.rawNorm.toFixed(4)}
                              </FormulaTooltip>
                            </td>
                          );
                        })}
                      </tr>
                    </tfoot>
                  </table>
                </div>
              )}

              <StepCodeAccordion
                stepId="step1-3"
                phase={1}
                librariesSummary={stepCodeSpecs['step1-3'].librariesSummary}
                isOpen={openCodeSteps['step1-3']}
                onToggle={() => toggleCodeStep('step1-3')}
                variants={stepCodeSpecs['step1-3'].variants}
                inspectors={variableInspectors}
              />
            </div>

            {/* Step 1-4: Train L2 Normalization -> Index Matrix D̂ */}
            <div id="step-4" className="p-6">
              <div className="flex flex-col gap-3 xl:flex-row xl:items-end xl:justify-between">
                <div>
                  <div className="font-mono text-xs font-semibold text-emerald-400">
                    Step 1-4 · Train L2 Normalization (Index Matrix D̂)
                  </div>
                  <h4 className="mt-1 text-base font-semibold text-slate-50">
                    문서별 L2 정규화 단위 벡터 구축 (||d̂||₂ = 1.0000)
                  </h4>
                  <p className="mt-1 text-xs leading-relaxed text-slate-400 break-keep">
                    Step 1-3의 각 문서 행을 자신의 L2 노름(<code className="font-mono text-slate-300">||d||₂</code>)으로 나누어 길이 <code className="font-mono text-emerald-300">1.0000</code>의 단위 벡터 행렬 <code className="font-mono text-emerald-300">D̂</code>를 만듭니다. 영벡터(<code className="font-mono text-slate-300">||d||₂=0</code>)는 0으로 나누지 않고 그대로 유지합니다.
                  </p>
                  <div className="mt-1.5 flex flex-wrap items-center gap-x-3 gap-y-1 font-mono text-[11px] text-slate-400 tabular-nums">
                    <span>
                      {matrixLayout === 'horizontal'
                        ? `NumPy 실제 shape: D̂ (${activeDocs.length}×${sim.vocab.length}) · 열 폭 56px 압축`
                        : `표시: D̂ᵀ (${sim.vocab.length}×${activeDocs.length}) · NumPy 실제 shape: (${activeDocs.length}, ${sim.vocab.length})`}
                    </span>
                    <span aria-hidden="true" className="text-slate-700">·</span>
                    <span className="text-emerald-300/90">D_hat = raw / norms[:, None]</span>
                  </div>
                </div>

                <div className="flex flex-wrap items-center gap-2 self-start xl:self-auto shrink-0">
                  <MatrixLayoutControls
                    matrixLayout={matrixLayout}
                    onChangeLayout={setMatrixLayout}
                    headerStyle={headerStyle}
                    onChangeHeaderStyle={setHeaderStyle}
                    horizontalLabel={`가로 (${activeDocs.length}×${sim.vocab.length})`}
                    verticalLabel={`세로 (${sim.vocab.length}×${activeDocs.length})`}
                  />

                  <div className="inline-flex rounded-lg bg-[#090E1A] p-1 border border-slate-800">
                    <button
                      type="button"
                      onClick={() => setOnlyMatchedInStep4(false)}
                      className={`whitespace-nowrap rounded-md px-2.5 py-1 text-[11px] font-medium transition-colors cursor-pointer ${
                        !onlyMatchedInStep4
                          ? 'bg-slate-800 text-slate-100'
                          : 'text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      전체 어휘 ({sim.termStats.length})
                    </button>
                    <button
                      type="button"
                      onClick={() => setOnlyMatchedInStep4(true)}
                      className={`whitespace-nowrap rounded-md px-2.5 py-1 text-[11px] font-medium transition-colors cursor-pointer ${
                        onlyMatchedInStep4
                          ? 'bg-sky-500/20 text-sky-300'
                          : 'text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      Query 관련 ({matchedQueryTermCount})
                    </button>
                  </div>
                </div>
              </div>

              {matrixLayout === 'horizontal' ? (
                <div className="mt-4 overflow-x-auto rounded-lg border border-slate-800">
                  {visibleStep4Terms.length === 0 ? (
                    <div className="bg-[#090E1A] px-4 py-6 text-center font-mono text-xs text-slate-500">
                      현재 Query와 매칭된 어휘가 없습니다. 상단에서 [전체 어휘]를 선택하면 전체{' '}
                      {sim.vocab.length}차원을 확인할 수 있습니다.
                    </div>
                  ) : (
                    <table className="w-max min-w-full border-collapse text-right font-mono text-[11px] tabular-nums">
                      <thead>
                        <tr className="border-b border-slate-800 bg-[#0D1424] text-slate-400">
                          <th className="sticky left-0 z-20 w-[64px] min-w-[64px] bg-[#0D1424] px-3 py-2 text-left align-bottom font-semibold text-slate-200 border-r border-slate-800">
                            문서
                          </th>
                          {visibleStep4Terms.map((stat) => (
                            <CompactTermHeaderCell
                              key={`s4h-th-${stat.term}`}
                              index={stat.index}
                              term={stat.term}
                              inQuery={stat.inQuery}
                              headerStyle={headerStyle}
                            />
                          ))}
                          {headerStyle === 'angled' && (
                            <th aria-hidden="true" className="w-8 min-w-8 bg-[#0D1424]" />
                          )}
                          <th className="sticky right-0 z-20 w-[124px] min-w-[124px] bg-[#0D1424] px-3 py-2 text-right align-bottom font-semibold text-emerald-300 border-l border-slate-800 shadow-[-6px_0_12px_-6px_rgba(0,0,0,0.65)] whitespace-nowrap">
                            ||d||₂ → ||d̂||₂
                          </th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800/70">
                        {sim.documents.map((doc) => {
                          const isZero = doc.rawNorm === 0;
                          const l2Sq = formatSqSumTerms(doc.l2Vector);
                          return (
                            <tr
                              key={`s4h-row-${doc.docId}`}
                              className="bg-[#090E1A] hover:bg-slate-900/50"
                            >
                              <td className="sticky left-0 z-10 bg-[#0D1424] px-3 py-2 text-left font-semibold text-emerald-300 border-r border-slate-800 whitespace-nowrap">
                                {doc.label}
                              </td>
                              {visibleStep4Terms.map((stat) => {
                                const rawVal = doc.rawTfidf[stat.index] ?? 0;
                                const val = doc.l2Vector[stat.index] ?? 0;
                                return (
                                  <td
                                    key={`s4h-${doc.docId}-${stat.index}`}
                                    className="w-[56px] min-w-[56px] px-1.5 py-2 whitespace-nowrap border-l border-slate-800/40"
                                    style={
                                      val > 0
                                        ? {
                                            backgroundColor: `rgba(16, 185, 129, ${(Math.max(0.08, val) * 0.24).toFixed(3)})`,
                                          }
                                        : undefined
                                    }
                                  >
                                    {val > 0 ? (
                                      <FormulaTooltip
                                        label={`L2 정규화 (${doc.label}, ${stat.term})`}
                                        formula={
                                          <span className="inline-flex items-center gap-1">
                                            <span>d̂{doc.docId}[{stat.term}] =</span>
                                            <MathFrac
                                              num={rawVal.toFixed(4)}
                                              den={doc.rawNorm.toFixed(4)}
                                            />
                                          </span>
                                        }
                                        steps={`= raw(${rawVal.toFixed(4)}) ÷ ||d${doc.docId}||₂(${doc.rawNorm.toFixed(4)})`}
                                        result={`= ${val.toFixed(4)}`}
                                        accent="emerald"
                                        className="font-semibold text-emerald-200"
                                      >
                                        {val.toFixed(4)}
                                      </FormulaTooltip>
                                    ) : (
                                      <span className="text-slate-700">0</span>
                                    )}
                                  </td>
                                );
                              })}
                              {headerStyle === 'angled' && <td aria-hidden="true" className="w-8" />}
                              <td className="sticky right-0 z-10 bg-[#0D1424] px-3 py-2 text-right whitespace-nowrap border-l border-slate-800 shadow-[-6px_0_12px_-6px_rgba(0,0,0,0.65)]">
                                <FormulaTooltip
                                  label={`${doc.label} 단위 벡터 검증 ||d̂||₂`}
                                  formula={
                                    isZero ? (
                                      <span>영벡터(||d||₂ = 0) → 나눗셈 생략</span>
                                    ) : (
                                      <span>
                                        ||d̂{doc.docId}||₂ = √({l2Sq.expr})
                                      </span>
                                    )
                                  }
                                  steps={
                                    isZero
                                      ? undefined
                                      : `||d||₂ = ${doc.rawNorm.toFixed(4)} → √(${l2Sq.sumSq.toFixed(4)})`
                                  }
                                  result={`= ${doc.normalizedNorm.toFixed(4)}`}
                                  accent="emerald"
                                >
                                  <span className="text-slate-400">{doc.rawNorm.toFixed(2)}</span>
                                  <span className="mx-1 text-slate-600">→</span>
                                  <span
                                    className={
                                      isZero
                                        ? 'font-semibold text-rose-400'
                                        : 'font-semibold text-emerald-300'
                                    }
                                  >
                                    {doc.normalizedNorm.toFixed(4)}
                                  </span>
                                </FormulaTooltip>
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  )}
                </div>
              ) : (
                <div className="mt-4 max-h-[340px] overflow-auto rounded-lg border border-slate-800">
                  <table className="w-full border-collapse text-left font-mono text-xs tabular-nums">
                    <thead className="sticky top-0 z-10 bg-[#0D1424] text-slate-400">
                      <tr className="border-b border-slate-800">
                        <th className="px-3 py-2.5 font-medium">Idx</th>
                        <th className="px-3 py-2.5 font-medium">Term</th>
                        {sim.documents.map((doc) => (
                          <th
                            key={`s4-th-${doc.docId}`}
                            className="px-2.5 py-2.5 text-right font-medium text-emerald-300/90"
                          >
                            {doc.label}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/70">
                      {visibleStep4Terms.length === 0 ? (
                        <tr className="bg-[#090E1A]">
                          <td
                            colSpan={2 + sim.documents.length}
                            className="px-4 py-6 text-center text-xs text-slate-500"
                          >
                            현재 Query와 매칭된 어휘가 없습니다. 상단에서 [전체 어휘]를 선택하면 전체{' '}
                            {sim.vocab.length}차원을 확인할 수 있습니다.
                          </td>
                        </tr>
                      ) : (
                        visibleStep4Terms.map((stat) => (
                          <tr
                            key={`s4-row-${stat.term}`}
                            className="bg-[#090E1A] text-slate-300 hover:bg-slate-900/60"
                          >
                            <td className="px-3 py-2 text-slate-500">{stat.index}</td>
                            <td
                              className={`px-3 py-2 font-semibold ${
                                stat.inQuery ? 'text-sky-300' : 'text-slate-200'
                              }`}
                            >
                              {stat.term}
                            </td>
                            {sim.documents.map((doc) => {
                              const rawVal = doc.rawTfidf[stat.index] ?? 0;
                              const val = doc.l2Vector[stat.index] ?? 0;
                              return (
                                <td
                                  key={`s4-${stat.term}-d${doc.docId}`}
                                  className="px-2.5 py-2 text-right"
                                  style={
                                    val > 0
                                      ? {
                                          backgroundColor: `rgba(16, 185, 129, ${(Math.max(0.08, val) * 0.22).toFixed(3)})`,
                                        }
                                      : undefined
                                  }
                                >
                                  {val > 0 ? (
                                    <FormulaTooltip
                                      label={`L2 정규화 (${doc.label}, ${stat.term})`}
                                      formula={
                                        <span className="inline-flex items-center gap-1">
                                          <span>d̂{doc.docId}[{stat.term}] =</span>
                                          <MathFrac
                                            num={rawVal.toFixed(4)}
                                            den={doc.rawNorm.toFixed(4)}
                                          />
                                        </span>
                                      }
                                      steps={`= raw(${rawVal.toFixed(4)}) ÷ ||d${doc.docId}||₂(${doc.rawNorm.toFixed(4)})`}
                                      result={`= ${val.toFixed(4)}`}
                                      accent="emerald"
                                      className="font-semibold text-emerald-200"
                                    >
                                      {val.toFixed(4)}
                                    </FormulaTooltip>
                                  ) : (
                                    <span className="text-slate-700">0</span>
                                  )}
                                </td>
                              );
                            })}
                          </tr>
                        ))
                      )}
                    </tbody>
                    <tfoot className="sticky bottom-0 z-10 bg-[#0D1424] text-slate-200 shadow-[0_-1px_0_0_rgba(51,65,85,0.8)]">
                      <tr>
                        <td colSpan={2} className="px-3 py-2.5 font-semibold text-emerald-300">
                          ||d||₂ → ||d̂||₂
                        </td>
                        {sim.documents.map((doc) => {
                          const isZero = doc.rawNorm === 0;
                          const l2Sq = formatSqSumTerms(doc.l2Vector);
                          return (
                            <td
                              key={`s4-norm-${doc.docId}`}
                              className="px-2.5 py-2.5 text-right whitespace-nowrap"
                            >
                              <FormulaTooltip
                                label={`${doc.label} 단위 벡터 검증 ||d̂||₂`}
                                formula={
                                  isZero ? (
                                    <span>영벡터(||d||₂ = 0) → 나눗셈 생략</span>
                                  ) : (
                                    <span>
                                      ||d̂{doc.docId}||₂ = √({l2Sq.expr})
                                    </span>
                                  )
                                }
                                steps={
                                  isZero
                                    ? undefined
                                    : `||d||₂ = ${doc.rawNorm.toFixed(4)} → √(${l2Sq.sumSq.toFixed(4)})`
                                }
                                result={`= ${doc.normalizedNorm.toFixed(4)}`}
                                accent="emerald"
                              >
                                <span className="text-slate-400">{doc.rawNorm.toFixed(2)}</span>
                                <span className="mx-1 text-slate-600">→</span>
                                <span
                                  className={
                                    isZero
                                      ? 'font-semibold text-rose-400'
                                      : 'font-semibold text-emerald-300'
                                  }
                                >
                                  {doc.normalizedNorm.toFixed(4)}
                                </span>
                              </FormulaTooltip>
                            </td>
                          );
                        })}
                      </tr>
                    </tfoot>
                  </table>
                </div>
              )}

              <StepCodeAccordion
                stepId="step1-4"
                phase={1}
                librariesSummary={stepCodeSpecs['step1-4'].librariesSummary}
                isOpen={openCodeSteps['step1-4']}
                onToggle={() => toggleCodeStep('step1-4')}
                variants={stepCodeSpecs['step1-4'].variants}
                inspectors={variableInspectors}
              />
            </div>
          </div>
        </div>

        {/* =================================================================== */}
        {/* VISUAL BRIDGE: FROZEN INDEX HANDOFF (Phase 1 -> Phase 2)            */}
        {/* =================================================================== */}
        <div className="my-6 flex flex-col items-center justify-center">
          <div className="h-5 w-px bg-gradient-to-b from-emerald-500/60 to-sky-500/60" aria-hidden="true" />
          <div className="flex flex-wrap items-center justify-center gap-x-3 gap-y-1.5 rounded-lg border border-slate-700/80 bg-[#111827] px-4 py-2.5 text-center font-mono text-xs text-slate-300">
            <Lock className="h-3.5 w-3.5 text-emerald-400 shrink-0" aria-hidden="true" />
            <span>
              고정 인덱스 전달: Vocabulary{' '}
              <span className="font-semibold text-emerald-300">{sim.vocab.length}개</span> · Smooth
              IDF 테이블 · 문서 단위 행렬{' '}
              <span className="font-semibold text-emerald-300">
                D̂ ({activeDocs.length}×{sim.vocab.length})
              </span>
            </span>
            <ArrowDown className="h-3.5 w-3.5 text-sky-400 shrink-0" aria-hidden="true" />
          </div>
          <div className="h-5 w-px bg-gradient-to-b from-sky-500/60 to-sky-400" aria-hidden="true" />
        </div>

        {/* =================================================================== */}
        {/* PHASE 2: REAL-TIME QUERY VECTORIZATION & SEARCH (transform + D̂@q̂)  */}
        {/* =================================================================== */}
        <div
          id="phase-2-query"
          className="scroll-mt-20 overflow-hidden rounded-xl border border-sky-500/35 bg-[#0C1425]"
        >
          {/* Phase 2 Header Banner */}
          <div className="flex flex-col gap-3 border-b border-sky-500/20 bg-sky-950/30 px-6 py-5 sm:flex-row sm:items-center sm:justify-between">
            <div>
              <div className="flex items-center gap-2 text-xs font-mono text-sky-400">
                <Search className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Phase 2 · Online Query Retrieval (transform &amp; D̂ @ q̂)</span>
              </div>
              <h3 className="mt-1.5 text-xl font-bold text-slate-50">
                2단계: Query 실시간 벡터화 및 검색
              </h3>
              <p className="mt-1 text-xs leading-relaxed text-slate-300">
                1단계에서 고정된 어휘 사전과 Smooth IDF를 읽기 전용으로 적용해 검색어를 단위 벡터{' '}
                <code className="font-mono text-sky-300">q̂</code>로 변환하고, 인덱스 행렬{' '}
                <code className="font-mono text-emerald-300">D̂</code>와의 내적으로 최종 순위를
                계산합니다.
              </p>
            </div>
            <div className="flex flex-col items-start gap-2 shrink-0 sm:items-end">
              <div className="text-left font-mono text-xs tabular-nums sm:text-right">
                <div className="text-slate-400">Query 벡터 상태</div>
                <div
                  className={`mt-0.5 text-sm font-semibold ${
                    sim.isQueryZeroVector ? 'text-rose-400' : 'text-sky-300'
                  }`}
                >
                  {sim.isQueryZeroVector
                    ? '||q̂||₂ = 0.0000 (영벡터)'
                    : `||q̂||₂ = ${sim.queryNormalizedNorm.toFixed(4)} (매칭 ${queryActiveTerms.length}차원)`}
                </div>
              </div>
              {onNavigate && (
                <div className="flex flex-wrap items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => onNavigate('code-review', 'm3')}
                    className="inline-flex items-center gap-1 whitespace-nowrap rounded-md border border-sky-500/35 bg-sky-500/10 px-2.5 py-1 text-[11px] font-medium text-sky-200 hover:bg-sky-500/20 transition-colors cursor-pointer"
                  >
                    <Code2 className="h-3 w-3" aria-hidden="true" />
                    <span>M3 검색 코드 보기</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => onNavigate('node-graph', 'search')}
                    className="inline-flex items-center gap-1 whitespace-nowrap rounded-md border border-slate-700 bg-[#0B1120] px-2.5 py-1 text-[11px] font-medium text-slate-200 hover:border-sky-500/50 hover:text-sky-200 transition-colors cursor-pointer"
                  >
                    <span>노드 그래프</span>
                    <ArrowRight className="h-3 w-3" aria-hidden="true" />
                  </button>
                </div>
              )}
            </div>
          </div>

          <div className="divide-y divide-slate-800/80">
            {/* Phase 2 Input: Search Query Box */}
            <div className="p-6">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <label htmlFor="sim-query-input" className="text-sm font-semibold text-sky-300">
                  실시간 검색어 입력 (Query)
                </label>
                <div className="flex flex-wrap items-center gap-2 text-xs">
                  <span className="text-slate-500">빠른 실험:</span>
                  {mode === 'en' ? (
                    <>
                      <button
                        type="button"
                        onClick={() => setEnQuery(DEFAULT_ENGLISH_QUERY)}
                        className="text-slate-300 hover:text-sky-300 underline underline-offset-4 transition-colors"
                      >
                        기본 질의
                      </button>
                      <span aria-hidden="true" className="text-slate-700">·</span>
                      <button
                        type="button"
                        onClick={() => setEnQuery('not good baseball pitcher')}
                        className="text-slate-300 hover:text-amber-300 underline underline-offset-4 transition-colors"
                      >
                        부정어 손실
                      </button>
                      <span aria-hidden="true" className="text-slate-700">·</span>
                      <button
                        type="button"
                        onClick={() => setEnQuery('zzzzunseenterm')}
                        className="text-slate-300 hover:text-rose-300 underline underline-offset-4 transition-colors"
                      >
                        OOV 영벡터
                      </button>
                    </>
                  ) : (
                    <>
                      <button
                        type="button"
                        onClick={() => setKoQuery(DEFAULT_KOREAN_QUERY)}
                        className="text-slate-300 hover:text-emerald-300 underline underline-offset-4 transition-colors"
                      >
                        학교·궤도 기본 질의
                      </button>
                      <span aria-hidden="true" className="text-slate-700">·</span>
                      <button
                        type="button"
                        onClick={() => setKoQuery('그래픽스 3D 렌더링')}
                        className="text-slate-300 hover:text-sky-300 underline underline-offset-4 transition-colors"
                      >
                        그래픽스 질의
                      </button>
                      <span aria-hidden="true" className="text-slate-700">·</span>
                      <button
                        type="button"
                        onClick={() => setKoQuery('미등록단어테스트')}
                        className="text-slate-300 hover:text-rose-300 underline underline-offset-4 transition-colors"
                      >
                        OOV 영벡터
                      </button>
                    </>
                  )}
                </div>
              </div>

              <div className="relative mt-2.5">
                <Search
                  className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-sky-400"
                  aria-hidden="true"
                />
                <input
                  id="sim-query-input"
                  type="text"
                  value={activeQuery}
                  onChange={(e) => handleQueryChange(e.target.value)}
                  placeholder={
                    mode === 'en'
                      ? '검색어를 입력하세요 (예: space satellite 3d_x)'
                      : '한국어 검색어를 입력하세요 (예: 학교 궤도 위성 발사)'
                  }
                  className="w-full rounded-lg border border-sky-500/40 bg-[#090E1A] py-3 pl-10 pr-4 font-mono text-sm text-slate-100 placeholder:text-slate-500 focus:border-sky-400 focus:outline-none"
                />
              </div>
            </div>

            {/* Step 2-1: Query Tokenization & OOV Filtering */}
            <div className="p-6">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <div>
                  <div className="font-mono text-xs font-semibold text-sky-400">
                    Step 2-1 · Query Tokenization &amp; OOV Check
                  </div>
                  <h4 className="mt-1 text-base font-semibold text-slate-50">
                    검색어 토큰화 및 Train 어휘 매칭 (In-Vocab vs OOV)
                  </h4>
                  <p className="mt-1 text-xs leading-relaxed text-slate-400">
                    사용자 질의도 1단계와 동일한 규칙으로 토큰화한 뒤, Train 어휘 사전에 존재하는 단어(In-Vocab)만 통과시키고 학습 시 본 적 없는 미등록 단어(OOV)는 제외합니다.
                  </p>
                </div>
                <span className="font-mono text-xs text-slate-400 tabular-nums shrink-0">
                  유효 매칭 {queryActiveTerms.length}개 · OOV 제외 {sim.queryOovTokens.length}개
                </span>
              </div>

              {queryNegationLoss && (
                <div className="mt-3.5 flex items-start gap-3 rounded-lg border border-amber-500/35 bg-amber-500/10 px-4 py-3 text-xs leading-relaxed text-amber-200">
                  <AlertTriangle
                    className="mt-0.5 h-4 w-4 shrink-0 text-amber-400"
                    aria-hidden="true"
                  />
                  <div>
                    <span className="font-semibold text-amber-300">검색어 부정어 손실 주의: </span>
                    질의에 포함된 부정어(<code className="font-mono">not/no/nor</code>)가{' '}
                    <code className="font-mono">a4-1-en-v1</code> 불용어로 제거되었습니다.
                  </div>
                </div>
              )}

              <div className="mt-4 grid grid-cols-1 gap-4 lg:grid-cols-12">
                {/* Raw -> Filtered Tokens */}
                <div className="rounded-lg border border-slate-800 bg-[#090E1A] p-4 lg:col-span-7">
                  <div className="text-xs font-semibold text-slate-300">
                    {mode === 'en'
                      ? 'Query 전처리 단계 (소문자화 → 정규식 → 불용어 제거)'
                      : `Query 토큰화 결과 (${
                          koreanStrategy === 'morpheme' ? '형태소 어근 추출' : '단순 공백 분리'
                        } 적용)`}
                  </div>

                  {mode === 'en' && sim.englishQueryTrace ? (
                    <div className="mt-3 flex flex-wrap gap-1.5">
                      {sim.englishQueryTrace.items.length === 0 ? (
                        <span className="font-mono text-xs text-slate-500">추출된 토큰 없음</span>
                      ) : (
                        sim.englishQueryTrace.items.map((item, idx) => {
                          if (item.status === 'kept') {
                            const inVocab = vocabSet.has(item.normalized);
                            return (
                              <span
                                key={`q-tok-${idx}`}
                                className={`inline-flex items-center gap-1 rounded-md px-2 py-0.5 font-mono text-xs ring-1 ring-inset ${
                                  inVocab
                                    ? 'bg-sky-500/15 text-sky-200 ring-sky-400/40'
                                    : 'bg-rose-500/15 text-rose-200 ring-rose-500/40'
                                }`}
                              >
                                <span>{item.normalized}</span>
                                <span className="text-[10px]">
                                  {inVocab ? '✓ 어휘 매칭' : '× OOV'}
                                </span>
                              </span>
                            );
                          }
                          if (item.status === 'negation_stopword') {
                            return (
                              <span
                                key={`q-tok-${idx}`}
                                className="inline-flex items-center gap-1 rounded-md bg-amber-500/15 px-2 py-0.5 font-mono text-xs text-amber-200 ring-1 ring-inset ring-amber-500/45"
                              >
                                <span className="line-through">{item.normalized}</span>
                                <span className="text-[10px] font-semibold text-amber-300">
                                  ⚠ 부정어 제거
                                </span>
                              </span>
                            );
                          }
                          return (
                            <span
                              key={`q-tok-${idx}`}
                              className="inline-flex items-center gap-1 rounded-md bg-slate-800 px-2 py-0.5 font-mono text-xs text-slate-400"
                            >
                              <span className="line-through">{item.normalized}</span>
                              <span className="text-[10px] text-slate-500">
                                {item.status === 'dropped_short' ? '1글자' : '불용어'}
                              </span>
                            </span>
                          );
                        })
                      )}
                    </div>
                  ) : (
                    sim.koreanQueryComparison && (
                      <div className="mt-3 space-y-2.5">
                        <div className="flex flex-wrap gap-1.5">
                          {(koreanStrategy === 'morpheme'
                            ? sim.koreanQueryComparison.morphemeTokens
                            : sim.koreanQueryComparison.whitespaceTokens
                          ).map((tok, idx) => {
                            const inVocab = vocabSet.has(tok);
                            return (
                              <span
                                key={`q-ko-tok-${idx}`}
                                className={`inline-flex items-center gap-1 rounded-md px-2 py-0.5 font-mono text-xs ring-1 ring-inset ${
                                  inVocab
                                    ? 'bg-sky-500/15 text-sky-200 ring-sky-400/40'
                                    : 'bg-rose-500/15 text-rose-200 ring-rose-500/40'
                                }`}
                              >
                                <span>{tok}</span>
                                <span className="text-[10px]">
                                  {inVocab ? '✓ 어휘 매칭' : '× OOV'}
                                </span>
                              </span>
                            );
                          })}
                          {(koreanStrategy === 'morpheme'
                            ? sim.koreanQueryComparison.morphemeTokens
                            : sim.koreanQueryComparison.whitespaceTokens
                          ).length === 0 && (
                            <span className="font-mono text-xs text-slate-500">
                              추출된 토큰 없음
                            </span>
                          )}
                        </div>
                      </div>
                    )
                  )}
                </div>

                {/* In-Vocab vs OOV Summary */}
                <div className="rounded-lg border border-slate-800 bg-[#090E1A] p-4 lg:col-span-5">
                  <div className="text-xs font-semibold text-slate-300">
                    고정 어휘 사전 대조 결과 (OOV 처리)
                  </div>
                  <div className="mt-2.5 space-y-2 font-mono text-xs">
                    <div className="flex items-start justify-between gap-2">
                      <span className="text-sky-400 shrink-0">In-Vocab:</span>
                      <span className="text-right text-slate-200">
                        {queryActiveTerms.length > 0
                          ? queryActiveTerms.map((t) => t.term).join(', ')
                          : '(없음)'}
                      </span>
                    </div>
                    <div className="flex items-start justify-between gap-2 border-t border-slate-800/80 pt-2">
                      <span className="text-rose-400 shrink-0">OOV 제외:</span>
                      <span className="text-right text-rose-300">
                        {sim.queryOovTokens.length > 0
                          ? sim.queryOovTokens.join(', ')
                          : '없음 (0건)'}
                      </span>
                    </div>
                  </div>
                </div>
              </div>

              <StepCodeAccordion
                stepId="step2-1"
                phase={2}
                librariesSummary={stepCodeSpecs['step2-1'].librariesSummary}
                isOpen={openCodeSteps['step2-1']}
                onToggle={() => toggleCodeStep('step2-1')}
                variants={stepCodeSpecs['step2-1'].variants}
                inspectors={variableInspectors}
              />
            </div>

            {/* Step 2-2: Query Vectorization (Fixed IDF -> Raw TF-IDF -> L2 Unit Vector q̂) */}
            <div className="p-6">
              <div className="flex flex-col gap-3 xl:flex-row xl:items-end xl:justify-between">
                <div>
                  <div className="font-mono text-xs font-semibold text-sky-400">
                    Step 2-2 · Query TF-IDF &amp; L2 Normalization (q̂)
                  </div>
                  <h4 className="mt-1 text-base font-semibold text-slate-50">
                    고정 IDF 적용 및 검색어 단위 벡터(q̂) 변환
                  </h4>
                  <p className="mt-1 text-xs leading-relaxed text-slate-400 break-keep">
                    질의에서는 IDF를 새로 학습하지 않고 1단계에서 고정해 둔 Smooth IDF를 그대로 곱한 뒤, 벡터 크기(<code className="font-mono text-slate-300">||q||₂</code>)로 나누어 길이 1의 검색어 단위 벡터 <code className="font-mono text-sky-300">q̂</code>를 생성합니다.
                  </p>
                  <div className="mt-1.5 flex flex-wrap items-center gap-x-3 gap-y-1 font-mono text-[11px] text-slate-400 tabular-nums">
                    <span>
                      {matrixLayout === 'horizontal'
                        ? `NumPy 실제 shape: q̂ (1×${sim.vocab.length}) · 열 폭 56px 압축`
                        : `표시: q̂ᵀ (${sim.vocab.length}×1) · NumPy 실제 shape: (1, ${sim.vocab.length})`}
                    </span>
                    <span aria-hidden="true" className="text-slate-700">·</span>
                    <span className="text-sky-300/90">q_hat = (q_tf * idf) / ||q||₂</span>
                  </div>
                </div>

                <div className="flex flex-wrap items-center gap-2 self-start xl:self-auto shrink-0">
                  <MatrixLayoutControls
                    matrixLayout={matrixLayout}
                    onChangeLayout={setMatrixLayout}
                    headerStyle={headerStyle}
                    onChangeHeaderStyle={setHeaderStyle}
                    horizontalLabel={`가로 (1×${sim.vocab.length})`}
                    verticalLabel={`세로 (${sim.vocab.length}×1)`}
                  />

                  <div className="inline-flex rounded-lg bg-[#090E1A] p-1 border border-slate-800">
                    <button
                      type="button"
                      onClick={() => setShowAllInStep22(false)}
                      className={`whitespace-nowrap rounded-md px-2.5 py-1 text-[11px] font-medium transition-colors cursor-pointer ${
                        !showAllInStep22
                          ? 'bg-sky-500/20 text-sky-300'
                          : 'text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      매칭 어휘만 ({queryActiveTerms.length})
                    </button>
                    <button
                      type="button"
                      onClick={() => setShowAllInStep22(true)}
                      className={`whitespace-nowrap rounded-md px-2.5 py-1 text-[11px] font-medium transition-colors cursor-pointer ${
                        showAllInStep22
                          ? 'bg-slate-800 text-slate-100'
                          : 'text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      전체 어휘 ({sim.termStats.length})
                    </button>
                  </div>
                </div>
              </div>

              {queryActiveTerms.length === 0 && (
                <div className="mt-4 rounded-lg border border-rose-500/30 bg-rose-500/10 px-4 py-3 font-mono text-xs text-rose-200">
                  학습 어휘와 일치하는 검색어 토큰이 없어 Raw TF-IDF = 0, ||q||₂ = 0 → 영벡터(q̂ = 0)
                  유지
                  {!showAllInStep22 && (
                    <span className="ml-2 text-rose-300/80">
                      (우측 [전체 어휘]를 선택하면 전체 {sim.vocab.length}차원 영벡터를 확인할 수 있습니다)
                    </span>
                  )}
                </div>
              )}

              {(queryActiveTerms.length > 0 || showAllInStep22) &&
                (matrixLayout === 'horizontal' ? (
                  <div className="mt-4 overflow-x-auto rounded-lg border border-slate-800">
                    {(() => {
                      const qRawSq = formatSqSumTerms(queryActiveTerms.map((t) => t.rawTfidf));
                      const qL2Sq = formatSqSumTerms(queryActiveTerms.map((t) => t.l2Weight));
                      const totalQueryTf = queryActiveTerms.reduce((acc, t) => acc + t.queryTf, 0);
                      return (
                        <table className="w-max min-w-full border-collapse text-right font-mono text-[11px] tabular-nums">
                          <thead>
                            <tr className="border-b border-slate-800 bg-[#0D1424] text-slate-400">
                              <th className="sticky left-0 z-20 w-[112px] min-w-[112px] bg-[#0D1424] px-3 py-2 text-left align-bottom font-semibold text-slate-200 border-r border-slate-800">
                                Query 단계
                              </th>
                              {step22Rows.map((item) => (
                                <CompactTermHeaderCell
                                  key={`s22h-th-${item.term}`}
                                  index={item.index}
                                  term={item.term}
                                  inQuery={item.inQuery}
                                  headerStyle={headerStyle}
                                />
                              ))}
                              {headerStyle === 'angled' && (
                                <th aria-hidden="true" className="w-8 min-w-8 bg-[#0D1424]" />
                              )}
                              <th className="sticky right-0 z-20 w-[116px] min-w-[116px] bg-[#0D1424] px-3 py-2 text-right align-bottom font-semibold text-sky-300 border-l border-slate-800 shadow-[-6px_0_12px_-6px_rgba(0,0,0,0.65)] whitespace-nowrap">
                                요약 / 노름
                              </th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-800/70">
                            {/* Row 1: Query TF */}
                            <tr className="bg-[#090E1A]">
                              <td className="sticky left-0 z-10 bg-[#0D1424] px-3 py-2 text-left font-medium text-slate-300 border-r border-slate-800 whitespace-nowrap">
                                Query TF
                              </td>
                              {step22Rows.map((item) => {
                                const isMatched = item.inQuery && item.queryTf > 0;
                                return (
                                  <td
                                    key={`s22h-tf-${item.term}`}
                                    className={`w-[56px] min-w-[56px] px-1.5 py-2 whitespace-nowrap border-l border-slate-800/40 ${
                                      isMatched ? 'font-semibold text-slate-100' : 'text-slate-700'
                                    }`}
                                  >
                                    {item.queryTf}
                                  </td>
                                );
                              })}
                              {headerStyle === 'angled' && <td aria-hidden="true" className="w-8" />}
                              <td className="sticky right-0 z-10 bg-[#0D1424] px-3 py-2 text-slate-300 whitespace-nowrap border-l border-slate-800 shadow-[-6px_0_12px_-6px_rgba(0,0,0,0.65)]">
                                Σ {totalQueryTf}
                              </td>
                            </tr>

                            {/* Row 2: Fixed Smooth IDF */}
                            <tr className="bg-[#090E1A]">
                              <td className="sticky left-0 z-10 bg-[#0D1424] px-3 py-2 text-left font-medium text-emerald-400 border-r border-slate-800 whitespace-nowrap">
                                고정 IDF
                              </td>
                              {step22Rows.map((item) => {
                                const lnVal = Math.log((1 + activeDocs.length) / (1 + item.df));
                                const isMatched = item.inQuery && item.queryTf > 0;
                                return (
                                  <td
                                    key={`s22h-idf-${item.term}`}
                                    className={`w-[56px] min-w-[56px] px-1.5 py-2 whitespace-nowrap border-l border-slate-800/40 ${
                                      isMatched ? 'text-emerald-300' : 'text-slate-600'
                                    }`}
                                  >
                                    <FormulaTooltip
                                      label="Phase 1 고정 Smooth IDF"
                                      formula={
                                        <span className="inline-flex items-center gap-1">
                                          <span>idf({item.term}) = ln</span>
                                          <MathParen>
                                            <MathFrac
                                              num={`1 + ${activeDocs.length}`}
                                              den={`1 + ${item.df}`}
                                            />
                                          </MathParen>
                                          <span>+ 1</span>
                                        </span>
                                      }
                                      steps={`= ${lnVal.toFixed(4)} + 1 (Train 기준 고정)`}
                                      result={`= ${item.fixedIdf.toFixed(6)}`}
                                      accent="emerald"
                                    >
                                      {item.fixedIdf.toFixed(3)}
                                    </FormulaTooltip>
                                  </td>
                                );
                              })}
                              {headerStyle === 'angled' && <td aria-hidden="true" className="w-8" />}
                              <td className="sticky right-0 z-10 bg-[#0D1424] px-3 py-2 text-slate-500 whitespace-nowrap border-l border-slate-800 shadow-[-6px_0_12px_-6px_rgba(0,0,0,0.65)]">
                                Train 고정
                              </td>
                            </tr>

                            {/* Row 3: Raw TF-IDF (q) */}
                            <tr className="bg-[#090E1A]">
                              <td className="sticky left-0 z-10 bg-[#0D1424] px-3 py-2 text-left font-medium text-slate-200 border-r border-slate-800 whitespace-nowrap">
                                Raw (q)
                              </td>
                              {step22Rows.map((item) => {
                                const isMatched = item.inQuery && item.queryTf > 0;
                                return (
                                  <td
                                    key={`s22h-raw-${item.term}`}
                                    className="w-[56px] min-w-[56px] px-1.5 py-2 whitespace-nowrap border-l border-slate-800/40"
                                  >
                                    {isMatched ? (
                                      <FormulaTooltip
                                        label={`Query Raw TF-IDF (${item.term})`}
                                        formula={
                                          <span>
                                            q[{item.term}] = {item.queryTf} ×{' '}
                                            {item.fixedIdf.toFixed(4)}
                                          </span>
                                        }
                                        result={`= ${item.rawTfidf.toFixed(4)}`}
                                        accent="sky"
                                        className="text-slate-100"
                                      >
                                        {item.rawTfidf.toFixed(4)}
                                      </FormulaTooltip>
                                    ) : (
                                      <span className="text-slate-700">0</span>
                                    )}
                                  </td>
                                );
                              })}
                              {headerStyle === 'angled' && <td aria-hidden="true" className="w-8" />}
                              <td className="sticky right-0 z-10 bg-[#0D1424] px-3 py-2 font-semibold text-slate-200 whitespace-nowrap border-l border-slate-800 shadow-[-6px_0_12px_-6px_rgba(0,0,0,0.65)]">
                                <FormulaTooltip
                                  label="Query Raw 벡터 L2 크기 ||q||₂"
                                  formula={<span>||q||₂ = √({qRawSq.expr})</span>}
                                  steps={`= √(${qRawSq.sumSq.toFixed(4)})`}
                                  result={`= ${sim.queryRawNorm.toFixed(4)}`}
                                  accent="sky"
                                >
                                  ||q||₂ = {sim.queryRawNorm.toFixed(4)}
                                </FormulaTooltip>
                              </td>
                            </tr>

                            {/* Row 4: L2 Unit Vector (q̂) */}
                            <tr className="bg-sky-950/20">
                              <td className="sticky left-0 z-10 bg-[#0D1424] px-3 py-2 text-left font-semibold text-sky-300 border-r border-slate-800 whitespace-nowrap">
                                단위 벡터 (q̂)
                              </td>
                              {step22Rows.map((item) => {
                                const isMatched = item.inQuery && item.queryTf > 0;
                                return (
                                  <td
                                    key={`s22h-l2-${item.term}`}
                                    className="w-[56px] min-w-[56px] px-1.5 py-2 whitespace-nowrap border-l border-slate-800/40"
                                    style={
                                      isMatched
                                        ? {
                                            backgroundColor: `rgba(56, 189, 248, ${(Math.max(0.1, item.l2Weight) * 0.24).toFixed(3)})`,
                                          }
                                        : undefined
                                    }
                                  >
                                    {isMatched ? (
                                      <FormulaTooltip
                                        label={`Query L2 정규화 (${item.term})`}
                                        formula={
                                          <span className="inline-flex items-center gap-1">
                                            <span>q̂[{item.term}] =</span>
                                            <MathFrac
                                              num={item.rawTfidf.toFixed(4)}
                                              den={sim.queryRawNorm.toFixed(4)}
                                            />
                                          </span>
                                        }
                                        steps={`= q(${item.rawTfidf.toFixed(4)}) ÷ ||q||₂(${sim.queryRawNorm.toFixed(4)})`}
                                        result={`= ${item.l2Weight.toFixed(4)}`}
                                        accent="sky"
                                        className="font-semibold text-sky-200"
                                      >
                                        {item.l2Weight.toFixed(4)}
                                      </FormulaTooltip>
                                    ) : (
                                      <span className="text-slate-700">0</span>
                                    )}
                                  </td>
                                );
                              })}
                              {headerStyle === 'angled' && <td aria-hidden="true" className="w-8" />}
                              <td
                                className={`sticky right-0 z-10 bg-[#0D1424] px-3 py-2 font-semibold whitespace-nowrap border-l border-slate-800 shadow-[-6px_0_12px_-6px_rgba(0,0,0,0.65)] ${
                                  sim.isQueryZeroVector ? 'text-rose-400' : 'text-sky-300'
                                }`}
                              >
                                <FormulaTooltip
                                  label="Query 단위 벡터 검증 ||q̂||₂"
                                  formula={
                                    sim.isQueryZeroVector ? (
                                      <span>매칭 단어 없음 → 영벡터 유지</span>
                                    ) : (
                                      <span>||q̂||₂ = √({qL2Sq.expr})</span>
                                    )
                                  }
                                  steps={
                                    sim.isQueryZeroVector
                                      ? undefined
                                      : `= √(${qL2Sq.sumSq.toFixed(4)})`
                                  }
                                  result={`= ${sim.queryNormalizedNorm.toFixed(4)}`}
                                  accent="sky"
                                >
                                  ||q̂||₂ = {sim.queryNormalizedNorm.toFixed(4)}
                                </FormulaTooltip>
                              </td>
                            </tr>
                          </tbody>
                        </table>
                      );
                    })()}
                  </div>
                ) : (
                  <div className="mt-4 max-h-[340px] overflow-auto rounded-lg border border-slate-800">
                    <table className="w-full border-collapse text-right font-mono text-xs tabular-nums">
                      <thead className="sticky top-0 z-10 bg-[#0D1424] text-slate-400">
                        <tr className="border-b border-slate-800">
                          <th className="px-3 py-2.5 text-left font-medium">Idx</th>
                          <th className="px-3 py-2.5 text-left font-medium">어휘</th>
                          <th className="px-3 py-2.5 font-medium">Query TF</th>
                          <th className="px-3 py-2.5 font-medium text-emerald-400">
                            고정 Smooth IDF
                          </th>
                          <th className="px-3 py-2.5 font-medium">Raw TF-IDF (q)</th>
                          <th className="px-3 py-2.5 font-medium text-sky-400">
                            L2 단위 벡터 (q̂ = q / ||q||₂)
                          </th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800/70">
                        {step22Rows.map((item) => {
                          const lnVal = Math.log((1 + activeDocs.length) / (1 + item.df));
                          const isMatched = item.inQuery && item.queryTf > 0;
                          return (
                            <tr
                              key={`q-vec-${item.term}`}
                              className={`bg-[#090E1A] hover:bg-slate-900/60 ${
                                isMatched ? '' : 'text-slate-700'
                              }`}
                            >
                              <td className="px-3 py-2 text-left text-slate-500">{item.index}</td>
                              <td
                                className={`px-3 py-2 text-left ${
                                  isMatched ? 'font-semibold text-sky-300' : 'text-slate-600'
                                }`}
                              >
                                {item.term}
                              </td>
                              <td
                                className={`px-3 py-2 ${
                                  isMatched ? 'text-slate-200' : 'text-slate-700'
                                }`}
                              >
                                {item.queryTf}
                              </td>
                              <td
                                className={`px-3 py-2 ${
                                  isMatched ? 'text-emerald-300' : 'text-slate-600'
                                }`}
                              >
                                <FormulaTooltip
                                  label="Phase 1 고정 Smooth IDF"
                                  formula={
                                    <span className="inline-flex items-center gap-1">
                                      <span>idf({item.term}) = ln</span>
                                      <MathParen>
                                        <MathFrac
                                          num={`1 + ${activeDocs.length}`}
                                          den={`1 + ${item.df}`}
                                        />
                                      </MathParen>
                                      <span>+ 1</span>
                                    </span>
                                  }
                                  steps={`= ${lnVal.toFixed(4)} + 1 (Train 기준 고정)`}
                                  result={`= ${item.fixedIdf.toFixed(6)}`}
                                  accent="emerald"
                                >
                                  {item.fixedIdf.toFixed(6)}
                                </FormulaTooltip>
                              </td>
                              <td
                                className={`px-3 py-2 ${
                                  isMatched ? 'text-slate-200' : 'text-slate-700'
                                }`}
                              >
                                {isMatched ? (
                                  <FormulaTooltip
                                    label={`Query Raw TF-IDF (${item.term})`}
                                    formula={
                                      <span>
                                        q[{item.term}] = {item.queryTf} × {item.fixedIdf.toFixed(4)}
                                      </span>
                                    }
                                    result={`= ${item.rawTfidf.toFixed(4)}`}
                                    accent="sky"
                                  >
                                    {item.rawTfidf.toFixed(4)}
                                  </FormulaTooltip>
                                ) : (
                                  <span>0</span>
                                )}
                              </td>
                              <td
                                className={`px-3 py-2 ${
                                  isMatched ? 'font-semibold text-sky-300' : 'text-slate-700'
                                }`}
                                style={
                                  isMatched
                                    ? {
                                        backgroundColor: `rgba(56, 189, 248, ${(Math.max(0.08, item.l2Weight) * 0.18).toFixed(3)})`,
                                      }
                                    : undefined
                                }
                              >
                                {isMatched ? (
                                  <FormulaTooltip
                                    label={`Query L2 정규화 (${item.term})`}
                                    formula={
                                      <span className="inline-flex items-center gap-1">
                                        <span>q̂[{item.term}] =</span>
                                        <MathFrac
                                          num={item.rawTfidf.toFixed(4)}
                                          den={sim.queryRawNorm.toFixed(4)}
                                        />
                                      </span>
                                    }
                                    steps={`= q(${item.rawTfidf.toFixed(4)}) ÷ ||q||₂(${sim.queryRawNorm.toFixed(4)})`}
                                    result={`= ${item.l2Weight.toFixed(4)}`}
                                    accent="sky"
                                  >
                                    {item.l2Weight.toFixed(4)}
                                  </FormulaTooltip>
                                ) : (
                                  <span>0</span>
                                )}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                      <tfoot className="sticky bottom-0 z-10 bg-[#0D1424] text-slate-200 shadow-[0_-1px_0_0_rgba(51,65,85,0.8)]">
                        {(() => {
                          const qRawSq = formatSqSumTerms(queryActiveTerms.map((t) => t.rawTfidf));
                          const qL2Sq = formatSqSumTerms(queryActiveTerms.map((t) => t.l2Weight));
                          return (
                            <tr>
                              <td colSpan={2} className="px-3 py-2.5 text-left font-semibold text-sky-300">
                                L2 크기 검증 (||q||₂ → ||q̂||₂)
                              </td>
                              <td className="px-3 py-2.5 text-slate-400">
                                Σ {queryActiveTerms.reduce((acc, t) => acc + t.queryTf, 0)}
                              </td>
                              <td className="px-3 py-2.5 text-slate-500">Train 고정</td>
                              <td className="px-3 py-2.5 font-semibold text-slate-200">
                                <FormulaTooltip
                                  label="Query Raw 벡터 L2 크기 ||q||₂"
                                  formula={<span>||q||₂ = √({qRawSq.expr})</span>}
                                  steps={`= √(${qRawSq.sumSq.toFixed(4)})`}
                                  result={`= ${sim.queryRawNorm.toFixed(4)}`}
                                  accent="sky"
                                >
                                  ||q||₂ = {sim.queryRawNorm.toFixed(4)}
                                </FormulaTooltip>
                              </td>
                              <td
                                className={`px-3 py-2.5 font-semibold ${
                                  sim.isQueryZeroVector ? 'text-rose-400' : 'text-sky-300'
                                }`}
                              >
                                <FormulaTooltip
                                  label="Query 단위 벡터 검증 ||q̂||₂"
                                  formula={
                                    sim.isQueryZeroVector ? (
                                      <span>매칭 단어 없음 → 영벡터 유지</span>
                                    ) : (
                                      <span>||q̂||₂ = √({qL2Sq.expr})</span>
                                    )
                                  }
                                  steps={
                                    sim.isQueryZeroVector
                                      ? undefined
                                      : `= √(${qL2Sq.sumSq.toFixed(4)})`
                                  }
                                  result={`= ${sim.queryNormalizedNorm.toFixed(4)}`}
                                  accent="sky"
                                >
                                  ||q̂||₂ = {sim.queryNormalizedNorm.toFixed(4)}
                                  {sim.isQueryZeroVector ? ' (영벡터)' : ' (Unit)'}
                                </FormulaTooltip>
                              </td>
                            </tr>
                          );
                        })()}
                      </tfoot>
                    </table>
                  </div>
                ))}

              <StepCodeAccordion
                stepId="step2-2"
                phase={2}
                librariesSummary={stepCodeSpecs['step2-2'].librariesSummary}
                isOpen={openCodeSteps['step2-2']}
                onToggle={() => toggleCodeStep('step2-2')}
                variants={stepCodeSpecs['step2-2'].variants}
                inspectors={variableInspectors}
              />
            </div>

            {/* Step 2-3: Dot Product Cosine Similarity & Final Ranking */}
            <div id="step-5" className="p-6">
              <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
                <div>
                  <div className="font-mono text-xs font-semibold text-sky-400">
                    Step 2-3 · Cosine Similarity Ranking (D̂ @ q̂)
                  </div>
                  <h4 className="mt-1 text-base font-semibold text-slate-50">
                    인덱스 행렬(D̂)과 검색어 벡터(q̂) 내적 = 최종 코사인 유사도 랭킹
                  </h4>
                  <p className="mt-1 text-xs leading-relaxed text-slate-400">
                    문서와 검색어가 모두 길이 1인 단위 벡터이므로, 공통 등장 단어의 가중치 곱을 더한 내적(<code className="font-mono text-sky-300">d̂ · q̂</code>)이 곧 코사인 유사도(0~1)가 됩니다. 점수가 높은 순(동점 시 문서 ID 오름차순)으로 Top-K 문서를 추천합니다.
                  </p>
                </div>
                <div className="font-mono text-xs text-slate-400 tabular-nums">
                  양수 매칭 문서:{' '}
                  <span className="font-semibold text-emerald-400">
                    {sim.rankedDocuments.filter((d) => d.cosineScore > 0).length}
                  </span>{' '}
                  / {sim.documents.length}건
                </div>
              </div>

              {/* Real-Time L2 Unit-Circle Cosine Angle Visualization */}
              <LiveCosineChart
                rankedDocuments={sim.rankedDocuments}
                isQueryZeroVector={sim.isQueryZeroVector}
                activeDocId={hoveredDocId ?? selectedDocId ?? sim.rankedDocuments[0]?.docId ?? null}
                onSelectDoc={(docId) =>
                  setSelectedDocId((prev) => (prev === docId ? null : docId))
                }
                onHoverDoc={setHoveredDocId}
              />

              {/* Korean Mode Live Strategy Comparison */}
              {mode === 'ko' && koAltSim && (
                <div className="mt-4 grid grid-cols-1 gap-3 rounded-lg border border-emerald-500/25 bg-emerald-950/20 p-4 sm:grid-cols-2">
                  <div>
                    <div className="text-xs font-semibold text-emerald-300">
                      현재 적용 ({koreanStrategy === 'morpheme' ? '형태소 어근 추출' : '단순 공백 분리'})
                    </div>
                    <div className="mt-1 font-mono text-xs text-slate-200 tabular-nums">
                      최고 유사도: {(sim.rankedDocuments[0]?.cosineScore ?? 0).toFixed(4)} · 양수
                      매칭 {sim.rankedDocuments.filter((d) => d.cosineScore > 0).length}건
                    </div>
                  </div>
                  <div className="border-t border-emerald-500/20 pt-2 sm:border-t-0 sm:border-l sm:pt-0 sm:pl-4">
                    <div className="text-xs font-medium text-slate-400">
                      비교 대상 ({koreanStrategy === 'morpheme' ? '단순 공백 분리' : '형태소 어근 추출'})
                    </div>
                    <div className="mt-1 font-mono text-xs text-slate-300 tabular-nums">
                      최고 유사도: {(koAltSim.rankedDocuments[0]?.cosineScore ?? 0).toFixed(4)} ·
                      양수 매칭 {koAltSim.rankedDocuments.filter((d) => d.cosineScore > 0).length}건
                    </div>
                  </div>
                </div>
              )}

              {/* Dot-Product Contribution Comparison Table (D̂ · q̂) */}
              <div className="mt-5 rounded-lg border border-slate-800/90 bg-[#090E1A]/60 p-4">
                <div className="flex flex-col gap-2.5 xl:flex-row xl:items-center xl:justify-between">
                  <div>
                    <div className="text-xs font-semibold text-slate-100">
                      문서별 내적 기여도 비교 표 (d̂[t] × q̂[t])
                    </div>
                    <div className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-1 font-mono text-[11px] text-slate-400 tabular-nums">
                      <span>
                        {matrixLayout === 'horizontal'
                          ? `NumPy 연산: D̂ ⊙ q̂ (${activeDocs.length}×${sim.vocab.length}) · 열 폭 56px 압축`
                          : `표시: (D̂ ⊙ q̂)ᵀ (${sim.vocab.length}×${activeDocs.length})`}
                      </span>
                      <span aria-hidden="true" className="text-slate-700">·</span>
                      <span className="text-sky-300/90">scores = D_hat @ q_hat</span>
                      <span aria-hidden="true" className="text-slate-700">·</span>
                      <span>
                        {matrixLayout === 'horizontal'
                          ? '행 합계 = 하단 랭킹 코사인 유사도'
                          : '열 합계 = 하단 랭킹 코사인 유사도'}
                      </span>
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center gap-2 self-start xl:self-auto shrink-0">
                    <MatrixLayoutControls
                      matrixLayout={matrixLayout}
                      onChangeLayout={setMatrixLayout}
                      headerStyle={headerStyle}
                      onChangeHeaderStyle={setHeaderStyle}
                      horizontalLabel={`가로 (${activeDocs.length}×${sim.vocab.length})`}
                      verticalLabel={`세로 (${sim.vocab.length}×${activeDocs.length})`}
                    />

                    <div className="inline-flex rounded-lg bg-[#090E1A] p-1 border border-slate-800">
                      <button
                        type="button"
                        onClick={() => setShowAllInStep23(false)}
                        className={`whitespace-nowrap rounded-md px-2.5 py-1 text-[11px] font-medium transition-colors cursor-pointer ${
                          !showAllInStep23
                            ? 'bg-sky-500/20 text-sky-300'
                            : 'text-slate-400 hover:text-slate-200'
                        }`}
                      >
                        매칭 어휘만 ({queryActiveTerms.length})
                      </button>
                      <button
                        type="button"
                        onClick={() => setShowAllInStep23(true)}
                        className={`whitespace-nowrap rounded-md px-2.5 py-1 text-[11px] font-medium transition-colors cursor-pointer ${
                          showAllInStep23
                            ? 'bg-slate-800 text-slate-100'
                            : 'text-slate-400 hover:text-slate-200'
                        }`}
                      >
                        전체 어휘 ({sim.termStats.length})
                      </button>
                    </div>
                  </div>
                </div>

                {matrixLayout === 'horizontal' ? (
                  <div className="mt-3 overflow-x-auto rounded-lg border border-slate-800">
                    {step23Rows.length === 0 ? (
                      <div className="bg-[#090E1A] px-4 py-6 text-center font-mono text-xs text-slate-500">
                        매칭된 어휘가 없어 모든 차원의 내적 기여가 0입니다. [전체 어휘]를 선택해
                        전체 {sim.vocab.length}차원 영벡터 내적을 확인할 수 있습니다.
                      </div>
                    ) : (
                      <table className="w-max min-w-full border-collapse text-right font-mono text-[11px] tabular-nums">
                        <thead>
                          <tr className="border-b border-slate-800 bg-[#0D1424] text-slate-400">
                            <th className="sticky left-0 z-20 w-[86px] min-w-[86px] bg-[#0D1424] px-3 py-2 text-left align-bottom font-semibold text-slate-200 border-r border-slate-800">
                              벡터 / 문서
                            </th>
                            {step23Rows.map((row) => (
                              <CompactTermHeaderCell
                                key={`s23h-th-${row.term}`}
                                index={row.index}
                                term={row.term}
                                inQuery={row.inQuery}
                                headerStyle={headerStyle}
                              />
                            ))}
                            {headerStyle === 'angled' && (
                              <th aria-hidden="true" className="w-8 min-w-8 bg-[#0D1424]" />
                            )}
                            <th className="sticky right-0 z-20 w-[104px] min-w-[104px] bg-[#0D1424] px-3 py-2 text-right align-bottom font-semibold text-sky-300 border-l border-slate-800 shadow-[-6px_0_12px_-6px_rgba(0,0,0,0.65)] whitespace-nowrap">
                              합계 (코사인)
                            </th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-800/70">
                          {/* Reference Row: q̂ */}
                          <tr className="bg-sky-950/25">
                            <td className="sticky left-0 z-10 bg-[#0D1424] px-3 py-2 text-left font-semibold text-sky-300 border-r border-slate-800 whitespace-nowrap">
                              q̂ (Query)
                            </td>
                            {step23Rows.map((row) => (
                              <td
                                key={`s23h-q-${row.term}`}
                                className={`w-[56px] min-w-[56px] px-1.5 py-2 whitespace-nowrap border-l border-slate-800/40 ${
                                  row.qWeight > 0 ? 'font-semibold text-sky-300' : 'text-slate-700'
                                }`}
                              >
                                {row.qWeight > 0 ? row.qWeight.toFixed(4) : '0'}
                              </td>
                            ))}
                            {headerStyle === 'angled' && <td aria-hidden="true" className="w-8" />}
                            <td className="sticky right-0 z-10 bg-[#0D1424] px-3 py-2 text-slate-400 whitespace-nowrap border-l border-slate-800 shadow-[-6px_0_12px_-6px_rgba(0,0,0,0.65)]">
                              ||q̂||₂={sim.queryNormalizedNorm.toFixed(2)}
                            </td>
                          </tr>

                          {/* Document Contribution Rows: D1..D5 */}
                          {sim.documents.map((doc) => {
                            const isTop = topRankedPositiveDocId === doc.docId;
                            const isPos = doc.cosineScore > 0;
                            return (
                              <tr
                                key={`s23h-doc-${doc.docId}`}
                                className="bg-[#090E1A] hover:bg-slate-900/50"
                              >
                                <td
                                  className={`sticky left-0 z-10 bg-[#0D1424] px-3 py-2 text-left font-semibold border-r border-slate-800 whitespace-nowrap ${
                                    isTop
                                      ? 'text-emerald-300'
                                      : isPos
                                      ? 'text-sky-200'
                                      : 'text-slate-500'
                                  }`}
                                >
                                  {doc.label} 기여
                                </td>
                                {step23Rows.map((row) => {
                                  const cell = row.docContribs[doc.docId - 1];
                                  const prod = cell?.product ?? 0;
                                  const docW = cell?.docWeight ?? 0;
                                  return (
                                    <td
                                      key={`s23h-${doc.docId}-${row.term}`}
                                      className="w-[56px] min-w-[56px] px-1.5 py-2 whitespace-nowrap border-l border-slate-800/40"
                                      style={
                                        prod > 0
                                          ? {
                                              backgroundColor: isTop
                                                ? `rgba(16, 185, 129, ${(Math.max(0.12, prod) * 0.36).toFixed(3)})`
                                                : `rgba(56, 189, 248, ${(Math.max(0.1, prod) * 0.3).toFixed(3)})`,
                                            }
                                          : undefined
                                      }
                                    >
                                      {prod > 0 ? (
                                        <FormulaTooltip
                                          label={`내적 기여 (${doc.label}, ${row.term})`}
                                          formula={
                                            <span>
                                              d̂[{doc.label}, {row.term}] × q̂[{row.term}] ={' '}
                                              {docW.toFixed(4)} × {row.qWeight.toFixed(4)}
                                            </span>
                                          }
                                          result={`= ${prod.toFixed(4)}`}
                                          accent={isTop ? 'emerald' : 'sky'}
                                          className={
                                            isTop
                                              ? 'font-semibold text-emerald-200'
                                              : 'font-semibold text-sky-200'
                                          }
                                        >
                                          {prod.toFixed(4)}
                                        </FormulaTooltip>
                                      ) : (
                                        <span className="text-slate-700">0</span>
                                      )}
                                    </td>
                                  );
                                })}
                                {headerStyle === 'angled' && (
                                  <td aria-hidden="true" className="w-8" />
                                )}
                                <td
                                  className={`sticky right-0 z-10 bg-[#0D1424] px-3 py-2 font-bold whitespace-nowrap border-l border-slate-800 shadow-[-6px_0_12px_-6px_rgba(0,0,0,0.65)] ${
                                    isTop
                                      ? 'text-emerald-300'
                                      : isPos
                                      ? 'text-sky-300'
                                      : 'text-slate-600'
                                  }`}
                                >
                                  <FormulaTooltip
                                    label={`${doc.label} 코사인 유사도 합계 (d̂ · q̂)`}
                                    formula={
                                      doc.contributions.length > 0 ? (
                                        <span>
                                          Σ ={' '}
                                          {doc.contributions
                                            .map((c) => c.product.toFixed(4))
                                            .join(' + ')}
                                        </span>
                                      ) : (
                                        <span>공통 매칭 차원 0개 → 합계 0</span>
                                      )
                                    }
                                    result={`= ${doc.cosineScore.toFixed(4)}`}
                                    accent={isTop ? 'emerald' : 'sky'}
                                  >
                                    {doc.cosineScore.toFixed(4)}
                                  </FormulaTooltip>
                                </td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                    )}
                  </div>
                ) : (
                  <div className="mt-3 max-h-[340px] overflow-auto rounded-lg border border-slate-800">
                    <table className="w-full border-collapse text-right font-mono text-xs tabular-nums">
                      <thead className="sticky top-0 z-10 bg-[#0D1424] text-slate-400">
                        <tr className="border-b border-slate-800">
                          <th className="px-3 py-2.5 text-left font-medium">Idx</th>
                          <th className="px-3 py-2.5 text-left font-medium">Term</th>
                          <th className="px-2.5 py-2.5 font-medium text-sky-400">q̂</th>
                          {sim.documents.map((doc) => (
                            <th
                              key={`s23-th-${doc.docId}`}
                              className={`px-2.5 py-2.5 font-medium ${
                                topRankedPositiveDocId === doc.docId
                                  ? 'text-emerald-300'
                                  : 'text-slate-300'
                              }`}
                            >
                              {doc.label} 기여
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800/70">
                        {step23Rows.length === 0 ? (
                          <tr className="bg-[#090E1A]">
                            <td
                              colSpan={3 + sim.documents.length}
                              className="px-4 py-6 text-center text-xs text-slate-500"
                            >
                              매칭된 어휘가 없어 모든 차원의 내적 기여가 0입니다. [전체 어휘]를 선택해
                              전체 {sim.vocab.length}차원 영벡터 내적을 확인할 수 있습니다.
                            </td>
                          </tr>
                        ) : (
                          step23Rows.map((row) => (
                            <tr
                              key={`s23-row-${row.term}`}
                              className="bg-[#090E1A] hover:bg-slate-900/60"
                            >
                              <td className="px-3 py-2 text-left text-slate-500">{row.index}</td>
                              <td
                                className={`px-3 py-2 text-left ${
                                  row.inQuery ? 'font-semibold text-sky-300' : 'text-slate-600'
                                }`}
                              >
                                {row.term}
                              </td>
                              <td
                                className={`px-2.5 py-2 ${
                                  row.qWeight > 0 ? 'font-medium text-sky-300' : 'text-slate-700'
                                }`}
                              >
                                {row.qWeight > 0 ? row.qWeight.toFixed(4) : '0'}
                              </td>
                              {row.docContribs.map((cell) => (
                                <td
                                  key={`s23-${row.term}-d${cell.docId}`}
                                  className="px-2.5 py-2"
                                  style={
                                    cell.product > 0
                                      ? {
                                          backgroundColor:
                                            topRankedPositiveDocId === cell.docId
                                              ? `rgba(16, 185, 129, ${(Math.max(0.12, cell.product) * 0.34).toFixed(3)})`
                                              : `rgba(56, 189, 248, ${(Math.max(0.1, cell.product) * 0.28).toFixed(3)})`,
                                        }
                                      : undefined
                                  }
                                >
                                  {cell.product > 0 ? (
                                    <FormulaTooltip
                                      label={`내적 기여 (${cell.label}, ${row.term})`}
                                      formula={
                                        <span>
                                          d̂[{cell.label}, {row.term}] × q̂[{row.term}] ={' '}
                                          {cell.docWeight.toFixed(4)} × {row.qWeight.toFixed(4)}
                                        </span>
                                      }
                                      result={`= ${cell.product.toFixed(4)}`}
                                      accent={
                                        topRankedPositiveDocId === cell.docId ? 'emerald' : 'sky'
                                      }
                                      className={
                                        topRankedPositiveDocId === cell.docId
                                          ? 'font-semibold text-emerald-200'
                                          : 'font-semibold text-sky-200'
                                      }
                                    >
                                      {cell.product.toFixed(4)}
                                    </FormulaTooltip>
                                  ) : (
                                    <span className="text-slate-700">0</span>
                                  )}
                                </td>
                              ))}
                            </tr>
                          ))
                        )}
                      </tbody>
                      <tfoot className="sticky bottom-0 z-10 bg-[#0D1424] text-slate-200 shadow-[0_-1px_0_0_rgba(51,65,85,0.8)]">
                        <tr>
                          <td colSpan={3} className="px-3 py-2.5 text-left font-semibold text-sky-300">
                            합계 (= 코사인 유사도)
                          </td>
                          {sim.documents.map((doc) => {
                            const isTop = topRankedPositiveDocId === doc.docId;
                            const isPos = doc.cosineScore > 0;
                            return (
                              <td
                                key={`s23-sum-${doc.docId}`}
                                className={`px-2.5 py-2.5 font-bold ${
                                  isTop
                                    ? 'text-emerald-300'
                                    : isPos
                                    ? 'text-sky-300'
                                    : 'text-slate-600'
                                }`}
                              >
                                <FormulaTooltip
                                  label={`${doc.label} 코사인 유사도 합계 (d̂ · q̂)`}
                                  formula={
                                    doc.contributions.length > 0 ? (
                                      <span>
                                        Σ ={' '}
                                        {doc.contributions
                                          .map((c) => c.product.toFixed(4))
                                          .join(' + ')}
                                      </span>
                                    ) : (
                                      <span>공통 매칭 차원 0개 → 합계 0</span>
                                    )
                                  }
                                  result={`= ${doc.cosineScore.toFixed(4)}`}
                                  accent={isTop ? 'emerald' : 'sky'}
                                >
                                  {doc.cosineScore.toFixed(4)}
                                </FormulaTooltip>
                              </td>
                            );
                          })}
                        </tr>
                      </tfoot>
                    </table>
                  </div>
                )}
              </div>

              {/* Zero-Vector Query Exception */}
              {sim.isQueryZeroVector ? (
                <div className="mt-5 rounded-lg border border-rose-500/35 bg-rose-500/10 p-5 text-sm text-rose-200">
                  <div className="font-semibold text-rose-300">
                    영벡터(Zero-Vector) 예외 처리 발동 — 검색 결과 0건 반환
                  </div>
                  <p className="mt-1.5 text-xs leading-relaxed text-rose-200/90">
                    입력된 검색어가 비어 있거나 불용어/OOV 단어만으로 구성되어 질의 벡터 노름이{' '}
                    <code className="font-mono font-semibold">||q||₂ = 0</code>입니다.{' '}
                    <code className="font-mono">src/search_engine.py</code> 구현 규칙에 따라 NaN
                    오류를 방지하고 빈 결과 목록(<code className="font-mono">[]</code>)을 안전하게
                    반환합니다.
                  </p>
                </div>
              ) : (
                <div className="mt-5 space-y-3">
                  {sim.rankedDocuments.map((doc, rankIdx) => {
                    const pct = Math.min(100, doc.cosineScore * 100);
                    const isMatched = doc.cosineScore > 0;
                    const clampedCos = Math.max(0, Math.min(1, doc.cosineScore));
                    const thetaDeg =
                      clampedCos <= 1e-12 ? 90.0 : (Math.acos(clampedCos) * 180) / Math.PI;
                    const activeId =
                      hoveredDocId ?? selectedDocId ?? sim.rankedDocuments[0]?.docId ?? null;
                    const isHighlighted = activeId === doc.docId;

                    return (
                      <div
                        key={`rank-${doc.docId}`}
                        onMouseEnter={() => setHoveredDocId(doc.docId)}
                        onMouseLeave={() => setHoveredDocId(null)}
                        onClick={() =>
                          setSelectedDocId((prev) => (prev === doc.docId ? null : doc.docId))
                        }
                        role="button"
                        tabIndex={0}
                        onKeyDown={(e) => {
                          if (e.key === 'Enter' || e.key === ' ') {
                            e.preventDefault();
                            setSelectedDocId((prev) => (prev === doc.docId ? null : doc.docId));
                          }
                        }}
                        className={`cursor-pointer rounded-lg border p-4 transition-colors focus-visible:outline-2 focus-visible:outline-sky-400 ${
                          isHighlighted
                            ? 'border-sky-400/70 bg-sky-950/25 ring-1 ring-inset ring-sky-400/35'
                            : rankIdx === 0 && isMatched
                            ? 'border-emerald-500/45 bg-emerald-950/15'
                            : 'border-slate-800 bg-[#090E1A] hover:border-slate-700'
                        }`}
                      >
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="flex items-center gap-3 min-w-0">
                            <span
                              className={`font-mono text-xs font-bold tabular-nums shrink-0 ${
                                rankIdx === 0 && isMatched
                                  ? 'text-emerald-400'
                                  : isMatched
                                  ? 'text-sky-400'
                                  : 'text-slate-600'
                              }`}
                            >
                              #{rankIdx + 1}
                            </span>
                            <span className="font-mono text-xs font-semibold text-slate-200 shrink-0">
                              {doc.label}
                            </span>
                            <span className="text-sm text-slate-300 truncate">{doc.rawText}</span>
                          </div>

                          <div className="flex items-center gap-3 font-mono text-sm font-semibold tabular-nums shrink-0">
                            <span className="text-xs font-normal text-slate-400">
                              <FormulaTooltip
                                label={`${doc.label} 사잇각 θ 계산식`}
                                formula={
                                  <span className="inline-flex items-center gap-1">
                                    <span>θ = arccos({clampedCos.toFixed(4)}) ×</span>
                                    <MathFrac num="180°" den="π" />
                                  </span>
                                }
                                steps={
                                  clampedCos <= 1e-12
                                    ? '내적 = 0 → 두 벡터가 서로 직교'
                                    : `= ${Math.acos(clampedCos).toFixed(4)} rad × 57.2958°`
                                }
                                result={`= ${thetaDeg.toFixed(1)}°`}
                                accent="sky"
                              >
                                θ = {thetaDeg.toFixed(1)}°
                              </FormulaTooltip>
                            </span>
                            <FormulaTooltip
                              label={`${doc.label} 코사인 유사도 내적 (d̂ · q̂)`}
                              formula={
                                doc.contributions.length > 0 ? (
                                  <span>
                                    cos({doc.label}, q) ={' '}
                                    {doc.contributions
                                      .map(
                                        (c) =>
                                          `(${c.docWeight.toFixed(3)}×${c.queryWeight.toFixed(3)})`
                                      )
                                      .join(' + ')}
                                  </span>
                                ) : (
                                  <span>cos({doc.label}, q) = 공통 매칭 단어 0개</span>
                                )
                              }
                              steps={
                                doc.contributions.length > 0
                                  ? `= ${doc.contributions.map((c) => c.product.toFixed(4)).join(' + ')}`
                                  : '모든 차원에서 d̂_t × q̂_t = 0'
                              }
                              result={`= ${doc.cosineScore.toFixed(4)}`}
                              accent={rankIdx === 0 && isMatched ? 'emerald' : 'sky'}
                              className={
                                rankIdx === 0 && isMatched
                                  ? 'text-emerald-400'
                                  : isMatched
                                  ? 'text-sky-300'
                                  : 'text-slate-600'
                              }
                            >
                              {doc.cosineScore.toFixed(4)}
                            </FormulaTooltip>
                          </div>
                        </div>

                        <div className="mt-2.5 h-2 w-full overflow-hidden rounded bg-slate-800/90">
                          <div
                            className={`h-full rounded transition-all duration-200 ${
                              rankIdx === 0 && isMatched
                                ? 'bg-emerald-400'
                                : isMatched
                                ? 'bg-sky-400'
                                : 'bg-slate-700'
                            }`}
                            style={{ width: `${pct}%` }}
                          />
                        </div>

                        <div className="mt-2.5 font-mono text-[11px] text-slate-400 tabular-nums">
                          {doc.contributions.length > 0 ? (
                            <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
                              <span className="text-slate-500">내적 기여:</span>
                              {doc.contributions.map((c, idx) => (
                                <span key={`${doc.docId}-c-${c.term}`}>
                                  {idx > 0 && <span className="text-slate-600 mr-2">+</span>}
                                  <span className="text-sky-300">{c.term}</span>
                                  <span className="text-slate-400">
                                    ({c.docWeight.toFixed(3)}×{c.queryWeight.toFixed(3)}=
                                    <span className="text-emerald-300">{c.product.toFixed(4)}</span>)
                                  </span>
                                </span>
                              ))}
                            </div>
                          ) : (
                            <span className="text-slate-600">
                              공통 유효 토큰 없음 (90.0° 직교 · 내적 = 0.0000 · 상위 검색 결과 제외)
                            </span>
                          )}
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}

              <StepCodeAccordion
                stepId="step2-3"
                phase={2}
                librariesSummary={stepCodeSpecs['step2-3'].librariesSummary}
                isOpen={openCodeSteps['step2-3']}
                onToggle={() => toggleCodeStep('step2-3')}
                variants={stepCodeSpecs['step2-3'].variants}
                inspectors={variableInspectors}
              />
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
