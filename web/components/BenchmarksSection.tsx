import { useEffect, useState, type ReactNode } from 'react';
import { createPortal } from 'react-dom';
import { ArrowRight, Code2, GitBranch, TrendingUp } from 'lucide-react';
import {
  CLASS_METRICS,
  CONFUSION_MATRIX,
  INVERTED_INDEX_BENCHMARKS,
  MISCLASSIFIED_CASES,
  TF_VARIANTS_DATA,
} from '../data/projectData';
import type { DeepLinkIntent, NavigatePageFn } from '../data/navigationData';
import {
  BENCHMARK_CODE_SPECS,
  BENCHMARK_VARIABLE_INSPECTORS,
  type BenchmarkCodeKey,
} from '../utils/benchmarkLibraryCode';
import { FormulaTooltip, MathFrac, MathParen } from './FormulaTooltip';
import { StepCodeAccordion } from './StepCodeAccordion';
import { TfCurveComparisonChart } from './TfCurveComparisonChart';

interface BenchmarksSectionProps {
  onNavigate?: NavigatePageFn;
  deepLinkIntent?: DeepLinkIntent | null;
}

interface BarTooltipState {
  label: string;
  formula: ReactNode;
  steps: string;
  result: string;
  accent: 'sky' | 'emerald';
  anchor: { top: number; bottom: number; left: number; width: number };
}

function getClassMatrixBreakdown(idx: number) {
  const tp = CONFUSION_MATRIX[idx][idx];
  const colVals = CONFUSION_MATRIX.map((row) => row[idx]);
  const rowVals = CONFUSION_MATRIX[idx];
  const predSum = colVals.reduce((a, b) => a + b, 0);
  const actualSum = rowVals.reduce((a, b) => a + b, 0);
  const fpDetails = CONFUSION_MATRIX.map((row, rIdx) =>
    rIdx !== idx && row[idx] > 0 ? `${CLASS_METRICS[rIdx].shortName} ${row[idx]}건` : null
  ).filter(Boolean);
  const fnDetails = rowVals
    .map((val, cIdx) =>
      cIdx !== idx && val > 0 ? `${CLASS_METRICS[cIdx].shortName} ${val}건` : null
    )
    .filter(Boolean);

  return { tp, colVals, rowVals, predSum, actualSum, fpDetails, fnDetails };
}

export function BenchmarksSection({ onNavigate, deepLinkIntent }: BenchmarksSectionProps) {
  const [barTooltip, setBarTooltip] = useState<BarTooltipState | null>(null);
  const [openCodes, setOpenCodes] = useState<Record<BenchmarkCodeKey, boolean>>({
    classifier: false,
    misclassified: false,
    inverted: false,
    tf_bm25: false,
  });

  useEffect(() => {
    if (!deepLinkIntent || deepLinkIntent.page !== 'benchmarks') return;
    const focus = deepLinkIntent.subTarget;
    if (
      focus === 'classifier' ||
      focus === 'misclassified' ||
      focus === 'inverted' ||
      focus === 'tf-bm25'
    ) {
      window.requestAnimationFrame(() => {
        window.requestAnimationFrame(() => {
          const targetEl = document.getElementById(`benchmark-${focus}`);
          if (targetEl) {
            targetEl.scrollIntoView({ behavior: 'smooth', block: 'start' });
          }
        });
      });
    }
  }, [deepLinkIntent]);

  const toggleCode = (key: BenchmarkCodeKey) => {
    setOpenCodes((prev) => ({ ...prev, [key]: !prev[key] }));
  };
  // Grouped bar chart Y-scale: 0.80 .. 1.00 mapped to y=178 .. y=28
  const yMin = 0.8;
  const yMax = 1.0;
  const chartTop = 28;
  const chartBottom = 178;
  const mapMetricY = (val: number) =>
    chartBottom - ((Math.max(yMin, Math.min(yMax, val)) - yMin) / (yMax - yMin)) * (chartBottom - chartTop);

  // Diverging horizontal bar chart geometry for the 5 misclassified cases
  // Range: -0.35 .. +0.48 centered on zeroX
  const divZeroX = 330;
  const divScale = 520; // px per 1.0 score unit

  return (
    <section id="benchmarks" className="pt-6 pb-12 lg:pt-8 lg:pb-14">
      <div className="mx-auto max-w-[1280px] px-6">
        <div className="flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between">
          <div className="max-w-3xl">
            <p className="font-mono text-xs font-medium text-sky-400">
              07 / 08 · 정량 검증 · 실측 실험 리포트 &amp; 보너스 벤치마크
            </p>
            <h1 className="mt-2 text-2xl font-bold tracking-tight text-slate-50 sm:text-3xl break-keep">
              분류 성능, 실제 오분류 5건 및 역색인 가속 실측
            </h1>
            <p className="mt-2 text-[15px] leading-relaxed text-slate-400 break-keep">
              20 Newsgroups 4개 범주(Train 3,029건 · Test 758건, <code className="font-mono">random_state=42</code>)에서
              측정한 혼동 행렬, 오분류 기여도 분해, TF 변형 및 역색인 성능 비교입니다.
            </p>
          </div>

          {onNavigate && (
            <div className="flex flex-wrap items-center gap-2 shrink-0">
              <button
                type="button"
                onClick={() => onNavigate('code-review', 'm4')}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-[#111827] px-3 py-2 text-xs font-medium text-slate-200 hover:border-sky-500/50 hover:text-sky-300 transition-colors cursor-pointer whitespace-nowrap"
              >
                <Code2 className="h-3.5 w-3.5 text-sky-400" aria-hidden="true" />
                <span>05 M4 분류 코드</span>
              </button>
              <button
                type="button"
                onClick={() => onNavigate('engineering', 'scaling')}
                className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-500/35 bg-emerald-500/10 px-3 py-2 text-xs font-medium text-emerald-200 hover:bg-emerald-500/20 transition-colors cursor-pointer whitespace-nowrap"
              >
                <TrendingUp className="h-3.5 w-3.5" aria-hidden="true" />
                <span>07 BM25 심화 설계</span>
                <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
              </button>
            </div>
          )}
        </div>

        {/* Grouped Bar SVG Chart: Per-Category Precision / Recall / F1-Score */}
        <div id="benchmark-classifier" className="scroll-mt-20 mt-7 rounded-xl border border-slate-800 bg-[#111827] p-6">
          <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <div>
              <h3 className="text-base font-semibold text-slate-100">
                4개 카테고리별 Precision · Recall · F1-Score 비교 차트
              </h3>
              <p className="mt-1 text-xs leading-relaxed text-slate-400">
                카테고리별 정밀도·재현율·조화평균 비교(Y축 0.80–1.00 확대, 점선은 전체 Macro-F1 평균 0.9253). 막대나 범례에 마우스를 올리면 혼동 행렬 기준 계산 과정을 확인할 수 있습니다.
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-4 font-mono text-xs text-slate-300">
              <FormulaTooltip
                label="Precision (정밀도)"
                formula={
                  <span className="inline-flex items-center gap-1">
                    <span>Precision =</span>
                    <MathFrac num="TP" den="TP + FP" />
                  </span>
                }
                steps="모델이 해당 카테고리로 예측한 것 중 실제로 정답인 비율 · 예(graphics): 179 / (179+4+5+1) = 179 / 189"
                result="예시: 0.9471 (오예측이 적을수록 높음)"
                accent="sky"
                className="inline-flex items-center gap-1.5"
              >
                <span className="h-2.5 w-2.5 rounded-xs bg-sky-400" aria-hidden="true" />
                <span>Precision</span>
              </FormulaTooltip>
              <FormulaTooltip
                label="Recall (재현율)"
                formula={
                  <span className="inline-flex items-center gap-1">
                    <span>Recall =</span>
                    <MathFrac num="TP" den="TP + FN" />
                  </span>
                }
                steps="실제 해당 카테고리 문서 중 모델이 놓치지 않고 찾아낸 비율 · 예(graphics): 179 / (179+4+8+0) = 179 / 191"
                result="예시: 0.9372 (놓친 문서가 적을수록 높음)"
                accent="sky"
                className="inline-flex items-center gap-1.5"
              >
                <span className="h-2.5 w-2.5 rounded-xs bg-indigo-400" aria-hidden="true" />
                <span>Recall</span>
              </FormulaTooltip>
              <FormulaTooltip
                label="F1-Score (조화평균)"
                formula={
                  <span className="inline-flex items-center gap-1">
                    <span>F1 = 2 ×</span>
                    <MathFrac num="Precision × Recall" den="Precision + Recall" />
                  </span>
                }
                steps="Precision과 Recall의 조화평균 · 두 지표가 한쪽으로 치우치지 않고 모두 높을 때 높은 점수"
                result="예시(graphics): 0.9421 · Macro-F1: 0.9253"
                accent="emerald"
                className="inline-flex items-center gap-1.5"
              >
                <span className="h-2.5 w-2.5 rounded-xs bg-emerald-400" aria-hidden="true" />
                <span>F1-Score</span>
              </FormulaTooltip>
            </div>
          </div>

          <div className="mt-4 overflow-x-auto">
            <svg
              viewBox="0 0 860 222"
              className="w-full min-w-[640px] h-auto"
              role="img"
              aria-label="4개 카테고리별 Precision, Recall, F1-Score 그룹 막대 차트"
            >
              {/* Horizontal Gridlines & Y-Axis Ticks */}
              {[0.8, 0.85, 0.9, 0.95, 1.0].map((tick) => {
                const y = mapMetricY(tick);
                return (
                  <g key={`y-${tick}`}>
                    <line x1="56" y1={y} x2="836" y2={y} stroke="#1E293B" strokeDasharray="3 3" />
                    <text
                      x="48"
                      y={y + 3.5}
                      textAnchor="end"
                      fill="#64748B"
                      fontSize="10"
                      fontFamily="IBM Plex Mono, monospace"
                    >
                      {tick.toFixed(2)}
                    </text>
                  </g>
                );
              })}

              {/* Axes */}
              <line x1="56" y1={chartTop} x2="56" y2={chartBottom} stroke="#475569" strokeWidth="1.2" />
              <line x1="56" y1={chartBottom} x2="836" y2={chartBottom} stroke="#475569" strokeWidth="1.2" />

              {/* Macro-F1 Reference Line (0.9253) */}
              {(() => {
                const macroY = mapMetricY(0.9253);
                return (
                  <g>
                    <line
                      x1="56"
                      y1={macroY}
                      x2="836"
                      y2={macroY}
                      stroke="#34D399"
                      strokeWidth="1.2"
                      strokeDasharray="5 4"
                      strokeOpacity="0.6"
                    />
                    <text
                      x="834"
                      y={macroY - 5}
                      textAnchor="end"
                      fill="#34D399"
                      fontSize="9.5"
                      fontFamily="IBM Plex Mono, monospace"
                    >
                      Macro-F1 0.9253
                    </text>
                  </g>
                );
              })()}

              {/* 4 Category Groups */}
              {CLASS_METRICS.map((cls, idx) => {
                const groupCenter = 152 + idx * 192;
                const barW = 36;
                const gap = 8;
                const stats = getClassMatrixBreakdown(idx);
                const bars = [
                  {
                    key: 'P' as const,
                    val: cls.precision,
                    color: '#38BDF8',
                    x: groupCenter - barW * 1.5 - gap,
                    tooltip: {
                      label: `Precision (정밀도) · ${cls.name}`,
                      formula: (
                        <span className="inline-flex items-center gap-1">
                          <span>Precision =</span>
                          <MathFrac num={stats.tp} den={stats.predSum} />
                        </span>
                      ),
                      steps: `예측 열 합계(${stats.colVals.join('+')}=${stats.predSum}건) 중 정답 ${stats.tp}건 · 오예측 FP: ${stats.fpDetails.join(', ') || '없음'}`,
                      result: `= ${cls.precision.toFixed(4)}`,
                      accent: 'sky' as const,
                    },
                  },
                  {
                    key: 'R' as const,
                    val: cls.recall,
                    color: '#818CF8',
                    x: groupCenter - barW * 0.5,
                    tooltip: {
                      label: `Recall (재현율) · ${cls.name}`,
                      formula: (
                        <span className="inline-flex items-center gap-1">
                          <span>Recall =</span>
                          <MathFrac num={stats.tp} den={stats.actualSum} />
                        </span>
                      ),
                      steps: `실제 행 합계(${stats.rowVals.join('+')}=${stats.actualSum}건) 중 찾은 정답 ${stats.tp}건 · 누락 FN: ${stats.fnDetails.join(', ') || '없음'}`,
                      result: `= ${cls.recall.toFixed(4)}`,
                      accent: 'sky' as const,
                    },
                  },
                  {
                    key: 'F1' as const,
                    val: cls.f1,
                    color: '#34D399',
                    x: groupCenter + barW * 0.5 + gap,
                    tooltip: {
                      label: `F1-Score (조화평균) · ${cls.name}`,
                      formula: (
                        <span className="inline-flex items-center gap-1">
                          <span>F1 = 2 ×</span>
                          <MathFrac
                            num={`${cls.precision.toFixed(4)} × ${cls.recall.toFixed(4)}`}
                            den={`${cls.precision.toFixed(4)} + ${cls.recall.toFixed(4)}`}
                          />
                        </span>
                      ),
                      steps: 'Precision과 Recall의 조화평균 (둘 다 높을수록 고득점)',
                      result: `= ${cls.f1.toFixed(4)}`,
                      accent: 'emerald' as const,
                    },
                  },
                ];

                return (
                  <g key={cls.name}>
                    {bars.map((b) => {
                      const topY = mapMetricY(b.val);
                      const height = Math.max(2, chartBottom - topY);
                      return (
                        <g
                          key={`${cls.name}-${b.key}`}
                          className="cursor-help"
                          onMouseEnter={(e) => {
                            const rect = e.currentTarget.getBoundingClientRect();
                            setBarTooltip({
                              ...b.tooltip,
                              anchor: {
                                top: rect.top,
                                bottom: rect.bottom,
                                left: rect.left,
                                width: rect.width,
                              },
                            });
                          }}
                          onMouseLeave={() => setBarTooltip(null)}
                        >
                          <rect
                            x={b.x}
                            y={topY}
                            width={barW}
                            height={height}
                            rx="4"
                            fill={b.color}
                            fillOpacity="0.88"
                          />
                          <text
                            x={b.x + barW / 2}
                            y={topY - 6}
                            textAnchor="middle"
                            fill="#E2E8F0"
                            fontSize="9.5"
                            fontWeight="600"
                            fontFamily="IBM Plex Mono, monospace"
                          >
                            {b.val.toFixed(3)}
                          </text>
                        </g>
                      );
                    })}

                    <text
                      x={groupCenter}
                      y={chartBottom + 18}
                      textAnchor="middle"
                      fill="#E2E8F0"
                      fontSize="11"
                      fontWeight="600"
                      fontFamily="IBM Plex Mono, monospace"
                    >
                      {cls.name}
                    </text>
                    <text
                      x={groupCenter}
                      y={chartBottom + 33}
                      textAnchor="middle"
                      fill="#64748B"
                      fontSize="9.5"
                      fontFamily="IBM Plex Mono, monospace"
                    >
                      support: {cls.support}건
                    </text>
                  </g>
                );
              })}
            </svg>
          </div>
        </div>

        {/* Row 1: Confusion Matrix + Per-Class Report */}
        <div className="mt-6 grid grid-cols-1 gap-6 lg:grid-cols-12">
          {/* 4x4 Confusion Matrix Heatmap */}
          <div className="rounded-xl border border-slate-800 bg-[#111827] p-6 lg:col-span-6">
            <div className="flex items-baseline justify-between gap-2">
              <h3 className="text-base font-semibold text-slate-100">
                Test 혼동 행렬 (Confusion Matrix · 758건)
              </h3>
              <span className="font-mono text-xs text-emerald-400 tabular-nums">
                정답 701 / 758 (92.4802%)
              </span>
            </div>
            <p className="mt-1 text-xs leading-relaxed text-slate-400">
              행(Row)은 실제 정답, 열(Col)은 모델 예측입니다. 초록색 대각 칸(TP)이 정확히 맞힌 건수이며, 대각선 바깥의 붉은 칸은 서로 다른 범주로 오분류된 건수(총 57건)입니다.
            </p>

            <div className="mt-5 overflow-x-auto">
              <table className="w-full border-collapse text-center font-mono text-xs tabular-nums">
                <thead>
                  <tr>
                    <th className="p-2 text-left text-[11px] font-medium text-slate-500">
                      실제 \ 예측
                    </th>
                    {CLASS_METRICS.map((c) => (
                      <th key={`cm-h-${c.shortName}`} className="p-2 text-[11px] font-medium text-slate-300">
                        {c.shortName}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {CONFUSION_MATRIX.map((row, rIdx) => (
                    <tr key={`cm-r-${rIdx}`} className="border-t border-slate-800/80">
                      <td className="p-2 text-left font-medium text-slate-300">
                        {CLASS_METRICS[rIdx].shortName}
                      </td>
                      {row.map((val, cIdx) => {
                        const isDiag = rIdx === cIdx;
                        const bgStyle = isDiag
                          ? { backgroundColor: `rgba(16, 185, 129, ${(0.18 + (val / 192) * 0.28).toFixed(2)})` }
                          : val > 0
                          ? { backgroundColor: `rgba(244, 63, 94, ${(0.08 + (val / 12) * 0.22).toFixed(2)})` }
                          : undefined;

                        return (
                          <td
                            key={`cm-${rIdx}-${cIdx}`}
                            style={bgStyle}
                            className={`border border-slate-800/70 px-3 py-3 font-semibold ${
                              isDiag
                                ? 'text-emerald-200'
                                : val > 0
                                ? 'text-rose-200'
                                : 'text-slate-600'
                            }`}
                          >
                            {val}
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Per-Class Classification Report */}
          <div className="rounded-xl border border-slate-800 bg-[#111827] p-6 lg:col-span-6">
            <div className="flex items-baseline justify-between gap-2">
              <h3 className="text-base font-semibold text-slate-100">
                범주별 분류 성능 지표 (Classification Report)
              </h3>
              <FormulaTooltip
                label="Macro Average F1-Score"
                formula={
                  <span className="inline-flex items-center gap-1">
                    <span>Macro-F1 =</span>
                    <MathFrac num="0.9421 + 0.9171 + 0.9013 + 0.9408" den="4" />
                  </span>
                }
                steps="4개 카테고리의 F1-Score를 동일한 비중으로 단순 평균 낸 종합 지표"
                result="= 0.9253 (정밀: 0.925329)"
                accent="sky"
                className="font-mono text-xs text-sky-400 tabular-nums"
              >
                Macro-F1: 0.925329
              </FormulaTooltip>
            </div>
            <p className="mt-1 text-xs text-slate-400">
              LogisticRegression(max_iter=1000, random_state=42) · 지표명/수치에 커서를 올리면 혼동 행렬 계산식 표시
            </p>

            <div className="mt-5 overflow-x-auto">
              <table className="w-full border-collapse text-right font-mono text-xs tabular-nums">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400">
                    <th className="py-2 pr-3 text-left font-medium">카테고리</th>
                    <th className="px-2.5 py-2 font-medium">
                      <FormulaTooltip
                        label="Precision (정밀도)"
                        formula={
                          <span className="inline-flex items-center gap-1">
                            <span>Precision =</span>
                            <MathFrac num="TP" den="TP + FP" />
                          </span>
                        }
                        steps="모델이 해당 카테고리로 예측한 것(열 합계) 중 실제로 정답인 비율 · 예(graphics): 179 / (179+4+5+1) = 179 / 189"
                        result="예시(comp.graphics) ≈ 0.9471"
                        accent="sky"
                      >
                        Precision
                      </FormulaTooltip>
                    </th>
                    <th className="px-2.5 py-2 font-medium">
                      <FormulaTooltip
                        label="Recall (재현율)"
                        formula={
                          <span className="inline-flex items-center gap-1">
                            <span>Recall =</span>
                            <MathFrac num="TP" den="TP + FN" />
                          </span>
                        }
                        steps="실제 해당 카테고리 문서(행 합계) 중 모델이 놓치지 않고 찾아낸 비율 · 예(graphics): 179 / (179+4+8+0) = 179 / 191"
                        result="예시(comp.graphics) ≈ 0.9372"
                        accent="sky"
                      >
                        Recall
                      </FormulaTooltip>
                    </th>
                    <th className="px-2.5 py-2 font-medium text-emerald-400">
                      <FormulaTooltip
                        label="F1-Score (조화평균)"
                        formula={
                          <span className="inline-flex items-center gap-1">
                            <span>F1 = 2 ×</span>
                            <MathFrac num="Precision × Recall" den="Precision + Recall" />
                          </span>
                        }
                        steps="Precision과 Recall의 조화평균 · 두 지표가 한쪽으로 치우치지 않고 모두 높을 때 높은 점수"
                        result="예시(comp.graphics) ≈ 0.9421"
                        accent="emerald"
                      >
                        F1-Score
                      </FormulaTooltip>
                    </th>
                    <th className="pl-2.5 py-2 font-medium">
                      <FormulaTooltip
                        label="Support (실제 문서 수)"
                        formula={<span>Support = TP + FN (혼동 행렬 행 합계)</span>}
                        steps="Test 셋 758건 중 해당 카테고리에 실제로 속한 문서 개수"
                        result="전체 합계: 191 + 192 + 191 + 184 = 758건"
                        accent="sky"
                      >
                        Support
                      </FormulaTooltip>
                    </th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {CLASS_METRICS.map((cls, idx) => {
                    const stats = getClassMatrixBreakdown(idx);
                    return (
                      <tr key={cls.name}>
                        <td className="py-3 pr-3 text-left text-slate-200">{cls.name}</td>
                        <td className="px-2.5 py-3 text-slate-300">
                          <FormulaTooltip
                            label={`Precision (정밀도) · ${cls.name}`}
                            formula={
                              <span className="inline-flex items-center gap-1">
                                <span>Precision =</span>
                                <MathFrac num={stats.tp} den={stats.predSum} />
                              </span>
                            }
                            steps={`예측(${cls.shortName} 열): ${stats.colVals.join(' + ')} = ${stats.predSum}건 중 정답 ${stats.tp}건 · 오예측(FP): ${stats.fpDetails.join(', ') || '없음'}`}
                            result={`= ${cls.precision.toFixed(4)}`}
                            accent="sky"
                          >
                            {cls.precision.toFixed(4)}
                          </FormulaTooltip>
                        </td>
                        <td className="px-2.5 py-3 text-slate-300">
                          <FormulaTooltip
                            label={`Recall (재현율) · ${cls.name}`}
                            formula={
                              <span className="inline-flex items-center gap-1">
                                <span>Recall =</span>
                                <MathFrac num={stats.tp} den={stats.actualSum} />
                              </span>
                            }
                            steps={`실제(${cls.shortName} 행): ${stats.rowVals.join(' + ')} = ${stats.actualSum}건 중 정답 ${stats.tp}건 · 누락(FN): ${stats.fnDetails.join(', ') || '없음'}`}
                            result={`= ${cls.recall.toFixed(4)}`}
                            accent="sky"
                          >
                            {cls.recall.toFixed(4)}
                          </FormulaTooltip>
                        </td>
                        <td className="px-2.5 py-3 font-semibold text-emerald-300">
                          <FormulaTooltip
                            label={`F1-Score (조화평균) · ${cls.name}`}
                            formula={
                              <span className="inline-flex items-center gap-1">
                                <span>F1 = 2 ×</span>
                                <MathFrac
                                  num={`${cls.precision.toFixed(4)} × ${cls.recall.toFixed(4)}`}
                                  den={`${cls.precision.toFixed(4)} + ${cls.recall.toFixed(4)}`}
                                />
                              </span>
                            }
                            steps={`Precision(${cls.precision.toFixed(4)})과 Recall(${cls.recall.toFixed(4)})의 조화평균`}
                            result={`= ${cls.f1.toFixed(4)}`}
                            accent="emerald"
                          >
                            {cls.f1.toFixed(4)}
                          </FormulaTooltip>
                        </td>
                        <td className="pl-2.5 py-3 text-slate-400">{cls.support}</td>
                      </tr>
                    );
                  })}
                  <tr className="border-t border-slate-700 bg-[#090E1A] font-semibold">
                    <td className="py-3 pr-3 pl-2 text-left text-sky-300">Macro Average</td>
                    <td className="px-2.5 py-3 text-slate-200">
                      <FormulaTooltip
                        label="Macro Average · Precision"
                        formula={
                          <span className="inline-flex items-center gap-1">
                            <MathFrac num="0.9471 + 0.9124 + 0.8725 + 0.9766" den="4" />
                          </span>
                        }
                        steps="4개 카테고리 Precision을 동일 비중으로 단순 평균"
                        result="= 0.9272"
                        accent="sky"
                      >
                        0.9272
                      </FormulaTooltip>
                    </td>
                    <td className="px-2.5 py-3 text-slate-200">
                      <FormulaTooltip
                        label="Macro Average · Recall"
                        formula={
                          <span className="inline-flex items-center gap-1">
                            <MathFrac num="0.9372 + 0.9219 + 0.9319 + 0.9076" den="4" />
                          </span>
                        }
                        steps="4개 카테고리 Recall을 동일 비중으로 단순 평균"
                        result="= 0.9246"
                        accent="sky"
                      >
                        0.9246
                      </FormulaTooltip>
                    </td>
                    <td className="px-2.5 py-3 text-emerald-400">
                      <FormulaTooltip
                        label="Macro Average · F1-Score"
                        formula={
                          <span className="inline-flex items-center gap-1">
                            <MathFrac num="0.9421 + 0.9171 + 0.9013 + 0.9408" den="4" />
                          </span>
                        }
                        steps="4개 카테고리 F1-Score를 동일 비중으로 단순 평균 낸 값"
                        result="= 0.9253"
                        accent="emerald"
                      >
                        0.9253
                      </FormulaTooltip>
                    </td>
                    <td className="pl-2.5 pr-2 py-3 text-slate-300">758</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>
        </div>

        {/* Classifier Implementation Code (Core Mission · scikit-learn) */}
        <div className="mt-3">
          <StepCodeAccordion
            stepId="bench-classifier"
            phase={2}
            librariesSummary={BENCHMARK_CODE_SPECS.classifier.librariesSummary}
            isOpen={openCodes.classifier}
            onToggle={() => toggleCode('classifier')}
            variants={BENCHMARK_CODE_SPECS.classifier.variants}
            inspectors={BENCHMARK_VARIABLE_INSPECTORS}
          />
        </div>

        {/* Row 2: 5 Actual Misclassified Test Cases */}
        <div id="benchmark-misclassified" className="scroll-mt-20 mt-6 rounded-xl border border-slate-800 bg-[#111827] p-6">
          <div className="flex flex-col gap-2 sm:flex-row sm:items-start sm:justify-between">
            <div>
              <div className="font-mono text-[11px] font-semibold text-sky-400">
                필수 과제 · src/classifier.py (LogisticRegression 가중치 분해)
              </div>
              <h3 className="mt-0.5 text-base font-semibold text-slate-100 break-keep">
                실제 Test 오분류 5건 기여도 분석 (Test ID: 3, 5, 13, 19, 25)
              </h3>
            </div>
            <div className="flex flex-wrap items-center gap-2 shrink-0">
              <span className="font-mono text-xs text-slate-400">
                Δ = (b_ŷ − b_y) + Σ x_t (w_ŷ,t − w_y,t)
              </span>
              {onNavigate && (
                <>
                  <button
                    type="button"
                    onClick={() => onNavigate('code-review', 'm4')}
                    className="inline-flex items-center gap-1 rounded-md border border-sky-500/35 bg-sky-500/10 px-2.5 py-1 text-[11px] font-medium text-sky-200 hover:bg-sky-500/20 transition-colors cursor-pointer whitespace-nowrap"
                  >
                    <Code2 className="h-3 w-3" aria-hidden="true" />
                    <span>M4 마진 코드</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => onNavigate('node-graph', 'classify')}
                    className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-[#090E1A] px-2.5 py-1 text-[11px] font-medium text-slate-200 hover:border-emerald-400/50 hover:text-emerald-200 transition-colors cursor-pointer whitespace-nowrap"
                  >
                    <GitBranch className="h-3 w-3 text-emerald-400" aria-hidden="true" />
                    <span>분류 노드 그래프</span>
                  </button>
                </>
              )}
            </div>
          </div>
          <p className="mt-1.5 text-xs leading-relaxed text-slate-400 break-keep">
            Test 데이터에서 실제 레이블(<code className="font-mono text-emerald-300">y</code>)과 예측(<code className="font-mono text-rose-300">ŷ</code>)이 어긋난 57건 중 앞선 5건을 뽑아, 오판을 일으킨 로짓 점수 차이(<code className="font-mono text-slate-200">Δ &gt; 0</code>)를 클래스 기본 편향(절편 차이)과 단어별 가중치 기여 합으로 분해해 원인을 진단했습니다.
          </p>

          {/* Diverging +/- Horizontal Bar SVG Chart */}
          <div className="mt-4 rounded-lg border border-slate-800 bg-[#090E1A] p-4">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2 text-xs">
              <span className="font-medium text-slate-300">
                절편 차이(b_ŷ − b_y) vs 단어 가중치 합산(Σ x_t Δw_t) 방향성 비교
              </span>
              <div className="flex flex-wrap items-center gap-4 font-mono text-[11px] text-slate-300">
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-xs bg-amber-400" aria-hidden="true" />
                  <span>절편 차이 (+)</span>
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-xs bg-emerald-400" aria-hidden="true" />
                  <span>단어 합산 (− 정답 지지)</span>
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-xs bg-sky-400" aria-hidden="true" />
                  <span>단어 합산 (+ 오판 지지)</span>
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rotate-45 bg-rose-400" aria-hidden="true" />
                  <span>최종 Δ (&gt;0 오분류)</span>
                </span>
              </div>
            </div>

            <div className="overflow-x-auto">
              <svg
                viewBox="0 0 820 264"
                className="w-full min-w-[620px] h-auto"
                role="img"
                aria-label="오분류 5건의 절편 차이와 단어 가중치 합산 기여도를 양수와 음수 방향 수평 막대로 나타낸 차트"
              >
                {/* Vertical Gridlines (-0.30 to +0.50) */}
                {[-0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3, 0.4, 0.5].map((tick) => {
                  const x = divZeroX + tick * divScale;
                  const isZero = tick === 0;
                  return (
                    <g key={`div-x-${tick}`}>
                      <line
                        x1={x}
                        y1="20"
                        x2={x}
                        y2="232"
                        stroke={isZero ? '#64748B' : '#1E293B'}
                        strokeWidth={isZero ? 1.5 : 1}
                        strokeDasharray={isZero ? undefined : '3 3'}
                      />
                      <text
                        x={x}
                        y="248"
                        textAnchor="middle"
                        fill={isZero ? '#E2E8F0' : '#64748B'}
                        fontSize="9.5"
                        fontWeight={isZero ? '600' : '400'}
                        fontFamily="IBM Plex Mono, monospace"
                      >
                        {tick > 0 ? `+${tick.toFixed(1)}` : tick.toFixed(1)}
                      </text>
                    </g>
                  );
                })}

                <text x="195" y="13" textAnchor="middle" fill="#6EE7B7" fontSize="9.5" fontFamily="Noto Sans KR, sans-serif">
                  ← 실제 정답 클래스 지지 (−)
                </text>
                <text x="515" y="13" textAnchor="middle" fill="#FDA4AF" fontSize="9.5" fontFamily="Noto Sans KR, sans-serif">
                  예측 오분류 클래스 지지 (+) →
                </text>

                {MISCLASSIFIED_CASES.map((item, idx) => {
                  const rowY = 30 + idx * 40;
                  const wordSum = item.margin - item.interceptDiff;
                  const interceptW = Math.abs(item.interceptDiff) * divScale;
                  const wordW = Math.abs(wordSum) * divScale;
                  const wordX = wordSum >= 0 ? divZeroX : divZeroX - wordW;
                  const deltaX = divZeroX + item.margin * divScale;

                  return (
                    <g key={`div-row-${item.testId}`}>
                      {/* Row label */}
                      <text
                        x="10"
                        y={rowY + 13}
                        fill="#38BDF8"
                        fontSize="11"
                        fontWeight="700"
                        fontFamily="IBM Plex Mono, monospace"
                      >
                        ID #{item.testId}
                      </text>
                      <text
                        x="10"
                        y={rowY + 26}
                        fill="#94A3B8"
                        fontSize="9"
                        fontFamily="IBM Plex Mono, monospace"
                      >
                        {item.actual.split('.').pop()} → {item.predicted.split('.').pop()}
                      </text>

                      {/* Bar 1 (Top): Intercept Difference (+) */}
                      <rect
                        x={divZeroX}
                        y={rowY + 1}
                        width={interceptW}
                        height="12"
                        rx="2.5"
                        fill="#F59E0B"
                        fillOpacity="0.9"
                      />
                      <text
                        x={divZeroX + interceptW + 5}
                        y={rowY + 10.5}
                        fill="#FDE68A"
                        fontSize="9"
                        fontFamily="IBM Plex Mono, monospace"
                      >
                        절편 +{item.interceptDiff.toFixed(4)}
                      </text>

                      {/* Bar 2 (Bottom): Net Word Weight Contribution (+/-) */}
                      <rect
                        x={wordX}
                        y={rowY + 16}
                        width={wordW}
                        height="12"
                        rx="2.5"
                        fill={wordSum >= 0 ? '#38BDF8' : '#10B981'}
                        fillOpacity="0.88"
                      />
                      <text
                        x={wordSum >= 0 ? wordX + wordW + 5 : wordX - 5}
                        y={rowY + 25.5}
                        textAnchor={wordSum >= 0 ? 'start' : 'end'}
                        fill={wordSum >= 0 ? '#7DD3FC' : '#6EE7B7'}
                        fontSize="9"
                        fontFamily="IBM Plex Mono, monospace"
                      >
                        단어 {wordSum >= 0 ? `+${wordSum.toFixed(4)}` : wordSum.toFixed(4)}
                      </text>

                      {/* Final Net Margin Δ Diamond Marker */}
                      <polygon
                        points={`${deltaX},${rowY + 8} ${deltaX + 5},${rowY + 14} ${deltaX},${rowY + 20} ${deltaX - 5},${rowY + 14}`}
                        fill="#FB7185"
                        stroke="#090E1A"
                        strokeWidth="1"
                      />
                      <text
                        x="812"
                        y={rowY + 18}
                        textAnchor="end"
                        fill="#FDA4AF"
                        fontSize="10"
                        fontWeight="700"
                        fontFamily="IBM Plex Mono, monospace"
                      >
                        Δ = +{item.margin.toFixed(4)}
                      </text>
                    </g>
                  );
                })}
              </svg>
            </div>
          </div>

          <div className="mt-5 overflow-x-auto">
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="py-2.5 pr-3 font-mono font-medium">Test ID</th>
                  <th className="px-3 py-2.5 font-medium">실제 → 예측</th>
                  <th className="px-3 py-2.5 text-right font-mono font-medium">절편 차이</th>
                  <th className="px-3 py-2.5 text-right font-mono font-medium">최종 Δ</th>
                  <th className="px-3 py-2.5 font-medium">핵심 단어 기여 &amp; BoW 오분류 원인</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {MISCLASSIFIED_CASES.map((item) => (
                  <tr key={item.testId} className="align-top">
                    <td className="py-3.5 pr-3 font-mono font-semibold text-sky-400 tabular-nums">
                      #{item.testId}
                    </td>
                    <td className="px-3 py-3.5 font-mono whitespace-nowrap">
                      <span className="text-emerald-300">{item.actual}</span>
                      <span className="mx-1.5 text-slate-500">→</span>
                      <span className="text-rose-300">{item.predicted}</span>
                    </td>
                    <td className="px-3 py-3.5 text-right font-mono text-amber-300 tabular-nums">
                      +{item.interceptDiff.toFixed(4)}
                    </td>
                    <td className="px-3 py-3.5 text-right font-mono font-semibold text-rose-300 tabular-nums">
                      +{item.margin.toFixed(4)}
                    </td>
                    <td className="px-3 py-3.5 leading-relaxed text-slate-300">
                      <div className="font-mono text-[11px] text-slate-400">{item.keySignals}</div>
                      <div className="mt-1 text-slate-200">{item.analysis}</div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <StepCodeAccordion
            stepId="bench-misclassified"
            phase={2}
            librariesSummary={BENCHMARK_CODE_SPECS.misclassified.librariesSummary}
            isOpen={openCodes.misclassified}
            onToggle={() => toggleCode('misclassified')}
            variants={BENCHMARK_CODE_SPECS.misclassified.variants}
            inspectors={BENCHMARK_VARIABLE_INSPECTORS}
          />
        </div>

        {/* Row 3: Bonus Benchmarks (Stacked Vertically for Full-Width Code Readability) */}
        <div className="mt-6 space-y-6">
          {/* Inverted Index Speedup */}
          <div id="benchmark-inverted" className="scroll-mt-20 rounded-xl border border-slate-800 bg-[#111827] p-6">
            <div className="flex flex-wrap items-start justify-between gap-2">
              <div>
                <div className="font-mono text-[11px] font-semibold text-emerald-400">
                  보너스 과제 · src/bonus/inverted_index.py (NumPy + dict 직접 구현)
                </div>
                <h3 className="mt-0.5 text-base font-semibold text-slate-100 break-keep">
                  역색인(Inverted Index) 검색 지연 단축 실측
                </h3>
              </div>
              <div className="flex flex-wrap items-center gap-2 shrink-0">
                <span className="font-mono text-xs text-emerald-400 tabular-nums">
                  최대 점수 오차 0.0 · Top-5 일치 100%
                </span>
                {onNavigate && (
                  <button
                    type="button"
                    onClick={() => onNavigate('code-review', 'bonus')}
                    className="inline-flex items-center gap-1 rounded-md border border-emerald-500/35 bg-emerald-500/10 px-2.5 py-1 text-[11px] font-medium text-emerald-200 hover:bg-emerald-500/20 transition-colors cursor-pointer whitespace-nowrap"
                  >
                    <Code2 className="h-3 w-3" aria-hidden="true" />
                    <span>Bonus 역색인 코드</span>
                  </button>
                )}
              </div>
            </div>
            <p className="mt-1.5 text-xs leading-relaxed text-slate-400 break-keep">
              33,297차원 전체를 곱하는 Dense 행렬 스캔 대신, 질의에 등장한 단어의 포스팅 리스트(비영 문서 목록)만 순회해 0 곱셈을 완전히 건너뛰므로 수학적으로 동일한 점수(오차 0.0)를 수십 배 빠르게 계산합니다.
              <span className="ml-1.5 font-mono text-[11px] text-slate-500">
                인덱스 구축 0.4633s · BLAS 2스레드 3회 중앙값
              </span>
            </p>

            <div className="mt-5 space-y-4">
              {INVERTED_INDEX_BENCHMARKS.map((row) => {
                const speedup = row.denseMs / row.invertedMs;
                const invertedWidth = Math.max(2, (row.invertedMs / row.denseMs) * 100);
                return (
                  <div key={row.query} className="space-y-1.5">
                    <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                      <span className="font-mono text-slate-200">{row.query}</span>
                      <span className="font-mono text-slate-400 tabular-nums">
                        Dense <span className="text-slate-300">{row.denseMs.toFixed(2)}ms</span> →
                        역색인 <span className="font-semibold text-emerald-400">{row.invertedMs.toFixed(4)}ms</span>
                        <span className="ml-2 text-sky-400">({speedup.toFixed(1)}×)</span>
                      </span>
                    </div>
                    <div className="space-y-1">
                      <div className="h-1.5 w-full rounded bg-slate-800 overflow-hidden">
                        <div className="h-full bg-slate-500/70 rounded" style={{ width: '100%' }} />
                      </div>
                      <div className="h-1.5 w-full rounded bg-slate-800 overflow-hidden">
                        <div
                          className="h-full bg-emerald-400 rounded"
                          style={{ width: `${invertedWidth}%` }}
                        />
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>

            <StepCodeAccordion
              stepId="bench-inverted"
              phase={1}
              librariesSummary={BENCHMARK_CODE_SPECS.inverted.librariesSummary}
              isOpen={openCodes.inverted}
              onToggle={() => toggleCode('inverted')}
              variants={BENCHMARK_CODE_SPECS.inverted.variants}
              inspectors={BENCHMARK_VARIABLE_INSPECTORS}
            />
          </div>

          {/* TF Variations & BM25 Summary */}
          <div id="benchmark-tf-bm25" className="scroll-mt-20 rounded-xl border border-slate-800 bg-[#111827] p-6">
            <div className="flex flex-wrap items-start justify-between gap-2">
              <div>
                <div className="font-mono text-[11px] font-semibold text-emerald-400">
                  보너스 과제 · src/bonus/tf_variations.py · bm25.py (NumPy 직접 구현)
                </div>
                <h3 className="mt-0.5 text-base font-semibold text-slate-100 break-keep">
                  TF 변형 (Raw · Log · Double) 비교 &amp; BM25 Okapi 검증
                </h3>
              </div>
              <div className="flex flex-wrap items-center gap-2 shrink-0">
                <span className="font-mono text-xs font-semibold text-emerald-400 tabular-nums">
                  BM25 독립 수식 오차 2.2204e-16
                </span>
                {onNavigate && (
                  <>
                    <button
                      type="button"
                      onClick={() => onNavigate('code-review', 'bonus')}
                      className="inline-flex items-center gap-1 rounded-md border border-emerald-500/35 bg-emerald-500/10 px-2.5 py-1 text-[11px] font-medium text-emerald-200 hover:bg-emerald-500/20 transition-colors cursor-pointer whitespace-nowrap"
                    >
                      <Code2 className="h-3 w-3" aria-hidden="true" />
                      <span>Bonus TF·BM25 코드</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => onNavigate('engineering', 'scaling')}
                      className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-[#090E1A] px-2.5 py-1 text-[11px] font-medium text-sky-300 hover:border-sky-500/50 transition-colors cursor-pointer whitespace-nowrap"
                    >
                      <span>BM25 수학 심화</span>
                      <ArrowRight className="h-3 w-3" aria-hidden="true" />
                    </button>
                  </>
                )}
              </div>
            </div>
            <p className="mt-1.5 text-xs leading-relaxed text-slate-400 break-keep">
              단어 반복 횟수를 그대로 쓰는 기본 Raw TF와 반복 증가 폭을 완만하게 꺾는 Log·Double TF, 그리고 분수식 포화·문서 길이 보정을 결합한 BM25 Okapi의 동작 차이를 수식·곡선·분류 실측으로 함께 비교합니다.
            </p>

            <div className="mt-4 grid grid-cols-1 gap-5 lg:grid-cols-12 lg:items-start">
              {/* Left: 3-Way Comparison Explanation + BM25 Okapi Verification */}
              <div className="space-y-4 lg:col-span-7">
                <div className="rounded-lg border border-slate-800 bg-[#090E1A] p-4">
                  <p className="text-xs leading-relaxed text-slate-200">
                    <strong className="font-semibold text-emerald-300">BM25</strong>는 Smooth TF-IDF나
                    로그(<code className="font-mono text-sky-300">ln</code>)로 꺾는 방식(Log TF)과 달리,{' '}
                    <strong className="font-semibold text-slate-100">
                      분수 형태의 포화(Saturation) 곡선과 문서 길이 보정이 결합된 별도의 랭킹 공식
                    </strong>
                    입니다.
                  </p>

                  <div className="mt-3.5 space-y-3 text-xs">
                    {/* 1. Smooth TF-IDF */}
                    <div className="rounded-md border border-slate-800/90 bg-[#0D1424] px-3.5 py-2.5">
                      <div className="font-semibold text-sky-300">
                        1. Smooth TF-IDF <span className="font-mono text-[11px] font-normal text-slate-400">(필수 과제)</span>
                      </div>
                      <ul className="mt-1.5 space-y-1 text-slate-300 leading-relaxed">
                        <li>
                          <span className="font-medium text-slate-200">TF:</span> 단어 출현 횟수 그대로 사용{' '}
                          <code className="font-mono text-[11px] text-slate-300">(Raw Count: tf(d, t))</code>
                        </li>
                        <li className="flex flex-wrap items-center gap-1.5">
                          <span className="font-medium text-slate-200">IDF:</span>
                          <span className="inline-flex items-center gap-0.5 font-mono text-[11px] text-sky-200">
                            <span>ln</span>
                            <MathParen>
                              <MathFrac num="1 + N" den="1 + df(t)" />
                            </MathParen>
                            <span>+ 1</span>
                          </span>
                        </li>
                        <li>
                          <span className="font-medium text-slate-200">길이 보정:</span> 벡터 전체 크기를 1로 맞추는 L2 정규화
                        </li>
                      </ul>
                    </div>

                    {/* 2. Log Normalization */}
                    <div className="rounded-md border border-slate-800/90 bg-[#0D1424] px-3.5 py-2.5">
                      <div className="font-semibold text-sky-300">
                        2. Log Normalization{' '}
                        <code className="font-mono text-[11px] font-normal text-slate-300">(1 + ln(tf))</code>{' '}
                        <span className="font-mono text-[11px] font-normal text-slate-400">(보너스 TF 변형)</span>
                      </div>
                      <p className="mt-1 text-slate-300 leading-relaxed">
                        자연로그(<code className="font-mono text-[11px] text-sky-300">ln</code>)로 TF 증가 폭을 완만하게 꺾어 반복 단어 쏠림을 완화하는 방식입니다.
                      </p>
                    </div>

                    {/* 3. BM25 Okapi */}
                    <div className="rounded-md border border-emerald-500/25 bg-[#0D1424] px-3.5 py-2.5">
                      <div className="font-semibold text-emerald-300">
                        3. BM25 Okapi <span className="font-mono text-[11px] font-normal text-slate-400">(보너스 과제)</span>
                      </div>
                      <p className="mt-1 text-slate-300">로그가 아니라 <strong className="text-slate-100">분수식 포화</strong>를 사용합니다:</p>
                      <div className="mt-2 overflow-x-auto rounded border border-slate-800 bg-[#070B14] px-3 py-2 font-mono text-[11px] text-emerald-200">
                        <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
                          <span>S(d, q) = Σ</span>
                          <MathFrac
                            num="idf(t) · tf · (k₁ + 1)"
                            den={
                              <span className="inline-flex items-center gap-1">
                                <span>tf + k₁</span>
                                <MathParen>
                                  <span className="inline-flex items-center gap-1">
                                    <span>1 − b + b ·</span>
                                    <MathFrac num="|d|" den="avgdl" />
                                  </span>
                                </MathParen>
                              </span>
                            }
                          />
                        </span>
                      </div>
                      <ul className="mt-2 space-y-1 text-slate-300 leading-relaxed">
                        <li>
                          <code className="font-mono text-[11px] font-semibold text-amber-300">k₁ = 1.5</code>{' '}
                          <span className="font-medium text-slate-200">(TF 포화):</span> 단어가 10번, 100번 반복되어도 로그처럼 계속 커지지 않고{' '}
                          <strong className="text-slate-100">일정 상한선(k₁ + 1 = 2.5)에 수렴</strong>
                        </li>
                        <li>
                          <code className="font-mono text-[11px] font-semibold text-amber-300">b = 0.75</code>{' '}
                          <span className="font-medium text-slate-200">(문서 길이 보정):</span> 문서 길이(
                          <code className="font-mono text-[11px]">|d|</code>)가 평균 길이(
                          <code className="font-mono text-[11px]">avgdl</code>)보다 길면 분모를 키워 점수를 깎음
                        </li>
                      </ul>
                    </div>
                  </div>
                </div>

                <div className="rounded-lg border border-slate-800 bg-[#090E1A] p-3.5">
                  <div className="flex flex-wrap items-baseline justify-between gap-1.5">
                    <h4 className="text-xs font-semibold text-slate-100">BM25 Okapi 수식 검증</h4>
                    <span className="font-mono text-[11px] font-semibold text-emerald-400 tabular-nums">
                      오차 2.2204e-16
                    </span>
                  </div>
                  <p className="mt-1.5 text-[11px] leading-relaxed text-slate-400">
                    <code className="font-mono text-slate-200">k1=1.5, b=0.75</code>로 Toy 코퍼스 3건(
                    <code className="font-mono">["cat","sat","sat"]</code>,{' '}
                    <code className="font-mono">["cat","dog"]</code>,{' '}
                    <code className="font-mono">["dog"]</code>)을 독립 수식과 대조해 기대 점수{' '}
                    <code className="font-mono text-sky-300">[1.5909, 0.4700, 0.0000]</code>과 정밀
                    일치(기준 <code className="font-mono">1e-6</code> 통과)를 확인했습니다.
                  </p>
                </div>
              </div>

              {/* Right: Curve Comparison Chart + Minimal TF Table */}
              <div className="space-y-4 lg:col-span-5">
                <TfCurveComparisonChart />

                <div className="rounded-lg border border-slate-800 bg-[#090E1A] p-3.5">
                  <div className="flex items-baseline justify-between gap-2">
                    <h4 className="text-xs font-semibold text-slate-100">TF 변형 실측 비교</h4>
                    <span className="font-mono text-[10px] text-slate-400">Train 3,029 / Test 758</span>
                  </div>
                  <div className="mt-2.5 overflow-x-auto">
                    <table className="w-full border-collapse text-right font-mono text-[11px] tabular-nums">
                      <thead>
                        <tr className="border-b border-slate-800 text-slate-400">
                          <th className="py-1.5 pr-2 text-left font-medium">방식</th>
                          <th className="px-1.5 py-1.5 font-medium">Acc</th>
                          <th className="px-1.5 py-1.5 font-medium">F1</th>
                          <th className="pl-1.5 py-1.5 font-medium">Top-5</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800/70">
                        {TF_VARIANTS_DATA.map((v) => (
                          <tr key={v.name}>
                            <td className="py-2 pr-2 text-left font-sans text-slate-200">
                              <div className="font-medium leading-tight">{v.name}</div>
                              <div className="font-mono text-[10px] text-slate-500">{v.formula}</div>
                            </td>
                            <td className="px-1.5 py-2 text-slate-200">{v.accuracy.toFixed(2)}%</td>
                            <td className="px-1.5 py-2 text-emerald-300">{v.macroF1.toFixed(4)}</td>
                            <td className="pl-1.5 py-2 text-sky-300">{v.spaceOverlap.toFixed(1)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </div>
            </div>

            <StepCodeAccordion
              stepId="bench-tf-bm25"
              phase={1}
              librariesSummary={BENCHMARK_CODE_SPECS.tf_bm25.librariesSummary}
              isOpen={openCodes.tf_bm25}
              onToggle={() => toggleCode('tf_bm25')}
              variants={BENCHMARK_CODE_SPECS.tf_bm25.variants}
              inspectors={BENCHMARK_VARIABLE_INSPECTORS}
            />
          </div>
        </div>
      </div>

      {/* Portal Tooltip for SVG Grouped Bar Chart */}
      {barTooltip && typeof document !== 'undefined' && typeof window !== 'undefined'
        ? (() => {
            const vw = window.innerWidth;
            const maxWidth = Math.min(380, vw - 24);
            const centerX = barTooltip.anchor.left + barTooltip.anchor.width / 2;
            const left = Math.max(12, Math.min(centerX - maxWidth / 2, vw - maxWidth - 12));
            const placeAbove = barTooltip.anchor.top > 150;
            const top = placeAbove ? barTooltip.anchor.top - 9 : barTooltip.anchor.bottom + 9;
            const arrowLeft = Math.max(16, Math.min(centerX - left, maxWidth - 16));
            const borderCls =
              barTooltip.accent === 'emerald' ? 'border-emerald-400/45' : 'border-sky-400/45';
            const labelCls =
              barTooltip.accent === 'emerald' ? 'text-emerald-400' : 'text-sky-400';
            const resultCls =
              barTooltip.accent === 'emerald' ? 'text-emerald-300' : 'text-sky-300';

            return createPortal(
              <div
                role="tooltip"
                style={{
                  position: 'fixed',
                  left: `${left}px`,
                  top: `${top}px`,
                  width: `${maxWidth}px`,
                  transform: placeAbove ? 'translateY(-100%)' : 'none',
                  zIndex: 70,
                }}
                className={`pointer-events-none rounded-lg border ${borderCls} bg-[#0A1120]/98 px-3 py-2.5 text-left shadow-2xl shadow-black/80 backdrop-blur-md`}
              >
                <div
                  aria-hidden="true"
                  style={{ left: `${arrowLeft}px` }}
                  className={`absolute h-2 w-2 -translate-x-1/2 rotate-45 ${borderCls} bg-[#0A1120] ${
                    placeAbove
                      ? '-bottom-[4.5px] border-r border-b'
                      : '-top-[4.5px] border-l border-t'
                  }`}
                />
                <div className={`font-mono text-[10px] font-semibold ${labelCls}`}>
                  {barTooltip.label}
                </div>
                <div className="mt-1.5 flex flex-wrap items-center gap-1 font-mono text-xs text-slate-100 tabular-nums">
                  {barTooltip.formula}
                </div>
                <div className="mt-1 font-mono text-[11px] leading-relaxed text-slate-400 tabular-nums break-words">
                  {barTooltip.steps}
                </div>
                <div className={`mt-1 font-mono text-xs font-bold tabular-nums ${resultCls}`}>
                  {barTooltip.result}
                </div>
              </div>,
              document.body
            );
          })()
        : null}
    </section>
  );
}
