import {
  CLASS_METRICS,
  CONFUSION_MATRIX,
  INVERTED_INDEX_BENCHMARKS,
  MISCLASSIFIED_CASES,
  TF_VARIANTS_DATA,
} from '../data/projectData';

export function BenchmarksSection() {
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
    <section id="benchmarks" className="py-16 lg:py-20">
      <div className="mx-auto max-w-[1200px] px-6">
        <div className="max-w-3xl">
          <p className="text-xs font-medium text-sky-400">실측 실험 리포트 &amp; 보너스 벤치마크</p>
          <h2 className="mt-2 text-2xl font-bold tracking-tight text-slate-50 sm:text-3xl">
            분류 성능, 실제 오분류 5건 및 역색인 가속 실측
          </h2>
          <p className="mt-2 text-[15px] leading-relaxed text-slate-400">
            20 Newsgroups 4개 범주(Train 3,029건 · Test 758건, <code className="font-mono">random_state=42</code>)에서
            측정한 혼동 행렬, 오분류 기여도 분해, TF 변형 및 역색인 성능 비교입니다.
          </p>
        </div>

        {/* Grouped Bar SVG Chart: Per-Category Precision / Recall / F1-Score */}
        <div className="mt-8 rounded-xl border border-slate-800 bg-[#111827] p-6">
          <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <div>
              <h3 className="text-base font-semibold text-slate-100">
                4개 카테고리별 Precision · Recall · F1-Score 비교 차트
              </h3>
              <p className="mt-1 text-xs text-slate-400">
                Y축 0.80–1.00 확대 구간 · 점선은 전체 Macro-F1 평균(0.9253) 기준선
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-4 font-mono text-xs text-slate-300">
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-xs bg-sky-400" aria-hidden="true" />
                <span>Precision</span>
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-xs bg-indigo-400" aria-hidden="true" />
                <span>Recall</span>
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-xs bg-emerald-400" aria-hidden="true" />
                <span>F1-Score</span>
              </span>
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
                const bars = [
                  { key: 'P', val: cls.precision, color: '#38BDF8', x: groupCenter - barW * 1.5 - gap },
                  { key: 'R', val: cls.recall, color: '#818CF8', x: groupCenter - barW * 0.5 },
                  { key: 'F1', val: cls.f1, color: '#34D399', x: groupCenter + barW * 0.5 + gap },
                ];

                return (
                  <g key={cls.name}>
                    {bars.map((b) => {
                      const topY = mapMetricY(b.val);
                      const height = Math.max(2, chartBottom - topY);
                      return (
                        <g key={`${cls.name}-${b.key}`}>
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
            <p className="mt-1 text-xs text-slate-400">
              행(Row): 실제 클래스 · 열(Col): LogisticRegression 예측 클래스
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
              <span className="font-mono text-xs text-sky-400 tabular-nums">
                Macro-F1: 0.925329
              </span>
            </div>
            <p className="mt-1 text-xs text-slate-400">
              LogisticRegression(max_iter=1000, random_state=42) · 27회 반복 수렴
            </p>

            <div className="mt-5 overflow-x-auto">
              <table className="w-full border-collapse text-right font-mono text-xs tabular-nums">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400">
                    <th className="py-2 pr-3 text-left font-medium">카테고리</th>
                    <th className="px-2.5 py-2 font-medium">Precision</th>
                    <th className="px-2.5 py-2 font-medium">Recall</th>
                    <th className="px-2.5 py-2 font-medium text-emerald-400">F1-Score</th>
                    <th className="pl-2.5 py-2 font-medium">Support</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {CLASS_METRICS.map((cls) => (
                    <tr key={cls.name}>
                      <td className="py-3 pr-3 text-left text-slate-200">{cls.name}</td>
                      <td className="px-2.5 py-3 text-slate-300">{cls.precision.toFixed(4)}</td>
                      <td className="px-2.5 py-3 text-slate-300">{cls.recall.toFixed(4)}</td>
                      <td className="px-2.5 py-3 font-semibold text-emerald-300">
                        {cls.f1.toFixed(4)}
                      </td>
                      <td className="pl-2.5 py-3 text-slate-400">{cls.support}</td>
                    </tr>
                  ))}
                  <tr className="border-t border-slate-700 bg-[#090E1A] font-semibold">
                    <td className="py-3 pr-3 pl-2 text-left text-sky-300">Macro Average</td>
                    <td className="px-2.5 py-3 text-slate-200">0.9272</td>
                    <td className="px-2.5 py-3 text-slate-200">0.9246</td>
                    <td className="px-2.5 py-3 text-emerald-400">0.9253</td>
                    <td className="pl-2.5 pr-2 py-3 text-slate-300">758</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>
        </div>

        {/* Row 2: 5 Actual Misclassified Test Cases */}
        <div className="mt-6 rounded-xl border border-slate-800 bg-[#111827] p-6">
          <div className="flex flex-col gap-1 sm:flex-row sm:items-baseline sm:justify-between">
            <h3 className="text-base font-semibold text-slate-100">
              실제 Test 오분류 5건 기여도 분석 (Test ID: 3, 5, 13, 19, 25)
            </h3>
            <span className="font-mono text-xs text-slate-400">
              Δ = (b_ŷ − b_y) + Σ x_t (w_ŷ,t − w_y,t)
            </span>
          </div>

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
        </div>

        {/* Row 3: Bonus Benchmarks (Inverted Index Speedup & TF Variants + BM25) */}
        <div className="mt-6 grid grid-cols-1 gap-6 lg:grid-cols-12">
          {/* Inverted Index Speedup */}
          <div className="rounded-xl border border-slate-800 bg-[#111827] p-6 lg:col-span-7">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <h3 className="text-base font-semibold text-slate-100">
                역색인(Inverted Index) 검색 지연 단축 실측
              </h3>
              <span className="font-mono text-xs text-emerald-400 tabular-nums">
                최대 점수 오차 0.0 · Top-5 일치 100%
              </span>
            </div>
            <p className="mt-1 text-xs text-slate-400">
              인덱스 구축 0.4633s · BLAS 2스레드 3회 실행 중앙값 (우주 쿼리 기준 24.0746ms → 0.3283ms)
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
          </div>

          {/* TF Variations & BM25 Summary */}
          <div className="flex flex-col justify-between gap-6 rounded-xl border border-slate-800 bg-[#111827] p-6 lg:col-span-5">
            <div>
              <h3 className="text-base font-semibold text-slate-100">
                TF 변형 (Raw · Log · Double) 비교
              </h3>
              <p className="mt-1 text-xs text-slate-400">
                동일 분할(Train 3,029 / Test 758) 분류 성능 및 우주 쿼리 Top-5 겹침
              </p>

              <div className="mt-4 overflow-x-auto">
                <table className="w-full border-collapse text-right font-mono text-xs tabular-nums">
                  <thead>
                    <tr className="border-b border-slate-800 text-slate-400">
                      <th className="py-2 pr-2 text-left font-medium">방식</th>
                      <th className="px-2 py-2 font-medium">Accuracy</th>
                      <th className="px-2 py-2 font-medium">Macro-F1</th>
                      <th className="pl-2 py-2 font-medium">Top-5 겹침</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70">
                    {TF_VARIANTS_DATA.map((v) => (
                      <tr key={v.name}>
                        <td className="py-2.5 pr-2 text-left font-sans text-slate-200">
                          <div className="font-medium">{v.name}</div>
                          <div className="font-mono text-[10px] text-slate-500">{v.formula}</div>
                        </td>
                        <td className="px-2 py-2.5 text-slate-200">{v.accuracy.toFixed(2)}%</td>
                        <td className="px-2 py-2.5 text-emerald-300">{v.macroF1.toFixed(4)}</td>
                        <td className="pl-2 py-2.5 text-sky-300">{v.spaceOverlap.toFixed(1)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="border-t border-slate-800 pt-5">
              <div className="flex items-baseline justify-between">
                <h4 className="text-sm font-semibold text-slate-100">BM25 Okapi 수식 검증</h4>
                <span className="font-mono text-xs font-semibold text-emerald-400 tabular-nums">
                  오차 2.2204e-16
                </span>
              </div>
              <p className="mt-1.5 text-xs leading-relaxed text-slate-400">
                파라미터 <code className="font-mono text-slate-200">k1=1.5, b=0.75</code>로 Toy
                코퍼스 3건(<code className="font-mono">["cat","sat","sat"]</code>,{' '}
                <code className="font-mono">["cat","dog"]</code>,{' '}
                <code className="font-mono">["dog"]</code>)을 독립 수식과 대조해 기대 점수{' '}
                <code className="font-mono text-sky-300">[1.5909, 0.4700, 0.0000]</code>과 정밀
                일치(기준 <code className="font-mono">1e-6</code> 통과)를 확인했습니다.
              </p>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
