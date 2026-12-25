import { useState } from 'react';
import { ArrowRight, Code2 } from 'lucide-react';
import { QNA_INSIGHTS } from '../data/projectData';
import type { CodeReviewTarget, NavigatePageFn } from '../data/navigationData';
import { InsightInfographic } from './InsightInfographics';

const ARCHITECTURE_STAGES: {
  step: string;
  title: string;
  module: string;
  summary: string;
  detail: string;
  codeTarget: CodeReviewTarget;
  codeLabel: string;
}[] = [
  {
    step: '01',
    title: '데이터 정제 & 층화 분할',
    module: 'src/dataset.py',
    summary: '4개 범주 원문에서 빈 본문을 걸러내고 8:2 층화 분할로 학습·평가 데이터 누수를 차단합니다.',
    detail: '3,894건 → 3,787건 · Train 3,029 / Test 758',
    codeTarget: 'm1',
    codeLabel: 'M1 코드 보기',
  },
  {
    step: '02',
    title: '토큰화 & 불용어 제거',
    module: 'src/preprocess.py',
    summary: '소문자화 후 2글자 이상 영문 토큰만 추출하고 고정 불용어 123개를 제외해 노이즈를 줄입니다.',
    detail: '(?u)\\b\\w\\w+\\b · a4-1-en-v1 (123개)',
    codeTarget: 'm1',
    codeLabel: 'M1 전처리 코드',
  },
  {
    step: '03',
    title: 'Smooth TF-IDF 벡터화',
    module: 'src/tfidf.py',
    summary: 'Train 전용 어휘 사전과 Smooth IDF를 학습하고 행별 L2 정규화로 문서 길이 편향을 제거합니다.',
    detail: '어휘 33,297 · L2 정규화 · 오차 2.33e-15',
    codeTarget: 'm2',
    codeLabel: 'M2 TF-IDF 코드',
  },
  {
    step: '04',
    title: '코사인 검색 & 문서 분류',
    module: 'search_engine · classifier',
    summary: '단위 벡터 내적(D̂ @ q̂)으로 Top-K 유사 문서를 찾고 로지스틱 회귀로 4개 범주를 분류합니다.',
    detail: '내적 D̂ @ q̂ · Test Accuracy 92.48%',
    codeTarget: 'm3',
    codeLabel: 'M3 검색 코드',
  },
  {
    step: '05',
    title: '역색인 가속 & BM25 확장',
    module: 'src/bonus/',
    summary: '포스팅 리스트 역색인으로 0 곱셈을 건너뛰어 속도를 높이고 TF 변형·BM25 포화 공식을 검증합니다.',
    detail: 'BM25 · 역색인 0.33ms (73.3× 단축)',
    codeTarget: 'bonus',
    codeLabel: 'Bonus 코드 보기',
  },
];

interface InsightsSectionProps {
  onNavigate?: NavigatePageFn;
}

export function InsightsSection({ onNavigate }: InsightsSectionProps) {
  const [activeId, setActiveId] = useState<string>(QNA_INSIGHTS[0].id);
  const current = QNA_INSIGHTS.find((item) => item.id === activeId) ?? QNA_INSIGHTS[0];

  return (
    <section id="architecture" className="pt-6 pb-12 lg:pt-8 lg:pb-14">
      <div className="mx-auto max-w-[1280px] px-6">
        <div className="flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between">
          <div className="max-w-3xl">
            <p className="font-mono text-xs font-medium text-sky-400">
              02 / 08 · 개념 이해 · 시스템 아키텍처 &amp; 기술 Q&amp;A 요약
            </p>
            <h1 className="mt-1.5 text-2xl font-bold tracking-tight text-slate-50 sm:text-3xl break-keep">
              모듈 분리 설계와 Q1–Q5 핵심 검증 근거
            </h1>
            <p className="mt-2 text-sm leading-relaxed text-slate-400 break-keep sm:text-[15px]">
              전처리·벡터화·검색·분류를 독립 모듈로 분리해 Train 어휘와 IDF를 일관되게 재사용하며,
              BoW 표현의 가능성과 문맥·부정어 손실 한계를 실측 데이터로 분석했습니다.
            </p>
          </div>

          {onNavigate && (
            <div className="flex flex-wrap items-center gap-2 shrink-0">
              <button
                type="button"
                onClick={() => onNavigate('math')}
                className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-lg border border-slate-700 bg-[#111827] px-3.5 py-2 text-xs font-medium text-slate-200 hover:border-sky-500/60 hover:text-sky-200 transition-colors cursor-pointer"
              >
                <span>03. 수학 원리 보기</span>
                <ArrowRight className="h-3.5 w-3.5 text-sky-400" aria-hidden="true" />
              </button>
              <button
                type="button"
                onClick={() => onNavigate('simulator')}
                className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-lg border border-slate-700 bg-[#111827] px-3.5 py-2 text-xs font-medium text-slate-200 hover:border-sky-500/60 hover:text-sky-200 transition-colors cursor-pointer"
              >
                <span>04. 시뮬레이터에서 체험</span>
                <ArrowRight className="h-3.5 w-3.5 text-sky-400" aria-hidden="true" />
              </button>
              <button
                type="button"
                onClick={() => onNavigate('code-review', 'm2')}
                className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-lg border border-slate-700 bg-[#111827] px-3.5 py-2 text-xs font-medium text-slate-200 hover:border-emerald-500/60 hover:text-emerald-200 transition-colors cursor-pointer"
              >
                <Code2 className="h-3.5 w-3.5 text-emerald-400" aria-hidden="true" />
                <span>06. NumPy 구현 리뷰</span>
              </button>
            </div>
          )}
        </div>

        {/* 5-Stage Pipeline Architecture Flow */}
        <div className="mt-6 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-5">
          {ARCHITECTURE_STAGES.map((stage, idx) => (
            <div
              key={stage.step}
              className="relative flex flex-col justify-between rounded-xl border border-slate-800 bg-[#111827] p-4"
            >
              <div>
                <div className="flex items-center justify-between text-xs">
                  <span className="font-mono font-semibold text-sky-400">{stage.step}</span>
                  {idx < ARCHITECTURE_STAGES.length - 1 && (
                    <span aria-hidden="true" className="hidden lg:inline font-mono text-slate-600">
                      →
                    </span>
                  )}
                </div>
                <h2 className="mt-2 text-sm font-semibold text-slate-100 break-keep">
                  {stage.title}
                </h2>
                <p className="mt-1 font-mono text-[11px] text-sky-300/80">{stage.module}</p>
                <p className="mt-2 text-xs leading-relaxed text-slate-400 break-keep">
                  {stage.summary}
                </p>
              </div>
              <div className="mt-3 space-y-2 border-t border-slate-800/80 pt-2.5">
                <p className="font-mono text-[11px] text-slate-300 tabular-nums">{stage.detail}</p>
                {onNavigate && (
                  <button
                    type="button"
                    onClick={() => onNavigate('code-review', stage.codeTarget)}
                    className="inline-flex items-center gap-1 font-mono text-[11px] font-medium text-emerald-300 hover:text-emerald-200 transition-colors cursor-pointer"
                  >
                    <span>{stage.codeLabel}</span>
                    <ArrowRight className="h-3 w-3" aria-hidden="true" />
                  </button>
                )}
              </div>
            </div>
          ))}
        </div>

        {/* Interactive Q1-Q5 + Bonus Explorer */}
        <div className="mt-7 rounded-xl border border-slate-800 bg-[#111827]">
          {/* Selector Tabs */}
          <div
            role="tablist"
            aria-label="기술 Q&A 주제 선택"
            className="flex flex-wrap gap-1 border-b border-slate-800 p-2"
          >
            {QNA_INSIGHTS.map((item) => {
              const selected = item.id === current.id;
              return (
                <button
                  key={item.id}
                  role="tab"
                  type="button"
                  aria-selected={selected}
                  onClick={() => setActiveId(item.id)}
                  className={`whitespace-nowrap shrink-0 rounded-lg px-3.5 py-2 text-xs font-medium transition-colors cursor-pointer ${
                    selected
                      ? 'bg-sky-500/15 text-sky-300 ring-1 ring-inset ring-sky-500/40'
                      : 'text-slate-400 hover:bg-slate-800/70 hover:text-slate-200'
                  }`}
                >
                  <span className="font-mono font-semibold mr-1.5">{item.code}</span>
                  <span>{item.shortTitle}</span>
                </button>
              );
            })}
          </div>

          {/* Detail Panel */}
          <div role="tabpanel" className="space-y-6 p-6 lg:p-7">
            <div className="grid grid-cols-1 gap-8 lg:grid-cols-12">
              <div className="lg:col-span-7">
                <div className="flex flex-wrap items-center gap-2 text-xs text-slate-400">
                  <span className="font-mono font-semibold text-sky-400">{current.code}</span>
                  <span aria-hidden="true">·</span>
                  <span className="font-mono">{current.modulePath}</span>
                </div>

                <h3 className="mt-2 text-xl font-semibold text-slate-50 break-keep">
                  {current.title}
                </h3>

                <ul className="mt-5 space-y-3 text-sm leading-relaxed text-slate-300 break-keep">
                  {current.summaryPoints.map((point, index) => (
                    <li key={index} className="flex items-start gap-3">
                      <span className="mt-1 font-mono text-xs text-sky-400 shrink-0">
                        0{index + 1}.
                      </span>
                      <span>{point}</span>
                    </li>
                  ))}
                </ul>

                {current.caveat && (
                  <div className="mt-5 rounded-lg border border-amber-500/30 bg-amber-500/10 px-4 py-3 text-xs leading-relaxed text-amber-200 break-keep">
                    <span className="font-semibold text-amber-300">설계 한계 및 유의점: </span>
                    {current.caveat}
                  </div>
                )}
              </div>

              <div className="flex flex-col justify-between gap-4 border-t border-slate-800 pt-6 lg:col-span-5 lg:border-t-0 lg:border-l lg:pt-0 lg:pl-8">
                {current.formula && (
                  <div>
                    <div className="text-xs font-medium text-slate-400">핵심 수식 및 규칙</div>
                    <div className="mt-2 overflow-x-auto rounded-lg border border-slate-800 bg-[#090E1A] px-4 py-3 font-mono text-xs text-sky-300">
                      {current.formula}
                    </div>
                    {current.formulaNote && (
                      <p className="mt-2 text-xs leading-relaxed text-slate-400 break-keep">
                        {current.formulaNote}
                      </p>
                    )}
                  </div>
                )}

                <div className="border-t border-slate-800/80 pt-4">
                  <div className="text-xs font-medium text-emerald-400">실측 검증 결과</div>
                  <p className="mt-1.5 font-mono text-xs leading-relaxed text-slate-200 tabular-nums break-keep">
                    {current.measuredFact}
                  </p>
                </div>

                <div className="border-t border-slate-800/80 pt-4">
                  <div className="text-xs font-medium text-slate-400">핵심 요약</div>
                  <p className="mt-1.5 text-sm leading-relaxed text-slate-200 break-keep">
                    {current.keyTakeaway}
                  </p>
                </div>
              </div>
            </div>

            {/* Tailored Inline SVG Infographic for Active Tab */}
            <InsightInfographic id={current.id} />
          </div>
        </div>
      </div>
    </section>
  );
}
