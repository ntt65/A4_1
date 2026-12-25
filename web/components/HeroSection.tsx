import { ArrowRight, ArrowUpRight } from 'lucide-react';
import { GITHUB_REPO_URL, HERO_METRICS, PPT_PDF_URL, QNA_DOC_URL } from '../data/projectData';
import type { NavigatePageFn, PageId, PageSubTarget } from '../data/navigationData';

interface HeroSectionProps {
  onNavigate?: NavigatePageFn;
}

interface TargetLinkMeta {
  page: PageId;
  subTarget?: PageSubTarget;
  linkLabel: string;
}

const HERO_METRIC_TARGETS: Record<string, TargetLinkMeta> = {
  '92.48%': {
    page: 'benchmarks',
    subTarget: 'classifier',
    linkLabel: '07 실측 지표 · 분류 성능',
  },
  '2.33e-15': {
    page: 'code-review',
    subTarget: 'm2',
    linkLabel: '06 코드 리뷰 · M2 검증',
  },
  '0.33 ms': {
    page: 'benchmarks',
    subTarget: 'inverted',
    linkLabel: '07 실측 지표 · 역색인 가속',
  },
  '2.22e-16': {
    page: 'benchmarks',
    subTarget: 'tf-bm25',
    linkLabel: '07 실측 지표 · BM25 검증',
  },
};

const PROJECT_PILLARS: {
  num: string;
  kicker: string;
  title: string;
  body: string;
  meta: string;
  page: PageId;
  subTarget?: PageSubTarget;
  linkLabel: string;
}[] = [
  {
    num: '01',
    kicker: '구현 목표 · 수치 동치성',
    title: 'NumPy 직접 구현 목표',
    body: '외부 벡터라이저에 의존하지 않고 TF × 고정 IDF → L2 정규화 → D̂ @ q̂ 전체 파이프라인을 NumPy(float64)로 직접 구현하고, scikit-learn 대비 최대 절대 오차 1e-6 이하 기준을 실측 2.33e-15로 검증했습니다.',
    meta: 'TF × 고정 IDF · Zero-safe L2 · 최대 오차 2.33e-15',
    page: 'math',
    linkLabel: '03 수학 원리 · TF-IDF → 코사인 내적 설명 보기',
  },
  {
    num: '02',
    kicker: '데이터 정제 · 누수 차단',
    title: '데이터셋 및 누수 방지',
    body: '20 Newsgroups 4범주에서 빈 본문 107건을 제거한 3,787건을 Train 3,029건 / Test 758건(8:2 층화 분할, SEED=42)으로 분리하고, Train에서만 어휘 33,297개와 IDF를 고정 학습해 평가 누수(Data Leakage)를 차단했습니다.',
    meta: '정제 3,787건 · Train 3,029 / Test 758 · |V| = 33,297',
    page: 'architecture',
    linkLabel: '02 아키텍처 · 데이터 정제 및 Q1–Q5 근거 보기',
  },
  {
    num: '03',
    kicker: '오차 분석 · 확장 방향',
    title: 'BoW 한계와 확장 맥락',
    body: '테스트 오분류 5건의 단어별 가중치 기여도를 분해해 범주 간 어휘 중첩과 어순·부정어 손실이라는 BoW(Bag-of-Words)의 구조적 한계를 실측으로 확인하고, 이를 보완하는 밀집 임베딩(Dense Bi-encoder) 확장 흐름으로 연결했습니다.',
    meta: '오분류 5건 마진 분해 · 어순/부정어 손실 · Dense 확장',
    page: 'engineering',
    subTarget: 'roadmap',
    linkLabel: '08 심화 설계 · BoW 한계 및 Dense 임베딩 로드맵 보기',
  },
];

const MISSION_SCOPE_ROWS: {
  stage: string;
  name: string;
  modules: string;
  scope: string;
  result: string;
  page: PageId;
  subTarget: PageSubTarget;
}[] = [
  {
    stage: 'M1',
    name: '전처리 · 분할',
    modules: 'TextPreprocessor · a4-1-en-v1',
    scope: '영문 소문자 정규화, 정규식 토큰화, 고정 불용어(151개) 제거, 빈 본문 107건 필터링 후 8:2 층화 분할',
    result: '정제 3,787건 (Train 3,029 / Test 758)',
    page: 'code-review',
    subTarget: 'm1',
  },
  {
    stage: 'M2',
    name: 'TF-IDF 벡터화',
    modules: 'CustomTfidfVectorizer',
    scope: 'Train 전용 fit() 어휘·Smooth IDF 고정, count_matrix() Raw TF 생성, transform() TF×IDF 및 Zero-safe L2 정규화',
    result: '|V| = 33,297 · sklearn 오차 2.33e-15',
    page: 'code-review',
    subTarget: 'm2',
  },
  {
    stage: 'M3',
    name: '코사인 검색',
    modules: 'DocumentSearchEngine',
    scope: '단위 벡터 행렬-벡터 곱(scores = D̂ @ q̂) 단일 연산으로 전체 문서 유사도 산출, Top-K 정렬 및 OOV 안전 처리',
    result: 'sklearn cosine 최대 오차 2.22e-16',
    page: 'code-review',
    subTarget: 'm3',
  },
  {
    stage: 'M4',
    name: '분류 · 오차 분석',
    modules: 'CSR · LogisticRegression',
    scope: '희소 행렬(CSR) 변환 기반 4범주 선형 분류기 학습, 혼동 행렬 평가 및 실제 오분류 5건의 단어 기여도·마진 분해',
    result: 'Test Accuracy 92.48% (701 / 758)',
    page: 'code-review',
    subTarget: 'm4',
  },
  {
    stage: 'Bonus',
    name: '역색인 · TF 변형 · BM25',
    modules: 'InvertedIndex · BM25 Okapi',
    scope: '포스팅 리스트 역색인으로 후보 문서 축소 가속 및 Raw·Log·Double TF, BM25(k1=1.5, b=0.75) 랭킹 성능 비교',
    result: '평균 0.33 ms (73×~193× 가속)',
    page: 'code-review',
    subTarget: 'bonus',
  },
];

export function HeroSection({ onNavigate }: HeroSectionProps) {
  return (
    <section id="overview" className="pt-8 pb-12 lg:pt-10 lg:pb-14">
      <div className="mx-auto max-w-[1280px] px-6">
        {/* Single-Column Full-Width Editorial Hero */}
        <div className="max-w-4xl">
          <p className="font-mono text-xs font-medium text-slate-400 tabular-nums">
            <span className="text-sky-400">01 / 08 · 개요</span>
            <span aria-hidden="true" className="mx-2 text-slate-600">·</span>
            <span>Python 3.14.7</span>
            <span aria-hidden="true" className="mx-2 text-slate-600">·</span>
            <span>NumPy 2.5.4</span>
            <span aria-hidden="true" className="mx-2 text-slate-600">·</span>
            <span>scikit-learn 1.9.1</span>
            <span aria-hidden="true" className="mx-2 text-slate-600">·</span>
            <span className="text-slate-300">20 Newsgroups 4범주 (3,787건)</span>
          </p>

          <h1 className="mt-3 text-3xl font-bold tracking-tight text-slate-50 sm:text-4xl lg:text-[2.75rem] lg:leading-[1.16] break-keep">
            A4-1 문서 검색 및 분류 시스템
          </h1>

          <p className="mt-3 text-lg font-medium text-sky-300/95 break-keep sm:text-xl">
            원하는 내용이 들어있는 문서를 똑똑하게 찾아주는 검색기 만들기
          </p>

          <p className="mt-3.5 text-[15px] leading-relaxed text-slate-300 break-keep sm:text-base">
            텍스트 토큰화, 고정 불용어 제거(<code className="font-mono text-slate-200">a4-1-en-v1</code>),
            Smooth TF-IDF 벡터화, L2 정규화 기반 코사인 유사도 검색, 그리고 LogisticRegression 문서 분류와
            보너스 BM25·역색인까지 NumPy로 직접 구현하고 Scikit-learn 실측 결과와 수치 동치성을 검증한 프로젝트입니다.
          </p>

          {/* External Reference Links Only */}
          <div className="mt-6 flex flex-wrap items-center gap-3">
            <a
              href={QNA_DOC_URL}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-lg border border-slate-700 bg-[#111827] px-4 py-2 text-xs font-medium text-slate-200 hover:border-sky-500/60 hover:text-sky-200 transition-colors"
            >
              <span>기술 Q&amp;A</span>
              <ArrowUpRight className="h-3.5 w-3.5 text-sky-400" aria-hidden="true" />
            </a>

            <a
              href={PPT_PDF_URL}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-lg border border-slate-700 bg-[#111827] px-4 py-2 text-xs font-medium text-slate-200 hover:border-sky-500/60 hover:text-sky-200 transition-colors"
            >
              <span>설계 리뷰 PDF (17p)</span>
              <ArrowUpRight className="h-3.5 w-3.5 text-sky-400" aria-hidden="true" />
            </a>

            <a
              href={GITHUB_REPO_URL}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-lg border border-slate-700 bg-[#111827] px-4 py-2 text-xs font-medium text-slate-200 hover:border-emerald-500/60 hover:text-emerald-200 transition-colors"
            >
              <span>ntt65/A4_1</span>
              <ArrowUpRight className="h-3.5 w-3.5 text-emerald-400" aria-hidden="true" />
            </a>
          </div>
        </div>

        {/* Full-Width 4-Column Clickable Empirical KPI Proof Strip */}
        <div className="mt-8 grid grid-cols-1 gap-px overflow-hidden rounded-xl border border-slate-800 bg-slate-800 sm:grid-cols-2 lg:grid-cols-4">
          {HERO_METRICS.map((metric) => {
            const target = HERO_METRIC_TARGETS[metric.value];
            return (
              <button
                key={metric.label}
                type="button"
                onClick={() => target && onNavigate?.(target.page, target.subTarget)}
                className="group flex flex-col justify-between bg-[#111827] px-5 py-4 text-left transition-colors hover:bg-[#141D31] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-sky-400 cursor-pointer"
              >
                <div>
                  <div
                    className={`font-mono text-2xl font-semibold tracking-tight tabular-nums ${
                      metric.accent === 'emerald' ? 'text-emerald-400' : 'text-sky-400'
                    }`}
                  >
                    {metric.value}
                  </div>
                  <div className="mt-1 text-sm font-medium text-slate-100 break-keep group-hover:text-white transition-colors">
                    {metric.label}
                  </div>
                  <div className="mt-0.5 text-xs text-slate-400 tabular-nums break-keep">{metric.detail}</div>
                </div>
                {target && (
                  <div className="mt-3 flex items-center justify-between border-t border-slate-800/80 pt-2.5 font-mono text-[11px] text-slate-400 group-hover:text-sky-300 transition-colors">
                    <span>{target.linkLabel}</span>
                    <ArrowRight
                      className="h-3.5 w-3.5 shrink-0 transition-transform group-hover:translate-x-0.5"
                      aria-hidden="true"
                    />
                  </div>
                )}
              </button>
            );
          })}
        </div>

        {/* Project Goals & Dataset Rules (Full-Width Clickable Vertical Cards) */}
        <div className="mt-10">
          <div className="flex flex-col gap-1 sm:flex-row sm:items-end sm:justify-between">
            <div>
              <h2 className="text-lg font-bold tracking-tight text-slate-100 sm:text-xl">
                프로젝트 학습 목적 및 데이터셋 규칙
              </h2>
              <p className="mt-1 text-xs leading-relaxed text-slate-400 break-keep sm:text-sm">
                직접 구현 기준, 평가 누수 차단 원칙, 그리고 실측 오차에서 도출한 차세대 확장 맥락입니다. 카드를 클릭하면 상세 설명으로 이동합니다.
              </p>
            </div>
            <span className="font-mono text-xs text-slate-400 tabular-nums">
              SEED = 42 · float64 · Train 어휘 고정
            </span>
          </div>

          <div className="mt-4 flex flex-col gap-4">
            {PROJECT_PILLARS.map((pillar) => (
              <button
                key={pillar.num}
                type="button"
                onClick={() => onNavigate?.(pillar.page, pillar.subTarget)}
                className="group w-full rounded-xl border border-slate-800 bg-[#111827] p-6 text-left transition-colors hover:border-sky-500/60 hover:bg-[#141D31]/90 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-400 cursor-pointer"
              >
                <div className="flex flex-wrap items-baseline justify-between gap-2">
                  <div className="flex flex-wrap items-baseline gap-2.5">
                    <span className="font-mono text-xs font-semibold text-sky-400 tabular-nums">
                      {pillar.num}
                    </span>
                    <h3 className="text-base font-bold text-slate-100 break-keep transition-colors group-hover:text-sky-200 sm:text-lg">
                      {pillar.title}
                    </h3>
                    <span className="font-mono text-xs text-slate-400">· {pillar.kicker}</span>
                  </div>
                  <span className="font-mono text-xs text-emerald-300/90 tabular-nums">
                    {pillar.meta}
                  </span>
                </div>

                <p className="mt-3 text-sm leading-relaxed text-slate-300 break-keep sm:text-[15px]">
                  {pillar.body}
                </p>

                <div className="mt-4 flex items-center justify-end gap-1.5 border-t border-slate-800/80 pt-3 font-mono text-xs text-slate-400 transition-colors group-hover:text-sky-300">
                  <span>{pillar.linkLabel}</span>
                  <ArrowRight
                    className="h-3.5 w-3.5 shrink-0 transition-transform group-hover:translate-x-0.5"
                    aria-hidden="true"
                  />
                </div>
              </button>
            ))}
          </div>
        </div>

        {/* Mission Implementation Scope Summary Table (Clickable Rows → Code Review M1~Bonus) */}
        <div className="mt-10">
          <div className="flex flex-col gap-1 sm:flex-row sm:items-end sm:justify-between">
            <div>
              <h2 className="text-lg font-bold tracking-tight text-slate-100 sm:text-xl">
                미션 구현 범위 요약
              </h2>
              <p className="mt-1 text-xs leading-relaxed text-slate-400 break-keep sm:text-sm">
                노트북(<code className="font-mono text-slate-300">A4_1_mission.ipynb</code>)에 구현된 M1~M4 필수 과제와 보너스 확장 모듈의 전체 범위와 검증 결과입니다. 각 행을 클릭하면 해당 코드 리뷰로 이동합니다.
              </p>
            </div>
            <span className="font-mono text-xs text-slate-400 tabular-nums">
              5개 모듈 · 전 단계 실측 검증 완료
            </span>
          </div>

          <div className="mt-4 overflow-x-auto rounded-xl border border-slate-800 bg-[#111827]">
            <table className="w-full min-w-[780px] border-collapse text-left text-sm">
              <thead>
                <tr className="border-b border-slate-800 bg-[#0D1424] font-mono text-xs text-slate-400">
                  <th scope="col" className="px-4 py-3 font-semibold whitespace-nowrap">단계</th>
                  <th scope="col" className="px-4 py-3 font-semibold whitespace-nowrap">구현 영역</th>
                  <th scope="col" className="px-4 py-3 font-semibold whitespace-nowrap">핵심 모듈</th>
                  <th scope="col" className="px-4 py-3 font-semibold">주요 연산 및 설계 규칙</th>
                  <th scope="col" className="px-4 py-3 font-semibold whitespace-nowrap">실측 검증 결과</th>
                  <th scope="col" className="px-4 py-3 font-semibold whitespace-nowrap text-right">이동</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/80">
                {MISSION_SCOPE_ROWS.map((row) => (
                  <tr
                    key={row.stage}
                    tabIndex={0}
                    role="link"
                    onClick={() => onNavigate?.(row.page, row.subTarget)}
                    onKeyDown={(event) => {
                      if (event.key === 'Enter' || event.key === ' ') {
                        event.preventDefault();
                        onNavigate?.(row.page, row.subTarget);
                      }
                    }}
                    className="group cursor-pointer transition-colors hover:bg-[#141D31] focus-visible:outline-none focus-visible:bg-[#141D31]"
                  >
                    <td className="px-4 py-3.5 font-mono text-xs font-semibold text-sky-400 whitespace-nowrap align-top">
                      {row.stage}
                    </td>
                    <td className="px-4 py-3.5 font-semibold text-slate-100 whitespace-nowrap align-top group-hover:text-sky-200 transition-colors">
                      {row.name}
                    </td>
                    <td className="px-4 py-3.5 font-mono text-xs text-slate-300 whitespace-nowrap align-top">
                      {row.modules}
                    </td>
                    <td className="px-4 py-3.5 text-xs leading-relaxed text-slate-300 break-keep align-top sm:text-[13px]">
                      {row.scope}
                    </td>
                    <td className="px-4 py-3.5 font-mono text-xs text-emerald-300 whitespace-nowrap tabular-nums align-top">
                      {row.result}
                    </td>
                    <td className="px-4 py-3.5 font-mono text-xs text-slate-400 whitespace-nowrap text-right align-top group-hover:text-sky-300 transition-colors">
                      <span className="inline-flex items-center gap-1">
                        <span>코드</span>
                        <ArrowRight
                          className="h-3.5 w-3.5 shrink-0 transition-transform group-hover:translate-x-0.5"
                          aria-hidden="true"
                        />
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </section>
  );
}
