import React, { useEffect, useState } from 'react';
import {
  ArrowRight,
  Code2,
  FileText,
  ExternalLink,
  ChevronDown,
  ChevronUp,
  Layers,
  TrendingUp,
  Compass,
  GitBranch,
  Cpu,
  HardDrive,
  ShieldCheck,
  RefreshCw,
} from 'lucide-react';
import { PPT_PDF_URL } from '../data/projectData';
import type { DeepLinkIntent, NavigatePageFn, PageId, PageSubTarget } from '../data/navigationData';

type DeepDiveTab = 'csr' | 'scaling' | 'geometry' | 'roadmap';

interface EngineeringDeepDiveSectionProps {
  onNavigate?: NavigatePageFn;
  deepLinkIntent?: DeepLinkIntent | null;
}

const TAB_DEEP_LINKS: Record<
  DeepDiveTab,
  { note: string; links: { label: string; page: PageId; subTarget?: PageSubTarget; isCode?: boolean }[] }
> = {
  csr: {
    note: 'CSR 희소 변환이 실제 분류기 학습과 테스트 성능에 어떻게 적용되는지 코드와 실측에서 확인하세요.',
    links: [
      { label: '06 M4 분류기 코드 (CSR)', page: 'code-review', subTarget: 'm4', isCode: true },
      { label: '07 분류 성능 실측', page: 'benchmarks', subTarget: 'classifier' },
    ],
  },
  scaling: {
    note: 'Raw·Log·Double TF와 BM25 Okapi의 실제 NumPy 구현 코드 및 4범주 비교 실측으로 이동할 수 있습니다.',
    links: [
      { label: '06 Bonus TF·BM25 코드', page: 'code-review', subTarget: 'bonus', isCode: true },
      { label: '07 TF·BM25 실측 비교', page: 'benchmarks', subTarget: 'tf-bm25' },
    ],
  },
  geometry: {
    note: '고차원 코사인 내적과 Top-K 정렬이 구현된 M3 검색 모듈과 실시간 노드 그래프를 함께 탐색하세요.',
    links: [
      { label: '06 M3 검색·Top-K 코드', page: 'code-review', subTarget: 'm3', isCode: true },
      { label: '05 검색 노드 그래프', page: 'node-graph', subTarget: 'search' },
    ],
  },
  roadmap: {
    note: 'BoW 어휘 중첩 한계가 실제 오분류 5건에 미친 영향과 전체 5단계 파이프라인을 다시 비교해보세요.',
    links: [
      { label: '07 오분류 5건 실측', page: 'benchmarks', subTarget: 'misclassified' },
      { label: '02 아키텍처 5단계', page: 'architecture' },
    ],
  },
};

const CSR_MATRIX: number[][] = [
  [0, 0, 0.85, 0],
  [0.42, 0, 0, 0],
  [0, 0, 0, 0.91],
  [0, 0.67, 0, 0],
];

const CSR_DATA = [0.85, 0.42, 0.91, 0.67];
const CSR_INDICES = [2, 0, 3, 1];
const CSR_INDPTR = [0, 1, 2, 3, 4];

const PARTITION_RAW = [42, 15, 89, 33, 7, 64, 22, 91, 5, 78, 30, 12, 98, 55, 2];
const PARTITION_TOP_K = [89, 91, 78, 98, 64, 55];
const PARTITION_REST = [42, 15, 33, 7, 22, 5, 30, 12, 2];

const TAB_ITEMS: { id: DeepDiveTab; label: string; shortLabel: string; icon: React.ReactNode }[] = [
  {
    id: 'csr',
    label: '메모리 병목 & CSR 희소 압축',
    shortLabel: 'CSR 압축',
    icon: <Layers className="w-4 h-4" />,
  },
  {
    id: 'scaling',
    label: 'TF 스케일링 & BM25 포화 곡선',
    shortLabel: 'TF & BM25',
    icon: <TrendingUp className="w-4 h-4" />,
  },
  {
    id: 'geometry',
    label: '고차원 직교성 & O(N) Top-K',
    shortLabel: '직교성 & Top-K',
    icon: <Compass className="w-4 h-4" />,
  },
  {
    id: 'roadmap',
    label: 'BoW 한계 & Dense 임베딩 로드맵',
    shortLabel: 'BoW → Dense',
    icon: <GitBranch className="w-4 h-4" />,
  },
];

export const EngineeringDeepDiveSection: React.FC<EngineeringDeepDiveSectionProps> = ({
  onNavigate,
  deepLinkIntent,
}) => {
  const [activeTab, setActiveTab] = useState<DeepDiveTab>('csr');
  const [showPdfPreview, setShowPdfPreview] = useState(false);

  // Interactive states for diagrams
  const [selectedCsrRow, setSelectedCsrRow] = useState<number>(0);
  const [bm25K1, setBm25K1] = useState<number>(1.5);
  const [docLenRatio, setDocLenRatio] = useState<number>(1.0);
  const [inspectTf, setInspectTf] = useState<number>(5);
  const [partitioned, setPartitioned] = useState<boolean>(true);

  useEffect(() => {
    if (!deepLinkIntent || deepLinkIntent.page !== 'engineering') return;
    const target = deepLinkIntent.subTarget;
    if (
      target === 'csr' ||
      target === 'scaling' ||
      target === 'geometry' ||
      target === 'roadmap'
    ) {
      setActiveTab(target);
    }
  }, [deepLinkIntent]);

  const tabMeta = TAB_DEEP_LINKS[activeTab];

  return (
    <section id="engineering" className="pt-6 pb-12 lg:pt-8 lg:pb-14">
      <div className="mx-auto max-w-[1280px] px-6">
        {/* Section Header */}
        <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-6 mb-7">
          <div className="max-w-3xl">
            <p className="font-mono text-xs font-medium text-sky-400 mb-2">
              08 / 08 · 확장 로드맵 · Design Review &amp; Engineering Deep Dive
            </p>
            <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-50 break-keep">
              대규모 코퍼스 설계 심화 &amp; 차세대 아키텍처 로드맵
            </h1>
            <p className="mt-2.5 text-sm sm:text-[15px] text-slate-400 leading-relaxed break-keep">
              17장 기술 설계 리뷰 발표 자료에서 도출한 핵심 병목 분석(Dense OOM·CSR 3배열 압축),
              TF/BM25 포화 수학, 고차원 직교성, <span className="font-mono text-slate-200">np.partition</span> 선형 Top-K
              및 Dense Bi-encoder 진화 로드맵을 인터랙티브 도식으로 정리했습니다.
            </p>
            <div className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-1 text-xs font-mono text-slate-400 tabular-nums">
              <span>원본 3,894건 → 정제 3,787건 (빈 문서 107건 제거)</span>
              <span className="text-slate-600">·</span>
              <span>Train 3,029 (80%) / Test 758 (20%, SEED=42)</span>
              <span className="text-slate-600">·</span>
              <span>|V| = 33,297</span>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-3 shrink-0">
            <button
              type="button"
              onClick={() => setShowPdfPreview((prev) => !prev)}
              className="inline-flex items-center gap-2 px-4 py-2.5 rounded-lg border border-slate-700 bg-slate-900/70 hover:bg-slate-800/80 text-slate-200 text-xs sm:text-sm font-medium transition-colors cursor-pointer whitespace-nowrap"
            >
              <FileText className="w-4 h-4 text-sky-400" />
              <span>{showPdfPreview ? '슬라이드 미리보기 닫기' : '발표 PDF 미리보기 (17p)'}</span>
              {showPdfPreview ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
            </button>
            <a
              href={PPT_PDF_URL}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-2 px-4 py-2.5 rounded-lg bg-sky-500/15 border border-sky-500/40 hover:bg-sky-500/25 text-sky-300 text-sm font-medium transition-colors"
            >
              <span>새 탭에서 PDF 열기</span>
              <ExternalLink className="w-3.5 h-3.5" />
            </a>
          </div>
        </div>

        {/* Collapsible Embedded PDF Viewer */}
        {showPdfPreview && (
          <div className="mb-10 rounded-2xl border border-slate-800 bg-[#0D1424] overflow-hidden">
            <div className="flex items-center justify-between px-5 py-3 border-b border-slate-800 bg-slate-900/60">
              <div className="flex items-center gap-2.5 text-xs font-mono text-slate-300">
                <FileText className="w-4 h-4 text-sky-400" />
                <span>NumPy 기반 대규모 문서 검색 및 분류 시스템 — 기술 설계 리뷰 (17 Slides)</span>
              </div>
              <a
                href={PPT_PDF_URL}
                download="NumPy_기반_대규모_문서_검색_및_분류_시스템.pdf"
                className="text-xs font-mono text-sky-400 hover:text-sky-300 underline underline-offset-4"
              >
                PDF 다운로드
              </a>
            </div>
            <div className="w-full h-[540px] bg-slate-950">
              <object
                data={`${PPT_PDF_URL}#view=FitH`}
                type="application/pdf"
                className="w-full h-full"
                aria-label="기술 설계 리뷰 발표 자료 PDF"
              >
                <div className="flex flex-col items-center justify-center h-full gap-3 p-8 text-center text-slate-400 text-sm">
                  <p>현재 브라우저 임베드 뷰어에서 PDF 직접 표시가 제한되었습니다.</p>
                  <a
                    href={PPT_PDF_URL}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-sky-500 text-slate-950 font-semibold text-sm"
                  >
                    새 탭에서 17슬라이드 PDF 열기
                    <ExternalLink className="w-4 h-4" />
                  </a>
                </div>
              </object>
            </div>
          </div>
        )}

        {/* Tab Bar */}
        <div
          role="tablist"
          aria-label="심화 설계 주제 선택"
          className="grid grid-cols-2 lg:grid-cols-4 gap-2.5 mb-4"
        >
          {TAB_ITEMS.map((tab) => {
            const isActive = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                role="tab"
                aria-selected={isActive}
                type="button"
                onClick={() => setActiveTab(tab.id)}
                className={`flex items-center gap-2.5 px-4 py-3.5 rounded-xl border text-left transition-all cursor-pointer ${
                  isActive
                    ? 'bg-sky-500/12 border-sky-400/50 text-sky-200 shadow-sm'
                    : 'bg-[#111827]/70 border-slate-800 text-slate-400 hover:text-slate-200 hover:border-slate-700'
                }`}
              >
                <span className={isActive ? 'text-sky-400 shrink-0' : 'text-slate-500 shrink-0'}>
                  {tab.icon}
                </span>
                <span className="text-xs sm:text-sm font-medium leading-snug break-keep">
                  <span className="hidden sm:inline">{tab.label}</span>
                  <span className="sm:hidden">{tab.shortLabel}</span>
                </span>
              </button>
            );
          })}
        </div>

        {/* Tab-Aware Cross-Page Deep Link Bar */}
        {onNavigate && (
          <div className="mb-6 flex flex-wrap items-center justify-between gap-2.5 rounded-lg border border-slate-800/90 bg-[#0D1424]/85 px-4 py-2.5 text-xs">
            <span className="text-slate-400 break-keep">{tabMeta.note}</span>
            <div className="flex flex-wrap items-center gap-2 shrink-0">
              {tabMeta.links.map((link) => (
                <button
                  key={`${activeTab}-${link.page}-${link.subTarget ?? 'base'}`}
                  type="button"
                  onClick={() => onNavigate(link.page, link.subTarget)}
                  className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-[11px] font-medium transition-colors cursor-pointer whitespace-nowrap ${
                    link.isCode
                      ? 'border-sky-500/35 bg-sky-500/10 text-sky-200 hover:bg-sky-500/20'
                      : 'border-slate-700 bg-[#111827] text-slate-200 hover:border-emerald-400/50 hover:text-emerald-200'
                  }`}
                >
                  {link.isCode && <Code2 className="h-3 w-3" aria-hidden="true" />}
                  <span>{link.label}</span>
                  {!link.isCode && <ArrowRight className="h-3 w-3" aria-hidden="true" />}
                </button>
              ))}
            </div>
          </div>
        )}

        {/* Tab Panels */}
        {activeTab === 'csr' && (
          <CsrMemoryTab
            selectedRow={selectedCsrRow}
            onSelectRow={setSelectedCsrRow}
          />
        )}
        {activeTab === 'scaling' && (
          <TfBm25ScalingTab
            k1={bm25K1}
            setK1={setBm25K1}
            lenRatio={docLenRatio}
            setLenRatio={setDocLenRatio}
            inspectTf={inspectTf}
            setInspectTf={setInspectTf}
          />
        )}
        {activeTab === 'geometry' && (
          <GeometryTopKTab
            partitioned={partitioned}
            setPartitioned={setPartitioned}
          />
        )}
        {activeTab === 'roadmap' && <BowRoadmapTab />}
      </div>
    </section>
  );
};

/* ==========================================================================
   TAB 1: Dense Memory Explosion & Interactive CSR 3-Array Compression
   ========================================================================== */
const CsrMemoryTab: React.FC<{
  selectedRow: number;
  onSelectRow: (row: number) => void;
}> = ({ selectedRow, onSelectRow }) => {
  const startIdx = CSR_INDPTR[selectedRow];
  const endIdx = CSR_INDPTR[selectedRow + 1];

  // Deterministic sparse grid pattern for visual density illustration (12x8 = 96 cells, only 2 non-zero)
  const sparseDots = new Set([14, 59, 82]);

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left: Dense Matrix Memory Explosion */}
        <div className="lg:col-span-5 rounded-2xl border border-slate-800 bg-[#111827]/80 p-6 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between mb-2">
              <span className="text-xs font-mono uppercase tracking-wider text-rose-400">
                Slide 05 · Memory Bottleneck
              </span>
              <span className="text-xs font-mono text-slate-400 tabular-nums">&gt;99% Zero Sparsity</span>
            </div>
            <h3 className="text-lg font-semibold text-slate-100">
              Dense 행렬의 메모리 폭발과 OOM 임계점
            </h3>
            <p className="mt-1.5 text-sm text-slate-400 leading-relaxed">
              모든 0 원소를 <span className="font-mono text-slate-200">float64(8B)</span>로 저장하는 밀집 배열은
              실습 규모에서도 단일 행렬당 약 800 MB를 점유하며, 100만 문서 확장 시 즉시 OOM이 발생합니다.
            </p>

            {/* Pure SVG Dense Grid & Memory Bar Comparison */}
            <div className="mt-5 rounded-xl bg-[#0B1120] border border-slate-800/90 p-4">
              <svg
                viewBox="0 0 420 225"
                className="w-full h-auto"
                role="img"
                aria-label="Dense 행렬 99% 희소성 및 100만 문서 400GB OOM 확장 비교"
              >
                {/* Sparse matrix grid illustration */}
                <text x="12" y="18" fill="#94A3B8" fontSize="10" fontFamily="IBM Plex Mono, monospace">
                  Dense TF-IDF Matrix (3,029 × 33,297 · float64)
                </text>
                {Array.from({ length: 6 }).map((_, r) =>
                  Array.from({ length: 16 }).map((__, c) => {
                    const idx = r * 16 + c;
                    const isNonZero = sparseDots.has(idx);
                    return (
                      <rect
                        key={idx}
                        x={12 + c * 24.5}
                        y={28 + r * 15}
                        width="21"
                        height="11.5"
                        rx="2"
                        fill={isNonZero ? '#38BDF8' : '#1E293B'}
                        fillOpacity={isNonZero ? 0.95 : 0.65}
                        stroke={isNonZero ? '#7DD3FC' : '#334155'}
                        strokeWidth={isNonZero ? 1 : 0.5}
                      />
                    );
                  })
                )}
                <text x="12" y="132" fill="#64748B" fontSize="9.5" fontFamily="IBM Plex Mono, monospace">
                  ■ 0.0000 (99.4% 메모리 낭비 + 0×0 캐시 비효율)
                </text>
                <text x="275" y="132" fill="#38BDF8" fontSize="9.5" fontFamily="IBM Plex Mono, monospace">
                  ■ Non-zero (&lt;1%)
                </text>

                {/* Scaling comparison */}
                <line x1="12" y1="146" x2="408" y2="146" stroke="#1E293B" strokeWidth="1" />

                <text x="12" y="165" fill="#CBD5E1" fontSize="10" fontFamily="IBM Plex Mono, monospace">
                  현재 코퍼스 (3,029 × 33,297 × 8B)
                </text>
                <rect x="12" y="172" width="118" height="12" rx="3" fill="#F59E0B" fillOpacity="0.85" />
                <text x="138" y="182" fill="#FBBF24" fontSize="10.5" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
                  ≈ 806.8 MB (약 770 MiB)
                </text>

                <text x="12" y="201" fill="#CBD5E1" fontSize="10" fontFamily="IBM Plex Mono, monospace">
                  대규모 확장 (10⁶ × 50,000 × 8B)
                </text>
                <rect x="12" y="208" width="278" height="12" rx="3" fill="#FB7185" fillOpacity="0.88" />
                <text x="298" y="218" fill="#FDA4AF" fontSize="10.5" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
                  ≈ 400 GB (OOM)
                </text>
              </svg>
            </div>
          </div>

          <div className="mt-5 pt-4 border-t border-slate-800/80 grid grid-cols-2 gap-4 text-xs">
            <div>
              <div className="font-mono text-slate-400">Dense 공간/연산</div>
              <div className="mt-0.5 font-mono text-rose-300 font-semibold">O(N · |V|)</div>
            </div>
            <div>
              <div className="font-mono text-slate-400">CSR 희소 공간/질의</div>
              <div className="mt-0.5 font-mono text-emerald-300 font-semibold">O(nnz) / O(N + P_Q)</div>
            </div>
          </div>
        </div>

        {/* Right: Interactive CSR 3-Array Architecture */}
        <div className="lg:col-span-7 rounded-2xl border border-slate-800 bg-[#111827]/80 p-6">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
            <span className="text-xs font-mono uppercase tracking-wider text-emerald-400">
              Slide 06 · Compressed Sparse Row (CSR)
            </span>
            <div className="flex items-center gap-1.5">
              <span className="text-xs text-slate-400 mr-1">행 선택:</span>
              {[0, 1, 2, 3].map((r) => (
                <button
                  key={r}
                  type="button"
                  onClick={() => onSelectRow(r)}
                  className={`px-2.5 py-1 rounded-md text-xs font-mono transition-colors cursor-pointer ${
                    selectedRow === r
                      ? 'bg-sky-500/20 text-sky-300 border border-sky-400/50'
                      : 'bg-slate-900 text-slate-400 border border-slate-800 hover:text-slate-200'
                  }`}
                >
                  Row {r}
                </button>
              ))}
            </div>
          </div>
          <h3 className="text-lg font-semibold text-slate-100">
            0 원소 제거 및 CSR 3배열(<span className="font-mono text-sky-300">data · indices · indptr</span>) 매핑
          </h3>
          <p className="mt-1.5 text-sm text-slate-400 leading-relaxed">
            행(Row)을 클릭하면 원본 4×4 희소 행렬의 비영(non-zero) 값이 3개의 1차원 배열로 압축·참조되는
            슬라이스 범위 <span className="font-mono text-emerald-300">indptr[{selectedRow}]:indptr[{selectedRow + 1}]</span>를 실시간으로 확인할 수 있습니다.
          </p>

          <div className="mt-5 rounded-xl bg-[#0B1120] border border-slate-800/90 p-4 overflow-x-auto">
            <svg
              viewBox="0 0 640 250"
              className="w-full min-w-[540px] h-auto"
              role="img"
              aria-label="4x4 희소 행렬의 CSR 3배열 압축 구조"
            >
              <defs>
                <marker
                  id="csrArrow"
                  viewBox="0 0 10 10"
                  refX="8"
                  refY="5"
                  markerWidth="6"
                  markerHeight="6"
                  orient="auto"
                >
                  <path d="M 0 1 L 10 5 L 0 9 z" fill="#38BDF8" />
                </marker>
              </defs>

              {/* Left: 4x4 Matrix */}
              <text x="18" y="20" fill="#CBD5E1" fontSize="11" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
                원본 Sparse Matrix (4 × 4)
              </text>
              {/* Column indices */}
              {[0, 1, 2, 3].map((col) => (
                <text
                  key={col}
                  x={58 + col * 46}
                  y={38}
                  textAnchor="middle"
                  fill="#64748B"
                  fontSize="10"
                  fontFamily="IBM Plex Mono, monospace"
                >
                  c{col}
                </text>
              ))}

              {CSR_MATRIX.map((rowVals, r) => {
                const isSelected = r === selectedRow;
                return (
                  <g
                    key={r}
                    onClick={() => onSelectRow(r)}
                    style={{ cursor: 'pointer' }}
                  >
                    <text
                      x="22"
                      y={66 + r * 42}
                      fill={isSelected ? '#38BDF8' : '#64748B'}
                      fontSize="10.5"
                      fontWeight={isSelected ? '700' : '400'}
                      fontFamily="IBM Plex Mono, monospace"
                    >
                      r{r}
                    </text>
                    {/* Row highlight box */}
                    {isSelected && (
                      <rect
                        x="35"
                        y={45 + r * 42}
                        width="186"
                        height="34"
                        rx="6"
                        fill="#38BDF8"
                        fillOpacity="0.08"
                        stroke="#38BDF8"
                        strokeWidth="1.2"
                      />
                    )}
                    {rowVals.map((val, c) => {
                      const nz = val !== 0;
                      return (
                        <g key={c}>
                          <rect
                            x={39 + c * 46}
                            y={49 + r * 42}
                            width="40"
                            height="26"
                            rx="4"
                            fill={
                              nz
                                ? isSelected
                                  ? '#0284C7'
                                  : '#1E3A5F'
                                : '#111827'
                            }
                            stroke={
                              nz
                                ? isSelected
                                  ? '#7DD3FC'
                                  : '#38BDF8'
                                : '#1E293B'
                            }
                            strokeWidth={nz ? 1.2 : 0.8}
                          />
                          <text
                            x={59 + c * 46}
                            y={66 + r * 42}
                            textAnchor="middle"
                            fill={nz ? '#F8FAFC' : '#475569'}
                            fontSize="10.5"
                            fontWeight={nz ? '600' : '400'}
                            fontFamily="IBM Plex Mono, monospace"
                          >
                            {nz ? val.toFixed(2) : '0'}
                          </text>
                        </g>
                      );
                    })}
                  </g>
                );
              })}

              {/* Center Compression Arrow */}
              <line
                x1="234"
                y1="126"
                x2="308"
                y2="126"
                stroke="#38BDF8"
                strokeWidth="2"
                markerEnd="url(#csrArrow)"
              />
              <text
                x="271"
                y="110"
                textAnchor="middle"
                fill="#7DD3FC"
                fontSize="9.5"
                fontFamily="IBM Plex Mono, monospace"
              >
                Zero 제거
              </text>
              <text
                x="271"
                y="144"
                textAnchor="middle"
                fill="#64748B"
                fontSize="9"
                fontFamily="IBM Plex Mono, monospace"
              >
                16칸 → 4 non-zero
              </text>

              {/* Right: CSR 3 Arrays */}
              <text x="330" y="20" fill="#CBD5E1" fontSize="11" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
                CSR 1D 3-Array 표현 (O(nnz))
              </text>

              {/* Array 1: data */}
              <text x="330" y="48" fill="#38BDF8" fontSize="10.5" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
                data (비영 원소 값)
              </text>
              {CSR_DATA.map((v, idx) => {
                const active = idx >= startIdx && idx < endIdx;
                return (
                  <g key={idx}>
                    <rect
                      x={330 + idx * 64}
                      y="56"
                      width="56"
                      height="30"
                      rx="5"
                      fill={active ? '#0284C7' : '#111827'}
                      stroke={active ? '#7DD3FC' : '#334155'}
                      strokeWidth={active ? 1.5 : 1}
                    />
                    <text
                      x={358 + idx * 64}
                      y="75"
                      textAnchor="middle"
                      fill={active ? '#FFFFFF' : '#CBD5E1'}
                      fontSize="11"
                      fontWeight="600"
                      fontFamily="IBM Plex Mono, monospace"
                    >
                      {v.toFixed(2)}
                    </text>
                  </g>
                );
              })}

              {/* Array 2: indices */}
              <text x="330" y="114" fill="#34D399" fontSize="10.5" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
                indices (각 원소의 열 인덱스 c)
              </text>
              {CSR_INDICES.map((colIdx, idx) => {
                const active = idx >= startIdx && idx < endIdx;
                return (
                  <g key={idx}>
                    <rect
                      x={330 + idx * 64}
                      y="122"
                      width="56"
                      height="30"
                      rx="5"
                      fill={active ? '#065F46' : '#111827'}
                      stroke={active ? '#34D399' : '#334155'}
                      strokeWidth={active ? 1.5 : 1}
                    />
                    <text
                      x={358 + idx * 64}
                      y="141"
                      textAnchor="middle"
                      fill={active ? '#ECFDF5' : '#CBD5E1'}
                      fontSize="11"
                      fontWeight="600"
                      fontFamily="IBM Plex Mono, monospace"
                    >
                      col {colIdx}
                    </text>
                  </g>
                );
              })}

              {/* Array 3: indptr */}
              <text x="330" y="180" fill="#FBBF24" fontSize="10.5" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
                indptr (행 시작~끝 오프셋 포인터)
              </text>
              {CSR_INDPTR.map((ptr, idx) => {
                const isPair = idx === selectedRow || idx === selectedRow + 1;
                return (
                  <g key={idx}>
                    <rect
                      x={330 + idx * 54}
                      y="188"
                      width="46"
                      height="30"
                      rx="5"
                      fill={isPair ? '#78350F' : '#111827'}
                      stroke={isPair ? '#FBBF24' : '#334155'}
                      strokeWidth={isPair ? 1.5 : 1}
                    />
                    <text
                      x={353 + idx * 54}
                      y="207"
                      textAnchor="middle"
                      fill={isPair ? '#FEF3C7' : '#CBD5E1'}
                      fontSize="11"
                      fontWeight="600"
                      fontFamily="IBM Plex Mono, monospace"
                    >
                      {ptr}
                    </text>
                  </g>
                );
              })}

              {/* Live slice formula readout */}
              <text x="330" y="238" fill="#94A3B8" fontSize="10" fontFamily="IBM Plex Mono, monospace">
                Row {selectedRow} 조회: data[{startIdx}:{endIdx}] = [{CSR_DATA[startIdx].toFixed(2)}] @ col {CSR_INDICES[startIdx]}
              </text>
            </svg>
          </div>
        </div>
      </div>

      {/* Production Memory Safety & Resource Hardening Strip (Slides 8, 10, 16) */}
      <div className="rounded-2xl border border-slate-800 bg-[#111827]/60 p-6">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-5">
          <h4 className="text-sm font-semibold text-slate-200">
            프로덕션 메모리 안전성 및 리소스 격리 설계 (Slides 08 · 10 · 16)
          </h4>
          <span className="text-xs font-mono text-slate-400">
            Python 3.14.7 · NumPy 2.5.4 · scikit-learn 1.9.1
          </span>
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-5">
          <div className="flex items-start gap-3">
            <Layers className="w-4 h-4 text-sky-400 mt-0.5 shrink-0" />
            <div>
              <div className="text-xs font-mono font-semibold text-slate-200">block_size=128 청킹</div>
              <p className="mt-1 text-xs text-slate-400 leading-relaxed">
                행 단위 슬라이싱 배치 연산으로 중간 행렬 피크 RAM을 제한해 대용량 코퍼스에서도 안정적으로 벡터화합니다.
              </p>
            </div>
          </div>
          <div className="flex items-start gap-3">
            <HardDrive className="w-4 h-4 text-emerald-400 mt-0.5 shrink-0" />
            <div>
              <div className="text-xs font-mono font-semibold text-slate-200">Memory Map (mmap) &amp; CSR</div>
              <p className="mt-1 text-xs text-slate-400 leading-relaxed">
                분류기 학습 시 <span className="font-mono text-slate-300">scipy.sparse.csr_matrix</span> 전달과 디스크 매핑으로 불필요한 Dense 복제를 차단합니다.
              </p>
            </div>
          </div>
          <div className="flex items-start gap-3">
            <Cpu className="w-4 h-4 text-amber-400 mt-0.5 shrink-0" />
            <div>
              <div className="text-xs font-mono font-semibold text-slate-200">BLAS 2-Thread 하드 제한</div>
              <p className="mt-1 text-xs text-slate-400 leading-relaxed">
                <span className="font-mono text-slate-300">threadpoolctl</span>로 OpenBLAS/MKL 스레드를 2개로 제어해 멀티프로세스 CPU 기아(Starvation)를 방지합니다.
              </p>
            </div>
          </div>
          <div className="flex items-start gap-3">
            <RefreshCw className="w-4 h-4 text-sky-400 mt-0.5 shrink-0" />
            <div>
              <div className="text-xs font-mono font-semibold text-slate-200">결정론 &amp; gc.collect() 회수</div>
              <p className="mt-1 text-xs text-slate-400 leading-relaxed">
                <span className="font-mono text-slate-300">SEED=42</span>·불용어 해시(<span className="font-mono text-slate-300">566c…313d</span>)로 재현성을 고정하고 단계별 임시 객체를 즉시 회수합니다.
              </p>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};

/* ==========================================================================
   TAB 2: Raw vs Sublinear TF Curve & BM25 Saturation Curve (Slides 4 & 14)
   ========================================================================== */
const TfBm25ScalingTab: React.FC<{
  k1: number;
  setK1: (v: number) => void;
  lenRatio: number;
  setLenRatio: (v: number) => void;
  inspectTf: number;
  setInspectTf: (v: number) => void;
}> = ({ k1, setK1, lenRatio, setLenRatio, inspectTf, setInspectTf }) => {
  const b = 0.75;
  const maxC = 10;

  // Plot geometry helper
  const plotW = 360;
  const plotH = 190;
  const padL = 44;
  const padR = 18;
  const padT = 18;
  const padB = 34;
  const innerW = plotW - padL - padR;
  const innerH = plotH - padT - padB;

  const toX = (c: number) => padL + ((c - 1) / (maxC - 1)) * innerW;

  // Plot A: Raw TF (1..10) vs Sublinear TF (1 + ln c)
  const toYA = (val: number) => padT + innerH - (val / 10) * innerH;
  const rawPoints = Array.from({ length: 10 }, (_, i) => {
    const c = i + 1;
    return `${toX(c).toFixed(1)},${toYA(c).toFixed(1)}`;
  }).join(' ');
  const subPoints = Array.from({ length: 40 }, (_, i) => {
    const c = 1 + (i / 39) * 9;
    const y = 1 + Math.log(c);
    return `${toX(c).toFixed(1)},${toYA(y).toFixed(1)}`;
  }).join(' ');

  const subAtInspect = 1 + Math.log(inspectTf);

  // Plot B: TF-IDF linear (normalized scale for comparison) vs BM25 TF component
  // BM25 TF factor: tf*(k1+1) / (tf + k1*(1 - b + b * lenRatio))
  // Ceiling asymptote = k1 + 1 (max when k1=3.0 is 4.0; let's use Y scale 0..5.5 so linear and asymptote both read cleanly)
  const bm25Tf = (tf: number) =>
    (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * lenRatio));
  const maxYB = 6.0;
  const toYB = (val: number) => padT + innerH - (Math.min(val, maxYB) / maxYB) * innerH;

  const linearBPoints = Array.from({ length: 20 }, (_, i) => {
    const c = 1 + (i / 19) * 9;
    const y = Math.min(c * 0.65, maxYB);
    return `${toX(c).toFixed(1)},${toYB(y).toFixed(1)}`;
  }).join(' ');

  const bm25Points = Array.from({ length: 40 }, (_, i) => {
    const c = 1 + (i / 39) * 9;
    return `${toX(c).toFixed(1)},${toYB(bm25Tf(c)).toFixed(1)}`;
  }).join(' ');

  const bm25AtInspect = bm25Tf(inspectTf);
  const asymptote = k1 + 1;

  return (
    <div className="space-y-6">
      {/* Interactive Controls Bar */}
      <div className="rounded-2xl border border-slate-800 bg-[#111827]/80 p-5 grid grid-cols-1 md:grid-cols-3 gap-6">
        <div>
          <div className="flex items-center justify-between text-xs font-mono mb-2">
            <span className="text-slate-300">단어 출현 빈도 (c) 탐색</span>
            <span className="text-sky-300 font-semibold tabular-nums">c = {inspectTf}회</span>
          </div>
          <input
            type="range"
            min={1}
            max={10}
            step={1}
            value={inspectTf}
            onChange={(e) => setInspectTf(Number(e.target.value))}
            aria-label="단어 출현 빈도"
            className="w-full accent-sky-400 cursor-pointer"
          />
          <div className="flex justify-between text-[11px] font-mono text-slate-500 mt-1">
            <span>1회</span>
            <span>5회</span>
            <span>10회</span>
          </div>
        </div>

        <div>
          <div className="flex items-center justify-between text-xs font-mono mb-2">
            <span className="text-slate-300">BM25 포화 파라미터 k₁</span>
            <span className="text-emerald-300 font-semibold tabular-nums">k₁ = {k1.toFixed(1)} (상한 {(k1 + 1).toFixed(1)})</span>
          </div>
          <input
            type="range"
            min={0.5}
            max={3.0}
            step={0.1}
            value={k1}
            onChange={(e) => setK1(Number(e.target.value))}
            aria-label="BM25 k1 파라미터"
            className="w-full accent-emerald-400 cursor-pointer"
          />
          <div className="flex justify-between text-[11px] font-mono text-slate-500 mt-1">
            <span>0.5 (빠른 포화)</span>
            <span>1.5 (표준)</span>
            <span>3.0 (완만)</span>
          </div>
        </div>

        <div>
          <div className="flex items-center justify-between text-xs font-mono mb-2">
            <span className="text-slate-300">문서 길이 비율 |d| / avgdl</span>
            <span className="text-amber-300 font-semibold tabular-nums">{lenRatio.toFixed(1)}× (b=0.75)</span>
          </div>
          <input
            type="range"
            min={0.4}
            max={2.0}
            step={0.1}
            value={lenRatio}
            onChange={(e) => setLenRatio(Number(e.target.value))}
            aria-label="문서 길이 비율"
            className="w-full accent-amber-400 cursor-pointer"
          />
          <div className="flex justify-between text-[11px] font-mono text-slate-500 mt-1">
            <span>0.4× (짧은 문서)</span>
            <span>1.0× (평균)</span>
            <span>2.0× (긴 문서)</span>
          </div>
        </div>
      </div>

      {/* Dual SVG Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Plot A: Raw Count TF vs Sublinear TF */}
        <div className="rounded-2xl border border-slate-800 bg-[#111827]/80 p-6">
          <div className="flex items-center justify-between mb-2">
            <span className="text-xs font-mono uppercase tracking-wider text-sky-400">
              Slide 04 · Term Frequency Scaling
            </span>
            <span className="text-xs font-mono text-slate-400">sublinear_tf=False 채택</span>
          </div>
          <h3 className="text-base sm:text-lg font-semibold text-slate-100">
            Raw Count 선형 증가 vs Sublinear 로그 감쇠
          </h3>
          <p className="mt-1 text-xs sm:text-sm text-slate-400 leading-relaxed">
            Raw TF(<span className="font-mono text-slate-200">c</span>)는 단어 출현 변별력을 선형으로 보존하며,
            문서 길이 왜곡은 후속 행 단위 L2 정규화(<span className="font-mono text-slate-200">‖x‖₂ = 1</span>)로 상쇄합니다.
          </p>

          <div className="mt-4 rounded-xl bg-[#0B1120] border border-slate-800/90 p-3">
            <svg viewBox={`0 0 ${plotW} ${plotH}`} className="w-full h-auto" role="img" aria-label="Raw TF와 Sublinear TF 비교 곡선">
              {/* Grid lines */}
              {[0, 2.5, 5, 7.5, 10].map((v) => (
                <g key={v}>
                  <line
                    x1={padL}
                    y1={toYA(v)}
                    x2={plotW - padR}
                    y2={toYA(v)}
                    stroke="#1E293B"
                    strokeDasharray="3 3"
                  />
                  <text
                    x={padL - 8}
                    y={toYA(v) + 3}
                    textAnchor="end"
                    fill="#64748B"
                    fontSize="9"
                    fontFamily="IBM Plex Mono, monospace"
                  >
                    {v.toFixed(0)}
                  </text>
                </g>
              ))}
              {/* Axes */}
              <line x1={padL} y1={padT} x2={padL} y2={plotH - padB} stroke="#475569" strokeWidth="1" />
              <line x1={padL} y1={plotH - padB} x2={plotW - padR} y2={plotH - padB} stroke="#475569" strokeWidth="1" />

              {/* X labels */}
              {[1, 3, 5, 7, 10].map((c) => (
                <text
                  key={c}
                  x={toX(c)}
                  y={plotH - padB + 14}
                  textAnchor="middle"
                  fill="#64748B"
                  fontSize="9"
                  fontFamily="IBM Plex Mono, monospace"
                >
                  c={c}
                </text>
              ))}

              {/* Inspect vertical guide */}
              <line
                x1={toX(inspectTf)}
                y1={padT}
                x2={toX(inspectTf)}
                y2={plotH - padB}
                stroke="#38BDF8"
                strokeOpacity="0.35"
                strokeDasharray="4 3"
              />

              {/* Raw TF line */}
              <polyline fill="none" stroke="#38BDF8" strokeWidth="2.2" points={rawPoints} />
              {/* Sublinear TF curve */}
              <polyline fill="none" stroke="#34D399" strokeWidth="2.2" points={subPoints} />

              {/* Highlighted points at inspectTf */}
              <circle cx={toX(inspectTf)} cy={toYA(inspectTf)} r="4.5" fill="#38BDF8" stroke="#090E1A" strokeWidth="1.5" />
              <circle cx={toX(inspectTf)} cy={toYA(subAtInspect)} r="4.5" fill="#34D399" stroke="#090E1A" strokeWidth="1.5" />

              {/* Legend */}
              <rect x={padL + 10} y={padT + 4} width="10" height="3" fill="#38BDF8" rx="1" />
              <text x={padL + 25} y={padT + 8} fill="#7DD3FC" fontSize="9.5" fontFamily="IBM Plex Mono, monospace">
                Raw TF = c ({inspectTf}.0)
              </text>
              <rect x={padL + 10} y={padT + 18} width="10" height="3" fill="#34D399" rx="1" />
              <text x={padL + 25} y={padT + 22} fill="#6EE7B7" fontSize="9.5" fontFamily="IBM Plex Mono, monospace">
                Sublinear = 1+ln(c) ({subAtInspect.toFixed(2)})
              </text>
            </svg>
          </div>
          <div className="mt-3 flex flex-wrap justify-between gap-2 text-xs font-mono text-slate-400 tabular-nums">
            <span>c=1: Raw 1.0 · Sub 1.0</span>
            <span>c=5: Raw 5.0 · Sub 2.61</span>
            <span>c=10: Raw 10.0 · Sub 3.30</span>
          </div>
        </div>

        {/* Plot B: TF-IDF Linear vs BM25 Saturation */}
        <div className="rounded-2xl border border-slate-800 bg-[#111827]/80 p-6">
          <div className="flex items-center justify-between mb-2">
            <span className="text-xs font-mono uppercase tracking-wider text-emerald-400">
              Slide 14 · BM25 Saturation Curve
            </span>
            <span className="text-xs font-mono text-slate-400 tabular-nums">
              상한 k₁+1 = {asymptote.toFixed(1)}
            </span>
          </div>
          <h3 className="text-base sm:text-lg font-semibold text-slate-100">
            TF-IDF 무한 선형 증가 vs BM25 포화 상한 제어
          </h3>
          <p className="mt-1 text-xs sm:text-sm text-slate-400 leading-relaxed">
            특정 단어 반복(스팸)에도 BM25 가중치는 <span className="font-mono text-emerald-300">k₁+1</span> 점근선에
            수렴하며, 긴 문서(<span className="font-mono text-amber-300">|d|/avgdl &gt; 1</span>)에는 길이 페널티를 부여합니다.
          </p>

          <div className="mt-4 rounded-xl bg-[#0B1120] border border-slate-800/90 p-3">
            <svg viewBox={`0 0 ${plotW} ${plotH}`} className="w-full h-auto" role="img" aria-label="TF-IDF 선형 증가와 BM25 포화 곡선 비교">
              {/* Grid lines */}
              {[0, 1.5, 3.0, 4.5, 6.0].map((v) => (
                <g key={v}>
                  <line
                    x1={padL}
                    y1={toYB(v)}
                    x2={plotW - padR}
                    y2={toYB(v)}
                    stroke="#1E293B"
                    strokeDasharray="3 3"
                  />
                  <text
                    x={padL - 8}
                    y={toYB(v) + 3}
                    textAnchor="end"
                    fill="#64748B"
                    fontSize="9"
                    fontFamily="IBM Plex Mono, monospace"
                  >
                    {v.toFixed(1)}
                  </text>
                </g>
              ))}

              {/* Asymptote line k1 + 1 */}
              <line
                x1={padL}
                y1={toYB(asymptote)}
                x2={plotW - padR}
                y2={toYB(asymptote)}
                stroke="#F59E0B"
                strokeWidth="1.2"
                strokeDasharray="5 4"
              />
              <text
                x={plotW - padR - 4}
                y={toYB(asymptote) - 5}
                textAnchor="end"
                fill="#FBBF24"
                fontSize="9"
                fontFamily="IBM Plex Mono, monospace"
              >
                포화 상한 (k₁+1 = {asymptote.toFixed(1)})
              </text>

              {/* Axes */}
              <line x1={padL} y1={padT} x2={padL} y2={plotH - padB} stroke="#475569" strokeWidth="1" />
              <line x1={padL} y1={plotH - padB} x2={plotW - padR} y2={plotH - padB} stroke="#475569" strokeWidth="1" />

              {[1, 3, 5, 7, 10].map((c) => (
                <text
                  key={c}
                  x={toX(c)}
                  y={plotH - padB + 14}
                  textAnchor="middle"
                  fill="#64748B"
                  fontSize="9"
                  fontFamily="IBM Plex Mono, monospace"
                >
                  tf={c}
                </text>
              ))}

              {/* Inspect guide */}
              <line
                x1={toX(inspectTf)}
                y1={padT}
                x2={toX(inspectTf)}
                y2={plotH - padB}
                stroke="#34D399"
                strokeOpacity="0.35"
                strokeDasharray="4 3"
              />

              {/* Unbounded Linear TF-IDF reference */}
              <polyline
                fill="none"
                stroke="#FB7185"
                strokeWidth="1.8"
                strokeDasharray="6 3"
                points={linearBPoints}
              />

              {/* BM25 curve */}
              <polyline fill="none" stroke="#34D399" strokeWidth="2.4" points={bm25Points} />

              {/* Inspect point */}
              <circle
                cx={toX(inspectTf)}
                cy={toYB(bm25AtInspect)}
                r="4.8"
                fill="#34D399"
                stroke="#090E1A"
                strokeWidth="1.5"
              />

              {/* Legend */}
              <rect x={padL + 10} y={padT + 4} width="10" height="3" fill="#FB7185" rx="1" />
              <text x={padL + 25} y={padT + 8} fill="#FDA4AF" fontSize="9.5" fontFamily="IBM Plex Mono, monospace">
                TF-IDF 선형 증가 (무제한)
              </text>
              <rect x={padL + 10} y={padT + 18} width="10" height="3" fill="#34D399" rx="1" />
              <text x={padL + 25} y={padT + 22} fill="#6EE7B7" fontSize="9.5" fontFamily="IBM Plex Mono, monospace">
                BM25 TF 가중치 ({bm25AtInspect.toFixed(2)})
              </text>
            </svg>
          </div>
          <div className="mt-3 text-xs font-mono text-slate-400 overflow-x-auto whitespace-nowrap">
            S(d,q) = Σ idf(t) · [tf·(k₁+1)] / [tf + k₁·(1 − b + b·|d|/avgdl)]
          </div>
        </div>
      </div>
    </div>
  );
};

/* ==========================================================================
   TAB 3: 3D High-D Orthogonality & np.partition O(N) Top-K (Slides 7 & 9)
   ========================================================================== */
const GeometryTopKTab: React.FC<{
  partitioned: boolean;
  setPartitioned: (v: boolean) => void;
}> = ({ partitioned, setPartitioned }) => {
  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
      {/* Left: 3D High-Dimensional Orthogonality */}
      <div className="lg:col-span-5 rounded-2xl border border-slate-800 bg-[#111827]/80 p-6 flex flex-col justify-between">
        <div>
          <div className="flex items-center justify-between mb-2">
            <span className="text-xs font-mono uppercase tracking-wider text-sky-400">
              Slide 07 · Curse of Dimensionality
            </span>
            <span className="text-xs font-mono text-slate-400 tabular-nums">|V| = 33,297</span>
          </div>
          <h3 className="text-lg font-semibold text-slate-100">
            고차원 희소 공간의 직교성(90°)과 유클리드 왜곡
          </h3>
          <p className="mt-1.5 text-sm text-slate-400 leading-relaxed">
            33,297차원 중 문서당 활성 단어는 50~150개에 불과해 무작위 문서 쌍은 거의 직교(A·B ≈ 0)합니다.
            길이에 민감한 유클리드 거리 대신 순수 방향 각도(<span className="font-mono text-sky-300">cos θ</span>)를 사용합니다.
          </p>

          {/* 3D Vector Projection SVG */}
          <div className="mt-5 rounded-xl bg-[#0B1120] border border-slate-800/90 p-3">
            <svg viewBox="0 0 380 235" className="w-full h-auto" role="img" aria-label="3차원 공간에서 문서 벡터와 질의 벡터의 코사인 각도 대 유클리드 거리 왜곡">
              <defs>
                <marker id="axisTip" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto">
                  <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569" />
                </marker>
                <marker id="vecSky" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                  <path d="M 0 1 L 10 5 L 0 9 z" fill="#38BDF8" />
                </marker>
                <marker id="vecEm" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                  <path d="M 0 1 L 10 5 L 0 9 z" fill="#34D399" />
                </marker>
              </defs>

              {/* Origin (145, 165) */}
              {/* Y Axis (vertical up) */}
              <line x1="145" y1="165" x2="145" y2="24" stroke="#475569" strokeWidth="1.2" markerEnd="url(#axisTip)" />
              <text x="152" y="30" fill="#64748B" fontSize="10" fontFamily="IBM Plex Mono, monospace">Y (term_j)</text>

              {/* X Axis (right) */}
              <line x1="145" y1="165" x2="345" y2="165" stroke="#475569" strokeWidth="1.2" markerEnd="url(#axisTip)" />
              <text x="312" y="182" fill="#64748B" fontSize="10" fontFamily="IBM Plex Mono, monospace">X (term_i)</text>

              {/* Z Axis (front-left diagonal) */}
              <line x1="145" y1="165" x2="55" y2="215" stroke="#475569" strokeWidth="1.2" markerEnd="url(#axisTip)" />
              <text x="26" y="220" fill="#64748B" fontSize="10" fontFamily="IBM Plex Mono, monospace">Z (term_k)</text>

              {/* Orthogonal reference indicator */}
              <path d="M 145 147 L 163 147 L 163 165" fill="none" stroke="#334155" strokeWidth="1" />
              <text x="118" y="182" fill="#64748B" fontSize="9.5" fontFamily="IBM Plex Mono, monospace">(0,0,0)</text>

              {/* Orthogonal vector note (random unrelated doc along Z) */}
              <line x1="145" y1="165" x2="88" y2="196" stroke="#64748B" strokeWidth="1.4" strokeDasharray="3 3" />
              <text x="22" y="190" fill="#94A3B8" fontSize="9" fontFamily="IBM Plex Mono, monospace">무관 문서 ≈ 90°</text>

              {/* Vector A (Long Document) */}
              <line x1="145" y1="165" x2="305" y2="62" stroke="#38BDF8" strokeWidth="2.4" markerEnd="url(#vecSky)" />
              <text x="309" y="57" fill="#7DD3FC" fontSize="10.5" fontWeight="600" fontFamily="IBM Plex Mono, monospace">A (긴 문서)</text>

              {/* Vector B (Short Query) */}
              <line x1="145" y1="165" x2="225" y2="140" stroke="#34D399" strokeWidth="2.4" markerEnd="url(#vecEm)" />
              <text x="232" y="144" fill="#6EE7B7" fontSize="10.5" fontWeight="600" fontFamily="IBM Plex Mono, monospace">B (짧은 질의)</text>

              {/* Euclidean distance distortion dashed line */}
              <line x1="305" y1="62" x2="225" y2="140" stroke="#FB7185" strokeWidth="1.6" strokeDasharray="4 3" />
              <text x="275" y="114" fill="#FDA4AF" fontSize="9.5" fontFamily="IBM Plex Mono, monospace">유클리드 거리 왜곡</text>

              {/* Cosine Angle Arc */}
              <path d="M 192 135 A 55 55 0 0 1 198 148" fill="none" stroke="#FBBF24" strokeWidth="2" />
              <text x="202" y="128" fill="#FBBF24" fontSize="10.5" fontWeight="600" fontFamily="IBM Plex Mono, monospace">θ</text>
            </svg>
          </div>
        </div>

        <div className="mt-4 pt-4 border-t border-slate-800/80 text-xs text-slate-400 leading-relaxed">
          <span className="font-mono text-sky-300">L2 정규화</span>를 통해 모든 벡터를 반지름 1의 초구(Hypersphere)에
          투영하면 문서 길이 차이가 제거되고 <span className="font-mono text-slate-200">cos(θ) = d̂ · q̂</span> 내적만으로 검색이 완결됩니다.
        </div>
      </div>

      {/* Right: np.partition O(N) Partial Sort Top-K */}
      <div className="lg:col-span-7 rounded-2xl border border-slate-800 bg-[#111827]/80 p-6 flex flex-col justify-between">
        <div>
          <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
            <span className="text-xs font-mono uppercase tracking-wider text-emerald-400">
              Slide 09 · Linear-Time Top-K Extraction
            </span>
            <div className="inline-flex rounded-lg border border-slate-700 bg-slate-900/80 p-0.5 text-xs font-mono">
              <button
                type="button"
                onClick={() => setPartitioned(false)}
                className={`px-3 py-1 rounded-md transition-colors cursor-pointer ${
                  !partitioned ? 'bg-slate-700 text-slate-100' : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                1. 원본 스코어
              </button>
              <button
                type="button"
                onClick={() => setPartitioned(true)}
                className={`px-3 py-1 rounded-md transition-colors cursor-pointer ${
                  partitioned ? 'bg-emerald-500/20 text-emerald-300' : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                2. Pivot=64 분할
              </button>
            </div>
          </div>
          <h3 className="text-lg font-semibold text-slate-100">
            <span className="font-mono text-emerald-300">np.partition</span> O(N) 부분 분할 Top-K 최적화
          </h3>
          <p className="mt-1.5 text-sm text-slate-400 leading-relaxed">
            전체 문서를 <span className="font-mono text-slate-300">O(N log N)</span>으로 완전 정렬하지 않고,
            피벗(<span className="font-mono text-amber-300">Pivot=64</span>) 기준으로 상위 K개만 <span className="font-mono text-emerald-300">O(N)</span>에 분리한 뒤
            상위 K개만 <span className="font-mono text-slate-200">(-score, doc_id)</span> 결정론적 정렬을 수행합니다.
          </p>

          {/* Interactive SVG Array Partitioning Visual */}
          <div className="mt-5 rounded-xl bg-[#0B1120] border border-slate-800/90 p-4 overflow-x-auto">
            <svg
              viewBox="0 0 640 205"
              className="w-full min-w-[540px] h-auto"
              role="img"
              aria-label="np.partition 피벗 64 기준 상위 K개 선형 시간 분할 시각화"
            >
              {/* Top labels */}
              <text x="16" y="22" fill="#94A3B8" fontSize="10.5" fontFamily="IBM Plex Mono, monospace">
                {partitioned
                  ? 'np.partition(-scores, kth=K-1) 적용 후 (O(N) Introselect)'
                  : '유사도 스코어 1D 배열 (N=15 예시, 스케일 ×100)'}
              </text>

              {!partitioned ? (
                <g>
                  {PARTITION_RAW.map((val, idx) => {
                    const isPivot = val === 64;
                    const isTop = val >= 55;
                    return (
                      <g key={idx}>
                        <rect
                          x={16 + idx * 40.5}
                          y="48"
                          width="36"
                          height="38"
                          rx="5"
                          fill={isPivot ? '#78350F' : isTop ? '#0F2942' : '#111827'}
                          stroke={isPivot ? '#FBBF24' : isTop ? '#38BDF8' : '#334155'}
                          strokeWidth={isPivot ? 1.8 : 1}
                        />
                        <text
                          x={34 + idx * 40.5}
                          y="71"
                          textAnchor="middle"
                          fill={isPivot ? '#FEF3C7' : isTop ? '#E0F2FE' : '#94A3B8'}
                          fontSize="12"
                          fontWeight={isPivot || isTop ? '700' : '500'}
                          fontFamily="IBM Plex Mono, monospace"
                        >
                          {val}
                        </text>
                        <text
                          x={34 + idx * 40.5}
                          y="102"
                          textAnchor="middle"
                          fill="#475569"
                          fontSize="9"
                          fontFamily="IBM Plex Mono, monospace"
                        >
                          d{idx}
                        </text>
                        {isPivot && (
                          <text
                            x={34 + idx * 40.5}
                            y="38"
                            textAnchor="middle"
                            fill="#FBBF24"
                            fontSize="9.5"
                            fontWeight="600"
                            fontFamily="IBM Plex Mono, monospace"
                          >
                            Pivot
                          </text>
                        )}
                      </g>
                    );
                  })}
                  <text x="16" y="138" fill="#64748B" fontSize="10.5" fontFamily="IBM Plex Mono, monospace">
                    • 전체 np.argsort(scores): 15개 모두 비교 정렬 → O(N log N)
                  </text>
                  <text x="16" y="160" fill="#34D399" fontSize="10.5" fontFamily="IBM Plex Mono, monospace">
                    • 우측 상단 &apos;2. Pivot=64 분할&apos;을 눌러 O(N) Top-K 분리 결과를 확인하세요.
                  </text>
                </g>
              ) : (
                <g>
                  {/* Group 1: Top K (Unsorted) */}
                  <rect
                    x="12"
                    y="38"
                    width="252"
                    height="78"
                    rx="10"
                    fill="#064E3B"
                    fillOpacity="0.22"
                    stroke="#34D399"
                    strokeWidth="1.2"
                  />
                  <text x="22" y="55" fill="#6EE7B7" fontSize="10" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
                    상위 K=6개 (Unsorted, ≥55)
                  </text>
                  {PARTITION_TOP_K.map((val, idx) => {
                    const isPivot = val === 64;
                    return (
                      <g key={idx}>
                        <rect
                          x={20 + idx * 40}
                          y="65"
                          width="35"
                          height="38"
                          rx="5"
                          fill={isPivot ? '#78350F' : '#065F46'}
                          stroke={isPivot ? '#FBBF24' : '#34D399'}
                          strokeWidth={isPivot ? 1.8 : 1.2}
                        />
                        <text
                          x={37.5 + idx * 40}
                          y="88"
                          textAnchor="middle"
                          fill="#FFFFFF"
                          fontSize="12"
                          fontWeight="700"
                          fontFamily="IBM Plex Mono, monospace"
                        >
                          {val}
                        </text>
                      </g>
                    );
                  })}

                  {/* Partition Divider */}
                  <line x1="274" y1="34" x2="274" y2="120" stroke="#FBBF24" strokeWidth="1.5" strokeDasharray="4 3" />

                  {/* Group 2: Rest */}
                  <rect
                    x="284"
                    y="38"
                    width="344"
                    height="78"
                    rx="10"
                    fill="#0F172A"
                    stroke="#334155"
                    strokeWidth="1"
                  />
                  <text x="294" y="55" fill="#94A3B8" fontSize="10" fontFamily="IBM Plex Mono, monospace">
                    나머지 N−K개 (정렬 생략 → 연산 절감)
                  </text>
                  {PARTITION_REST.map((val, idx) => (
                    <g key={idx}>
                      <rect
                        x={292 + idx * 36.8}
                        y="65"
                        width="32"
                        height="38"
                        rx="5"
                        fill="#111827"
                        stroke="#334155"
                        strokeWidth="0.9"
                      />
                      <text
                        x={308 + idx * 36.8}
                        y="88"
                        textAnchor="middle"
                        fill="#64748B"
                        fontSize="11"
                        fontFamily="IBM Plex Mono, monospace"
                      >
                        {val}
                      </text>
                    </g>
                  ))}

                  {/* Final deterministic tie-breaking pipeline */}
                  <text x="16" y="146" fill="#CBD5E1" fontSize="10.5" fontFamily="IBM Plex Mono, monospace">
                    최종 정렬 (K개만 수행, O(K log K)): [98, 91, 89, 78, 64, 55]
                  </text>
                  <text x="16" y="168" fill="#7DD3FC" fontSize="10" fontFamily="IBM Plex Mono, monospace">
                    결정론적 동점 처리(Tie-breaking): np.lexsort((doc_ids, -scores)) → 동일 점수 시 doc_id 오름차순 고정
                  </text>
                  <text x="16" y="190" fill="#94A3B8" fontSize="10" fontFamily="IBM Plex Mono, monospace">
                    전체 복잡도: O(N + K log K) ≪ O(N log N)   |   K ≪ N (예: Top-5 / 1,000,000건) 환경에서 극대화
                  </text>
                </g>
              )}
            </svg>
          </div>
        </div>

        <div className="mt-4 pt-4 border-t border-slate-800/80 grid grid-cols-1 sm:grid-cols-3 gap-4 text-xs font-mono">
          <div>
            <span className="text-slate-500">전체 정렬 비용</span>
            <div className="text-rose-300 mt-0.5">O(N log N)</div>
          </div>
          <div>
            <span className="text-slate-500">부분 분할 Top-K</span>
            <div className="text-emerald-300 mt-0.5">O(N + K log K)</div>
          </div>
          <div>
            <span className="text-slate-500">동점 타이브레이크</span>
            <div className="text-sky-300 mt-0.5">(-score, doc_id)</div>
          </div>
        </div>
      </div>
    </div>
  );
};

/* ==========================================================================
   TAB 4: BoW Structural Limitations & Sparse → Dense Roadmap (Slides 12 & 17)
   ========================================================================== */
const BowRoadmapTab: React.FC = () => {
  return (
    <div className="space-y-6">
      {/* Slide 12: BoW 4 Structural Limitations */}
      <div className="rounded-2xl border border-slate-800 bg-[#111827]/80 p-6">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
          <span className="text-xs font-mono uppercase tracking-wider text-rose-400">
            Slide 12 · Structural Limitations of Bag-of-Words
          </span>
          <span className="text-xs font-mono text-slate-400">Lexical Surface Match의 4가지 맹점</span>
        </div>
        <h3 className="text-lg font-semibold text-slate-100">
          어휘 표면 매칭(BoW · TF-IDF)의 구조적 한계 진단
        </h3>

        <div className="mt-5 grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4">
          {/* 1. Synonymy */}
          <div className="rounded-xl bg-[#0B1120] border border-slate-800/90 p-4">
            <div className="text-xs font-mono text-rose-300 font-semibold mb-2">01. 동의어 분산 (Synonymy)</div>
            <svg viewBox="0 0 210 115" className="w-full h-auto" role="img" aria-label="Car와 Automobile이 직교하여 유사도 0이 되는 현상">
              <line x1="36" y1="92" x2="184" y2="92" stroke="#334155" strokeWidth="1" />
              <line x1="36" y1="92" x2="36" y2="16" stroke="#334155" strokeWidth="1" />
              <line x1="36" y1="92" x2="165" y2="92" stroke="#38BDF8" strokeWidth="2.4" />
              <line x1="36" y1="92" x2="36" y2="26" stroke="#FB7185" strokeWidth="2.4" />
              <path d="M 36 78 L 50 78 L 50 92" fill="none" stroke="#FBBF24" strokeWidth="1.2" />
              <text x="56" y="75" fill="#FBBF24" fontSize="10" fontFamily="IBM Plex Mono, monospace">90° (cos=0)</text>
              <text x="95" y="108" fill="#7DD3FC" fontSize="9.5" fontFamily="IBM Plex Mono, monospace">Car [1,0,0]</text>
              <text x="44" y="24" fill="#FDA4AF" fontSize="9.5" fontFamily="IBM Plex Mono, monospace">Automobile [0,1,0]</text>
            </svg>
            <p className="mt-2 text-xs text-slate-400 leading-relaxed">
              동일 의미의 두 단어가 서로 다른 독립 축에 배정되어 내적 유사도가 <span className="font-mono text-slate-200">0</span>으로 평가됩니다.
            </p>
          </div>

          {/* 2. Polysemy */}
          <div className="rounded-xl bg-[#0B1120] border border-slate-800/90 p-4">
            <div className="text-xs font-mono text-amber-300 font-semibold mb-2">02. 다의어 충돌 (Polysemy)</div>
            <svg viewBox="0 0 210 115" className="w-full h-auto" role="img" aria-label="bank 단어가 금융기관과 강둑 의미를 단일 축에 충돌시키는 구조">
              <rect x="10" y="16" width="68" height="26" rx="5" fill="#1E293B" stroke="#38BDF8" strokeWidth="1" />
              <text x="44" y="33" textAnchor="middle" fill="#E0F2FE" fontSize="10" fontFamily="IBM Plex Mono, monospace">금융기관</text>
              <rect x="10" y="72" width="68" height="26" rx="5" fill="#1E293B" stroke="#34D399" strokeWidth="1" />
              <text x="44" y="89" textAnchor="middle" fill="#D1FAE5" fontSize="10" fontFamily="IBM Plex Mono, monospace">강둑(자연)</text>

              <line x1="78" y1="29" x2="128" y2="57" stroke="#FBBF24" strokeWidth="1.6" />
              <line x1="78" y1="85" x2="128" y2="57" stroke="#FBBF24" strokeWidth="1.6" />

              <rect x="128" y="40" width="72" height="34" rx="6" fill="#78350F" fillOpacity="0.6" stroke="#FBBF24" strokeWidth="1.4" />
              <text x="164" y="55" textAnchor="middle" fill="#FEF3C7" fontSize="10.5" fontWeight="700" fontFamily="IBM Plex Mono, monospace">V_bank</text>
              <text x="164" y="68" textAnchor="middle" fill="#FDE68A" fontSize="8.5" fontFamily="IBM Plex Mono, monospace">단일 축 충돌</text>
            </svg>
            <p className="mt-2 text-xs text-slate-400 leading-relaxed">
              문맥이 완전히 다른 이질적 의미가 하나의 스칼라 차원(<span className="font-mono text-slate-200">V_bank</span>)으로 병합됩니다.
            </p>
          </div>

          {/* 3. Word Order Loss */}
          <div className="rounded-xl bg-[#0B1120] border border-slate-800/90 p-4">
            <div className="text-xs font-mono text-sky-300 font-semibold mb-2">03. 어순 상실 (Word Order)</div>
            <svg viewBox="0 0 210 115" className="w-full h-auto" role="img" aria-label="dog bites man과 man bites dog이 동일한 [1,1,1] 벡터로 변환됨">
              <rect x="8" y="14" width="100" height="26" rx="5" fill="#111827" stroke="#334155" />
              <text x="58" y="31" textAnchor="middle" fill="#CBD5E1" fontSize="9.5" fontFamily="IBM Plex Mono, monospace">dog bites man</text>
              <rect x="8" y="72" width="100" height="26" rx="5" fill="#111827" stroke="#334155" />
              <text x="58" y="89" textAnchor="middle" fill="#CBD5E1" fontSize="9.5" fontFamily="IBM Plex Mono, monospace">man bites dog</text>

              <line x1="108" y1="27" x2="136" y2="55" stroke="#38BDF8" strokeWidth="1.5" />
              <line x1="108" y1="85" x2="136" y2="55" stroke="#38BDF8" strokeWidth="1.5" />

              <rect x="136" y="38" width="66" height="36" rx="6" fill="#0F2942" stroke="#38BDF8" strokeWidth="1.4" />
              <text x="169" y="54" textAnchor="middle" fill="#E0F2FE" fontSize="10.5" fontWeight="700" fontFamily="IBM Plex Mono, monospace">[1, 1, 1]</text>
              <text x="169" y="67" textAnchor="middle" fill="#7DD3FC" fontSize="8.5" fontFamily="IBM Plex Mono, monospace">동일 벡터</text>
            </svg>
            <p className="mt-2 text-xs text-slate-400 leading-relaxed">
              주어와 목적어가 뒤바뀌어도 Unigram 빈도 집합이 동일해 의미 역전을 구별하지 못합니다.
            </p>
          </div>

          {/* 4. Negation Loss */}
          <div className="rounded-xl bg-[#0B1120] border border-slate-800/90 p-4">
            <div className="text-xs font-mono text-rose-300 font-semibold mb-2">04. 부정어 탈락 (Negation)</div>
            <svg viewBox="0 0 210 115" className="w-full h-auto" role="img" aria-label="not good에서 불용어 not이 제거되어 good과 동일한 극성으로 매핑됨">
              <rect x="10" y="22" width="40" height="26" rx="5" fill="#4C0519" stroke="#FB7185" strokeDasharray="3 2" />
              <text x="30" y="39" textAnchor="middle" fill="#FDA4AF" fontSize="10" fontFamily="IBM Plex Mono, monospace">not</text>
              <line x1="14" y1="26" x2="46" y2="44" stroke="#FB7185" strokeWidth="1.5" />
              <text x="30" y="61" textAnchor="middle" fill="#FB7185" fontSize="8.5" fontFamily="IBM Plex Mono, monospace">불용어 제거</text>

              <rect x="58" y="22" width="46" height="26" rx="5" fill="#064E3B" stroke="#34D399" />
              <text x="81" y="39" textAnchor="middle" fill="#D1FAE5" fontSize="10" fontFamily="IBM Plex Mono, monospace">good</text>

              <line x1="108" y1="35" x2="136" y2="35" stroke="#94A3B8" strokeWidth="1.5" />

              <rect x="138" y="18" width="62" height="34" rx="6" fill="#065F46" stroke="#34D399" strokeWidth="1.4" />
              <text x="169" y="33" textAnchor="middle" fill="#ECFDF5" fontSize="10.5" fontWeight="700" fontFamily="IBM Plex Mono, monospace">good</text>
              <text x="169" y="45" textAnchor="middle" fill="#6EE7B7" fontSize="8.5" fontFamily="IBM Plex Mono, monospace">극성 반전</text>

              <text x="10" y="92" fill="#94A3B8" fontSize="9" fontFamily="IBM Plex Mono, monospace">
                • &quot;not delayed&quot; → &quot;delayed&quot; 오분류
              </text>
              <text x="10" y="106" fill="#64748B" fontSize="8.5" fontFamily="IBM Plex Mono, monospace">
                • 해결: 부정어 보존 + n-gram / Dense
              </text>
            </svg>
            <p className="mt-2 text-xs text-slate-400 leading-relaxed">
              불용어 목록에 포함된 <span className="font-mono text-slate-200">not, no</span>가 제거되면 부정 문장이 긍정 좌표와 완전히 겹칩니다.
            </p>
          </div>
        </div>
      </div>

      {/* Slide 17: Evolutionary Roadmap Sparse -> Dense Retrieval */}
      <div className="rounded-2xl border border-slate-800 bg-[#111827]/80 p-6">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
          <span className="text-xs font-mono uppercase tracking-wider text-emerald-400">
            Slide 17 · Evolutionary Architecture Roadmap
          </span>
          <span className="text-xs font-mono text-slate-400">Sparse Lexical → Dense Semantic Retrieval</span>
        </div>
        <h3 className="text-lg font-semibold text-slate-100">
          차세대 아키텍처 진화: Sparse TF-IDF에서 Dense Bi-encoder로
        </h3>

        <div className="mt-5 rounded-xl bg-[#0B1120] border border-slate-800/90 p-5 overflow-x-auto">
          <svg
            viewBox="0 0 760 215"
            className="w-full min-w-[640px] h-auto"
            role="img"
            aria-label="현재 Sparse Retrieval 33,297차원 희소 격자에서 미래 Dense Retrieval 768차원 의미 공간으로의 진화 로드맵"
          >
            <defs>
              <marker id="roadmapArrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#34D399" />
              </marker>
            </defs>

            {/* Left Card: Current Sparse Retrieval */}
            <rect x="10" y="12" width="320" height="190" rx="12" fill="#111827" stroke="#334155" strokeWidth="1.2" />
            <text x="26" y="34" fill="#38BDF8" fontSize="10" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
              [현재 · A4-1 구현 완료]
            </text>
            <text x="26" y="54" fill="#F8FAFC" fontSize="14" fontWeight="700" fontFamily="Inter, sans-serif">
              Sparse Retrieval (TF-IDF · BoW)
            </text>

            {/* Sparse mini grid visual */}
            <g transform="translate(26, 68)">
              {Array.from({ length: 4 }).map((_, r) =>
                Array.from({ length: 8 }).map((__, c) => {
                  const hit = (r === 0 && c === 5) || (r === 2 && c === 1) || (r === 3 && c === 6);
                  return (
                    <rect
                      key={`${r}-${c}`}
                      x={c * 14}
                      y={r * 14}
                      width="11"
                      height="11"
                      rx="2"
                      fill={hit ? '#38BDF8' : '#1E293B'}
                    />
                  );
                })
              )}
              <text x="0" y="72" fill="#64748B" fontSize="9.5" fontFamily="IBM Plex Mono, monospace">
                33,297-D 희소 격자
              </text>
            </g>

            {/* Bullet traits */}
            <text x="155" y="82" fill="#CBD5E1" fontSize="10.5" fontFamily="IBM Plex Mono, monospace">• High Lexical Precision</text>
            <text x="155" y="102" fill="#CBD5E1" fontSize="10.5" fontFamily="IBM Plex Mono, monospace">• 0.33ms 역색인 가속</text>
            <text x="155" y="122" fill="#FDA4AF" fontSize="10.5" fontFamily="IBM Plex Mono, monospace">• Context Blindness</text>
            <text x="155" y="142" fill="#FDA4AF" fontSize="10.5" fontFamily="IBM Plex Mono, monospace">• 차원의 저주 · 동의어 직교</text>
            <text x="26" y="186" fill="#94A3B8" fontSize="9.5" fontFamily="IBM Plex Mono, monospace">
              실측: Accuracy 92.48% · Macro-F1 0.9253 · MAE 2.33e-15
            </text>

            {/* Center Transition Arrow */}
            <line x1="342" y1="106" x2="418" y2="106" stroke="#34D399" strokeWidth="2.5" markerEnd="url(#roadmapArrow)" />
            <text x="380" y="92" textAnchor="middle" fill="#6EE7B7" fontSize="9.5" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
              Hybrid / Dense
            </text>
            <text x="380" y="124" textAnchor="middle" fill="#64748B" fontSize="9" fontFamily="IBM Plex Mono, monospace">
              차원 압축 43×
            </text>

            {/* Right Card: Future Dense Retrieval */}
            <rect x="430" y="12" width="320" height="190" rx="12" fill="#0B1F2E" stroke="#34D399" strokeOpacity="0.6" strokeWidth="1.3" />
            <text x="446" y="34" fill="#34D399" fontSize="10" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
              [차세대 확장 · Next Stage]
            </text>
            <text x="446" y="54" fill="#F8FAFC" fontSize="14" fontWeight="700" fontFamily="Inter, sans-serif">
              Dense Retrieval (Bi-encoder)
            </text>

            {/* Dense semantic cluster visual */}
            <g transform="translate(446, 68)">
              <rect x="0" y="0" width="108" height="58" rx="8" fill="#091525" stroke="#1E3A5F" />
              {/* Semantic cluster 1 */}
              <circle cx="30" cy="22" r="14" fill="#38BDF8" fillOpacity="0.16" stroke="#38BDF8" strokeOpacity="0.4" />
              <circle cx="26" cy="20" r="3" fill="#38BDF8" />
              <circle cx="35" cy="25" r="3" fill="#7DD3FC" />
              {/* Semantic cluster 2 */}
              <circle cx="78" cy="36" r="15" fill="#34D399" fillOpacity="0.16" stroke="#34D399" strokeOpacity="0.4" />
              <circle cx="74" cy="33" r="3" fill="#34D399" />
              <circle cx="83" cy="39" r="3" fill="#6EE7B7" />
              <circle cx="78" cy="28" r="2.5" fill="#A7F3D0" />
              <text x="0" y="72" fill="#6EE7B7" fontSize="9.5" fontFamily="IBM Plex Mono, monospace">
                768-D 밀집 의미 공간
              </text>
            </g>

            {/* Bullet traits */}
            <text x="568" y="82" fill="#D1FAE5" fontSize="10.5" fontFamily="IBM Plex Mono, monospace">• Semantic Context Match</text>
            <text x="568" y="102" fill="#D1FAE5" fontSize="10.5" fontFamily="IBM Plex Mono, monospace">• 고정 차원 (768-D)</text>
            <text x="568" y="122" fill="#D1FAE5" fontSize="10.5" fontFamily="IBM Plex Mono, monospace">• 동의어·다의어 왜곡 해소</text>
            <text x="568" y="142" fill="#7DD3FC" fontSize="10.5" fontFamily="IBM Plex Mono, monospace">• BM25 + ANN 하이브리드</text>
            <text x="446" y="186" fill="#94A3B8" fontSize="9.5" fontFamily="IBM Plex Mono, monospace">
              1차 후보군(BM25/역색인) + 2차 의미 재랭킹(Bi-encoder) 결합
            </text>
          </svg>
        </div>

        <div className="mt-4 flex items-center gap-2 text-xs text-slate-400">
          <ShieldCheck className="w-4 h-4 text-emerald-400 shrink-0" />
          <span>
            핵심 결론: 키워드 정확도가 필수인 코드·에러 코드·고유명사 검색은 Sparse(TF-IDF/BM25)가 강점을 유지하므로,
            실무에서는 역색인 Sparse 검색과 Dense 임베딩을 결합한 <strong className="text-slate-200 font-medium">Hybrid Retrieval</strong>이 최적해입니다.
          </span>
        </div>
      </div>
    </div>
  );
};
