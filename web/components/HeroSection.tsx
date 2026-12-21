import { useState } from 'react';
import { ArrowDown, ArrowUpRight } from 'lucide-react';
import { GITHUB_REPO_URL, HERO_METRICS, PPT_PDF_URL, QNA_DOC_URL } from '../data/projectData';

interface VectorPreviewDoc {
  id: string;
  label: string;
  topic: string;
  angleDeg: number; // angle from x-axis in first quadrant (0..90)
  queryAngleDeg: number;
}

const PREVIEW_VECTORS: VectorPreviewDoc[] = [
  { id: 'd1', label: 'D1 (우주 위성)', topic: 'sci.space', angleDeg: 28, queryAngleDeg: 20 },
  { id: 'd2', label: 'D2 (3D 그래픽)', topic: 'comp.graphics', angleDeg: 52, queryAngleDeg: 20 },
  { id: 'd3', label: 'D3 (야구 투수)', topic: 'rec.sport.baseball', angleDeg: 78, queryAngleDeg: 20 },
];

export function HeroSection() {
  const [selectedId, setSelectedId] = useState<string>('d1');
  const active = PREVIEW_VECTORS.find((v) => v.id === selectedId) ?? PREVIEW_VECTORS[0];

  const toRad = (deg: number) => (deg * Math.PI) / 180;
  const deltaDeg = Math.abs(active.angleDeg - active.queryAngleDeg);
  const cosSim = Math.cos(toRad(deltaDeg));

  // SVG unit circle coordinates (origin at 48, 224; radius 168)
  const ox = 48;
  const oy = 224;
  const r = 168;
  const qx = ox + r * Math.cos(toRad(active.queryAngleDeg));
  const qy = oy - r * Math.sin(toRad(active.queryAngleDeg));
  const dx = ox + r * Math.cos(toRad(active.angleDeg));
  const dy = oy - r * Math.sin(toRad(active.angleDeg));

  // Arc between query and selected doc at radius 64
  const ar = 64;
  const a1x = ox + ar * Math.cos(toRad(active.queryAngleDeg));
  const a1y = oy - ar * Math.sin(toRad(active.queryAngleDeg));
  const a2x = ox + ar * Math.cos(toRad(active.angleDeg));
  const a2y = oy - ar * Math.sin(toRad(active.angleDeg));

  return (
    <section id="overview" className="border-b border-slate-800/80 pt-14 pb-16 lg:pt-20 lg:pb-20">
      <div className="mx-auto max-w-[1200px] px-6">
        <div className="grid grid-cols-1 gap-10 lg:grid-cols-12 lg:items-stretch">
          {/* Left: Editorial Headline & Core Narrative */}
          <div className="flex flex-col justify-between lg:col-span-7">
            <div>
              <p className="text-xs font-medium text-slate-400 font-mono tabular-nums">
                <span>Python 3.14.7</span>
                <span aria-hidden="true" className="mx-2 text-slate-600">·</span>
                <span>NumPy 2.5.4</span>
                <span aria-hidden="true" className="mx-2 text-slate-600">·</span>
                <span>scikit-learn 1.9.1</span>
                <span aria-hidden="true" className="mx-2 text-slate-600">·</span>
                <span className="text-sky-400">20 Newsgroups (3,787건)</span>
              </p>

              <h1 className="mt-4 text-3xl font-bold tracking-tight text-slate-50 sm:text-4xl lg:text-[2.75rem] lg:leading-[1.18]">
                A4-1 문서 검색 및 분류 시스템
              </h1>

              <p className="mt-4 max-w-2xl text-lg font-medium text-sky-300/95">
                원하는 내용이 들어있는 문서를 똑똑하게 찾아주는 검색기 만들기
              </p>

              <p className="mt-4 max-w-2xl text-[15px] leading-relaxed text-slate-300">
                텍스트 토큰화, 고정 불용어 제거(<code className="font-mono text-slate-200">a4-1-en-v1</code>),
                Smooth TF-IDF 벡터화, L2 정규화 기반 코사인 유사도 검색, 그리고 LogisticRegression 문서 분류와
                보너스 BM25·역색인까지 NumPy로 직접 구현하고 Scikit-learn 실측 결과와 수치 동치성을 검증한 프로젝트입니다.
              </p>
            </div>

            <div className="mt-8 flex flex-wrap items-center gap-4">
              <a
                href="#simulator"
                className="inline-flex items-center gap-2 whitespace-nowrap shrink-0 rounded-lg bg-sky-500 px-5 py-2.5 text-sm font-semibold text-slate-950 hover:bg-sky-400 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-400 transition-colors"
              >
                <span>2-Phase 파이프라인 시뮬레이터 체험</span>
                <ArrowDown className="h-4 w-4" aria-hidden="true" />
              </a>

              <a
                href={QNA_DOC_URL}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 rounded-lg border border-slate-700 bg-slate-900/70 px-4 py-2.5 text-sm font-medium text-slate-200 hover:border-slate-500 hover:text-white transition-colors"
              >
                <span>기술 Q&amp;A 원문</span>
                <ArrowUpRight className="h-4 w-4 text-slate-400" aria-hidden="true" />
              </a>

              <a
                href={PPT_PDF_URL}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1 whitespace-nowrap shrink-0 px-2 py-2 text-sm font-medium text-slate-400 hover:text-sky-300 transition-colors"
              >
                <span>설계 리뷰 PDF (17p)</span>
                <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
              </a>

              <a
                href={GITHUB_REPO_URL}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1 whitespace-nowrap shrink-0 px-2 py-2 text-sm font-medium text-slate-400 hover:text-sky-300 transition-colors"
              >
                <span>ntt65/A4_1</span>
                <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
              </a>
            </div>
          </div>

          {/* Right: Interactive L2 Unit-Circle Cosine Geometry Diagram */}
          <div className="flex flex-col justify-between rounded-xl border border-slate-800 bg-[#111827] p-6 lg:col-span-5">
            <div className="flex items-center justify-between gap-4">
              <div>
                <h2 className="text-sm font-semibold text-slate-100">L2 단위 벡터 코사인 공간</h2>
                <p className="mt-0.5 text-xs leading-relaxed text-slate-400">
                  벡터 길이를 1로 정규화하면 내적(<code className="font-mono text-slate-300">d̂·q̂</code>)이 곧 두 벡터 사이 각도 <code className="font-mono text-slate-300">cos(θ)</code>가 됩니다. 아래 문서를 눌러 각도가 좁아질수록 유사도가 1에 가까워지는 변화를 확인하세요.
                </p>
              </div>
              <div className="text-right font-mono tabular-nums">
                <div className="text-[11px] text-slate-400">cos(θ) = d̂ · q̂</div>
                <div className="text-lg font-semibold text-emerald-400">{cosSim.toFixed(4)}</div>
              </div>
            </div>

            <div className="my-4 flex items-center justify-center">
              <svg
                viewBox="0 0 280 250"
                className="h-[220px] w-full max-w-[290px]"
                role="img"
                aria-label="L2 정규화된 질의 벡터와 문서 벡터 간의 코사인 유사도 각도 시각화"
              >
                {/* Coordinate grid */}
                <line x1={ox} y1={22} x2={ox} y2={oy} stroke="#334155" strokeWidth="1" />
                <line x1={ox} y1={oy} x2={252} y2={oy} stroke="#334155" strokeWidth="1" />

                {/* Unit circle quarter arc (||x||2 = 1.0) */}
                <path
                  d={`M ${ox} ${oy - r} A ${r} ${r} 0 0 1 ${ox + r} ${oy}`}
                  fill="none"
                  stroke="#1E293B"
                  strokeWidth="1.5"
                  strokeDasharray="4 4"
                />
                <text x={ox + r - 48} y={oy - r + 16} fill="#64748B" fontSize="10" fontFamily="IBM Plex Mono, monospace">
                  ||x̂||₂ = 1.0
                </text>

                {/* Non-selected doc rays */}
                {PREVIEW_VECTORS.filter((v) => v.id !== active.id).map((v) => {
                  const vx = ox + r * Math.cos(toRad(v.angleDeg));
                  const vy = oy - r * Math.sin(toRad(v.angleDeg));
                  return (
                    <g key={v.id} opacity="0.35">
                      <line x1={ox} y1={oy} x2={vx} y2={vy} stroke="#64748B" strokeWidth="1.5" />
                      <circle cx={vx} cy={vy} r="3.5" fill="#64748B" />
                    </g>
                  );
                })}

                {/* Angle arc between query and active document */}
                <path
                  d={`M ${a1x} ${a1y} A ${ar} ${ar} 0 0 0 ${a2x} ${a2y}`}
                  fill="none"
                  stroke="#38BDF8"
                  strokeWidth="1.5"
                  strokeOpacity="0.8"
                />
                <text
                  x={ox + (ar + 16) * Math.cos(toRad((active.queryAngleDeg + active.angleDeg) / 2))}
                  y={oy - (ar + 16) * Math.sin(toRad((active.queryAngleDeg + active.angleDeg) / 2))}
                  fill="#7DD3FC"
                  fontSize="11"
                  fontFamily="IBM Plex Mono, monospace"
                >
                  {deltaDeg}°
                </text>

                {/* Query unit vector */}
                <line x1={ox} y1={oy} x2={qx} y2={qy} stroke="#38BDF8" strokeWidth="2.5" />
                <circle cx={qx} cy={qy} r="4.5" fill="#38BDF8" />
                <text x={qx + 8} y={qy + 4} fill="#38BDF8" fontSize="11" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
                  q̂ (Query)
                </text>

                {/* Active Document unit vector */}
                <line x1={ox} y1={oy} x2={dx} y2={dy} stroke="#34D399" strokeWidth="2.5" />
                <circle cx={dx} cy={dy} r="4.5" fill="#34D399" />
                <text x={dx + 8} y={dy - 4} fill="#34D399" fontSize="11" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
                  d̂ ({active.id.toUpperCase()})
                </text>

                {/* Axis labels */}
                <text x={228} y={oy + 16} fill="#64748B" fontSize="10" fontFamily="IBM Plex Mono, monospace">
                  space
                </text>
                <text x={ox - 34} y={32} fill="#64748B" fontSize="10" fontFamily="IBM Plex Mono, monospace">
                  sport
                </text>
              </svg>
            </div>

            <div className="flex items-center gap-1.5 rounded-lg bg-[#090E1A] p-1">
              {PREVIEW_VECTORS.map((vec) => {
                const isSelected = vec.id === active.id;
                return (
                  <button
                    key={vec.id}
                    type="button"
                    onClick={() => setSelectedId(vec.id)}
                    className={`flex-1 whitespace-nowrap rounded-md px-2.5 py-1.5 text-xs font-medium transition-colors ${
                      isSelected
                        ? 'bg-slate-800 text-slate-100'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    {vec.label}
                  </button>
                );
              })}
            </div>
          </div>
        </div>

        {/* Full-Width 4-Column Empirical KPI Proof Strip */}
        <div className="mt-10 grid grid-cols-1 gap-px overflow-hidden rounded-xl border border-slate-800 bg-slate-800 sm:grid-cols-2 lg:grid-cols-4">
          {HERO_METRICS.map((metric) => (
            <div key={metric.label} className="bg-[#111827] px-5 py-5">
              <div
                className={`font-mono text-2xl font-semibold tracking-tight tabular-nums ${
                  metric.accent === 'emerald' ? 'text-emerald-400' : 'text-sky-400'
                }`}
              >
                {metric.value}
              </div>
              <div className="mt-1.5 text-sm font-medium text-slate-100">{metric.label}</div>
              <div className="mt-1 text-xs text-slate-400 tabular-nums">{metric.detail}</div>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}
