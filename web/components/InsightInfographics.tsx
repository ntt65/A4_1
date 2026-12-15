interface InsightInfographicProps {
  id: string;
}

export function InsightInfographic({ id }: InsightInfographicProps) {
  switch (id) {
    case 'q1':
      return <Q1TokenizationInfographic />;
    case 'q2':
      return <Q2SmoothIdfInfographic />;
    case 'q3':
      return <Q3CosineZeroVectorInfographic />;
    case 'q4':
      return <Q4BowLimitInfographic />;
    case 'q5':
      return <Q5PreprocessFunnelInfographic />;
    case 'bonus':
      return <BonusInvertedIndexInfographic />;
    default:
      return null;
  }
}

/* ========================================================================= */
/* Q1: English Regex/Stopwords vs Korean Whitespace Expansion vs Morpheme    */
/* ========================================================================= */
function Q1TokenizationInfographic() {
  return (
    <div className="rounded-lg border border-slate-800 bg-[#090E1A] p-4">
      <div className="mb-2 flex items-center justify-between text-[11px] font-mono text-slate-400">
        <span>Q1 시각화 · 언어별 토큰화 구조 비교</span>
        <span className="text-sky-400">영어 Regex vs 한국어 교착어 정규화</span>
      </div>
      <svg
        viewBox="0 0 680 235"
        className="w-full h-auto"
        role="img"
        aria-label="영어 정규식 및 불용어 토큰 분해 흐름과 한국어 공백 분리 대비 형태소 어근 추출 비교 다이어그램"
      >
        <defs>
          <marker id="q1-arrow-sky" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
            <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#38BDF8" />
          </marker>
          <marker id="q1-arrow-em" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
            <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#34D399" />
          </marker>
          <marker id="q1-arrow-amb" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
            <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#F59E0B" />
          </marker>
        </defs>

        {/* Left Panel: English */}
        <rect x="8" y="8" width="318" height="219" rx="10" fill="#0F172A" stroke="#1E293B" strokeWidth="1" />
        <text x="22" y="29" fill="#38BDF8" fontSize="11" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
          영어 (English) · (?u)\b\w\w+\b + Stopwords
        </text>

        {/* Raw input box */}
        <rect x="22" y="42" width="290" height="32" rx="6" fill="#090E1A" stroke="#334155" strokeWidth="1" />
        <text x="167" y="62" textAnchor="middle" fill="#E2E8F0" fontSize="12" fontFamily="IBM Plex Mono, monospace">
          "The Space, a 3D_x!"
        </text>

        {/* Down arrows */}
        <line x1="68" y1="74" x2="68" y2="100" stroke="#38BDF8" strokeWidth="1.4" markerEnd="url(#q1-arrow-sky)" />
        <line x1="138" y1="74" x2="138" y2="100" stroke="#38BDF8" strokeWidth="1.4" markerEnd="url(#q1-arrow-sky)" />
        <line x1="202" y1="74" x2="202" y2="100" stroke="#38BDF8" strokeWidth="1.4" markerEnd="url(#q1-arrow-sky)" />
        <line x1="268" y1="74" x2="268" y2="100" stroke="#38BDF8" strokeWidth="1.4" markerEnd="url(#q1-arrow-sky)" />

        {/* 4 token nodes */}
        <rect x="34" y="104" width="66" height="44" rx="6" fill="#3F1D2B" fillOpacity="0.45" stroke="#FB7185" strokeOpacity="0.45" />
        <text x="67" y="122" textAnchor="middle" fill="#FDA4AF" fontSize="11" fontFamily="IBM Plex Mono, monospace" textDecoration="line-through">
          the
        </text>
        <text x="67" y="139" textAnchor="middle" fill="#FDA4AF" fontSize="9.5" fontFamily="Noto Sans KR, sans-serif">
          × 불용어
        </text>

        <rect x="108" y="104" width="60" height="44" rx="6" fill="#064E3B" fillOpacity="0.5" stroke="#34D399" strokeOpacity="0.6" />
        <text x="138" y="122" textAnchor="middle" fill="#6EE7B7" fontSize="11" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
          space
        </text>
        <text x="138" y="139" textAnchor="middle" fill="#34D399" fontSize="9.5" fontFamily="Noto Sans KR, sans-serif">
          ✓ 유지
        </text>

        <rect x="176" y="104" width="52" height="44" rx="6" fill="#1E293B" stroke="#475569" />
        <text x="202" y="122" textAnchor="middle" fill="#94A3B8" fontSize="11" fontFamily="IBM Plex Mono, monospace" textDecoration="line-through">
          a
        </text>
        <text x="202" y="139" textAnchor="middle" fill="#94A3B8" fontSize="9.5" fontFamily="Noto Sans KR, sans-serif">
          × 1글자
        </text>

        <rect x="236" y="104" width="68" height="44" rx="6" fill="#064E3B" fillOpacity="0.5" stroke="#34D399" strokeOpacity="0.6" />
        <text x="270" y="122" textAnchor="middle" fill="#6EE7B7" fontSize="11" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
          3d_x
        </text>
        <text x="270" y="139" textAnchor="middle" fill="#7DD3FC" fontSize="9.5" fontFamily="Noto Sans KR, sans-serif">
          ✓ 숫자·_
        </text>

        {/* Final English Tokens */}
        <line x1="138" y1="148" x2="148" y2="176" stroke="#34D399" strokeWidth="1.4" markerEnd="url(#q1-arrow-em)" />
        <line x1="270" y1="148" x2="215" y2="176" stroke="#34D399" strokeWidth="1.4" markerEnd="url(#q1-arrow-em)" />
        <rect x="64" y="180" width="206" height="32" rx="6" fill="#064E3B" fillOpacity="0.35" stroke="#10B981" strokeOpacity="0.55" />
        <text x="167" y="200" textAnchor="middle" fill="#A7F3D0" fontSize="11.5" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
          ["space", "3d_x"] (2토큰)
        </text>

        {/* Right Panel: Korean */}
        <rect x="338" y="8" width="334" height="219" rx="10" fill="#0F172A" stroke="#1E293B" strokeWidth="1" />
        <text x="352" y="29" fill="#34D399" fontSize="11" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
          한국어 (Korean) · 공백 분리 vs 형태소 어근 추출
        </text>

        {/* Top Track: Whitespace Expansion */}
        <text x="352" y="51" fill="#FBBF24" fontSize="10" fontWeight="600" fontFamily="Noto Sans KR, sans-serif">
          ① 단순 공백 분리 (조사 미분리 → 어휘 3개로 팽창)
        </text>
        <rect x="352" y="59" width="66" height="28" rx="5" fill="#451A03" fillOpacity="0.45" stroke="#F59E0B" strokeOpacity="0.55" />
        <text x="385" y="77" textAnchor="middle" fill="#FDE68A" fontSize="11" fontFamily="Noto Sans KR, sans-serif">학교</text>

        <rect x="426" y="59" width="66" height="28" rx="5" fill="#451A03" fillOpacity="0.45" stroke="#F59E0B" strokeOpacity="0.55" />
        <text x="459" y="77" textAnchor="middle" fill="#FDE68A" fontSize="11" fontFamily="Noto Sans KR, sans-serif">학교에</text>

        <rect x="500" y="59" width="76" height="28" rx="5" fill="#451A03" fillOpacity="0.45" stroke="#F59E0B" strokeOpacity="0.55" />
        <text x="538" y="77" textAnchor="middle" fill="#FDE68A" fontSize="11" fontFamily="Noto Sans KR, sans-serif">학교에서</text>

        <line x1="578" y1="73" x2="594" y2="73" stroke="#F59E0B" strokeWidth="1.4" markerEnd="url(#q1-arrow-amb)" />
        <rect x="598" y="59" width="62" height="28" rx="5" fill="#090E1A" stroke="#F59E0B" strokeOpacity="0.5" />
        <text x="629" y="77" textAnchor="middle" fill="#FBBF24" fontSize="10.5" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
          |V| = 3
        </text>

        {/* Divider */}
        <line x1="352" y1="103" x2="658" y2="103" stroke="#1E293B" strokeDasharray="3 3" />

        {/* Bottom Track: Morpheme Stem Consolidation */}
        <text x="352" y="122" fill="#34D399" fontSize="10" fontWeight="600" fontFamily="Noto Sans KR, sans-serif">
          ② 형태소 어근 추출 (조사 분리 → 공통 어근 1개로 통합)
        </text>

        <rect x="352" y="132" width="114" height="24" rx="5" fill="#090E1A" stroke="#334155" />
        <text x="409" y="148" textAnchor="middle" fill="#CBD5E1" fontSize="10.5" fontFamily="Noto Sans KR, sans-serif">
          학교 (원형)
        </text>
        <rect x="352" y="162" width="114" height="24" rx="5" fill="#090E1A" stroke="#334155" />
        <text x="409" y="178" textAnchor="middle" fill="#CBD5E1" fontSize="10.5" fontFamily="Noto Sans KR, sans-serif">
          학교 + <tspan fill="#F87171" textDecoration="line-through">에</tspan>
        </text>
        <rect x="352" y="192" width="114" height="24" rx="5" fill="#090E1A" stroke="#334155" />
        <text x="409" y="208" textAnchor="middle" fill="#CBD5E1" fontSize="10.5" fontFamily="Noto Sans KR, sans-serif">
          학교 + <tspan fill="#F87171" textDecoration="line-through">에서</tspan>
        </text>

        {/* Converging arrows */}
        <path d="M 466 144 C 495 144, 495 174, 524 174" fill="none" stroke="#34D399" strokeWidth="1.5" markerEnd="url(#q1-arrow-em)" />
        <line x1="466" y1="174" x2="524" y2="174" stroke="#34D399" strokeWidth="1.5" markerEnd="url(#q1-arrow-em)" />
        <path d="M 466 204 C 495 204, 495 174, 524 174" fill="none" stroke="#34D399" strokeWidth="1.5" markerEnd="url(#q1-arrow-em)" />

        {/* Single Unified Root */}
        <rect x="528" y="146" width="132" height="56" rx="8" fill="#064E3B" fillOpacity="0.45" stroke="#10B981" strokeWidth="1.3" />
        <text x="594" y="169" textAnchor="middle" fill="#6EE7B7" fontSize="14" fontWeight="700" fontFamily="Noto Sans KR, sans-serif">
          학교
        </text>
        <text x="594" y="189" textAnchor="middle" fill="#A7F3D0" fontSize="10" fontFamily="IBM Plex Mono, monospace">
          |V| = 1 · OOV ↓
        </text>
      </svg>
    </div>
  );
}

/* ========================================================================= */
/* Q2: Smooth IDF Curve (N=5) + sklearn Error Precision Gauge (2.33e-15)     */
/* ========================================================================= */
function Q2SmoothIdfInfographic() {
  // Exact Smooth IDF for N = 5, df = 1..5: ln((1+5)/(1+df)) + 1
  const points = [
    { df: 1, idf: Math.log(6 / 2) + 1 }, // 2.0986
    { df: 2, idf: Math.log(6 / 3) + 1 }, // 1.6931
    { df: 3, idf: Math.log(6 / 4) + 1 }, // 1.4055
    { df: 4, idf: Math.log(6 / 5) + 1 }, // 1.1823
    { df: 5, idf: Math.log(6 / 6) + 1 }, // 1.0000
  ];
  const mapX = (df: number) => 58 + ((df - 1) / 4) * 260;
  const mapY = (idf: number) => 185 - ((idf - 0.8) / 1.5) * 135;

  const polyline = points.map((p) => `${mapX(p.df).toFixed(1)},${mapY(p.idf).toFixed(1)}`).join(' ');

  return (
    <div className="rounded-lg border border-slate-800 bg-[#090E1A] p-4">
      <div className="mb-2 flex items-center justify-between text-[11px] font-mono text-slate-400">
        <span>Q2 시각화 · Smooth IDF 완만화 곡선 (N=5) &amp; 수치 동치성 게이지</span>
        <span className="text-emerald-400">sklearn 오차 2.33e-15 (PASS)</span>
      </div>
      <svg
        viewBox="0 0 680 230"
        className="w-full h-auto"
        role="img"
        aria-label="문서 빈도 증가에 따른 Smooth IDF 완만화 곡선과 sklearn 대비 최대 오차 2.33e-15 정밀도 게이지"
      >
        {/* Left panel: Smooth IDF Curve */}
        <rect x="8" y="8" width="352" height="214" rx="10" fill="#0F172A" stroke="#1E293B" />
        <text x="24" y="29" fill="#38BDF8" fontSize="11" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
          Smooth IDF(t) = ln((1+5)/(1+df)) + 1
        </text>

        {/* Grid & Axes */}
        {[1.0, 1.5, 2.0].map((v) => {
          const y = mapY(v);
          return (
            <g key={v}>
              <line x1="58" y1={y} x2="328" y2={y} stroke="#1E293B" strokeDasharray="3 3" />
              <text x="50" y={y + 3.5} textAnchor="end" fill="#64748B" fontSize="9.5" fontFamily="IBM Plex Mono, monospace">
                {v.toFixed(1)}
              </text>
            </g>
          );
        })}
        <line x1="58" y1="45" x2="58" y2="188" stroke="#475569" strokeWidth="1.2" />
        <line x1="58" y1="188" x2="334" y2="188" stroke="#475569" strokeWidth="1.2" />

        {/* Baseline IDF = 1.0 highlight */}
        <line x1="58" y1={mapY(1.0)} x2="328" y2={mapY(1.0)} stroke="#10B981" strokeOpacity="0.35" strokeDasharray="4 3" />

        {/* Curve */}
        <polyline fill="none" stroke="#38BDF8" strokeWidth="2.4" points={polyline} />

        {/* Data points */}
        {points.map((p) => {
          const cx = mapX(p.df);
          const cy = mapY(p.idf);
          return (
            <g key={p.df}>
              <circle cx={cx} cy={cy} r="4.2" fill="#090E1A" stroke="#38BDF8" strokeWidth="2.2" />
              <text
                x={cx}
                y={cy - 10}
                textAnchor="middle"
                fill="#E0F2FE"
                fontSize="9.5"
                fontWeight="600"
                fontFamily="IBM Plex Mono, monospace"
              >
                {p.idf.toFixed(2)}
              </text>
              <text x={cx} y="204" textAnchor="middle" fill="#94A3B8" fontSize="10" fontFamily="IBM Plex Mono, monospace">
                df={p.df}
              </text>
            </g>
          );
        })}
        <text x="318" y={mapY(1.0) + 14} textAnchor="end" fill="#34D399" fontSize="9.5" fontFamily="Noto Sans KR, sans-serif">
          +1 하한 유지 (0 방지)
        </text>

        {/* Right panel: Precision Log-Scale Gauge */}
        <rect x="372" y="8" width="300" height="214" rx="10" fill="#0F172A" stroke="#1E293B" />
        <text x="388" y="29" fill="#34D399" fontSize="11" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
          sklearn 대비 수치 오차 게이지 (Log10)
        </text>
        <text x="388" y="46" fill="#94A3B8" fontSize="10" fontFamily="Noto Sans KR, sans-serif">
          허용 기준(1e-6)보다 약 4억 배 더 정밀한 float64 동치성
        </text>

        {/* Log scale bar: 10^0 (x=392) -> 10^-16 (x=652) */}
        <defs>
          <linearGradient id="q2-gauge-grad" x1="0%" y1="0%" x2="100%" y2="0%">
            <stop offset="0%" stopColor="#F43F5E" stopOpacity="0.65" />
            <stop offset="38%" stopColor="#F59E0B" stopOpacity="0.65" />
            <stop offset="40%" stopColor="#10B981" stopOpacity="0.7" />
            <stop offset="100%" stopColor="#38BDF8" stopOpacity="0.85" />
          </linearGradient>
        </defs>
        <rect x="392" y="92" width="260" height="14" rx="7" fill="url(#q2-gauge-grad)" />

        {/* Ticks: 1e0, 1e-6 (threshold), 1e-12, 1e-16 */}
        {[
          { label: '1e0', exp: 0 },
          { label: '1e-6 (기준)', exp: 6 },
          { label: '1e-12', exp: 12 },
          { label: '1e-16', exp: 16 },
        ].map((tick) => {
          const x = 392 + (tick.exp / 16) * 260;
          const isThresh = tick.exp === 6;
          return (
            <g key={tick.label}>
              <line
                x1={x}
                y1={isThresh ? 78 : 90}
                x2={x}
                y2={112}
                stroke={isThresh ? '#FBBF24' : '#64748B'}
                strokeWidth={isThresh ? 2 : 1}
              />
              <text
                x={x}
                y={isThresh ? 72 : 126}
                textAnchor="middle"
                fill={isThresh ? '#FBBF24' : '#94A3B8'}
                fontSize="9.5"
                fontWeight={isThresh ? '600' : '400'}
                fontFamily="IBM Plex Mono, monospace"
              >
                {tick.label}
              </text>
            </g>
          );
        })}

        {/* Actual Train Max Error Marker: 2.33e-15 -> exp ≈ 14.63 */}
        {(() => {
          const trainX = 392 + (14.63 / 16) * 260;
          return (
            <g>
              <polygon points={`${trainX},110 ${trainX - 5},120 ${trainX + 5},120`} fill="#34D399" />
              <line x1={trainX} y1="86" x2={trainX} y2="112" stroke="#34D399" strokeWidth="2.2" />
            </g>
          );
        })()}

        {/* Numeric Proof Readout Cards inside SVG */}
        <rect x="388" y="142" width="128" height="64" rx="6" fill="#090E1A" stroke="#1E293B" />
        <text x="398" y="160" fill="#94A3B8" fontSize="9.5" fontFamily="Noto Sans KR, sans-serif">
          Train 최대 오차 (3,029건)
        </text>
        <text x="398" y="180" fill="#34D399" fontSize="13" fontWeight="700" fontFamily="IBM Plex Mono, monospace">
          2.3315e-15
        </text>
        <text x="398" y="196" fill="#64748B" fontSize="9" fontFamily="IBM Plex Mono, monospace">
          PASS (&lt; 1e-6)
        </text>

        <rect x="526" y="142" width="130" height="64" rx="6" fill="#090E1A" stroke="#1E293B" />
        <text x="536" y="160" fill="#94A3B8" fontSize="9.5" fontFamily="Noto Sans KR, sans-serif">
          Test / Query 오차
        </text>
        <text x="536" y="180" fill="#38BDF8" fontSize="13" fontWeight="700" fontFamily="IBM Plex Mono, monospace">
          8.33e-16
        </text>
        <text x="536" y="196" fill="#64748B" fontSize="9" fontFamily="IBM Plex Mono, monospace">
          IDF &amp; Query: 0.0
        </text>
      </svg>
    </div>
  );
}

/* ========================================================================= */
/* Q3: Cosine Angle Geometry + Zero-Vector (0,0) Exception Flowchart         */
/* ========================================================================= */
function Q3CosineZeroVectorInfographic() {
  const ox = 64;
  const oy = 188;
  const r = 132;
  const d1Angle = (28 * Math.PI) / 180;
  const d1x = ox + r * Math.cos(d1Angle);
  const d1y = oy - r * Math.sin(d1Angle);

  return (
    <div className="rounded-lg border border-slate-800 bg-[#090E1A] p-4">
      <div className="mb-2 flex items-center justify-between text-[11px] font-mono text-slate-400">
        <span>Q3 시각화 · 직교 좌표계 코사인 각도(θ) &amp; 영벡터 예외 분기</span>
        <span className="text-sky-400">||q||₂ = 0 → NaN 방지</span>
      </div>
      <svg
        viewBox="0 0 680 225"
        className="w-full h-auto"
        role="img"
        aria-label="단위 원 코사인 유사도 각도와 OOV 또는 빈 질의 시 원점 영벡터 예외 처리 분기 도식"
      >
        <defs>
          <marker id="q3-arr-sky" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
            <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#38BDF8" />
          </marker>
          <marker id="q3-arr-em" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
            <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#34D399" />
          </marker>
          <marker id="q3-arr-rose" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
            <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#FB7185" />
          </marker>
        </defs>

        {/* Left: 2D/3D-hinted Orthogonal Coordinate Plane */}
        <rect x="8" y="8" width="318" height="209" rx="10" fill="#0F172A" stroke="#1E293B" />
        <text x="22" y="28" fill="#38BDF8" fontSize="11" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
          단위 벡터 내적 각도 (cos θ = d̂ · q̂)
        </text>

        {/* Subtle 3D z-axis depth cue */}
        <line x1={ox} y1={oy} x2={ox - 34} y2={oy + 20} stroke="#334155" strokeWidth="1" strokeDasharray="3 3" />
        {/* Main Axes */}
        <line x1={ox} y1={oy} x2={ox + 166} y2={oy} stroke="#475569" strokeWidth="1.2" />
        <line x1={ox} y1={oy} x2={ox} y2={42} stroke="#475569" strokeWidth="1.2" />

        {/* Quarter Unit Circle */}
        <path
          d={`M ${ox} ${oy - r} A ${r} ${r} 0 0 1 ${ox + r} ${oy}`}
          fill="none"
          stroke="#334155"
          strokeWidth="1.2"
          strokeDasharray="4 4"
        />

        {/* Sector fill for theta = 28° */}
        <path
          d={`M ${ox} ${oy} L ${ox + 56} ${oy} A 56 56 0 0 0 ${(ox + 56 * Math.cos(d1Angle)).toFixed(1)} ${(oy - 56 * Math.sin(d1Angle)).toFixed(1)} Z`}
          fill="#38BDF8"
          fillOpacity="0.16"
        />
        <text x={ox + 64} y={oy - 12} fill="#7DD3FC" fontSize="10" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
          θ=28°
        </text>

        {/* Query vector along 0° */}
        <line x1={ox} y1={oy} x2={ox + r} y2={oy} stroke="#38BDF8" strokeWidth="2.5" markerEnd="url(#q3-arr-sky)" />
        <text x={ox + r + 8} y={oy + 4} fill="#38BDF8" fontSize="10.5" fontWeight="700" fontFamily="IBM Plex Mono, monospace">
          q̂ (0°)
        </text>

        {/* Aligned doc d1 */}
        <line x1={ox} y1={oy} x2={d1x} y2={d1y} stroke="#34D399" strokeWidth="2.5" markerEnd="url(#q3-arr-em)" />
        <text x={d1x + 6} y={d1y - 4} fill="#34D399" fontSize="10" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
          d̂1 (cos=0.88)
        </text>

        {/* Orthogonal doc d2 at 90° */}
        <line x1={ox} y1={oy} x2={ox} y2={oy - r} stroke="#94A3B8" strokeWidth="2" strokeDasharray="5 3" />
        <circle cx={ox} cy={oy - r} r="3.5" fill="#94A3B8" />
        <text x={ox + 8} y={oy - r + 4} fill="#CBD5E1" fontSize="10" fontFamily="IBM Plex Mono, monospace">
          d̂2 (90° 직교 · cos=0.0)
        </text>

        {/* Origin Zero Vector dot */}
        <circle cx={ox} cy={oy} r="5" fill="#FB7185" fillOpacity="0.25" stroke="#FB7185" strokeWidth="1.6" />
        <text x={ox - 42} y={oy + 14} fill="#FDA4AF" fontSize="9.5" fontFamily="IBM Plex Mono, monospace">
          (0,0) 영벡터
        </text>

        {/* Right: Zero-Vector Exception Branching Flowchart */}
        <rect x="338" y="8" width="334" height="209" rx="10" fill="#0F172A" stroke="#1E293B" />
        <text x="352" y="28" fill="#34D399" fontSize="11" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
          OOV / 빈 질의 영벡터 예외 처리 분기
        </text>

        {/* Decision Diamond-like Box */}
        <rect x="352" y="48" width="118" height="44" rx="6" fill="#090E1A" stroke="#38BDF8" strokeWidth="1.2" />
        <text x="411" y="67" textAnchor="middle" fill="#E0F2FE" fontSize="10.5" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
          노름 검사
        </text>
        <text x="411" y="82" textAnchor="middle" fill="#7DD3FC" fontSize="10" fontFamily="IBM Plex Mono, monospace">
          ||q||₂ == 0 ?
        </text>

        {/* Branch 1: Normal (> 0) */}
        <path d="M 470 60 L 512 60" fill="none" stroke="#34D399" strokeWidth="1.5" markerEnd="url(#q3-arr-em)" />
        <text x="491" y="54" textAnchor="middle" fill="#34D399" fontSize="9" fontFamily="IBM Plex Mono, monospace">No</text>
        <rect x="516" y="40" width="144" height="46" rx="6" fill="#064E3B" fillOpacity="0.4" stroke="#10B981" strokeOpacity="0.55" />
        <text x="588" y="59" textAnchor="middle" fill="#A7F3D0" fontSize="10.5" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
          q̂ = q / ||q||₂
        </text>
        <text x="588" y="75" textAnchor="middle" fill="#6EE7B7" fontSize="9.5" fontFamily="Noto Sans KR, sans-serif">
          내적 D̂ @ q̂ → Top-K
        </text>

        {/* Branch 2: Zero Vector (== 0) */}
        <path d="M 411 92 L 411 136 L 512 136" fill="none" stroke="#FB7185" strokeWidth="1.5" markerEnd="url(#q3-arr-rose)" />
        <text x="462" y="130" textAnchor="middle" fill="#FDA4AF" fontSize="9" fontFamily="IBM Plex Mono, monospace">
          Yes (빈 질의 / OOV)
        </text>
        <rect x="516" y="110" width="144" height="58" rx="6" fill="#4C0519" fillOpacity="0.45" stroke="#FB7185" strokeOpacity="0.6" />
        <text x="588" y="130" textAnchor="middle" fill="#FECDD3" fontSize="10.5" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
          0/0 나눗셈 차단
        </text>
        <text x="588" y="146" textAnchor="middle" fill="#FDA4AF" fontSize="9.5" fontFamily="Noto Sans KR, sans-serif">
          원점 영벡터 (0,0) 유지
        </text>
        <text x="588" y="160" textAnchor="middle" fill="#FDA4AF" fontSize="9.5" fontFamily="IBM Plex Mono, monospace">
          return [] (0건)
        </text>

        {/* Bottom footnote */}
        <text x="352" y="198" fill="#94A3B8" fontSize="9.5" fontFamily="Noto Sans KR, sans-serif">
          * 0점 이하 문서는 제외 · 동점 시 Train Doc ID 오름차순 정렬
        </text>
      </svg>
    </div>
  );
}

/* ========================================================================= */
/* Q4: Negation Overlap ("not delayed") + Test #3 & #25 Intercept Bias Bars  */
/* ========================================================================= */
function Q4BowLimitInfographic() {
  // Exact values: Test #3 (word=-0.2337, intercept=+0.2461, delta=+0.0123), Test #25 (word=-0.1325, intercept=+0.2461, delta=+0.1136)
  const zeroX = 492;
  const scale = 340; // pixels per 1.0 unit

  return (
    <div className="rounded-lg border border-slate-800 bg-[#090E1A] p-4">
      <div className="mb-2 flex items-center justify-between text-[11px] font-mono text-slate-400">
        <span>Q4 시각화 · 부정어 손실 벡터 중첩 &amp; Test #3·#25 절편 편향 우세</span>
        <span className="text-amber-400">BoW 문맥 한계 실측</span>
      </div>
      <svg
        viewBox="0 0 680 225"
        className="w-full h-auto"
        role="img"
        aria-label="부정어 탈락으로 긍정과 부정 문장이 동일 벡터로 중첩되는 현상과 Test ID 3, 25의 절편 편향 우세 비교 막대 차트"
      >
        <defs>
          <marker id="q4-arr-amb" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
            <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#F59E0B" />
          </marker>
        </defs>

        {/* Left: Negation Loss Vector Collision */}
        <rect x="8" y="8" width="318" height="209" rx="10" fill="#0F172A" stroke="#1E293B" />
        <text x="22" y="28" fill="#FBBF24" fontSize="11" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
          부정어 탈락 → 반대 의미 문장의 벡터 중첩
        </text>

        <rect x="22" y="48" width="142" height="44" rx="6" fill="#090E1A" stroke="#334155" />
        <text x="93" y="66" textAnchor="middle" fill="#E2E8F0" fontSize="10.5" fontFamily="IBM Plex Mono, monospace">
          "is delayed"
        </text>
        <text x="93" y="82" textAnchor="middle" fill="#94A3B8" fontSize="9.5" fontFamily="Noto Sans KR, sans-serif">
          지연됨 (긍정)
        </text>

        <rect x="22" y="122" width="142" height="48" rx="6" fill="#451A03" fillOpacity="0.35" stroke="#F59E0B" strokeOpacity="0.55" />
        <text x="93" y="140" textAnchor="middle" fill="#FDE68A" fontSize="10.5" fontFamily="IBM Plex Mono, monospace">
          "is <tspan fill="#FB7185" textDecoration="line-through">not</tspan> delayed"
        </text>
        <text x="93" y="158" textAnchor="middle" fill="#FBBF24" fontSize="9.5" fontFamily="Noto Sans KR, sans-serif">
          지연 안 됨 (⚠ not 제거)
        </text>

        {/* Converging Arrows to Identical Point */}
        <path d="M 164 70 C 194 70, 194 108, 222 108" fill="none" stroke="#F59E0B" strokeWidth="1.6" markerEnd="url(#q4-arr-amb)" />
        <path d="M 164 146 C 194 146, 194 108, 222 108" fill="none" stroke="#F59E0B" strokeWidth="1.6" markerEnd="url(#q4-arr-amb)" />

        {/* Same Vector Coordinate Box */}
        <rect x="226" y="76" width="88" height="64" rx="8" fill="#4C0519" fillOpacity="0.4" stroke="#FB7185" strokeWidth="1.3" />
        <circle cx="270" cy="97" r="5" fill="#FB7185" />
        <text x="270" y="116" textAnchor="middle" fill="#FECDD3" fontSize="10.5" fontWeight="700" fontFamily="IBM Plex Mono, monospace">
          ["delayed"]
        </text>
        <text x="270" y="131" textAnchor="middle" fill="#FDA4AF" fontSize="9" fontFamily="Noto Sans KR, sans-serif">
          완전 동일 좌표
        </text>

        <text x="22" y="200" fill="#94A3B8" fontSize="9.5" fontFamily="Noto Sans KR, sans-serif">
          * cos(v₁, v₂) = 1.0000 · 어순·부정어 구분 불가
        </text>

        {/* Right: Test #3 & #25 Intercept Dominance Diverging Bars */}
        <rect x="338" y="8" width="334" height="209" rx="10" fill="#0F172A" stroke="#1E293B" />
        <text x="352" y="28" fill="#FB7185" fontSize="11" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
          Test #3 · #25 절편(Intercept) 편향 우세
        </text>
        <text x="352" y="44" fill="#94A3B8" fontSize="9.5" fontFamily="Noto Sans KR, sans-serif">
          ← 실제 정답(mideast) 지지 (−) &nbsp;|&nbsp; 오판(space) 지지 (+) →
        </text>

        {/* Zero center line */}
        <line x1={zeroX} y1="56" x2={zeroX} y2="188" stroke="#64748B" strokeWidth="1.3" />
        <text x={zeroX} y="202" textAnchor="middle" fill="#94A3B8" fontSize="9.5" fontFamily="IBM Plex Mono, monospace">
          0.00
        </text>

        {/* Case #3 */}
        <text x="352" y="75" fill="#E2E8F0" fontSize="10.5" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
          Test #3
        </text>
        {/* Word net = -0.2337 */}
        <rect x={zeroX - 0.2337 * scale} y="64" width={0.2337 * scale} height="14" rx="3" fill="#10B981" fillOpacity="0.85" />
        <text x={zeroX - 0.2337 * scale - 4} y="75" textAnchor="end" fill="#6EE7B7" fontSize="9" fontFamily="IBM Plex Mono, monospace">
          −0.234
        </text>
        {/* Intercept = +0.2461 */}
        <rect x={zeroX} y="82" width={0.2461 * scale} height="14" rx="3" fill="#F59E0B" fillOpacity="0.9" />
        <text x={zeroX + 0.2461 * scale + 5} y="93" fill="#FDE68A" fontSize="9" fontFamily="IBM Plex Mono, monospace">
          +0.246 (절편)
        </text>
        <text x="352" y="108" fill="#FDA4AF" fontSize="9.5" fontFamily="IBM Plex Mono, monospace">
          합산 Δ = +0.0123 → 오분류
        </text>

        {/* Case #25 */}
        <text x="352" y="141" fill="#E2E8F0" fontSize="10.5" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
          Test #25
        </text>
        {/* Word net = -0.1325 */}
        <rect x={zeroX - 0.1325 * scale} y="130" width={0.1325 * scale} height="14" rx="3" fill="#10B981" fillOpacity="0.85" />
        <text x={zeroX - 0.1325 * scale - 4} y="141" textAnchor="end" fill="#6EE7B7" fontSize="9" fontFamily="IBM Plex Mono, monospace">
          −0.133
        </text>
        {/* Intercept = +0.2461 */}
        <rect x={zeroX} y="148" width={0.2461 * scale} height="14" rx="3" fill="#F59E0B" fillOpacity="0.9" />
        <text x={zeroX + 0.2461 * scale + 5} y="159" fill="#FDE68A" fontSize="9" fontFamily="IBM Plex Mono, monospace">
          +0.246 (절편)
        </text>
        <text x="352" y="174" fill="#FDA4AF" fontSize="9.5" fontFamily="IBM Plex Mono, monospace">
          합산 Δ = +0.1136 → 오분류
        </text>
      </svg>
    </div>
  );
}

/* ========================================================================= */
/* Q5: Data Compression Funnel (Raw -> Regex -> 123 Stopwords -> 33,297)     */
/* ========================================================================= */
function Q5PreprocessFunnelInfographic() {
  const stages = [
    { x: 16, w: 112, h: 120, title: '원본 코퍼스', metric: '3,894건', sub: '헤더·인용 포함', color: '#475569' },
    { x: 148, w: 112, h: 102, title: '정제 & 마스킹', metric: '3,787건', sub: '빈 문서 107 제외', color: '#0284C7' },
    { x: 280, w: 112, h: 86, title: '소문자·정규식', metric: '\\b\\w\\w+\\b', sub: '1글자·기호 탈락', color: '#0EA5E9' },
    { x: 412, w: 112, h: 72, title: '불용어 제거', metric: '−123개', sub: 'a4-1-en-v1', color: '#F59E0B' },
    { x: 544, w: 120, h: 60, title: 'Train 어휘 사전', metric: '33,297개', sub: '고정 피처 완성', color: '#10B981' },
  ];

  const cy = 112;

  return (
    <div className="rounded-lg border border-slate-800 bg-[#090E1A] p-4">
      <div className="mb-2 flex items-center justify-between text-[11px] font-mono text-slate-400">
        <span>Q5 시각화 · 전처리 데이터 압축 깔때기 (Data Funnel)</span>
        <span className="text-emerald-400">Train 3,029건 → 33,297차원 고정</span>
      </div>
      <svg
        viewBox="0 0 680 198"
        className="w-full h-auto"
        role="img"
        aria-label="원본 텍스트에서 정제, 정규식 필터, 123개 불용어 제거를 거쳐 33,297개 어휘로 압축되는 전처리 깔때기 다이어그램"
      >
        {/* Connecting trapezoids between stages */}
        {stages.slice(0, -1).map((s, idx) => {
          const next = stages[idx + 1];
          const x1 = s.x + s.w;
          const x2 = next.x;
          const y1Top = cy - s.h / 2;
          const y1Bot = cy + s.h / 2;
          const y2Top = cy - next.h / 2;
          const y2Bot = cy + next.h / 2;
          return (
            <polygon
              key={`funnel-conn-${idx}`}
              points={`${x1},${y1Top} ${x2},${y2Top} ${x2},${y2Bot} ${x1},${y1Bot}`}
              fill={next.color}
              fillOpacity="0.16"
            />
          );
        })}

        {/* Funnel stage blocks */}
        {stages.map((s, idx) => {
          const yTop = cy - s.h / 2;
          return (
            <g key={s.title}>
              <text
                x={s.x + s.w / 2}
                y="26"
                textAnchor="middle"
                fill="#94A3B8"
                fontSize="10"
                fontWeight="600"
                fontFamily="IBM Plex Mono, monospace"
              >
                0{idx + 1}
              </text>
              <rect
                x={s.x}
                y={yTop}
                width={s.w}
                height={s.h}
                rx="8"
                fill="#0F172A"
                stroke={s.color}
                strokeWidth="1.5"
              />
              <text
                x={s.x + s.w / 2}
                y={cy - 8}
                textAnchor="middle"
                fill="#E2E8F0"
                fontSize="10.5"
                fontWeight="600"
                fontFamily="Noto Sans KR, sans-serif"
              >
                {s.title}
              </text>
              <text
                x={s.x + s.w / 2}
                y={cy + 12}
                textAnchor="middle"
                fill={s.color === '#475569' ? '#CBD5E1' : s.color}
                fontSize="12"
                fontWeight="700"
                fontFamily="IBM Plex Mono, monospace"
              >
                {s.metric}
              </text>
              <text
                x={s.x + s.w / 2}
                y="186"
                textAnchor="middle"
                fill="#94A3B8"
                fontSize="9.5"
                fontFamily="Noto Sans KR, sans-serif"
              >
                {s.sub}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

/* ========================================================================= */
/* Bonus: Dense Matrix Scan (24.07ms) vs Inverted Index Jump (0.33ms, 73.3x) */
/* ========================================================================= */
function BonusInvertedIndexInfographic() {
  return (
    <div className="rounded-lg border border-slate-800 bg-[#090E1A] p-4">
      <div className="mb-2 flex items-center justify-between text-[11px] font-mono text-slate-400">
        <span>Bonus 시각화 · Dense 전체 스캔 vs 역색인 포스팅 점프 탐색</span>
        <span className="text-emerald-400">24.07ms → 0.33ms (73.3× 가속)</span>
      </div>
      <svg
        viewBox="0 0 680 220"
        className="w-full h-auto"
        role="img"
        aria-label="Dense 전체 행렬 스캔 24.07ms와 역색인 포스팅 리스트 점프 탐색 0.33ms의 73.3배 가속 비교 도식"
      >
        <defs>
          <marker id="bn-arr-em" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
            <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#34D399" />
          </marker>
          <marker id="bn-arr-sl" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
            <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#94A3B8" />
          </marker>
        </defs>

        {/* Top Track: Dense Full Scan */}
        <rect x="8" y="8" width="664" height="94" rx="10" fill="#0F172A" stroke="#1E293B" />
        <text x="22" y="28" fill="#94A3B8" fontSize="11" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
          ① Dense 행렬 전체 스캔 · O(N × |V|) = 3,029 × 33,297 전체 원소 순회
        </text>

        {/* Dense 4x12 matrix grid (mostly zeros scanned) */}
        {Array.from({ length: 3 }).map((_, r) =>
          Array.from({ length: 14 }).map((__, c) => {
            const isHit = (r === 0 && (c === 2 || c === 9)) || (r === 2 && c === 5);
            return (
              <rect
                key={`dense-${r}-${c}`}
                x={22 + c * 28}
                y={38 + r * 17}
                width="24"
                height="13"
                rx="2"
                fill={isHit ? '#38BDF8' : '#1E293B'}
                fillOpacity={isHit ? 0.5 : 0.9}
                stroke="#334155"
                strokeWidth="0.6"
              />
            );
          })
        )}
        <line x1="422" y1="62" x2="462" y2="62" stroke="#94A3B8" strokeWidth="1.5" markerEnd="url(#bn-arr-sl)" />
        <rect x="468" y="38" width="188" height="48" rx="6" fill="#090E1A" stroke="#475569" />
        <text x="562" y="58" textAnchor="middle" fill="#CBD5E1" fontSize="14" fontWeight="700" fontFamily="IBM Plex Mono, monospace">
          24.0746 ms
        </text>
        <text x="562" y="75" textAnchor="middle" fill="#64748B" fontSize="9.5" fontFamily="Noto Sans KR, sans-serif">
          99% 이상인 0 원소까지 모두 계산
        </text>

        {/* Bottom Track: Inverted Index Jump */}
        <rect x="8" y="114" width="664" height="98" rx="10" fill="#064E3B" fillOpacity="0.18" stroke="#10B981" strokeOpacity="0.45" />
        <text x="22" y="135" fill="#34D399" fontSize="11" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
          ② 역색인 (Inverted Index) 포스팅 리스트 점프 탐색 · 매칭 문서만 누적
        </text>

        {/* Query terms */}
        <rect x="22" y="148" width="76" height="22" rx="4" fill="#090E1A" stroke="#38BDF8" />
        <text x="60" y="163" textAnchor="middle" fill="#7DD3FC" fontSize="10.5" fontFamily="IBM Plex Mono, monospace">
          "space"
        </text>
        <rect x="22" y="176" width="76" height="22" rx="4" fill="#090E1A" stroke="#38BDF8" />
        <text x="60" y="191" textAnchor="middle" fill="#7DD3FC" fontSize="10.5" fontFamily="IBM Plex Mono, monospace">
          "orbit"
        </text>

        {/* Jump Arrows */}
        <line x1="98" y1="159" x2="144" y2="159" stroke="#34D399" strokeWidth="1.6" markerEnd="url(#bn-arr-em)" />
        <line x1="98" y1="187" x2="144" y2="187" stroke="#34D399" strokeWidth="1.6" markerEnd="url(#bn-arr-em)" />

        {/* Posting lists */}
        {[
          { y: 148, items: ['#1934: 0.41', '#2609: 0.28', '#755: 0.26'] },
          { y: 176, items: ['#1934: 0.34', '#755: 0.22', '#2145: 0.19'] },
        ].map((row, ri) => (
          <g key={`pl-${ri}`}>
            {row.items.map((txt, ci) => (
              <g key={`pl-${ri}-${ci}`}>
                <rect
                  x={150 + ci * 86}
                  y={row.y}
                  width="78"
                  height="22"
                  rx="4"
                  fill="#064E3B"
                  fillOpacity="0.5"
                  stroke="#34D399"
                  strokeOpacity="0.6"
                />
                <text
                  x={189 + ci * 86}
                  y={row.y + 15}
                  textAnchor="middle"
                  fill="#A7F3D0"
                  fontSize="9.5"
                  fontFamily="IBM Plex Mono, monospace"
                >
                  {txt}
                </text>
              </g>
            ))}
          </g>
        ))}

        {/* Arrow to Result */}
        <line x1="406" y1="173" x2="462" y2="173" stroke="#34D399" strokeWidth="1.8" markerEnd="url(#bn-arr-em)" />
        <rect x="468" y="148" width="188" height="50" rx="6" fill="#064E3B" fillOpacity="0.45" stroke="#10B981" />
        <text x="562" y="169" textAnchor="middle" fill="#6EE7B7" fontSize="14" fontWeight="700" fontFamily="IBM Plex Mono, monospace">
          0.3283 ms (73.3×)
        </text>
        <text x="562" y="187" textAnchor="middle" fill="#A7F3D0" fontSize="9.5" fontFamily="IBM Plex Mono, monospace">
          Top-5 100% 일치 · 오차 0.0
        </text>
      </svg>
    </div>
  );
}
