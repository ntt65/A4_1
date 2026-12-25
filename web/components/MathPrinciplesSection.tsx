import { useState } from 'react';
import { ArrowRight, RotateCcw } from 'lucide-react';
import type { NavigatePageFn } from '../data/navigationData';

interface VectorPreviewDoc {
  id: string;
  label: string;
  shortLabel: string;
  topic: string;
  angleDeg: number; // angle from x-axis in first quadrant (0..90)
  queryAngleDeg: number;
  intuition: string;
}

const PREVIEW_VECTORS: VectorPreviewDoc[] = [
  {
    id: 'd1',
    label: 'D1 (우주 위성)',
    shortLabel: 'D1',
    topic: 'sci.space',
    angleDeg: 28,
    queryAngleDeg: 20,
    intuition: '질의 벡터와 방향이 거의 같아 사잇각이 8°로 매우 작고, 내적(cos θ)이 1에 가깝습니다.',
  },
  {
    id: 'd2',
    label: 'D2 (3D 그래픽)',
    shortLabel: 'D2',
    topic: 'comp.graphics',
    angleDeg: 52,
    queryAngleDeg: 20,
    intuition: '일부 공통 어휘만 공유해 사잇각이 32°로 벌어지며, 코사인 유사도가 중간 수준으로 낮아집니다.',
  },
  {
    id: 'd3',
    label: 'D3 (야구 투수)',
    shortLabel: 'D3',
    topic: 'rec.sport.baseball',
    angleDeg: 78,
    queryAngleDeg: 20,
    intuition: '질의와 주제가 달라 사잇각이 58°까지 벌어지고, 직교(90°)에 가까워질수록 점수가 0으로 수렴합니다.',
  },
];

interface PipelineCodeStep {
  step: string;
  method: string;
  phase: 'Train 고정' | '문서/질의 공통' | '검색 실행';
  title: string;
  formula: string;
  codeLine: string;
  detail: string;
}

const PIPELINE_CODE_MAPPING: PipelineCodeStep[] = [
  {
    step: '01',
    method: 'fit()',
    phase: 'Train 고정',
    title: '고정 Smooth IDF 계산',
    formula: 'idf(t) = ln((1 + N) / (1 + df(t))) + 1',
    codeLine: 'self.idf_ = np.log((1 + n_docs) / (1 + df)) + 1.0',
    detail: 'Train 문서 집합에서만 어휘 사전(|V|)과 단어별 문서 빈도(df)를 집계해 IDF 가중치를 고정합니다.',
  },
  {
    step: '02',
    method: 'count_matrix()',
    phase: '문서/질의 공통',
    title: '문장별 Raw TF 계산',
    formula: 'TF[i, j] = count(term_j in doc_i)',
    codeLine: 'counts[row, vocab[tok]] += 1.0',
    detail: '고정된 어휘 열 인덱스에 맞춰 각 문서 또는 입력 Query의 토큰 출현 빈도 행렬을 생성합니다.',
  },
  {
    step: '03',
    method: 'transform() · ①',
    phase: '문서/질의 공통',
    title: 'TF × 고정 IDF',
    formula: 'X_raw = TF ⊙ idf_',
    codeLine: 'tfidf = tf_matrix * self.idf_',
    detail: '문장별 TF 행렬의 각 열에 학습 시 고정해 둔 IDF 벡터를 브로드캐스팅 곱셈해 핵심어 비중을 키웁니다.',
  },
  {
    step: '04',
    method: 'transform() · ②',
    phase: '문서/질의 공통',
    title: 'L2 정규화 (단위 벡터화)',
    formula: 'X̂ = X_raw / max(||X_raw||₂, ε)',
    codeLine: 'X_hat = tfidf / np.maximum(norms, 1e-12)',
    detail: '모든 문서 행과 Query 벡터의 길이를 1.0으로 맞춰 문서 길이 편향을 제거한 단위 벡터 D̂, q̂를 만듭니다.',
  },
  {
    step: '05',
    method: 'search()',
    phase: '검색 실행',
    title: '내적 (D̂ @ q̂ = 코사인 유사도)',
    formula: 'cos(d_i, q) = D̂[i] · q̂',
    codeLine: 'scores = doc_matrix @ query_vec',
    detail: '단위 벡터끼리의 행렬-벡터 곱 한 줄로 전체 문서의 코사인 유사도를 동시에 계산해 Top-K를 정렬합니다.',
  },
];

const HIGH_DIM_OPTIONS = [3, 100, 33297] as const;

interface SliderRowProps {
  id: string;
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  displayValue: string;
  accent?: 'sky' | 'emerald';
  onChange: (val: number) => void;
}

function SliderRow({
  id,
  label,
  value,
  min,
  max,
  step,
  displayValue,
  accent = 'sky',
  onChange,
}: SliderRowProps) {
  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between gap-2 text-xs">
        <label htmlFor={id} className="font-medium text-slate-300">
          {label}
        </label>
        <span
          className={`font-mono font-semibold tabular-nums ${
            accent === 'emerald' ? 'text-emerald-400' : 'text-sky-400'
          }`}
        >
          {displayValue}
        </span>
      </div>
      <input
        id={id}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(parseFloat(e.target.value))}
        className={`h-2 w-full cursor-pointer appearance-none rounded-lg bg-slate-800 ${
          accent === 'emerald' ? 'accent-emerald-400' : 'accent-sky-400'
        }`}
      />
    </div>
  );
}

interface MathPrinciplesSectionProps {
  onNavigate: NavigatePageFn;
}

export function MathPrinciplesSection({ onNavigate }: MathPrinciplesSectionProps) {
  // STEP 01: Vector coordinates & L2 normalization state
  const [s1W1, setS1W1] = useState<number>(2.4);
  const [s1W2, setS1W2] = useState<number>(1.3);
  const [s1BeforeNorm, setS1BeforeNorm] = useState<{ w1: number; w2: number } | null>(null);

  // STEP 02: Dot product pairs
  const [s2D1, setS2D1] = useState<number>(2.4);
  const [s2D2, setS2D2] = useState<number>(1.0);
  const [s2Q1, setS2Q1] = useState<number>(2.0);
  const [s2Q2, setS2Q2] = useState<number>(1.5);

  // STEP 03: L2 normalization (scale k & direction angle)
  const [s3Scale, setS3Scale] = useState<number>(2.6);
  const [s3Angle, setS3Angle] = useState<number>(32);

  // STEP 04: Angle & Cosine (query angle & doc angle)
  const [s4QAngle, setS4QAngle] = useState<number>(20);
  const [s4DAngle, setS4DAngle] = useState<number>(52);

  // STEP 05: High-dimensional 2D plane span{d̂, q̂}
  const [s5Theta, setS5Theta] = useState<number>(34);
  const [s5Tilt, setS5Tilt] = useState<number>(10);
  const [s5Dim, setS5Dim] = useState<(typeof HIGH_DIM_OPTIONS)[number]>(33297);

  // Independent Experience Card: D1/D2/D3 L2 Cosine Space
  const [selectedId, setSelectedId] = useState<string>('d1');
  const active = PREVIEW_VECTORS.find((v) => v.id === selectedId) ?? PREVIEW_VECTORS[0];

  const toRad = (deg: number) => (deg * Math.PI) / 180;

  // --- STEP 01 math (viewBox 0 0 640 310, isotropic 1:1 scale so unit circle arc is truly circular) ---
  const s1Norm = Math.hypot(s1W1, s1W2);
  const s1AngleRad = s1Norm > 1e-9 ? Math.atan2(s1W2, s1W1) : 0;
  const s1AngleDeg = (s1AngleRad * 180) / Math.PI;
  const s1IsNormalized = s1Norm > 1e-9 && Math.abs(s1Norm - 1) < 1e-3;
  const s1UnitW1 = s1Norm > 1e-9 ? s1W1 / s1Norm : 0; // = cos(theta)
  const s1UnitW2 = s1Norm > 1e-9 ? s1W2 / s1Norm : 0; // = sin(theta)
  const s1Ox = 84;
  const s1Oy = 264;
  const s1Scale = 74; // 1.0 unit = 74px on both axes (3.0 = 222px)
  const s1Px = s1Ox + s1W1 * s1Scale;
  const s1Py = s1Oy - s1W2 * s1Scale;
  const s1UnitPx = s1Ox + s1UnitW1 * s1Scale;
  const s1UnitPy = s1Oy - s1UnitW2 * s1Scale;
  const s1ThetaArcR = 30;
  const s1ThetaArcEndX = s1Ox + s1ThetaArcR * Math.cos(s1AngleRad);
  const s1ThetaArcEndY = s1Oy - s1ThetaArcR * Math.sin(s1AngleRad);
  const s1ThetaLabelX = s1Ox + 42 * Math.cos(s1AngleRad / 2);
  const s1ThetaLabelY = s1Oy - 42 * Math.sin(s1AngleRad / 2) + 4;
  const s1GhostPx = s1BeforeNorm ? s1Ox + s1BeforeNorm.w1 * s1Scale : null;
  const s1GhostPy = s1BeforeNorm ? s1Oy - s1BeforeNorm.w2 * s1Scale : null;
  const s1BeforeNormLen = s1BeforeNorm ? Math.hypot(s1BeforeNorm.w1, s1BeforeNorm.w2) : null;

  const handleNormalizeS1 = () => {
    if (s1Norm <= 1e-9) return;
    setS1BeforeNorm({ w1: s1W1, w2: s1W2 });
    setS1W1(s1W1 / s1Norm);
    setS1W2(s1W2 / s1Norm);
  };

  const handleRestoreS1BeforeNorm = () => {
    if (!s1BeforeNorm) return;
    setS1W1(s1BeforeNorm.w1);
    setS1W2(s1BeforeNorm.w2);
    setS1BeforeNorm(null);
  };

  // --- STEP 02 math (viewBox 0 0 740 310: Left 2D Vector Projection + Right Area Rectangles & Absolute Scale) ---
  const s2Prod1 = s2D1 * s2Q1;
  const s2Prod2 = s2D2 * s2Q2;
  const s2Dot = s2Prod1 + s2Prod2;
  const s2DNorm = Math.hypot(s2D1, s2D2);
  const s2QNorm = Math.hypot(s2Q1, s2Q2);
  const s2DAngleRad = s2DNorm > 1e-9 ? Math.atan2(s2D2, s2D1) : 0;
  const s2QAngleRad = s2QNorm > 1e-9 ? Math.atan2(s2Q2, s2Q1) : 0;
  const s2ThetaRad = s2DNorm > 1e-9 && s2QNorm > 1e-9 ? Math.abs(s2DAngleRad - s2QAngleRad) : 0;
  const s2ThetaDeg = (s2ThetaRad * 180) / Math.PI;
  const s2ProjLen = s2QNorm > 1e-9 ? s2Dot / s2QNorm : 0;
  const s2Uqx = s2QNorm > 1e-9 ? s2Q1 / s2QNorm : 1;
  const s2Uqy = s2QNorm > 1e-9 ? s2Q2 / s2QNorm : 0;

  // Left coordinate plane geometry (origin 64, 248; 1 unit = 56px; covers 0..3.6)
  const s2Ox = 64;
  const s2Oy = 248;
  const s2Scale = 56;
  const s2Dx = s2Ox + s2D1 * s2Scale;
  const s2Dy = s2Oy - s2D2 * s2Scale;
  const s2Qx = s2Ox + s2Q1 * s2Scale;
  const s2Qy = s2Oy - s2Q2 * s2Scale;
  const s2ProjDataX = s2ProjLen * s2Uqx;
  const s2ProjDataY = s2ProjLen * s2Uqy;
  const s2ProjX = s2Ox + s2ProjDataX * s2Scale;
  const s2ProjY = s2Oy - s2ProjDataY * s2Scale;
  const s2RayMax = Math.max(s2QNorm, s2ProjLen, 3.1);
  const s2RayEndX = s2Ox + Math.min(s2RayMax * s2Uqx, 4.4) * s2Scale;
  const s2RayEndY = s2Oy - Math.min(s2RayMax * s2Uqy, 3.6) * s2Scale;

  // Angle arc between d and q on STEP 02 plane
  const s2MinRad = Math.min(s2DAngleRad, s2QAngleRad);
  const s2MaxRad = Math.max(s2DAngleRad, s2QAngleRad);
  const s2Ar = 44;
  const s2A1x = s2Ox + s2Ar * Math.cos(s2MinRad);
  const s2A1y = s2Oy - s2Ar * Math.sin(s2MinRad);
  const s2A2x = s2Ox + s2Ar * Math.cos(s2MaxRad);
  const s2A2y = s2Oy - s2Ar * Math.sin(s2MaxRad);
  const s2MidRad = (s2MinRad + s2MaxRad) / 2;

  // Right contribution bars (each dimension max 3*3 = 9.0; cumulative dot max 18.0)
  const s2MaxTerm = 9.0;
  const s2MaxDot = 18.0; // max possible (3*3 + 3*3)

  // --- STEP 03 math (viewBox 0 0 600 290) ---
  const s3Rad = toRad(s3Angle);
  const s3UnitX = Math.cos(s3Rad);
  const s3UnitY = Math.sin(s3Rad);
  const s3RawX = s3Scale * s3UnitX;
  const s3RawY = s3Scale * s3UnitY;
  const s3Ox = 86;
  const s3Oy = 252;
  const s3UnitR = 62; // unit circle r = 62px, 3.6x = 223px
  const s3Ux = s3Ox + s3UnitR * s3UnitX;
  const s3Uy = s3Oy - s3UnitR * s3UnitY;
  const s3Rx = s3Ox + s3UnitR * s3RawX;
  const s3Ry = s3Oy - s3UnitR * s3RawY;

  // --- STEP 04 math (viewBox 0 0 720 290) ---
  const s4QRad = toRad(s4QAngle);
  const s4DRad = toRad(s4DAngle);
  const s4DeltaDeg = Math.abs(s4DAngle - s4QAngle);
  const s4Cos = Math.cos(toRad(s4DeltaDeg));
  const s4QxC = Math.cos(s4QRad);
  const s4QyC = Math.sin(s4QRad);
  const s4DxC = Math.cos(s4DRad);
  const s4DyC = Math.sin(s4DRad);
  // Left panel: Unit Quarter Circle (origin 68, 240, radius 184)
  const s4Ox = 68;
  const s4Oy = 240;
  const s4R = 184;
  const s4Qx = s4Ox + s4R * s4QxC;
  const s4Qy = s4Oy - s4R * s4QyC;
  const s4Dx = s4Ox + s4R * s4DxC;
  const s4Dy = s4Oy - s4R * s4DyC;
  const s4ProjX = s4Ox + s4R * s4Cos * s4QxC;
  const s4ProjY = s4Oy - s4R * s4Cos * s4QyC;
  const s4MinRad = toRad(Math.min(s4QAngle, s4DAngle));
  const s4MaxRad = toRad(Math.max(s4QAngle, s4DAngle));
  const s4Ar = 70;
  const s4A1x = s4Ox + s4Ar * Math.cos(s4MinRad);
  const s4A1y = s4Oy - s4Ar * Math.sin(s4MinRad);
  const s4A2x = s4Ox + s4Ar * Math.cos(s4MaxRad);
  const s4A2y = s4Oy - s4Ar * Math.sin(s4MaxRad);
  const s4MidRad = (s4MinRad + s4MaxRad) / 2;
  // Right panel: Cosine Curve (x in [408..672], y in [58..240])
  const cX0 = 408;
  const cW = 264;
  const cY1 = 58;
  const cY0 = 240;
  const cH = cY0 - cY1;
  const cosCurvePath = Array.from({ length: 19 }, (_, idx) => {
    const deg = idx * 5;
    const x = cX0 + (deg / 90) * cW;
    const y = cY0 - Math.cos(toRad(deg)) * cH;
    return `${idx === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`;
  }).join(' ');
  const s4DotCx = cX0 + (s4DeltaDeg / 90) * cW;
  const s4DotCy = cY0 - s4Cos * cH;

  // --- STEP 05 math (viewBox 0 0 660 290) ---
  const s5Cos = Math.cos(toRad(s5Theta));
  const s5Ox = 216;
  const s5Oy = 210;
  const tiltRad = toRad(s5Tilt);
  const u1x = Math.cos(tiltRad) * 1.15;
  const u1y = -Math.sin(tiltRad) * 0.52 - 0.12;
  const u2x = -Math.sin(tiltRad) * 0.72 + 0.36;
  const u2y = -Math.cos(tiltRad) * 0.92;
  const projectPlane = (a: number, b: number, scale = 158) => ({
    x: s5Ox + scale * (a * u1x + b * u2x),
    y: s5Oy + scale * (a * u1y + b * u2y),
  });
  const pC0 = projectPlane(-0.24, -0.18);
  const pC1 = projectPlane(1.30, -0.18);
  const pC2 = projectPlane(1.30, 1.16);
  const pC3 = projectPlane(-0.24, 1.16);
  const s5BaseDeg = 10;
  const s5QTip = projectPlane(Math.cos(toRad(s5BaseDeg)), Math.sin(toRad(s5BaseDeg)), 158);
  const s5DTip = projectPlane(
    Math.cos(toRad(s5BaseDeg + s5Theta)),
    Math.sin(toRad(s5BaseDeg + s5Theta)),
    158
  );
  const s5ArcPts = Array.from({ length: 13 }, (_, idx) => {
    const deg = s5BaseDeg + (s5Theta * idx) / 12;
    const pt = projectPlane(Math.cos(toRad(deg)), Math.sin(toRad(deg)), 64);
    return `${idx === 0 ? 'M' : 'L'} ${pt.x.toFixed(1)} ${pt.y.toFixed(1)}`;
  }).join(' ');
  const s5LabelPt = projectPlane(
    Math.cos(toRad(s5BaseDeg + s5Theta / 2)),
    Math.sin(toRad(s5BaseDeg + s5Theta / 2)),
    88
  );

  // --- Independent Card math (D1/D2/D3, viewBox 0 0 460 300) ---
  const qRad = toRad(active.queryAngleDeg);
  const dRad = toRad(active.angleDeg);
  const deltaDeg = Math.abs(active.angleDeg - active.queryAngleDeg);
  const qxCoord = Math.cos(qRad);
  const qyCoord = Math.sin(qRad);
  const dxCoord = Math.cos(dRad);
  const dyCoord = Math.sin(dRad);
  const cosSim = dxCoord * qxCoord + dyCoord * qyCoord;

  const ox = 86;
  const oy = 258;
  const r = 212;
  const qx = ox + r * qxCoord;
  const qy = oy - r * qyCoord;
  const dx = ox + r * dxCoord;
  const dy = oy - r * dyCoord;
  const ar = 84;
  const a1x = ox + ar * qxCoord;
  const a1y = oy - ar * qyCoord;
  const a2x = ox + ar * dxCoord;
  const a2y = oy - ar * dyCoord;
  const midRad = toRad((active.queryAngleDeg + active.angleDeg) / 2);

  return (
    <section id="math" className="pt-6 pb-12 lg:pt-8 lg:pb-14">
      <div className="mx-auto max-w-[1280px] px-6">
        {/* Section Header */}
        <div className="max-w-3xl">
          <p className="font-mono text-xs font-medium text-sky-400 tabular-nums">
            03 / 08 · 수학 직관 · 코사인 유사도 &amp; TF-IDF 벡터 공간 원리
          </p>
          <h1 className="mt-1.5 text-2xl font-bold tracking-tight text-slate-50 sm:text-3xl break-keep">
            문서를 각도로 비교하는 수학 원리와 코드 1:1 매핑
          </h1>
          <p className="mt-2 text-sm leading-relaxed text-slate-400 break-keep sm:text-[15px]">
            시뮬레이터에서 수치를 직접 계산해 보기 전에, 텍스트가 벡터가 되어 L2 정규화를 거쳐
            단 한 줄의 내적(<code className="font-mono text-slate-200">D̂ @ q̂</code>)으로
            코사인 유사도가 산출되는 수학적 구조를 5단계 인터랙티브 도식으로 확인하세요.
          </p>
        </div>

        {/* Area 1: Cosine Similarity 5 Core Steps (Single-Column Stack, Explanation Above + Large Diagram Below) */}
        <div className="mt-8">
          <div className="flex flex-col gap-1 sm:flex-row sm:items-end sm:justify-between">
            <div>
              <h2 className="text-lg font-bold tracking-tight text-slate-100 sm:text-xl">
                1. 코사인 유사도 핵심 원리 5단계
              </h2>
              <p className="mt-1 text-xs leading-relaxed text-slate-400 break-keep sm:text-sm">
                최종 목표인 <code className="font-mono text-emerald-300">D̂ @ q̂</code>(코사인 유사도)에 도달하기까지, 각 단계의 목적과 한계가 다음 단계로 이어지는 5단계 논리 흐름입니다.
              </p>
            </div>
            <span className="font-mono text-xs text-sky-400 tabular-nums">
              최종 목표: 코사인 유사도 (D̂ @ q̂) 도달
            </span>
          </div>

          <div className="mt-4 flex flex-wrap items-center gap-x-2.5 gap-y-1.5 rounded-lg border border-slate-800/90 bg-[#0D1424] px-4 py-2.5 font-mono text-[11.5px] text-slate-300 tabular-nums">
            <span className="font-semibold text-sky-400">논리 서사</span>
            <span aria-hidden="true" className="text-slate-700">|</span>
            <span>01 좌표화</span>
            <span aria-hidden="true" className="text-slate-600">→</span>
            <span>02 내적 합산</span>
            <span aria-hidden="true" className="text-slate-600">→</span>
            <span>03 길이 1 정규화</span>
            <span aria-hidden="true" className="text-slate-600">→</span>
            <span>04 내적 = cos(θ) 증명</span>
            <span aria-hidden="true" className="text-slate-600">→</span>
            <span className="font-semibold text-emerald-400">05 33,297D 확장 (D̂ @ q̂)</span>
          </div>

          <div className="mt-5 flex flex-col gap-6">
            {/* STEP 01: Vector */}
            <article className="rounded-xl border border-slate-800 bg-[#111827] p-5 sm:p-6">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <div className="flex items-baseline gap-2.5">
                  <span className="font-mono text-xs font-semibold text-sky-400 tabular-nums">
                    STEP 01
                  </span>
                  <h3 className="text-base font-bold text-slate-100 sm:text-lg">벡터 (Vector)</h3>
                </div>
                <div className="flex items-center gap-3">
                  <span className="text-xs text-slate-400">문서를 단어 가중치의 좌표 묶음으로 표현</span>
                  <button
                    type="button"
                    onClick={() => {
                      setS1W1(2.4);
                      setS1W2(1.3);
                      setS1BeforeNorm(null);
                    }}
                    aria-label="STEP 01 기본값 복원"
                    className="inline-flex items-center gap-1 rounded-md border border-slate-700/80 bg-[#090E1A] px-2.5 py-1 text-[11px] text-slate-400 hover:text-slate-200 transition-colors cursor-pointer"
                  >
                    <RotateCcw className="h-3 w-3" aria-hidden="true" />
                    <span>초기화</span>
                  </button>
                </div>
              </div>

              {/* Top: 3-Part Narrative ([목적] / [핵심 원리] + Formula) + Sliders + Live Readout */}
              <div className="mt-4 space-y-3.5">
                <div className="flex flex-col gap-1.5 rounded-lg border border-slate-800/80 bg-[#0D1424] px-3.5 py-2.5 sm:flex-row sm:items-baseline sm:gap-3">
                  <span className="w-fit shrink-0 rounded bg-sky-500/15 px-2 py-0.5 font-mono text-[11px] font-semibold text-sky-300">
                    목적
                  </span>
                  <p className="text-sm font-medium text-slate-100 break-keep">
                    컴퓨터가 문서 간 유사도를 수학적으로 계산할 수 있도록 텍스트를 숫자 좌표(화살표)로 변환한다.
                  </p>
                </div>

                <div className="space-y-1.5 rounded-lg border border-slate-800/90 bg-[#090E1A] px-4 py-2.5 font-mono text-xs tabular-nums sm:text-sm">
                  <div className="text-emerald-300">d = [ w₁, w₂, …, w_|V| ] ∈ ℝ^|V|</div>
                  <div className="text-[11.5px] text-slate-300 sm:text-xs">
                    <span className="text-yellow-300">방향각 공식</span>: d̂ = d / ||d||₂ = (ŵ₁, ŵ₂) = (
                    <span className="text-sky-300">cos θ</span>, <span className="text-emerald-300">sin θ</span>)
                    <span className="mx-2 text-slate-500">⇒</span>
                    <span className="text-yellow-200 font-semibold">
                      cos θ = ŵ₁ = w₁ / ||d||₂ , &nbsp;θ = arccos(w₁ / ||d||₂)
                    </span>
                  </div>
                </div>

                <div className="flex flex-col gap-1.5 sm:flex-row sm:items-baseline sm:gap-3">
                  <span className="w-fit shrink-0 rounded bg-slate-800 px-2 py-0.5 font-mono text-[11px] font-semibold text-slate-300">
                    핵심 원리
                  </span>
                  <p className="text-sm leading-relaxed text-slate-300 break-keep">
                    어휘 사전의 단어마다 독립된 좌표축을 부여하고 TF-IDF 가중치를 좌표로 삼으면, 문서의 주제는{' '}
                    <strong className="font-semibold text-slate-100">&apos;화살표의 방향(θ)&apos;</strong>, 문서의 분량은{' '}
                    <strong className="font-semibold text-slate-100">&apos;화살표의 길이(||d||₂)&apos;</strong>로 표현된다.
                    벡터를 자신의 노름(||d||₂)으로 나눠 반지름 1인 단위 원 위로 정규화하면, 정규화된 x좌표{' '}
                    <code className="font-mono text-sky-300">ŵ₁</code>이 곧{' '}
                    <code className="font-mono text-yellow-300">cos θ</code>가 되며{' '}
                    <code className="font-mono text-yellow-200">θ = arccos(ŵ₁)</code>로 방향각을 바로 구할 수 있다.
                  </p>
                </div>

                <div className="grid grid-cols-1 gap-4 rounded-lg border border-slate-800/80 bg-[#0B1120] p-4 sm:grid-cols-2">
                  <SliderRow
                    id="s1-w1"
                    label="space 가중치 (w₁)"
                    value={s1W1}
                    min={0}
                    max={3}
                    step={0.01}
                    displayValue={s1W1.toFixed(2)}
                    accent="sky"
                    onChange={(val) => {
                      setS1BeforeNorm(null);
                      setS1W1(val);
                    }}
                  />
                  <SliderRow
                    id="s1-w2"
                    label="orbit 가중치 (w₂)"
                    value={s1W2}
                    min={0}
                    max={3}
                    step={0.01}
                    displayValue={s1W2.toFixed(2)}
                    accent="emerald"
                    onChange={(val) => {
                      setS1BeforeNorm(null);
                      setS1W2(val);
                    }}
                  />
                </div>

                <div className="flex flex-col gap-3 rounded-lg bg-[#090E1A] px-4 py-2.5 sm:flex-row sm:items-center sm:justify-between">
                  <div className="font-mono text-xs leading-relaxed text-slate-300 tabular-nums sm:text-[13px]">
                    <span>
                      {s1IsNormalized ? '단위 벡터 ' : '문서 좌표 '}
                      <span className={s1IsNormalized ? 'text-yellow-300 font-semibold' : 'text-sky-300'}>
                        {s1IsNormalized ? 'd̂' : 'd'}
                      </span>{' '}
                      = [<span className="text-sky-400">{s1W1.toFixed(2)}</span>,{' '}
                      <span className="text-emerald-400">{s1W2.toFixed(2)}</span>]
                    </span>
                    <span className="mx-2.5 text-slate-600">·</span>
                    <span>
                      방향각 <span className="text-slate-100">{s1AngleDeg.toFixed(1)}°</span>
                    </span>
                    <span className="mx-2.5 text-slate-600">·</span>
                    <span className="text-slate-400">
                      ||{s1IsNormalized ? 'd̂' : 'd'}||₂ ={' '}
                      <span
                        className={`font-semibold ${
                          s1IsNormalized ? 'text-yellow-300' : 'text-emerald-400'
                        }`}
                      >
                        {s1Norm.toFixed(4)}
                      </span>
                    </span>
                  </div>

                  <div className="flex shrink-0 flex-wrap items-center gap-2">
                    {s1IsNormalized && s1BeforeNorm ? (
                      <>
                        <span className="rounded-md border border-yellow-400/40 bg-yellow-400/10 px-2.5 py-1 font-mono text-[11px] font-semibold text-yellow-300">
                          정규화 완료 (||d̂||₂ = 1)
                        </span>
                        <button
                          type="button"
                          onClick={handleRestoreS1BeforeNorm}
                          className="rounded-md border border-slate-700 bg-[#111827] px-3 py-1.5 text-xs font-medium text-slate-200 hover:border-sky-400/60 hover:text-sky-200 transition-colors cursor-pointer"
                        >
                          원래 길이 복원
                        </button>
                      </>
                    ) : (
                      <button
                        type="button"
                        onClick={handleNormalizeS1}
                        disabled={s1Norm <= 1e-9 || s1IsNormalized}
                        className="rounded-md border border-yellow-400/60 bg-yellow-400/15 px-3.5 py-1.5 font-mono text-xs font-semibold text-yellow-200 transition-colors hover:bg-yellow-400/25 disabled:cursor-not-allowed disabled:border-slate-700 disabled:bg-slate-800/60 disabled:text-slate-500 cursor-pointer"
                      >
                        {s1Norm <= 1e-9
                          ? '영벡터 (정규화 불가)'
                          : s1IsNormalized
                            ? '정규화 완료 (||d̂||₂ = 1)'
                            : 'L2 정규화 (길이 → 1)'}
                      </button>
                    )}
                  </div>
                </div>

                {/* Live Direction-Angle Calculation Strip (cos θ = ŵ₁ = w₁ / ||d||₂ → θ = arccos(ŵ₁)) */}
                <div className="rounded-lg border border-yellow-400/20 bg-[#0D1424] px-4 py-2.5 font-mono text-xs leading-relaxed text-slate-300 tabular-nums">
                  {s1Norm > 1e-9 ? (
                    <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
                      <span className="font-semibold text-yellow-300">방향각 계산</span>
                      <span aria-hidden="true" className="text-slate-600">|</span>
                      <span>
                        cos θ = ŵ₁ = w₁ / ||d||₂ ={' '}
                        <span className="text-sky-300">{s1W1.toFixed(2)}</span> /{' '}
                        <span className="text-emerald-300">{s1Norm.toFixed(4)}</span> ={' '}
                        <span className="font-semibold text-yellow-300">{s1UnitW1.toFixed(4)}</span>
                      </span>
                      <span className="text-slate-500">⇒</span>
                      <span>
                        θ = arccos(<span className="text-yellow-300">{s1UnitW1.toFixed(4)}</span>) ={' '}
                        <span className="font-semibold text-slate-50">{s1AngleDeg.toFixed(1)}°</span>
                      </span>
                    </div>
                  ) : (
                    <span className="text-slate-400">
                      영벡터 (0.00, 0.00)는 노름 ||d||₂ = 0 이므로 정규화 및 방향각 θ가 정의되지 않습니다.
                    </span>
                  )}
                </div>
              </div>

              {/* Bottom: Large Full-Width Interactive 2D Vector Diagram with Yellow Unit-Circle Arc */}
              <div className="mt-5 flex items-center justify-center rounded-xl border border-slate-800/80 bg-[#0B1120] p-4 sm:p-6">
                <svg
                  viewBox="0 0 640 310"
                  className="h-[270px] w-full max-w-[820px] sm:h-[330px]"
                  role="img"
                  aria-label="단어 가중치 좌표와 노란색 L2 정규화 단위 원호를 함께 표시하는 2차원 문서 벡터 도식"
                >
                  {/* Grid lines (isotropic 1:1 scale so unit circle is truly circular) */}
                  {[1, 2, 3].map((v) => (
                    <g key={v}>
                      <line
                        x1={s1Ox + v * s1Scale}
                        y1={36}
                        x2={s1Ox + v * s1Scale}
                        y2={s1Oy}
                        stroke={v === 1 ? '#334155' : '#1E293B'}
                        strokeWidth={v === 1 ? '1.3' : '1.1'}
                      />
                      <line
                        x1={s1Ox}
                        y1={s1Oy - v * s1Scale}
                        x2={s1Ox + 3 * s1Scale + 20}
                        y2={s1Oy - v * s1Scale}
                        stroke={v === 1 ? '#334155' : '#1E293B'}
                        strokeWidth={v === 1 ? '1.3' : '1.1'}
                      />
                      <text
                        x={s1Ox + v * s1Scale}
                        y={s1Oy + 17}
                        textAnchor="middle"
                        fill={v === 1 ? '#FACC15' : '#64748B'}
                        fontSize="11.5"
                        fontWeight={v === 1 ? '600' : '400'}
                        fontFamily="IBM Plex Mono, monospace"
                      >
                        {v}.0
                      </text>
                      <text
                        x={s1Ox - 12}
                        y={s1Oy - v * s1Scale + 4}
                        textAnchor="end"
                        fill={v === 1 ? '#FACC15' : '#64748B'}
                        fontSize="11.5"
                        fontWeight={v === 1 ? '600' : '400'}
                        fontFamily="IBM Plex Mono, monospace"
                      >
                        {v}.0
                      </text>
                    </g>
                  ))}

                  {/* Yellow normalization range (quarter disk r = 1.0 + bright yellow unit-circle arc) */}
                  <path
                    d={`M ${s1Ox} ${s1Oy} L ${s1Ox + s1Scale} ${s1Oy} A ${s1Scale} ${s1Scale} 0 0 0 ${s1Ox} ${s1Oy - s1Scale} Z`}
                    fill="#FACC15"
                    fillOpacity="0.09"
                  />
                  <path
                    d={`M ${s1Ox + s1Scale} ${s1Oy} A ${s1Scale} ${s1Scale} 0 0 0 ${s1Ox} ${s1Oy - s1Scale}`}
                    fill="none"
                    stroke="#FACC15"
                    strokeWidth="2.6"
                  />
                  <circle cx={s1Ox + s1Scale} cy={s1Oy} r="3.5" fill="#FACC15" />
                  <circle cx={s1Ox} cy={s1Oy - s1Scale} r="3.5" fill="#FACC15" />
                  <text
                    x={s1Ox + s1Scale * 0.72 + 10}
                    y={s1Oy - s1Scale * 0.72 - 8}
                    fill="#FDE047"
                    fontSize="11"
                    fontWeight="600"
                    fontFamily="IBM Plex Mono, monospace"
                  >
                    r=1.0
                  </text>

                  {/* Axes */}
                  <line x1={s1Ox} y1={24} x2={s1Ox} y2={s1Oy} stroke="#475569" strokeWidth="1.6" />
                  <line x1={s1Ox} y1={s1Oy} x2={s1Ox + 3 * s1Scale + 26} y2={s1Oy} stroke="#475569" strokeWidth="1.6" />
                  <text
                    x={s1Ox + 3 * s1Scale + 28}
                    y={s1Oy + 4}
                    fill="#7DD3FC"
                    fontSize="12"
                    fontWeight="600"
                    fontFamily="IBM Plex Mono, monospace"
                  >
                    space (w₁)
                  </text>
                  <text
                    x={22}
                    y={18}
                    fill="#6EE7B7"
                    fontSize="12"
                    fontWeight="600"
                    fontFamily="IBM Plex Mono, monospace"
                  >
                    orbit (w₂)
                  </text>

                  {/* Pre-normalization ghost vector (visible after clicking L2 정규화) */}
                  {s1BeforeNorm && s1GhostPx !== null && s1GhostPy !== null && (
                    <g>
                      <line
                        x1={s1Ox}
                        y1={s1Oy}
                        x2={s1GhostPx}
                        y2={s1GhostPy}
                        stroke="#38BDF8"
                        strokeWidth="2"
                        strokeDasharray="5 4"
                        strokeOpacity="0.45"
                      />
                      <circle
                        cx={s1GhostPx}
                        cy={s1GhostPy}
                        r="5"
                        fill="#0B1120"
                        stroke="#38BDF8"
                        strokeWidth="2"
                        strokeOpacity="0.65"
                      />
                      <text
                        x={Math.min(s1GhostPx + 8, 268)}
                        y={Math.max(s1GhostPy - 8, 34)}
                        fill="#7DD3FC"
                        fillOpacity="0.8"
                        fontSize="11"
                        fontFamily="IBM Plex Mono, monospace"
                      >
                        원래 d ({s1BeforeNorm.w1.toFixed(2)}, {s1BeforeNorm.w2.toFixed(2)})
                      </text>
                    </g>
                  )}

                  {/* Dashed projections to axes */}
                  <line
                    x1={s1Px}
                    y1={s1Py}
                    x2={s1Px}
                    y2={s1Oy}
                    stroke="#38BDF8"
                    strokeWidth="1.3"
                    strokeDasharray="4 4"
                    strokeOpacity="0.7"
                  />
                  <line
                    x1={s1Px}
                    y1={s1Py}
                    x2={s1Ox}
                    y2={s1Py}
                    stroke="#34D399"
                    strokeWidth="1.3"
                    strokeDasharray="4 4"
                    strokeOpacity="0.7"
                  />

                  {/* Projection value labels on axes */}
                  <text
                    x={s1Px}
                    y={s1Oy + 34}
                    textAnchor="middle"
                    fill="#38BDF8"
                    fontSize="11"
                    fontWeight="600"
                    fontFamily="IBM Plex Mono, monospace"
                  >
                    w₁={s1W1.toFixed(2)}
                  </text>
                  <text
                    x={s1Ox - 36}
                    y={s1Py + 4}
                    textAnchor="end"
                    fill="#34D399"
                    fontSize="11"
                    fontWeight="600"
                    fontFamily="IBM Plex Mono, monospace"
                  >
                    w₂={s1W2.toFixed(2)}
                  </text>

                  {/* Unit-circle x-projection (= cos θ) & angle arc θ */}
                  {s1Norm > 1e-9 && (
                    <g>
                      <line
                        x1={s1UnitPx}
                        y1={s1UnitPy}
                        x2={s1UnitPx}
                        y2={s1Oy}
                        stroke="#FACC15"
                        strokeWidth="1.2"
                        strokeDasharray="3 3"
                        strokeOpacity="0.65"
                      />
                      <line
                        x1={s1Ox}
                        y1={s1Oy}
                        x2={s1UnitPx}
                        y2={s1Oy}
                        stroke="#FACC15"
                        strokeWidth="3.2"
                        strokeOpacity="0.85"
                      />
                      {s1AngleDeg > 2 && (
                        <>
                          <path
                            d={`M ${s1Ox + s1ThetaArcR} ${s1Oy} A ${s1ThetaArcR} ${s1ThetaArcR} 0 0 0 ${s1ThetaArcEndX.toFixed(1)} ${s1ThetaArcEndY.toFixed(1)}`}
                            fill="none"
                            stroke="#F59E0B"
                            strokeWidth="2"
                          />
                          <text
                            x={s1ThetaLabelX}
                            y={s1ThetaLabelY}
                            textAnchor="middle"
                            fill="#FBBF24"
                            fontSize="11.5"
                            fontWeight="700"
                            fontFamily="IBM Plex Mono, monospace"
                          >
                            θ
                          </text>
                        </>
                      )}
                    </g>
                  )}

                  {/* Target point preview on yellow arc before normalization */}
                  {s1Norm > 1e-9 && !s1IsNormalized && (
                    <g>
                      {s1Norm < 1 && (
                        <line
                          x1={s1Px}
                          y1={s1Py}
                          x2={s1UnitPx}
                          y2={s1UnitPy}
                          stroke="#FACC15"
                          strokeWidth="1.6"
                          strokeDasharray="4 3"
                          strokeOpacity="0.75"
                        />
                      )}
                      <circle
                        cx={s1UnitPx}
                        cy={s1UnitPy}
                        r="5"
                        fill="#0B1120"
                        stroke="#FACC15"
                        strokeWidth="2"
                      />
                    </g>
                  )}

                  {/* Active vector ray */}
                  <line
                    x1={s1Ox}
                    y1={s1Oy}
                    x2={s1Px}
                    y2={s1Py}
                    stroke={s1IsNormalized ? '#FACC15' : '#38BDF8'}
                    strokeWidth="3.2"
                  />
                  <circle cx={s1Ox} cy={s1Oy} r="4" fill="#94A3B8" />
                  <text x={s1Ox - 16} y={s1Oy + 17} fill="#94A3B8" fontSize="11.5" fontFamily="IBM Plex Mono, monospace">
                    O
                  </text>
                  {s1IsNormalized && (
                    <circle
                      cx={s1Px}
                      cy={s1Py}
                      r="11"
                      fill="#FACC15"
                      fillOpacity="0.2"
                      stroke="#FACC15"
                      strokeWidth="1.2"
                      strokeOpacity="0.6"
                    />
                  )}
                  <circle
                    cx={s1Px}
                    cy={s1Py}
                    r="6"
                    fill={s1IsNormalized ? '#FACC15' : '#38BDF8'}
                  />

                  {/* Right-hand Live Geometric Inspector Panel (no overlap with coordinate plane) */}
                  <g transform="translate(424, 18)">
                    <rect
                      x="0"
                      y="0"
                      width="206"
                      height="274"
                      rx="10"
                      fill="#0F172A"
                      stroke={s1IsNormalized ? '#FACC15' : '#1E293B'}
                      strokeOpacity={s1IsNormalized ? '0.65' : '1'}
                      strokeWidth="1.3"
                    />
                    <text
                      x="14"
                      y="22"
                      fill={s1IsNormalized ? '#FDE047' : '#7DD3FC'}
                      fontSize="11.5"
                      fontWeight="700"
                      fontFamily="IBM Plex Mono, monospace"
                    >
                      {s1IsNormalized ? 'UNIT VECTOR · d̂' : 'RAW VECTOR · d'}
                    </text>

                    <line x1="14" y1="32" x2="192" y2="32" stroke="#1E293B" strokeWidth="1" />

                    <text x="14" y="50" fill="#94A3B8" fontSize="10.5" fontFamily="IBM Plex Mono, monospace">
                      현재 좌표 (w₁, w₂)
                    </text>
                    <text x="14" y="68" fill="#F8FAFC" fontSize="12.5" fontWeight="700" fontFamily="IBM Plex Mono, monospace">
                      ({s1W1.toFixed(2)}, {s1W2.toFixed(2)})
                    </text>

                    <text x="14" y="92" fill="#94A3B8" fontSize="10.5" fontFamily="IBM Plex Mono, monospace">
                      벡터 길이 (L2 노름)
                    </text>
                    <text
                      x="14"
                      y="110"
                      fill={s1IsNormalized ? '#FACC15' : '#34D399'}
                      fontSize="13"
                      fontWeight="700"
                      fontFamily="IBM Plex Mono, monospace"
                    >
                      ||{s1IsNormalized ? 'd̂' : 'd'}||₂ = {s1Norm.toFixed(4)}
                    </text>

                    <text x="14" y="134" fill="#94A3B8" fontSize="10.5" fontFamily="IBM Plex Mono, monospace">
                      정규화 x좌표 (= cos θ)
                    </text>
                    <text x="14" y="152" fill="#FDE047" fontSize="12.5" fontWeight="700" fontFamily="IBM Plex Mono, monospace">
                      ŵ₁ = w₁/||d||₂ = {s1UnitW1.toFixed(4)}
                    </text>

                    <text x="14" y="176" fill="#94A3B8" fontSize="10.5" fontFamily="IBM Plex Mono, monospace">
                      방향각 θ = arccos(ŵ₁)
                    </text>
                    <text x="14" y="194" fill="#F8FAFC" fontSize="13" fontWeight="700" fontFamily="IBM Plex Mono, monospace">
                      θ = {s1Norm > 1e-9 ? `${s1AngleDeg.toFixed(1)}°` : '—'}
                    </text>

                    <line x1="14" y1="208" x2="192" y2="208" stroke="#1E293B" strokeWidth="1" />

                    {/* Yellow arc legend (first-quadrant arc matching the diagram) */}
                    <path
                      d="M 28 232 A 12 12 0 0 0 16 220"
                      fill="none"
                      stroke="#FACC15"
                      strokeWidth="2.5"
                    />
                    <text x="36" y="228" fill="#FDE047" fontSize="10.5" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
                      노란 원호 = 정규화 범위
                    </text>
                    <text x="14" y="248" fill="#CBD5E1" fontSize="10" fontFamily="IBM Plex Mono, monospace">
                      원호 위 좌표: (cos θ, sin θ)
                    </text>
                    <text x="14" y="263" fill="#94A3B8" fontSize="10" fontFamily="IBM Plex Mono, monospace">
                      {s1IsNormalized && s1BeforeNormLen !== null
                        ? `||d||₂ ${s1BeforeNormLen.toFixed(2)} → 1.00 (각도 유지)`
                        : '정규화하면 x좌표 ŵ₁이 곧 cos θ'}
                    </text>
                  </g>
                </svg>
              </div>

              {/* Bridge to STEP 02 */}
              <div className="mt-5 flex flex-col gap-1.5 border-t border-slate-800/80 pt-3.5 sm:flex-row sm:items-baseline sm:gap-3">
                <span className="w-fit shrink-0 rounded bg-amber-500/15 px-2 py-0.5 font-mono text-[11px] font-semibold text-amber-300">
                  다음 단계 연결 →
                </span>
                <p className="text-xs leading-relaxed text-slate-300 break-keep sm:text-sm">
                  문서가 좌표 화살표가 되었으니, 이제 두 문서 화살표가 같은 단어 축에서 얼마나 겹치는지 하나의 점수로 합산하는{' '}
                  <strong className="font-semibold text-slate-100">&apos;벡터 내적(STEP 02)&apos;</strong>이 필요하다.
                </p>
              </div>
            </article>

            {/* STEP 02: Dot Product */}
            <article className="rounded-xl border border-slate-800 bg-[#111827] p-5 sm:p-6">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <div className="flex items-baseline gap-2.5">
                  <span className="font-mono text-xs font-semibold text-sky-400 tabular-nums">
                    STEP 02
                  </span>
                  <h3 className="text-base font-bold text-slate-100 sm:text-lg">
                    벡터 내적 (Dot Product)
                  </h3>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <span className="text-xs text-slate-400 mr-1">
                    같은 방향일수록 정사영(투영)과 축별 곱의 합이 커지고, 직각(90°)이면 0
                  </span>
                  <button
                    type="button"
                    onClick={() => {
                      setS2D1(2.6);
                      setS2D2(0.0);
                      setS2Q1(0.0);
                      setS2Q2(2.6);
                    }}
                    className="rounded-md border border-slate-700/80 bg-[#090E1A] px-2.5 py-1 text-[11px] font-medium text-amber-300 hover:border-amber-400/50 transition-colors cursor-pointer"
                  >
                    직각(90°) 예시
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setS2D1(2.4);
                      setS2D2(1.6);
                      setS2Q1(2.4);
                      setS2Q2(1.6);
                    }}
                    className="rounded-md border border-slate-700/80 bg-[#090E1A] px-2.5 py-1 text-[11px] font-medium text-emerald-300 hover:border-emerald-400/50 transition-colors cursor-pointer"
                  >
                    같은 방향(0°)
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setS2D1(2.4);
                      setS2D2(1.0);
                      setS2Q1(2.0);
                      setS2Q2(1.5);
                    }}
                    aria-label="STEP 02 기본값 복원"
                    className="inline-flex items-center gap-1 rounded-md border border-slate-700/80 bg-[#090E1A] px-2.5 py-1 text-[11px] text-slate-400 hover:text-slate-200 transition-colors cursor-pointer"
                  >
                    <RotateCcw className="h-3 w-3" aria-hidden="true" />
                    <span>초기화</span>
                  </button>
                </div>
              </div>

              {/* Top: 3-Part Narrative ([목적] / [핵심 원리] + Formula) + 4 Sliders + Live Calculation */}
              <div className="mt-4 space-y-3.5">
                <div className="flex flex-col gap-1.5 rounded-lg border border-slate-800/80 bg-[#0D1424] px-3.5 py-2.5 sm:flex-row sm:items-baseline sm:gap-3">
                  <span className="w-fit shrink-0 rounded bg-sky-500/15 px-2 py-0.5 font-mono text-[11px] font-semibold text-sky-300">
                    목적
                  </span>
                  <p className="text-sm font-medium text-slate-100 break-keep">
                    두 문서 벡터가 공통 단어를 얼마나 강하게 공유하는지 하나의 스칼라 점수로 계산한다.
                  </p>
                </div>

                <div className="rounded-lg border border-slate-800/90 bg-[#090E1A] px-4 py-2.5 font-mono text-xs text-emerald-300 tabular-nums sm:text-sm">
                  d · q = (d₁ × q₁) + (d₂ × q₂) = ||d||₂ · ||q||₂ · cos θ = ||q||₂ × (d의 정사영 길이)
                </div>

                <div className="flex flex-col gap-1.5 sm:flex-row sm:items-baseline sm:gap-3">
                  <span className="w-fit shrink-0 rounded bg-slate-800 px-2 py-0.5 font-mono text-[11px] font-semibold text-slate-300">
                    핵심 원리
                  </span>
                  <p className="text-sm leading-relaxed text-slate-300 break-keep">
                    같은 단어 축의 값끼리 곱해 모두 더한다. 한쪽 문서에 없는 단어는 곱이 0이 되어 점수에 기여하지 않으며, 두 벡터의 방향이 비슷할수록 정사영과 내적 값이 커진다.
                  </p>
                </div>

                <div className="grid grid-cols-1 gap-4 rounded-lg border border-slate-800/80 bg-[#0B1120] p-4 sm:grid-cols-2 lg:grid-cols-4">
                  <SliderRow
                    id="s2-d1"
                    label="문서 d · space (d₁)"
                    value={s2D1}
                    min={0}
                    max={3}
                    step={0.1}
                    displayValue={s2D1.toFixed(1)}
                    accent="emerald"
                    onChange={setS2D1}
                  />
                  <SliderRow
                    id="s2-q1"
                    label="질의 q · space (q₁)"
                    value={s2Q1}
                    min={0}
                    max={3}
                    step={0.1}
                    displayValue={s2Q1.toFixed(1)}
                    accent="sky"
                    onChange={setS2Q1}
                  />
                  <SliderRow
                    id="s2-d2"
                    label="문서 d · orbit (d₂)"
                    value={s2D2}
                    min={0}
                    max={3}
                    step={0.1}
                    displayValue={s2D2.toFixed(1)}
                    accent="emerald"
                    onChange={setS2D2}
                  />
                  <SliderRow
                    id="s2-q2"
                    label="질의 q · orbit (q₂)"
                    value={s2Q2}
                    min={0}
                    max={3}
                    step={0.1}
                    displayValue={s2Q2.toFixed(1)}
                    accent="sky"
                    onChange={setS2Q2}
                  />
                </div>

                <div className="rounded-lg bg-[#090E1A] px-4 py-2.5 font-mono text-xs leading-relaxed text-slate-300 tabular-nums sm:text-[13px]">
                  <span>
                    대수식 d · q = ({s2D1.toFixed(1)} × {s2Q1.toFixed(1)}) + ({s2D2.toFixed(1)} ×{' '}
                    {s2Q2.toFixed(1)}) ={' '}
                    <span className="text-sky-300">{s2Prod1.toFixed(2)}</span> +{' '}
                    <span className="text-emerald-300">{s2Prod2.toFixed(2)}</span> ={' '}
                    <span className="font-semibold text-emerald-400">{s2Dot.toFixed(2)}</span>
                  </span>
                  <span className="mx-2.5 text-slate-600">|</span>
                  <span className="text-slate-400">
                    기하식 ||q||₂({s2QNorm.toFixed(2)}) × 투영({s2ProjLen.toFixed(2)}) ={' '}
                    <span className="font-semibold text-amber-300">{s2Dot.toFixed(2)}</span> (θ=
                    {s2ThetaDeg.toFixed(1)}°)
                  </span>
                </div>
              </div>

              {/* Bottom: Unified 2D Coordinate Plane (Vectors + Projection) + Per-Dimension Contribution Bars & Cumulative Gauge */}
              <div className="mt-5 flex items-center justify-center rounded-xl border border-slate-800/80 bg-[#0B1120] p-4 sm:p-6">
                <svg
                  viewBox="0 0 740 310"
                  className="h-[270px] w-full max-w-[920px] sm:h-[325px]"
                  role="img"
                  aria-label="2차원 좌표 평면 위의 두 벡터 정사영과 차원별 곱의 기여도 및 내적 총합 게이지 도식"
                >
                  {/* LEFT PANEL: 2D Coordinate Plane with d, q, Angle θ & Orthogonal Projection */}
                  <text x="24" y="22" fill="#94A3B8" fontSize="12.5" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
                    기하학적 의미 · 두 벡터 방향과 정사영(투영)
                  </text>

                  {/* Coordinate Grid (1..3) */}
                  {[1, 2, 3].map((v) => (
                    <g key={v}>
                      <line
                        x1={s2Ox + v * s2Scale}
                        y1={42}
                        x2={s2Ox + v * s2Scale}
                        y2={s2Oy}
                        stroke="#1E293B"
                        strokeWidth="1.1"
                      />
                      <line
                        x1={s2Ox}
                        y1={s2Oy - v * s2Scale}
                        x2={326}
                        y2={s2Oy - v * s2Scale}
                        stroke="#1E293B"
                        strokeWidth="1.1"
                      />
                      <text
                        x={s2Ox + v * s2Scale - 4}
                        y={s2Oy + 16}
                        fill="#64748B"
                        fontSize="11"
                        fontFamily="IBM Plex Mono, monospace"
                      >
                        {v}
                      </text>
                      <text
                        x={s2Ox - 20}
                        y={s2Oy - v * s2Scale + 4}
                        fill="#64748B"
                        fontSize="11"
                        fontFamily="IBM Plex Mono, monospace"
                      >
                        {v}
                      </text>
                    </g>
                  ))}

                  {/* Axes */}
                  <line x1={s2Ox} y1={38} x2={s2Ox} y2={s2Oy} stroke="#475569" strokeWidth="1.5" />
                  <line x1={s2Ox} y1={s2Oy} x2={334} y2={s2Oy} stroke="#475569" strokeWidth="1.5" />
                  <text x={286} y={s2Oy + 32} fill="#7DD3FC" fontSize="11.5" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
                    space
                  </text>
                  <text x={26} y={36} fill="#6EE7B7" fontSize="11.5" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
                    orbit
                  </text>

                  {/* Extended guide ray along q */}
                  {s2QNorm > 1e-9 && (
                    <line
                      x1={s2Ox}
                      y1={s2Oy}
                      x2={s2RayEndX}
                      y2={s2RayEndY}
                      stroke="#38BDF8"
                      strokeOpacity="0.22"
                      strokeWidth="1.4"
                      strokeDasharray="4 4"
                    />
                  )}

                  {/* Angle wedge between d and q */}
                  {s2DNorm > 1e-9 && s2QNorm > 1e-9 && s2ThetaDeg > 1 && (
                    <>
                      <path
                        d={`M ${s2Ox} ${s2Oy} L ${s2A1x} ${s2A1y} A ${s2Ar} ${s2Ar} 0 0 0 ${s2A2x} ${s2A2y} Z`}
                        fill="#38BDF8"
                        fillOpacity="0.12"
                      />
                      <path
                        d={`M ${s2A1x} ${s2A1y} A ${s2Ar} ${s2Ar} 0 0 0 ${s2A2x} ${s2A2y}`}
                        fill="none"
                        stroke="#38BDF8"
                        strokeWidth="1.6"
                      />
                      <text
                        x={s2Ox + (s2Ar + 16) * Math.cos(s2MidRad)}
                        y={s2Oy - (s2Ar + 16) * Math.sin(s2MidRad)}
                        fill="#7DD3FC"
                        fontSize="11.5"
                        fontWeight="600"
                        fontFamily="IBM Plex Mono, monospace"
                      >
                        θ={s2ThetaDeg.toFixed(0)}°
                      </text>
                    </>
                  )}

                  {/* Orthogonal projection drop line from d onto q ray */}
                  {s2DNorm > 1e-9 && s2QNorm > 1e-9 && (
                    <>
                      <line
                        x1={s2Dx}
                        y1={s2Dy}
                        x2={s2ProjX}
                        y2={s2ProjY}
                        stroke="#FBBF24"
                        strokeWidth="1.5"
                        strokeDasharray="4 4"
                        strokeOpacity="0.85"
                      />
                      {/* Highlighted golden projection length along q */}
                      <line
                        x1={s2Ox}
                        y1={s2Oy}
                        x2={s2ProjX}
                        y2={s2ProjY}
                        stroke="#FBBF24"
                        strokeWidth="6"
                        strokeOpacity="0.45"
                      />
                      <circle cx={s2ProjX} cy={s2ProjY} r="4" fill="#FBBF24" />
                    </>
                  )}

                  {/* Vector q (sky) */}
                  <line x1={s2Ox} y1={s2Oy} x2={s2Qx} y2={s2Qy} stroke="#38BDF8" strokeWidth="3" />
                  <circle cx={s2Qx} cy={s2Qy} r="5.5" fill="#38BDF8" />
                  <text
                    x={Math.min(s2Qx + 9, 286)}
                    y={Math.max(s2Qy + 14, 48)}
                    fill="#38BDF8"
                    fontSize="12"
                    fontWeight="700"
                    fontFamily="IBM Plex Mono, monospace"
                  >
                    q({s2Q1.toFixed(1)},{s2Q2.toFixed(1)})
                  </text>

                  {/* Vector d (emerald) */}
                  <line x1={s2Ox} y1={s2Oy} x2={s2Dx} y2={s2Dy} stroke="#34D399" strokeWidth="3" />
                  <circle cx={s2Dx} cy={s2Dy} r="5.5" fill="#34D399" />
                  <text
                    x={Math.min(s2Dx + 9, 286)}
                    y={Math.max(s2Dy - 8, 46)}
                    fill="#34D399"
                    fontSize="12"
                    fontWeight="700"
                    fontFamily="IBM Plex Mono, monospace"
                  >
                    d({s2D1.toFixed(1)},{s2D2.toFixed(1)})
                  </text>

                  {/* Origin */}
                  <circle cx={s2Ox} cy={s2Oy} r="3.8" fill="#CBD5E1" />
                  <text x={s2Ox - 16} y={s2Oy + 16} fill="#94A3B8" fontSize="11.5" fontFamily="IBM Plex Mono, monospace">
                    O
                  </text>

                  {/* Bottom geometric note */}
                  <text x="24" y="296" fill="#FBBF24" fontSize="11.5" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
                    {s2ThetaDeg >= 89.5 && s2DNorm > 0 && s2QNorm > 0
                      ? '직각(90°) → 투영 길이 = 0.00 → 내적 = 0.00'
                      : `노란 정사영 길이 = ${s2ProjLen.toFixed(2)} (||d||₂ cos ${s2ThetaDeg.toFixed(0)}°)`}
                  </text>

                  {/* CENTER DIVIDER */}
                  <line x1="368" y1="20" x2="368" y2="296" stroke="#1E293B" strokeWidth="1.2" />

                  {/* RIGHT PANEL: Per-Dimension Contribution Bars (0.0~9.0) + Cumulative Dot Product Gauge (0.0~18.0) */}
                  <defs>
                    <clipPath id="s2-total-gauge-clip">
                      <rect x="391" y="208" width="328" height="20" rx="5" />
                    </clipPath>
                  </defs>

                  <text x="390" y="22" fill="#94A3B8" fontSize="12" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
                    대수적 의미 · 차원(단어)별 곱의 기여도 &amp; 합산
                  </text>

                  {/* Contribution Bar 1: space (d1 × q1, 0.0 ~ 9.0) */}
                  <text x="390" y="50" fill="#7DD3FC" fontSize="11.5" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
                    space: d₁ × q₁ = {s2D1.toFixed(1)} × {s2Q1.toFixed(1)}
                  </text>
                  <text x="720" y="50" textAnchor="end" fill="#38BDF8" fontSize="12.5" fontWeight="700" fontFamily="IBM Plex Mono, monospace">
                    +{s2Prod1.toFixed(2)}
                  </text>
                  <rect x="390" y="59" width="330" height="18" rx="5" fill="#090E1A" stroke="#334155" strokeWidth="1.1" />
                  {s2Prod1 > 0 && (
                    <rect
                      x="391"
                      y="60"
                      width={(s2Prod1 / s2MaxTerm) * 328}
                      height="16"
                      rx="4"
                      fill="#38BDF8"
                    />
                  )}
                  {[0, 4.5, 9].map((tick) => {
                    const tx = 391 + (tick / s2MaxTerm) * 328;
                    return (
                      <text
                        key={`s2-t1-${tick}`}
                        x={tx}
                        y="90"
                        textAnchor={tick === 0 ? 'start' : tick === 9 ? 'end' : 'middle'}
                        fill="#64748B"
                        fontSize="9.5"
                        fontFamily="IBM Plex Mono, monospace"
                      >
                        {tick.toFixed(1)}
                      </text>
                    );
                  })}

                  {/* Contribution Bar 2: orbit (d2 × q2, 0.0 ~ 9.0) */}
                  <text x="390" y="114" fill="#6EE7B7" fontSize="11.5" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
                    orbit: d₂ × q₂ = {s2D2.toFixed(1)} × {s2Q2.toFixed(1)}
                  </text>
                  <text x="720" y="114" textAnchor="end" fill="#34D399" fontSize="12.5" fontWeight="700" fontFamily="IBM Plex Mono, monospace">
                    +{s2Prod2.toFixed(2)}
                  </text>
                  <rect x="390" y="123" width="330" height="18" rx="5" fill="#090E1A" stroke="#334155" strokeWidth="1.1" />
                  {s2Prod2 > 0 && (
                    <rect
                      x="391"
                      y="124"
                      width={(s2Prod2 / s2MaxTerm) * 328}
                      height="16"
                      rx="4"
                      fill="#34D399"
                    />
                  )}
                  {[0, 4.5, 9].map((tick) => {
                    const tx = 391 + (tick / s2MaxTerm) * 328;
                    return (
                      <text
                        key={`s2-t2-${tick}`}
                        x={tx}
                        y="154"
                        textAnchor={tick === 0 ? 'start' : tick === 9 ? 'end' : 'middle'}
                        fill="#64748B"
                        fontSize="9.5"
                        fontFamily="IBM Plex Mono, monospace"
                      >
                        {tick.toFixed(1)}
                      </text>
                    );
                  })}

                  {/* Visual Connector to Cumulative Sum Gauge */}
                  <line x1="390" y1="169" x2="720" y2="169" stroke="#1E293B" strokeWidth="1" strokeDasharray="3 3" />
                  <rect x="478" y="160" width="154" height="18" rx="4" fill="#0B1120" />
                  <text x="555" y="172" textAnchor="middle" fill="#94A3B8" fontSize="10" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
                    ▼ 같은 색으로 누적 합산
                  </text>

                  {/* Fixed-Scale Cumulative Dot Product Gauge (0.0 ~ 18.0) — Left/Right separated cleanly */}
                  <text x="390" y="197" fill="#E2E8F0" fontSize="12" fontWeight="700" fontFamily="IBM Plex Mono, monospace">
                    내적 총합 <tspan fill="#94A3B8" fontSize="10.5" fontWeight="500">(0.0 ~ 18.0)</tspan>
                  </text>
                  <text x="720" y="197" textAnchor="end" fill="#34D399" fontSize="14" fontWeight="700" fontFamily="IBM Plex Mono, monospace">
                    d · q = {s2Dot.toFixed(2)}
                  </text>

                  {/* Cumulative Track */}
                  <rect x="390" y="207" width="330" height="22" rx="6" fill="#090E1A" stroke="#334155" strokeWidth="1.2" />
                  <g clipPath="url(#s2-total-gauge-clip)">
                    {s2Prod1 > 0 && (
                      <rect
                        x="391"
                        y="208"
                        width={(s2Prod1 / s2MaxDot) * 328}
                        height="20"
                        fill="#38BDF8"
                      />
                    )}
                    {s2Prod2 > 0 && (
                      <rect
                        x={391 + (s2Prod1 / s2MaxDot) * 328}
                        y="208"
                        width={(s2Prod2 / s2MaxDot) * 328}
                        height="20"
                        fill="#34D399"
                      />
                    )}
                  </g>

                  {/* Fixed scale tick marks (0, 6, 12, 18) */}
                  {[0, 6, 12, 18].map((tick) => {
                    const tx = 391 + (tick / s2MaxDot) * 328;
                    return (
                      <g key={tick}>
                        <line x1={tx} y1="229" x2={tx} y2="236" stroke="#64748B" strokeWidth="1.2" />
                        <text
                          x={tx}
                          y="249"
                          textAnchor={tick === 0 ? 'start' : tick === 18 ? 'end' : 'middle'}
                          fill="#64748B"
                          fontSize="10.5"
                          fontFamily="IBM Plex Mono, monospace"
                        >
                          {tick}.0
                        </text>
                      </g>
                    );
                  })}

                  {/* Color-coded breakdown strip */}
                  <rect x="390" y="261" width="9" height="9" rx="2" fill="#38BDF8" />
                  <text x="403" y="269" fill="#7DD3FC" fontSize="10.5" fontFamily="IBM Plex Mono, monospace">
                    space {s2Prod1.toFixed(2)}
                  </text>
                  <text x="492" y="269" fill="#64748B" fontSize="10.5" fontFamily="IBM Plex Mono, monospace">
                    +
                  </text>
                  <rect x="506" y="261" width="9" height="9" rx="2" fill="#34D399" />
                  <text x="519" y="269" fill="#6EE7B7" fontSize="10.5" fontFamily="IBM Plex Mono, monospace">
                    orbit {s2Prod2.toFixed(2)}
                  </text>
                  <text x="720" y="269" textAnchor="end" fill="#E2E8F0" fontSize="10.5" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
                    = {s2Dot.toFixed(2)}
                  </text>

                  <text x="390" y="294" fill="#94A3B8" fontSize="10" fontFamily="IBM Plex Mono, monospace">
                    차원별 곱의 합(d₁·q₁ + d₂·q₂) = ||d||₂ · ||q||₂ · cos θ = {s2Dot.toFixed(2)}
                  </text>
                </svg>
              </div>

              {/* Bridge to STEP 03 */}
              <div className="mt-5 flex flex-col gap-1.5 border-t border-slate-800/80 pt-3.5 sm:flex-row sm:items-baseline sm:gap-3">
                <span className="w-fit shrink-0 rounded bg-amber-500/15 px-2 py-0.5 font-mono text-[11px] font-semibold text-amber-300">
                  다음 단계 연결 →
                </span>
                <p className="text-xs leading-relaxed text-slate-300 break-keep sm:text-sm">
                  하지만 단순 내적은 단어를 여러 번 반복한 &apos;긴 문서&apos;가 벡터 길이가 커져 무조건 유리해지는{' '}
                  <strong className="font-semibold text-slate-100">길이 편향(Length Bias)</strong>이 발생한다. 이를 없애기 위해{' '}
                  <strong className="font-semibold text-slate-100">&apos;L2 정규화(STEP 03)&apos;</strong>로 길이를 1로 통일한다.
                </p>
              </div>
            </article>

            {/* STEP 03: Unit Vector & L2 Normalization */}
            <article className="rounded-xl border border-slate-800 bg-[#111827] p-5 sm:p-6">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <div className="flex items-baseline gap-2.5">
                  <span className="font-mono text-xs font-semibold text-sky-400 tabular-nums">
                    STEP 03
                  </span>
                  <h3 className="text-base font-bold text-slate-100 sm:text-lg">
                    단위 벡터 &amp; L2 정규화
                  </h3>
                </div>
                <div className="flex items-center gap-3">
                  <span className="text-xs text-slate-400">
                    문서 길이 차이에 따른 점수 왜곡을 막기 위해 길이를 1로 통일
                  </span>
                  <button
                    type="button"
                    onClick={() => {
                      setS3Scale(2.6);
                      setS3Angle(32);
                    }}
                    aria-label="STEP 03 기본값 복원"
                    className="inline-flex items-center gap-1 rounded-md border border-slate-700/80 bg-[#090E1A] px-2.5 py-1 text-[11px] text-slate-400 hover:text-slate-200 transition-colors cursor-pointer"
                  >
                    <RotateCcw className="h-3 w-3" aria-hidden="true" />
                    <span>초기화</span>
                  </button>
                </div>
              </div>

              {/* Top: 3-Part Narrative ([목적] / [핵심 원리] + Formula) + Sliders + Live Readout */}
              <div className="mt-4 space-y-3.5">
                <div className="flex flex-col gap-1.5 rounded-lg border border-slate-800/80 bg-[#0D1424] px-3.5 py-2.5 sm:flex-row sm:items-baseline sm:gap-3">
                  <span className="w-fit shrink-0 rounded bg-sky-500/15 px-2 py-0.5 font-mono text-[11px] font-semibold text-sky-300">
                    목적
                  </span>
                  <p className="text-sm font-medium text-slate-100 break-keep">
                    (1) 문서 길이 편향을 제거해 순수 주제 비율(방향)만 공정하게 비교하고, (2) 검색 시 분모 나눗셈 없이 내적 한 번으로 코사인 유사도를 구하기 위해 수행한다.
                  </p>
                </div>

                <div className="rounded-lg border border-slate-800/90 bg-[#090E1A] px-4 py-2.5 font-mono text-xs text-emerald-300 tabular-nums sm:text-sm">
                  Â = A / ||A||₂ ,   ||A||₂ = √(Σ Aᵢ²)  ⇒  ||Â||₂ = 1.0000
                </div>

                <div className="flex flex-col gap-1.5 sm:flex-row sm:items-baseline sm:gap-3">
                  <span className="w-fit shrink-0 rounded bg-slate-800 px-2 py-0.5 font-mono text-[11px] font-semibold text-slate-300">
                    핵심 원리
                  </span>
                  <p className="text-sm leading-relaxed text-slate-300 break-keep">
                    모든 벡터를 자신의 L2 길이(<code className="font-mono text-slate-200">||d||₂</code>)로 나누면, 같은 주제의 글을 2배·3배 길게 써도 정규화된 단위 벡터{' '}
                    <code className="font-mono text-emerald-300">d̂</code>는 항상 반지름 1인 단위 원 위의 같은 지점에 고정된다.
                  </p>
                </div>

                <div className="grid grid-cols-1 gap-4 rounded-lg border border-slate-800/80 bg-[#0B1120] p-4 sm:grid-cols-2">
                  <SliderRow
                    id="s3-scale"
                    label="문서 길이 배수 (k = ||d||₂)"
                    value={s3Scale}
                    min={1.0}
                    max={3.6}
                    step={0.1}
                    displayValue={`${s3Scale.toFixed(1)}×`}
                    accent="sky"
                    onChange={setS3Scale}
                  />
                  <SliderRow
                    id="s3-angle"
                    label="주제 방향 각도 (α)"
                    value={s3Angle}
                    min={5}
                    max={85}
                    step={1}
                    displayValue={`${s3Angle}°`}
                    accent="emerald"
                    onChange={setS3Angle}
                  />
                </div>

                <div className="rounded-lg bg-[#090E1A] px-4 py-2.5 font-mono text-xs leading-relaxed text-slate-300 tabular-nums sm:text-[13px]">
                  <div>
                    원본 <span className="text-amber-300">d</span> = ({s3RawX.toFixed(2)},{' '}
                    {s3RawY.toFixed(2)})
                    <span className="mx-2 text-slate-600">→</span>
                    ||d||₂ = <span className="text-amber-300">{s3Scale.toFixed(2)}</span>
                    <span className="mx-3 text-slate-600">|</span>
                    정규화 <span className="text-emerald-400">d̂</span> = d / {s3Scale.toFixed(2)} =
                    ({s3UnitX.toFixed(4)}, {s3UnitY.toFixed(4)})
                    <span className="mx-2 text-slate-600">→</span>
                    ||d̂||₂ = <span className="font-semibold text-emerald-400">1.0000</span>
                  </div>
                </div>
              </div>

              {/* Bottom: Large Full-Width Unit Circle Normalization SVG */}
              <div className="mt-5 flex items-center justify-center rounded-xl border border-slate-800/80 bg-[#0B1120] p-4 sm:p-6">
                <svg
                  viewBox="0 0 600 290"
                  className="h-[260px] w-full max-w-[760px] sm:h-[310px]"
                  role="img"
                  aria-label="문서 길이가 변해도 L2 정규화 후 반지름 1 단위 원 위로 수렴하는 대형 도식"
                >
                  {/* Axes */}
                  <line x1={s3Ox} y1={20} x2={s3Ox} y2={s3Oy} stroke="#475569" strokeWidth="1.5" />
                  <line x1={s3Ox} y1={s3Oy} x2={520} y2={s3Oy} stroke="#475569" strokeWidth="1.5" />

                  {/* Reference distance arcs (2.0x, 3.0x) */}
                  {[2, 3].map((mult) => (
                    <g key={mult}>
                      <path
                        d={`M ${s3Ox} ${s3Oy - s3UnitR * mult} A ${s3UnitR * mult} ${s3UnitR * mult} 0 0 1 ${s3Ox + s3UnitR * mult} ${s3Oy}`}
                        fill="none"
                        stroke="#1E293B"
                        strokeWidth="1.2"
                        strokeDasharray="3 5"
                      />
                      <text
                        x={s3Ox + s3UnitR * mult - 12}
                        y={s3Oy + 18}
                        fill="#475569"
                        fontSize="11.5"
                        fontFamily="IBM Plex Mono, monospace"
                      >
                        {mult}.0
                      </text>
                    </g>
                  ))}

                  {/* Unit circle arc (r = 1.0) */}
                  <path
                    d={`M ${s3Ox} ${s3Oy - s3UnitR} A ${s3UnitR} ${s3UnitR} 0 0 1 ${s3Ox + s3UnitR} ${s3Oy}`}
                    fill="#34D399"
                    fillOpacity="0.09"
                    stroke="#34D399"
                    strokeWidth="2"
                    strokeDasharray="5 4"
                  />
                  <text
                    x={s3Ox + s3UnitR - 12}
                    y={s3Oy + 18}
                    fill="#34D399"
                    fontSize="12"
                    fontWeight="600"
                    fontFamily="IBM Plex Mono, monospace"
                  >
                    1.0 (단위 원)
                  </text>

                  {/* Raw unnormalized vector extension (dashed amber) */}
                  <line
                    x1={s3Ux}
                    y1={s3Uy}
                    x2={s3Rx}
                    y2={s3Ry}
                    stroke="#F59E0B"
                    strokeWidth="2.6"
                    strokeDasharray="6 4"
                  />
                  <circle cx={s3Rx} cy={s3Ry} r="5.5" fill="#F59E0B" />
                  <text
                    x={Math.min(s3Rx + 12, 390)}
                    y={Math.max(s3Ry - 8, 28)}
                    fill="#FBBF24"
                    fontSize="13"
                    fontWeight="700"
                    fontFamily="IBM Plex Mono, monospace"
                  >
                    원본 d (||d||₂ = {s3Scale.toFixed(1)})
                  </text>

                  {/* Normalized unit vector d̂ (solid emerald) */}
                  <line x1={s3Ox} y1={s3Oy} x2={s3Ux} y2={s3Uy} stroke="#34D399" strokeWidth="4" />
                  <circle cx={s3Ox} cy={s3Oy} r="4" fill="#94A3B8" />
                  <text x={s3Ox - 18} y={s3Oy + 16} fill="#94A3B8" fontSize="12" fontFamily="IBM Plex Mono, monospace">
                    O
                  </text>
                  <circle cx={s3Ux} cy={s3Uy} r="6.5" fill="#34D399" />
                  <text
                    x={s3Ux + 14}
                    y={s3Uy + 18}
                    fill="#34D399"
                    fontSize="13"
                    fontWeight="700"
                    fontFamily="IBM Plex Mono, monospace"
                  >
                    단위 벡터 d̂ (항상 ||d̂||₂ = 1.0)
                  </text>

                  {/* Legend box on right */}
                  <rect x="376" y="28" width="206" height="68" rx="8" fill="#090E1A" stroke="#1E293B" />
                  <line x1="392" y1="50" x2="420" y2="50" stroke="#F59E0B" strokeWidth="2.5" strokeDasharray="4 3" />
                  <text x="430" y="54" fill="#FBBF24" fontSize="11.5" fontFamily="IBM Plex Mono, monospace">
                    정규화 전 원본 벡터 d
                  </text>
                  <line x1="392" y1="74" x2="420" y2="74" stroke="#34D399" strokeWidth="3.5" />
                  <text x="430" y="78" fill="#34D399" fontSize="11.5" fontFamily="IBM Plex Mono, monospace">
                    L2 정규화 단위 벡터 d̂
                  </text>
                </svg>
              </div>

              {/* Bridge to STEP 04 */}
              <div className="mt-5 flex flex-col gap-1.5 border-t border-slate-800/80 pt-3.5 sm:flex-row sm:items-baseline sm:gap-3">
                <span className="w-fit shrink-0 rounded bg-amber-500/15 px-2 py-0.5 font-mono text-[11px] font-semibold text-amber-300">
                  다음 단계 연결 →
                </span>
                <p className="text-xs leading-relaxed text-slate-300 break-keep sm:text-sm">
                  문서와 질의 벡터의 길이를 모두 1로 통일했다. 이제 길이가 1인 두 단위 벡터를 내적하면 정확히 어떤 기하학적 값이 나오는지{' '}
                  <strong className="font-semibold text-slate-100">&apos;각도와 코사인(STEP 04)&apos;</strong>에서 확인한다.
                </p>
              </div>
            </article>

            {/* STEP 04: Angle & Cosine Similarity */}
            <article className="rounded-xl border border-slate-800 bg-[#111827] p-5 sm:p-6">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <div className="flex items-baseline gap-2.5">
                  <span className="font-mono text-xs font-semibold text-sky-400 tabular-nums">
                    STEP 04
                  </span>
                  <h3 className="text-base font-bold text-slate-100 sm:text-lg">
                    두 벡터 간 각도 &amp; 코사인
                  </h3>
                </div>
                <div className="flex items-center gap-3">
                  <span className="text-xs text-slate-400">
                    길이가 1인 두 단위 벡터의 내적 = 사잇각의 코사인 값
                  </span>
                  <button
                    type="button"
                    onClick={() => {
                      setS4QAngle(20);
                      setS4DAngle(52);
                    }}
                    aria-label="STEP 04 기본값 복원"
                    className="inline-flex items-center gap-1 rounded-md border border-slate-700/80 bg-[#090E1A] px-2.5 py-1 text-[11px] text-slate-400 hover:text-slate-200 transition-colors cursor-pointer"
                  >
                    <RotateCcw className="h-3 w-3" aria-hidden="true" />
                    <span>초기화</span>
                  </button>
                </div>
              </div>

              {/* Top: 3-Part Narrative ([목적] / [핵심 원리] + Formula) + Sliders + Identity Proof */}
              <div className="mt-4 space-y-3.5">
                <div className="flex flex-col gap-1.5 rounded-lg border border-slate-800/80 bg-[#0D1424] px-3.5 py-2.5 sm:flex-row sm:items-baseline sm:gap-3">
                  <span className="w-fit shrink-0 rounded bg-sky-500/15 px-2 py-0.5 font-mono text-[11px] font-semibold text-sky-300">
                    목적
                  </span>
                  <p className="text-sm font-medium text-slate-100 break-keep">
                    L2 정규화된 두 단위 벡터의 내적이 곧 사잇각의 코사인 유사도(cos θ)와 같음을 증명한다.
                  </p>
                </div>

                <div className="rounded-lg border border-slate-800/90 bg-[#090E1A] px-4 py-2.5 font-mono text-xs text-emerald-300 tabular-nums sm:text-sm">
                  A · B = ||A||₂ ||B||₂ cos θ   ⇒   cos θ = Â · B̂
                </div>

                <div className="flex flex-col gap-1.5 sm:flex-row sm:items-baseline sm:gap-3">
                  <span className="w-fit shrink-0 rounded bg-slate-800 px-2 py-0.5 font-mono text-[11px] font-semibold text-slate-300">
                    핵심 원리
                  </span>
                  <p className="text-sm leading-relaxed text-slate-300 break-keep">
                    내적 공식 <code className="font-mono text-slate-200">A · B = ||A||₂ ||B||₂ cos θ</code>에서 두 벡터 길이가 모두 1이므로 분모(1 × 1)가 사라져{' '}
                    <code className="font-mono text-emerald-300">cos θ = d̂ · q̂</code>가 된다. 두 문서의 주제가 같을수록 사잇각 θ → 0°(cos θ → 1), 무관할수록 θ → 90°(cos θ → 0)가 된다.
                  </p>
                </div>

                <div className="grid grid-cols-1 gap-4 rounded-lg border border-slate-800/80 bg-[#0B1120] p-4 sm:grid-cols-2">
                  <SliderRow
                    id="s4-q-angle"
                    label="질의 벡터 각도 (q̂)"
                    value={s4QAngle}
                    min={0}
                    max={90}
                    step={1}
                    displayValue={`${s4QAngle}°`}
                    accent="sky"
                    onChange={setS4QAngle}
                  />
                  <SliderRow
                    id="s4-d-angle"
                    label="문서 벡터 각도 (d̂)"
                    value={s4DAngle}
                    min={0}
                    max={90}
                    step={1}
                    displayValue={`${s4DAngle}°`}
                    accent="emerald"
                    onChange={setS4DAngle}
                  />
                </div>

                <div className="rounded-lg bg-[#090E1A] px-4 py-2.5 font-mono text-xs leading-relaxed text-slate-300 tabular-nums sm:text-[13px]">
                  <span>
                    사잇각 <span className="text-sky-300">θ = {s4DeltaDeg}°</span>
                  </span>
                  <span className="mx-2.5 text-slate-600">·</span>
                  <span>
                    기하학 cos({s4DeltaDeg}°) ={' '}
                    <span className="font-semibold text-emerald-400">{s4Cos.toFixed(4)}</span>
                  </span>
                  <span className="mx-2.5 text-slate-600">|</span>
                  <span className="text-slate-400">
                    좌표 내적 d̂ · q̂ = ({s4DxC.toFixed(3)}×{s4QxC.toFixed(3)}) + ({s4DyC.toFixed(3)}×
                    {s4QyC.toFixed(3)}) ={' '}
                    <span className="font-semibold text-emerald-400">
                      {(s4DxC * s4QxC + s4DyC * s4QyC).toFixed(4)}
                    </span>
                  </span>
                </div>
              </div>

              {/* Bottom: Large Full-Width Unit Circle Projection + Cosine Curve SVG */}
              <div className="mt-5 flex items-center justify-center rounded-xl border border-slate-800/80 bg-[#0B1120] p-4 sm:p-6">
                <svg
                  viewBox="0 0 720 290"
                  className="h-[260px] w-full max-w-[880px] sm:h-[310px]"
                  role="img"
                  aria-label="단위 원 위 두 벡터의 사잇각 투영과 코사인 곡선 연동 대형 시각화"
                >
                  {/* Left: Unit Quarter Circle + Orthogonal Projection */}
                  <text x="36" y="24" fill="#94A3B8" fontSize="12.5" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
                    단위 원 수직 투영 (||x̂||₂ = 1.0)
                  </text>
                  <line x1={s4Ox} y1={46} x2={s4Ox} y2={s4Oy} stroke="#475569" strokeWidth="1.4" />
                  <line x1={s4Ox} y1={s4Oy} x2={278} y2={s4Oy} stroke="#475569" strokeWidth="1.4" />
                  <path
                    d={`M ${s4Ox} ${s4Oy - s4R} A ${s4R} ${s4R} 0 0 1 ${s4Ox + s4R} ${s4Oy}`}
                    fill="none"
                    stroke="#334155"
                    strokeWidth="1.6"
                    strokeDasharray="5 4"
                  />

                  {/* Angle wedge */}
                  {s4DeltaDeg > 0 && (
                    <>
                      <path
                        d={`M ${s4Ox} ${s4Oy} L ${s4A1x} ${s4A1y} A ${s4Ar} ${s4Ar} 0 0 0 ${s4A2x} ${s4A2y} Z`}
                        fill="#38BDF8"
                        fillOpacity="0.14"
                      />
                      <path
                        d={`M ${s4A1x} ${s4A1y} A ${s4Ar} ${s4Ar} 0 0 0 ${s4A2x} ${s4A2y}`}
                        fill="none"
                        stroke="#38BDF8"
                        strokeWidth="2"
                      />
                      <text
                        x={s4Ox + (s4Ar + 18) * Math.cos(s4MidRad)}
                        y={s4Oy - (s4Ar + 18) * Math.sin(s4MidRad)}
                        fill="#7DD3FC"
                        fontSize="12.5"
                        fontWeight="600"
                        fontFamily="IBM Plex Mono, monospace"
                      >
                        θ={s4DeltaDeg}°
                      </text>
                    </>
                  )}

                  {/* Orthogonal projection drop line */}
                  <line
                    x1={s4Dx}
                    y1={s4Dy}
                    x2={s4ProjX}
                    y2={s4ProjY}
                    stroke="#94A3B8"
                    strokeWidth="1.4"
                    strokeDasharray="4 4"
                  />
                  {/* Highlighted cos(θ) projection shadow along q̂ */}
                  <line
                    x1={s4Ox}
                    y1={s4Oy}
                    x2={s4ProjX}
                    y2={s4ProjY}
                    stroke="#FBBF24"
                    strokeWidth="6"
                    strokeOpacity="0.55"
                  />

                  {/* Query vector q̂ */}
                  <line x1={s4Ox} y1={s4Oy} x2={s4Qx} y2={s4Qy} stroke="#38BDF8" strokeWidth="3" />
                  <circle cx={s4Qx} cy={s4Qy} r="5.5" fill="#38BDF8" />
                  <text
                    x={Math.min(s4Qx + 10, 294)}
                    y={Math.max(s4Qy - 6, 40)}
                    fill="#38BDF8"
                    fontSize="13"
                    fontWeight="700"
                    fontFamily="IBM Plex Mono, monospace"
                  >
                    q̂ ({s4QAngle}°)
                  </text>

                  {/* Doc vector d̂ */}
                  <line x1={s4Ox} y1={s4Oy} x2={s4Dx} y2={s4Dy} stroke="#34D399" strokeWidth="3" />
                  <circle cx={s4Dx} cy={s4Dy} r="5.5" fill="#34D399" />
                  <text
                    x={Math.min(s4Dx + 10, 294)}
                    y={Math.max(s4Dy - 6, 40)}
                    fill="#34D399"
                    fontSize="13"
                    fontWeight="700"
                    fontFamily="IBM Plex Mono, monospace"
                  >
                    d̂ ({s4DAngle}°)
                  </text>

                  <circle cx={s4Ox} cy={s4Oy} r="3.5" fill="#94A3B8" />
                  <text x="36" y="274" fill="#FBBF24" fontSize="12" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
                    노란 투영 그림자 길이 = cos(θ) = {s4Cos.toFixed(4)}
                  </text>

                  {/* Center Divider */}
                  <line x1="356" y1="24" x2="356" y2="270" stroke="#1E293B" strokeWidth="1.2" />

                  {/* Right: cos(θ) Function Curve (0° ~ 90°) */}
                  <text x="404" y="24" fill="#94A3B8" fontSize="12.5" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
                    cos(θ) 함수 곡선 (0° → 90°)
                  </text>
                  <line x1={cX0} y1={cY1 - 12} x2={cX0} y2={cY0} stroke="#475569" strokeWidth="1.4" />
                  <line x1={cX0} y1={cY0} x2={cX0 + cW + 16} y2={cY0} stroke="#475569" strokeWidth="1.4" />

                  {/* Y-axis ticks */}
                  <text x={cX0 - 30} y={cY1 + 4} fill="#64748B" fontSize="11.5" fontFamily="IBM Plex Mono, monospace">
                    1.0
                  </text>
                  <text x={cX0 - 30} y={cY0 - cH / 2 + 4} fill="#64748B" fontSize="11.5" fontFamily="IBM Plex Mono, monospace">
                    0.5
                  </text>
                  <line x1={cX0} y1={cY0 - cH / 2} x2={cX0 + cW} y2={cY0 - cH / 2} stroke="#1E293B" strokeWidth="1" strokeDasharray="3 4" />
                  <text x={cX0 - 30} y={cY0 + 4} fill="#64748B" fontSize="11.5" fontFamily="IBM Plex Mono, monospace">
                    0.0
                  </text>

                  {/* X-axis ticks */}
                  <text x={cX0 - 6} y={cY0 + 20} fill="#64748B" fontSize="11.5" fontFamily="IBM Plex Mono, monospace">
                    0°
                  </text>
                  <text x={cX0 + cW / 2 - 12} y={cY0 + 20} fill="#64748B" fontSize="11.5" fontFamily="IBM Plex Mono, monospace">
                    45°
                  </text>
                  <text x={cX0 + cW - 14} y={cY0 + 20} fill="#64748B" fontSize="11.5" fontFamily="IBM Plex Mono, monospace">
                    90°
                  </text>

                  {/* Cosine Curve */}
                  <path d={cosCurvePath} fill="none" stroke="#38BDF8" strokeWidth="2.8" />

                  {/* Active dot & crosshairs */}
                  <line
                    x1={s4DotCx}
                    y1={s4DotCy}
                    x2={s4DotCx}
                    y2={cY0}
                    stroke="#34D399"
                    strokeWidth="1.4"
                    strokeDasharray="4 4"
                  />
                  <line
                    x1={cX0}
                    y1={s4DotCy}
                    x2={s4DotCx}
                    y2={s4DotCy}
                    stroke="#34D399"
                    strokeWidth="1.4"
                    strokeDasharray="4 4"
                  />
                  <circle cx={s4DotCx} cy={s4DotCy} r="6.5" fill="#34D399" />
                  <text
                    x={Math.min(s4DotCx + 10, 560)}
                    y={Math.max(s4DotCy - 10, 48)}
                    fill="#34D399"
                    fontSize="12.5"
                    fontWeight="700"
                    fontFamily="IBM Plex Mono, monospace"
                  >
                    ({s4DeltaDeg}°, {s4Cos.toFixed(4)})
                  </text>
                </svg>
              </div>

              {/* Bridge to STEP 05 */}
              <div className="mt-5 flex flex-col gap-1.5 border-t border-slate-800/80 pt-3.5 sm:flex-row sm:items-baseline sm:gap-3">
                <span className="w-fit shrink-0 rounded bg-amber-500/15 px-2 py-0.5 font-mono text-[11px] font-semibold text-amber-300">
                  다음 단계 연결 →
                </span>
                <p className="text-xs leading-relaxed text-slate-300 break-keep sm:text-sm">
                  2차원 평면에서는 이해가 되지만, 실제 뉴스그룹 데이터는 33,297차원이다. 33,297차원에서도 똑같이 사잇각 θ를 잴 수 있는 이유를{' '}
                  <strong className="font-semibold text-slate-100">&apos;다차원 확장(STEP 05)&apos;</strong>에서 확인한다.
                </p>
              </div>
            </article>

            {/* STEP 05: Why Angles Work in 33,297 Dimensions */}
            <article className="rounded-xl border border-slate-800 bg-[#111827] p-5 sm:p-6">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <div className="flex items-baseline gap-2.5">
                  <span className="font-mono text-xs font-semibold text-sky-400 tabular-nums">
                    STEP 05
                  </span>
                  <h3 className="text-base font-bold text-slate-100 break-keep sm:text-lg">
                    다차원(33,297차원)에서도 각도 측정이 가능한 이유
                  </h3>
                </div>
                <div className="flex items-center gap-3">
                  <span className="text-xs text-slate-400">
                    원점과 두 벡터가 만드는 단 하나의 2차원 평면
                  </span>
                  <button
                    type="button"
                    onClick={() => {
                      setS5Theta(34);
                      setS5Tilt(10);
                      setS5Dim(33297);
                    }}
                    aria-label="STEP 05 기본값 복원"
                    className="inline-flex items-center gap-1 rounded-md border border-slate-700/80 bg-[#090E1A] px-2.5 py-1 text-[11px] text-slate-400 hover:text-slate-200 transition-colors cursor-pointer"
                  >
                    <RotateCcw className="h-3 w-3" aria-hidden="true" />
                    <span>초기화</span>
                  </button>
                </div>
              </div>

              {/* Top: 3-Part Narrative ([목적] / [핵심 원리] + Formula) + Sliders + Dimension Selector */}
              <div className="mt-4 space-y-3.5">
                <div className="flex flex-col gap-1.5 rounded-lg border border-slate-800/80 bg-[#0D1424] px-3.5 py-2.5 sm:flex-row sm:items-baseline sm:gap-3">
                  <span className="w-fit shrink-0 rounded bg-sky-500/15 px-2 py-0.5 font-mono text-[11px] font-semibold text-sky-300">
                    목적
                  </span>
                  <p className="text-sm font-medium text-slate-100 break-keep">
                    2차원에서 확인한 코사인 유사도 원리가 실제 33,297차원 어휘 공간에서도 예외 없이 동일하게 성립함을 확인한다.
                  </p>
                </div>

                <div className="rounded-lg border border-slate-800/90 bg-[#090E1A] px-4 py-2.5 font-mono text-xs text-emerald-300 tabular-nums sm:text-sm">
                  span{'{'} d̂, q̂ {'}'} ≅ ℝ²   ⇒   cos θ = Σ(i=1..{s5Dim.toLocaleString()}) d̂ᵢ q̂ᵢ
                </div>

                <div className="flex flex-col gap-1.5 sm:flex-row sm:items-baseline sm:gap-3">
                  <span className="w-fit shrink-0 rounded bg-slate-800 px-2 py-0.5 font-mono text-[11px] font-semibold text-slate-300">
                    핵심 원리
                  </span>
                  <p className="text-sm leading-relaxed text-slate-300 break-keep">
                    차원이 아무리 높아도 원점 O와 두 벡터(<code className="font-mono text-emerald-300">d̂</code>,{' '}
                    <code className="font-mono text-sky-300">q̂</code>)가 이루는 공간은 항상{' '}
                    <strong className="font-semibold text-slate-100">단 하나의 2차원 평면(span{'{'}d̂, q̂{'}'})</strong>으로 결정된다. 따라서 33,297차원에서도 두 문서의 사잇각 θ는 그 2차원 단면 위에서 유일하게 정의된다.
                  </p>
                </div>

                <div className="space-y-3.5 rounded-lg border border-slate-800/80 bg-[#0B1120] p-4">
                  <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                    <SliderRow
                      id="s5-theta"
                      label="2D 평면 내 사잇각 (θ)"
                      value={s5Theta}
                      min={0}
                      max={90}
                      step={1}
                      displayValue={`${s5Theta}°`}
                      accent="emerald"
                      onChange={setS5Theta}
                    />
                    <SliderRow
                      id="s5-tilt"
                      label="고차원 속 2D 평면 기울기 (φ)"
                      value={s5Tilt}
                      min={-24}
                      max={24}
                      step={1}
                      displayValue={`${s5Tilt >= 0 ? '+' : ''}${s5Tilt}°`}
                      accent="sky"
                      onChange={setS5Tilt}
                    />
                  </div>

                  <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-800/80 pt-3 text-xs">
                    <span className="text-slate-400">임베딩 공간 차원 수 (|V|)</span>
                    <div className="flex items-center gap-1 rounded-md bg-[#090E1A] p-0.5">
                      {HIGH_DIM_OPTIONS.map((dim) => (
                        <button
                          key={dim}
                          type="button"
                          onClick={() => setS5Dim(dim)}
                          className={`rounded px-3 py-1 font-mono text-xs font-medium transition-colors cursor-pointer tabular-nums ${
                            s5Dim === dim
                              ? 'bg-slate-800 text-sky-300'
                              : 'text-slate-400 hover:text-slate-200'
                          }`}
                        >
                          {dim.toLocaleString()}D
                        </button>
                      ))}
                    </div>
                  </div>
                </div>

                <div className="rounded-lg bg-[#090E1A] px-4 py-2.5 font-mono text-xs leading-relaxed text-slate-300 tabular-nums sm:text-[13px]">
                  <span>
                    공간 <span className="text-sky-300">ℝ^{s5Dim.toLocaleString()}</span> · 평면
                    기울기 <span className="text-sky-300">{s5Tilt >= 0 ? '+' : ''}{s5Tilt}°</span>{' '}
                    (회전 불변)
                  </span>
                  <span className="mx-2.5 text-slate-600">|</span>
                  <span className="text-slate-200">
                    단면 사잇각 θ = <span className="text-emerald-300">{s5Theta}°</span>
                    <span className="mx-2 text-slate-600">→</span>
                    내적 Σ d̂ᵢ q̂ᵢ = cos({s5Theta}°) ={' '}
                    <span className="font-semibold text-emerald-400">{s5Cos.toFixed(4)}</span>
                  </span>
                </div>
              </div>

              {/* Bottom: Large Full-Width Dynamic Tilted 2D Plane inside N-D Space SVG */}
              <div className="mt-5 flex items-center justify-center rounded-xl border border-slate-800/80 bg-[#0B1120] p-4 sm:p-6">
                <svg
                  viewBox="0 0 660 290"
                  className="h-[260px] w-full max-w-[820px] sm:h-[310px]"
                  role="img"
                  aria-label="고차원 공간 속에서 회전해도 유지되는 원점과 두 벡터의 2차원 단면 평면 대형 도식"
                >
                  {/* Ambient high-dimensional coordinate axes */}
                  <line x1={s5Ox} y1={s5Oy} x2={s5Ox} y2={22} stroke="#334155" strokeWidth="1.4" strokeDasharray="4 4" />
                  <line x1={s5Ox} y1={s5Oy} x2={52} y2={262} stroke="#334155" strokeWidth="1.4" strokeDasharray="4 4" />
                  <line x1={s5Ox} y1={s5Oy} x2={610} y2={236} stroke="#334155" strokeWidth="1.4" strokeDasharray="4 4" />
                  <line x1={s5Ox} y1={s5Oy} x2={66} y2={116} stroke="#1E293B" strokeWidth="1.2" strokeDasharray="3 5" />
                  <line x1={s5Ox} y1={s5Oy} x2={560} y2={84} stroke="#1E293B" strokeWidth="1.2" strokeDasharray="3 5" />

                  <text x={s5Ox + 10} y={32} fill="#64748B" fontSize="12" fontFamily="IBM Plex Mono, monospace">
                    고차원 좌표축 x₁ … x_{s5Dim.toLocaleString()} (ℝ^{s5Dim.toLocaleString()})
                  </text>

                  {/* Tilted 2D plane span{d̂, q̂} */}
                  <polygon
                    points={`${pC0.x.toFixed(1)},${pC0.y.toFixed(1)} ${pC1.x.toFixed(1)},${pC1.y.toFixed(1)} ${pC2.x.toFixed(1)},${pC2.y.toFixed(1)} ${pC3.x.toFixed(1)},${pC3.y.toFixed(1)}`}
                    fill="#0EA5E9"
                    fillOpacity="0.11"
                    stroke="#38BDF8"
                    strokeOpacity="0.55"
                    strokeWidth="1.6"
                  />
                  <text
                    x={Math.min(Math.max(pC2.x - 156, 310), 474)}
                    y={Math.max(pC2.y + 22, 50)}
                    fill="#7DD3FC"
                    fontSize="12.5"
                    fontWeight="600"
                    fontFamily="IBM Plex Mono, monospace"
                  >
                    유일한 2D 단면 span{'{'}d̂, q̂{'}'}
                  </text>

                  {/* Angle arc inside tilted 2D plane */}
                  {s5Theta > 0 && (
                    <path d={s5ArcPts} fill="none" stroke="#F8FAFC" strokeWidth="2.2" />
                  )}
                  <text
                    x={s5LabelPt.x}
                    y={s5LabelPt.y}
                    fill="#F8FAFC"
                    fontSize="13.5"
                    fontWeight="700"
                    fontFamily="IBM Plex Mono, monospace"
                  >
                    θ={s5Theta}°
                  </text>

                  {/* Origin */}
                  <circle cx={s5Ox} cy={s5Oy} r="4.5" fill="#CBD5E1" />
                  <text x={s5Ox - 20} y={s5Oy + 18} fill="#CBD5E1" fontSize="12.5" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
                    O
                  </text>

                  {/* q̂ vector in tilted plane */}
                  <line x1={s5Ox} y1={s5Oy} x2={s5QTip.x} y2={s5QTip.y} stroke="#38BDF8" strokeWidth="3.2" />
                  <circle cx={s5QTip.x} cy={s5QTip.y} r="5.5" fill="#38BDF8" />
                  <text
                    x={Math.min(s5QTip.x + 10, 588)}
                    y={s5QTip.y + 5}
                    fill="#38BDF8"
                    fontSize="13.5"
                    fontWeight="700"
                    fontFamily="IBM Plex Mono, monospace"
                  >
                    q̂ (Query)
                  </text>

                  {/* d̂ vector in tilted plane */}
                  <line x1={s5Ox} y1={s5Oy} x2={s5DTip.x} y2={s5DTip.y} stroke="#34D399" strokeWidth="3.2" />
                  <circle cx={s5DTip.x} cy={s5DTip.y} r="5.5" fill="#34D399" />
                  <text
                    x={Math.min(s5DTip.x + 10, 588)}
                    y={Math.max(s5DTip.y - 6, 30)}
                    fill="#34D399"
                    fontSize="13.5"
                    fontWeight="700"
                    fontFamily="IBM Plex Mono, monospace"
                  >
                    d̂ (Doc)
                  </text>

                  {/* Bottom invariance callout */}
                  <text x="20" y="278" fill="#34D399" fontSize="12" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
                    평면 기울기 φ={s5Tilt >= 0 ? '+' : ''}{s5Tilt}° 회전에도 불변 · cos({s5Theta}°) = {s5Cos.toFixed(4)} ({s5Dim.toLocaleString()}차원 동일)
                  </text>
                </svg>
              </div>

              {/* Final Conclusion */}
              <div className="mt-5 flex flex-col gap-1.5 border-t border-emerald-500/25 pt-3.5 sm:flex-row sm:items-baseline sm:gap-3">
                <span className="w-fit shrink-0 rounded bg-emerald-500/15 px-2 py-0.5 font-mono text-[11px] font-semibold text-emerald-300">
                  최종 결론
                </span>
                <p className="text-xs leading-relaxed text-slate-200 break-keep sm:text-sm">
                  결과적으로 33,297차원 전체 문서 검색도 NumPy 행렬 곱 한 줄(
                  <code className="font-mono text-emerald-300">scores = D_hat @ q_hat</code>)만으로 정확한 코사인 유사도를 계산할 수 있다.
                </p>
              </div>
            </article>
          </div>
        </div>

        {/* Independent Interactive Experience Card: L2 Unit-Vector Cosine Space (Stacked Top Controls + Large Bottom Diagram) */}
        <div className="mt-8 rounded-xl border border-slate-800 bg-[#111827] p-5 sm:p-6">
          {/* Top: Header + Document Selector + Live Dot-Product Formula */}
          <div className="space-y-4">
            <div className="flex flex-wrap items-start justify-between gap-4">
              <div>
                <p className="font-mono text-xs font-medium text-sky-400">
                  인터랙티브 체험 · L2 단위 벡터 코사인 공간
                </p>
                <h3 className="mt-1 text-base font-bold text-slate-100 sm:text-lg">
                  실제 문서 예시(D1·D2·D3)에 따른 사잇각 θ와 내적 cos(θ) 비교
                </h3>
                <p className="mt-1 text-xs leading-relaxed text-slate-400 break-keep sm:text-sm">
                  아래 문서를 바꿔가며 두 단위 벡터의 사잇각이 벌어질 때 내적(
                  <code className="font-mono text-slate-300">d̂ · q̂</code>)이 어떻게 감소하는지 큰
                  도식에서 직접 확인하세요.
                </p>
              </div>

              <div className="shrink-0 rounded-lg border border-slate-800 bg-[#090E1A] px-4 py-2 text-right font-mono tabular-nums">
                <div className="text-[11px] text-slate-400">cos({deltaDeg}°) = d̂ · q̂</div>
                <div className="text-2xl font-semibold text-emerald-400">{cosSim.toFixed(4)}</div>
              </div>
            </div>

            {/* D1 / D2 / D3 Selector */}
            <div className="flex flex-wrap items-center gap-1.5 rounded-lg bg-[#090E1A] p-1">
              {PREVIEW_VECTORS.map((vec) => {
                const isSelected = vec.id === active.id;
                return (
                  <button
                    key={vec.id}
                    type="button"
                    onClick={() => setSelectedId(vec.id)}
                    className={`flex-1 whitespace-nowrap rounded-md px-3 py-2 text-xs font-medium transition-colors cursor-pointer sm:text-sm ${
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

            {/* Live Dot-Product Coordinate Breakdown + Commentary */}
            <div className="rounded-lg border border-slate-800/80 bg-[#090E1A] px-4 py-3 text-xs sm:text-[13px]">
              <div className="flex flex-wrap items-center justify-between gap-2 text-slate-400">
                <span>
                  실시간 내적 분해 · <span className="font-mono text-slate-200">{active.shortLabel}</span> ({active.topic})
                </span>
                <span className="font-mono text-sky-300 tabular-nums">θ = {deltaDeg}°</span>
              </div>
              <div className="mt-1.5 font-mono leading-relaxed text-slate-300 tabular-nums">
                <span className="text-sky-400">q̂</span> = ({qxCoord.toFixed(4)}, {qyCoord.toFixed(4)})
                <span className="mx-2 text-slate-600">|</span>
                <span className="text-emerald-400">d̂</span> = ({dxCoord.toFixed(4)}, {dyCoord.toFixed(4)})
                <span className="mx-2 text-slate-600">⇒</span>
                d̂ · q̂ = ({dxCoord.toFixed(3)} × {qxCoord.toFixed(3)}) + ({dyCoord.toFixed(3)} ×{' '}
                {qyCoord.toFixed(3)}) ={' '}
                <span className="font-semibold text-emerald-400">{cosSim.toFixed(4)}</span>
              </div>
              <p className="mt-2 border-t border-slate-800/80 pt-2 text-xs leading-relaxed text-slate-300 break-keep sm:text-sm">
                {active.intuition}
              </p>
            </div>
          </div>

          {/* Bottom: Large Full-Width Unit-Circle Cosine Space SVG */}
          <div className="mt-5 flex items-center justify-center rounded-xl border border-slate-800/80 bg-[#0B1120] p-4 sm:p-6">
            <svg
              viewBox="0 0 460 300"
              className="h-[260px] w-full max-w-[580px] sm:h-[320px]"
              role="img"
              aria-label="L2 정규화된 질의 벡터와 문서 벡터 간의 코사인 유사도 각도 대형 시각화"
            >
              {/* Coordinate axes */}
              <line x1={ox} y1={24} x2={ox} y2={oy} stroke="#475569" strokeWidth="1.5" />
              <line x1={ox} y1={oy} x2={370} y2={oy} stroke="#475569" strokeWidth="1.5" />

              {/* Unit circle quarter arc (||x||2 = 1.0) */}
              <path
                d={`M ${ox} ${oy - r} A ${r} ${r} 0 0 1 ${ox + r} ${oy}`}
                fill="none"
                stroke="#334155"
                strokeWidth="1.8"
                strokeDasharray="5 4"
              />
              <text
                x={ox + r - 68}
                y={oy - r + 18}
                fill="#94A3B8"
                fontSize="12"
                fontFamily="IBM Plex Mono, monospace"
              >
                ||x̂||₂ = 1.0
              </text>

              {/* Non-selected doc rays */}
              {PREVIEW_VECTORS.filter((v) => v.id !== active.id).map((v) => {
                const vx = ox + r * Math.cos(toRad(v.angleDeg));
                const vy = oy - r * Math.sin(toRad(v.angleDeg));
                return (
                  <g key={v.id} opacity="0.38">
                    <line x1={ox} y1={oy} x2={vx} y2={vy} stroke="#64748B" strokeWidth="1.8" />
                    <circle cx={vx} cy={vy} r="4.5" fill="#64748B" />
                    <text
                      x={vx + 8}
                      y={vy - 4}
                      fill="#94A3B8"
                      fontSize="11.5"
                      fontFamily="IBM Plex Mono, monospace"
                    >
                      {v.label}
                    </text>
                  </g>
                );
              })}

              {/* Angle sector fill & arc */}
              <path
                d={`M ${ox} ${oy} L ${a1x} ${a1y} A ${ar} ${ar} 0 0 0 ${a2x} ${a2y} Z`}
                fill="#38BDF8"
                fillOpacity="0.12"
              />
              <path
                d={`M ${a1x} ${a1y} A ${ar} ${ar} 0 0 0 ${a2x} ${a2y}`}
                fill="none"
                stroke="#38BDF8"
                strokeWidth="2.2"
              />
              <text
                x={ox + (ar + 20) * Math.cos(midRad)}
                y={oy - (ar + 20) * Math.sin(midRad)}
                fill="#7DD3FC"
                fontSize="13.5"
                fontWeight="700"
                fontFamily="IBM Plex Mono, monospace"
              >
                θ={deltaDeg}°
              </text>

              {/* Origin */}
              <circle cx={ox} cy={oy} r="4" fill="#94A3B8" />
              <text x={ox - 20} y={oy + 18} fill="#94A3B8" fontSize="12" fontFamily="IBM Plex Mono, monospace">
                O
              </text>

              {/* Query unit vector */}
              <line x1={ox} y1={oy} x2={qx} y2={qy} stroke="#38BDF8" strokeWidth="3.2" />
              <circle cx={qx} cy={qy} r="6" fill="#38BDF8" />
              <text
                x={qx + 10}
                y={qy + 5}
                fill="#38BDF8"
                fontSize="13"
                fontWeight="700"
                fontFamily="IBM Plex Mono, monospace"
              >
                q̂ (Query)
              </text>

              {/* Active Document unit vector */}
              <line x1={ox} y1={oy} x2={dx} y2={dy} stroke="#34D399" strokeWidth="3.2" />
              <circle cx={dx} cy={dy} r="6" fill="#34D399" />
              <text
                x={dx + 10}
                y={dy - 6}
                fill="#34D399"
                fontSize="13"
                fontWeight="700"
                fontFamily="IBM Plex Mono, monospace"
              >
                d̂ ({active.label})
              </text>

              {/* Axis labels */}
              <text x={320} y={oy + 22} fill="#64748B" fontSize="12" fontFamily="IBM Plex Mono, monospace">
                space 축
              </text>
              <text x={ox - 54} y={18} fill="#64748B" fontSize="12" fontFamily="IBM Plex Mono, monospace">
                sport 축
              </text>
            </svg>
          </div>
        </div>

        {/* Area 2: TF-IDF -> Cosine Dot Product Summary (1:1 Code Execution Order Mapping) */}
        <div className="mt-12 border-t border-slate-800/80 pt-10">
          <div className="flex flex-col gap-1 sm:flex-row sm:items-end sm:justify-between">
            <div>
              <h2 className="text-lg font-bold tracking-tight text-slate-100 sm:text-xl">
                2. TF-IDF → 코사인 내적 연결 요약 (실제 코드 순서 1:1 매핑)
              </h2>
              <p className="mt-1 text-xs leading-relaxed text-slate-400 break-keep sm:text-sm">
                노트북 구현(<code className="font-mono text-slate-300">CustomTfidfVectorizer</code>{' '}
                → <code className="font-mono text-slate-300">DocumentSearchEngine</code>)에서
                위의 수학 원리가 실행되는 정확한 5단계 순서입니다.
              </p>
            </div>
            <span className="font-mono text-xs text-emerald-400 tabular-nums">
              fit → count_matrix → TF×IDF → L2 → D̂ @ q̂
            </span>
          </div>

          <div className="mt-5 grid grid-cols-1 gap-3.5 md:grid-cols-2 lg:grid-cols-5">
            {PIPELINE_CODE_MAPPING.map((stage, idx) => (
              <div
                key={stage.step}
                className="relative flex flex-col justify-between rounded-xl border border-slate-800 bg-[#111827] p-4"
              >
                <div>
                  <div className="flex items-center justify-between gap-2 font-mono text-[11px]">
                    <span className="font-semibold text-sky-400 tabular-nums">{stage.step}</span>
                    <span className="text-slate-500">{stage.phase}</span>
                  </div>

                  <div className="mt-2 font-mono text-xs font-semibold text-emerald-300">
                    {stage.method}
                  </div>

                  <h3 className="mt-1 text-sm font-bold text-slate-100 break-keep">
                    {stage.title}
                  </h3>

                  <div className="mt-2.5 rounded-md border border-slate-800/90 bg-[#090E1A] px-2.5 py-2 font-mono text-[11px] text-sky-200 break-words tabular-nums">
                    {stage.formula}
                  </div>

                  <p className="mt-2.5 text-xs leading-relaxed text-slate-400 break-keep">
                    {stage.detail}
                  </p>
                </div>

                <div className="mt-3 border-t border-slate-800/80 pt-2.5">
                  <div className="font-mono text-[10.5px] leading-snug text-slate-300 break-all">
                    {stage.codeLine}
                  </div>
                </div>

                {/* Desktop directional connector */}
                {idx < PIPELINE_CODE_MAPPING.length - 1 && (
                  <div
                    aria-hidden="true"
                    className="pointer-events-none hidden lg:flex absolute -right-2.5 top-1/2 z-10 h-5 w-5 -translate-y-1/2 items-center justify-center rounded-full border border-slate-700 bg-[#090E1A] text-[10px] font-mono text-sky-400"
                  >
                    →
                  </div>
                )}
              </div>
            ))}
          </div>

          {/* Single Bottom Deep-Link Button */}
          <div className="mt-8 flex justify-center">
            <button
              type="button"
              onClick={() => onNavigate('simulator')}
              className="inline-flex items-center gap-2 whitespace-nowrap rounded-lg bg-sky-500 px-6 py-3 text-sm font-semibold text-slate-950 hover:bg-sky-400 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-400 transition-colors cursor-pointer"
            >
              <span>04 시뮬레이터에서 직접 계산해보기</span>
              <ArrowRight className="h-4 w-4" aria-hidden="true" />
            </button>
          </div>
        </div>
      </div>
    </section>
  );
}
