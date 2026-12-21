import { useMemo, useState, type MouseEvent } from 'react';

const K1 = 1.5;
const B = 0.75;
const X_MAX = 20;
const Y_MAX = 8;

const SVG_W = 420;
const SVG_H = 232;
const PAD_L = 42;
const PAD_R = 16;
const PAD_T = 18;
const PAD_B = 34;
const PLOT_W = SVG_W - PAD_L - PAD_R;
const PLOT_H = SVG_H - PAD_T - PAD_B;

const LENGTH_PRESETS = [
  { ratio: 0.5, label: '0.5× (짧음)' },
  { ratio: 1.0, label: '1.0× (평균)' },
  { ratio: 2.0, label: '2.0× (김)' },
] as const;

function xOf(tf: number): number {
  return PAD_L + (tf / X_MAX) * PLOT_W;
}

function yOf(weight: number): number {
  return PAD_T + (1 - weight / Y_MAX) * PLOT_H;
}

function bm25TfWeight(tf: number, lenRatio: number): number {
  if (tf <= 0) return 0;
  const normLen = 1 - B + B * lenRatio;
  return (tf * (K1 + 1)) / (tf + K1 * normLen);
}

function logTfWeight(tf: number): number {
  if (tf <= 0) return 0;
  return 1 + Math.log(tf);
}

export function TfCurveComparisonChart() {
  const [lenRatio, setLenRatio] = useState<number>(1.0);
  const [activeTf, setActiveTf] = useState<number>(10);

  const { logPath, bm25Path } = useMemo(() => {
    const logPoints: string[] = [];
    const bm25Points: string[] = [];

    // BM25 starts smoothly at tf = 0
    for (let step = 0; step <= 80; step += 1) {
      const tf = (step / 80) * X_MAX;
      const x = xOf(tf).toFixed(2);
      const y = yOf(bm25TfWeight(tf, lenRatio)).toFixed(2);
      bm25Points.push(`${step === 0 ? 'M' : 'L'} ${x} ${y}`);
    }

    // Log TF (1 + ln(tf)) is defined for tf >= 1 (0 when tf = 0)
    for (let step = 0; step <= 76; step += 1) {
      const tf = 1 + (step / 76) * (X_MAX - 1);
      const x = xOf(tf).toFixed(2);
      const y = yOf(logTfWeight(tf)).toFixed(2);
      logPoints.push(`${step === 0 ? 'M' : 'L'} ${x} ${y}`);
    }

    return {
      logPath: logPoints.join(' '),
      bm25Path: bm25Points.join(' '),
    };
  }, [lenRatio]);

  const handleMouseMove = (e: MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    if (rect.width <= 0) return;
    const svgX = ((e.clientX - rect.left) / rect.width) * SVG_W;
    const clampedX = Math.max(PAD_L, Math.min(PAD_L + PLOT_W, svgX));
    const tfFloat = ((clampedX - PAD_L) / PLOT_W) * X_MAX;
    const tfInt = Math.max(1, Math.min(X_MAX, Math.round(tfFloat)));
    setActiveTf(tfInt);
  };

  const rawVal = activeTf;
  const logVal = logTfWeight(activeTf);
  const bm25Val = bm25TfWeight(activeTf, lenRatio);
  const asymptoteY = yOf(K1 + 1);
  const crosshairX = xOf(activeTf);

  return (
    <div className="rounded-lg border border-slate-800 bg-[#090E1A] p-3.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h4 className="text-xs font-semibold text-slate-100">
            Raw · Log · BM25 가중치 곡선 비교
          </h4>
          <p className="mt-0.5 text-[10px] text-slate-400">
            그래프에 마우스를 올려 단어 반복 횟수(<code className="font-mono">tf</code>)별 가중치 변화 확인
          </p>
        </div>

        {/* Document length ratio toggle to demonstrate BM25 b=0.75 */}
        <div
          className="inline-flex items-center rounded border border-slate-800 bg-[#0D1424] p-0.5 font-mono text-[10px]"
          role="group"
          aria-label="BM25 문서 길이 비율 선택"
        >
          <span className="px-1.5 text-slate-500">|d|/avgdl</span>
          {LENGTH_PRESETS.map((preset) => {
            const active = lenRatio === preset.ratio;
            return (
              <button
                key={preset.ratio}
                type="button"
                onClick={() => setLenRatio(preset.ratio)}
                className={`rounded px-1.5 py-0.5 transition-colors ${
                  active
                    ? 'bg-emerald-500/20 font-semibold text-emerald-300'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {preset.ratio.toFixed(1)}×
              </button>
            );
          })}
        </div>
      </div>

      {/* Live readout bar for current tf */}
      <div className="mt-2.5 flex flex-wrap items-center justify-between gap-1.5 rounded border border-slate-800/80 bg-[#0D1424] px-2.5 py-1.5 font-mono text-[10.5px] tabular-nums">
        <span className="font-semibold text-slate-200">tf = {activeTf}</span>
        <div className="flex flex-wrap items-center gap-3">
          <span className="text-amber-300">
            Raw <strong className="font-semibold">{rawVal.toFixed(2)}</strong>
          </span>
          <span className="text-sky-300">
            Log <strong className="font-semibold">{logVal.toFixed(2)}</strong>
          </span>
          <span className="text-emerald-300">
            BM25 <strong className="font-semibold">{bm25Val.toFixed(2)}</strong>
          </span>
        </div>
      </div>

      {/* SVG Line Chart */}
      <div className="mt-2">
        <svg
          viewBox={`0 0 ${SVG_W} ${SVG_H}`}
          className="h-auto w-full select-none cursor-crosshair"
          role="img"
          aria-label="단어 출현 횟수 tf 증가에 따른 Raw TF 선형 증가, Log TF 로그 스케일, BM25 포화 곡선 비교 그래프"
          onMouseMove={handleMouseMove}
          onMouseLeave={() => setActiveTf(10)}
        >
          <defs>
            <marker
              id="tf-axis-arrow"
              viewBox="0 0 8 8"
              refX="6"
              refY="4"
              markerWidth="5.5"
              markerHeight="5.5"
              orient="auto-start-reverse"
            >
              <path d="M 0 1 L 7 4 L 0 7 z" fill="#64748B" />
            </marker>
          </defs>

          {/* Horizontal Gridlines & Y ticks */}
          {[0, 2, 4, 6, 8].map((val) => {
            const y = yOf(val);
            return (
              <g key={`y-${val}`}>
                <line
                  x1={PAD_L}
                  y1={y}
                  x2={PAD_L + PLOT_W}
                  y2={y}
                  stroke="#1E293B"
                  strokeWidth="1"
                />
                <text
                  x={PAD_L - 7}
                  y={y + 3}
                  textAnchor="end"
                  fill="#64748B"
                  fontSize="9"
                  fontFamily="IBM Plex Mono, monospace"
                >
                  {val}
                </text>
              </g>
            );
          })}

          {/* Vertical Gridlines & X ticks */}
          {[0, 5, 10, 15, 20].map((tf) => {
            const x = xOf(tf);
            return (
              <g key={`x-${tf}`}>
                <line
                  x1={x}
                  y1={PAD_T}
                  x2={x}
                  y2={PAD_T + PLOT_H}
                  stroke="#1E293B"
                  strokeWidth="1"
                />
                <text
                  x={x}
                  y={PAD_T + PLOT_H + 13}
                  textAnchor="middle"
                  fill="#64748B"
                  fontSize="9"
                  fontFamily="IBM Plex Mono, monospace"
                >
                  {tf}
                </text>
              </g>
            );
          })}

          {/* Axes with arrow tips */}
          <line
            x1={PAD_L}
            y1={PAD_T + PLOT_H}
            x2={PAD_L + PLOT_W + 6}
            y2={PAD_T + PLOT_H}
            stroke="#64748B"
            strokeWidth="1.25"
            markerEnd="url(#tf-axis-arrow)"
          />
          <line
            x1={PAD_L}
            y1={PAD_T + PLOT_H}
            x2={PAD_L}
            y2={PAD_T - 6}
            stroke="#64748B"
            strokeWidth="1.25"
            markerEnd="url(#tf-axis-arrow)"
          />

          {/* Axis Labels */}
          <text
            x={PAD_L + PLOT_W / 2}
            y={SVG_H - 4}
            textAnchor="middle"
            fill="#94A3B8"
            fontSize="9.5"
            fontFamily="Noto Sans KR, sans-serif"
          >
            단어 출현 횟수 (tf)
          </text>
          <text
            x="13"
            y={PAD_T + PLOT_H / 2}
            textAnchor="middle"
            fill="#94A3B8"
            fontSize="9.5"
            fontFamily="Noto Sans KR, sans-serif"
            transform={`rotate(-90 13 ${PAD_T + PLOT_H / 2})`}
          >
            TF 가중치
          </text>

          {/* BM25 Asymptote (y = k1 + 1 = 2.5) */}
          <line
            x1={PAD_L}
            y1={asymptoteY}
            x2={PAD_L + PLOT_W}
            y2={asymptoteY}
            stroke="#10B981"
            strokeOpacity="0.45"
            strokeWidth="1"
            strokeDasharray="4 3"
          />
          <text
            x={PAD_L + PLOT_W - 2}
            y={asymptoteY - 4}
            textAnchor="end"
            fill="#6EE7B7"
            fillOpacity="0.85"
            fontSize="8.5"
            fontFamily="IBM Plex Mono, monospace"
          >
            상한 k₁+1 = 2.5
          </text>

          {/* Active tf vertical guide */}
          <line
            x1={crosshairX}
            y1={PAD_T}
            x2={crosshairX}
            y2={PAD_T + PLOT_H}
            stroke="#475569"
            strokeWidth="1"
            strokeDasharray="2 2"
          />

          {/* Curve 1: Raw TF (Linear: y = tf, clipped at y = 8) */}
          <line
            x1={xOf(0)}
            y1={yOf(0)}
            x2={xOf(Y_MAX)}
            y2={yOf(Y_MAX)}
            stroke="#F59E0B"
            strokeWidth="2.2"
            strokeLinecap="round"
          />
          <text
            x={xOf(Y_MAX) + 7}
            y={yOf(Y_MAX) + 12}
            fill="#FCD34D"
            fontSize="9.5"
            fontWeight="700"
            fontFamily="IBM Plex Mono, monospace"
          >
            Raw TF (선형 증가)
          </text>

          {/* Curve 2: Log TF (1 + ln(tf)) */}
          <path
            d={logPath}
            fill="none"
            stroke="#38BDF8"
            strokeWidth="2.4"
            strokeLinecap="round"
          />
          <text
            x={PAD_L + PLOT_W - 2}
            y={yOf(logTfWeight(X_MAX)) - 7}
            textAnchor="end"
            fill="#7DD3FC"
            fontSize="9.5"
            fontWeight="700"
            fontFamily="IBM Plex Mono, monospace"
          >
            Log TF (1 + ln tf)
          </text>

          {/* Curve 3: BM25 Saturation */}
          <path
            d={bm25Path}
            fill="none"
            stroke="#10B981"
            strokeWidth="2.5"
            strokeLinecap="round"
          />
          <text
            x={PAD_L + PLOT_W - 2}
            y={yOf(bm25TfWeight(X_MAX, lenRatio)) + 15}
            textAnchor="end"
            fill="#34D399"
            fontSize="9.5"
            fontWeight="700"
            fontFamily="IBM Plex Mono, monospace"
          >
            BM25 포화 ({lenRatio.toFixed(1)}×)
          </text>

          {/* Reference point at tf = 1 (all three meet at y=1 when |d|=avgdl) */}
          {lenRatio === 1.0 && (
            <circle
              cx={xOf(1)}
              cy={yOf(1)}
              r="2.6"
              fill="#E2E8F0"
              stroke="#090E1A"
              strokeWidth="1"
            />
          )}

          {/* Active Hover Dots */}
          {rawVal <= Y_MAX && (
            <circle
              cx={crosshairX}
              cy={yOf(rawVal)}
              r="3.5"
              fill="#F59E0B"
              stroke="#090E1A"
              strokeWidth="1.2"
            />
          )}
          <circle
            cx={crosshairX}
            cy={yOf(logVal)}
            r="3.5"
            fill="#38BDF8"
            stroke="#090E1A"
            strokeWidth="1.2"
          />
          <circle
            cx={crosshairX}
            cy={yOf(bm25Val)}
            r="3.5"
            fill="#10B981"
            stroke="#090E1A"
            strokeWidth="1.2"
          />
        </svg>
      </div>
    </div>
  );
}
