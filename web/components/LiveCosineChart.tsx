import { DocumentVectorResult } from '../utils/nlpEngine';

interface LiveCosineChartProps {
  rankedDocuments: DocumentVectorResult[];
  isQueryZeroVector: boolean;
  activeDocId: number | null;
  onSelectDoc: (docId: number) => void;
  onHoverDoc: (docId: number | null) => void;
}

interface PlottedVector {
  doc: DocumentVectorResult;
  rank: number;
  cosSim: number;
  thetaDeg: number;
  thetaRad: number;
  tipX: number;
  tipY: number;
  labelX: number;
  labelY: number;
  isOrthogonal: boolean;
}

const VECTOR_PALETTE = [
  '#34D399', // #1 emerald
  '#38BDF8', // #2 sky
  '#818CF8', // #3 indigo
  '#FBBF24', // #4 amber
  '#94A3B8', // #5 slate
];

export function LiveCosineChart({
  rankedDocuments,
  isQueryZeroVector,
  activeDocId,
  onSelectDoc,
  onHoverDoc,
}: LiveCosineChartProps) {
  // SVG coordinate space: 720 x 320, origin at bottom-left-center so labels have generous room on right & top
  const ox = 92;
  const oy = 266;
  const radius = 196;

  // Build plotted vectors from real-time cosine scores
  const rawVectors = rankedDocuments.map((doc, idx) => {
    const clampedCos = Math.max(0, Math.min(1, doc.cosineScore));
    const isOrthogonal = isQueryZeroVector || clampedCos <= 1e-12;
    const thetaRad = isOrthogonal ? Math.PI / 2 : Math.acos(clampedCos);
    const thetaDeg = isOrthogonal ? 90.0 : (thetaRad * 180) / Math.PI;
    const tipX = ox + radius * Math.cos(thetaRad);
    const tipY = oy - radius * Math.sin(thetaRad);

    return {
      doc,
      rank: idx + 1,
      cosSim: clampedCos,
      thetaDeg,
      thetaRad,
      tipX,
      tipY,
      isOrthogonal,
    };
  });

  // Compute collision-free right-column / top-offset label positions sorted top-to-bottom by tipY
  const sortedByY = [...rawVectors].sort((a, b) => a.tipY - b.tipY || a.rank - b.rank);
  const minGapY = 34;
  const minY = 36;
  const maxY = oy - 16;

  const assignedY = new Map<number, number>();
  let cursorY = minY;
  for (const v of sortedByY) {
    const desiredY = Math.max(minY, Math.min(maxY, v.tipY));
    const placedY = Math.max(cursorY, desiredY);
    assignedY.set(v.doc.docId, placedY);
    cursorY = placedY + minGapY;
  }
  // Backward pass if pushed past maxY
  if (cursorY - minGapY > maxY) {
    let revCursor = maxY;
    for (let i = sortedByY.length - 1; i >= 0; i -= 1) {
      const id = sortedByY[i].doc.docId;
      const cur = assignedY.get(id)!;
      if (cur > revCursor) {
        assignedY.set(id, revCursor);
      }
      revCursor = Math.min(revCursor, assignedY.get(id)!) - minGapY;
    }
  }

  const plotted: PlottedVector[] = rawVectors.map((v) => ({
    ...v,
    labelX: 356,
    labelY: assignedY.get(v.doc.docId) ?? v.tipY,
  }));

  const activeVector =
    plotted.find((v) => v.doc.docId === activeDocId) ?? plotted[0] ?? null;

  const sectorRadius = 74;

  return (
    <div className="mt-4 rounded-xl border border-slate-800 bg-[#090E1A] p-4 sm:p-5">
      <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <div className="text-xs font-semibold text-sky-300">
            실시간 L2 단위 벡터 코사인 각도(θ) 공간 — θ = arccos(d̂ · q̂)
          </div>
          <p className="mt-0.5 text-xs text-slate-400">
            기준 벡터 <code className="font-mono text-sky-300">q̂</code>(0° 축 고정)와 D1~D5 벡터의
            실제 각도를 표시합니다. 하단 랭킹 카드나 화살표를 클릭·호버하면 해당 부채꼴(θ)이
            강조됩니다.
          </p>
        </div>

        {!isQueryZeroVector && activeVector && (
          <div className="shrink-0 rounded-lg border border-slate-800 bg-[#111827] px-3 py-1.5 font-mono text-xs tabular-nums">
            <span className="text-slate-400">선택: </span>
            <span className="font-semibold text-emerald-300">
              #{activeVector.rank} {activeVector.doc.label}
            </span>
            <span className="mx-1.5 text-slate-600">·</span>
            <span className="text-sky-300">θ = {activeVector.thetaDeg.toFixed(1)}°</span>
            <span className="mx-1.5 text-slate-600">·</span>
            <span className="text-slate-200">cos = {activeVector.cosSim.toFixed(4)}</span>
          </div>
        )}
      </div>

      <div className="mt-4 overflow-x-auto">
        <svg
          viewBox="0 0 720 310"
          className="w-full min-w-[560px] h-auto select-none"
          role="img"
          aria-label="실시간 검색어 단위 벡터와 5개 문서 단위 벡터의 코사인 유사도 각도 시각화"
        >
          <defs>
            <marker id="live-arr-q" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
              <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#38BDF8" />
            </marker>
            {VECTOR_PALETTE.map((color, idx) => (
              <marker
                key={`mk-${idx}`}
                id={`live-arr-r${idx + 1}`}
                viewBox="0 0 10 10"
                refX="8"
                refY="5"
                markerWidth="6.5"
                markerHeight="6.5"
                orient="auto"
              >
                <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill={color} />
              </marker>
            ))}
          </defs>

          {/* Subtle polar angle reference guides (30°, 60°, 90°) */}
          {[30, 60].map((deg) => {
            const rad = (deg * Math.PI) / 180;
            const gx = ox + radius * Math.cos(rad);
            const gy = oy - radius * Math.sin(rad);
            return (
              <g key={`guide-${deg}`}>
                <line
                  x1={ox}
                  y1={oy}
                  x2={gx}
                  y2={gy}
                  stroke="#1E293B"
                  strokeWidth="1"
                  strokeDasharray="3 4"
                />
                <text
                  x={ox + (radius + 14) * Math.cos(rad)}
                  y={oy - (radius + 14) * Math.sin(rad) + 3}
                  fill="#475569"
                  fontSize="9.5"
                  fontFamily="IBM Plex Mono, monospace"
                >
                  {deg}°
                </text>
              </g>
            );
          })}

          {/* Axes: 0° horizontal (Query axis) & 90° vertical (Orthogonal axis) */}
          <line x1={ox} y1={oy} x2={ox + radius + 34} y2={oy} stroke="#334155" strokeWidth="1.2" />
          <line x1={ox} y1={oy} x2={ox} y2={oy - radius - 26} stroke="#334155" strokeWidth="1.2" />

          {/* Orthogonal 90° right-angle marker */}
          <polyline
            points={`${ox},${oy - 14} ${ox + 14},${oy - 14} ${ox + 14},${oy}`}
            fill="none"
            stroke="#475569"
            strokeWidth="1"
          />
          <text
            x={ox}
            y={oy - radius - 34}
            textAnchor="middle"
            fill="#94A3B8"
            fontSize="10"
            fontWeight="600"
            fontFamily="IBM Plex Mono, monospace"
          >
            90.0° 직교 (Orthogonal · cos = 0)
          </text>

          {/* Quarter Unit Circle (r = 1.0) */}
          <path
            d={`M ${ox} ${oy - radius} A ${radius} ${radius} 0 0 1 ${ox + radius} ${oy}`}
            fill="none"
            stroke="#334155"
            strokeWidth="1.4"
            strokeDasharray="5 4"
          />
          <text
            x={ox + radius * 0.72}
            y={oy - radius * 0.72 - 8}
            fill="#64748B"
            fontSize="9.5"
            fontFamily="IBM Plex Mono, monospace"
          >
            ||d̂||₂ = 1.0
          </text>

          {/* Active Vector Sector Wedge (부채꼴 각도 θ 영역) */}
          {!isQueryZeroVector && activeVector && (
            <g>
              {activeVector.thetaDeg > 0.2 && (
                <>
                  <path
                    d={`M ${ox} ${oy} L ${ox + sectorRadius} ${oy} A ${sectorRadius} ${sectorRadius} 0 0 0 ${(
                      ox +
                      sectorRadius * Math.cos(activeVector.thetaRad)
                    ).toFixed(2)} ${(
                      oy -
                      sectorRadius * Math.sin(activeVector.thetaRad)
                    ).toFixed(2)} Z`}
                    fill={VECTOR_PALETTE[activeVector.rank - 1]}
                    fillOpacity="0.16"
                  />
                  <path
                    d={`M ${ox + sectorRadius} ${oy} A ${sectorRadius} ${sectorRadius} 0 0 0 ${(
                      ox +
                      sectorRadius * Math.cos(activeVector.thetaRad)
                    ).toFixed(2)} ${(
                      oy -
                      sectorRadius * Math.sin(activeVector.thetaRad)
                    ).toFixed(2)}`}
                    fill="none"
                    stroke={VECTOR_PALETTE[activeVector.rank - 1]}
                    strokeWidth="2"
                  />
                </>
              )}
              <text
                x={ox + (sectorRadius + 18) * Math.cos(activeVector.thetaRad / 2)}
                y={oy - (sectorRadius + 18) * Math.sin(activeVector.thetaRad / 2) + 4}
                fill={VECTOR_PALETTE[activeVector.rank - 1]}
                fontSize="11"
                fontWeight="700"
                fontFamily="IBM Plex Mono, monospace"
              >
                {activeVector.thetaDeg.toFixed(1)}°
              </text>
            </g>
          )}

          {/* Reference Query Unit Vector q̂ along 0° (or origin if zero-vector) */}
          {isQueryZeroVector ? (
            <g>
              <circle cx={ox} cy={oy} r="7" fill="#FB7185" fillOpacity="0.3" stroke="#FB7185" strokeWidth="2" />
              <text
                x={ox + 14}
                y={oy + 22}
                fill="#FDA4AF"
                fontSize="11"
                fontWeight="600"
                fontFamily="IBM Plex Mono, monospace"
              >
                q̂ = (0, 0) 영벡터 (각도 미정의)
              </text>
            </g>
          ) : (
            <g>
              <line
                x1={ox}
                y1={oy}
                x2={ox + radius}
                y2={oy}
                stroke="#38BDF8"
                strokeWidth="3"
                markerEnd="url(#live-arr-q)"
              />
              <circle cx={ox + radius} cy={oy} r="4" fill="#38BDF8" />
              <text
                x={ox + radius}
                y={oy + 20}
                textAnchor="middle"
                fill="#38BDF8"
                fontSize="11"
                fontWeight="700"
                fontFamily="IBM Plex Mono, monospace"
              >
                q̂ (Query · 0.0°)
              </text>
            </g>
          )}

          {/* Document Unit Vectors d̂1 ~ d̂5 */}
          {plotted.map((v) => {
            const isActive = activeVector?.doc.docId === v.doc.docId;
            const color = v.isOrthogonal ? '#64748B' : VECTOR_PALETTE[v.rank - 1];
            const strokeOpacity = isActive ? 1 : 0.42;

            return (
              <g
                key={`vec-${v.doc.docId}`}
                onMouseEnter={() => onHoverDoc(v.doc.docId)}
                onMouseLeave={() => onHoverDoc(null)}
                onClick={() => onSelectDoc(v.doc.docId)}
                className="cursor-pointer"
              >
                {/* Invisible wider hit target for effortless mouse hover/click */}
                <line
                  x1={ox}
                  y1={oy}
                  x2={v.tipX}
                  y2={v.tipY}
                  stroke="transparent"
                  strokeWidth="12"
                />

                {/* Actual Vector Arrow */}
                <line
                  x1={ox}
                  y1={oy}
                  x2={v.tipX}
                  y2={v.tipY}
                  stroke={color}
                  strokeWidth={isActive ? 2.8 : 1.7}
                  strokeOpacity={strokeOpacity}
                  strokeDasharray={v.isOrthogonal ? '5 4' : undefined}
                  markerEnd={`url(#live-arr-r${v.isOrthogonal ? 5 : v.rank})`}
                />
                <circle
                  cx={v.tipX}
                  cy={v.tipY}
                  r={isActive ? 4.8 : 3.2}
                  fill={color}
                  fillOpacity={strokeOpacity}
                />

                {/* Leader line from vector tip to structured right-side label */}
                <polyline
                  points={`${v.tipX.toFixed(1)},${v.tipY.toFixed(1)} ${(v.labelX - 24).toFixed(1)},${v.labelY.toFixed(1)} ${(v.labelX - 6).toFixed(1)},${v.labelY.toFixed(1)}`}
                  fill="none"
                  stroke={color}
                  strokeWidth={isActive ? 1.4 : 0.9}
                  strokeOpacity={isActive ? 0.85 : 0.3}
                  strokeDasharray={isActive ? undefined : '2 3'}
                />

                {/* Interactive Right-Side Readout Row */}
                <rect
                  x={v.labelX}
                  y={v.labelY - 14}
                  width="352"
                  height="28"
                  rx="6"
                  fill={isActive ? '#111827' : '#0D1424'}
                  stroke={isActive ? color : '#1E293B'}
                  strokeWidth={isActive ? 1.4 : 1}
                />
                <text
                  x={v.labelX + 10}
                  y={v.labelY + 4}
                  fill={isActive ? color : '#94A3B8'}
                  fontSize="11"
                  fontWeight="700"
                  fontFamily="IBM Plex Mono, monospace"
                >
                  #{v.rank} {v.doc.label}
                </text>
                <text
                  x={v.labelX + 76}
                  y={v.labelY + 4}
                  fill={isActive ? '#F8FAFC' : '#CBD5E1'}
                  fontSize="11"
                  fontFamily="IBM Plex Mono, monospace"
                >
                  θ={v.thetaDeg.toFixed(1)}°
                </text>
                <text
                  x={v.labelX + 156}
                  y={v.labelY + 4}
                  fill={v.isOrthogonal ? '#64748B' : isActive ? '#6EE7B7' : '#94A3B8'}
                  fontSize="11"
                  fontWeight="600"
                  fontFamily="IBM Plex Mono, monospace"
                >
                  cos={v.cosSim.toFixed(4)}
                </text>
                <text
                  x={v.labelX + 342}
                  y={v.labelY + 4}
                  textAnchor="end"
                  fill={v.isOrthogonal ? '#64748B' : isActive ? '#7DD3FC' : '#64748B'}
                  fontSize="9.5"
                  fontFamily="Noto Sans KR, sans-serif"
                >
                  {v.isOrthogonal ? '직교 (무관)' : v.rank === 1 ? '최유사 문서' : '유사 문서'}
                </text>
              </g>
            );
          })}

          {/* Origin Marker */}
          <circle cx={ox} cy={oy} r="3.5" fill="#E2E8F0" />
          <text
            x={ox - 10}
            y={oy + 18}
            textAnchor="end"
            fill="#64748B"
            fontSize="9.5"
            fontFamily="IBM Plex Mono, monospace"
          >
            (0, 0)
          </text>
        </svg>
      </div>
    </div>
  );
}
