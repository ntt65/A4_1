import React from 'react';
import { Pin, Pencil, RotateCcw, X, Check, AlertTriangle } from 'lucide-react';
import type { KoreanPipelineStrategy, LanguageMode } from '../utils/nlpEngine';

export type SearchWeightMode = 'tfidf' | 'sublinear' | 'bm25';

export interface DocVectorTermItem {
  term: string;
  docTf: number;
  df: number;
  idf: number;
  rawDocWeight: number; // d_t (TF-IDF or sublinear TF-IDF before L2)
  l2DocWeight: number;  // d̂_t = d_t / ‖d‖₂ (always computed for unit-vector view)
  inQuery: boolean;
  queryWeight: number;  // q̂_t (or q_t when L2 OFF, or idf/bm25 ref)
  contribution: number; // actual dot product or BM25 term contribution (0 if not in query)
  disabledInQuery: boolean;
}

export interface DocPreprocessTraceItem {
  raw: string;
  normalized: string;
  strippedSuffix?: string | null;
  status: 'kept' | 'dropped_short' | 'stopword' | 'negation_stopword';
}

export interface SearchDocItem {
  docId: number;
  label: string;
  rawText: string;
  score: number;
  rank: number;
  angleDeg: number;
  tokenCount: number;
  rawNorm: number;       // ‖d‖₂ before L2
  normalizedNorm: number; // ‖d̂‖₂ after L2 (1.0000 when non-zero)
  sumSqCheck: number;    // Σ (d̂_t)² (1.0000 when non-zero)
  vectorTerms: DocVectorTermItem[];
  preprocessTrace: DocPreprocessTraceItem[];
  hasNegationLoss: boolean;
}

interface PinnedDocVectorPanelProps {
  doc: SearchDocItem;
  isEdited: boolean;
  weightMode: SearchWeightMode;
  useL2Norm: boolean;
  langMode: LanguageMode;
  koreanStrategy: KoreanPipelineStrategy;
  isEditing: boolean;
  onToggleEdit: () => void;
  onChangeDocText: (nextText: string) => void;
  onResetDocText: () => void;
  onUnpin: () => void;
  hoveredTokenId: string | null;
  setHoveredTokenId: (id: string | null) => void;
}

export const PinnedDocVectorPanel: React.FC<PinnedDocVectorPanelProps> = ({
  doc,
  isEdited,
  weightMode,
  useL2Norm,
  langMode,
  koreanStrategy,
  isEditing,
  onToggleEdit,
  onChangeDocText,
  onResetDocText,
  onUnpin,
  hoveredTokenId,
  setHoveredTokenId,
}) => {
  const matchedTerms = doc.vectorTerms
    .filter((t) => t.inQuery && !t.disabledInQuery)
    .sort((a, b) => b.contribution - a.contribution || b.l2DocWeight - a.l2DocWeight);

  const unmatchedTerms = doc.vectorTerms
    .filter((t) => !t.inQuery || t.disabledInQuery)
    .sort((a, b) => b.l2DocWeight - a.l2DocWeight);

  const droppedItems = doc.preprocessTrace.filter((item) => item.status !== 'kept');
  const morphedItems = doc.preprocessTrace.filter(
    (item) => item.status === 'kept' && item.strippedSuffix
  );

  const isL2Cosine = weightMode !== 'bm25' && useL2Norm;
  const maxContrib = Math.max(0.05, ...matchedTerms.map((t) => t.contribution));
  const maxUnmatchedL2 = Math.max(0.1, ...unmatchedTerms.map((t) => t.l2DocWeight));

  return (
    <div className="mt-3 rounded-xl border border-emerald-500/45 bg-[#0D1628] p-4 space-y-4">
      {/* Header Row: Pinned Doc Info + L2 Norm Verification + Controls */}
      <div className="flex flex-wrap items-start justify-between gap-3 pb-3 border-b border-slate-800/90">
        <div className="space-y-1 min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-2.5 text-xs font-mono">
            <span className="inline-flex items-center gap-1.5 font-bold text-emerald-300">
              <Pin className="w-3.5 h-3.5 fill-current" />
              <span>{doc.label} 고정됨</span>
            </span>
            <span className="text-slate-600">|</span>
            <span className="text-slate-300 tabular-nums">순위 #{doc.rank}</span>
            <span className="text-slate-600">|</span>
            <span className="text-sky-300 tabular-nums">
              {weightMode === 'bm25'
                ? `BM25 = ${doc.score.toFixed(4)}`
                : isL2Cosine
                ? `cos(d̂, q̂) = ${doc.score.toFixed(4)}`
                : `Raw Dot = ${doc.score.toFixed(4)}`}
            </span>
            <span className="text-slate-500 tabular-nums">(θ = {doc.angleDeg.toFixed(1)}°)</span>
            {isEdited && (
              <span className="text-amber-300 text-[11px]">· 원문 수정됨</span>
            )}
          </div>

          {!isEditing ? (
            <p className="text-xs font-mono text-slate-200 leading-relaxed break-words">
              &quot;{doc.rawText}&quot;
            </p>
          ) : (
            <div className="pt-1 space-y-1.5">
              <label
                htmlFor={`edit-doc-${doc.docId}`}
                className="block text-[11px] font-mono text-sky-300"
              >
                {doc.label} 원문 실시간 편집 — 수정 즉시 Phase 1 어휘·IDF·D̂ 행렬과 그래프가 재계산됩니다
              </label>
              <input
                id={`edit-doc-${doc.docId}`}
                type="text"
                value={doc.rawText}
                onChange={(e) => onChangeDocText(e.target.value)}
                className="w-full rounded-lg border border-sky-500/60 bg-[#090E1A] px-3 py-1.5 text-xs font-mono text-slate-100 focus:border-sky-400 focus:outline-none"
              />
            </div>
          )}
        </div>

        {/* Action Buttons */}
        <div className="flex items-center gap-1.5 shrink-0">
          <button
            type="button"
            onClick={onToggleEdit}
            className={`inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg border text-[11px] font-mono transition-colors cursor-pointer ${
              isEditing
                ? 'border-emerald-500/60 bg-emerald-500/15 text-emerald-200'
                : 'border-slate-700 bg-[#090E1A] text-slate-300 hover:border-sky-400/50 hover:text-sky-200'
            }`}
          >
            {isEditing ? <Check className="w-3 h-3" /> : <Pencil className="w-3 h-3" />}
            <span>{isEditing ? '편집 완료' : '원문 편집'}</span>
          </button>

          {isEdited && (
            <button
              type="button"
              onClick={onResetDocText}
              title="기본 문장으로 복원"
              className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg border border-amber-500/40 bg-amber-500/10 text-[11px] font-mono text-amber-200 hover:bg-amber-500/20 transition-colors cursor-pointer"
            >
              <RotateCcw className="w-3 h-3" />
              <span>복원</span>
            </button>
          )}

          <button
            type="button"
            onClick={onUnpin}
            title="문서 고정 해제"
            className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg border border-slate-700 bg-[#090E1A] text-[11px] font-mono text-slate-400 hover:border-slate-500 hover:text-slate-100 transition-colors cursor-pointer"
          >
            <X className="w-3 h-3" />
            <span>고정 해제</span>
          </button>
        </div>
      </div>

      {/* L2 Unit Vector Summary Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-800 bg-[#090E1A]/90 px-3 py-2 text-[11px] font-mono tabular-nums">
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-slate-300">
          <span>
            전체 고유 단어 <strong className="text-slate-100">{doc.vectorTerms.length}개</strong>
          </span>
          <span>
            정규화 전 <strong className="text-sky-300">‖d‖₂ = {doc.rawNorm.toFixed(4)}</strong>
          </span>
          <span>
            L2 단위 벡터{' '}
            <strong className="text-emerald-300">‖d̂‖₂ = {doc.normalizedNorm.toFixed(4)}</strong>
          </span>
          <span>
            제곱합 검증{' '}
            <strong className="text-cyan-300">Σ(d̂_t)² = {doc.sumSqCheck.toFixed(4)}</strong>
          </span>
        </div>
        <div className="text-slate-400">
          매칭 {matchedTerms.length}개 + 미포함 {unmatchedTerms.length}개
        </div>
      </div>

      {/* Group 1: Query-Matched Terms (q̂_t × d̂_t = Dot Product Contribution) */}
      <div className="space-y-2">
        <div className="flex flex-wrap items-center justify-between gap-2 text-xs font-mono">
          <div className="font-semibold text-emerald-300">
            1. 쿼리 매칭 단어 ({matchedTerms.length}개) —{' '}
            {weightMode === 'bm25'
              ? 'BM25 단어 기여도'
              : isL2Cosine
              ? 'q̂_t × d̂_t = 내적 기여도'
              : 'q_t × d_t = 원시 내적 기여도'}
          </div>
          <div className="text-[11px] text-slate-400 tabular-nums">
            합산 스코어 = <span className="text-emerald-300 font-semibold">{doc.score.toFixed(4)}</span>
          </div>
        </div>

        {matchedTerms.length === 0 ? (
          <div className="rounded-lg border border-slate-800 bg-[#090E1A]/75 px-3 py-2.5 text-xs font-mono text-slate-400">
            현재 활성 쿼리 토큰과 겹치는 단어가 없어 내적 기여도가 0.0000 (90° 직교)입니다.
          </div>
        ) : (
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2">
            {matchedTerms.map((item) => {
              const isHov = hoveredTokenId === item.term;
              const sharePct = doc.score > 1e-9 ? (item.contribution / doc.score) * 100 : 0;
              const barPct = Math.max(6, Math.min(100, (item.contribution / maxContrib) * 100));

              return (
                <div
                  key={`match-${item.term}`}
                  onMouseEnter={() => setHoveredTokenId(item.term)}
                  onMouseLeave={() => setHoveredTokenId(null)}
                  className={`rounded-lg border p-2.5 font-mono transition-colors cursor-default ${
                    isHov
                      ? 'border-sky-400/80 bg-sky-500/15'
                      : 'border-emerald-500/40 bg-emerald-500/8'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2 text-xs">
                    <span className="font-bold text-slate-100">{item.term}</span>
                    <span className="text-[10.5px] text-emerald-300 tabular-nums">
                      기여 {sharePct.toFixed(1)}%
                    </span>
                  </div>

                  <div className="mt-1 text-[10.5px] text-slate-400 tabular-nums">
                    tf={item.docTf} · idf={item.idf.toFixed(2)} · d_t={item.rawDocWeight.toFixed(3)} →{' '}
                    <span className="text-cyan-300">d̂_t={item.l2DocWeight.toFixed(4)}</span>
                  </div>

                  <div className="mt-1.5 rounded bg-[#090E1A]/90 px-2 py-1 text-[11px] tabular-nums">
                    {weightMode === 'bm25' ? (
                      <span className="text-emerald-300 font-semibold">
                        BM25 기여 = +{item.contribution.toFixed(4)}
                      </span>
                    ) : isL2Cosine ? (
                      <span>
                        <span className="text-sky-300">{item.queryWeight.toFixed(4)}</span>
                        <span className="text-slate-500"> × </span>
                        <span className="text-cyan-300">{item.l2DocWeight.toFixed(4)}</span>
                        <span className="text-slate-500"> = </span>
                        <strong className="text-emerald-300">+{item.contribution.toFixed(4)}</strong>
                      </span>
                    ) : (
                      <span>
                        <span className="text-sky-300">{item.queryWeight.toFixed(3)}</span>
                        <span className="text-slate-500"> × </span>
                        <span className="text-cyan-300">{item.rawDocWeight.toFixed(3)}</span>
                        <span className="text-slate-500"> = </span>
                        <strong className="text-emerald-300">+{item.contribution.toFixed(4)}</strong>
                      </span>
                    )}
                  </div>

                  <div className="mt-1.5 h-1.5 w-full rounded-full bg-slate-800 overflow-hidden">
                    <div
                      className="h-full rounded-full bg-emerald-400"
                      style={{ width: `${barPct}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* Group 2: Document-Unique Terms Not in Query (d̂_t × 0) */}
      <div className="space-y-2">
        <div className="flex flex-wrap items-center justify-between gap-2 text-xs font-mono">
          <div className="font-semibold text-slate-300">
            2. 쿼리 미포함 문서 고유 단어 ({unmatchedTerms.length}개) — d̂_t × 0 = 0
          </div>
          <div className="text-[10.5px] text-slate-500">
            내적에는 0이지만 ‖d‖₂ 분모에 포함되어 ‖d̂‖₂ = 1.0 구성을 완성합니다
          </div>
        </div>

        {unmatchedTerms.length === 0 ? (
          <div className="rounded-lg border border-slate-800 bg-[#090E1A]/60 px-3 py-2 text-[11px] font-mono text-slate-500">
            이 문서의 모든 유효 단어가 쿼리에 포함되어 있습니다.
          </div>
        ) : (
          <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 gap-2">
            {unmatchedTerms.map((item) => {
              const barPct = Math.max(8, Math.min(100, (item.l2DocWeight / maxUnmatchedL2) * 100));
              return (
                <div
                  key={`unmatch-${item.term}`}
                  className="rounded-lg border border-slate-800/90 bg-[#090E1A]/85 px-2.5 py-2 font-mono"
                >
                  <div className="flex items-center justify-between gap-1 text-[11px]">
                    <span className="text-slate-200 font-semibold truncate" title={item.term}>
                      {item.term}
                    </span>
                    <span className="text-cyan-400/90 tabular-nums shrink-0">
                      d̂ {item.l2DocWeight.toFixed(4)}
                    </span>
                  </div>
                  <div className="mt-1 flex items-center justify-between gap-1 text-[10px] text-slate-500 tabular-nums">
                    <span>d_t {item.rawDocWeight.toFixed(2)}</span>
                    <span className="text-slate-400">
                      {item.disabledInQuery ? '쿼리 OFF (× 0)' : '쿼리 미포함 (× 0)'}
                    </span>
                  </div>
                  <div className="mt-1.5 h-1 w-full rounded-full bg-slate-800/90 overflow-hidden">
                    <div
                      className="h-full rounded-full bg-slate-500/80"
                      style={{ width: `${barPct}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* Step 1-1 Compact Preprocessing Trace for Pinned Doc */}
      <div className="pt-2.5 border-t border-slate-800/80 flex flex-wrap items-center gap-x-3 gap-y-1.5 text-[11px] font-mono text-slate-400">
        <span className="text-slate-500 font-semibold">Step 1-1 전처리 추적:</span>
        {langMode === 'en' ? (
          droppedItems.length === 0 ? (
            <span className="text-slate-500">탈락 토큰 없음 (모든 토큰 유지)</span>
          ) : (
            droppedItems.map((item, idx) => (
              <span
                key={`drop-${item.raw}-${idx}`}
                className={
                  item.status === 'negation_stopword'
                    ? 'inline-flex items-center gap-1 text-rose-300 font-semibold'
                    : 'text-slate-500 line-through'
                }
              >
                {item.status === 'negation_stopword' && (
                  <AlertTriangle className="w-3 h-3 text-rose-400" />
                )}
                <span>
                  {item.raw}
                  <span className="no-underline ml-0.5 text-[10px] opacity-80">
                    ({item.status === 'dropped_short' ? '1글자' : item.status === 'negation_stopword' ? '부정어 탈락' : '불용어'})
                  </span>
                </span>
              </span>
            ))
          )
        ) : koreanStrategy === 'morpheme' ? (
          <>
            {morphedItems.length > 0 ? (
              morphedItems.map((item, idx) => (
                <span key={`morph-${item.raw}-${idx}`} className="text-cyan-300">
                  {item.raw} → <strong>{item.normalized}</strong>
                  <span className="text-slate-500"> (-{item.strippedSuffix})</span>
                </span>
              ))
            ) : (
              <span className="text-slate-500">조사·어미 분리 대상 없음</span>
            )}
            {droppedItems.map((item, idx) => (
              <span key={`kdrop-${item.raw}-${idx}`} className="text-slate-500 line-through">
                {item.raw}
                <span className="no-underline ml-0.5 text-[10px]">(불용어)</span>
              </span>
            ))}
          </>
        ) : (
          <span className="text-amber-300/90">
            단순 공백 분리 모드 — 조사·어미가 원형 그대로 색인됩니다 (예: 학교에서 ≠ 학교)
          </span>
        )}
      </div>
    </div>
  );
};
