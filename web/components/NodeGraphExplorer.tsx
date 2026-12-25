import React, { useEffect, useMemo, useState } from 'react';
import {
  Play,
  Pause,
  SkipForward,
  RotateCcw,
  ArrowRight,
  BarChart3,
  Code2,
  CheckCircle2,
  AlertTriangle,
  Search,
  GitBranch,
  Info,
  Lock,
  Pin,
} from 'lucide-react';
import { ENGLISH_STOPWORDS_SET, NEGATION_STOPWORDS_SET } from '../data/projectData';
import type { DeepLinkIntent, NavigatePageFn } from '../data/navigationData';
import {
  DEFAULT_ENGLISH_DOCS,
  DEFAULT_KOREAN_DOCS,
  analyzeKoreanText,
  type LanguageMode,
  type KoreanPipelineStrategy,
} from '../utils/nlpEngine';
import {
  PinnedDocVectorPanel,
  type SearchWeightMode,
  type SearchDocItem,
  type DocVectorTermItem,
  type DocPreprocessTraceItem,
} from './PinnedDocVectorPanel';

type GraphTaskMode = 'search' | 'classify';

interface SearchPreset {
  id: string;
  title: string;
  subtitle: string;
  query: string;
  badgeText: string;
}

const SEARCH_PRESETS: SearchPreset[] = [
  {
    id: 'space_neg',
    title: '우주 · 부정어 테스트',
    subtitle: 'not 탈락과 3d_x 유지 확인',
    query: 'space satellite 3d_x not delayed',
    badgeText: '기본 시나리오',
  },
  {
    id: 'graphics',
    title: '3D 그래픽스 렌더링',
    subtitle: 'D2 집중 내적 매칭',
    query: 'graphics engine renders 3d_x models',
    badgeText: '높은 유사도',
  },
  {
    id: 'baseball',
    title: '야구 시즌 · 부정어',
    subtitle: 'D3 매칭 + not 필터링',
    query: 'baseball pitcher won not bad',
    badgeText: '스포츠 도메인',
  },
  {
    id: 'oov',
    title: 'OOV 영벡터 예외',
    subtitle: '어휘 외 단어 → 90° 직교',
    query: 'quantum blockchain hyperdrive',
    badgeText: '영벡터 방어',
  },
];

const KOREAN_SEARCH_PRESETS: SearchPreset[] = [
  {
    id: 'ko_default',
    title: '학교·궤도·위성',
    subtitle: '한국어 어근 통합 기본 검색',
    query: '학교 궤도 위성 발사',
    badgeText: '기본 시나리오',
  },
  {
    id: 'ko_josa',
    title: '조사 변형 비교',
    subtitle: '형태소 ON vs 공백 분리 극적 대비',
    query: '학교에 궤도에서 위성이',
    badgeText: '형태소 핵심',
  },
  {
    id: 'ko_graphics',
    title: '3D 그래픽스 렌더링',
    subtitle: 'D4 집중 매칭 + 3D 유지',
    query: '그래픽스 엔진 3D 렌더링',
    badgeText: '높은 유사도',
  },
  {
    id: 'ko_oov',
    title: '미등록 OOV 예외',
    subtitle: '어휘 외 단어 → 90° 직교',
    query: '양자컴퓨터 블록체인 하이퍼드라이브',
    badgeText: '영벡터 방어',
  },
];

type ClassKey = 'graphics' | 'baseball' | 'space' | 'mideast';

const CLASS_META: { key: ClassKey; fullName: string; shortLabel: string; color: string }[] = [
  { key: 'graphics', fullName: 'comp.graphics', shortLabel: 'graphics', color: '#38BDF8' },
  { key: 'baseball', fullName: 'rec.sport.baseball', shortLabel: 'baseball', color: '#A78BFA' },
  { key: 'space', fullName: 'sci.space', shortLabel: 'space', color: '#34D399' },
  { key: 'mideast', fullName: 'talk.politics.mideast', shortLabel: 'mideast', color: '#F59E0B' },
];

interface ClassifierFeatureNode {
  id: string;
  label: string;
  isBias?: boolean;
  tfidfValue: number;
  /** Signed contribution vector w_{c,t} * x_t (or intercept b_c) for each of the 4 classes */
  weights: Record<ClassKey, number>;
  note: string;
}

interface ClassifierCasePreset {
  id: string;
  title: string;
  subtitle: string;
  snippet: string;
  trueClass: ClassKey;
  rivalClass: ClassKey;
  expectedOutcome: 'misclassified' | 'correct';
  summary: string;
  features: ClassifierFeatureNode[];
}

/**
 * Grounded directly in verified A4-1 LogisticRegression decomposition (docs/A4_1_mission_QnA.md Q4 & artifacts/classifier_metrics.json):
 * Δ = (b_ŷ - b_y) + Σ x_t (w_ŷ,t - w_y,t)
 */
const CLASSIFIER_CASES: ClassifierCasePreset[] = [
  {
    id: 'test_5',
    title: 'Test ID 5 (오분류)',
    subtitle: 'graphics → space (Δ +0.4278)',
    snippet: '"9 x 6 ... base 13 system ..." — 짧은 참조 문장으로 그래픽 핵심어 결여',
    trueClass: 'graphics',
    rivalClass: 'space',
    expectedOutcome: 'misclassified',
    summary: 'system(+0.1815), base(+0.0935)와 절편 차이(+0.1303)가 합쳐져 space로 오분류. system이나 절편을 끄고 변화를 확인하세요.',
    features: [
      {
        id: 'f_system',
        label: 'system',
        tfidfValue: 0.58,
        weights: { graphics: -0.041, baseball: -0.09, space: 0.1405, mideast: -0.05 },
        note: '범용 공학 어휘: space - graphics 격차 +0.1815',
      },
      {
        id: 'f_base',
        label: 'base',
        tfidfValue: 0.49,
        weights: { graphics: -0.0285, baseball: 0.082, space: 0.065, mideast: -0.07 },
        note: '진법(base 13) 문맥 상실 → 우주/기지 편향 +0.0935',
      },
      {
        id: 'f_number',
        label: '13 / context',
        tfidfValue: 0.36,
        weights: { graphics: -0.011, baseball: -0.03, space: 0.0115, mideast: -0.02 },
        note: '짧은 수식 참조의 희소 토큰 기여 +0.0225',
      },
      {
        id: 'f_bias',
        label: 'Intercept (b)',
        isBias: true,
        tfidfValue: 1.0,
        weights: { graphics: -0.042, baseball: -0.015, space: 0.0883, mideast: -0.031 },
        note: '모델 절편 편향: b_space − b_graphics = +0.1303',
      },
    ],
  },
  {
    id: 'test_3',
    title: 'Test ID 3 (초접전 오분류)',
    subtitle: 'mideast → space (Δ +0.0123)',
    snippet: '"... palestinian ... idea ... stage ... fit ..." — 짧은 제안 질문',
    trueClass: 'mideast',
    rivalClass: 'space',
    expectedOutcome: 'misclassified',
    summary: '핵심어 palestinian(−0.3580)이 강하게 정답을 지지했으나, 범용어(idea, stage, fit)와 절편(+0.2461) 합이 0.0123 차이로 역전.',
    features: [
      {
        id: 'f_palestinian',
        label: 'palestinian',
        tfidfValue: 0.64,
        weights: { graphics: -0.14, baseball: -0.15, space: -0.118, mideast: 0.24 },
        note: '강력한 정답(mideast) 지지 신호: Δ = −0.3580',
      },
      {
        id: 'f_idea',
        label: 'idea',
        tfidfValue: 0.44,
        weights: { graphics: 0.05, baseball: -0.06, space: 0.1609, mideast: -0.08 },
        note: '범용 어휘 편향: space 쪽 +0.2409 이동',
      },
      {
        id: 'f_stage',
        label: 'stage',
        tfidfValue: 0.33,
        weights: { graphics: -0.02, baseball: -0.03, space: 0.0614, mideast: -0.03 },
        note: '로켓 단(stage) 연관 가중치: +0.0914',
      },
      {
        id: 'f_fit',
        label: 'fit',
        tfidfValue: 0.31,
        weights: { graphics: 0.02, baseball: -0.04, space: 0.0488, mideast: -0.03 },
        note: '범용 동사 편향: +0.0788',
      },
      {
        id: 'f_bias',
        label: 'Intercept (b)',
        isBias: true,
        tfidfValue: 1.0,
        weights: { graphics: 0.01, baseball: 0.02, space: 0.1161, mideast: -0.13 },
        note: '절편 차이 b_space − b_mideast = +0.2461 (OFF 시 즉시 정답 복구)',
      },
    ],
  },
  {
    id: 'test_25',
    title: 'Test ID 25 (절편 지배)',
    subtitle: 'mideast → space (Δ +0.1136)',
    snippet: '전처리 후 단 1개의 잔존 토큰만 남은 짧은 반문 게시글',
    trueClass: 'mideast',
    rivalClass: 'space',
    expectedOutcome: 'misclassified',
    summary: '유일한 잔존 토큰(−0.1325)은 정답을 가리켰지만, 절편 편향(+0.2461)이 이를 덮어버려 오분류. 절편을 끄면 즉시 정답이 됩니다.',
    features: [
      {
        id: 'f_single',
        label: '단일 잔존 토큰',
        tfidfValue: 1.0,
        weights: { graphics: -0.05, baseball: -0.06, space: -0.0425, mideast: 0.09 },
        note: '유일한 단어 증거는 mideast 지지 (Δ = −0.1325)',
      },
      {
        id: 'f_bias',
        label: 'Intercept (b)',
        isBias: true,
        tfidfValue: 1.0,
        weights: { graphics: 0.01, baseball: 0.02, space: 0.1161, mideast: -0.13 },
        note: '어휘 희소성 때문에 절편 차이(+0.2461)가 결정 지배',
      },
    ],
  },
  {
    id: 'test_13',
    title: 'Test ID 13 (서명 노이즈)',
    subtitle: 'graphics → baseball (Δ +0.2199)',
    snippet: '컴파일러·COBOL·Pascal 농담 글 + 잔존 서명 토큰',
    trueClass: 'graphics',
    rivalClass: 'baseball',
    expectedOutcome: 'misclassified',
    summary: 'compiler(−0.0895)가 graphics를 지지했지만, 서명 잔존 토큰(+0.2122)과 think(+0.1741)가 baseball로 끌고 감.',
    features: [
      {
        id: 'f_compiler',
        label: 'compiler',
        tfidfValue: 0.52,
        weights: { graphics: 0.0695, baseball: -0.02, space: -0.03, mideast: -0.05 },
        note: '컴퓨터 용어가 graphics 지지 (Δ = −0.0895)',
      },
      {
        id: 'f_sig',
        label: '서명 잔존 토큰',
        tfidfValue: 0.59,
        weights: { graphics: -0.0722, baseball: 0.14, space: -0.04, mideast: -0.03 },
        note: '비주제 서명 문자열의 우연한 상관 (+0.2122)',
      },
      {
        id: 'f_think',
        label: 'think',
        tfidfValue: 0.41,
        weights: { graphics: -0.0541, baseball: 0.12, space: -0.01, mideast: 0.01 },
        note: '일반 의견 표현의 스포츠 게시판 빈도 편향 (+0.1741)',
      },
      {
        id: 'f_bias',
        label: 'Intercept (b)',
        isBias: true,
        tfidfValue: 1.0,
        weights: { graphics: -0.0232, baseball: 0.03, space: 0.04, mideast: -0.04 },
        note: '절편 차이 b_baseball − b_graphics = +0.0532',
      },
    ],
  },
  {
    id: 'correct_space',
    title: '정상 분류 기준 (Space)',
    subtitle: 'sci.space 정답 (강한 마진)',
    snippet: '"Space satellite launch entered orbit around Mars."',
    trueClass: 'space',
    rivalClass: 'graphics',
    expectedOutcome: 'correct',
    summary: '도메인 특화 핵심어 4개가 모두 sci.space에 강한 양(+)의 가중치를 부여해 절편과 무관하게 안정적으로 분류됩니다.',
    features: [
      {
        id: 'f_orbit',
        label: 'orbit',
        tfidfValue: 0.56,
        weights: { graphics: -0.14, baseball: -0.16, space: 0.48, mideast: -0.18 },
        note: '핵심 우주 어휘: sci.space +0.48',
      },
      {
        id: 'f_satellite',
        label: 'satellite',
        tfidfValue: 0.52,
        weights: { graphics: -0.11, baseball: -0.15, space: 0.41, mideast: -0.15 },
        note: '핵심 우주 어휘: sci.space +0.41',
      },
      {
        id: 'f_launch',
        label: 'launch',
        tfidfValue: 0.46,
        weights: { graphics: -0.09, baseball: -0.12, space: 0.34, mideast: -0.13 },
        note: '발사 관련 어휘: sci.space +0.34',
      },
      {
        id: 'f_mars',
        label: 'mars',
        tfidfValue: 0.45,
        weights: { graphics: -0.1, baseball: -0.11, space: 0.29, mideast: -0.08 },
        note: '행성 고유명사: sci.space +0.29',
      },
      {
        id: 'f_bias',
        label: 'Intercept (b)',
        isBias: true,
        tfidfValue: 1.0,
        weights: { graphics: -0.04, baseball: -0.01, space: 0.088, mideast: -0.038 },
        note: '기본 모델 절편',
      },
    ],
  },
];

interface SearchTokenNode {
  id: string;
  raw: string;
  surface?: string;
  strippedSuffix?: string | null;
  status: 'active' | 'stopword' | 'negation_stopword' | 'short' | 'oov';
  disabledByUser: boolean;
  reason: string;
  tf: number;
  df: number;
  idf: number;
  rawWeight: number;
  l2Weight: number;
  docContributions: number[]; // length 5 for D1..D5
}

interface SearchGraphState {
  tokens: SearchTokenNode[];
  activeTokens: SearchTokenNode[];
  docs: SearchDocItem[];
  vocabSize: number;
  isZeroQuery: boolean;
  queryNorm: number;
  hasQueryNegationLoss: boolean;
  negationTokens: string[];
}

function analyzeDocForGraph(
  text: string,
  langMode: LanguageMode,
  koreanStrategy: KoreanPipelineStrategy,
  useStopwords: boolean
): {
  tokens: string[];
  trace: DocPreprocessTraceItem[];
  hasNegationLoss: boolean;
} {
  if (langMode === 'ko') {
    const comp = analyzeKoreanText(text);
    if (koreanStrategy === 'morpheme') {
      const trace: DocPreprocessTraceItem[] = comp.morphemeItems.map((item) => ({
        raw: item.surface,
        normalized: item.stem,
        strippedSuffix: item.strippedSuffix,
        status: item.status === 'kept' ? 'kept' : 'stopword',
      }));
      return { tokens: comp.morphemeTokens, trace, hasNegationLoss: false };
    }
    const trace: DocPreprocessTraceItem[] = comp.whitespaceTokens.map((tok) => ({
      raw: tok,
      normalized: tok,
      strippedSuffix: null,
      status: 'kept',
    }));
    return { tokens: comp.whitespaceTokens, trace, hasNegationLoss: false };
  }

  const matches = text.toLowerCase().match(/[\p{L}\p{N}_]+/gu) ?? [];
  const tokens: string[] = [];
  const trace: DocPreprocessTraceItem[] = [];
  let hasNegationLoss = false;

  for (const tok of matches) {
    if (tok.length < 2) {
      trace.push({ raw: tok, normalized: tok, status: 'dropped_short' });
      continue;
    }
    if (useStopwords && ENGLISH_STOPWORDS_SET.has(tok)) {
      const isNeg = NEGATION_STOPWORDS_SET.has(tok);
      if (isNeg) hasNegationLoss = true;
      trace.push({
        raw: tok,
        normalized: tok,
        status: isNeg ? 'negation_stopword' : 'stopword',
      });
      continue;
    }
    tokens.push(tok);
    trace.push({ raw: tok, normalized: tok, status: 'kept' });
  }

  return { tokens, trace, hasNegationLoss };
}

function computeSearchGraph(
  docs: string[],
  query: string,
  langMode: LanguageMode,
  koreanStrategy: KoreanPipelineStrategy,
  useStopwords: boolean,
  weightMode: SearchWeightMode,
  useL2Norm: boolean,
  bm25K1: number,
  disabledTokens: Set<string>
): SearchGraphState {
  const N = docs.length;
  const docAnalyses = docs.map((doc) =>
    analyzeDocForGraph(doc, langMode, koreanStrategy, useStopwords)
  );
  const docTokenLists = docAnalyses.map((a) => a.tokens);
  const avgdl = docTokenLists.reduce((acc, list) => acc + list.length, 0) / Math.max(1, N);

  // Phase 1: Fit frozen corpus vocabulary & DF strictly on D1..D5
  const vocabDf = new Map<string, number>();
  const docTfMaps = docTokenLists.map((tokens) => {
    const map = new Map<string, number>();
    for (const t of tokens) {
      map.set(t, (map.get(t) ?? 0) + 1);
    }
    for (const term of map.keys()) {
      vocabDf.set(term, (vocabDf.get(term) ?? 0) + 1);
    }
    return map;
  });

  const smoothIdf = (df: number) => Math.log((1 + N) / (1 + df)) + 1.0;
  const bm25Idf = (df: number) => Math.log((N - df + 0.5) / (df + 0.5) + 1.0);

  // Precompute Phase 1 document TF-IDF vectors & L2 norms (for both cosine & full unit vector panel)
  const docVectors = docTfMaps.map((tfMap) => {
    const vec = new Map<string, number>();
    let sqSum = 0;
    for (const [term, count] of tfMap.entries()) {
      const df = vocabDf.get(term) ?? 0;
      const tfVal = weightMode === 'sublinear' ? 1 + Math.log(count) : count;
      const w = tfVal * smoothIdf(df);
      vec.set(term, w);
      sqSum += w * w;
    }
    const norm = Math.sqrt(sqSum);
    return { vec, norm };
  });

  // Phase 2: Analyze query tokens (preserving first-seen order for clean graph nodes)
  const tokenNodes: SearchTokenNode[] = [];
  const negationTokens: string[] = [];
  let qSqSum = 0;

  if (langMode === 'ko') {
    const koQuery = analyzeKoreanText(query);
    if (koreanStrategy === 'morpheme') {
      const seen = new Map<
        string,
        { stem: string; surface: string; suffix: string | null; count: number; isStop: boolean }
      >();
      for (const item of koQuery.morphemeItems) {
        const key = item.stem;
        const existing = seen.get(key);
        if (existing) {
          existing.count += 1;
        } else {
          seen.set(key, {
            stem: item.stem,
            surface: item.surface,
            suffix: item.strippedSuffix,
            count: 1,
            isStop: item.status === 'dropped_stopword',
          });
        }
      }

      for (const [key, entry] of seen.entries()) {
        const disabledByUser = disabledTokens.has(key);
        if (entry.isStop) {
          tokenNodes.push({
            id: key,
            raw: entry.stem,
            surface: entry.surface,
            strippedSuffix: entry.suffix,
            status: 'stopword',
            disabledByUser,
            reason: '한국어 불용어 차단',
            tf: entry.count,
            df: 0,
            idf: 0,
            rawWeight: 0,
            l2Weight: 0,
            docContributions: new Array<number>(N).fill(0),
          });
          continue;
        }
        const df = vocabDf.get(entry.stem) ?? 0;
        if (df === 0) {
          tokenNodes.push({
            id: key,
            raw: entry.stem,
            surface: entry.surface,
            strippedSuffix: entry.suffix,
            status: 'oov',
            disabledByUser,
            reason: 'OOV (학습 어휘 미포함)',
            tf: entry.count,
            df: 0,
            idf: 0,
            rawWeight: 0,
            l2Weight: 0,
            docContributions: new Array<number>(N).fill(0),
          });
          continue;
        }
        const idf = weightMode === 'bm25' ? bm25Idf(df) : smoothIdf(df);
        const tfVal = weightMode === 'sublinear' ? 1 + Math.log(entry.count) : entry.count;
        const rawWeight = disabledByUser ? 0 : tfVal * idf;
        if (!disabledByUser) qSqSum += rawWeight * rawWeight;
        tokenNodes.push({
          id: key,
          raw: entry.stem,
          surface: entry.surface,
          strippedSuffix: entry.suffix,
          status: 'active',
          disabledByUser,
          reason: entry.suffix ? `형태소 어근 추출 (${entry.surface} → ${entry.stem})` : '어휘 매칭 활성',
          tf: entry.count,
          df,
          idf,
          rawWeight,
          l2Weight: rawWeight,
          docContributions: new Array<number>(N).fill(0),
        });
      }
    } else {
      // Korean simple whitespace/regex tokenization (no suffix stripping)
      const seen = new Map<string, number>();
      for (const tok of koQuery.whitespaceTokens) {
        seen.set(tok, (seen.get(tok) ?? 0) + 1);
      }
      for (const [tok, count] of seen.entries()) {
        const disabledByUser = disabledTokens.has(tok);
        const df = vocabDf.get(tok) ?? 0;
        if (df === 0) {
          tokenNodes.push({
            id: tok,
            raw: tok,
            status: 'oov',
            disabledByUser,
            reason: 'OOV (조사 미분리 · 어휘 불일치)',
            tf: count,
            df: 0,
            idf: 0,
            rawWeight: 0,
            l2Weight: 0,
            docContributions: new Array<number>(N).fill(0),
          });
          continue;
        }
        const idf = weightMode === 'bm25' ? bm25Idf(df) : smoothIdf(df);
        const tfVal = weightMode === 'sublinear' ? 1 + Math.log(count) : count;
        const rawWeight = disabledByUser ? 0 : tfVal * idf;
        if (!disabledByUser) qSqSum += rawWeight * rawWeight;
        tokenNodes.push({
          id: tok,
          raw: tok,
          status: 'active',
          disabledByUser,
          reason: '표면형 완전 일치 활성',
          tf: count,
          df,
          idf,
          rawWeight,
          l2Weight: rawWeight,
          docContributions: new Array<number>(N).fill(0),
        });
      }
    }
  } else {
    const rawMatches = query.toLowerCase().match(/[\p{L}\p{N}_]+/gu) ?? [];
    const seen = new Map<string, { raw: string; count: number }>();
    for (const w of rawMatches) {
      const existing = seen.get(w);
      if (existing) {
        existing.count += 1;
      } else {
        seen.set(w, { raw: w, count: 1 });
      }
    }

    for (const [key, { raw, count }] of seen.entries()) {
      const disabledByUser = disabledTokens.has(key);
      if (raw.length < 2) {
        tokenNodes.push({
          id: key,
          raw,
          status: 'short',
          disabledByUser,
          reason: '1글자 토큰 탈락',
          tf: count,
          df: 0,
          idf: 0,
          rawWeight: 0,
          l2Weight: 0,
          docContributions: new Array<number>(N).fill(0),
        });
        continue;
      }
      if (useStopwords && ENGLISH_STOPWORDS_SET.has(raw)) {
        const isNeg = NEGATION_STOPWORDS_SET.has(raw);
        if (isNeg) negationTokens.push(raw);
        tokenNodes.push({
          id: key,
          raw,
          status: isNeg ? 'negation_stopword' : 'stopword',
          disabledByUser,
          reason: isNeg ? '부정어 불용어 차단' : '불용어(a4-1-en-v1) 차단',
          tf: count,
          df: 0,
          idf: 0,
          rawWeight: 0,
          l2Weight: 0,
          docContributions: new Array<number>(N).fill(0),
        });
        continue;
      }
      const df = vocabDf.get(raw) ?? 0;
      if (df === 0) {
        tokenNodes.push({
          id: key,
          raw,
          status: 'oov',
          disabledByUser,
          reason: 'OOV (학습 어휘 미포함)',
          tf: count,
          df: 0,
          idf: 0,
          rawWeight: 0,
          l2Weight: 0,
          docContributions: new Array<number>(N).fill(0),
        });
        continue;
      }

      const idf = weightMode === 'bm25' ? bm25Idf(df) : smoothIdf(df);
      const tfVal = weightMode === 'sublinear' ? 1 + Math.log(count) : count;
      const rawWeight = disabledByUser ? 0 : tfVal * idf;
      if (!disabledByUser) {
        qSqSum += rawWeight * rawWeight;
      }
      tokenNodes.push({
        id: key,
        raw,
        status: 'active',
        disabledByUser,
        reason: '어휘 매칭 활성',
        tf: count,
        df,
        idf,
        rawWeight,
        l2Weight: rawWeight,
        docContributions: new Array<number>(N).fill(0),
      });
    }
  }

  const queryNorm = Math.sqrt(qSqSum);
  const b = 0.75;

  // Map query tokens by term id for fast lookup when building full per-document L2 vectors
  const queryTokenMap = new Map<string, SearchTokenNode>();
  for (const node of tokenNodes) {
    queryTokenMap.set(node.raw, node);
  }

  // Populate normalized weights & per-doc contributions
  const docTotals = new Array<number>(N).fill(0);
  for (const node of tokenNodes) {
    if (node.status !== 'active' || node.disabledByUser) continue;

    if (weightMode === 'bm25') {
      node.l2Weight = node.idf;
      for (let d = 0; d < N; d += 1) {
        const docTf = docTfMaps[d].get(node.raw) ?? 0;
        if (docTf > 0) {
          const dl = docTokenLists[d].length;
          const denom = docTf + bm25K1 * (1 - b + b * (dl / Math.max(1, avgdl)));
          const contrib = node.tf * node.idf * ((docTf * (bm25K1 + 1)) / denom);
          node.docContributions[d] = contrib;
          docTotals[d] += contrib;
        }
      }
    } else {
      const qW = useL2Norm && queryNorm > 0 ? node.rawWeight / queryNorm : node.rawWeight;
      node.l2Weight = qW;
      for (let d = 0; d < N; d += 1) {
        const dRaw = docVectors[d].vec.get(node.raw) ?? 0;
        const dNorm = docVectors[d].norm;
        const dW = useL2Norm && dNorm > 0 ? dRaw / dNorm : dRaw;
        const contrib = dW * qW;
        node.docContributions[d] = contrib;
        docTotals[d] += contrib;
      }
    }
  }

  // Build complete per-doc items including full L2 unit vector terms (matched + unmatched)
  const docItems: SearchDocItem[] = docs.map((rawText, idx) => {
    const score = docTotals[idx];
    const maxTotal = Math.max(...docTotals, 1);
    const clampedCos =
      weightMode === 'bm25' || !useL2Norm
        ? Math.min(1, score / Math.max(1, maxTotal))
        : Math.min(1, Math.max(0, score));
    const angleDeg = score <= 1e-12 ? 90 : (Math.acos(clampedCos) * 180) / Math.PI;

    const tfMap = docTfMaps[idx];
    const rawNorm = docVectors[idx].norm;
    let sumSqCheck = 0;
    const vectorTerms: DocVectorTermItem[] = [];

    for (const [term, docTf] of tfMap.entries()) {
      const df = vocabDf.get(term) ?? 1;
      const idf = smoothIdf(df);
      const rawDocWeight = docVectors[idx].vec.get(term) ?? 0;
      const l2DocWeight = rawNorm > 0 ? rawDocWeight / rawNorm : 0;
      sumSqCheck += l2DocWeight * l2DocWeight;

      const qNode = queryTokenMap.get(term);
      const isInQuery = Boolean(qNode && qNode.status === 'active');
      const isDisabledInQuery = Boolean(qNode && qNode.disabledByUser);
      const queryWeight = isInQuery && !isDisabledInQuery ? qNode!.l2Weight : 0;
      const contribution = isInQuery && !isDisabledInQuery ? qNode!.docContributions[idx] : 0;

      vectorTerms.push({
        term,
        docTf,
        df,
        idf,
        rawDocWeight,
        l2DocWeight,
        inQuery: isInQuery,
        queryWeight,
        contribution,
        disabledInQuery: isDisabledInQuery,
      });
    }

    return {
      docId: idx + 1,
      label: `D${idx + 1}`,
      rawText,
      score,
      rank: 1,
      angleDeg,
      tokenCount: docTokenLists[idx].length,
      rawNorm,
      normalizedNorm: rawNorm > 0 ? Math.sqrt(sumSqCheck) : 0,
      sumSqCheck,
      vectorTerms,
      preprocessTrace: docAnalyses[idx].trace,
      hasNegationLoss: docAnalyses[idx].hasNegationLoss,
    };
  });

  const sortedIds = [...docItems]
    .sort((a, b) => (Math.abs(b.score - a.score) > 1e-12 ? b.score - a.score : a.docId - b.docId))
    .map((d) => d.docId);

  for (const item of docItems) {
    item.rank = sortedIds.indexOf(item.docId) + 1;
  }

  const activeTokens = tokenNodes.filter((t) => t.status === 'active' && !t.disabledByUser);

  return {
    tokens: tokenNodes.slice(0, 7),
    activeTokens: activeTokens.slice(0, 7),
    docs: docItems,
    vocabSize: vocabDf.size,
    isZeroQuery: activeTokens.length === 0,
    queryNorm,
    hasQueryNegationLoss: negationTokens.length > 0,
    negationTokens,
  };
}

function cubicPath(x1: number, y1: number, x2: number, y2: number): string {
  const dx = (x2 - x1) * 0.52;
  return `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`;
}

export interface NodeGraphExplorerProps {
  onNavigate?: NavigatePageFn;
  deepLinkIntent?: DeepLinkIntent | null;
}

export const NodeGraphExplorer: React.FC<NodeGraphExplorerProps> = ({
  onNavigate,
  deepLinkIntent,
}) => {
  const [taskMode, setTaskMode] = useState<GraphTaskMode>('search');

  // Step playback (TF Playground inspired Play/Step/Reset)
  const maxStage = taskMode === 'search' ? 5 : 4;
  const [isPlaying, setIsPlaying] = useState(false);
  const [activeStage, setActiveStage] = useState<number>(5); // Search: 1..5, Classify: 1..4

  // Search Mode controls
  const [langMode, setLangMode] = useState<LanguageMode>('en');
  const [koreanStrategy, setKoreanStrategy] = useState<KoreanPipelineStrategy>('morpheme');
  const [enDocs, setEnDocs] = useState<string[]>(() => [...DEFAULT_ENGLISH_DOCS]);
  const [koDocs, setKoDocs] = useState<string[]>(() => [...DEFAULT_KOREAN_DOCS]);
  const [selectedSearchPreset, setSelectedSearchPreset] = useState<string>('space_neg');
  const [queryText, setQueryText] = useState<string>(SEARCH_PRESETS[0].query);
  const [useStopwords, setUseStopwords] = useState<boolean>(true);
  const [weightMode, setWeightMode] = useState<SearchWeightMode>('tfidf');
  const [useL2Norm, setUseL2Norm] = useState<boolean>(true);
  const [bm25K1, setBm25K1] = useState<number>(1.5);
  const [disabledSearchTokens, setDisabledSearchTokens] = useState<Set<string>>(new Set());
  const [pinnedDocIdx, setPinnedDocIdx] = useState<number | null>(null);
  const [isEditingPinnedDoc, setIsEditingPinnedDoc] = useState<boolean>(false);

  // Classification Mode controls
  const [selectedCaseId, setSelectedCaseId] = useState<string>('test_5');
  const [disabledClassFeatures, setDisabledClassFeatures] = useState<Set<string>>(new Set());
  const [weightGain, setWeightGain] = useState<number>(1.0);

  // Interactive hover state
  const [hoveredTokenId, setHoveredTokenId] = useState<string | null>(null);
  const [hoveredDocIdx, setHoveredDocIdx] = useState<number | null>(null);
  const [hoveredMatrixCell, setHoveredMatrixCell] = useState<{ tokenId: string; docIdx: number } | null>(null);
  const [hoveredClassKey, setHoveredClassKey] = useState<ClassKey | null>(null);

  // Step playback timer
  useEffect(() => {
    if (!isPlaying) return undefined;
    const timer = window.setInterval(() => {
      setActiveStage((prev) => (prev >= maxStage ? 1 : prev + 1));
    }, 1150);
    return () => window.clearInterval(timer);
  }, [isPlaying, maxStage]);

  // Apply explicit deep-link mode intent (search | classify) without resetting on normal tab switches
  useEffect(() => {
    if (!deepLinkIntent || deepLinkIntent.page !== 'node-graph') return;
    if (deepLinkIntent.subTarget === 'search' || deepLinkIntent.subTarget === 'classify') {
      setIsPlaying(false);
      setTaskMode(deepLinkIntent.subTarget);
      setHoveredTokenId(null);
      setHoveredDocIdx(null);
      setHoveredMatrixCell(null);
      setHoveredClassKey(null);
      setActiveStage(deepLinkIntent.subTarget === 'search' ? 5 : 4);
    }
  }, [deepLinkIntent]);

  const activeDocs = langMode === 'en' ? enDocs : koDocs;
  const activeSearchPresets = langMode === 'en' ? SEARCH_PRESETS : KOREAN_SEARCH_PRESETS;

  const searchState = useMemo(
    () =>
      computeSearchGraph(
        activeDocs,
        queryText,
        langMode,
        koreanStrategy,
        useStopwords,
        weightMode,
        useL2Norm,
        bm25K1,
        disabledSearchTokens
      ),
    [
      activeDocs,
      queryText,
      langMode,
      koreanStrategy,
      useStopwords,
      weightMode,
      useL2Norm,
      bm25K1,
      disabledSearchTokens,
    ]
  );

  const activeCase = useMemo(
    () => CLASSIFIER_CASES.find((c) => c.id === selectedCaseId) ?? CLASSIFIER_CASES[0],
    [selectedCaseId]
  );

  // Compute live classification logits, softmax probabilities, and baseline comparison
  const classEval = useMemo(() => {
    const calcForDisabled = (disabledSet: Set<string>) => {
      const logits: Record<ClassKey, number> = {
        graphics: 0,
        baseball: 0,
        space: 0,
        mideast: 0,
      };
      for (const feat of activeCase.features) {
        if (disabledSet.has(feat.id)) continue;
        const mult = feat.isBias ? 1.0 : weightGain;
        for (const c of CLASS_META) {
          logits[c.key] += feat.weights[c.key] * mult;
        }
      }
      // Temperature-scaled softmax (scale x3.2 for legible classroom probabilities matching logistic regression magnitude)
      const temp = 3.2;
      const maxL = Math.max(...Object.values(logits));
      const exps: Record<ClassKey, number> = {
        graphics: Math.exp((logits.graphics - maxL) * temp),
        baseball: Math.exp((logits.baseball - maxL) * temp),
        space: Math.exp((logits.space - maxL) * temp),
        mideast: Math.exp((logits.mideast - maxL) * temp),
      };
      const sumExp = exps.graphics + exps.baseball + exps.space + exps.mideast;
      const probs: Record<ClassKey, number> = {
        graphics: exps.graphics / sumExp,
        baseball: exps.baseball / sumExp,
        space: exps.space / sumExp,
        mideast: exps.mideast / sumExp,
      };
      let predicted: ClassKey = 'graphics';
      for (const c of CLASS_META) {
        if (logits[c.key] > logits[predicted]) {
          predicted = c.key;
        }
      }
      const deltaRivalMinusTrue = logits[activeCase.rivalClass] - logits[activeCase.trueClass];
      return { logits, probs, predicted, deltaRivalMinusTrue };
    };

    const current = calcForDisabled(disabledClassFeatures);
    const baseline = calcForDisabled(new Set());
    return { current, baseline };
  }, [activeCase, disabledClassFeatures, weightGain]);

  const handleSelectSearchPreset = (preset: SearchPreset) => {
    setSelectedSearchPreset(preset.id);
    setQueryText(preset.query);
    setDisabledSearchTokens(new Set());
    setActiveStage(5);
  };

  const handleSwitchLang = (nextLang: LanguageMode) => {
    if (nextLang === langMode) return;
    setLangMode(nextLang);
    const defaultPreset = nextLang === 'en' ? SEARCH_PRESETS[0] : KOREAN_SEARCH_PRESETS[0];
    setSelectedSearchPreset(defaultPreset.id);
    setQueryText(defaultPreset.query);
    setDisabledSearchTokens(new Set());
    setHoveredTokenId(null);
    setHoveredMatrixCell(null);
    setIsEditingPinnedDoc(false);
    setActiveStage(5);
  };

  const togglePinDoc = (idx: number) => {
    setPinnedDocIdx((prev) => (prev === idx ? null : idx));
    setIsEditingPinnedDoc(false);
  };

  const handleChangePinnedDocText = (idx: number, nextText: string) => {
    if (langMode === 'en') {
      setEnDocs((prev) => prev.map((d, i) => (i === idx ? nextText : d)));
    } else {
      setKoDocs((prev) => prev.map((d, i) => (i === idx ? nextText : d)));
    }
  };

  const handleResetPinnedDocText = (idx: number) => {
    if (langMode === 'en') {
      setEnDocs((prev) => prev.map((d, i) => (i === idx ? DEFAULT_ENGLISH_DOCS[idx] : d)));
    } else {
      setKoDocs((prev) => prev.map((d, i) => (i === idx ? DEFAULT_KOREAN_DOCS[idx] : d)));
    }
  };

  const handleSelectCase = (caseId: string) => {
    setSelectedCaseId(caseId);
    setDisabledClassFeatures(new Set());
    setWeightGain(1.0);
    setActiveStage(4);
  };

  const handleReset = () => {
    setIsPlaying(false);
    if (taskMode === 'search') {
      setActiveStage(5);
      const defaultPreset = langMode === 'en' ? SEARCH_PRESETS[0] : KOREAN_SEARCH_PRESETS[0];
      setSelectedSearchPreset(defaultPreset.id);
      setQueryText(defaultPreset.query);
      setUseStopwords(true);
      setKoreanStrategy('morpheme');
      setWeightMode('tfidf');
      setUseL2Norm(true);
      setBm25K1(1.5);
      setDisabledSearchTokens(new Set());
      setPinnedDocIdx(null);
      setIsEditingPinnedDoc(false);
      if (langMode === 'en') {
        setEnDocs([...DEFAULT_ENGLISH_DOCS]);
      } else {
        setKoDocs([...DEFAULT_KOREAN_DOCS]);
      }
    } else {
      setActiveStage(4);
      setSelectedCaseId('test_5');
      setDisabledClassFeatures(new Set());
      setWeightGain(1.0);
    }
  };

  const toggleSearchToken = (tokenId: string) => {
    setDisabledSearchTokens((prev) => {
      const next = new Set(prev);
      if (next.has(tokenId)) next.delete(tokenId);
      else next.add(tokenId);
      return next;
    });
  };

  const toggleClassFeature = (featId: string) => {
    setDisabledClassFeatures((prev) => {
      const next = new Set(prev);
      if (next.has(featId)) next.delete(featId);
      else next.add(featId);
      return next;
    });
  };

  const biasDisabled = disabledClassFeatures.has('f_bias');
  const toggleBiasShortcut = () => toggleClassFeature('f_bias');

  const clampedStage = Math.min(activeStage, maxStage);
  const stageLabel =
    taskMode === 'search'
      ? [
          '',
          '1/5 · Query 토큰 분해',
          '2/5 · TF-IDF 원시 가중치 (q)',
          '3/5 · L2 단위 벡터 정규화 (q̂)',
          '4/5 · Term × Doc 내적 행렬',
          '5/5 · 문서 순위 출력',
        ][clampedStage]
      : [
          '',
          '1/4 · 토큰·절편 피처 입력',
          '2/4 · 선형 가중치(w·x) 전파',
          '3/4 · 4-Class 로짓 합산',
          '4/4 · Softmax & 결정 경계',
        ][clampedStage];

  return (
    <div className="min-h-[calc(100vh-4rem)] bg-[#090E1A] text-slate-100 pb-14">
      {/* Top Hyperparameter & Playback Ribbon (TensorFlow Playground + Transformer Explainer style) */}
      <div className="border-b border-slate-800/90 bg-[#0D1424]/95">
        <div className="mx-auto max-w-[1360px] px-4 sm:px-6 py-4 flex flex-wrap items-center justify-between gap-4">
          {/* Left: Stage indicator + Playback controls + Mode switcher */}
          <div className="flex flex-wrap items-center gap-4">
            <span className="font-mono text-xs font-medium text-sky-400 whitespace-nowrap shrink-0">
              05 / 08 · 체험 2
            </span>

            <div className="h-5 w-px bg-slate-800 hidden sm:block" />

            {/* Playback Controls */}
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={handleReset}
                title="초기화"
                aria-label="시뮬레이션 초기화"
                className="flex h-9 w-9 items-center justify-center rounded-full border border-slate-700 bg-slate-900 text-slate-300 hover:border-slate-500 hover:text-white transition-colors cursor-pointer"
              >
                <RotateCcw className="w-4 h-4" />
              </button>
              <button
                type="button"
                onClick={() => {
                  if (!isPlaying && activeStage >= maxStage) setActiveStage(1);
                  setIsPlaying((p) => !p);
                }}
                title={isPlaying ? '일시 정지' : '단계별 신호 흐름 재생'}
                aria-label={isPlaying ? '일시 정지' : '단계별 신호 흐름 재생'}
                className="flex h-10 w-10 items-center justify-center rounded-full bg-sky-500 text-slate-950 hover:bg-sky-400 transition-colors cursor-pointer shadow-sm"
              >
                {isPlaying ? <Pause className="w-4 h-4 fill-current" /> : <Play className="w-4 h-4 fill-current ml-0.5" />}
              </button>
              <button
                type="button"
                onClick={() => {
                  setIsPlaying(false);
                  setActiveStage((prev) => (prev >= maxStage ? 1 : prev + 1));
                }}
                title="다음 단계로 이동"
                aria-label="다음 단계로 이동"
                className="flex h-9 w-9 items-center justify-center rounded-full border border-slate-700 bg-slate-900 text-slate-300 hover:border-slate-500 hover:text-white transition-colors cursor-pointer"
              >
                <SkipForward className="w-4 h-4" />
              </button>
            </div>

            <div className="hidden xl:block">
              <div className="text-[11px] font-mono text-slate-500">Signal Stage</div>
              <div className="text-xs font-mono font-semibold text-sky-300 tabular-nums">{stageLabel}</div>
            </div>

            {/* Segmented Mode Switcher: Cosine Search vs LogReg Classification */}
            <div
              role="tablist"
              aria-label="그래프 모드 전환"
              className="inline-flex items-center rounded-lg border border-slate-800 bg-[#090E1A] p-1"
            >
              <button
                role="tab"
                aria-selected={taskMode === 'search'}
                type="button"
                onClick={() => {
                  setTaskMode('search');
                  setHoveredTokenId(null);
                  setHoveredDocIdx(null);
                  setHoveredMatrixCell(null);
                  setActiveStage(5);
                }}
                className={`inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-md text-xs font-semibold transition-colors cursor-pointer whitespace-nowrap ${
                  taskMode === 'search'
                    ? 'bg-sky-500/20 text-sky-200 border border-sky-400/40'
                    : 'text-slate-400 hover:text-slate-200 border border-transparent'
                }`}
              >
                <Search className="w-3.5 h-3.5" />
                <span>문서 검색 (Cosine)</span>
              </button>
              <button
                role="tab"
                aria-selected={taskMode === 'classify'}
                type="button"
                onClick={() => {
                  setTaskMode('classify');
                  setHoveredTokenId(null);
                  setHoveredClassKey(null);
                  setActiveStage(4);
                }}
                className={`inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-md text-xs font-semibold transition-colors cursor-pointer whitespace-nowrap ${
                  taskMode === 'classify'
                    ? 'bg-emerald-500/20 text-emerald-200 border border-emerald-400/40'
                    : 'text-slate-400 hover:text-slate-200 border border-transparent'
                }`}
              >
                <GitBranch className="w-3.5 h-3.5" />
                <span>문서 분류 (LogReg)</span>
              </button>
            </div>
          </div>

          {/* Right: Live Hyperparameter Knobs */}
          {taskMode === 'search' ? (
            <div className="flex flex-wrap items-center gap-3 text-xs">
              {/* Compact EN / KO Language Switch */}
              <div
                role="group"
                aria-label="코퍼스 언어 전환"
                className="inline-flex items-center rounded-md border border-slate-800 bg-[#090E1A] p-0.5 font-mono"
              >
                <button
                  type="button"
                  onClick={() => handleSwitchLang('en')}
                  className={`px-2 py-1 rounded text-[11px] font-semibold transition-colors cursor-pointer ${
                    langMode === 'en'
                      ? 'bg-sky-500/25 text-sky-200'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  EN
                </button>
                <button
                  type="button"
                  onClick={() => handleSwitchLang('ko')}
                  className={`px-2 py-1 rounded text-[11px] font-semibold transition-colors cursor-pointer ${
                    langMode === 'ko'
                      ? 'bg-cyan-500/25 text-cyan-200'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  KO
                </button>
              </div>

              {langMode === 'en' ? (
                <div className="flex items-center gap-1.5">
                  <span className="text-slate-400 font-mono">불용어</span>
                  <button
                    type="button"
                    onClick={() => setUseStopwords((v) => !v)}
                    className={`px-2.5 py-1 rounded-md border font-mono transition-colors cursor-pointer whitespace-nowrap ${
                      useStopwords
                        ? 'border-sky-500/50 bg-sky-500/15 text-sky-300'
                        : 'border-amber-500/50 bg-amber-500/15 text-amber-300'
                    }`}
                  >
                    {useStopwords ? 'ON (123개 제거)' : 'OFF (not 유지)'}
                  </button>
                </div>
              ) : (
                <div className="flex items-center gap-1.5">
                  <span className="text-slate-400 font-mono">토크나이저</span>
                  <button
                    type="button"
                    onClick={() =>
                      setKoreanStrategy((s) => (s === 'morpheme' ? 'whitespace' : 'morpheme'))
                    }
                    className={`px-2.5 py-1 rounded-md border font-mono transition-colors cursor-pointer whitespace-nowrap ${
                      koreanStrategy === 'morpheme'
                        ? 'border-cyan-500/50 bg-cyan-500/15 text-cyan-300'
                        : 'border-amber-500/50 bg-amber-500/15 text-amber-300'
                    }`}
                  >
                    {koreanStrategy === 'morpheme' ? '형태소 (어근 통합)' : '공백 분리 (조사 미분리)'}
                  </button>
                </div>
              )}

              <div className="flex items-center gap-1.5">
                <span className="text-slate-400 font-mono">가중치</span>
                <select
                  aria-label="가중치 계산 방식"
                  value={weightMode}
                  onChange={(e) => setWeightMode(e.target.value as SearchWeightMode)}
                  className="rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1 font-mono text-slate-200 focus:border-sky-400 focus:outline-none cursor-pointer"
                >
                  <option value="tfidf">Smooth TF-IDF</option>
                  <option value="sublinear">Sublinear (1+ln tf)</option>
                  <option value="bm25">BM25 포화 모델</option>
                </select>
              </div>

              {weightMode === 'bm25' ? (
                <div className="flex items-center gap-2">
                  <span className="text-slate-400 font-mono tabular-nums">k₁={bm25K1.toFixed(1)}</span>
                  <input
                    type="range"
                    min={0.5}
                    max={3.0}
                    step={0.1}
                    value={bm25K1}
                    onChange={(e) => setBm25K1(Number(e.target.value))}
                    aria-label="BM25 k1 파라미터"
                    className="w-20 accent-emerald-400 cursor-pointer"
                  />
                </div>
              ) : (
                <div className="flex items-center gap-1.5">
                  <span className="text-slate-400 font-mono">L2</span>
                  <button
                    type="button"
                    onClick={() => setUseL2Norm((v) => !v)}
                    className={`px-2.5 py-1 rounded-md border font-mono transition-colors cursor-pointer whitespace-nowrap ${
                      useL2Norm
                        ? 'border-emerald-500/50 bg-emerald-500/15 text-emerald-300'
                        : 'border-rose-500/50 bg-rose-500/15 text-rose-300'
                    }`}
                  >
                    {useL2Norm ? 'ON (‖x̂‖₂=1)' : 'OFF (원시 내적)'}
                  </button>
                </div>
              )}
            </div>
          ) : (
            <div className="flex flex-wrap items-center gap-5 text-xs">
              <div className="flex items-center gap-2">
                <span className="text-slate-400 font-mono">절편 편향 (b)</span>
                <button
                  type="button"
                  onClick={toggleBiasShortcut}
                  className={`px-2.5 py-1 rounded-md border font-mono transition-colors cursor-pointer whitespace-nowrap ${
                    !biasDisabled
                      ? 'border-amber-500/50 bg-amber-500/15 text-amber-300'
                      : 'border-emerald-500/50 bg-emerald-500/15 text-emerald-300'
                  }`}
                >
                  {!biasDisabled ? 'ON (실측 편향 포함)' : 'OFF (순수 단어만)'}
                </button>
              </div>

              <div className="flex items-center gap-2">
                <span className="text-slate-400 font-mono tabular-nums">단어 가중치 배율 {weightGain.toFixed(1)}×</span>
                <input
                  type="range"
                  min={0.4}
                  max={2.0}
                  step={0.1}
                  value={weightGain}
                  onChange={(e) => setWeightGain(Number(e.target.value))}
                  aria-label="단어 가중치 배율"
                  className="w-24 accent-sky-400 cursor-pointer"
                />
              </div>

              {/* TF Playground style signed color bar */}
              <div className="hidden md:flex items-center gap-2 font-mono text-[11px] text-slate-400">
                <span className="text-amber-400">−1 반대</span>
                <div className="h-2.5 w-24 rounded-sm bg-gradient-to-r from-amber-500 via-slate-700 to-sky-400" />
                <span className="text-sky-400">+1 지지</span>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Main Interactive Workspace */}
      <div className="mx-auto max-w-[1360px] px-4 sm:px-6 pt-4">
        {onNavigate && (
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-800/90 bg-[#0D1424]/85 px-4 py-2 text-xs">
            <span className="text-slate-400 break-keep">
              {taskMode === 'search'
                ? '코사인 유사도 검색 그래프와 연관된 수식 시뮬레이터·M3 구현 코드로 바로 이동할 수 있습니다.'
                : '로지스틱 회귀 선형 분류 그래프와 연관된 M4 결정 마진 코드·오분류 5건 실측으로 바로 이동할 수 있습니다.'}
            </span>
            <div className="flex flex-wrap items-center gap-2 shrink-0">
              {taskMode === 'search' ? (
                <>
                  <button
                    type="button"
                    onClick={() => onNavigate('simulator')}
                    className="inline-flex items-center gap-1.5 rounded-md border border-slate-700 bg-[#111827] px-2.5 py-1 text-[11px] font-medium text-slate-200 hover:border-sky-500/50 hover:text-sky-300 transition-colors cursor-pointer whitespace-nowrap"
                  >
                    <span>04 시뮬레이터</span>
                    <ArrowRight className="w-3 h-3" aria-hidden="true" />
                  </button>
                  <button
                    type="button"
                    onClick={() => onNavigate('code-review', 'm3')}
                    className="inline-flex items-center gap-1.5 rounded-md border border-sky-500/35 bg-sky-500/10 px-2.5 py-1 text-[11px] font-medium text-sky-200 hover:bg-sky-500/20 transition-colors cursor-pointer whitespace-nowrap"
                  >
                    <Code2 className="w-3 h-3" aria-hidden="true" />
                    <span>06 M3 검색 코드</span>
                  </button>
                </>
              ) : (
                <>
                  <button
                    type="button"
                    onClick={() => onNavigate('code-review', 'm4')}
                    className="inline-flex items-center gap-1.5 rounded-md border border-emerald-500/35 bg-emerald-500/10 px-2.5 py-1 text-[11px] font-medium text-emerald-200 hover:bg-emerald-500/20 transition-colors cursor-pointer whitespace-nowrap"
                  >
                    <Code2 className="w-3 h-3" aria-hidden="true" />
                    <span>06 M4 분류 코드</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => onNavigate('benchmarks', 'misclassified')}
                    className="inline-flex items-center gap-1.5 rounded-md border border-slate-700 bg-[#111827] px-2.5 py-1 text-[11px] font-medium text-slate-200 hover:border-rose-400/50 hover:text-rose-200 transition-colors cursor-pointer whitespace-nowrap"
                  >
                    <BarChart3 className="w-3 h-3" aria-hidden="true" />
                    <span>07 오분류 5건 실측</span>
                  </button>
                </>
              )}
            </div>
          </div>
        )}
        {taskMode === 'search' ? (
          <div className="space-y-3">
            {/* Compact Row 1: Query Input + Inline Scenario Presets (Transformer Explainer style) */}
            <div className="rounded-xl border border-slate-800 bg-[#111827]/85 px-4 py-2.5 flex flex-col lg:flex-row lg:items-center gap-3">
              <div className="flex items-center gap-2.5 flex-1 min-w-0">
                <label
                  htmlFor="graph-query-input"
                  className="text-[11px] font-mono text-sky-400 whitespace-nowrap shrink-0"
                >
                  PHASE 2 · QUERY
                </label>
                <input
                  id="graph-query-input"
                  type="text"
                  value={queryText}
                  onChange={(e) => {
                    setQueryText(e.target.value);
                    setSelectedSearchPreset('custom');
                  }}
                  placeholder={langMode === 'en' ? '예: space satellite launch' : '예: 학교에 궤도에서 위성이'}
                  className="w-full rounded-lg border border-slate-700 bg-[#090E1A] px-3 py-1.5 text-xs font-mono text-slate-100 focus:border-sky-400 focus:outline-none"
                />
              </div>

              <div className="flex items-center gap-1.5 overflow-x-auto shrink-0">
                <span className="text-[11px] font-mono text-slate-500 mr-1 whitespace-nowrap">프리셋:</span>
                {activeSearchPresets.map((preset) => {
                  const active = selectedSearchPreset === preset.id;
                  return (
                    <button
                      key={preset.id}
                      type="button"
                      onClick={() => handleSelectSearchPreset(preset)}
                      title={`${preset.title} — ${preset.subtitle}`}
                      className={`px-2.5 py-1.5 rounded-lg border text-[11px] font-medium whitespace-nowrap shrink-0 transition-colors cursor-pointer ${
                        active
                          ? 'border-sky-400/60 bg-sky-500/15 text-sky-200'
                          : 'border-slate-800 bg-[#0B1120] text-slate-400 hover:border-slate-700 hover:text-slate-200'
                      }`}
                    >
                      {preset.title}
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Compact Row 2: Single Horizontal Row for Phase 1 Indexed Corpus D1~D5 (Click to Pin + Hover Preview) */}
            <div className="rounded-xl border border-slate-800 bg-[#111827]/75 px-3.5 py-2 flex flex-col md:flex-row md:items-center gap-2.5">
              <div className="flex items-center gap-1.5 text-[11px] font-mono text-slate-300 whitespace-nowrap shrink-0">
                <Lock className="w-3.5 h-3.5 text-amber-400 shrink-0" />
                <span>Phase 1 색인 코퍼스</span>
                <span className="text-slate-500 tabular-nums">(|V|={searchState.vocabSize} · 클릭 고정)</span>
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-2 flex-1 min-w-0">
                {searchState.docs.map((doc, idx) => {
                  const isPinned = pinnedDocIdx === idx;
                  const isHov = hoveredDocIdx === idx;
                  const hasScore = doc.score > 1e-6;
                  const isTop = hasScore && doc.rank === 1;
                  return (
                    <button
                      key={doc.docId}
                      type="button"
                      aria-pressed={isPinned}
                      title={`${doc.label} 클릭하여 L2 벡터(d̂_t) 고정/해제 — ${doc.rawText}`}
                      onMouseEnter={() => setHoveredDocIdx(idx)}
                      onMouseLeave={() => setHoveredDocIdx(null)}
                      onClick={() => togglePinDoc(idx)}
                      className={`text-left rounded-lg border px-2.5 py-1.5 transition-colors cursor-pointer min-w-0 ${
                        isPinned
                          ? hasScore
                            ? 'border-emerald-400 bg-emerald-500/20 text-slate-100 ring-1 ring-emerald-400/40'
                            : 'border-amber-400/75 border-dashed bg-slate-900/95 text-slate-200 ring-1 ring-amber-400/25'
                          : isHov
                          ? 'border-sky-400/70 bg-sky-500/12 text-slate-100'
                          : isTop
                          ? 'border-emerald-500/35 bg-emerald-500/5 text-slate-200 hover:border-emerald-400/60'
                          : 'border-slate-800/90 bg-[#0B1120]/90 text-slate-400 hover:border-slate-700'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-1 text-[11px] font-mono">
                        <span
                          className={`inline-flex items-center gap-1 ${
                            isPinned
                              ? hasScore
                                ? 'text-emerald-200 font-bold'
                                : 'text-amber-300 font-bold'
                              : hasScore
                              ? 'text-emerald-300 font-semibold'
                              : 'text-slate-500'
                          }`}
                        >
                          {isPinned && (
                            <Pin
                              className={`w-3 h-3 fill-current ${
                                hasScore ? 'text-emerald-300' : 'text-amber-400'
                              }`}
                            />
                          )}
                          <span>
                            {doc.label} <span className="text-[10px] opacity-80">#{doc.rank}</span>
                          </span>
                        </span>
                        <span className="tabular-nums text-[10.5px] text-slate-300">
                          {doc.score.toFixed(4)}
                        </span>
                      </div>
                      <p className="mt-0.5 truncate text-[10.5px] text-slate-400">{doc.rawText}</p>
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Slim 1-Line Contextual Diagnostic Alerts (Negation Loss / Zero Vector) */}
            {langMode === 'en' && useStopwords && searchState.hasQueryNegationLoss && (
              <div className="rounded-xl border border-amber-500/40 bg-amber-500/10 px-4 py-2 flex flex-wrap items-center justify-between gap-2 text-xs">
                <div className="flex items-center gap-2 text-amber-200">
                  <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0" />
                  <span>
                    부정어(<strong className="font-mono">{searchState.negationTokens.join(', ')}</strong>)가
                    불용어 목록(a4-1-en-v1)에 의해 차단되어 의미가 반전될 수 있습니다.
                  </span>
                </div>
                <button
                  type="button"
                  onClick={() => setUseStopwords(false)}
                  className="px-2.5 py-1 rounded-md border border-amber-400/50 bg-amber-500/20 font-mono text-[11px] text-amber-100 hover:bg-amber-500/30 transition-colors cursor-pointer whitespace-nowrap"
                >
                  불용어 OFF로 비교
                </button>
              </div>
            )}

            {searchState.isZeroQuery && (
              <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-2 flex flex-wrap items-center justify-between gap-2 text-xs text-rose-200">
                <div className="flex items-center gap-2">
                  <AlertTriangle className="w-4 h-4 text-rose-400 shrink-0" />
                  <span className="font-mono">
                    영벡터 예외 (‖q‖₂ = 0): Phase 1 학습 어휘(|V|={searchState.vocabSize})와 매칭된 토큰이 없어
                    0으로 나눗셈을 방어하고 모든 문서를 90° 직교(0.0000) 처리했습니다.
                  </span>
                </div>
                {langMode === 'ko' && koreanStrategy === 'whitespace' && (
                  <button
                    type="button"
                    onClick={() => setKoreanStrategy('morpheme')}
                    className="px-2.5 py-1 rounded-md border border-cyan-400/50 bg-cyan-500/20 font-mono text-[11px] text-cyan-100 hover:bg-cyan-500/30 transition-colors cursor-pointer whitespace-nowrap"
                  >
                    형태소 어근 추출로 전환
                  </button>
                )}
              </div>
            )}

            {/* Wide Main Stage: 9 cols Graph Canvas + 3 cols Live Cosine Output */}
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start">
              <section className="lg:col-span-9 rounded-2xl border border-slate-800 bg-[#111827]/85 p-4 sm:p-5">
                <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
                  <div>
                    <h1 className="text-base sm:text-lg font-semibold text-slate-100">
                      TF-IDF · 코사인 유사도 신호 흐름 그래프
                    </h1>
                    <p className="text-xs text-slate-400 mt-0.5">
                      좌측 토큰을 클릭해 ON/OFF하거나 그래프에 마우스를 올려 경로를 추적하고, 상단 코퍼스·우측 랭킹을 클릭해 전체 L2 벡터(d̂_t)를 고정 분석하세요.
                    </p>
                  </div>
                  <div className="text-xs font-mono text-slate-400 tabular-nums">
                    활성 토큰 {searchState.activeTokens.length} / {searchState.tokens.length}
                  </div>
                </div>

                {/* SVG Stage Container */}
                <div className="rounded-xl border border-slate-800/90 bg-[#0B1120] p-3 overflow-x-auto">
                  <SearchFlowSvg
                    state={searchState}
                    activeStage={activeStage}
                    isPlaying={isPlaying}
                    weightMode={weightMode}
                    useL2Norm={useL2Norm}
                    hoveredTokenId={hoveredTokenId}
                    setHoveredTokenId={setHoveredTokenId}
                    hoveredDocIdx={hoveredDocIdx}
                    setHoveredDocIdx={setHoveredDocIdx}
                    hoveredMatrixCell={hoveredMatrixCell}
                    setHoveredMatrixCell={setHoveredMatrixCell}
                    onToggleToken={toggleSearchToken}
                  />
                </div>

                {/* Bottom Interactive Formula Inspector */}
                <div className="mt-3 rounded-xl border border-slate-800/80 bg-[#0B1120]/90 px-4 py-2.5 flex items-start gap-3">
                  <Info className="w-4 h-4 text-sky-400 mt-0.5 shrink-0" />
                  <div className="text-xs font-mono text-slate-300 leading-relaxed tabular-nums">
                    <SearchInspectorText
                      state={searchState}
                      weightMode={weightMode}
                      useL2Norm={useL2Norm}
                      hoveredTokenId={hoveredTokenId}
                      hoveredDocIdx={hoveredDocIdx}
                      pinnedDocIdx={pinnedDocIdx}
                      hoveredMatrixCell={hoveredMatrixCell}
                    />
                  </div>
                </div>

                {/* Dedicated Pinned Document L2 Unit Vector Decomposition Panel */}
                {pinnedDocIdx !== null && searchState.docs[pinnedDocIdx] && (
                  <PinnedDocVectorPanel
                    doc={searchState.docs[pinnedDocIdx]}
                    isEdited={
                      searchState.docs[pinnedDocIdx].rawText !==
                      (langMode === 'en'
                        ? DEFAULT_ENGLISH_DOCS[pinnedDocIdx]
                        : DEFAULT_KOREAN_DOCS[pinnedDocIdx])
                    }
                    weightMode={weightMode}
                    useL2Norm={useL2Norm}
                    langMode={langMode}
                    koreanStrategy={koreanStrategy}
                    isEditing={isEditingPinnedDoc}
                    onToggleEdit={() => setIsEditingPinnedDoc((v) => !v)}
                    onChangeDocText={(nextText) => handleChangePinnedDocText(pinnedDocIdx, nextText)}
                    onResetDocText={() => handleResetPinnedDocText(pinnedDocIdx)}
                    onUnpin={() => {
                      setPinnedDocIdx(null);
                      setIsEditingPinnedDoc(false);
                    }}
                    hoveredTokenId={hoveredTokenId}
                    setHoveredTokenId={setHoveredTokenId}
                  />
                )}
              </section>

              <aside className="lg:col-span-3 rounded-2xl border border-slate-800 bg-[#111827]/85 p-4 sm:p-5 space-y-4">
                <SearchOutputPanel
                  state={searchState}
                  weightMode={weightMode}
                  useL2Norm={useL2Norm}
                  hoveredDocIdx={hoveredDocIdx}
                  setHoveredDocIdx={setHoveredDocIdx}
                  pinnedDocIdx={pinnedDocIdx}
                  onTogglePinDoc={togglePinDoc}
                />
              </aside>
            </div>
          </div>
        ) : (
          /* Classification Mode: Classic 3-Zone TensorFlow Playground Layout */
          <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
            <aside className="xl:col-span-3 rounded-2xl border border-slate-800 bg-[#111827]/85 p-5 space-y-5">
              <div>
                <div className="text-xs font-mono text-emerald-400 mb-1">DATA · TEST CASES</div>
                <h2 className="text-base font-semibold text-slate-100">실측 오분류 · 정상 사례 선택</h2>
                <p className="mt-1 text-xs text-slate-400 leading-relaxed">
                  A4-1 LogisticRegression 실측 사례를 불러와 토큰·절편 노드를 직접 켜고 끄며 결정 경계 변화를 실험하세요.
                </p>
              </div>

              <div className="space-y-2">
                {CLASSIFIER_CASES.map((c) => {
                  const active = c.id === selectedCaseId;
                  return (
                    <button
                      key={c.id}
                      type="button"
                      onClick={() => handleSelectCase(c.id)}
                      className={`w-full text-left rounded-xl border p-3 transition-colors cursor-pointer ${
                        active
                          ? 'border-sky-400/60 bg-sky-500/12 text-slate-100'
                          : 'border-slate-800 bg-[#0B1120] text-slate-300 hover:border-slate-700'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-xs font-semibold">{c.title}</span>
                        <span
                          className={`text-[10px] font-mono ${
                            c.expectedOutcome === 'correct' ? 'text-emerald-400' : 'text-rose-400'
                          }`}
                        >
                          {c.expectedOutcome === 'correct' ? '정답 기준' : '오분류 분석'}
                        </span>
                      </div>
                      <div className="mt-1 text-[11px] font-mono text-slate-400 tabular-nums">{c.subtitle}</div>
                    </button>
                  );
                })}
              </div>

              <div className="pt-4 border-t border-slate-800/80 space-y-2">
                <div className="text-xs font-mono text-slate-400">선택 문서 스니펫 &amp; 진단</div>
                <p className="text-xs font-mono text-slate-200 bg-[#0B1120] border border-slate-800 rounded-lg p-2.5 leading-relaxed">
                  {activeCase.snippet}
                </p>
                <p className="text-xs text-slate-400 leading-relaxed">{activeCase.summary}</p>
              </div>
            </aside>

            <section className="xl:col-span-6 rounded-2xl border border-slate-800 bg-[#111827]/85 p-5">
              <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
                <div>
                  <h1 className="text-base sm:text-lg font-semibold text-slate-100">
                    LogisticRegression 4-Class 가중치 · 절편 노드 그래프
                  </h1>
                  <p className="text-xs text-slate-400 mt-0.5">
                    좌측 토큰·절편 타일을 클릭해 ON/OFF하면 파랑(+)/주황(−) 가중치 선과 우측 결정 경계가 즉시 이동합니다.
                  </p>
                </div>
                <div className="text-xs font-mono text-slate-400 tabular-nums">
                  활성 피처 {activeCase.features.length - disabledClassFeatures.size} / {activeCase.features.length}
                </div>
              </div>

              <div className="rounded-xl border border-slate-800/90 bg-[#0B1120] p-3 overflow-x-auto">
                <ClassifierFlowSvg
                  activeCase={activeCase}
                  disabledFeatures={disabledClassFeatures}
                  weightGain={weightGain}
                  evalResult={classEval.current}
                  activeStage={activeStage}
                  isPlaying={isPlaying}
                  hoveredFeatureId={hoveredTokenId}
                  setHoveredFeatureId={setHoveredTokenId}
                  hoveredClassKey={hoveredClassKey}
                  setHoveredClassKey={setHoveredClassKey}
                  onToggleFeature={toggleClassFeature}
                />
              </div>

              <div className="mt-3 rounded-xl border border-slate-800/80 bg-[#0B1120]/90 px-4 py-3 flex items-start gap-3">
                <Info className="w-4 h-4 text-sky-400 mt-0.5 shrink-0" />
                <div className="text-xs font-mono text-slate-300 leading-relaxed tabular-nums">
                  <ClassifierInspectorText
                    activeCase={activeCase}
                    disabledFeatures={disabledClassFeatures}
                    weightGain={weightGain}
                    evalResult={classEval.current}
                    hoveredFeatureId={hoveredTokenId}
                    hoveredClassKey={hoveredClassKey}
                  />
                </div>
              </div>
            </section>

            <aside className="xl:col-span-3 rounded-2xl border border-slate-800 bg-[#111827]/85 p-5 space-y-5">
              <ClassifierOutputPanel
                activeCase={activeCase}
                current={classEval.current}
                baseline={classEval.baseline}
                hoveredClassKey={hoveredClassKey}
                setHoveredClassKey={setHoveredClassKey}
              />
            </aside>
          </div>
        )}
      </div>
    </div>
  );
};

/* ============================================================================
   SEARCH MODE SVG: Transformer Explainer inspired Token → IDF → Matrix → Docs
   ============================================================================ */
const SearchFlowSvg: React.FC<{
  state: SearchGraphState;
  activeStage: number;
  isPlaying: boolean;
  weightMode: SearchWeightMode;
  useL2Norm: boolean;
  hoveredTokenId: string | null;
  setHoveredTokenId: (id: string | null) => void;
  hoveredDocIdx: number | null;
  setHoveredDocIdx: (idx: number | null) => void;
  hoveredMatrixCell: { tokenId: string; docIdx: number } | null;
  setHoveredMatrixCell: (c: { tokenId: string; docIdx: number } | null) => void;
  onToggleToken: (id: string) => void;
}> = ({
  state,
  activeStage,
  isPlaying,
  weightMode,
  useL2Norm,
  hoveredTokenId,
  setHoveredTokenId,
  hoveredDocIdx,
  setHoveredDocIdx,
  hoveredMatrixCell,
  setHoveredMatrixCell,
  onToggleToken,
}) => {
  const tokens = state.tokens;
  const activeTokens = state.activeTokens;

  // Vertical layout helpers (shifted slightly down to accommodate Phase 1 Frozen Index Handoff rail)
  const yOffset = 28;
  const tokenStartY = 74 + yOffset;
  const tokenStep = tokens.length > 5 ? 60 : 72;
  const tokenPos = new Map<string, number>();
  tokens.forEach((t, i) => tokenPos.set(t.id, tokenStartY + i * tokenStep));

  const activeStartY = 96 + yOffset;
  const activeStep = activeTokens.length > 5 ? 56 : activeTokens.length > 4 ? 64 : 76;
  const activePos = new Map<string, number>();
  activeTokens.forEach((t, i) => activePos.set(t.id, activeStartY + i * activeStep));

  const docStartY = 86 + yOffset;
  const docStep = 82;
  const docY = (idx: number) => docStartY + idx * docStep;

  // Matrix center card coordinates (Stage 4 of 5) — widened slightly so D1..D5 & numbers never crowd
  const matX = 565;
  const matY = 74 + yOffset;
  const matW = 196;
  const matH = 392;
  const colSpacing = 36;
  const matColStartX = matX + 26;

  const maxRawWeight = Math.max(1.0, ...activeTokens.map((t) => (weightMode === 'bm25' ? t.idf : t.rawWeight)));
  const maxL2Weight = Math.max(
    1.0,
    ...activeTokens.map((t) => (weightMode === 'bm25' || !useL2Norm ? t.l2Weight : 1.0))
  );
  const maxContrib = Math.max(
    0.05,
    ...activeTokens.flatMap((t) => t.docContributions)
  );
  const maxDocScore = Math.max(0.05, ...state.docs.map((d) => d.score));

  const anyHover = hoveredTokenId !== null || hoveredDocIdx !== null || hoveredMatrixCell !== null;

  const isTokenHighlighted = (id: string) => {
    if (!anyHover) return true;
    if (hoveredTokenId === id) return true;
    if (hoveredMatrixCell?.tokenId === id) return true;
    if (hoveredDocIdx !== null) {
      const tok = tokens.find((t) => t.id === id);
      return Boolean(tok && tok.docContributions[hoveredDocIdx] > 1e-6);
    }
    return false;
  };

  const isDocHighlighted = (idx: number) => {
    if (!anyHover) return true;
    if (hoveredDocIdx === idx) return true;
    if (hoveredMatrixCell?.docIdx === idx) return true;
    if (hoveredTokenId !== null) {
      const tok = tokens.find((t) => t.id === hoveredTokenId);
      return Boolean(tok && tok.docContributions[idx] > 1e-6);
    }
    return false;
  };

  const isL2Active = weightMode !== 'bm25' && useL2Norm;

  return (
    <svg
      viewBox="0 0 980 524"
      className="w-full min-w-[780px] h-auto select-none"
      role="img"
      aria-label="Phase 1 고정 인덱스와 Phase 2 질의 토큰이 TF-IDF 원시 가중치(q), L2 정규화(q̂), 내적 행렬을 거쳐 D1~D5 문서 순위로 흐르는 5단계 노드 그래프"
    >
      {/* Top Phase 1 Frozen Index Handoff Bar (Data Leakage Prevention) */}
      <g opacity={activeStage >= 2 ? 0.95 : 0.45}>
        <rect
          x="196"
          y="6"
          width="132"
          height="20"
          rx="5"
          fill="#1E1B12"
          stroke="#F59E0B"
          strokeOpacity="0.45"
          strokeWidth="1"
          strokeDasharray="3 2"
        />
        <text
          x="262"
          y="19"
          textAnchor="middle"
          fill="#FCD34D"
          fontSize="8.5"
          fontWeight="600"
          fontFamily="IBM Plex Mono, monospace"
        >
          Phase 1 고정 IDF (|V|={state.vocabSize})
        </text>
        <line
          x1="262"
          y1="26"
          x2="262"
          y2="40"
          stroke="#F59E0B"
          strokeOpacity="0.55"
          strokeWidth="1.2"
          strokeDasharray="2 2"
        />
        <polygon points="258,38 266,38 262,44" fill="#F59E0B" fillOpacity="0.7" />
      </g>

      <g opacity={activeStage >= 4 ? 0.95 : 0.45}>
        <rect
          x={matX}
          y="6"
          width={matW}
          height="20"
          rx="5"
          fill="#1E1B12"
          stroke="#F59E0B"
          strokeOpacity="0.45"
          strokeWidth="1"
          strokeDasharray="3 2"
        />
        <text
          x={matX + matW / 2}
          y="19"
          textAnchor="middle"
          fill="#FCD34D"
          fontSize="8.5"
          fontWeight="600"
          fontFamily="IBM Plex Mono, monospace"
        >
          Phase 1 고정 문서 행렬 D̂ (5×{state.vocabSize})
        </text>
        <line
          x1={matX + matW / 2}
          y1="26"
          x2={matX + matW / 2}
          y2="40"
          stroke="#F59E0B"
          strokeOpacity="0.55"
          strokeWidth="1.2"
          strokeDasharray="2 2"
        />
        <polygon
          points={`${matX + matW / 2 - 4},38 ${matX + matW / 2 + 4},38 ${matX + matW / 2},44`}
          fill="#F59E0B"
          fillOpacity="0.7"
        />
      </g>

      {/* Column Stage Headers (5 Stages) */}
      <text x="12" y={24 + yOffset} fill={activeStage >= 1 ? '#7DD3FC' : '#475569'} fontSize="10.5" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
        1. QUERY TOKENS
      </text>
      <text x="12" y={38 + yOffset} fill="#64748B" fontSize="9" fontFamily="IBM Plex Mono, monospace">
        클릭하여 ON/OFF
      </text>

      <text x="196" y={24 + yOffset} fill={activeStage >= 2 ? '#7DD3FC' : '#475569'} fontSize="10.5" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
        2. {weightMode === 'bm25' ? 'BM25 IDF' : 'TF-IDF (q)'}
      </text>
      <text x="196" y={38 + yOffset} fill="#64748B" fontSize="9" fontFamily="IBM Plex Mono, monospace">
        {weightMode === 'bm25' ? '희소어 가중치 idf(t)' : '정규화 전 원시 q_t'}
      </text>

      <text x="388" y={24 + yOffset} fill={activeStage >= 3 ? '#38BDF8' : '#475569'} fontSize="10.5" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
        3. L2 NORM (q̂)
      </text>
      <text x="388" y={38 + yOffset} fill={isL2Active ? '#34D399' : '#94A3B8'} fontSize="9" fontFamily="IBM Plex Mono, monospace">
        {weightMode === 'bm25'
          ? 'BM25 (길이보정 내장)'
          : useL2Norm
          ? `÷ ‖q‖₂(${state.queryNorm.toFixed(2)}) → ‖q̂‖₂=1`
          : 'L2 OFF (q̂_t = q_t)'}
      </text>

      <text x={matX} y={24 + yOffset} fill={activeStage >= 4 ? '#6EE7B7' : '#475569'} fontSize="10.5" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
        4. TERM × DOC MATRIX
      </text>
      <text x={matX} y={38 + yOffset} fill="#64748B" fontSize="9" fontFamily="IBM Plex Mono, monospace">
        {weightMode === 'bm25' ? 'BM25 단어별 기여도' : useL2Norm ? '내적 기여도 (d̂_t · q̂_t)' : '원시 내적 (d_t · q_t)'}
      </text>

      <text x="814" y={24 + yOffset} fill={activeStage >= 5 ? '#6EE7B7' : '#475569'} fontSize="10.5" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
        5. DOC RANKING
      </text>
      <text x="814" y={38 + yOffset} fill="#64748B" fontSize="9" fontFamily="IBM Plex Mono, monospace">
        D1~D5 합산 스코어 (출력)
      </text>

      {/* Subtle L2 divisor annotation between Col 2 and Col 3 */}
      {activeTokens.length > 0 && (
        <text
          x="358"
          y={60 + yOffset}
          textAnchor="middle"
          fill={activeStage >= 3 ? (isL2Active ? '#34D399' : '#64748B') : '#334155'}
          fontSize="9"
          fontFamily="IBM Plex Mono, monospace"
        >
          {isL2Active ? `÷ ${state.queryNorm.toFixed(2)}` : 'pass'}
        </text>
      )}

      {/* Matrix D1..D5 column headers positioned cleanly ABOVE the matrix box */}
      {state.docs.map((doc, dIdx) => {
        const cx = matColStartX + dIdx * colSpacing;
        return (
          <text
            key={doc.docId}
            x={cx}
            y={matY - 9}
            textAnchor="middle"
            fill={isDocHighlighted(dIdx) ? '#CBD5E1' : '#475569'}
            fontSize="10"
            fontWeight="700"
            fontFamily="IBM Plex Mono, monospace"
          >
            {doc.label}
          </text>
        );
      })}

      {/* Stage 4: Center Matrix Card (Transformer Explainer Attention Card motif) */}
      <rect
        x={matX}
        y={matY}
        width={matW}
        height={matH}
        rx="12"
        fill="#0F172A"
        stroke={activeStage >= 4 ? '#1E3A5F' : '#1E293B'}
        strokeWidth="1.2"
      />

      {/* Subtle vertical column guides inside matrix box linking D1..D5 headers to dots */}
      {state.docs.map((doc, dIdx) => {
        const cx = matColStartX + dIdx * colSpacing;
        return (
          <line
            key={`col-guide-${doc.docId}`}
            x1={cx}
            y1={matY + 8}
            x2={cx}
            y2={matY + matH - 8}
            stroke={isDocHighlighted(dIdx) ? '#1E293B' : '#0F172A'}
            strokeWidth="0.9"
            strokeDasharray="2 3"
          />
        );
      })}

      {/* Stage 1 -> Stage 2 Bezier Ribbons (Tokens -> Raw TF-IDF q) */}
      {tokens.map((tok) => {
        const y1 = tokenPos.get(tok.id) ?? 80;
        const hl = isTokenHighlighted(tok.id);
        if (tok.status !== 'active' || tok.disabledByUser) {
          // Blocked stub ribbon (dropped stopword / OOV / user disabled)
          return (
            <g key={`blk-${tok.id}`} opacity={activeStage >= 1 ? (hl ? 0.72 : 0.2) : 0.15}>
              <path
                d={`M 142 ${y1} L 172 ${y1}`}
                stroke={tok.status === 'negation_stopword' ? '#FB7185' : '#64748B'}
                strokeWidth="1.5"
                strokeDasharray="3 3"
              />
              <line x1="170" y1={y1 - 5.5} x2="179" y2={y1 + 5.5} stroke="#FB7185" strokeWidth="1.6" />
              <line x1="179" y1={y1 - 5.5} x2="170" y2={y1 + 5.5} stroke="#FB7185" strokeWidth="1.6" />
            </g>
          );
        }

        const y2 = activePos.get(tok.id) ?? y1;
        const strokeW = Math.max(1.6, Math.min(6.8, tok.idf * 2.0));
        return (
          <path
            key={`e12-${tok.id}`}
            d={cubicPath(142, y1, 196, y2)}
            fill="none"
            stroke="#38BDF8"
            strokeWidth={strokeW}
            strokeOpacity={activeStage >= 2 ? (hl ? 0.72 : 0.1) : 0.12}
            strokeDasharray={isPlaying && activeStage === 2 ? '6 4' : undefined}
            className={isPlaying && activeStage === 2 ? 'animate-dash-flow' : undefined}
          />
        );
      })}

      {/* Stage 2 -> Stage 3 Bezier Ribbons (Raw TF-IDF q -> L2 Norm q̂) */}
      {activeTokens.map((tok) => {
        const y = activePos.get(tok.id) ?? 96 + yOffset;
        const hl = isTokenHighlighted(tok.id);
        const val = weightMode === 'bm25' ? tok.idf : tok.rawWeight;
        const strokeW = Math.max(1.5, Math.min(6.5, (val / maxRawWeight) * 5.8));
        return (
          <path
            key={`e23-${tok.id}`}
            d={cubicPath(328, y, 388, y)}
            fill="none"
            stroke={isL2Active ? '#22D3EE' : '#64748B'}
            strokeWidth={strokeW}
            strokeOpacity={activeStage >= 3 ? (hl ? 0.76 : 0.1) : 0.12}
            strokeDasharray={
              !isL2Active
                ? '4 3'
                : isPlaying && activeStage === 3
                ? '6 4'
                : undefined
            }
            className={isPlaying && activeStage === 3 ? 'animate-dash-flow' : undefined}
          />
        );
      })}

      {/* Stage 3 -> Stage 4 (Matrix Row) Ribbons */}
      {activeTokens.map((tok) => {
        const y = activePos.get(tok.id) ?? 96 + yOffset;
        const hl = isTokenHighlighted(tok.id);
        const strokeW = Math.max(1.5, Math.min(6.5, (tok.l2Weight / maxL2Weight) * 5.8));
        return (
          <path
            key={`e34-${tok.id}`}
            d={cubicPath(520, y, matX, y)}
            fill="none"
            stroke="#38BDF8"
            strokeWidth={strokeW}
            strokeOpacity={activeStage >= 4 ? (hl ? 0.78 : 0.1) : 0.12}
            strokeDasharray={isPlaying && activeStage === 4 ? '6 4' : undefined}
            className={isPlaying && activeStage === 4 ? 'animate-dash-flow' : undefined}
          />
        );
      })}

      {/* Stage 4 (Matrix) -> Stage 5 (Documents D1..D5) Ribbons */}
      {activeTokens.map((tok) => {
        const yRow = activePos.get(tok.id) ?? 96 + yOffset;
        return tok.docContributions.map((contrib, dIdx) => {
          if (contrib <= 1e-6) return null;
          const yTarget = docY(dIdx);
          const isExactCell =
            hoveredMatrixCell?.tokenId === tok.id && hoveredMatrixCell?.docIdx === dIdx;
          const hl =
            !anyHover ||
            isExactCell ||
            hoveredTokenId === tok.id ||
            hoveredDocIdx === dIdx;
          const w = Math.max(1.4, (contrib / maxContrib) * 7.5);
          return (
            <path
              key={`e45-${tok.id}-${dIdx}`}
              d={cubicPath(matX + matW, yRow, 814, yTarget)}
              fill="none"
              stroke={isExactCell ? '#7DD3FC' : '#34D399'}
              strokeWidth={isExactCell ? w + 1.5 : w}
              strokeOpacity={activeStage >= 5 ? (hl ? 0.78 : 0.08) : 0.1}
              strokeDasharray={isPlaying && activeStage === 5 ? '6 4' : undefined}
              className={isPlaying && activeStage === 5 ? 'animate-dash-flow' : undefined}
            />
          );
        });
      })}

      {/* Matrix Grid Cells (Active Tokens × D1..D5) with Numeric Contribution Readouts */}
      {activeTokens.length === 0 ? (
        <g>
          <text
            x={matX + matW / 2}
            y={matY + matH / 2 - 8}
            textAnchor="middle"
            fill="#FB7185"
            fontSize="11"
            fontWeight="600"
            fontFamily="IBM Plex Mono, monospace"
          >
            Zero Vector (‖q‖₂ = 0)
          </text>
          <text
            x={matX + matW / 2}
            y={matY + matH / 2 + 12}
            textAnchor="middle"
            fill="#64748B"
            fontSize="9.5"
            fontFamily="IBM Plex Mono, monospace"
          >
            유효 어휘 매칭 없음 → 90° 직교
          </text>
        </g>
      ) : (
        activeTokens.map((tok) => {
          const yRow = activePos.get(tok.id) ?? 96 + yOffset;
          return (
            <g key={`row-${tok.id}`} opacity={activeStage >= 4 ? 1 : 0.28}>
              <line
                x1={matX + 10}
                y1={yRow}
                x2={matX + matW - 10}
                y2={yRow}
                stroke="#1E293B"
                strokeWidth="0.8"
              />
              {tok.docContributions.map((contrib, dIdx) => {
                const cx = matColStartX + dIdx * colSpacing;
                const activeCell = contrib > 1e-6;
                const radius = activeCell ? 4.0 + (contrib / maxContrib) * 5.2 : 2.5;
                const isCellHov =
                  hoveredMatrixCell?.tokenId === tok.id && hoveredMatrixCell?.docIdx === dIdx;
                const cellDim =
                  anyHover &&
                  !isCellHov &&
                  hoveredTokenId !== tok.id &&
                  hoveredDocIdx !== dIdx;
                const formattedContrib = contrib >= 10 ? contrib.toFixed(2) : contrib.toFixed(3);

                return (
                  <g
                    key={`cell-${tok.id}-${dIdx}`}
                    onMouseEnter={() => setHoveredMatrixCell({ tokenId: tok.id, docIdx: dIdx })}
                    onMouseLeave={() => setHoveredMatrixCell(null)}
                    style={{ cursor: 'default' }}
                  >
                    <circle
                      cx={cx}
                      cy={yRow}
                      r={13}
                      fill="transparent"
                    />
                    <circle
                      cx={cx}
                      cy={yRow}
                      r={radius}
                      fill={activeCell ? (isCellHov ? '#38BDF8' : '#34D399') : '#1E293B'}
                      fillOpacity={cellDim ? 0.18 : activeCell ? 0.92 : 0.7}
                      stroke={isCellHov ? '#E0F2FE' : activeCell ? '#6EE7B7' : '#334155'}
                      strokeWidth={isCellHov ? 1.8 : 0.9}
                    />
                    {activeCell && (
                      <text
                        x={cx}
                        y={yRow + 19}
                        textAnchor="middle"
                        fill={isCellHov ? '#E0F2FE' : '#6EE7B7'}
                        fillOpacity={cellDim ? 0.2 : 0.95}
                        fontSize="8.2"
                        fontWeight={isCellHov ? '700' : '600'}
                        fontFamily="IBM Plex Mono, monospace"
                      >
                        {formattedContrib}
                      </text>
                    )}
                  </g>
                );
              })}
            </g>
          );
        })
      )}

      {/* Column 1 Nodes: Query Tokens (Clickable ON/OFF tiles) */}
      {tokens.map((tok) => {
        const y = tokenPos.get(tok.id) ?? 80;
        const isActive = tok.status === 'active' && !tok.disabledByUser;
        const isBlocked = tok.status !== 'active';
        const hl = isTokenHighlighted(tok.id);

        return (
          <g
            key={`n1-${tok.id}`}
            onMouseEnter={() => setHoveredTokenId(tok.id)}
            onMouseLeave={() => setHoveredTokenId(null)}
            onClick={() => {
              if (!isBlocked) onToggleToken(tok.id);
            }}
            style={{ cursor: isBlocked ? 'default' : 'pointer' }}
            opacity={hl ? 1 : 0.35}
          >
            <rect
              x="12"
              y={y - 20}
              width="130"
              height="40"
              rx="8"
              fill={
                isActive
                  ? '#0F253D'
                  : tok.status === 'negation_stopword'
                  ? '#3B0F1E'
                  : '#111827'
              }
              stroke={
                isActive
                  ? '#38BDF8'
                  : tok.status === 'negation_stopword'
                  ? '#FB7185'
                  : '#334155'
              }
              strokeWidth={isActive ? 1.4 : 1}
              strokeDasharray={tok.disabledByUser || isBlocked ? '3 2' : undefined}
            />
            {/* Mini feature toggle square indicator */}
            <rect
              x="21"
              y={y - 9}
              width="15"
              height="18"
              rx="3"
              fill={isActive ? '#38BDF8' : isBlocked ? '#FB7185' : '#1E293B'}
              fillOpacity={isActive ? 0.9 : isBlocked ? 0.35 : 0.8}
            />
            <text
              x="44"
              y={y - 2}
              fill={isActive ? '#F8FAFC' : '#94A3B8'}
              fontSize="11"
              fontWeight="600"
              fontFamily="IBM Plex Mono, monospace"
            >
              {tok.raw.length > 9 ? `${tok.raw.slice(0, 8)}…` : tok.raw}
            </text>
            <text
              x="44"
              y={y + 12}
              fill={
                tok.status === 'negation_stopword'
                  ? '#FDA4AF'
                  : isActive
                  ? '#7DD3FC'
                  : '#64748B'
              }
              fontSize="8.5"
              fontFamily="IBM Plex Mono, monospace"
            >
              {tok.disabledByUser
                ? 'OFF (클릭 복구)'
                : isActive
                ? tok.strippedSuffix
                  ? `어근 (-${tok.strippedSuffix}) df=${tok.df}`
                  : `tf=${tok.tf} · df=${tok.df}`
                : tok.status === 'negation_stopword'
                ? '부정어 탈락!'
                : tok.status === 'oov'
                ? 'OOV 미포함'
                : '불용어/단글자'}
            </text>
          </g>
        );
      })}

      {/* Column 2 Nodes: 2. TF-IDF (q) — Raw Pre-Normalization Weights */}
      {activeTokens.map((tok) => {
        const y = activePos.get(tok.id) ?? 92;
        const hl = isTokenHighlighted(tok.id);
        const rawVal = weightMode === 'bm25' ? tok.idf : tok.rawWeight;
        const barW = Math.max(6, Math.min(112, (rawVal / maxRawWeight) * 112));
        return (
          <g
            key={`n2-${tok.id}`}
            onMouseEnter={() => setHoveredTokenId(tok.id)}
            onMouseLeave={() => setHoveredTokenId(null)}
            opacity={activeStage >= 2 ? (hl ? 1 : 0.3) : 0.25}
          >
            <rect
              x="196"
              y={y - 20}
              width="132"
              height="40"
              rx="8"
              fill="#111827"
              stroke="#38BDF8"
              strokeOpacity="0.55"
              strokeWidth="1.2"
            />
            <text
              x="206"
              y={y - 4}
              fill="#E0F2FE"
              fontSize="10"
              fontWeight="600"
              fontFamily="IBM Plex Mono, monospace"
            >
              {tok.raw.length > 8 ? `${tok.raw.slice(0, 7)}…` : tok.raw}
            </text>
            <text
              x="318"
              y={y - 4}
              textAnchor="end"
              fill="#7DD3FC"
              fontSize="10"
              fontWeight="600"
              fontFamily="IBM Plex Mono, monospace"
            >
              {weightMode === 'bm25' ? `idf ${tok.idf.toFixed(2)}` : `q ${tok.rawWeight.toFixed(2)}`}
            </text>
            {/* Internal raw weight bar */}
            <rect x="206" y={y + 6} width="112" height="5" rx="2.5" fill="#1E293B" />
            <rect x="206" y={y + 6} width={barW} height="5" rx="2.5" fill="#38BDF8" />
          </g>
        );
      })}

      {/* Column 3 Nodes: 3. L2 NORM (q̂) — Unit Vector Coordinates */}
      {activeTokens.map((tok) => {
        const y = activePos.get(tok.id) ?? 92;
        const hl = isTokenHighlighted(tok.id);
        const normVal = tok.l2Weight;
        const barW = Math.max(6, Math.min(112, (normVal / maxL2Weight) * 112));
        return (
          <g
            key={`n3-${tok.id}`}
            onMouseEnter={() => setHoveredTokenId(tok.id)}
            onMouseLeave={() => setHoveredTokenId(null)}
            opacity={activeStage >= 3 ? (hl ? 1 : 0.3) : 0.25}
          >
            <rect
              x="388"
              y={y - 20}
              width="132"
              height="40"
              rx="8"
              fill={isL2Active ? '#0C2131' : '#111827'}
              stroke={isL2Active ? '#22D3EE' : '#475569'}
              strokeOpacity={isL2Active ? '0.68' : '0.5'}
              strokeWidth="1.2"
              strokeDasharray={isL2Active ? undefined : '3 2'}
            />
            <text
              x="398"
              y={y - 4}
              fill={isL2Active ? '#CFFAFE' : '#94A3B8'}
              fontSize="10"
              fontWeight="600"
              fontFamily="IBM Plex Mono, monospace"
            >
              {tok.raw.length > 8 ? `${tok.raw.slice(0, 7)}…` : tok.raw}
            </text>
            <text
              x="510"
              y={y - 4}
              textAnchor="end"
              fill={isL2Active ? '#67E8F9' : '#94A3B8'}
              fontSize="10"
              fontWeight="600"
              fontFamily="IBM Plex Mono, monospace"
            >
              {weightMode === 'bm25' ? `w ${normVal.toFixed(2)}` : `q̂ ${normVal.toFixed(2)}`}
            </text>
            {/* Internal normalized weight bar */}
            <rect x="398" y={y + 6} width="112" height="5" rx="2.5" fill="#1E293B" />
            <rect
              x="398"
              y={y + 6}
              width={barW}
              height="5"
              rx="2.5"
              fill={isL2Active ? '#22D3EE' : '#64748B'}
            />
          </g>
        );
      })}

      {/* Column 5 Nodes: Pure Output-Only Document Nodes D1..D5 (Hover to trace, Pin lives in top corpus & right ranking) */}
      {state.docs.map((doc, idx) => {
        const y = docY(idx);
        const hl = isDocHighlighted(idx);
        const hasScore = doc.score > 1e-6;
        const isTop1 = hasScore && doc.rank === 1;
        const barW = hasScore ? Math.max(8, (doc.score / maxDocScore) * 132) : 0;

        return (
          <g
            key={`n5-${doc.docId}`}
            onMouseEnter={() => setHoveredDocIdx(idx)}
            onMouseLeave={() => setHoveredDocIdx(null)}
            style={{ cursor: 'default' }}
            opacity={activeStage >= 5 ? (hl ? 1 : 0.28) : 0.25}
          >
            <rect
              x="814"
              y={y - 25}
              width="154"
              height="50"
              rx="9"
              fill={isTop1 ? '#063B2D' : '#111827'}
              stroke={isTop1 ? '#34D399' : hasScore ? '#0EA5E9' : '#334155'}
              strokeWidth={isTop1 ? 1.8 : 1.1}
            />
            <text
              x="825"
              y={y - 7}
              fill={isTop1 ? '#ECFDF5' : hasScore ? '#E2E8F0' : '#64748B'}
              fontSize="11.5"
              fontWeight="700"
              fontFamily="IBM Plex Mono, monospace"
            >
              {doc.label} {hasScore ? `#${doc.rank}` : '· 90°'}
            </text>
            <text
              x="957"
              y={y - 7}
              textAnchor="end"
              fill={isTop1 ? '#6EE7B7' : hasScore ? '#7DD3FC' : '#64748B'}
              fontSize="11.5"
              fontWeight="700"
              fontFamily="IBM Plex Mono, monospace"
            >
              {doc.score.toFixed(4)}
            </text>
            <rect x="825" y={y + 6} width="132" height="6" rx="3" fill="#1E293B" />
            {barW > 0 && (
              <rect
                x="825"
                y={y + 6}
                width={barW}
                height="6"
                rx="3"
                fill={isTop1 ? '#34D399' : '#38BDF8'}
              />
            )}
          </g>
        );
      })}
    </svg>
  );
};

/* ============================================================================
   CLASSIFICATION MODE SVG: TensorFlow Playground style Signed Weighted Graph
   ============================================================================ */
const ClassifierFlowSvg: React.FC<{
  activeCase: ClassifierCasePreset;
  disabledFeatures: Set<string>;
  weightGain: number;
  evalResult: {
    logits: Record<ClassKey, number>;
    probs: Record<ClassKey, number>;
    predicted: ClassKey;
    deltaRivalMinusTrue: number;
  };
  activeStage: number;
  isPlaying: boolean;
  hoveredFeatureId: string | null;
  setHoveredFeatureId: (id: string | null) => void;
  hoveredClassKey: ClassKey | null;
  setHoveredClassKey: (k: ClassKey | null) => void;
  onToggleFeature: (id: string) => void;
}> = ({
  activeCase,
  disabledFeatures,
  weightGain,
  evalResult,
  activeStage,
  isPlaying,
  hoveredFeatureId,
  setHoveredFeatureId,
  hoveredClassKey,
  setHoveredClassKey,
  onToggleFeature,
}) => {
  const feats = activeCase.features;
  const featStartY = feats.length <= 2 ? 175 : feats.length <= 4 ? 105 : 84;
  const featStep = feats.length <= 2 ? 120 : feats.length <= 4 ? 95 : 80;
  const featY = (i: number) => featStartY + i * featStep;

  const classStartY = 98;
  const classStep = 98;
  const classY = (i: number) => classStartY + i * classStep;

  const anyHover = hoveredFeatureId !== null || hoveredClassKey !== null;

  return (
    <svg
      viewBox="0 0 820 495"
      className="w-full min-w-[700px] h-auto select-none"
      role="img"
      aria-label="토큰 및 절편 피처 노드가 파랑(+)과 주황(-) 가중치 베지어 선을 통해 4개 카테고리 분류 확률로 연결되는 그래프"
    >
      {/* Column Headers */}
      <text x="20" y="24" fill={activeStage >= 1 ? '#7DD3FC' : '#475569'} fontSize="10.5" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
        1. FEATURES (토큰 · 절편)
      </text>
      <text x="20" y="38" fill="#64748B" fontSize="9" fontFamily="IBM Plex Mono, monospace">
        타일을 클릭해 ON/OFF 토글
      </text>

      <text x="315" y="24" fill={activeStage >= 2 ? '#CBD5E1' : '#475569'} fontSize="10.5" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
        2. SIGNED WEIGHTS (w · x)
      </text>
      <text x="315" y="38" fill="#64748B" fontSize="9" fontFamily="IBM Plex Mono, monospace">
        굵기 = |기여도| · 파랑(+) / 주황(−)
      </text>

      <text x="606" y="24" fill={activeStage >= 3 ? '#6EE7B7' : '#475569'} fontSize="10.5" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
        3. 4-CLASS LOGITS &amp; SOFTMAX
      </text>
      <text x="606" y="38" fill="#64748B" fontSize="9" fontFamily="IBM Plex Mono, monospace">
        z_c = b_c + Σ w_c,t · x_t
      </text>

      {/* Weighted Bezier Edges: Feature -> 4 Classes */}
      {feats.map((feat, fIdx) => {
        const y1 = featY(fIdx);
        const isDisabled = disabledFeatures.has(feat.id);
        const mult = feat.isBias ? 1.0 : weightGain;

        return CLASS_META.map((cls, cIdx) => {
          const y2 = classY(cIdx);
          const rawVal = feat.weights[cls.key] * mult;
          const absVal = Math.abs(rawVal);
          const isPositive = rawVal >= 0;
          const hl =
            !anyHover ||
            hoveredFeatureId === feat.id ||
            hoveredClassKey === cls.key;

          const strokeWidth = isDisabled ? 1 : Math.max(1.2, Math.min(8.5, absVal * 26));
          const strokeColor = isDisabled ? '#334155' : isPositive ? '#38BDF8' : '#F59E0B';
          const opacity = isDisabled
            ? 0.16
            : activeStage >= 2
            ? hl
              ? Math.min(0.92, 0.35 + absVal * 2.2)
              : 0.08
            : 0.12;

          return (
            <path
              key={`edge-${feat.id}-${cls.key}`}
              d={cubicPath(214, y1, 594, y2)}
              fill="none"
              stroke={strokeColor}
              strokeWidth={strokeWidth}
              strokeOpacity={opacity}
              strokeDasharray={
                isDisabled
                  ? '4 4'
                  : isPlaying && activeStage >= 2
                  ? '7 5'
                  : !isPositive
                  ? '5 3'
                  : undefined
              }
              className={!isDisabled && isPlaying && activeStage >= 2 ? 'animate-dash-flow' : undefined}
            />
          );
        });
      })}

      {/* Editorial TF Playground Style Callout in middle lower whitespace */}
      <text x="404" y="458" textAnchor="middle" fill="#64748B" fontSize="10" fontStyle="italic" fontFamily="Plus Jakarta Sans, sans-serif">
        실선 파랑(+) = 해당 클래스 지지 · 점선 주황(−) = 해당 클래스 억제
      </text>
      <text x="404" y="474" textAnchor="middle" fill="#475569" fontSize="9.5" fontFamily="IBM Plex Mono, monospace">
        Test ID 3·25에서 좌측 &apos;Intercept (b)&apos; 노드를 클릭해 끄면 절편 편향 제거 효과를 확인할 수 있습니다
      </text>

      {/* Column 1: Clickable Feature Nodes (TF Playground square swatch + label) */}
      {feats.map((feat, fIdx) => {
        const y = featY(fIdx);
        const isDisabled = disabledFeatures.has(feat.id);
        const hl = !anyHover || hoveredFeatureId === feat.id;
        const rivalDiff =
          (feat.weights[activeCase.rivalClass] - feat.weights[activeCase.trueClass]) *
          (feat.isBias ? 1.0 : weightGain);

        return (
          <g
            key={`feat-${feat.id}`}
            onMouseEnter={() => setHoveredFeatureId(feat.id)}
            onMouseLeave={() => setHoveredFeatureId(null)}
            onClick={() => onToggleFeature(feat.id)}
            style={{ cursor: 'pointer' }}
            opacity={hl ? 1 : 0.35}
          >
            <rect
              x="18"
              y={y - 26}
              width="196"
              height="52"
              rx="10"
              fill={isDisabled ? '#0D1320' : feat.isBias ? '#271A0C' : '#111C2F'}
              stroke={
                isDisabled
                  ? '#334155'
                  : feat.isBias
                  ? '#F59E0B'
                  : rivalDiff > 0
                  ? '#FB7185'
                  : '#38BDF8'
              }
              strokeWidth={isDisabled ? 1 : 1.5}
              strokeDasharray={isDisabled ? '4 3' : undefined}
            />

            {/* TF Playground Iconic Square Swatch Tile */}
            <rect
              x="28"
              y={y - 16}
              width="32"
              height="32"
              rx="6"
              fill={isDisabled ? '#1E293B' : rivalDiff > 0 ? '#9A3412' : '#0369A1'}
              stroke={isDisabled ? '#475569' : rivalDiff > 0 ? '#F59E0B' : '#38BDF8'}
              strokeWidth="1.2"
            />
            <text
              x="44"
              y={y + 4}
              textAnchor="middle"
              fill={isDisabled ? '#64748B' : '#F8FAFC'}
              fontSize="10"
              fontWeight="700"
              fontFamily="IBM Plex Mono, monospace"
            >
              {isDisabled ? 'OFF' : feat.isBias ? 'b' : 'ON'}
            </text>

            {/* Label & Net Margin Contribution */}
            <text
              x="70"
              y={y - 4}
              fill={isDisabled ? '#64748B' : '#F8FAFC'}
              fontSize="11.5"
              fontWeight="600"
              fontFamily="IBM Plex Mono, monospace"
            >
              {feat.label}
            </text>
            <text
              x="70"
              y={y + 13}
              fill={
                isDisabled
                  ? '#475569'
                  : rivalDiff > 0
                  ? '#FBBF24'
                  : '#7DD3FC'
              }
              fontSize="9.5"
              fontFamily="IBM Plex Mono, monospace"
            >
              {isDisabled
                ? '비활성화됨 (클릭 복구)'
                : `Δ(경쟁−정답) ${rivalDiff >= 0 ? '+' : ''}${rivalDiff.toFixed(3)}`}
            </text>

            {/* Right connector port dot */}
            <circle
              cx="214"
              cy={y}
              r="3.5"
              fill={isDisabled ? '#334155' : '#E2E8F0'}
            />
          </g>
        );
      })}

      {/* Column 3: 4 Category Output Nodes */}
      {CLASS_META.map((cls, cIdx) => {
        const y = classY(cIdx);
        const prob = evalResult.probs[cls.key];
        const logit = evalResult.logits[cls.key];
        const isPred = evalResult.predicted === cls.key;
        const isTrue = activeCase.trueClass === cls.key;
        const hl = !anyHover || hoveredClassKey === cls.key;

        const borderCol = isPred
          ? isTrue
            ? '#34D399'
            : '#FB7185'
          : isTrue
          ? '#38BDF8'
          : '#334155';

        return (
          <g
            key={`cls-${cls.key}`}
            onMouseEnter={() => setHoveredClassKey(cls.key)}
            onMouseLeave={() => setHoveredClassKey(null)}
            style={{ cursor: 'pointer' }}
            opacity={activeStage >= 3 ? (hl ? 1 : 0.3) : 0.3}
          >
            {/* Left input port */}
            <circle cx="594" cy={y} r="3.5" fill={borderCol} />

            <rect
              x="598"
              y={y - 30}
              width="206"
              height="60"
              rx="10"
              fill={isPred ? (isTrue ? '#063B2D' : '#3B0F1E') : '#111827'}
              stroke={borderCol}
              strokeWidth={isPred || isTrue ? 1.8 : 1}
            />

            <text
              x="610"
              y={y - 10}
              fill="#F8FAFC"
              fontSize="11.5"
              fontWeight="700"
              fontFamily="IBM Plex Mono, monospace"
            >
              {cls.fullName}
            </text>

            <text
              x="794"
              y={y - 10}
              textAnchor="end"
              fill={isPred ? (isTrue ? '#6EE7B7' : '#FDA4AF') : '#94A3B8'}
              fontSize="11.5"
              fontWeight="700"
              fontFamily="IBM Plex Mono, monospace"
            >
              {(prob * 100).toFixed(1)}%
            </text>

            {/* Probability fill bar */}
            <rect x="610" y={y + 1} width="184" height="6" rx="3" fill="#1E293B" />
            <rect
              x="610"
              y={y + 1}
              width={Math.max(4, prob * 184)}
              height="6"
              rx="3"
              fill={isPred ? (isTrue ? '#34D399' : '#FB7185') : '#38BDF8'}
            />

            {/* Bottom inline metadata: logit + explicit status text */}
            <text x="610" y={y + 21} fill="#94A3B8" fontSize="9" fontFamily="IBM Plex Mono, monospace">
              z={logit >= 0 ? '+' : ''}{logit.toFixed(3)}
            </text>
            <text
              x="794"
              y={y + 21}
              textAnchor="end"
              fill={isPred ? (isTrue ? '#6EE7B7' : '#FDA4AF') : isTrue ? '#7DD3FC' : '#64748B'}
              fontSize="9"
              fontWeight="600"
              fontFamily="IBM Plex Mono, monospace"
            >
              {isPred && isTrue
                ? '✓ 예측 = 정답'
                : isPred
                ? '✗ 오분류 예측'
                : isTrue
                ? '★ 실제 정답'
                : '비선택'}
            </text>
          </g>
        );
      })}
    </svg>
  );
};

/* ============================================================================
   LIVE FORMULA INSPECTOR TEXTS
   ============================================================================ */
const SearchInspectorText: React.FC<{
  state: SearchGraphState;
  weightMode: SearchWeightMode;
  useL2Norm: boolean;
  hoveredTokenId: string | null;
  hoveredDocIdx: number | null;
  pinnedDocIdx: number | null;
  hoveredMatrixCell: { tokenId: string; docIdx: number } | null;
}> = ({
  state,
  weightMode,
  useL2Norm,
  hoveredTokenId,
  hoveredDocIdx,
  pinnedDocIdx,
  hoveredMatrixCell,
}) => {
  if (hoveredMatrixCell) {
    const tok = state.tokens.find((t) => t.id === hoveredMatrixCell.tokenId);
    const doc = state.docs[hoveredMatrixCell.docIdx];
    const contrib = tok?.docContributions[hoveredMatrixCell.docIdx] ?? 0;
    return (
      <span>
        <strong className="text-sky-300">[{tok?.raw} × {doc?.label}]</strong>{' '}
        {weightMode === 'bm25' ? 'BM25 단어 기여도' : '내적 기여도 (d̂_t · q̂_t)'} ={' '}
        <span className="text-emerald-300 font-semibold">{contrib.toFixed(4)}</span>
        {' · '}문서 총점 {doc?.score.toFixed(4)} 중{' '}
        {doc && doc.score > 0 ? `${((contrib / doc.score) * 100).toFixed(1)}%` : '0%'} 차지
      </span>
    );
  }
  if (hoveredTokenId) {
    const tok = state.tokens.find((t) => t.id === hoveredTokenId);
    if (tok) {
      if (tok.status !== 'active') {
        return (
          <span>
            <strong className="text-rose-300">[{tok.raw}]</strong> {tok.reason} — 벡터 공간 차원에 반영되지 않고 0으로 차단됩니다.
          </span>
        );
      }
      return (
        <span>
          <strong className="text-sky-300">
            [{tok.strippedSuffix && tok.surface ? `${tok.surface} → ${tok.raw}` : tok.raw}]
          </strong>{' '}
          tf={tok.tf}, df={tok.df}/5 → q_t={tok.rawWeight.toFixed(4)}
          {weightMode !== 'bm25' && useL2Norm && state.queryNorm > 0
            ? ` ÷ ‖q‖₂(${state.queryNorm.toFixed(4)}) → q̂_t=${tok.l2Weight.toFixed(4)}`
            : ` (idf=${tok.idf.toFixed(4)})`}
          {' · '}클릭하여 이 단어만 임시 비활성화할 수 있습니다.
        </span>
      );
    }
  }
  const activeDocIdx = hoveredDocIdx ?? pinnedDocIdx;
  if (activeDocIdx !== null) {
    const doc = state.docs[activeDocIdx];
    const isPinnedView = hoveredDocIdx === null && pinnedDocIdx !== null;
    return (
      <span>
        <strong className="text-emerald-300">
          [{isPinnedView ? '고정 · ' : ''}{doc.label} · 순위 #{doc.rank}]
        </strong>{' '}
        최종 스코어 {doc.score.toFixed(4)} (θ = {doc.angleDeg.toFixed(1)}° · ‖d̂‖₂ ={' '}
        {doc.normalizedNorm.toFixed(4)}) — &quot;{doc.rawText}&quot;
      </span>
    );
  }
  return (
    <span>
      수식:{' '}
      {weightMode === 'bm25'
        ? 'BM25(d,q) = Σ idf(t)·[tf(k₁+1)] / [tf + k₁(1−b+b·|d|/avgdl)]'
        : useL2Norm
        ? 'cos(d, q) = d̂ · q̂ = Σ (d_t / ‖d‖₂) · (q_t / ‖q‖₂)'
        : 'Raw Dot(d, q) = Σ (tf·idf)_d · (tf·idf)_q (L2 미적용 시 문서 길이 편향 노출)'}
      <span className="text-slate-500"> · 팁: 상단 코퍼스(D1~D5)나 우측 랭킹을 클릭하면 전체 L2 단위 벡터(d̂_t) 분해 패널이 열립니다.</span>
    </span>
  );
};

const ClassifierInspectorText: React.FC<{
  activeCase: ClassifierCasePreset;
  disabledFeatures: Set<string>;
  weightGain: number;
  evalResult: {
    logits: Record<ClassKey, number>;
    predicted: ClassKey;
    deltaRivalMinusTrue: number;
  };
  hoveredFeatureId: string | null;
  hoveredClassKey: ClassKey | null;
}> = ({ activeCase, disabledFeatures, weightGain, evalResult, hoveredFeatureId, hoveredClassKey }) => {
  if (hoveredFeatureId) {
    const feat = activeCase.features.find((f) => f.id === hoveredFeatureId);
    if (feat) {
      const off = disabledFeatures.has(feat.id);
      return (
        <span>
          <strong className={feat.isBias ? 'text-amber-300' : 'text-sky-300'}>[{feat.label}]</strong>{' '}
          {off ? '(현재 OFF — 클릭해 복구) ' : ''}
          {feat.note} · 배율 {feat.isBias ? '1.0× (고정)' : `${weightGain.toFixed(1)}×`}
        </span>
      );
    }
  }
  if (hoveredClassKey) {
    const meta = CLASS_META.find((c) => c.key === hoveredClassKey);
    const z = evalResult.logits[hoveredClassKey];
    return (
      <span>
        <strong className="text-emerald-300">[{meta?.fullName}]</strong> 합산 로짓 z = {z >= 0 ? '+' : ''}
        {z.toFixed(4)} · 파랑(+) 연결선은 지지, 주황(−) 연결선은 억제 신호입니다.
      </span>
    );
  }
  return (
    <span>
      선형 결정 마진 Δ = logit({activeCase.rivalClass}) − logit({activeCase.trueClass}) ={' '}
      <strong className={evalResult.deltaRivalMinusTrue > 0 ? 'text-rose-300' : 'text-emerald-300'}>
        {evalResult.deltaRivalMinusTrue >= 0 ? '+' : ''}
        {evalResult.deltaRivalMinusTrue.toFixed(4)}
      </strong>{' '}
      (Δ &lt; 0 이면 정답 분류, Δ &gt; 0 이면 오분류)
    </span>
  );
};

/* ============================================================================
   RIGHT ZONE 3: SEARCH OUTPUT PANEL (Live Unit Circle + Ranking List)
   ============================================================================ */
const SearchOutputPanel: React.FC<{
  state: SearchGraphState;
  weightMode: SearchWeightMode;
  useL2Norm: boolean;
  hoveredDocIdx: number | null;
  setHoveredDocIdx: (idx: number | null) => void;
  pinnedDocIdx: number | null;
  onTogglePinDoc: (idx: number) => void;
}> = ({
  state,
  weightMode,
  useL2Norm,
  hoveredDocIdx,
  setHoveredDocIdx,
  pinnedDocIdx,
  onTogglePinDoc,
}) => {
  const ox = 38;
  const oy = 186;
  const r = 142;

  const ranked = [...state.docs].sort((a, b) => a.rank - b.rank);
  const effectiveDocIdx = hoveredDocIdx ?? pinnedDocIdx;

  return (
    <>
      <div>
        <div className="text-xs font-mono text-emerald-400 mb-1">OUTPUT · COSINE SPACE</div>
        <h3 className="text-base font-semibold text-slate-100">실시간 단위 원 각도 &amp; 순위</h3>
        <p className="mt-1 text-xs text-slate-400">
          {state.isZeroQuery
            ? '유효 어휘가 없어 영벡터(0)가 되었으며 모든 문서가 90° 직교합니다.'
            : weightMode === 'bm25'
            ? 'BM25 포화 점수를 정규화 각도로 투영해 상대 순위를 보여줍니다.'
            : useL2Norm
            ? 'q̂(0°) 기준 각 문서의 역코사인 각도 θ = arccos(d̂·q̂)입니다.'
            : 'L2 정규화가 꺼져 원시 내적 크기 기준 상대 각도로 표시됩니다.'}
        </p>
      </div>

      {/* Live L2 Unit Circle SVG */}
      <div className="rounded-xl border border-slate-800/90 bg-[#0B1120] p-3">
        <svg viewBox="0 0 230 210" className="w-full h-auto" role="img" aria-label="실시간 문서 벡터 코사인 각도 차트">
          {/* Axes */}
          <line x1={ox} y1="22" x2={ox} y2={oy} stroke="#334155" strokeWidth="1" />
          <line x1={ox} y1={oy} x2="210" y2={oy} stroke="#334155" strokeWidth="1" />

          {/* Quarter circle arc */}
          <path
            d={`M ${ox} ${oy - r} A ${r} ${r} 0 0 1 ${ox + r} ${oy}`}
            fill="none"
            stroke="#1E293B"
            strokeWidth="1.5"
            strokeDasharray="4 4"
          />
          <text x={ox + 4} y="32" fill="#64748B" fontSize="9" fontFamily="IBM Plex Mono, monospace">
            90° (직교)
          </text>

          {/* Query axis q̂ at 0° */}
          <line x1={ox} y1={oy} x2={ox + r} y2={oy} stroke="#38BDF8" strokeWidth="2.4" />
          <circle cx={ox + r} cy={oy} r="4" fill="#38BDF8" />
          <text x={ox + r - 10} y={oy + 15} fill="#7DD3FC" fontSize="10" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
            q̂ (0°)
          </text>

          {/* Document vectors */}
          {state.docs.map((doc, idx) => {
            const rad = (doc.angleDeg * Math.PI) / 180;
            const x2 = ox + r * Math.cos(rad);
            const y2 = oy - r * Math.sin(rad);
            const hasScore = doc.score > 1e-6;
            const isPinned = pinnedDocIdx === idx;
            const isFocused = effectiveDocIdx === idx;
            const isTop = hasScore && doc.rank === 1;
            const color = isPinned
              ? hasScore
                ? '#6EE7B7'
                : '#F59E0B'
              : isTop
              ? '#34D399'
              : hasScore
              ? '#38BDF8'
              : '#475569';
            return (
              <g
                key={doc.docId}
                onMouseEnter={() => setHoveredDocIdx(idx)}
                onMouseLeave={() => setHoveredDocIdx(null)}
                onClick={() => onTogglePinDoc(idx)}
                style={{ cursor: 'pointer' }}
                opacity={effectiveDocIdx === null || isFocused ? 1 : 0.28}
              >
                <line
                  x1={ox}
                  y1={oy}
                  x2={x2}
                  y2={y2}
                  stroke={color}
                  strokeWidth={isFocused || isTop ? 2.5 : 1.4}
                  strokeDasharray={!hasScore ? '3 3' : undefined}
                />
                <circle cx={x2} cy={y2} r={isFocused || isTop ? 4.8 : 3.2} fill={color} />
                {(hasScore || isPinned) && (
                  <text
                    x={Math.min(196, x2 + 6)}
                    y={doc.angleDeg > 85 ? y2 + 12 : Math.max(26, y2 - 4)}
                    fill={color}
                    fontSize="9.5"
                    fontWeight="600"
                    fontFamily="IBM Plex Mono, monospace"
                  >
                    {doc.label} ({doc.angleDeg.toFixed(0)}°)
                  </text>
                )}
              </g>
            );
          })}
        </svg>
      </div>

      {/* Top-5 Ranking List (Click to Pin/Unpin) */}
      <div className="space-y-2">
        <div className="flex items-center justify-between text-xs font-mono text-slate-400">
          <span>최종 랭킹 (결정론적 정렬)</span>
          <span className="text-[10px] text-slate-500">클릭 고정</span>
        </div>
        {ranked.map((doc) => {
          const origIdx = doc.docId - 1;
          const hasScore = doc.score > 1e-6;
          const isPinned = pinnedDocIdx === origIdx;
          const isHov = hoveredDocIdx === origIdx;
          const isTop = hasScore && doc.rank === 1;
          return (
            <button
              key={doc.docId}
              type="button"
              aria-pressed={isPinned}
              onMouseEnter={() => setHoveredDocIdx(origIdx)}
              onMouseLeave={() => setHoveredDocIdx(null)}
              onClick={() => onTogglePinDoc(origIdx)}
              className={`w-full flex items-center justify-between rounded-lg border px-3 py-2 text-xs font-mono tabular-nums transition-colors cursor-pointer ${
                isPinned
                  ? hasScore
                    ? 'border-emerald-400 bg-emerald-500/20 ring-1 ring-emerald-400/35'
                    : 'border-amber-400/75 border-dashed bg-slate-900/95 ring-1 ring-amber-400/25'
                  : isHov
                  ? 'border-sky-400/60 bg-sky-500/12'
                  : isTop
                  ? 'border-emerald-500/40 bg-emerald-500/10'
                  : 'border-slate-800 bg-[#0B1120] hover:border-slate-700'
              }`}
            >
              <div className="flex items-center gap-2">
                <span
                  className={
                    isPinned
                      ? hasScore
                        ? 'text-emerald-300 font-bold'
                        : 'text-amber-300 font-bold'
                      : isTop
                      ? 'text-emerald-300 font-bold'
                      : 'text-slate-400'
                  }
                >
                  #{doc.rank}
                </span>
                <span className="text-slate-200 font-semibold inline-flex items-center gap-1">
                  {isPinned && (
                    <Pin
                      className={`w-3 h-3 fill-current ${
                        hasScore ? 'text-emerald-300' : 'text-amber-400'
                      }`}
                    />
                  )}
                  <span>{doc.label}</span>
                </span>
              </div>
              <div className="flex items-center gap-3">
                <span className="text-slate-500">{doc.angleDeg.toFixed(1)}°</span>
                <span className={hasScore ? 'text-emerald-300 font-semibold' : 'text-slate-500'}>
                  {doc.score.toFixed(4)}
                </span>
              </div>
            </button>
          );
        })}
      </div>
    </>
  );
};

/* ============================================================================
   RIGHT ZONE 3: CLASSIFIER OUTPUT PANEL (2D Decision Boundary Map + Softmax)
   ============================================================================ */
const ClassifierOutputPanel: React.FC<{
  activeCase: ClassifierCasePreset;
  current: {
    logits: Record<ClassKey, number>;
    probs: Record<ClassKey, number>;
    predicted: ClassKey;
    deltaRivalMinusTrue: number;
  };
  baseline: {
    logits: Record<ClassKey, number>;
    probs: Record<ClassKey, number>;
    predicted: ClassKey;
    deltaRivalMinusTrue: number;
  };
  hoveredClassKey: ClassKey | null;
  setHoveredClassKey: (k: ClassKey | null) => void;
}> = ({ activeCase, current, baseline, hoveredClassKey, setHoveredClassKey }) => {
  const isCorrectNow = current.predicted === activeCase.trueClass;

  // 2D Decision Boundary Coordinate mapping:
  // X = logit(trueClass) in [-0.6, 1.6], Y = logit(rivalClass) in [-0.6, 1.6]
  // Diagonal y = x is the exact decision boundary between True Class (lower-right) and Rival Class (upper-left)!
  const minV = -0.5;
  const maxV = 1.1;
  const pad = 28;
  const size = 184;
  const mapX = (v: number) =>
    pad + ((Math.max(minV, Math.min(maxV, v)) - minV) / (maxV - minV)) * size;
  const mapY = (v: number) =>
    pad + size - ((Math.max(minV, Math.min(maxV, v)) - minV) / (maxV - minV)) * size;

  const baseX = mapX(baseline.logits[activeCase.trueClass]);
  const baseY = mapY(baseline.logits[activeCase.rivalClass]);
  const curX = mapX(current.logits[activeCase.trueClass]);
  const curY = mapY(current.logits[activeCase.rivalClass]);
  const moved = Math.hypot(curX - baseX, curY - baseY) > 2;

  return (
    <>
      <div>
        <div className="text-xs font-mono text-sky-400 mb-1">OUTPUT · DECISION BOUNDARY</div>
        <h3 className="text-base font-semibold text-slate-100">실시간 분류 결과 &amp; 결정 경계</h3>
      </div>

      {/* Explicit State Readout (Icon + Text, never color-only) */}
      <div
        className={`rounded-xl border px-3.5 py-3 flex items-start gap-2.5 ${
          isCorrectNow
            ? 'border-emerald-500/45 bg-emerald-500/12 text-emerald-200'
            : 'border-rose-500/45 bg-rose-500/12 text-rose-200'
        }`}
      >
        {isCorrectNow ? (
          <CheckCircle2 className="w-4 h-4 text-emerald-400 mt-0.5 shrink-0" />
        ) : (
          <AlertTriangle className="w-4 h-4 text-rose-400 mt-0.5 shrink-0" />
        )}
        <div className="text-xs leading-relaxed">
          <div className="font-semibold">
            {isCorrectNow ? '정답 클래스 예측 성공' : '오분류 발생 (경계 초과)'}
          </div>
          <div className="mt-0.5 font-mono text-[11px] opacity-90 tabular-nums">
            실제: {activeCase.trueClass} · 예측: {current.predicted}
          </div>
        </div>
      </div>

      {/* TF Playground Inspired 2D Decision Boundary Canvas */}
      <div className="rounded-xl border border-slate-800/90 bg-[#0B1120] p-3">
        <svg viewBox="0 0 240 236" className="w-full h-auto" role="img" aria-label="정답 클래스 대 경쟁 클래스 선형 결정 경계 2D 시각화">
          {/* Upper-left region: Misclassification / Rival wins (Amber/Rose tint) */}
          <polygon
            points={`${pad},${pad} ${pad + size},${pad} ${pad},${pad + size}`}
            fill="#F59E0B"
            fillOpacity="0.11"
          />
          {/* Lower-right region: Correct / True wins (Sky/Emerald tint) */}
          <polygon
            points={`${pad + size},${pad} ${pad + size},${pad + size} ${pad},${pad + size}`}
            fill="#34D399"
            fillOpacity="0.12"
          />

          {/* Grid border */}
          <rect x={pad} y={pad} width={size} height={size} fill="none" stroke="#334155" strokeWidth="1" />

          {/* Decision Boundary Diagonal (logit_rival = logit_true) */}
          <line
            x1={pad}
            y1={pad + size}
            x2={pad + size}
            y2={pad}
            stroke="#E2E8F0"
            strokeWidth="1.5"
            strokeDasharray="5 4"
          />

          {/* Region labels */}
          <text x={pad + 8} y={pad + 16} fill="#FBBF24" fontSize="9" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
            {activeCase.rivalClass} 우세 (오분류)
          </text>
          <text x={pad + size - 8} y={pad + size - 8} textAnchor="end" fill="#6EE7B7" fontSize="9" fontWeight="600" fontFamily="IBM Plex Mono, monospace">
            {activeCase.trueClass} 우세 (정답)
          </text>

          {/* Baseline -> Current trajectory arrow if user toggled features */}
          {moved && (
            <>
              <circle cx={baseX} cy={baseY} r="4.5" fill="none" stroke="#94A3B8" strokeWidth="1.5" strokeDasharray="2 2" />
              <line x1={baseX} y1={baseY} x2={curX} y2={curY} stroke="#38BDF8" strokeWidth="1.6" strokeDasharray="3 2" />
            </>
          )}

          {/* Current Document Point */}
          <circle
            cx={curX}
            cy={curY}
            r="7"
            fill={isCorrectNow ? '#34D399' : '#FB7185'}
            stroke="#F8FAFC"
            strokeWidth="2"
          />

          {/* Axis Labels */}
          <text x={pad + size / 2} y={230} textAnchor="middle" fill="#94A3B8" fontSize="9.5" fontFamily="IBM Plex Mono, monospace">
            정답 로짓 z({activeCase.trueClass}) →
          </text>
          <text
            x="11"
            y={pad + size / 2}
            textAnchor="middle"
            fill="#94A3B8"
            fontSize="9.5"
            fontFamily="IBM Plex Mono, monospace"
            transform={`rotate(-90 11 ${pad + size / 2})`}
          >
            경쟁 로짓 z({activeCase.rivalClass}) →
          </text>
        </svg>
      </div>

      {/* 4-Class Softmax Breakdown */}
      <div className="space-y-2">
        <div className="text-xs font-mono text-slate-400">4개 카테고리 Softmax 확률</div>
        {CLASS_META.map((cls) => {
          const prob = current.probs[cls.key];
          const isPred = current.predicted === cls.key;
          const isTrue = activeCase.trueClass === cls.key;
          const isHov = hoveredClassKey === cls.key;
          return (
            <div
              key={cls.key}
              onMouseEnter={() => setHoveredClassKey(cls.key)}
              onMouseLeave={() => setHoveredClassKey(null)}
              className={`rounded-lg border px-3 py-2 transition-colors cursor-default ${
                isHov
                  ? 'border-sky-400/60 bg-sky-500/10'
                  : 'border-slate-800 bg-[#0B1120]'
              }`}
            >
              <div className="flex items-center justify-between text-xs font-mono tabular-nums">
                <span className="text-slate-200">
                  {cls.shortLabel}
                  {isTrue && <span className="ml-1.5 text-[10px] text-sky-400">(정답)</span>}
                </span>
                <span className={isPred ? (isTrue ? 'text-emerald-300 font-bold' : 'text-rose-300 font-bold') : 'text-slate-400'}>
                  {(prob * 100).toFixed(1)}%
                </span>
              </div>
              <div className="mt-1.5 h-1.5 w-full rounded-full bg-slate-800 overflow-hidden">
                <div
                  className={`h-full rounded-full transition-all duration-200 ${
                    isPred ? (isTrue ? 'bg-emerald-400' : 'bg-rose-400') : 'bg-sky-500/70'
                  }`}
                  style={{ width: `${Math.max(2, prob * 100)}%` }}
                />
              </div>
            </div>
          );
        })}
      </div>
    </>
  );
};
