import { ENGLISH_STOPWORDS_SET, NEGATION_STOPWORDS_SET } from '../data/projectData';

export type LanguageMode = 'en' | 'ko';
export type KoreanPipelineStrategy = 'morpheme' | 'whitespace';

export interface EnglishTokenStepItem {
  raw: string;
  normalized: string;
  status: 'kept' | 'dropped_short' | 'stopword' | 'negation_stopword';
  reason: string;
}

export interface KoreanMorphToken {
  surface: string;
  stem: string;
  strippedSuffix: string | null;
  status: 'kept' | 'dropped_stopword';
}

export interface KoreanComparisonResult {
  whitespaceTokens: string[];
  morphemeItems: KoreanMorphToken[];
  morphemeTokens: string[];
}

export interface EnglishDocTrace {
  raw: string;
  items: EnglishTokenStepItem[];
  finalTokens: string[];
  hasNegationLoss: boolean;
  droppedShortCount: number;
  removedStopwordCount: number;
}

export interface TermStats {
  index: number;
  term: string;
  docTfs: number[];
  queryTf: number;
  df: number;
  idf: number;
  inQuery: boolean;
}

export interface DotProductContribution {
  term: string;
  docWeight: number;
  queryWeight: number;
  product: number;
}

export interface DocumentVectorResult {
  docId: number;
  label: string;
  rawText: string;
  tokens: string[];
  rawTfidf: number[];
  rawNorm: number;
  l2Vector: number[];
  normalizedNorm: number;
  cosineScore: number;
  contributions: DotProductContribution[];
}

export interface PipelineSimulationResult {
  mode: LanguageMode;
  koreanStrategy: KoreanPipelineStrategy;
  vocab: string[];
  termStats: TermStats[];
  documents: DocumentVectorResult[];
  queryRawText: string;
  queryTokens: string[];
  queryOovTokens: string[];
  queryRawTfidf: number[];
  queryRawNorm: number;
  queryL2Vector: number[];
  queryNormalizedNorm: number;
  isQueryZeroVector: boolean;
  rankedDocuments: DocumentVectorResult[];
  // Step 1 detailed traces
  englishDocTraces?: EnglishDocTrace[];
  englishQueryTrace?: EnglishDocTrace;
  koreanDocComparisons?: KoreanComparisonResult[];
  koreanQueryComparison?: KoreanComparisonResult;
  koreanVocabStats?: {
    whitespaceVocab: string[];
    morphemeVocab: string[];
    unifiedRootGroups: Array<{ root: string; variants: string[] }>;
    reductionPercent: number;
  };
}

export const DEFAULT_ENGLISH_DOCS: string[] = [
  'Space, SATELLITE! A 3D_x launch entered orbit around Mars.',
  'The graphics engine renders 3D_x image models and smooth shaders.',
  'A baseball pitcher won the game, not a bad season at all.',
  'The space shuttle satellite mission is not delayed for launch.',
  'Middle east peace talks and politics in the region continue.',
];

export const DEFAULT_ENGLISH_QUERY = 'space satellite 3d_x not delayed';

export const DEFAULT_KOREAN_DOCS: string[] = [
  '학생들이 학교에서 공부하고 학교에 매일 갑니다.',
  '우리 학교 도서관에서는 우주 위성 발사 관련 책을 빌렸습니다.',
  '우주선을 발사하여 위성이 궤도에 진입했고 궤도에서 신호를 보냅니다.',
  '컴퓨터 그래픽스 엔진은 3D 이미지를 빠르게 렌더링합니다.',
  '야구 투수가 경기에서 승리하며 학교 야구부 기록을 세웠습니다.',
];

export const DEFAULT_KOREAN_QUERY = '학교 궤도 위성 발사';

/**
 * Exact simulation of Python `TextPreprocessor` (`src/preprocess.py`):
 * - Lowercase text
 * - Regex `(?u)\b\w\w+\b` (extract Unicode word characters of length >= 2, keeping digits and `_`)
 * - Track 1-char word tokens separately so Step 1 visualizes why "a" or "R" is dropped
 * - Remove stopwords from `a4-1-en-v1` (123 words), flagging negation words (`no`, `nor`, `not`)
 */
export function analyzeEnglishText(text: string): EnglishDocTrace {
  const lowered = text.toLowerCase();
  // Match every contiguous sequence of Unicode letters/digits/underscore
  const wordMatches = lowered.match(/[\p{L}\p{N}_]+/gu) ?? [];

  const items: EnglishTokenStepItem[] = [];
  const finalTokens: string[] = [];
  let hasNegationLoss = false;
  let droppedShortCount = 0;
  let removedStopwordCount = 0;

  for (const token of wordMatches) {
    if (token.length < 2) {
      droppedShortCount += 1;
      items.push({
        raw: token,
        normalized: token,
        status: 'dropped_short',
        reason: '1글자 토큰 탈락 (\\b\\w\\w+\\b 미충족)',
      });
      continue;
    }

    if (ENGLISH_STOPWORDS_SET.has(token)) {
      removedStopwordCount += 1;
      if (NEGATION_STOPWORDS_SET.has(token)) {
        hasNegationLoss = true;
        items.push({
          raw: token,
          normalized: token,
          status: 'negation_stopword',
          reason: '부정어 불용어 제거 (의미 반전 주의)',
        });
      } else {
        items.push({
          raw: token,
          normalized: token,
          status: 'stopword',
          reason: 'a4-1-en-v1 불용어 제거',
        });
      }
      continue;
    }

    finalTokens.push(token);
    items.push({
      raw: token,
      normalized: token,
      status: 'kept',
      reason: token.includes('_') || /\d/.test(token) ? '숫자·밑줄 포함 유지' : '유효 토큰 유지',
    });
  }

  return {
    raw: text,
    items,
    finalTokens,
    hasNegationLoss,
    droppedShortCount,
    removedStopwordCount,
  };
}

/**
 * Deterministic educational Korean morphological / josa & ending analyzer.
 * Clearly demonstrates why "학교", "학교에", "학교에서" collapse into a single stem "학교",
 * and handles common Korean noun particles (조사) and predicate endings (어미) for arbitrary user input.
 */
const KOREAN_STOPWORDS = new Set<string>([
  '및', '등', '수', '것', '이', '그', '저', '더', '매우', '아주', '우리', '관련', '매일',
]);

// Specific irregular / predicate stem normalization dictionary for clean educational examples
const KOREAN_LEXICAL_STEM_MAP: Record<string, { stem: string; suffix: string }> = {
  '갑니다': { stem: '가다', suffix: 'ㅂ니다' },
  '빌렸습니다': { stem: '빌리다', suffix: '었+습니다' },
  '보냅니다': { stem: '보내다', suffix: 'ㅂ니다' },
  '세웠습니다': { stem: '세우다', suffix: '었+습니다' },
  '빠르게': { stem: '빠르다', suffix: '게' },
  '학생들이': { stem: '학생', suffix: '들+이' },
  '공부하고': { stem: '공부', suffix: '하고' },
  '발사하여': { stem: '발사', suffix: '하여' },
  '진입했고': { stem: '진입', suffix: '했고' },
  '렌더링합니다': { stem: '렌더링', suffix: '합니다' },
  '승리하며': { stem: '승리', suffix: '하며' },
  '도서관에서는': { stem: '도서관', suffix: '에서는' },
};

// Ordered longest-first so multi-character particles strip before single-character ones
const KOREAN_SUFFIX_PATTERNS: string[] = [
  '에서는', '으로는', '에게는', '한테는', '부터는', '까지는', '이라도', '에서는',
  '합니다', '입니다', '습니다', '하였다', '했어요', '하거나', '하면서', '에서는',
  '에서', '으로', '에게', '한테', '부터', '까지', '처럼', '만큼', '보다', '마저', '조차', '밖에',
  '하고', '하여', '하며', '했고', '해서', '하는', '되는', '된다', '했다', '이다',
  '들이', '들은', '들을', '들의', '들도',
  '은', '는', '이', '가', '을', '를', '에', '의', '로', '와', '과', '도', '만', '께',
];

function decomposeKoreanWord(surface: string): { stem: string; suffix: string | null } {
  const lower = surface.toLowerCase();

  // Keep ASCII/alphanumeric terms like "3d" intact
  if (/^[a-z0-9_]+$/i.test(lower)) {
    return { stem: lower, suffix: null };
  }

  if (KOREAN_LEXICAL_STEM_MAP[surface]) {
    return KOREAN_LEXICAL_STEM_MAP[surface];
  }

  for (const suffix of KOREAN_SUFFIX_PATTERNS) {
    if (surface.endsWith(suffix) && surface.length - suffix.length >= 2) {
      return {
        stem: surface.slice(0, surface.length - suffix.length),
        suffix,
      };
    }
  }

  return { stem: surface, suffix: null };
}

export function analyzeKoreanText(text: string): KoreanComparisonResult {
  // Simple regex/whitespace extraction matching (?u)\b\w\w+\b behavior on Korean
  const whitespaceTokens = (text.toLowerCase().match(/[\p{L}\p{N}_]{2,}/gu) ?? []);

  const morphemeItems: KoreanMorphToken[] = [];
  const morphemeTokens: string[] = [];

  for (const token of whitespaceTokens) {
    const { stem, suffix } = decomposeKoreanWord(token);
    if (KOREAN_STOPWORDS.has(stem) || stem.length < 2) {
      morphemeItems.push({
        surface: token,
        stem,
        strippedSuffix: suffix,
        status: 'dropped_stopword',
      });
      continue;
    }

    morphemeItems.push({
      surface: token,
      stem,
      strippedSuffix: suffix,
      status: 'kept',
    });
    morphemeTokens.push(stem);
  }

  return {
    whitespaceTokens,
    morphemeItems,
    morphemeTokens,
  };
}

function l2Norm(vec: number[]): number {
  let sumSq = 0;
  for (let i = 0; i < vec.length; i += 1) {
    sumSq += vec[i] * vec[i];
  }
  return Math.sqrt(sumSq);
}

function normalizeL2(vec: number[]): { normalized: number[]; norm: number; afterNorm: number } {
  const norm = l2Norm(vec);
  if (norm === 0) {
    return {
      normalized: vec.map(() => 0),
      norm: 0,
      afterNorm: 0,
    };
  }
  const normalized = vec.map((v) => v / norm);
  return {
    normalized,
    norm,
    afterNorm: l2Norm(normalized),
  };
}

/**
 * Runs the full 5-step Smooth TF-IDF + L2 Cosine Similarity pipeline in real time.
 * Matches `src/tfidf.py` and `src/search_engine.py` mathematically (float64 precision).
 */
export function runPipelineSimulation(
  docs: string[],
  query: string,
  mode: LanguageMode,
  koreanStrategy: KoreanPipelineStrategy = 'morpheme'
): PipelineSimulationResult {
  let docTokenLists: string[][] = [];
  let queryTokens: string[] = [];

  let englishDocTraces: EnglishDocTrace[] | undefined;
  let englishQueryTrace: EnglishDocTrace | undefined;
  let koreanDocComparisons: KoreanComparisonResult[] | undefined;
  let koreanQueryComparison: KoreanComparisonResult | undefined;
  let koreanVocabStats: PipelineSimulationResult['koreanVocabStats'];

  if (mode === 'en') {
    englishDocTraces = docs.map((d) => analyzeEnglishText(d));
    englishQueryTrace = analyzeEnglishText(query);
    docTokenLists = englishDocTraces.map((t) => t.finalTokens);
    queryTokens = englishQueryTrace.finalTokens;
  } else {
    koreanDocComparisons = docs.map((d) => analyzeKoreanText(d));
    koreanQueryComparison = analyzeKoreanText(query);

    // Compute comparative vocabulary statistics across all 5 documents
    const wsSet = new Set<string>();
    const morphSet = new Set<string>();
    const rootVariantMap = new Map<string, Set<string>>();

    for (const comp of koreanDocComparisons) {
      comp.whitespaceTokens.forEach((t) => wsSet.add(t));
      comp.morphemeTokens.forEach((t) => morphSet.add(t));
      for (const item of comp.morphemeItems) {
        if (item.status === 'kept') {
          if (!rootVariantMap.has(item.stem)) {
            rootVariantMap.set(item.stem, new Set<string>());
          }
          rootVariantMap.get(item.stem)!.add(item.surface);
        }
      }
    }

    const whitespaceVocab = Array.from(wsSet).sort();
    const morphemeVocab = Array.from(morphSet).sort();
    const unifiedRootGroups = Array.from(rootVariantMap.entries())
      .filter(([, variants]) => variants.size > 1 || Array.from(variants)[0] !== '')
      .map(([root, variants]) => ({ root, variants: Array.from(variants).sort() }))
      .filter((g) => g.variants.length > 1 || (g.variants.length === 1 && g.variants[0] !== g.root))
      .sort((a, b) => b.variants.length - a.variants.length);

    const reductionPercent =
      whitespaceVocab.length > 0
        ? ((whitespaceVocab.length - morphemeVocab.length) / whitespaceVocab.length) * 100
        : 0;

    koreanVocabStats = {
      whitespaceVocab,
      morphemeVocab,
      unifiedRootGroups,
      reductionPercent,
    };

    if (koreanStrategy === 'morpheme') {
      docTokenLists = koreanDocComparisons.map((c) => c.morphemeTokens);
      queryTokens = koreanQueryComparison.morphemeTokens;
    } else {
      docTokenLists = koreanDocComparisons.map((c) => c.whitespaceTokens);
      queryTokens = koreanQueryComparison.whitespaceTokens;
    }
  }

  // Fit Vocabulary strictly on the corpus documents (Train) — sorted alphabetically like sklearn/src/tfidf.py
  const vocabSet = new Set<string>();
  for (const tokens of docTokenLists) {
    for (const t of tokens) {
      vocabSet.add(t);
    }
  }
  const vocab = Array.from(vocabSet).sort();
  const vocabIndex = new Map<string, number>();
  vocab.forEach((term, idx) => vocabIndex.set(term, idx));

  const N = docs.length;

  // Query TF & OOV detection
  const queryTfCounts = new Array<number>(vocab.length).fill(0);
  const queryOovSet = new Set<string>();
  for (const qt of queryTokens) {
    const idx = vocabIndex.get(qt);
    if (idx === undefined) {
      queryOovSet.add(qt);
    } else {
      queryTfCounts[idx] += 1;
    }
  }
  const queryOovTokens = Array.from(queryOovSet);

  // Document TF counts
  const docTfMatrix: number[][] = docTokenLists.map((tokens) => {
    const row = new Array<number>(vocab.length).fill(0);
    for (const t of tokens) {
      const idx = vocabIndex.get(t);
      if (idx !== undefined) {
        row[idx] += 1;
      }
    }
    return row;
  });

  // Step 2: DF and Smooth IDF = ln((1 + N) / (1 + df)) + 1
  const termStats: TermStats[] = vocab.map((term, colIdx) => {
    const docTfs = docTfMatrix.map((row) => row[colIdx]);
    const df = docTfs.reduce((acc, c) => acc + (c > 0 ? 1 : 0), 0);
    const idf = Math.log((1 + N) / (1 + df)) + 1.0;
    const queryTf = queryTfCounts[colIdx];
    return {
      index: colIdx,
      term,
      docTfs,
      queryTf,
      df,
      idf,
      inQuery: queryTf > 0,
    };
  });

  // Step 3 & 4: Query Raw TF-IDF and L2 Normalization
  const queryRawTfidf = termStats.map((stat) => stat.queryTf * stat.idf);
  const queryL2 = normalizeL2(queryRawTfidf);
  const isQueryZeroVector = queryL2.norm === 0;

  // Step 3, 4 & 5: Documents Raw TF-IDF, L2 Normalization, and Dot Product Cosine Similarity
  const documents: DocumentVectorResult[] = docs.map((rawText, docIdx) => {
    const rawTfidf = termStats.map((stat) => docTfMatrix[docIdx][stat.index] * stat.idf);
    const docL2 = normalizeL2(rawTfidf);

    const contributions: DotProductContribution[] = [];
    let cosineScore = 0;

    if (!isQueryZeroVector && docL2.norm > 0) {
      for (let i = 0; i < vocab.length; i += 1) {
        const prod = docL2.normalized[i] * queryL2.normalized[i];
        if (prod > 0) {
          cosineScore += prod;
          contributions.push({
            term: vocab[i],
            docWeight: docL2.normalized[i],
            queryWeight: queryL2.normalized[i],
            product: prod,
          });
        }
      }
      contributions.sort((a, b) => b.product - a.product);
    }

    return {
      docId: docIdx + 1,
      label: `D${docIdx + 1}`,
      rawText,
      tokens: docTokenLists[docIdx],
      rawTfidf,
      rawNorm: docL2.norm,
      l2Vector: docL2.normalized,
      normalizedNorm: docL2.afterNorm,
      cosineScore,
      contributions,
    };
  });

  // Deterministic ranking matching `src/search_engine.py`: score descending, then docId ascending
  const rankedDocuments = [...documents].sort((a, b) => {
    if (Math.abs(b.cosineScore - a.cosineScore) > 1e-12) {
      return b.cosineScore - a.cosineScore;
    }
    return a.docId - b.docId;
  });

  return {
    mode,
    koreanStrategy,
    vocab,
    termStats,
    documents,
    queryRawText: query,
    queryTokens,
    queryOovTokens,
    queryRawTfidf,
    queryRawNorm: queryL2.norm,
    queryL2Vector: queryL2.normalized,
    queryNormalizedNorm: queryL2.afterNorm,
    isQueryZeroVector,
    rankedDocuments,
    englishDocTraces,
    englishQueryTrace,
    koreanDocComparisons,
    koreanQueryComparison,
    koreanVocabStats,
  };
}
