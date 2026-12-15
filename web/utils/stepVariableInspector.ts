import type { PipelineSimulationResult } from './nlpEngine';

export interface VariableInspectorRow {
  label?: string;
  value: string;
  tone?: 'default' | 'emerald' | 'sky' | 'amber' | 'rose' | 'muted';
}

export interface VariableInspectorData {
  name: string;
  title: string;
  typeTag: string;
  summary: string;
  rows: VariableInspectorRow[];
  footer?: string;
}

function formatZeroIndexSummary(zeroIndices: number[]): string {
  if (zeroIndices.length === 0) return '없음 (모든 차원 비영)';
  const ranges: string[] = [];
  let start = zeroIndices[0];
  let prev = zeroIndices[0];
  for (let i = 1; i < zeroIndices.length; i++) {
    const cur = zeroIndices[i];
    if (cur === prev + 1) {
      prev = cur;
    } else {
      ranges.push(start === prev ? `${start}` : `${start}~${prev}`);
      start = cur;
      prev = cur;
    }
  }
  ranges.push(start === prev ? `${start}` : `${start}~${prev}`);
  const preview = ranges.length > 6 ? `${ranges.slice(0, 6).join(', ')}, ...` : ranges.join(', ');
  return `그 외 ${zeroIndices.length}개 인덱스 (${preview}): 모두 0.0`;
}

function truncateText(text: string, max = 44): string {
  if (text.length <= max) return text;
  return `${text.slice(0, max)}…`;
}

export function buildVariableInspectors(
  sim: PipelineSimulationResult,
  activeDocs: string[],
  activeQuery: string
): Record<string, VariableInspectorData> {
  const N = activeDocs.length;
  const V = sim.vocab.length;
  const totalCells = N * V;
  const isKo = sim.mode === 'ko';
  const isKoMorph = isKo && sim.koreanStrategy === 'morpheme';

  const vocabIndexMap = new Map<string, number>(sim.termStats.map((s) => [s.term, s.index]));

  // Active query term breakdown (sorted by vocab index for crystal-clear index alignment)
  const queryActiveByIdx = sim.termStats
    .filter((s) => (sim.queryL2Vector[s.index] ?? 0) > 0 || (sim.queryRawTfidf[s.index] ?? 0) > 0)
    .map((s) => ({
      index: s.index,
      term: s.term,
      tf: s.queryTf,
      idf: s.idf,
      raw: sim.queryRawTfidf[s.index] ?? 0,
      l2: sim.queryL2Vector[s.index] ?? 0,
    }));

  const queryActiveIndexSet = new Set(queryActiveByIdx.map((x) => x.index));
  const queryZeroIndices = sim.termStats
    .filter((s) => !queryActiveIndexSet.has(s.index))
    .map((s) => s.index);

  // Count non-zero cells across DTM / D_hat
  let nonZeroCells = 0;
  for (const doc of sim.documents) {
    for (const v of doc.rawTfidf) {
      if (v > 0) nonZeroCells += 1;
    }
  }
  const zeroCells = totalCells - nonZeroCells;

  // Per-doc summaries for counts / rawTfidf / l2Vector
  const docCountRows: VariableInspectorRow[] = sim.documents.map((doc, rowIdx) => {
    const entries = sim.termStats
      .map((s) => ({ term: s.term, idx: s.index, val: s.docTfs[rowIdx] ?? 0 }))
      .filter((x) => x.val > 0);
    const zeroCnt = V - entries.length;
    return {
      label: `${doc.label} (${rowIdx}번 행)`,
      value:
        entries.length > 0
          ? `${entries.map((e) => `${e.term}(${e.idx}): ${e.val}`).join(', ')} (나머지 ${zeroCnt}칸 0)`
          : `모든 ${V}칸 0 (유효 토큰 없음)`,
      tone: entries.length > 0 ? 'default' : 'rose',
    };
  });

  const docRawRows: VariableInspectorRow[] = sim.documents.map((doc, rowIdx) => {
    const entries = sim.termStats
      .map((s) => ({ term: s.term, idx: s.index, val: doc.rawTfidf[s.index] ?? 0 }))
      .filter((x) => x.val > 0);
    const zeroCnt = V - entries.length;
    return {
      label: `${doc.label} (${rowIdx}번 행)`,
      value:
        entries.length > 0
          ? `${entries.map((e) => `${e.term}(${e.idx}): ${e.val.toFixed(4)}`).join(', ')} (나머지 ${zeroCnt}칸 0.0)`
          : `모든 ${V}칸 0.0 (영벡터)`,
      tone: entries.length > 0 ? 'emerald' : 'rose',
    };
  });

  const docL2Rows: VariableInspectorRow[] = sim.documents.map((doc, rowIdx) => {
    const entries = sim.termStats
      .map((s) => ({ term: s.term, idx: s.index, val: doc.l2Vector[s.index] ?? 0 }))
      .filter((x) => x.val > 0);
    const zeroCnt = V - entries.length;
    return {
      label: `${doc.label} (${rowIdx}번 행)`,
      value:
        entries.length > 0
          ? `${entries.map((e) => `${e.term}(${e.idx}): ${e.val.toFixed(4)}`).join(', ')} (나머지 ${zeroCnt}칸 0.0)`
          : `모든 ${V}칸 0.0 (영벡터)`,
      tone: entries.length > 0 ? 'emerald' : 'rose',
    };
  });

  // Ranking intermediate calculations (mirroring src/search_engine.py exactly)
  const rawScores = sim.documents.map((d) => d.cosineScore);
  const candidateIndices = rawScores
    .map((score, idx) => ({ score, idx }))
    .filter((item) => item.score > 0);
  const sortedCandidates = [...candidateIndices].sort((a, b) => {
    if (b.score !== a.score) return b.score - a.score;
    return a.idx - b.idx;
  });
  const candidateDocIndices = candidateIndices.map((c) => c.idx);
  const lexOrder = sortedCandidates.map((s) => candidateDocIndices.indexOf(s.idx));
  const topIndices = sortedCandidates.map((s) => s.idx);

  // Build shared inspector definitions
  const vocabInspector: VariableInspectorData = {
    name: 'vocabulary_',
    title: '고정 학습 어휘 사전 (단어 → 열 인덱스)',
    typeTag: `dict[str, int] · ${V}개`,
    summary: `Train 문서 ${N}건에서만 추출해 정렬한 고정 차원 매핑입니다. 검색(Phase 2) 시 읽기 전용으로 사용됩니다.`,
    rows: [
      {
        label: '앞부분 매핑',
        value: sim.termStats
          .slice(0, 8)
          .map((s) => `'${s.term}': ${s.index}`)
          .join(', '),
        tone: 'emerald',
      },
      ...(V > 8
        ? [
            {
              label: '뒷부분 매핑',
              value: sim.termStats
                .slice(Math.max(8, V - 6))
                .map((s) => `'${s.term}': ${s.index}`)
                .join(', '),
              tone: 'default' as const,
            },
          ]
        : []),
      {
        label: '현재 Query 매칭 열',
        value:
          queryActiveByIdx.length > 0
            ? queryActiveByIdx.map((q) => `'${q.term}': ${q.index}`).join(', ')
            : '없음 (0개 매칭)',
        tone: queryActiveByIdx.length > 0 ? 'sky' : 'rose',
      },
    ],
  };

  const idfInspector: VariableInspectorData = {
    name: 'self.idf_',
    title: '고정 Smooth IDF 가중치 벡터',
    typeTag: `ndarray (${V},) · float64`,
    summary: `공식 idf(t) = ln((1 + ${N}) / (1 + df(t))) + 1. 드문 단어(df=1)일수록 높고 흔한 단어일수록 낮습니다.`,
    rows: (() => {
      const byIdfDesc = [...sim.termStats].sort((a, b) => b.idf - a.idf || a.index - b.index);
      const byIdfAsc = [...sim.termStats].sort((a, b) => a.idf - b.idf || a.index - b.index);
      const maxIdf = byIdfDesc[0]?.idf ?? 0;
      const minIdf = byIdfAsc[0]?.idf ?? 0;
      return [
        {
          label: '값 범위',
          value: `min ${minIdf.toFixed(4)} ~ max ${maxIdf.toFixed(4)}`,
          tone: 'emerald',
        },
        {
          label: '가장 흔한 단어 (낮은 IDF)',
          value: byIdfAsc
            .slice(0, 4)
            .map((s) => `${s.term}(df=${s.df}): ${s.idf.toFixed(4)}`)
            .join(', '),
          tone: 'default',
        },
        {
          label: '희소 단어 예시 (최고 IDF)',
          value: byIdfDesc
            .slice(0, 4)
            .map((s) => `${s.term}(df=${s.df}): ${s.idf.toFixed(4)}`)
            .join(', '),
          tone: 'emerald',
        },
        ...(queryActiveByIdx.length > 0
          ? [
              {
                label: 'Query 단어 IDF',
                value: queryActiveByIdx.map((q) => `${q.term}(${q.index}): ${q.idf.toFixed(4)}`).join(', '),
                tone: 'sky' as const,
              },
            ]
          : []),
      ];
    })(),
  };

  const docVectorsInspector: VariableInspectorData = {
    name: 'self.doc_vectors',
    title: 'Step 1-4 L2 정규화 문서 인덱스 행렬 (D̂)',
    typeTag: `ndarray (${N}, ${V}) · float64`,
    summary: `전체 ${totalCells}칸 중 실제 단어가 등장한 ${nonZeroCells}칸만 > 0.0이고 나머지 ${zeroCells}칸은 0.0입니다. 유효 행의 L2 Norm은 모두 1.0000입니다.`,
    rows: docL2Rows,
    footer: '모든 열(0..' + Math.max(0, V - 1) + ')이 vocabulary_ 기준으로 정렬되어 query_vector와 동일 차원으로 내적됩니다.',
  };

  const queryVectorInspector = (name: string, shapeTag: string): VariableInspectorData => ({
    name,
    title: 'Step 2-2 검색어 L2 단위 벡터 (q̂)',
    typeTag: `ndarray ${shapeTag} · float64`,
    summary: sim.isQueryZeroVector
      ? `현재 검색어("${truncateText(activeQuery, 30)}")에 어휘 매칭 토큰이 없어 모든 ${V}칸이 0.0인 영벡터(||q̂||₂ = 0.0000)입니다.`
      : `현재 검색어("${truncateText(activeQuery, 30)}")에 포함된 ${queryActiveByIdx.length}개 인덱스만 양수이고 나머지 ${queryZeroIndices.length}개 인덱스는 0.0입니다. ||q̂||₂ = ${sim.queryNormalizedNorm.toFixed(4)}.`,
    rows: [
      ...queryActiveByIdx.map((item) => ({
        label: `인덱스 ${item.index} (${item.term})`,
        value: `${item.l2.toFixed(4)}  (raw ${item.raw.toFixed(4)} ÷ ||q||₂ ${sim.queryRawNorm.toFixed(4)})`,
        tone: 'sky' as const,
      })),
      {
        label: '0.0 원소',
        value: formatZeroIndexSummary(queryZeroIndices),
        tone: 'muted',
      },
    ],
  });

  const rawMatrixInspector = (name: string, typeTag: string): VariableInspectorData => ({
    name,
    title: 'Step 1-3 문서별 Raw TF-IDF 행렬 (X[d, t] = tf × idf)',
    typeTag,
    summary: `전체 ${totalCells}칸 중 비영 원소 ${nonZeroCells}칸, 0.0 원소 ${zeroCells}칸의 희소 행렬입니다. 아직 L2 정규화(||d||₂ 나눗셈) 전 상태입니다.`,
    rows: docRawRows,
  });

  const countsMatrixInspector = (name: string, typeTag: string): VariableInspectorData => ({
    name,
    title: '문서-단어 출현 빈도(TF) 행렬',
    typeTag,
    summary: `각 문서에서 어휘 사전 단어가 몇 번 등장했는지 정수 빈도(TF)로 기록한 행렬입니다. 비영 ${nonZeroCells}칸 / 전체 ${totalCells}칸.`,
    rows: docCountRows,
  });

  const stopwordsInspector: VariableInspectorData = isKo
    ? {
        name: 'KO_STOPWORDS',
        title: '한국어 기능어(조사) 불용어 집합',
        typeTag: 'set[str] · 11개',
        summary: '문맥 의미보다 문법적 관계만 나타내는 조사를 제거해 내용어 어근만 색인합니다.',
        rows: [
          {
            label: '포함 목록',
            value: '{"의", "가", "이", "은", "는", "을", "를", "에", "에서", "로", "으로"}',
            tone: 'amber',
          },
        ],
      }
    : {
        name: 'stopwords',
        title: 'a4-1-en-v1 영어 불용어 집합',
        typeTag: 'set[str] · 123개',
        summary: 'resources/stopwords_en.txt에서 로드한 기능어 123개입니다. O(1) 조회를 위해 set으로 보관합니다.',
        rows: [
          {
            label: '대표 기능어',
            value: 'the, is, in, at, for, and, of, to, with, around, all ...',
            tone: 'default',
          },
          {
            label: '부정어 주의 (Q4/Q5)',
            value: 'no, nor, not 포함 -> 부정 문맥 손실 발생 가능',
            tone: 'amber',
          },
        ],
      };

  const tokenPatternInspector: VariableInspectorData = {
    name: isKo ? 'TOKEN_PATTERN' : 'self.token_pattern',
    title: '컴파일된 정규표현식 패턴',
    typeTag: 're.Pattern',
    summary: isKo
      ? '한글·영문·숫자·언더스코어 연속 문자열을 어절 단위로 추출합니다.'
      : 'scikit-learn 기본 규칙과 동일한 (?u)\\b\\w\\w+\\b 패턴으로 2글자 이상 단어만 추출합니다.',
    rows: [
      {
        label: '패턴 식',
        value: isKo ? 'r"[가-힣A-Za-z0-9_]+"' : 'r"(?u)\\b\\w\\w+\\b"',
        tone: 'emerald',
      },
      {
        label: '동작 예시',
        value: isKo
          ? '"학교에서" -> "학교에서" (조사 미분리)'
          : '"A 3D_x launch!" -> ["3d_x", "launch"] ("a" 1글자 탈락)',
        tone: 'default',
      },
    ],
  };

  const dotProductOperatorInspector: VariableInspectorData = {
    name: '@  (행렬-벡터 내적)',
    title: 'D̂ @ q̂ 실시간 차원 매칭 및 코사인 유사도 연산',
    typeTag: `(${N}, ${V}) @ (${V},) → (${N},)`,
    summary:
      queryActiveByIdx.length > 0
        ? `공통 어휘 인덱스 [${queryActiveByIdx.map((q) => `${q.index}:${q.term}`).join(', ')}]에서 양쪽 모두 > 0.0인 값만 곱해 합산하고, 나머지 ${queryZeroIndices.length}개 차원은 × 0.0으로 소거됩니다.`
        : 'query_vector가 영벡터(모든 차원 0.0)이므로 모든 문서와의 내적 결과가 0.0000입니다.',
    rows: sim.documents.map((doc, idx) => {
      if (doc.contributions.length === 0) {
        return {
          label: `${doc.label} (${idx}번 행)`,
          value: `매칭 인덱스 없음 → 0.0000 (90.0° 직교)`,
          tone: 'muted' as const,
        };
      }
      const formula = doc.contributions
        .map((c) => {
          const termIdx = vocabIndexMap.get(c.term);
          return `[${termIdx ?? '?'}]${c.term}(${c.docWeight.toFixed(3)}×${c.queryWeight.toFixed(3)}=${c.product.toFixed(4)})`;
        })
        .join(' + ');
      return {
        label: `${doc.label} (${idx}번 행)`,
        value: `${formula} = ${doc.cosineScore.toFixed(4)}`,
        tone: 'emerald' as const,
      };
    }),
    footer: 'D̂와 q̂ 모두 ||·||₂ = 1.0 단위 벡터이므로 단순 내적 Σ(d̂_t × q̂_t)이 곧 cos(θ)와 같습니다.',
  };

  const firstDocTokens = sim.documents[0]?.tokens ?? [];
  const firstToken = firstDocTokens[0] ?? sim.vocab[0] ?? '';
  const firstTokenIdx = vocabIndexMap.get(firstToken) ?? 0;

  return {
    // Inputs & Global Config
    train_docs: {
      name: 'train_docs',
      title: 'Phase 1 학습 문서 코퍼스 (D1~D5)',
      typeTag: `list[str] · ${N}건`,
      summary: '어휘 사전(vocabulary_), DF, Smooth IDF, 문서 인덱스 D̂ 구축에 사용되는 학습 원문 목록입니다.',
      rows: activeDocs.map((doc, i) => ({
        label: `train_docs[${i}] (D${i + 1})`,
        value: `"${truncateText(doc, 46)}"`,
        tone: 'default',
      })),
    },
    query: {
      name: 'query',
      title: 'Phase 2 실시간 검색어 원문',
      typeTag: `str · ${activeQuery.length}자`,
      summary: '사용자가 입력한 검색어 문자열입니다. Phase 1에서 고정한 어휘·IDF로만 변환됩니다.',
      rows: [
        { label: '현재 값', value: `"${activeQuery || '(빈 문자열)'}"`, tone: 'sky' },
        {
          label: '추출 토큰',
          value: sim.queryTokens.length > 0 ? `[${sim.queryTokens.map((t) => `'${t}'`).join(', ')}]` : '[]',
          tone: 'default',
        },
      ],
    },
    stopwords: stopwordsInspector,
    'self.stopwords': { ...stopwordsInspector, name: 'self.stopwords' },
    KO_STOPWORDS: stopwordsInspector,
    'self.token_pattern': tokenPatternInspector,
    TOKEN_PATTERN: tokenPatternInspector,
    okt: {
      name: 'okt',
      title: 'KoNLPy Okt 형태소 분석기 인스턴스',
      typeTag: 'konlpy.tag.Okt',
      summary: '한국어 어절을 형태소와 품사 태그(Noun, Verb, Adjective 등)로 분리하고 어간(stem)을 추출합니다.',
      rows: [
        { label: '적용 옵션', value: 'norm=True (오타/반복 정규화), stem=True (어간 추출)', tone: 'emerald' },
        {
          label: 'D1 적용 예',
          value: sim.documents[0]?.tokens.join(', ') || '(토큰 없음)',
          tone: 'default',
        },
      ],
    },
    N: {
      name: 'N',
      title: 'Train 코퍼스 문서 수',
      typeTag: `int = ${N}`,
      summary: `Smooth IDF 분자 ln((1 + N) / (1 + df)) + 1에 사용되는 학습 문서 총 개수입니다. Query는 절대 N에 포함되지 않습니다.`,
      rows: [{ label: '현재 값', value: `${N} (D1 ~ D${N})`, tone: 'emerald' }],
    },
    top_k: {
      name: 'top_k',
      title: '상위 반환 문서 개수 제한',
      typeTag: `int = ${N}`,
      summary: '코사인 유사도가 양수(> 0)인 문서 중 상위 최대 top_k건만 정렬해 반환합니다.',
      rows: [
        {
          label: '현재 반환 건수',
          value: `${topIndices.length}건 (양수 매칭 문서 수, 최대 ${N}건)`,
          tone: 'sky',
        },
      ],
    },

    // Step 1-1
    tokens: {
      name: 'tokens',
      title: 'Train 문서별 전처리 완료 토큰 리스트',
      typeTag: `list[list[str]] · ${N}개 문서`,
      summary: `총 ${sim.documents.reduce((s, d) => s + d.tokens.length, 0)}개 유효 토큰이 추출되었습니다.`,
      rows: sim.documents.map((doc, i) => ({
        label: `tokens[${i}] (${doc.label})`,
        value: `[${doc.tokens.map((t) => `'${t}'`).join(', ')}] (${doc.tokens.length}개)`,
        tone: doc.tokens.length > 0 ? 'emerald' : 'rose',
      })),
    },
    terms: {
      name: 'terms',
      title: '중복 제거·정렬된 고유 어휘 리스트',
      typeTag: `list[str] · ${V}개`,
      summary: `Train 문서 ${N}건에서 추출한 고유 토큰을 알파벳/가나다 순으로 정렬한 목록입니다.`,
      rows: [
        {
          label: '0 ~ 9번',
          value: `[${sim.vocab.slice(0, 10).map((t) => `'${t}'`).join(', ')}${V > 10 ? ', ...' : ''}]`,
          tone: 'emerald',
        },
        ...(V > 10
          ? [
              {
                label: `마지막 ${Math.min(8, V - 10)}개`,
                value: `[..., ${sim.vocab.slice(-Math.min(8, V - 10)).map((t) => `'${t}'`).join(', ')}]`,
                tone: 'default' as const,
              },
            ]
          : []),
      ],
    },
    vocabulary_: vocabInspector,
    'self.vocabulary_': { ...vocabInspector, name: 'self.vocabulary_' },
    'vectorizer.vocabulary_': { ...vocabInspector, name: 'vectorizer.vocabulary_' },
    vocab: { ...vocabInspector, name: 'vocab' },
    'self.n_features_in_': {
      name: 'self.n_features_in_',
      title: '고정 어휘 벡터 차원 수 (|V|)',
      typeTag: `int = ${V}`,
      summary: `모든 문서 행렬 D̂와 검색어 벡터 q̂의 열 개수입니다.`,
      rows: [{ label: '현재 차원', value: `${V}차원 (열 인덱스 0 ~ ${Math.max(0, V - 1)})`, tone: 'emerald' }],
    },

    // Step 1-2
    'self.df_': {
      name: 'self.df_',
      title: '단어별 문서 빈도 DF(t) 배열',
      typeTag: `ndarray (${V},) · float64`,
      summary: `각 단어가 Train 문서 ${N}건 중 몇 개 문서에 등장했는지 집계한 배열입니다 (문서 내 중복은 1회로 계산).`,
      rows: (() => {
        const multiDoc = sim.termStats.filter((s) => s.df >= 2).sort((a, b) => b.df - a.df);
        const singleDocCount = sim.termStats.filter((s) => s.df === 1).length;
        return [
          {
            label: '2개 이상 문서 등장',
            value:
              multiDoc.length > 0
                ? multiDoc.map((s) => `${s.term}(${s.index}): df=${s.df}`).join(', ')
                : '없음 (모든 단어 df=1)',
            tone: 'emerald',
          },
          {
            label: '1개 문서만 등장 (df=1)',
            value: `총 ${singleDocCount}개 단어 (고유 키워드 -> 최고 IDF 부여)`,
            tone: 'default',
          },
        ];
      })(),
    },
    'self.idf_': idfInspector,
    'vectorizer.idf_': { ...idfInspector, name: 'vectorizer.idf_' },
    idf_weights: { ...idfInspector, name: 'idf_weights' },
    'tfidf_transformer.idf_': { ...idfInspector, name: 'tfidf_transformer.idf_' },

    // Step 1-3
    X_counts: countsMatrixInspector('X_counts', `ndarray/CSR (${N}, ${V}) · float64`),
    counts: countsMatrixInspector('counts', `ndarray (${N}, ${V}) · float64`),
    X_raw_tfidf: rawMatrixInspector('X_raw_tfidf', `ndarray (${N}, ${V}) · float64`),
    X_raw_sparse: rawMatrixInspector('X_raw_sparse', `csr_matrix (${N}, ${V}) · nnz=${nonZeroCells}`),

    // Step 1-4
    norms: {
      name: 'norms',
      title: '문서별 Raw TF-IDF 벡터 L2 크기 ||d_i||₂',
      typeTag: `ndarray (${N}, 1) · float64`,
      summary: '각 문서 행의 원소 제곱합의 제곱근입니다. 이 값으로 행을 나누어 길이 1.0000 단위 벡터를 만듭니다.',
      rows: sim.documents.map((doc, i) => ({
        label: `norms[${i}] (${doc.label})`,
        value: `[${doc.rawNorm.toFixed(4)}] → 정규화 후 ||d̂||₂ = ${doc.normalizedNorm.toFixed(4)}`,
        tone: doc.rawNorm > 0 ? 'emerald' : 'rose',
      })),
    },
    D_hat: { ...docVectorsInspector, name: 'D_hat' },
    'self.doc_vectors': docVectorsInspector,

    // Vectorizer / Transformer Objects
    vectorizer: {
      name: 'vectorizer',
      title: '학습 완료된 TF-IDF Vectorizer 인스턴스',
      typeTag: isKo ? 'TfidfVectorizer (KO)' : 'CustomTfidfVectorizer (EN)',
      summary: `Phase 1에서 fit() 완료된 고정 인덱서입니다. 어휘 ${V}개와 Smooth IDF를 보유합니다.`,
      rows: [
        { label: '어휘 크기 |V|', value: `${V}개`, tone: 'emerald' },
        { label: '모드', value: isKo ? (isKoMorph ? '한국어 형태소 어근 추출' : '한국어 단순 공백 분리') : '영어 Regex + Stopwords(123)', tone: 'default' },
        { label: '정규화 규칙', value: 'Smooth IDF + Zero-safe L2 Norm', tone: 'sky' },
      ],
    },
    count_vec: {
      name: 'count_vec',
      title: 'scikit-learn CountVectorizer',
      typeTag: 'CountVectorizer',
      summary: `Train 문서 ${N}건을 (${N}, ${V}) 단어 빈도(TF) 희소 행렬로 변환하는 학습된 인스턴스입니다.`,
      rows: [
        { label: 'vocabulary_', value: `${V}개 고정 어휘`, tone: 'emerald' },
        { label: '출력 형태', value: `csr_matrix (${N}, ${V}), 비영 ${nonZeroCells}칸`, tone: 'default' },
      ],
    },
    raw_vectorizer: {
      name: 'raw_vectorizer',
      title: 'Raw TF-IDF 전용 TfidfVectorizer (norm=None)',
      typeTag: 'TfidfVectorizer(norm=None)',
      summary: 'L2 정규화 직전의 원시 X[d, t] = tf × idf 희소 행렬을 산출하는 설정입니다.',
      rows: [
        { label: '출력 형태', value: `csr_matrix (${N}, ${V}), nnz=${nonZeroCells}`, tone: 'emerald' },
        { label: 'norm 설정', value: 'None (정규화 미적용)', tone: 'amber' },
      ],
    },
    tfidf_transformer: {
      name: 'tfidf_transformer',
      title: 'scikit-learn TfidfTransformer',
      typeTag: 'TfidfTransformer(smooth_idf=True)',
      summary: 'TF 행렬로부터 Smooth IDF 가중치 벡터 idf_를 학습하고 적용하는 변환기입니다.',
      rows: [
        { label: 'idf_ 크기', value: `(${V},) float64`, tone: 'emerald' },
        { label: '수식', value: `ln((1 + ${N}) / (1 + df(t))) + 1`, tone: 'default' },
      ],
    },
    preprocessor: {
      name: 'preprocessor',
      title: 'TextPreprocessor 인스턴스',
      typeTag: 'TextPreprocessor',
      summary: '소문자화, 정규식 토큰 추출, 불용어 제거를 수행하는 전처리기입니다.',
      rows: [
        { label: '규칙', value: isKo ? (isKoMorph ? '형태소 어근 추출' : '공백 분리') : '(?u)\\b\\w\\w+\\b + a4-1-en-v1(123)', tone: 'emerald' },
      ],
    },
    'self.preprocessor': {
      name: 'self.preprocessor',
      title: '내장 TextPreprocessor 인스턴스',
      typeTag: 'TextPreprocessor',
      summary: 'CustomTfidfVectorizer 내부에 결합된 전처리기입니다. Train과 Query 모두 동일한 토큰화 규칙을 보장합니다.',
      rows: [
        { label: '규칙', value: isKo ? (isKoMorph ? '형태소 어근 추출' : '공백 분리') : '(?u)\\b\\w\\w+\\b + a4-1-en-v1(123)', tone: 'emerald' },
      ],
    },

    // Step 2-1
    analyzer: {
      name: 'analyzer',
      title: '학습된 전처리 파이프라인 함수',
      typeTag: 'Callable[[str], list[str]]',
      summary: 'Train 시 설정한 소문자화·정규식·불용어 규칙을 검색어에도 그대로 적용합니다.',
      rows: [
        {
          label: 'analyzer(query) 결과',
          value: sim.queryTokens.length > 0 ? `[${sim.queryTokens.map((t) => `'${t}'`).join(', ')}]` : '[]',
          tone: 'sky',
        },
      ],
    },
    query_tokens: {
      name: 'query_tokens',
      title: '전처리 완료된 검색어 토큰 목록',
      typeTag: `list[str] · ${sim.queryTokens.length}개`,
      summary: `검색어("${truncateText(activeQuery, 30)}")에서 불용어·1글자 토큰 제거 후 남은 토큰입니다.`,
      rows: [
        {
          label: '토큰 리스트',
          value: sim.queryTokens.length > 0 ? `[${sim.queryTokens.map((t) => `'${t}'`).join(', ')}]` : '[] (추출 토큰 없음)',
          tone: sim.queryTokens.length > 0 ? 'sky' : 'rose',
        },
        {
          label: '매칭 / OOV',
          value: `In-Vocab ${queryActiveByIdx.length}개 · OOV 제외 ${sim.queryOovTokens.length}개`,
          tone: 'default',
        },
      ],
    },
    in_vocab: {
      name: 'in_vocab',
      title: 'Train 어휘 사전에 매칭된 검색어 토큰',
      typeTag: `list[str] · ${queryActiveByIdx.length}개`,
      summary: '실제 벡터화(q̂)와 코사인 유사도 내적에 참여하는 유효 검색어 단어들입니다.',
      rows:
        queryActiveByIdx.length > 0
          ? queryActiveByIdx.map((q) => ({
              label: `'${q.term}'`,
              value: `열 인덱스 ${q.index} · Query TF=${q.tf} · 고정 IDF=${q.idf.toFixed(4)}`,
              tone: 'sky' as const,
            }))
          : [{ label: '상태', value: '[] — 매칭 단어 없음 (영벡터 발생)', tone: 'rose' }],
    },
    matched_indices: {
      name: 'matched_indices',
      title: '매칭된 고정 어휘 열 인덱스 리스트',
      typeTag: `list[int] · ${queryActiveByIdx.length}개`,
      summary: 'D̂ 행렬의 어느 열과 검색어 토큰이 맞물리는지 나타내는 열 인덱스입니다.',
      rows: [
        {
          label: '인덱스 배열',
          value: `[${queryActiveByIdx.map((q) => q.index).join(', ')}]`,
          tone: queryActiveByIdx.length > 0 ? 'sky' : 'rose',
        },
        {
          label: '대응 어휘',
          value:
            queryActiveByIdx.length > 0
              ? queryActiveByIdx.map((q) => `${q.index}→'${q.term}'`).join(', ')
              : '없음',
          tone: 'default',
        },
      ],
    },
    oov_tokens: {
      name: 'oov_tokens',
      title: '미등록어(Out-of-Vocabulary) 제외 토큰',
      typeTag: `list[str] · ${sim.queryOovTokens.length}개`,
      summary: 'Train 코퍼스에 한 번도 등장하지 않아 고정 어휘 사전(vocabulary_)에 없는 단어입니다.',
      rows: [
        {
          label: '제외 목록',
          value:
            sim.queryOovTokens.length > 0
              ? `[${sim.queryOovTokens.map((t) => `'${t}'`).join(', ')}]`
              : '[] (미등록어 없음)',
          tone: sim.queryOovTokens.length > 0 ? 'rose' : 'emerald',
        },
      ],
    },

    // Step 2-2
    q_counts: {
      name: 'q_counts',
      title: '검색어 TF 카운트 행 벡터',
      typeTag: `ndarray (1, ${V}) · float64`,
      summary: `어휘 ${V}개 중 검색어에 등장한 ${queryActiveByIdx.length}칸만 양수 빈도이고 나머지 ${queryZeroIndices.length}칸은 0.0입니다.`,
      rows: [
        ...queryActiveByIdx.map((q) => ({
          label: `인덱스 ${q.index} (${q.term})`,
          value: `TF = ${q.tf.toFixed(1)}`,
          tone: 'sky' as const,
        })),
        { label: '0.0 원소', value: formatZeroIndexSummary(queryZeroIndices), tone: 'muted' },
      ],
    },
    q_raw: {
      name: 'q_raw',
      title: '검색어 Raw TF-IDF 벡터 (q = tf × idf)',
      typeTag: `ndarray (1, ${V}) · float64`,
      summary: `L2 정규화 전 원시 가중치 벡터입니다. 현재 L2 노름 ||q||₂ = ${sim.queryRawNorm.toFixed(4)}.`,
      rows: [
        ...queryActiveByIdx.map((q) => ({
          label: `인덱스 ${q.index} (${q.term})`,
          value: `${q.raw.toFixed(4)}  (TF ${q.tf} × 고정 IDF ${q.idf.toFixed(4)})`,
          tone: 'sky' as const,
        })),
        { label: '0.0 원소', value: formatZeroIndexSummary(queryZeroIndices), tone: 'muted' },
      ],
    },
    q_norm: {
      name: 'q_norm',
      title: '검색어 Raw 벡터의 L2 노름 ||q||₂',
      typeTag: 'ndarray (1, 1) · float64',
      summary: 'q_raw 원소 제곱합의 제곱근 √(Σ q_t²)입니다. 0이면 나눗셈을 건너뛰어 영벡터를 유지합니다.',
      rows: [
        {
          label: '현재 값',
          value: `[[${sim.queryRawNorm.toFixed(6)}]]`,
          tone: sim.isQueryZeroVector ? 'rose' : 'sky',
        },
        {
          label: '정규화 결과',
          value: sim.isQueryZeroVector
            ? 'where=q_norm != 0 미충족 -> 영벡터 유지 (NaN 방지)'
            : `q_raw / ${sim.queryRawNorm.toFixed(4)} -> ||q̂||₂ = 1.0000`,
          tone: 'default',
        },
      ],
    },
    q_hat: queryVectorInspector('q_hat', `(1, ${V})`),
    query_vector: queryVectorInspector('query_vector', `(${V},)`),
    is_zero_vector: {
      name: 'is_zero_vector',
      title: '검색어 영벡터 여부 플래그',
      typeTag: `bool = ${sim.isQueryZeroVector ? 'True' : 'False'}`,
      summary: '비영 원소가 0개(nnz == 0)이면 True가 되어 안전하게 빈 검색 결과 []를 반환합니다.',
      rows: [
        {
          label: '판정 근거',
          value: `q_hat.nnz == ${queryActiveByIdx.length} → ${sim.isQueryZeroVector ? 'True (영벡터 예외)' : 'False (정상 검색)'}`,
          tone: sim.isQueryZeroVector ? 'rose' : 'emerald',
        },
      ],
    },

    // Step 2-3 & @ operator
    '@': dotProductOperatorInspector,
    scores: {
      name: 'scores',
      title: '문서별 코사인 유사도 점수 배열 (D̂ @ q̂)',
      typeTag: `ndarray (${N},) · float64`,
      summary: '인덱스 행렬 D̂의 각 행과 검색어 단위 벡터 q̂의 내적 결과(0.0 ~ 1.0)입니다.',
      rows: sim.documents.map((doc, i) => {
        const clamped = Math.max(0, Math.min(1, doc.cosineScore));
        const deg = clamped <= 1e-12 ? 90.0 : (Math.acos(clamped) * 180) / Math.PI;
        return {
          label: `scores[${i}] (${doc.label})`,
          value: `${doc.cosineScore.toFixed(4)}  (θ = ${deg.toFixed(1)}°${doc.cosineScore === 0 ? ', 직교' : ''})`,
          tone: doc.cosineScore > 0 ? 'emerald' : 'muted',
        };
      }),
    },
    candidates: {
      name: 'candidates',
      title: '유사도 > 0.0 인 후보 문서 인덱스',
      typeTag: `ndarray (${candidateDocIndices.length},) · int64`,
      summary: '코사인 유사도가 0.0(직교)인 문서를 제외하고 검색 결과 후보로 통과한 문서 행 번호입니다.',
      rows: [
        {
          label: '인덱스 배열',
          value: `[${candidateDocIndices.join(', ')}]`,
          tone: candidateDocIndices.length > 0 ? 'sky' : 'rose',
        },
        {
          label: '대응 문서',
          value:
            candidateDocIndices.length > 0
              ? candidateDocIndices.map((i) => `D${i + 1}(${rawScores[i].toFixed(4)})`).join(', ')
              : '없음 (빈 배열 [])',
          tone: 'default',
        },
      ],
    },
    order: {
      name: 'order',
      title: 'np.lexsort 결정론적 정렬 순열 인덱스',
      typeTag: `ndarray (${lexOrder.length},) · int64`,
      summary: '1차 키 -scores(유사도 내림차순), 2차 키 candidates(동점 시 문서 ID 오름차순) 정렬 순서입니다.',
      rows: [
        {
          label: '순열 배열',
          value: `[${lexOrder.join(', ')}]`,
          tone: 'sky',
        },
        {
          label: '적용 결과',
          value:
            topIndices.length > 0
              ? topIndices.map((i, r) => `#${r + 1} D${i + 1}(${rawScores[i].toFixed(4)})`).join(' → ')
              : '정렬 대상 없음',
          tone: 'emerald',
        },
      ],
    },
    top_indices: {
      name: 'top_indices',
      title: '최종 Top-K 문서 인덱스 순위',
      typeTag: `ndarray (${topIndices.length},) · int64`,
      summary: '사용자에게 반환되는 최종 문서 행 번호 순서입니다.',
      rows:
        topIndices.length > 0
          ? topIndices.map((i, r) => ({
              label: `#${r + 1} → 인덱스 ${i} (D${i + 1})`,
              value: `score ${rawScores[i].toFixed(4)} · "${truncateText(activeDocs[i] ?? '', 34)}"`,
              tone: r === 0 ? ('emerald' as const) : ('sky' as const),
            }))
          : [{ label: '결과', value: '[] (매칭 문서 0건)', tone: 'rose' }],
    },
    top_k_results: {
      name: 'top_k_results',
      title: '최종 반환 (점수, 문서ID) 튜플 리스트',
      typeTag: `list[tuple[float, int]] · ${topIndices.length}건`,
      summary: '검색 API가 최종 출력하는 (코사인 유사도, 문서 인덱스) 쌍의 목록입니다.',
      rows:
        topIndices.length > 0
          ? topIndices.map((i, r) => ({
              label: `[${r}] (${sim.documents[i]?.label})`,
              value: `(${rawScores[i].toFixed(4)}, ${i})`,
              tone: r === 0 ? ('emerald' as const) : ('sky' as const),
            }))
          : [{ label: '결과', value: '[] (검색 결과 없음)', tone: 'rose' }],
    },

    // Local Loop / Helper Variables
    raw_documents: {
      name: 'raw_documents',
      title: '입력 원문 이터러블 매개변수',
      typeTag: `Iterable[str] · ${N}건`,
      summary: 'count_matrix()에 전달되는 문서 컬렉션(Phase 1은 train_docs 5건, Phase 2는 [query] 1건)입니다.',
      rows: [{ label: '예시 (Phase 1)', value: `D1~D${N} (${N}건)`, tone: 'default' }],
    },
    docs: {
      name: 'docs',
      title: '리스트로 정규화된 입력 문서 목록',
      typeTag: `list[str] · len=${N}`,
      summary: '제너레이터 입력에서도 len(docs)로 행 크기를 안전하게 알기 위해 list()로 변환합니다.',
      rows: [{ label: 'docs[0]', value: `"${truncateText(activeDocs[0] ?? '', 44)}"`, tone: 'default' }],
    },
    doc: {
      name: 'doc',
      title: '순회 중인 단일 문서 문자열 (루프 변수)',
      typeTag: 'str',
      summary: '반복문에서 현재 처리 중인 1건의 원문 텍스트입니다.',
      rows: [{ label: '첫 번째 반복 값 (D1)', value: `"${truncateText(activeDocs[0] ?? '', 46)}"`, tone: 'default' }],
    },
    doc_tokens: {
      name: 'doc_tokens',
      title: '순회 중인 단일 문서의 토큰 리스트 (루프 변수)',
      typeTag: 'list[str]',
      summary: 'DF(t) 계산 루프에서 현재 문서의 토큰 목록을 가리킵니다.',
      rows: [
        {
          label: 'D1 예시',
          value: `[${firstDocTokens.map((t) => `'${t}'`).join(', ')}]`,
          tone: 'emerald',
        },
      ],
    },
    row: {
      name: 'row',
      title: '현재 문서의 행 인덱스 (루프 변수)',
      typeTag: `int (0 ~ ${Math.max(0, N - 1)})`,
      summary: `TF 행렬 counts[row, col]에서 몇 번째 문서(D1=0 .. D${N}=${N - 1})인지 나타냅니다.`,
      rows: [{ label: '범위', value: `0 (D1), 1 (D2), 2 (D3), 3 (D4), 4 (D5)`, tone: 'default' }],
    },
    col: {
      name: 'col',
      title: '어휘 사전에서 조회한 열 인덱스',
      typeTag: `int | None (0 ~ ${Math.max(0, V - 1)})`,
      summary: 'vocabulary_.get(token)의 반환값입니다. OOV 토큰이면 None이 되어 집계에서 건너뜁니다.',
      rows: [
        {
          label: '조회 예시',
          value: firstToken ? `'${firstToken}' → col = ${firstTokenIdx}` : '없음',
          tone: 'emerald',
        },
      ],
    },
    token: {
      name: 'token',
      title: '전처리/집계 중인 단일 단어 토큰',
      typeTag: 'str',
      summary: '정규식 또는 형태소 분석기로 추출되어 불용어 검사·사전 조회를 거치는 개별 토큰입니다.',
      rows: [
        {
          label: 'D1 첫 토큰 예시',
          value: firstToken ? `'${firstToken}' (열 인덱스 ${firstTokenIdx})` : '(없음)',
          tone: 'default',
        },
      ],
    },
    tok: {
      name: 'tok',
      title: '검색어 단일 토큰 (컴프리헨션 변수)',
      typeTag: 'str',
      summary: 'query_tokens를 순회하며 고정 어휘 포함 여부(In-Vocab vs OOV)를 판별하는 개별 토큰입니다.',
      rows: [
        {
          label: 'Query 첫 토큰 예시',
          value: sim.queryTokens[0] ? `'${sim.queryTokens[0]}'` : '(없음)',
          tone: 'sky',
        },
      ],
    },
    t: {
      name: 't',
      title: '단일 토큰 원소 (컴프리헨션 변수)',
      typeTag: 'str',
      summary: '문서 또는 검색어 토큰 목록을 순회하는 개별 단어 토큰입니다.',
      rows: [
        {
          label: '예시',
          value: firstToken ? `'${firstToken}' (열 인덱스 ${firstTokenIdx})` : '(없음)',
          tone: 'default',
        },
      ],
    },
    term: {
      name: 'term',
      title: '고유 어휘 단어 문자열 (루프 변수)',
      typeTag: 'str',
      summary: '어휘 사전 구축 및 DF 집계 시 문서 내 중복이 제거된 고유 단어입니다.',
      rows: [
        {
          label: '예시',
          value: firstToken ? `'${firstToken}' → index ${firstTokenIdx}` : '(없음)',
          tone: 'emerald',
        },
      ],
    },
    text: {
      name: 'text',
      title: '토크나이저 함수 입력 문자열',
      typeTag: 'str',
      summary: 'tokenize() 함수에 전달되는 단일 문서 또는 검색어 원문입니다.',
      rows: [{ label: '예시', value: `"${truncateText(activeDocs[0] ?? '', 44)}"`, tone: 'default' }],
    },
    pos_tokens: {
      name: 'pos_tokens',
      title: 'Okt 품사 태깅 결과 (단어, 품사) 리스트',
      typeTag: 'list[tuple[str, str]]',
      summary: 'okt.pos(text, norm=True, stem=True)가 반환하는 형태소 어근과 품사 쌍 목록입니다.',
      rows: [
        {
          label: 'D1 어근 추출 결과',
          value: `[${firstDocTokens.map((t) => `('${t}', 'Noun/Verb')`).slice(0, 4).join(', ')}...]`,
          tone: 'emerald',
        },
      ],
    },
    word: {
      name: 'word',
      title: '품사 태깅에서 추출된 형태소 어근',
      typeTag: 'str',
      summary: '조사·어미가 제거되고 기본형(stem=True)으로 정규화된 한국어 어근입니다.',
      rows: [{ label: '예시', value: firstToken ? `'${firstToken}'` : '(없음)', tone: 'emerald' }],
    },
    tag: {
      name: 'tag',
      title: '형태소 품사 태그',
      typeTag: 'str',
      summary: '내용어(Noun, Verb, Adjective, Alpha, Number)만 통과시키고 조사(Josa)·어미(Eomi)는 걸러냅니다.',
      rows: [{ label: '허용 태그', value: '{"Noun", "Verb", "Adjective", "Alpha", "Number"}', tone: 'default' }],
    },
    idx: {
      name: 'idx',
      title: '어휘 열 인덱스 번호',
      typeTag: `int (0 ~ ${Math.max(0, V - 1)})`,
      summary: 'enumerate(terms)가 순서대로 부여하는 고정 차원 인덱스입니다.',
      rows: [{ label: '범위', value: `0 .. ${Math.max(0, V - 1)} (총 ${V}차원)`, tone: 'default' }],
    },
    i: {
      name: 'i',
      title: '정수 인덱스 루프 변수',
      typeTag: 'int',
      summary: '어휘 열 번호(0..|V|-1) 또는 상위 문서 행 번호(0..4)를 순회합니다.',
      rows: [{ label: '예시', value: `top_k_results 순회 시 문서 ID: [${topIndices.join(', ')}]`, tone: 'default' }],
    },
  };
}
