/**
 * Verified empirical data sourced directly from the A4_1 repository:
 * - resources/stopwords_en.txt (a4-1-en-v1, 123 stopwords)
 * - artifacts/tfidf_verification.json
 * - artifacts/classifier_metrics.json
 * - artifacts/bonus_metrics.json
 * - docs/A4_1_mission_QnA.md
 */

export const GITHUB_REPO_URL = 'https://github.com/ntt65/A4_1';
export const QNA_DOC_URL =
  'https://github.com/ntt65/A4_1/blob/main/docs/A4_1_mission_QnA.md#a4_1-%EB%AF%B8%EC%85%98-%ED%95%99%EC%8A%B5-qa';
export const PPT_PDF_URL =
  '/assets/aistudio/NumPy_____________________________________________5cecffaa.pdf';

/** Exact 123 stopwords from resources/stopwords_en.txt (a4-1-en-v1) */
export const ENGLISH_STOPWORDS_LIST: readonly string[] = [
  'a', 'about', 'above', 'after', 'again', 'against', 'all', 'am', 'an', 'and',
  'any', 'are', 'as', 'at', 'be', 'because', 'been', 'before', 'being', 'below',
  'between', 'both', 'but', 'by', 'can', 'did', 'do', 'does', 'doing', 'down',
  'during', 'each', 'few', 'for', 'from', 'further', 'had', 'has', 'have', 'having',
  'he', 'her', 'here', 'hers', 'herself', 'him', 'himself', 'his', 'how', 'i',
  'if', 'in', 'into', 'is', 'it', 'its', 'itself', 'just', 'me', 'more',
  'most', 'my', 'myself', 'no', 'nor', 'not', 'now', 'of', 'off', 'on',
  'once', 'only', 'or', 'other', 'our', 'ours', 'ourselves', 'out', 'over', 'own',
  'same', 'she', 'should', 'so', 'some', 'such', 'than', 'that', 'the', 'their',
  'theirs', 'them', 'themselves', 'then', 'there', 'these', 'they', 'this', 'those', 'through',
  'to', 'too', 'under', 'until', 'up', 'very', 'was', 'we', 'were', 'what',
  'when', 'where', 'which', 'while', 'who', 'whom', 'why', 'with', 'you', 'your',
  'yours', 'yourself', 'yourselves',
] as const;

export const ENGLISH_STOPWORDS_SET = new Set<string>(ENGLISH_STOPWORDS_LIST);

/** Negation terms included in a4-1-en-v1 that cause semantic polarity loss (QnA Q4/Q5) */
export const NEGATION_STOPWORDS_SET = new Set<string>(['no', 'nor', 'not']);

export interface MetricHighlight {
  value: string;
  label: string;
  detail: string;
  accent: 'sky' | 'emerald';
}

export const HERO_METRICS: MetricHighlight[] = [
  {
    value: '92.48%',
    label: 'Test 분류 정확도 (Accuracy)',
    detail: '701 / 758건 정답 · Macro-F1 0.9253',
    accent: 'emerald',
  },
  {
    value: '2.33e-15',
    label: 'sklearn 대비 최대 오차',
    detail: 'Train 3,029×33,297 · 허용 기준 1e-6 통과',
    accent: 'sky',
  },
  {
    value: '0.33 ms',
    label: '역색인(Inverted Index) 검색 지연',
    detail: 'Dense 24.07ms → 0.33ms (약 73.3× 단축)',
    accent: 'emerald',
  },
  {
    value: '2.22e-16',
    label: 'BM25 수식 검증 최대 오차',
    detail: 'k1=1.5, b=0.75 · Toy 3건 독립 수식 대조',
    accent: 'sky',
  },
];

export interface QnAInsight {
  id: string;
  code: string;
  shortTitle: string;
  title: string;
  modulePath: string;
  summaryPoints: string[];
  formula?: string;
  formulaNote?: string;
  keyTakeaway: string;
  measuredFact: string;
  caveat?: string;
}

export const QNA_INSIGHTS: QnAInsight[] = [
  {
    id: 'q1',
    code: 'Q1',
    shortTitle: '토큰화 & 언어별 차이',
    title: '토큰화의 목적과 언어별 처리 방식 (영어 vs 한국어)',
    modulePath: 'src/preprocess.py',
    summaryPoints: [
      '토큰화는 텍스트를 집계 가능한 단위로 분할해 어휘 사전(Vocabulary)과 TF 행렬의 열을 구성하는 첫 단계입니다.',
      '영어는 소문자화 + 정규식 (?u)\\b\\w\\w+\\b 로 2글자 이상 단어를 추출합니다. 예: "Space, SATELLITE! a 3D_x" → ["space", "satellite", "3d_x"] ("a" 탈락, "3d_x" 유지).',
      '한국어 교착어는 공백 분리 시 "학교", "학교에", "학교에서"가 3개 별도 토큰으로 나뉘어 어휘가 팽창하고 OOV 비율이 증가합니다. 형태소 분석으로 공통 어근("학교")을 통합해야 합니다.',
    ],
    formula: 'tf(d, t) = Σ 1[u = t],   regex = r"(?u)\\b\\w\\w+\\b"',
    formulaNote: 'NumPy 직접 구현과 sklearn 검증에 동일한 callable analyzer를 전달해 전처리 차이를 완전히 제거',
    keyTakeaway:
      '토큰화(단어 추출)와 OOV 제외(학습 어휘에 없는 토큰 필터링)는 별도 단계이며, 언어 구조에 맞는 단위 설계가 어휘 크기와 검색 재현율을 좌우합니다.',
    measuredFact: '20 Newsgroups 4개 범주 3,787건(빈 본문 107건 제외) · Train 3,029건에서 고유 어휘 33,297개 추출',
  },
  {
    id: 'q2',
    code: 'Q2',
    shortTitle: 'Smooth TF-IDF 검증',
    title: 'TF, DF, Smooth IDF 정의와 sklearn 동치성 검증',
    modulePath: 'src/tfidf.py · verify_tfidf.py',
    summaryPoints: [
      'TF는 문서 내 단어 출현 빈도, DF는 해당 단어가 등장한 Train 문서 수, IDF는 흔한 단어의 가중치를 낮추는 역문서 빈도입니다.',
      'Smooth IDF는 ln((1 + N) / (1 + df)) + 1 로 분모를 안정화하고, 모든 문서에 등장하는 단어도 IDF = 1.0을 유지합니다.',
      '어휘 사전과 IDF는 오직 Train(3,029건)에서만 fit하고 Test(758건)와 질의에는 고정 적용해 데이터 누수(Data Leakage)를 방지했습니다.',
    ],
    formula: 'idf(t) = ln((1 + N) / (1 + df(t))) + 1,   X_{d,t} = tf(d,t) · idf(t)',
    formulaNote: 'sklearn 참조 설정: smooth_idf=True, sublinear_tf=False, norm="l2", dtype=float64',
    keyTakeaway:
      '로그 스케일은 희귀 단어의 가중치 폭주를 완화하며, 최종 행별 L2 정규화로 문서 길이에 무관한 비교 기반을 완성합니다.',
    measuredFact: 'Train 최대 오차 2.3315e-15 · Test 최대 오차 8.3267e-16 · 쿼리 5건 & IDF 오차 0.0 (기준 1e-6 통과)',
  },
  {
    id: 'q3',
    code: 'Q3',
    shortTitle: '코사인 유사도 & 영벡터',
    title: 'L2 정규화 내적 기반 코사인 유사도와 대규모 확장 병목',
    modulePath: 'src/search_engine.py',
    summaryPoints: [
      '문서 행렬 D와 질의 벡터 q를 모두 L2 단위 벡터(||x̂||₂ = 1)로 정규화하면, 코사인 유사도는 단일 행렬-벡터 내적(D @ q)으로 계산됩니다.',
      '빈 문자열이나 OOV 단어만으로 구성된 질의는 L2 노름이 0이므로 나눗셈 오류(NaN) 없이 영벡터를 유지하고 빈 결과를 반환합니다.',
      '백만 문서(N=10⁶, |V|=50,000) 환경에서 float64 Dense 행렬은 약 400GB(372.5GiB)와 O(N|V|) 전체 스캔이 필요해 희소 행렬과 역색인이 필수입니다.',
    ],
    formula: 'cos(x, q) = (x · q) / (||x||₂ · ||q||₂) = x̂ · q̂',
    formulaNote: '양수 점수만 필터링 후 점수 내림차순, 동점 시 Train 문서 ID 오름차순으로 결정적(Deterministic) 정렬',
    keyTakeaway:
      '코사인 유사도는 문서 길이 차이에 따른 벡터 크기 편향을 제거하고 순수한 단어 분포 방향의 유사성을 측정합니다.',
    measuredFact: '검색 반환 형식: (score, doc_id, 150자 스니펫) · 저장(pickle/npy+mmap) 전후 순위 100% 동치 검증',
  },
  {
    id: 'q4',
    code: 'Q4',
    shortTitle: 'BoW 한계 & 오분류',
    title: 'Bag of Words의 문맥·어순 손실과 실제 Test 오분류 5건',
    modulePath: 'src/classifier.py',
    summaryPoints: [
      'Unigram BoW는 단어 빈도만 집계하므로 "dog bites man"과 "man bites dog"이 완전히 동일한 TF-IDF 벡터를 생성합니다.',
      '"not good"에서 불용어 "not"이 제거되면 ["good"]만 남아 부정 의미가 반전되며, 다의어("사과": 과일/기업/용서)는 단일 차원에 중첩됩니다.',
      'LogisticRegression 선형 점수 차이 Δ = (b_ŷ − b_y) + Σ x_t(w_ŷ,t − w_y,t) 로 실제 오분류 5건(Test ID: 3, 5, 13, 19, 25)의 단어별 기여도를 분해했습니다.',
    ],
    formula: 'Δ = (b_ŷ − b_y) + Σ x_t (w_{ŷ,t} − w_{y,t})',
    formulaNote: '양수 기여(+)는 오판된 예측 클래스를, 음수 기여(−)는 실제 정답 클래스를 지지',
    keyTakeaway:
      '짧은 본문이나 이전 대화에 의존하는 게시글에서는 범용 단어와 모델 절편(Intercept)의 영향이 커져 오분류가 발생하며, n-gram 및 문맥 임베딩 비교가 필요합니다.',
    measuredFact: 'Test 758건 중 701건 정답 (Accuracy 92.4802%, Macro-F1 0.925329) · 오분류 57건 중 대표 5건 정밀 분석',
    caveat: '단순 Top-5 겹침 비율은 검색 품질 지표가 아니므로, 향후 정답셋 기반 Precision@5·nDCG@5 평가가 필요합니다.',
  },
  {
    id: 'q5',
    code: 'Q5',
    shortTitle: '전처리 설계 근거',
    title: '고정 불용어(a4-1-en-v1)와 전처리 기준의 트레이드오프',
    modulePath: 'src/preprocess.py · resources/stopwords_en.txt',
    summaryPoints: [
      '소문자화와 2글자 이상 정규식으로 표기 변동과 구두점 잡음을 줄이고, 123개 기능어 목록을 프로젝트 고정 파일(a4-1-en-v1)로 관리해 재현성을 보장했습니다.',
      '전처리(preprocess) · 벡터화(tfidf) · 검색(search_engine) · 분류(classifier) 모듈을 분리해 동일 표현을 재사용하고 단계별 검증을 가능하게 했습니다.',
      '2글자 미만 제거 규칙으로 프로그래밍 용어 "R", "C++"가 탈락할 수 있고, 불용어 내 부정어(no, nor, not) 제거로 감성·반박 문맥이 손실되는 한계를 명시했습니다.',
    ],
    formula: 'a4-1-en-v1 (123 words) · LF SHA-256 검증 고정',
    formulaNote: '데이터 로더는 헤더·푸터·인용문 제거, 이메일·전화번호 마스킹, 빈 본문 제외 후 층화 8:2 분할(random_state=42)',
    keyTakeaway:
      '전처리 규칙은 정답이 고정된 공식이 아니라 도메인 어휘 보존과 노이즈 제거 사이의 공학적 트레이드오프이며, 변경 전후를 동일 분할에서 정량 비교해야 합니다.',
    measuredFact: '회귀 테스트 59개 전체 통과 · 독립 노트북 28셀(코드 14셀) 새 커널 순차 실행 검증 완료',
    caveat: '불용어 목록에 no, nor, not 포함 — 시뮬레이터 Step 1에서 부정어 제거 시 실시간 경고로 확인 가능',
  },
  {
    id: 'bonus',
    code: 'Bonus',
    shortTitle: 'TF 변형 · BM25 · 역색인',
    title: '보너스 과제: TF 변형, BM25 포화 모델, 역색인 가속',
    modulePath: 'src/bonus/ (tf_variations · bm25 · inverted_index)',
    summaryPoints: [
      'TF 변형 비교: Raw(92.48%), Log(92.48%), Double Normalization(91.95%, 양수 빈도에만 0.5+0.5·tf/max(tf) 적용, 0 보존)의 분류 지표와 우주 쿼리 Top-5 겹침(1.0 / 0.6 / 0.4)을 비교했습니다.',
      'BM25(k1=1.5, b=0.75)는 반복 출현 단어의 TF 포화와 문서 길이 보정을 반영하며 Toy 3문서 독립 수식 대비 최대 오차 2.2204e-16을 검증했습니다.',
      '역색인(Inverted Index)은 쿼리 단어의 posting list만 순회해 Dense 행렬 스캔 대비 우주 쿼리 검색 시간을 24.0746ms → 0.3283ms(약 73.3배) 단축하고 Top-5 순위 100% 일치를 확인했습니다.',
    ],
    formula: 'BM25: IDF · [tf(k₁+1)] / [tf + k₁(1 − b + b·|d|/avgdl)]',
    formulaNote: '역색인 구축 시간 0.4633s · 7개 테스트 쿼리(빈 입력·OOV·반복어 포함) 최대 점수 오차 0.0',
    keyTakeaway:
      '동일한 점수·순위 정확도를 유지하면서도 자료구조(역색인)와 가중치 함수(BM25) 개선만으로 실서비스 수준의 검색 지연과 랭킹 정교화를 달성할 수 있습니다.',
    measuredFact: 'Dense 24.0746ms vs Inverted Index 0.3283ms (BLAS 2스레드, 3회 중앙값 기준)',
  },
];

export interface ConfusionClassMetric {
  name: string;
  shortName: string;
  precision: number;
  recall: number;
  f1: number;
  support: number;
}

export const CONFUSION_MATRIX: number[][] = [
  [179, 4, 8, 0],
  [4, 177, 10, 1],
  [5, 5, 178, 3],
  [1, 8, 8, 167],
];

export const CLASS_METRICS: ConfusionClassMetric[] = [
  { name: 'comp.graphics', shortName: 'graphics', precision: 0.9471, recall: 0.9372, f1: 0.9421, support: 191 },
  { name: 'rec.sport.baseball', shortName: 'baseball', precision: 0.9124, recall: 0.9219, f1: 0.9171, support: 192 },
  { name: 'sci.space', shortName: 'space', precision: 0.8725, recall: 0.9319, f1: 0.9013, support: 191 },
  { name: 'talk.politics.mideast', shortName: 'mideast', precision: 0.9766, recall: 0.9076, f1: 0.9408, support: 184 },
];

export interface MisclassifiedCase {
  testId: number;
  actual: string;
  predicted: string;
  interceptDiff: number;
  margin: number;
  keySignals: string;
  analysis: string;
}

export const MISCLASSIFIED_CASES: MisclassifiedCase[] = [
  {
    testId: 3,
    actual: 'talk.politics.mideast',
    predicted: 'sci.space',
    interceptDiff: 0.2461,
    margin: 0.0123,
    keySignals: 'palestinian (−0.3580) vs idea (+0.2409), stage (+0.0914), fit (+0.0788)',
    analysis: '짧은 제안 질문에서 정치 핵심어 기여보다 범용 단어 합과 절편(+0.2461)이 근소하게 우세해 오분류.',
  },
  {
    testId: 5,
    actual: 'comp.graphics',
    predicted: 'sci.space',
    interceptDiff: 0.1303,
    margin: 0.4278,
    keySignals: 'system (+0.1815), base (+0.0935)',
    analysis: '"9 x 6", "base 13" 등 짧은 참조 문장으로, 직접적 그래픽 어휘와 대화·문화적 문맥이 결여됨.',
  },
  {
    testId: 13,
    actual: 'comp.graphics',
    predicted: 'rec.sport.baseball',
    interceptDiff: 0.0532,
    margin: 0.2199,
    keySignals: 'compiler (−0.0895) vs 잔존 서명 토큰 (+0.2122), think (+0.1741)',
    analysis: '컴파일러·COBOL·Pascal 농담 글로, 기술어보다 서명 잔존 토큰과 일반 표현의 우연한 상관이 크게 작용.',
  },
  {
    testId: 19,
    actual: 'rec.sport.baseball',
    predicted: 'sci.space',
    interceptDiff: 0.0771,
    margin: 0.0233,
    keySignals: 'si (+0.1221), date (+0.0700)',
    analysis: '과거 잡지 기사 날짜를 묻는 짧은 질문으로 약어(SI)와 이전 스레드 맥락을 단어 빈도만으로 해석 불가.',
  },
  {
    testId: 25,
    actual: 'talk.politics.mideast',
    predicted: 'sci.space',
    interceptDiff: 0.2461,
    margin: 0.1136,
    keySignals: '단일 잔존 토큰 (−0.1325) vs 절편 차이 (+0.2461)',
    analysis: '짧은 반문에서 전처리 후 단 1개 토큰만 남아, 주제 어휘 희소성 때문에 절편 편향이 결과를 지배.',
  },
];

export const TF_VARIANTS_DATA = [
  {
    name: 'Raw Count (기준)',
    formula: 'tf(d, t)',
    accuracy: 92.4802,
    macroF1: 0.925329,
    spaceOverlap: 1.0,
  },
  {
    name: 'Log Normalization',
    formula: '1 + ln(tf)',
    accuracy: 92.4802,
    macroF1: 0.925139,
    spaceOverlap: 0.6,
  },
  {
    name: 'Double Normalization',
    formula: '0.5 + 0.5·(tf / max tf)',
    accuracy: 91.9525,
    macroF1: 0.919962,
    spaceOverlap: 0.4,
  },
];

export const INVERTED_INDEX_BENCHMARKS = [
  { query: 'space satellite launch orbit', denseMs: 24.0746, invertedMs: 0.3283, match: '100%' },
  { query: 'computer graphics rendering image', denseMs: 23.8274, invertedMs: 0.2628, match: '100%' },
  { query: 'baseball pitcher season game', denseMs: 23.2998, invertedMs: 0.2771, match: '100%' },
  { query: 'middle east peace politics', denseMs: 22.3223, invertedMs: 0.2381, match: '100%' },
  { query: 'space space satellite (반복어)', denseMs: 22.739, invertedMs: 0.2193, match: '100%' },
  { query: '"" / zzzzunseen (빈·OOV)', denseMs: 22.5622, invertedMs: 0.046, match: '100%' },
];
