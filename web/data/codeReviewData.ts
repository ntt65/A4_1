export type CodeReviewModuleId = 'm1' | 'm2' | 'm3' | 'm4' | 'bonus';

export interface CodeBlockSection {
  id: string;
  label: string;
  cellRef: string;
  filenameHint: string;
  code: string;
}

export interface MethodRoleRow {
  name: string;
  input: string;
  action: string;
  output: string;
  blockId: string;
  lineRange: [number, number];
}

export interface NumpyReviewPoint {
  id: string;
  title: string;
  idiom: string;
  summary: string;
  whyClean: string;
  blockId: string;
  lineRange: [number, number];
}

export interface VerificationAssertion {
  label: string;
  code: string;
  result: string;
}

export interface PipelineOverviewStep {
  step: string;
  moduleId: CodeReviewModuleId;
  component: string;
  role: string;
  shapeOrOutput: string;
}

export interface ToyMatrixTraceStep {
  step: number;
  title: string;
  expression: string;
  shape: string;
  explanation: string;
  matrixLines: string[];
}

export interface QueryPipelineTraceStep {
  step: number;
  title: string;
  call: string;
  shape: string;
  explanation: string;
  outputPreview: string[];
}

export interface MisclassifiedMarginRow {
  testDocId: number;
  actual: string;
  predicted: string;
  margin: number;
  interceptDiff: number;
  topPredFeature: string;
  topActualFeature: string;
}

export interface BonusQueryTimingRow {
  query: string;
  tfidfFullMs: number;
  tfidfInvMs: number;
  bm25FullMs: number;
  bm25InvMs: number;
  tfidfTop5: string;
  bm25Top5: string;
}

export interface CodeReviewModule {
  id: CodeReviewModuleId;
  shortLabel: string;
  title: string;
  subtitle: string;
  notebookRef: string;
  whyNumpyClean: string;
  shapeFlow: string[];
  blocks: CodeBlockSection[];
  methodRoles: MethodRoleRow[];
  numpyPoints: NumpyReviewPoint[];
  assertions: VerificationAssertion[];
}

export const PIPELINE_REVIEW_OVERVIEW: PipelineOverviewStep[] = [
  {
    step: '01',
    moduleId: 'm1',
    component: 'TextPreprocessor & clean_text',
    role: '이메일·전화번호 마스킹, 소문자화, 2글자 이상 정규식 토큰화, 123개 불용어 제거 및 8:2 층화 분할',
    shapeOrOutput: '3,894건 → 3,787건 (Train 3,029 / Test 758)',
  },
  {
    step: '02',
    moduleId: 'm2',
    component: 'CustomTfidfVectorizer',
    role: 'Train에서 어휘·DF·Smooth IDF를 한 번 학습(fit)하고, Raw TF 행렬에 브로드캐스팅 곱셈과 Zero-safe L2 정규화 적용',
    shapeOrOutput: 'X_train (3029, 33297), X_test (758, 33297) float64',
  },
  {
    step: '03',
    moduleId: 'm3',
    component: 'SearchEngine & rank_scores',
    role: '단위 벡터 내적(D @ q)으로 코사인 유사도를 일괄 계산하고, np.partition·np.lexsort로 동점자 보존 Top-K 추출 및 mmap 재로딩',
    shapeOrOutput: '(3029, 33297) @ (33297,) → (3029,) → Top-5',
  },
  {
    step: '04',
    moduleId: 'm4',
    component: 'LogisticRegression & 결정 마진 분해',
    role: 'CSR 희소 행렬과 BLAS 스레드 제한(limits=2)으로 4클래스 분류 학습 및 오분류 5건의 단어별 결정 마진 기여도 분해',
    shapeOrOutput: 'Accuracy 92.48% (701/758) · Macro-F1 0.9253',
  },
  {
    step: '05',
    moduleId: 'bonus',
    component: 'BonusTf · BonusBM25 · BonusTfidfInverted',
    role: 'Raw/Log/Double TF 변형(128행 CSR 청킹), Okapi BM25 포화·길이 보정, 포스팅 역색인으로 193×/39× 검색 가속 및 0.0 오차 동치성 입증',
    shapeOrOutput: 'TF-IDF 24.91→0.13ms · BM25 2.04→0.05ms (7/7 일치)',
  },
];

export const TOY_TFIDF_TRACE_STEPS: ToyMatrixTraceStep[] = [
  {
    step: 1,
    title: 'Raw TF 행렬 생성 (count_matrix)',
    expression: 'tf = np.array([[1.0, 1.0], [0.0, 2.0]])',
    shape: '(2, 2) float64',
    explanation:
      '문서 2개와 어휘 2개(예: 단어0, 단어1)로 구성된 최소 행렬입니다. 문서 0에는 단어0·단어1이 1회씩, 문서 1에는 단어1만 2회 등장합니다.',
    matrixLines: [
      'doc 0: [ 1.0,  1.0 ]',
      'doc 1: [ 0.0,  2.0 ]',
    ],
  },
  {
    step: 2,
    title: '문서 빈도(DF)와 Smooth IDF 학습 (fit)',
    expression: 'idf = np.log((1.0 + N) / (1.0 + df)) + 1.0',
    shape: 'df: (2,) → idf: (2,)',
    explanation:
      '단어0은 1개 문서에만 등장(df=1)하므로 ln(3/2)+1 ≈ 1.4055로 높은 가중치를 받고, 단어1은 모든 문서에 등장(df=2)하므로 ln(3/3)+1 = 1.0이 됩니다.',
    matrixLines: [
      'df  = [ 1.0,        2.0 ]',
      'idf = [ 1.40546511, 1.0 ]',
    ],
  },
  {
    step: 3,
    title: '브로드캐스팅 곱셈 (weighted *= idf)',
    expression: 'x = tf * idf   # (2, 2) * (2,)',
    shape: '(2, 2) float64',
    explanation:
      '1차원 벡터 idf (2,)가 각 문서 행에 자동으로 맞춰져 열(단어) 단위로 제자리 곱셈됩니다. 이중 for 루프 없이 벡터 연산 1줄로 끝납니다.',
    matrixLines: [
      'doc 0: [ 1.0 × 1.4055,  1.0 × 1.0 ] = [ 1.40546511, 1.0 ]',
      'doc 1: [ 0.0 × 1.4055,  2.0 × 1.0 ] = [ 0.00000000, 2.0 ]',
    ],
  },
  {
    step: 4,
    title: '행별 L2 노름 계산 (keepdims=True)',
    expression: 'norms = np.linalg.norm(x, axis=1, keepdims=True)',
    shape: '(2, 1) float64',
    explanation:
      'keepdims=True를 지정해 결과를 (2,)가 아닌 (2, 1) 열벡터로 유지합니다. 덕분에 다음 단계 나눗셈에서 각 행이 정확히 자기 행의 길이로만 나뉩니다.',
    matrixLines: [
      'doc 0 norm: sqrt(1.4055² + 1.0²) = [ 1.72491513 ]',
      'doc 1 norm: sqrt(0.0²    + 2.0²) = [ 2.00000000 ]',
    ],
  },
  {
    step: 5,
    title: 'Zero-safe L2 정규화 (np.divide + where)',
    expression: 'np.divide(x, norms, out=x, where=norms != 0)',
    shape: '(2, 2) 단위 벡터 행렬',
    explanation:
      '노름이 0이 아닌 행만 제자리에서 나누어 길이를 1로 맞춥니다. OOV/빈 문서처럼 노름이 0인 행은 나눗셈을 건너뛰어 NaN이나 ZeroDivisionError를 원천 차단합니다.',
    matrixLines: [
      'doc 0: [ 0.81480247, 0.57973867 ]   # ‖d0‖₂ = 1.0',
      'doc 1: [ 0.00000000, 1.00000000 ]   # ‖d1‖₂ = 1.0',
    ],
  },
];

export const QUERY_PIPELINE_TRACE_STEPS: QueryPipelineTraceStep[] = [
  {
    step: 1,
    title: '질의 텍스트 전처리 및 토큰화',
    call: 'preprocessor.tokenize("space satellite launch orbit")',
    shape: 'str → list[str] (4 tokens)',
    explanation:
      '검색 질의도 학습 문서와 완전히 동일한 TextPreprocessor.tokenize()를 통과합니다. 소문자화·2글자 이상 정규식 추출·123개 불용어 제거 규칙이 일치해야 어휘 열이 어긋나지 않습니다.',
    outputPreview: [
      'query  = "space satellite launch orbit"',
      'tokens = ["space", "satellite", "launch", "orbit"]',
    ],
  },
  {
    step: 2,
    title: '학습된 어휘·IDF로 1차원 단위 벡터 변환',
    call: 'query_vector = self.vectorizer.transform([query])[0]',
    shape: '(1, 33297) → (33297,) float64',
    explanation:
      'transform()은 문서 목록을 받으므로 [query]로 감싸 (1, 33297) 행렬을 만든 뒤 [0]으로 1차원 벡터 (33297,)을 꺼냅니다. fit()은 호출하지 않으며 학습된 IDF와 L2 정규화를 그대로 적용합니다.',
    outputPreview: [
      'non-zero terms: 4 / 33,297  (OOV 0건)',
      'L2 norm ‖q‖₂  : 1.0000000000000000',
    ],
  },
  {
    step: 3,
    title: '행렬-벡터 내적 1줄로 3,029건 코사인 유사도 계산',
    call: 'scores = self.doc_vectors @ query_vector',
    shape: '(3029, 33297) @ (33297,) → (3029,)',
    explanation:
      '문서 벡터(D)와 질의 벡터(q) 모두 L2 정규화된 단위 벡터이므로 cos(d, q) = (d·q)/(‖d‖‖q‖) = d·q입니다. NumPy의 @ 연산자가 BLAS로 3,029개 내적을 한 번에 계산합니다.',
    outputPreview: [
      'scores.shape     : (3029,)',
      'positive matches : scores > 0 문서만 후보로 유지',
    ],
  },
  {
    step: 4,
    title: '양수 필터링 → 부분 선택(partition) → 동점자 보존 정렬(lexsort)',
    call: 'indices = rank_scores(scores, top_k=5)',
    shape: '(3029,) → Top-5 int64 indices',
    explanation:
      '양수 점수만 np.flatnonzero로 추린 뒤, np.partition으로 Top-K 경계값을 O(N)에 찾고 경계 동점자까지 살린 다음 np.lexsort((candidates, -scores[candidates]))로 점수 내림차순·문서 ID 오름차순으로 결정적 Top-5를 반환합니다.',
    outputPreview: [
      '1. score=0.473707 | doc_id=1934 | class=sci.space',
      '2. score=0.307632 | doc_id=2609 | class=sci.space',
      '3. score=0.295450 | doc_id=755  | class=sci.space',
      '4. score=0.293170 | doc_id=2145 | class=sci.space',
      '5. score=0.270146 | doc_id=1725 | class=sci.space',
    ],
  },
];

export const MISCLASSIFIED_MARGIN_ROWS: MisclassifiedMarginRow[] = [
  {
    testDocId: 3,
    actual: 'talk.politics.mideast',
    predicted: 'sci.space',
    margin: 0.012344,
    interceptDiff: 0.246082,
    topPredFeature: '#15423 (+0.2409)',
    topActualFeature: '#22063 (-0.3580)',
  },
  {
    testDocId: 5,
    actual: 'comp.graphics',
    predicted: 'sci.space',
    margin: 0.427756,
    interceptDiff: 0.130285,
    topPredFeature: '#29280 (+0.1815)',
    topActualFeature: '#24200 (-0.1163)',
  },
  {
    testDocId: 13,
    actual: 'comp.graphics',
    predicted: 'rec.sport.baseball',
    margin: 0.219869,
    interceptDiff: 0.053201,
    topPredFeature: '#28484 (+0.2122)',
    topActualFeature: '#22220 (-0.0931)',
  },
  {
    testDocId: 19,
    actual: 'rec.sport.baseball',
    predicted: 'sci.space',
    margin: 0.023301,
    interceptDiff: 0.077084,
    topPredFeature: '#27226 (+0.1221)',
    topActualFeature: '#19898 (-0.1187)',
  },
  {
    testDocId: 25,
    actual: 'talk.politics.mideast',
    predicted: 'sci.space',
    margin: 0.113597,
    interceptDiff: 0.246082,
    topPredFeature: '없음 (절편 차 우세)',
    topActualFeature: '#28737 (-0.1325)',
  },
];

export const BONUS_QUERY_TIMING_ROWS: BonusQueryTimingRow[] = [
  {
    query: 'space satellite launch orbit',
    tfidfFullMs: 24.9063,
    tfidfInvMs: 0.1289,
    bm25FullMs: 2.0387,
    bm25InvMs: 0.0522,
    tfidfTop5: '[1934, 2609, 755, 2145, 1725]',
    bm25Top5: '[755, 1934, 1725, 186, 3027]',
  },
  {
    query: 'computer graphics rendering image',
    tfidfFullMs: 24.0112,
    tfidfInvMs: 0.1234,
    bm25FullMs: 1.5661,
    bm25InvMs: 0.0693,
    tfidfTop5: '[2876, 2389, 1315, 2515, 884]',
    bm25Top5: '[2389, 2697, 1722, 2065, 1107]',
  },
  {
    query: 'baseball pitcher season game',
    tfidfFullMs: 25.6119,
    tfidfInvMs: 0.1245,
    bm25FullMs: 1.3742,
    bm25InvMs: 0.0540,
    tfidfTop5: '[7, 2549, 701, 2398, 621]',
    bm25Top5: '[955, 1663, 784, 852, 701]',
  },
  {
    query: 'middle east peace politics',
    tfidfFullMs: 26.0692,
    tfidfInvMs: 0.1321,
    bm25FullMs: 1.7332,
    bm25InvMs: 0.0839,
    tfidfTop5: '[565, 2670, 1208, 2698, 171]',
    bm25Top5: '[565, 2698, 2010, 2327, 482]',
  },
  {
    query: '"" (빈 질의)',
    tfidfFullMs: 25.4492,
    tfidfInvMs: 0.0358,
    bm25FullMs: 0.0073,
    bm25InvMs: 0.0070,
    tfidfTop5: '[]',
    bm25Top5: '[]',
  },
  {
    query: 'zzzzunseenquerytoken (OOV)',
    tfidfFullMs: 26.1477,
    tfidfInvMs: 0.0345,
    bm25FullMs: 0.0071,
    bm25InvMs: 0.0069,
    tfidfTop5: '[]',
    bm25Top5: '[]',
  },
  {
    query: 'space space satellite (중복 질의어)',
    tfidfFullMs: 26.4299,
    tfidfInvMs: 0.1862,
    bm25FullMs: 1.2676,
    bm25InvMs: 0.0378,
    tfidfTop5: '[2580, 2087, 2993, 1934, 123]',
    bm25Top5: '[2993, 240, 2495, 1800, 1700]',
  },
];

export const CODE_REVIEW_MODULES: CodeReviewModule[] = [
  {
    id: 'm1',
    shortLabel: 'M1 전처리·분할',
    title: 'M1 · 텍스트 전처리, 개인정보 마스킹 및 8:2 층화 분할',
    subtitle:
      '학습 문서·평가 문서·검색 질의가 완전히 동일한 토큰화 규칙과 고정 123개 불용어를 공유하도록 단일 클래스로 봉인한 전처리 계층입니다.',
    notebookRef: 'A4_1_mission.ipynb · Cell 04 & Cell 06',
    whyNumpyClean:
      '전처리 규칙과 SHA-256 고정 불용어 집합(set, O(1) 조회)을 TextPreprocessor 한 곳에 모으면, 이후 NumPy 행렬화(M2)와 검색 질의(M3)에서 어휘 열 불일치 버그가 원천 차단됩니다.',
    shapeFlow: [
      '원본 3,894건',
      'clean_text() 마스킹',
      '공백 문서 107건 제거 → 3,787건',
      'Stratified 8:2 → Train 3,029 / Test 758',
    ],
    blocks: [
      {
        id: 'm1-preprocess',
        label: 'TextPreprocessor & clean_text',
        cellRef: 'Cell 04',
        filenameHint: 'TextPreprocessor + PII Masking',
        code: `import hashlib
import re

# 프로젝트 고정 영어 불용어 123개 (SHA-256으로 무결성 검증)
STOPWORDS = frozenset(STOPWORDS_TEXT.split())
STOPWORDS_SHA256 = hashlib.sha256((STOPWORDS_TEXT.rstrip() + "\\n").encode("utf-8")).hexdigest()
assert len(STOPWORDS) == 123
assert STOPWORDS_SHA256 == "566c5909c1523a651dc2691ff0fa4fddabcc2d047daceccd2f4b962789af313d"

class TextPreprocessor:
    """소문자화 → 정규식 토큰화 → 불용어 제거를 수행하는 텍스트 전처리기.

    벡터라이저(fit·transform)와 검색 질의가 같은 tokenize()를 공유해야
    Train·Test·질의의 어휘 열이 일치합니다.
    """

    def __init__(self, stopwords=None):
        """불용어 집합과 2글자 이상 단어 추출 정규식을 초기화합니다."""
        self.stopwords = set(STOPWORDS if stopwords is None else stopwords)  # 미지정 시 고정 불용어 123개 사용
        self.token_pattern = re.compile(r"(?u)\\b\\w\\w+\\b")  # 2글자 이상 Unicode 단어(숫자·밑줄 포함)만 매칭

    def tokenize(self, text):
        """입력 문자열을 소문자로 변환해 토큰화한 뒤 불용어를 제외한 토큰 리스트를 반환합니다."""
        return [  # 리스트 컴프리헨션으로 토큰 필터링
            token for token in self.token_pattern.findall(text.lower())  # 소문자화 후 정규식으로 단어 추출
            if token not in self.stopwords  # 불용어 집합(set, O(1) 조회)에 없는 토큰만 유지
        ]

# 개인정보 마스킹용 이메일·전화번호 정규식 패턴
EMAIL_PATTERN = re.compile(r"[\\w.+-]+@[\\w-]+(?:\\.[\\w-]+)+")
PHONE_PATTERN = re.compile(
    r"(?<!\\w)(?:\\+?\\d{1,3}[- .]?)?(?:\\(?\\d{2,4}\\)?[- .]?)?\\d{3}[- .]?\\d{4}(?!\\w)"
)

def clean_text(text):
    """문서 내 이메일과 전화번호 패턴을 각각 [EMAIL], [PHONE] 플레이스홀더로 마스킹합니다."""
    return PHONE_PATTERN.sub("[PHONE]", EMAIL_PATTERN.sub("[EMAIL]", text))  # 이메일 먼저 치환 후 전화번호 치환`,
      },
      {
        id: 'm1-split',
        label: '데이터셋 로드 & 층화 분할',
        cellRef: 'Cell 06',
        filenameHint: '20 Newsgroups 4-Class Split',
        code: `from sklearn.datasets import fetch_20newsgroups
from sklearn.model_selection import train_test_split

CATEGORIES = [
    "comp.graphics",
    "rec.sport.baseball",
    "sci.space",
    "talk.politics.mideast",
]

# headers·footers·quotes 제거로 헤더 메타데이터 누수 방지
dataset = fetch_20newsgroups(
    subset="all",
    categories=CATEGORIES,
    remove=("headers", "footers", "quotes"),
)

cleaned_docs, cleaned_labels = [], []
for text, label in zip(dataset.data, dataset.target):
    masked = clean_text(text)  # 이메일·전화번호 패턴 마스킹
    if masked.strip():  # 헤더/인용 제거 후 비어 버린 문서 107건 제외
        cleaned_docs.append(masked)
        cleaned_labels.append(int(label))

# 클래스 비율을 유지하는 층화 8:2 분할 (random_state=42 고정)
train_docs, test_docs, y_train, y_test = train_test_split(
    cleaned_docs,
    np.asarray(cleaned_labels, dtype=np.int64),
    test_size=0.2,
    random_state=42,
    stratify=cleaned_labels,
)`,
      },
    ],
    methodRoles: [
      {
        name: 'TextPreprocessor.__init__',
        input: 'stopwords=None',
        action: '고정 불용어 123개 set 생성 및 2글자 이상 정규식 패턴 컴파일',
        output: '인스턴스 초기화 (O(1) set 조회)',
        blockId: 'm1-preprocess',
        lineRange: [17, 20],
      },
      {
        name: 'TextPreprocessor.tokenize',
        input: 'text: str',
        action: '소문자화 → (?u)\\b\\w\\w+\\b 추출 → 불용어 제외 필터링',
        output: 'list[str] 토큰 시퀀스',
        blockId: 'm1-preprocess',
        lineRange: [22, 27],
      },
      {
        name: 'clean_text',
        input: 'text: str',
        action: '이메일 주소를 [EMAIL]로 먼저 치환한 뒤 전화번호를 [PHONE]으로 마스킹',
        output: 'PII 마스킹된 문자열',
        blockId: 'm1-preprocess',
        lineRange: [35, 37],
      },
      {
        name: 'train_test_split (stratify)',
        input: '3,787 정제 문서 & 라벨',
        action: 'SEED=42로 4개 카테고리 비율을 동일하게 유지하며 8:2 분할',
        output: 'Train 3,029 / Test 758 (np.int64)',
        blockId: 'm1-split',
        lineRange: [25, 32],
      },
    ],
    numpyPoints: [
      {
        id: 'm1-regex',
        title: 'sklearn 기본 토큰 규칙과 완전 일치하는 정규식',
        idiom: 're.compile(r"(?u)\\b\\w\\w+\\b")',
        summary: '2글자 이상 Unicode 단어만 추출해 1글자 노이즈와 기호를 제거하면서 숫자+문자 토큰(3d_x 등)은 보존합니다.',
        whyClean: 'scikit-learn TfidfVectorizer 기본 token_pattern과 정확히 맞춰 두었기 때문에 M2에서 10⁻¹⁵ 수준 수치 동치성 검증이 가능해집니다.',
        blockId: 'm1-preprocess',
        lineRange: [19, 20],
      },
      {
        id: 'm1-sha',
        title: 'SHA-256 체크섬으로 불용어 사전 변경 감지',
        idiom: 'hashlib.sha256(...).hexdigest()',
        summary: '123개 불용어 목록의 해시값을 코드 시작 시 assert로 검증합니다.',
        whyClean: '불용어 1개만 달라져도 어휘 차원(|V|=33,297)과 IDF가 전부 바뀌므로 재현성 기준점을 코드 레벨에서 못 박아 둡니다.',
        blockId: 'm1-preprocess',
        lineRange: [5, 8],
      },
      {
        id: 'm1-leakage',
        title: '헤더·인용 제거 + 빈 문서 필터링 후 층화 분할',
        idiom: 'remove=("headers", "footers", "quotes")',
        summary: '뉴스그룹 헤더(이메일 도메인·게시판명) 누수를 제거하고, 본문이 빈 107건을 제거한 뒤 8:2 층화 분할합니다.',
        whyClean: '분류기가 헤더 단서를 외우는 가짜 고성능을 방지하고, Train/Test 간 원문 겹침 0건과 잔여 이메일·전화번호 0건을 보장합니다.',
        blockId: 'm1-split',
        lineRange: [12, 32],
      },
    ],
    assertions: [
      {
        label: '불용어 개수 & SHA-256 고정',
        code: 'assert len(STOPWORDS) == 123 and STOPWORDS_SHA256 == "566c5909...313d"',
        result: 'PASS (123개 일치)',
      },
      {
        label: '일반 문장 / 불용어 / 1글자 토큰화 검증',
        code: 'tokenize("The GRAPHICS system and orbit.") == ["graphics", "system", "orbit"]',
        result: 'PASS ("the and"→[], "C C++"→[])',
      },
      {
        label: '정제·분할 무결성 & PII 잔여 검사',
        code: 'Train 3,029 / Test 758, 중복 원문 0건, 잔여 이메일·전화번호 0건',
        result: 'PASS (빈 문서 107건 제외)',
      },
    ],
  },
  {
    id: 'm2',
    shortLabel: 'M2 TF-IDF 벡터화',
    title: 'M2 · NumPy 기반 CustomTfidfVectorizer (Raw TF · Smooth IDF · Zero-safe L2)',
    subtitle:
      '신경망 대신 NumPy float64 행렬 연산만으로 구현한 통계 기반 희소 벡터라이저입니다. fit() → count_matrix() → transform() 3단계가 깔끔하게 분리되어 있습니다.',
    notebookRef: 'A4_1_mission.ipynb · Cell 08 & Cell 10',
    whyNumpyClean:
      'fit()에서 단어별 고정 가중치(vocabulary_, df_, idf_)를 한 번만 학습해 두고, transform()은 브로드캐스팅 곱셈(*=)과 keepdims=True, where=norms != 0 세 줄로 TF×IDF와 Zero-safe L2 정규화를 루프 없이 끝냅니다.',
    shapeFlow: [
      'raw_documents (N)',
      'count_matrix() → (N, 33297)',
      'weighted *= idf_ (33297,)',
      'norms (N, 1) → np.divide(..., where=norms!=0)',
    ],
    blocks: [
      {
        id: 'm2-vectorizer',
        label: 'CustomTfidfVectorizer 전체 코드',
        cellRef: 'Cell 08',
        filenameHint: 'CustomTfidfVectorizer (NumPy float64)',
        code: `import numpy as np  # 수치 행렬 연산을 위한 NumPy 임포트

class CustomTfidfVectorizer:
    """NumPy 기반으로 Raw TF, Smooth IDF, Zero-safe L2 정규화를 수행하는 TF-IDF 벡터라이저."""

    def __init__(self, preprocessor=None):
        """전처리기와 어휘 사전, DF/IDF 등 학습 상태 변수를 초기화합니다."""
        self.preprocessor = preprocessor if preprocessor is not None else TextPreprocessor()  # 미지정 시 기본 전처리기 사용
        self.vocabulary_ = {}  # 단어와 열 인덱스 매핑 사전
        self.idf_ = np.array([], dtype=np.float64)  # 단어별 Smooth IDF 가중치 배열
        self.df_ = np.array([], dtype=np.float64)  # 단어별 문서 빈도(DF) 배열
        self.n_features_in_ = 0  # 학습된 전체 어휘 차원 수

    def fit(self, raw_documents):
        """학습 문서 집합으로부터 어휘 사전, 문서 빈도(DF), Smooth IDF를 학습합니다."""
        docs = list(raw_documents)  # 이터레이터 재사용을 위해 리스트로 변환
        tokens = [self.preprocessor.tokenize(doc) for doc in docs]  # 모든 문서를 토큰 리스트로 변환
        terms = sorted({term for doc in tokens for term in doc})  # 고유 단어를 추출해 알파벳 순 정렬
        if not terms:  # 어휘가 하나도 없는 경우 확인
            raise ValueError("Cannot fit an empty vocabulary")  # 빈 어휘 사전 학습 방지
        self.vocabulary_ = {term: i for i, term in enumerate(terms)}  # 정렬된 단어에 0부터 열 인덱스 부여
        self.n_features_in_ = len(terms)  # 어휘 차원 수 저장
        self.df_ = np.zeros(len(terms), dtype=np.float64)  # DF 배열을 0.0으로 초기화
        for doc in tokens:  # 각 문서의 토큰 리스트 순회
            for term in set(doc):  # 문서 내 중복을 제거해 등장 여부만 카운트
                self.df_[self.vocabulary_[term]] += 1  # 해당 단어의 문서 빈도 +1
        self.idf_ = np.log((1.0 + len(docs)) / (1.0 + self.df_)) + 1.0  # Smooth IDF 공식 계산
        return self  # 메서드 체이닝을 위해 자기 자신 반환

    def count_matrix(self, raw_documents):
        """고정된 어휘 사전을 기준으로 입력 문서들의 Raw TF(단어 출현 빈도) 행렬을 생성합니다."""
        if not self.vocabulary_:  # fit() 호출 전 실행 여부 검사
            raise ValueError("Fit before transform")  # 미학습 상태에서 변환 시도 시 예외 발생
        docs = list(raw_documents)  # 입력 문서를 리스트로 변환
        counts = np.zeros((len(docs), self.n_features_in_), dtype=np.float64)  # (문서 수, 어휘 수) 크기의 0 행렬 생성
        for row, doc in enumerate(docs):  # 문서 인덱스(행)와 원문 순회
            for token in self.preprocessor.tokenize(doc):  # 문서를 토큰화하여 각 단어 순회
                column = self.vocabulary_.get(token)  # 학습된 어휘 사전에서 열 인덱스 조회
                if column is not None:  # 사전에 없는 OOV(미등록어)는 제외
                    counts[row, column] += 1.0  # 해당 (문서, 단어) 위치 빈도 +1
        return counts  # Raw TF 행렬 반환

    def transform(self, raw_documents):
        """문서 집합에 Smooth IDF 가중치와 Zero-safe L2 정규화를 적용해 TF-IDF 행렬을 반환합니다."""
        weighted = self.count_matrix(raw_documents)  # Raw TF 행렬 생성
        weighted *= self.idf_  # 브로드캐스팅으로 제자리(in-place) TF * IDF 계산
        norms = np.linalg.norm(weighted, axis=1, keepdims=True)  # 각 문서(행) 벡터의 L2 노름 계산
        np.divide(weighted, norms, out=weighted, where=norms != 0)  # 노름이 0이 아닌 행만 자신의 길이로 나눔
        return weighted  # 최종 L2 정규화된 TF-IDF 행렬 반환

    def fit_transform(self, raw_documents):
        """어휘·IDF 학습(fit)과 TF-IDF 행렬 변환(transform)을 한 번에 수행합니다."""
        docs = list(raw_documents)  # 입력 소모를 막기 위해 리스트로 한 번만 변환
        return self.fit(docs).transform(docs)  # 학습 후 바로 변환 결과 반환`,
      },
      {
        id: 'm2-parity',
        label: 'sklearn 수치 동치성 검증',
        cellRef: 'Cell 10',
        filenameHint: 'Train/Test/Query Parity Check',
        code: `from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = CustomTfidfVectorizer(preprocessor)
X_train = vectorizer.fit_transform(train_docs)  # Train 기준 어휘·IDF 학습 + 변환
X_test = vectorizer.transform(test_docs)  # Train 어휘·IDF 고정 적용 (데이터 누수 방지)

# scikit-learn 참조 모델과 동일 설정(smooth_idf=True, norm="l2", sublinear_tf=False)
reference = TfidfVectorizer(
    lowercase=True,
    token_pattern=r"(?u)\\b\\w\\w+\\b",
    stop_words=sorted(STOPWORDS),
    smooth_idf=True,
    norm="l2",
    sublinear_tf=False,
    dtype=np.float64,
)
ref_train = reference.fit_transform(train_docs)
ref_test = reference.transform(test_docs)

assert vectorizer.vocabulary_ == reference.vocabulary_  # 33,297개 어휘·열 인덱스 100% 일치
np.testing.assert_allclose(vectorizer.idf_, reference.idf_, rtol=0, atol=1e-12)

# 메모리 절감을 위해 128건 단위 배치로 밀집 변환해 최대 절대 오차 측정
def max_batch_abs_error(dense_matrix, sparse_reference, batch_size=128):
    worst = 0.0
    for start in range(0, dense_matrix.shape[0], batch_size):
        stop = start + batch_size
        diff = np.abs(dense_matrix[start:stop] - sparse_reference[start:stop].toarray())
        worst = max(worst, float(diff.max(initial=0.0)))
    return worst`,
      },
    ],
    methodRoles: [
      {
        name: '__init__',
        input: 'preprocessor=None',
        action: '빈 어휘 사전, 빈 float64 IDF/DF 배열, 차원 수 0을 선언만 수행',
        output: '미학습 벡터라이저 인스턴스',
        blockId: 'm2-vectorizer',
        lineRange: [6, 12],
      },
      {
        name: 'fit',
        input: 'raw_documents (Train)',
        action: '고유 단어 알파벳 정렬 → set(doc) 기반 DF 집계 → Smooth IDF 계산·저장',
        output: 'self (체이닝), |V|=33,297',
        blockId: 'm2-vectorizer',
        lineRange: [14, 28],
      },
      {
        name: 'count_matrix',
        input: 'raw_documents (Train/Test/Query)',
        action: '(문서 수, |V|) 영행렬 생성 후 사전에 있는 토큰만 빈도 +1 (OOV 무시)',
        output: 'counts: (N, |V|) float64',
        blockId: 'm2-vectorizer',
        lineRange: [30, 41],
      },
      {
        name: 'transform',
        input: 'raw_documents',
        action: 'Raw TF에 저장된 idf_ 브로드캐스팅 곱셈 + Zero-safe L2 행 정규화',
        output: 'weighted: (N, |V|) 단위 벡터 행렬',
        blockId: 'm2-vectorizer',
        lineRange: [43, 49],
      },
      {
        name: 'fit_transform',
        input: 'raw_documents (이터레이터 허용)',
        action: '입력을 list로 1회 고정한 뒤 fit(docs).transform(docs) 연속 호출',
        output: 'X_train: (3029, 33297) float64',
        blockId: 'm2-vectorizer',
        lineRange: [51, 54],
      },
    ],
    numpyPoints: [
      {
        id: 'm2-broadcast',
        title: '① 인플레이스 브로드캐스팅 곱셈',
        idiom: 'weighted *= self.idf_',
        summary: '(N, |V|) 행렬에 (|V|,) 1차원 IDF 배열을 각 문서 행마다 자동으로 맞춰 열 단위로 곱합니다.',
        whyClean: '*= 제자리 연산으로 ~770MB짜리 거대한 중간 복사 행렬 할당을 피하면서도 파이썬 루프 없이 C 속도로 실행됩니다.',
        blockId: 'm2-vectorizer',
        lineRange: [46, 46],
      },
      {
        id: 'm2-keepdims',
        title: '② keepdims=True로 행 차원 축소 방지',
        idiom: 'norms = np.linalg.norm(weighted, axis=1, keepdims=True)',
        summary: '각 문서(행)의 L2 길이를 1차원 (N,) 대신 2차원 (N, 1) 열벡터로 유지합니다.',
        whyClean: '(N, |V|) 행렬을 (N, 1)로 바로 나눌 수 있어 reshape나 [:, np.newaxis] 없이 브로드캐스팅 축이 정확히 맞물립니다.',
        blockId: 'm2-vectorizer',
        lineRange: [47, 47],
      },
      {
        id: 'm2-zerosafe',
        title: '③ Zero-safe L2 정규화 (NaN 원천 차단)',
        idiom: 'np.divide(weighted, norms, out=weighted, where=norms != 0)',
        summary: '노름이 0이 아닌 행만 자신의 길이로 나누고, OOV·빈 문서(노름 0)는 나눗셈을 건너뛰어 영벡터 그대로 유지합니다.',
        whyClean: '0으로 나누기 경고(RuntimeWarning)와 NaN 전파를 별도 if 분기나 np.nan_to_num 없이 NumPy 네이티브 마스크 1줄로 해결합니다.',
        blockId: 'm2-vectorizer',
        lineRange: [48, 48],
      },
      {
        id: 'm2-set-df',
        title: '④ set(doc)으로 문서당 1회만 DF 집계',
        idiom: 'for term in set(doc): self.df_[...] += 1',
        summary: '같은 단어가 한 문서에 10번 나와도 DF는 1만 증가하도록 집합으로 중복을 제거합니다.',
        whyClean: 'TF(단어 빈도)와 DF(문서 빈도)의 개념 경계를 코드 1줄로 명확히 분리합니다.',
        blockId: 'm2-vectorizer',
        lineRange: [24, 27],
      },
    ],
    assertions: [
      {
        label: '어휘 사전 & Smooth IDF 완전 일치',
        code: 'vectorizer.vocabulary_ == reference.vocabulary_ (|V| = 33,297)',
        result: 'PASS (IDF 최대 오차 0.0000e+00)',
      },
      {
        label: 'Train 행렬 sklearn 대조 (128행 배치)',
        code: 'max_batch_abs_error(X_train, ref_train) < 1e-12',
        result: 'PASS (최대 오차 2.3315e-15)',
      },
      {
        label: 'Test & 5개 검색 질의 sklearn 대조',
        code: 'max_batch_abs_error(X_test, ref_test) & 5 queries',
        result: 'PASS (Test 8.3267e-16 / Query 0.0)',
      },
    ],
  },
  {
    id: 'm3',
    shortLabel: 'M3 검색·랭킹',
    title: 'M3 · 코사인 유사도 검색 엔진, 결정적 Top-K 랭킹 및 mmap 영속화',
    subtitle:
      'L2 정규화된 단위 벡터 행렬과 질의 벡터의 행렬 내적(@) 한 줄로 코사인 유사도를 구하고, O(N) 부분 선택과 동점자 보존 정렬·읽기 전용 메모리 매핑(mmap)까지 완성합니다.',
    notebookRef: 'A4_1_mission.ipynb · Cell 12',
    whyNumpyClean:
      '두 벡터가 모두 단위 벡터이므로 코사인 유사도가 곧 내적(D @ q)이 됩니다. 랭킹에서는 전체 정렬(O(N log N)) 대신 np.partition(O(N))으로 후보를 좁힌 뒤 np.lexsort로 동점 타이브레이커까지 결정적으로 처리합니다.',
    shapeFlow: [
      'query: str',
      'transform([query])[0] → (33297,)',
      'doc_vectors @ query_vector → (3029,)',
      'rank_scores() → Top-K int64',
    ],
    blocks: [
      {
        id: 'm3-rank',
        label: 'rank_scores (O(N) 부분 선택 + 동점 정렬)',
        cellRef: 'Cell 12 (상단)',
        filenameHint: 'rank_scores(scores, top_k=5)',
        code: `from numbers import Integral

def rank_scores(scores, top_k=5):
    """유사도 점수 배열에서 양수 점수만 추려 점수 내림차순·문서 ID 오름차순으로 상위 top_k 인덱스를 반환합니다.

    top_k가 정수가 아니면(bool 포함) TypeError, 0 이하이면 ValueError를 발생시킵니다.
    양수 점수가 없으면 빈 배열을 반환합니다.
    """
    if isinstance(top_k, bool) or not isinstance(top_k, Integral):  # bool(int 하위 클래스)과 비정수 입력 차단
        raise TypeError("top_k must be an integer")  # 정수가 아니면 TypeError 발생
    if top_k <= 0:  # 0 또는 음수 입력 차단
        raise ValueError("top_k must be positive")  # 양의 정수가 아니면 ValueError 발생
    scores = np.asarray(scores)  # 리스트 입력도 처리하도록 NumPy 배열로 변환
    candidates = np.flatnonzero(scores > 0)  # 유사도가 0보다 큰 문서 인덱스만 추출(영벡터 질의는 빈 배열)
    if len(candidates) > top_k:  # 후보가 top_k보다 많으면 전체 정렬 대신 부분 선택 수행
        boundary = np.partition(scores[candidates], -top_k)[-top_k]  # 뒤에서 top_k번째(= Top-K 경계) 점수 탐색
        candidates = candidates[scores[candidates] >= boundary]  # 경계 동점자까지 포함해 후보 축소
    order = np.lexsort((candidates, -scores[candidates]))  # 마지막 키가 1순위: -점수(내림차순) → 문서 ID(오름차순)
    return candidates[order][:top_k]  # 정렬된 후보 중 상위 top_k개 인덱스만 반환`,
      },
      {
        id: 'm3-engine',
        label: 'SearchEngine (검색 · save · mmap load)',
        cellRef: 'Cell 12 (하단)',
        filenameHint: 'SearchEngine + NPY/JSON Persistence',
        code: `import json
from pathlib import Path

class SearchEngine:
    """L2 정규화된 TF-IDF 행렬과 질의 벡터의 내적으로 코사인 유사도 Top-K 검색을 수행하는 검색 엔진.

    save()/load()로 문서 벡터(NPY)와 어휘·IDF·문서(JSON)를 저장하고 mmap으로 재로딩합니다.
    """

    def __init__(self, vectorizer, train_docs, doc_vectors=None):
        """학습된 벡터라이저, 원본 문서 목록, 정규화된 문서 벡터 행렬을 저장합니다."""
        self.vectorizer = vectorizer  # 질의 변환에 사용할 학습 완료 CustomTfidfVectorizer
        self.docs = list(train_docs)  # 스니펫 추출을 위한 원본 문서 리스트
        self.doc_vectors = (  # 미리 계산된 X_train이 있으면 재사용하고, 없으면 직접 변환
            vectorizer.transform(self.docs) if doc_vectors is None else doc_vectors
        )

    def search(self, query, top_k=5):
        """질의를 TF-IDF 벡터로 변환한 뒤 코사인 유사도 상위 top_k개의 (점수, 문서 ID, 스니펫)을 반환합니다."""
        query_vector = self.vectorizer.transform([query])[0]  # (1, |V|)로 변환 후 [0]으로 (|V|,) 추출
        scores = self.doc_vectors @ query_vector  # (N, |V|) @ (|V|,) → (N,); 단위 벡터이므로 내적 = 코사인
        indices = rank_scores(scores, top_k)  # 양수 점수 기준 Top-K 문서 인덱스 정렬 및 추출
        return [  # (유사도 점수, 문서 ID, 공백 정리된 앞 150자 스니펫) 리스트 반환
            (float(scores[i]), int(i), " ".join(self.docs[i].split())[:150])
            for i in indices
        ]

    def save(self, directory):
        """문서 벡터(.npy)와 어휘·IDF·DF·불용어·문서 메타데이터(.json)를 지정한 디렉터리에 저장합니다."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", self.doc_vectors, allow_pickle=False)  # 피클 없이 안전 저장
        payload = {
            "documents": self.docs,
            "vocabulary": self.vectorizer.vocabulary_,
            "idf": self.vectorizer.idf_.tolist(),  # JSON 직렬화용 리스트 변환
            "df": self.vectorizer.df_.tolist(),
            "stopwords": sorted(self.vectorizer.preprocessor.stopwords),  # set → 정렬 리스트
        }
        (directory / "metadata.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, directory):
        """저장된 메타데이터와 mmap_mode='r' 벡터 행렬을 복원해 SearchEngine 인스턴스를 반환합니다."""
        directory = Path(directory)
        payload = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        restored = CustomTfidfVectorizer(TextPreprocessor(set(payload["stopwords"])))
        restored.vocabulary_ = payload["vocabulary"]  # fit 없이 학습 상태 주입
        restored.n_features_in_ = len(restored.vocabulary_)
        restored.idf_ = np.asarray(payload["idf"], dtype=np.float64)
        restored.df_ = np.asarray(payload["df"], dtype=np.float64)
        matrix = np.load(directory / "vectors.npy", mmap_mode="r", allow_pickle=False)  # 읽기 전용 mmap 로드
        assert matrix.shape == (len(payload["documents"]), restored.n_features_in_)
        return cls(restored, payload["documents"], doc_vectors=matrix)`,
      },
    ],
    methodRoles: [
      {
        name: 'rank_scores',
        input: 'scores (N,), top_k=5',
        action: 'top_k 타입/범위 검증 → 양수 필터 → O(N) 경계 추출 → 다중 키 정렬',
        output: '상위 top_k 문서 ID 1D 배열',
        blockId: 'm3-rank',
        lineRange: [3, 19],
      },
      {
        name: 'SearchEngine.__init__',
        input: 'vectorizer, train_docs, doc_vectors?',
        action: '학습된 벡터라이저·문서 보관 및 기존 X_train 재사용(중복 계산 방지)',
        output: '검색 준비 완료 엔진 인스턴스',
        blockId: 'm3-engine',
        lineRange: [10, 16],
      },
      {
        name: 'SearchEngine.search',
        input: 'query: str, top_k=5',
        action: '질의 1건 벡터화 → D @ q 내적 → rank_scores → (점수, ID, 스니펫[:150])',
        output: 'list[tuple[float, int, str]]',
        blockId: 'm3-engine',
        lineRange: [18, 26],
      },
      {
        name: 'SearchEngine.save',
        input: 'directory: Path | str',
        action: '행렬은 vectors.npy(allow_pickle=False), 어휘·IDF·불용어는 metadata.json 분리 저장',
        output: '디스크 인덱스 디렉터리 생성',
        blockId: 'm3-engine',
        lineRange: [28, 40],
      },
      {
        name: 'SearchEngine.load',
        input: 'directory: Path | str',
        action: 'fit 재실행 없이 어휘·IDF 복원 + vectors.npy를 np.memmap(읽기 전용)으로 연결',
        output: '복원된 SearchEngine 인스턴스',
        blockId: 'm3-engine',
        lineRange: [42, 53],
      },
    ],
    numpyPoints: [
      {
        id: 'm3-bool-guard',
        title: '① 파이썬 bool 함정 방어 (isinstance(top_k, bool))',
        idiom: 'if isinstance(top_k, bool) or not isinstance(top_k, Integral):',
        summary: '파이썬에서 True는 int(Integral)의 하위 클래스이므로, 명시적으로 bool을 먼저 걸러내지 않으면 rank_scores(scores, True)가 top_k=1로 통과해 버립니다.',
        whyClean: '경계 입력(True, 1.5, 0, -1)을 초입에서 TypeError/ValueError로 명확히 구분합니다.',
        blockId: 'm3-rank',
        lineRange: [9, 12],
      },
      {
        id: 'm3-partition',
        title: '② np.partition + 경계 동점자(>= boundary) 보존',
        idiom: 'boundary = np.partition(scores[candidates], -top_k)[-top_k]',
        summary: '전체 N개를 정렬하지 않고 평균 O(N)에 Top-K 경계 점수만 찾은 뒤, >= boundary 조건으로 경계 동점자까지 모두 살려 다음 정렬 단계로 넘깁니다.',
        whyClean: 'argpartition으로 그냥 K개만 자르면 동점 문서 중 문서 ID가 더 작은 문서가 누락될 수 있는 미묘한 버그를 완벽히 방지합니다.',
        blockId: 'm3-rank',
        lineRange: [15, 17],
      },
      {
        id: 'm3-lexsort',
        title: '③ np.lexsort 다중 키 결정적 정렬',
        idiom: 'order = np.lexsort((candidates, -scores[candidates]))',
        summary: 'np.lexsort는 마지막 키가 1순위입니다. 1순위 -scores(점수 내림차순), 2순위 candidates(문서 ID 오름차순)로 어떤 환경에서도 동일한 순위를 보장합니다.',
        whyClean: '파이썬 tuple 리스트 생성 없이 NumPy 배열만으로 다중 키 정렬을 수행합니다.',
        blockId: 'm3-rank',
        lineRange: [18, 19],
      },
      {
        id: 'm3-matmul',
        title: '④ 단위 벡터 내적 1줄 = 전체 코사인 유사도',
        idiom: 'scores = self.doc_vectors @ query_vector',
        summary: 'M2에서 L2 정규화를 끝내 둔 덕분에 나눗셈과 노름 계산이 사라지고 (3029, 33297) @ (33297,) 행렬-벡터 곱셈 1줄이 곧 코사인 유사도가 됩니다.',
        whyClean: 'OOV·빈 질의는 query_vector가 영벡터가 되어 scores가 전부 0이 되고, np.flatnonzero(scores > 0)가 즉시 빈 배열을 반환합니다.',
        blockId: 'm3-engine',
        lineRange: [20, 22],
      },
      {
        id: 'm3-mmap',
        title: '⑤ mmap_mode="r" & allow_pickle=False 안전 영속화',
        idiom: 'np.load(directory / "vectors.npy", mmap_mode="r", allow_pickle=False)',
        summary: '770MB 행렬을 RAM에 통째로 복사하지 않고 OS 페이지 캐시로 매핑하며, pickle 역직렬화를 꺼서 임의 코드 실행 위험도 차단합니다.',
        whyClean: '재로딩 후에도 isinstance(reloaded.doc_vectors, np.memmap)이 참이며 원본 엔진과 1e-12 이내 완전 동치입니다.',
        blockId: 'm3-engine',
        lineRange: [32, 52],
      },
    ],
    assertions: [
      {
        label: '빈 질의·불용어·OOV 예외 처리',
        code: 'search("", 5) == search("the and", 5) == search("zzzzzzunseenword", 5) == []',
        result: 'PASS (전부 빈 리스트)',
      },
      {
        label: '동점 타이브레이커 & 비정상 top_k 차단',
        code: 'rank_scores([0, 0.8, 0.8, 0.1], 1) == [1], True/1.5→TypeError, 0/-1→ValueError',
        result: 'PASS (결정적 ID 오름차순)',
      },
      {
        label: '수작업 코사인 공식 ≡ 정규화 내적',
        code: '(d @ q)/(‖d‖‖q‖) vs (d/‖d‖) @ (q/‖q‖) (atol=1e-15)',
        result: 'PASS (오차 ≤ 1e-15)',
      },
      {
        label: 'save/load mmap 재로딩 동치성',
        code: 'isinstance(reloaded.doc_vectors, np.memmap) & Top-5 점수·ID·스니펫 일치',
        result: 'PASS (atol=1e-12)',
      },
    ],
  },
  {
    id: 'm4',
    shortLabel: 'M4 분류·오분류',
    title: 'M4 · LogisticRegression 분류기 & 오분류 5건 결정 마진 분해',
    subtitle:
      'NumPy 밀집 행렬을 학습 직전에 CSR 희소 행렬로 변환해 메모리·연산을 줄이고, 오분류 문서 5건은 단어별 가중치 차이로 왜 잘못 예측했는지 수학적으로 분해합니다.',
    notebookRef: 'A4_1_mission.ipynb · Cell 14 & Cell 16',
    whyNumpyClean:
      '선형 분류기의 판정 근거를 블랙박스로 두지 않고 NumPy 원소별 곱셈 1줄(X_test[doc_id] * (coef_[pred] - coef_[actual]))로 분해하면, 어떤 단어와 절편 차이가 오분류를 밀어냈는지 정확히 검증할 수 있습니다.',
    shapeFlow: [
      'X_train (3029, 33297) → csr_matrix',
      'LogisticRegression (27 iter)',
      'y_pred (758,) → 92.48% / F1 0.9253',
      'errors[:5] 결정 마진 분해',
    ],
    blocks: [
      {
        id: 'm4-train',
        label: 'CSR 변환 · BLAS 스레드 제어 · 평가',
        cellRef: 'Cell 14',
        filenameHint: 'LogisticRegression + Confusion Matrix',
        code: `from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from threadpoolctl import threadpool_limits

# CSR 희소 변환 및 BLAS 스레드 제한(limits=2) 하에서 LogisticRegression 학습/예측
clf = LogisticRegression(max_iter=1000, random_state=42)
with threadpool_limits(limits=2):  # 컨테이너 환경 과다 스레드 경합·메모리 급증 방지
    clf.fit(csr_matrix(X_train), y_train)  # 0이 99.8%인 행렬을 CSR로 압축해 고속 수렴(27회)
    y_pred = clf.predict(csr_matrix(X_test))

labels = np.arange(len(target_names))
cm = confusion_matrix(y_test, y_pred, labels=labels)
report = classification_report(
    y_test, y_pred, labels=labels,
    target_names=target_names, output_dict=True, zero_division=0,
)

# 혼동 행렬 총합 및 클래스별 실제 문서 수 불변식 검증
assert cm.sum() == len(y_test)
assert np.array_equal(cm.sum(axis=1), np.bincount(y_test, minlength=len(labels)))`,
      },
      {
        id: 'm4-margin',
        label: '오분류 5건 결정 마진 분해 (NumPy)',
        cellRef: 'Cell 16',
        filenameHint: 'Decision Margin Attribution',
        code: `# 실제 오분류 문서 인덱스 추출 및 상위 5건 결정 마진 분해
errors = np.flatnonzero(y_pred != y_test)  # 예측 != 실제인 테스트 문서 인덱스 추출 (총 57건)
assert len(errors) >= 5

with threadpool_limits(limits=2):
    decision_scores = clf.decision_function(csr_matrix(X_test))  # (758, 4) 클래스별 로짓 점수

for doc_id in errors[:5]:  # reviewed_ids = [3, 5, 13, 19, 25]
    actual, predicted = int(y_test[doc_id]), int(y_pred[doc_id])

    # 예측 클래스와 실제 클래스 간 가중치 차이로 특성별 결정 마진 기여도 계산
    contribution = X_test[doc_id] * (clf.coef_[predicted] - clf.coef_[actual])  # shape (33297,)
    intercept_difference = float(clf.intercept_[predicted] - clf.intercept_[actual])
    margin = float(contribution.sum() + intercept_difference)

    # 분해 합계가 sklearn decision_function 차이와 일치하는지 수치 검증
    assert np.isclose(margin, decision_scores[doc_id, predicted] - decision_scores[doc_id, actual])
    assert margin >= 0

    positive = np.flatnonzero(contribution > 0)  # 오분류(predicted) 쪽으로 민 단어들
    negative = np.flatnonzero(contribution < 0)  # 정답(actual) 쪽을 지지한 단어들
    top_pred = positive[np.argsort(-contribution[positive])][:3]  # 상위 3개 오분류 기여 단어
    top_actual = negative[np.argsort(contribution[negative])][:3]  # 상위 3개 정답 기여 단어

# BoW 구조적 한계 토이 검증: 어순 무시 & 부정어 제거
assert Counter(preprocessor.tokenize("dog bites man")) == Counter(preprocessor.tokenize("man bites dog"))
assert preprocessor.tokenize("not good") == preprocessor.tokenize("good")`,
      },
    ],
    methodRoles: [
      {
        name: 'csr_matrix(X_train)',
        input: 'X_train: (3029, 33297) dense',
        action: '99.8%가 0인 밀집 TF-IDF 행렬을 0이 아닌 값만 저장하는 CSR 희소 행렬로 변환',
        output: 'Compressed Sparse Row 행렬',
        blockId: 'm4-train',
        lineRange: [8, 10],
      },
      {
        name: 'threadpool_limits(limits=2)',
        input: 'BLAS/OpenMP 컨텍스트',
        action: '내부 선형대수 스레드 수를 2로 제한해 재현 가능한 지연 시간과 안정적 메모리 유지',
        output: '컨텍스트 매니저 블록',
        blockId: 'm4-train',
        lineRange: [8, 10],
      },
      {
        name: 'decision_margin 분해',
        input: 'X_test[doc_id], clf.coef_, clf.intercept_',
        action: 'x ⊙ (w_pred - w_actual)로 단어별 기여도를 분해하고 절편 차를 더해 마진 복원',
        output: 'contribution (33297,), margin ≥ 0',
        blockId: 'm4-margin',
        lineRange: [11, 18],
      },
      {
        name: 'positive / negative 추출',
        input: 'contribution (33297,)',
        action: 'np.flatnonzero로 부호별 단어 인덱스만 추린 뒤 argsort로 상위 3개 특성 선별',
        output: 'top_pred[:3], top_actual[:3]',
        blockId: 'm4-margin',
        lineRange: [20, 23],
      },
    ],
    numpyPoints: [
      {
        id: 'm4-csr',
        title: '① 희소 행렬(CSR) 전환으로 고속 L-BFGS 수렴',
        idiom: 'clf.fit(csr_matrix(X_train), y_train)',
        summary: 'M2에서 NumPy 밀집 행렬로 검증을 마친 뒤, 분류 학습 단계에서는 0이 아닌 원소만 저장하는 CSR로 변환해 전달합니다.',
        whyClean: '불필요한 0 곱셈을 생략해 단 27회 반복(iterations=[27])만에 92.48% 정확도로 수렴합니다.',
        blockId: 'm4-train',
        lineRange: [7, 10],
      },
      {
        id: 'm4-margin-formula',
        title: '② 선형 결정 마진의 정확한 항등 분해',
        idiom: 'contribution = X_test[doc_id] * (clf.coef_[predicted] - clf.coef_[actual])',
        summary: '두 클래스 점수 차 z_pred - z_actual을 단어별 기여 벡터와 절편 차이로 100% 무손실 분해합니다.',
        whyClean: 'doc_id=25처럼 오분류 기여 단어가 0개인데도 intercept_difference(+0.2461) 때문에 밀린 사례까지 정량적으로 포착합니다.',
        blockId: 'm4-margin',
        lineRange: [11, 18],
      },
      {
        id: 'm4-flatnonzero-sort',
        title: '③ 33,297개 중 유효 부호 단어만 정렬',
        idiom: 'positive[np.argsort(-contribution[positive])][:3]',
        summary: '전체 33,297 차원을 argsort하지 않고 np.flatnonzero로 양수/음수 기여 단어만 먼저 걸러낸 뒤 정렬합니다.',
        whyClean: '원래 문서에 등장하지 않아 contribution == 0인 33,200여 개 열을 배제해 깔끔하고 정확합니다.',
        blockId: 'm4-margin',
        lineRange: [20, 23],
      },
    ],
    assertions: [
      {
        label: '4-Class 분류 성능 (Test 758건)',
        code: 'Accuracy 92.4802% (701/758) · Macro-F1 0.925329 · 27 iterations',
        result: 'PASS (기준선 ≥ 85% 초과)',
      },
      {
        label: '혼동 행렬 행 합계 ≡ 클래스 support',
        code: 'assert cm.sum() == len(y_test) and np.array_equal(cm.sum(axis=1), bincount)',
        result: 'PASS (758건 완전 일치)',
      },
      {
        label: '결정 마진 분해 합계 ≡ decision_function 차이',
        code: 'assert np.isclose(margin, decision_scores[doc_id, pred] - decision_scores[doc_id, actual])',
        result: 'PASS (5건 전부 일치)',
      },
      {
        label: 'BoW 구조적 한계 (어순 무시 & 부정어 제거)',
        code: 'Counter("dog bites man") == Counter("man bites dog"), tokenize("not good") == ["good"]',
        result: 'PASS (가설 실증)',
      },
    ],
  },
  {
    id: 'bonus',
    shortLabel: 'Bonus TF·BM25·역색인',
    title: 'Bonus · TF 변형(CSR 청킹), Okapi BM25 포화 공식, 역색인 가속',
    subtitle:
      '노트북 Cell 21~27에 구현된 보너스 3종입니다. 128행 블록 CSR 메모리 절감, BM25 분수식 포화·길이 보정, 그리고 NumPy 팬시 인덱싱 역색인으로 193× 가속과 오차 0.0을 동시에 입증합니다.',
    notebookRef: 'A4_1_mission.ipynb · Cell 21, 23, 25, 27',
    whyNumpyClean:
      '메모리(128행 블록 CSR), 수학(np.log1p 제자리 연산·self.penalty 사전 계산), 속도(포스팅 배열 + scores[doc_ids] += ... 팬시 인덱싱) 세 축을 모두 순수 NumPy 패턴으로 정교하게 해결합니다.',
    shapeFlow: [
      'BonusTf (raw/log/double)',
      '128행 블록 → vstack CSR',
      'BonusBM25 (k1=1.5, b=0.75)',
      'Inverted Postings → scores[doc_ids] += ...',
    ],
    blocks: [
      {
        id: 'bonus-tf',
        label: '1. BonusTf & 128행 CSR 청킹',
        cellRef: 'Cell 21 & 23',
        filenameHint: 'BonusTf + BonusSparseVariant',
        code: `from scipy.sparse import csr_matrix, vstack

def BonusTf(counts, variant, K=0.5):
    """Raw 빈도 행렬에 선택한 TF 변형(raw, log, double)을 적용합니다."""
    values = np.array(counts, dtype=np.float64, copy=True)  # 원본 배열 보호를 위해 복사
    if variant == "log":  # Log TF: ln(1 + c)로 반복 빈도의 영향을 완화
        np.log1p(values, out=values)  # ln(1+c)를 제자리 계산(c=0이면 0 유지)
    elif variant == "double":  # Double normalization K
        if not 0 <= K <= 1:
            raise ValueError("K must be between 0 and 1")
        for row in values:  # 문서(행)별로 최빈 단어 기준 정규화
            present = row > 0  # 문서에 실제로 등장한 단어 위치(불리언 마스크)
            maximum = row.max(initial=0.0)  # 문서 내 최대 빈도(빈 행은 0.0)
            if maximum > 0:  # 빈 문서는 건너뛰어 0으로 유지
                row[present] = K + (1 - K) * row[present] / maximum  # 등장 단어에만 적용
    elif variant != "raw":
        raise ValueError("variant must be raw, log, or double")
    return values

def BonusVariantBlock(documents, variant):
    """문서 배치에 TF 변형 → 학습된 Smooth IDF → Zero-safe L2 정규화를 적용합니다."""
    values = BonusTf(vectorizer.count_matrix(documents), variant)  # Raw TF → TF 변형
    values *= vectorizer.idf_  # Train에서 고정한 Smooth IDF 브로드캐스팅 곱셈
    norms = np.linalg.norm(values, axis=1, keepdims=True)  # 행별 L2 노름 (배치 크기, 1)
    np.divide(values, norms, out=values, where=norms != 0)  # Zero-safe 정규화
    return values

def BonusSparseVariant(documents, variant, block_size=128):
    """전체 (N, |V|) 밀집 행렬 대신 (128, |V|) 블록씩 CSR로 변환해 최대 메모리를 줄입니다."""
    blocks = [
        csr_matrix(BonusVariantBlock(documents[start:start + block_size], variant))
        for start in range(0, len(documents), block_size)
    ]
    return vstack(blocks, format="csr")  # 블록들을 행 방향으로 이어 붙여 단일 CSR 반환`,
      },
      {
        id: 'bonus-bm25',
        label: '2. BonusBM25 (Full vs Inverted)',
        cellRef: 'Cell 25',
        filenameHint: 'Okapi BM25 (k1=1.5, b=0.75)',
        code: `class BonusBM25:
    """Okapi BM25 점수를 전체 스캔과 역색인 두 방식으로 계산하는 클래스.

    k1은 단어 빈도 포화 상한(k1+1=2.5), b는 문서 길이 보정 강도(0.75)입니다.
    """

    def __init__(self, corpus_tokens, k1=1.5, b=0.75):
        if not np.isfinite(k1) or k1 <= 0 or not np.isfinite(b) or not 0 <= b <= 1:
            raise ValueError("BM25 requires k1 > 0 and 0 <= b <= 1")
        self.k1, self.b = k1, b
        self.doc_freqs = [dict(Counter(tokens)) for tokens in corpus_tokens]
        self.n_docs = len(self.doc_freqs)
        self.lengths = np.array([sum(freqs.values()) for freqs in self.doc_freqs], dtype=np.float64)
        self.avgdl = float(self.lengths.mean()) if self.n_docs else 0.0
        df = Counter(term for freqs in self.doc_freqs for term in freqs)
        self.idf = {  # BM25 IDF: ln(1 + (N - df + 0.5) / (df + 0.5)) → 음수 방지
            term: float(np.log1p((self.n_docs - count + 0.5) / (count + 0.5)))
            for term, count in df.items()
        }
        self.penalty = (  # 문서별 길이 보정 분모 항 k1·(1 - b + b·|D|/avgdl) 사전 계산, shape (N,)
            self.k1 * (1 - self.b + self.b * self.lengths / self.avgdl)
            if self.avgdl else np.zeros(self.n_docs)
        )
        # 역색인 포스팅을 (doc_ids int64, counts float64) NumPy 배열 쌍으로 저장
        raw_postings = {}
        for doc_id, freqs in enumerate(self.doc_freqs):
            for term, count in freqs.items():
                raw_postings.setdefault(term, []).append((doc_id, count))
        self.postings = {
            term: (
                np.array([doc_id for doc_id, _ in entries], dtype=np.int64),
                np.array([count for _, count in entries], dtype=np.float64),
            )
            for term, entries in raw_postings.items()
        }

    def full_scan(self, query_tokens):
        """전체 N개 문서를 순회하며 BM25 점수 배열 (N,)을 계산합니다."""
        scores = np.zeros(self.n_docs, dtype=np.float64)
        if not self.avgdl:
            return scores
        for term in dict.fromkeys(query_tokens):  # 순서 유지하며 질의 단어 중복 제거
            if term not in self.idf:
                continue
            frequencies = np.array([freqs.get(term, 0) for freqs in self.doc_freqs], dtype=np.float64)
            numerator = self.idf[term] * frequencies * (self.k1 + 1)
            denominator = frequencies + self.penalty
            scores += np.divide(numerator, denominator, out=np.zeros_like(frequencies), where=denominator != 0)
        return scores

    def inverted_scan(self, query_tokens):
        """역색인 포스팅에 있는 문서만 팬시 인덱싱으로 갱신해 full_scan과 완전 동치 점수를 반환합니다."""
        scores = np.zeros(self.n_docs, dtype=np.float64)
        if not self.avgdl:
            return scores
        for term in dict.fromkeys(query_tokens):  # full_scan과 같은 순서로 합산(부동소수점 일치)
            if term not in self.postings:
                continue
            doc_ids, frequencies = self.postings[term]  # 등장 문서 ID와 빈도만 추출
            numerator = self.idf[term] * frequencies * (self.k1 + 1)
            denominator = frequencies + self.penalty[doc_ids]  # 팬시 인덱싱으로 해당 문서 길이 보정만 선택
            scores[doc_ids] += np.divide(
                numerator, denominator, out=np.zeros_like(frequencies), where=denominator != 0,
            )
        return scores`,
      },
      {
        id: 'bonus-inverted',
        label: '3. BonusTfidfInverted & 지연 측정',
        cellRef: 'Cell 27',
        filenameHint: 'TF-IDF Inverted Index + BonusQueryMs',
        code: `from statistics import median
from time import perf_counter

class BonusTfidfInverted:
    """밀집 TF-IDF 행렬의 0이 아닌 항만 포스팅으로 저장해 코사인 점수를 고속 누적하는 역색인.

    score()는 X_train @ query_vector와 같은 점수 배열 (N,)을 반환합니다(허용오차 1e-12 검증).
    """

    def __init__(self, matrix):
        self.n_docs, self.n_features = matrix.shape  # 문서 수 N, 어휘 수 |V| 저장
        entries = {}
        for doc_id, row in enumerate(matrix):
            for term_id in np.flatnonzero(row):  # 0이 아닌 단어 열만 추출
                entries.setdefault(int(term_id), []).append((doc_id, float(row[term_id])))
        self.postings = {  # NumPy 배열 쌍으로 변환해 벡터 누적 연산 활성화
            term_id: (
                np.array([doc_id for doc_id, _ in values], dtype=np.int64),
                np.array([weight for _, weight in values], dtype=np.float64),
            )
            for term_id, values in entries.items()
        }

    def score(self, query_vector):
        """질의 벡터에서 0이 아닌 단어의 포스팅만 누적해 전체 문서 코사인 점수 (N,)을 계산합니다."""
        query_vector = np.asarray(query_vector, dtype=np.float64)
        if query_vector.shape != (self.n_features,):
            raise ValueError("Query shape must match the indexed vocabulary")
        scores = np.zeros(self.n_docs, dtype=np.float64)
        for term_id in np.flatnonzero(query_vector):  # 질의의 0이 아닌 단어만 순회 (OOV면 반복 0회)
            doc_ids, weights = self.postings.get(int(term_id), ((), ()))
            if len(doc_ids):
                scores[doc_ids] += weights * query_vector[term_id]  # X[d, t]·q[t] 등장 문서에만 누적
        return scores

def BonusQueryMs(function, query_value, repeats=3):
    """워밍업 1회 후 점수 계산 + Top-5 선택 지연 시간의 중앙값(ms)을 측정합니다."""
    BonusRank(function(query_value))  # 워밍업 1회(첫 호출 캐시·할당 효과 제외)
    timings = []
    for _ in range(repeats):
        started = perf_counter()
        BonusRank(function(query_value))  # 점수 계산 + Top-5 선택 구간만 공정 측정
        timings.append((perf_counter() - started) * 1000)
    return float(median(timings))  # 이상치에 강한 중앙값 반환`,
      },
    ],
    methodRoles: [
      {
        name: 'BonusTf',
        input: 'counts, variant, K=0.5',
        action: 'raw 유지 / np.log1p 제자리 계산 / 문서 최빈어 기준 Double normalization K',
        output: '변형된 TF 행렬 (N, |V|)',
        blockId: 'bonus-tf',
        lineRange: [3, 18],
      },
      {
        name: 'BonusSparseVariant',
        input: 'documents, variant, block_size=128',
        action: '(128, |V|) 소형 밀집 블록마다 TF-IDF·L2 계산 직후 CSR 변환 후 vstack 병합',
        output: '단일 CSR 희소 행렬 (최대 RAM 절감)',
        blockId: 'bonus-tf',
        lineRange: [28, 34],
      },
      {
        name: 'BonusBM25.__init__',
        input: 'corpus_tokens, k1=1.5, b=0.75',
        action: '문서 길이 |D|·avgdl, 음수 없는 BM25 IDF, 문서별 penalty 벡터, NumPy 포스팅 구축',
        output: 'BM25 색인 (build 0.46s)',
        blockId: 'bonus-bm25',
        lineRange: [7, 35],
      },
      {
        name: 'BonusBM25.inverted_scan',
        input: 'query_tokens',
        action: 'dict.fromkeys 순서 유지 중복 제거 + penalty[doc_ids] 팬시 인덱싱으로 등장 문서만 누적',
        output: 'full_scan과 오차 0.0인 점수 (N,)',
        blockId: 'bonus-bm25',
        lineRange: [51, 65],
      },
      {
        name: 'BonusTfidfInverted.score',
        input: 'query_vector (33297,)',
        action: '질의의 0이 아닌 단어 포스팅만 조회해 scores[doc_ids] += weights * q[t] 누적',
        output: 'X_train @ q와 오차 0.0 (24.91→0.13ms)',
        blockId: 'bonus-inverted',
        lineRange: [24, 34],
      },
    ],
    numpyPoints: [
      {
        id: 'bonus-log1p-chunk',
        title: '① np.log1p 제자리 연산 + 128행 CSR 청킹',
        idiom: 'np.log1p(values, out=values) / vstack(blocks, format="csr")',
        summary: 'log1p(c)는 c=0일 때 정확히 0을 유지해 희소성을 깨뜨리지 않으며, 128행씩만 밀집 계산 후 즉시 CSR로 압축해 RAM 피크를 대폭 낮춥니다.',
        whyClean: '3,029×33,297 밀집 행렬(약 770MB)을 변형 실험마다 통째로 만들지 않고 약 33MB 블록 하나로 처리합니다.',
        blockId: 'bonus-tf',
        lineRange: [6, 34],
      },
      {
        id: 'bonus-bm25-penalty',
        title: '② 문서 길이 보정 항(self.penalty) 사전 계산',
        idiom: 'self.penalty = self.k1 * (1 - self.b + self.b * self.lengths / self.avgdl)',
        summary: 'BM25 분모에서 질의와 무관하게 고정된 k₁(1 - b + b·|d|/avgdl)을 색인 시점에 1차원 (N,) 벡터로 미리 구해 둡니다.',
        whyClean: '질의 시점에는 penalty[doc_ids]로 필요한 문서만 꺼내 더하면 되므로 연산량이 크게 줄어듭니다.',
        blockId: 'bonus-bm25',
        lineRange: [20, 23],
      },
      {
        id: 'bonus-fromkeys',
        title: '③ dict.fromkeys로 순서 유지 + 부동소수점 덧셈 동치',
        idiom: 'for term in dict.fromkeys(query_tokens):',
        summary: 'set() 대신 dict.fromkeys()를 쓰면 중복 질의어를 제거하면서도 원래 토큰 순서를 유지합니다.',
        whyClean: 'full_scan과 inverted_scan이 정확히 같은 순서로 부동소수점을 합산하므로 최대 오차가 0.0000e+00으로 떨어집니다.',
        blockId: 'bonus-bm25',
        lineRange: [42, 56],
      },
      {
        id: 'bonus-fancy',
        title: '④ 포스팅 배열 + 팬시 인덱싱 누적(scores[doc_ids] += ...)',
        idiom: 'scores[doc_ids] += weights * query_vector[term_id]',
        summary: '질의에 등장한 3~4개 단어의 포스팅만 순회하고, 해당 단어가 실제로 나온 문서 ID 위치에만 벡터 곱셈 결과를 누적합니다.',
        whyClean: '33,297차원 전체 밀집 내적(24.91ms)을 0.13ms(약 193× 가속)로 줄이면서도 수학적 결과는 bit 수준으로 동일합니다.',
        blockId: 'bonus-inverted',
        lineRange: [30, 34],
      },
    ],
    assertions: [
      {
        label: 'TF 변형 토이 검증 (Double K=0.5 & 빈 문서 영벡터)',
        code: 'BonusTf([[0,1,3],[0,0,0]], "double") == [[0, 2/3, 1], [0, 0, 0]]',
        result: 'PASS (결측·빈 문서 0 유지)',
      },
      {
        label: 'BM25 3문서 토이 수작업 수식 대조',
        code: 'full_scan(["cat","sat"]) == inverted_scan == manual_expected',
        result: 'PASS (최대 오차 2.2204e-16)',
      },
      {
        label: 'TF-IDF & BM25 Full vs Inverted 7개 질의 동치성',
        code: 'assert_allclose(..., atol=1e-12, rtol=0) & Top-5 7/7 일치',
        result: 'PASS (최대 오차 0.0000e+00)',
      },
      {
        label: '역색인 가속 실측 (space satellite launch orbit)',
        code: 'TF-IDF 24.9063ms → 0.1289ms (~193×) · BM25 2.0387ms → 0.0522ms (~39×)',
        result: 'PASS (중앙값 3회 측정, BLAS=2)',
      },
    ],
  },
];
