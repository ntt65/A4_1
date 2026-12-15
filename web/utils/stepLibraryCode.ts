import type { CodeVariant } from '../components/StepCodeAccordion';
import type { KoreanPipelineStrategy, LanguageMode } from './nlpEngine';

export type SimulatorStepKey =
  | 'step1-1'
  | 'step1-2'
  | 'step1-3'
  | 'step1-4'
  | 'step2-1'
  | 'step2-2'
  | 'step2-3';

export const ALL_SIMULATOR_STEP_KEYS: SimulatorStepKey[] = [
  'step1-1',
  'step1-2',
  'step1-3',
  'step1-4',
  'step2-1',
  'step2-2',
  'step2-3',
];

export interface StepCodeSpec {
  librariesSummary: string;
  variants: [CodeVariant, CodeVariant];
}

interface BuildStepCodeContext {
  mode: LanguageMode;
  koreanStrategy: KoreanPipelineStrategy;
  docCount: number;
  vocabSize: number;
  matchedCount: number;
  oovCount: number;
  queryRawNorm: number;
}

export function buildStepCodeSpecs(
  ctx: BuildStepCodeContext
): Record<SimulatorStepKey, StepCodeSpec> {
  const { mode, koreanStrategy, docCount, vocabSize, matchedCount, oovCount, queryRawNorm } = ctx;

  const isKo = mode === 'ko';
  const isKoMorph = isKo && koreanStrategy === 'morpheme';

  const step1_1: StepCodeSpec = isKo
    ? {
        librariesSummary: isKoMorph
          ? 'konlpy.tag.Okt · kiwipiepy · scikit-learn'
          : 're · scikit-learn (CountVectorizer)',
        variants: [
          {
            id: 'custom',
            label: isKoMorph ? '한국어 형태소 전처리' : '공백·정규식 분리',
            source: 'Korean Preprocessor',
            libraries: isKoMorph ? 'konlpy (Okt) / kiwipiepy' : 'Python re',
            code: isKoMorph
              ? `from konlpy.tag import Okt\t# 한국어 형태소 분석기(Okt) 불러오기 (대안: kiwipiepy.Kiwi)

okt = Okt()\t# Okt 형태소 분석기 인스턴스 생성
KO_STOPWORDS = {"의", "가", "이", "은", "는", "을", "를", "에", "에서", "로", "으로"}\t# 제거할 한국어 기능어(조사) 불용어 집합 정의

def tokenize_ko(text: str) -> list[str]:\t# 한국어 원문을 형태소 어근 토큰 리스트로 변환하는 함수
    pos_tokens = okt.pos(text, norm=True, stem=True)\t# 정규화(norm)와 어간 추출(stem)을 적용해 (단어, 품사) 쌍 생성
    return [\t# 유효 품사만 걸러낸 최종 어근 리스트 반환 시작
        word for word, tag in pos_tokens\t# 추출된 (단어, 품사) 쌍을 순회
        if tag in {"Noun", "Verb", "Adjective", "Alpha", "Number"}\t# 명사·동사·형용사·영문·숫자 등 내용어 품사만 유지
        and word not in KO_STOPWORDS\t# 불용어 사전에 포함된 기능어는 제외
    ]\t# 필터링 완료된 토큰 리스트 반환 종료

tokens = [tokenize_ko(doc) for doc in train_docs]\t# Train 문서 ${docCount}건 각각에 형태소 토큰화 적용
terms = sorted({t for doc in tokens for t in doc})\t# 중복 제거 후 가나다·알파벳 순으로 고유 어휘 ${vocabSize}개 정렬
vocabulary_ = {term: idx for idx, term in enumerate(terms)}\t# 각 어휘에 0..${Math.max(0, vocabSize - 1)} 고정 열 인덱스 매핑`
              : `import re\t# 파이썬 표준 정규표현식 모듈 임포트

TOKEN_PATTERN = re.compile(r"[가-힣A-Za-z0-9_]+")\t# 조사·어미를 분리하지 않고 공백/기호 기준으로만 어절 추출

def tokenize_whitespace(text: str) -> list[str]:\t# 단순 공백·정규식 기반 토큰화 함수 정의
    return [t.lower() for t in TOKEN_PATTERN.findall(text) if len(t) >= 2]\t# 소문자화 후 2글자 이상 어절만 리스트로 반환

tokens = [tokenize_whitespace(doc) for doc in train_docs]\t# Train 문서 ${docCount}건에 공백 분리 일괄 적용
terms = sorted({t for doc in tokens for t in doc})\t# 고유 어절을 집합으로 모은 뒤 정렬 (총 ${vocabSize}개)
vocabulary_ = {term: idx for idx, term in enumerate(terms)}\t# 각 어절에 고정 벡터 차원 인덱스(0..${Math.max(0, vocabSize - 1)}) 부여`,
            note: isKoMorph
              ? '형태소 분석기(Okt/Kiwi)로 조사·어미를 제거하면 같은 어근이 하나의 차원으로 통합되어 어휘 희소성이 크게 줄어듭니다.'
              : '단순 공백 분리는 "학교에서"와 "학교를"을 서로 다른 단어로 색인해 어휘 사전이 불필요하게 커집니다.',
          },
          {
            id: 'library',
            label: '표준 라이브러리 (scikit-learn)',
            source: 'sklearn.feature_extraction.text',
            libraries: 'CountVectorizer',
            code: `from sklearn.feature_extraction.text import CountVectorizer\t# scikit-learn 어휘 사전·빈도 행렬 생성기 임포트

vectorizer = CountVectorizer(\t# 한국어 커스텀 토크나이저를 연결할 CountVectorizer 생성
    tokenizer=${isKoMorph ? 'tokenize_ko' : 'tokenize_whitespace'},\t# 직접 정의한 한국어 토큰화 함수를 파이프라인에 주입
    token_pattern=None,\t# 커스텀 tokenizer 사용 시 기본 정규식 패턴 비활성화
    lowercase=False,\t# 토크나이저 내부 처리에 맡기고 추가 소문자 변환 생략
)\t# Vectorizer 설정 완료
vectorizer.fit(train_docs)\t# Train 문서 ${docCount}건만으로 어휘 사전 학습(Query 미포함)
vocabulary_ = vectorizer.vocabulary_\t# 학습 완료된 고정 어휘 사전(총 ${vocabSize}개) 조회`,
            note: 'scikit-learn의 CountVectorizer에 커스텀 tokenizer를 주입하면 Train 코퍼스 기준 어휘 사전(vocabulary_)이 자동으로 인덱싱됩니다.',
          },
        ],
      }
    : {
        librariesSummary: 're · pathlib · scikit-learn (CountVectorizer)',
        variants: [
          {
            id: 'custom',
            label: 'A4_1 구현 (src/preprocess.py)',
            source: 'src/preprocess.py · src/tfidf.py',
            libraries: 'Python re · pathlib',
            code: `import re\t# 정규표현식 기반 토큰 추출을 위한 표준 라이브러리 임포트
from pathlib import Path\t# 불용어 파일 경로를 OS 독립적으로 다루기 위해 임포트

class TextPreprocessor:\t# 영어 소문자화·정규식 토큰화·불용어 제거 담당 클래스
    def __init__(self, stopwords=None):\t# 전처리기 초기화 (미지정 시 기본 불용어 파일 로드)
        self.stopwords = load_stopwords() if stopwords is None else set(stopwords)\t# O(1) 조회를 위해 불용어 목록을 set 자료구조로 보관
        self.token_pattern = re.compile(r"(?u)\\b\\w\\w+\\b")\t# 2글자 이상 영숫자·언더스코어 추출 (3d_x 유지, 1글자 a 탈락)

    def tokenize(self, text: str) -> list[str]:\t# 입력 문자열에서 유효 토큰 목록을 반환하는 메서드
        return [\t# 필터링된 토큰 리스트 컴프리헨션 시작
            token for token in self.token_pattern.findall(text.lower())\t# 소문자 변환 후 정규식 패턴에 매칭되는 토큰 순회
            if token not in self.stopwords\t# a4-1-en-v1 불용어 집합에 속한 기능어 제외
        ]\t# 최종 유효 토큰 리스트 반환

tokens = [preprocessor.tokenize(doc) for doc in train_docs]\t# Train 문서 ${docCount}건 전체에 동일한 전처리 파이프라인 적용
terms = sorted({term for doc in tokens for term in doc})\t# 코퍼스 전체 고유 토큰을 추출해 알파벳 순 정렬 (|V| = ${vocabSize})
vocabulary_ = {term: i for i, term in enumerate(terms)}\t# 단어 -> 열 인덱스(0..${Math.max(0, vocabSize - 1)}) 고정 어휘 사전 생성`,
            note: '정규식 (?u)\\b\\w\\w+\\b는 scikit-learn 기본 규칙과 동일하며, 1글자 토큰은 제거하고 언더스코어/숫자 조합(3d_x)은 유지합니다.',
          },
          {
            id: 'library',
            label: '표준 라이브러리 (scikit-learn)',
            source: 'sklearn.feature_extraction.text',
            libraries: 'CountVectorizer',
            code: `from sklearn.feature_extraction.text import CountVectorizer\t# scikit-learn 텍스트 어휘·TF 벡터화 클래스 임포트

stopwords = sorted(load_stopwords())\t# a4-1-en-v1 불용어 123개를 정렬된 리스트로 준비
vectorizer = CountVectorizer(\t# A4_1 규칙과 동일한 설정으로 CountVectorizer 생성
    lowercase=True,\t# 모든 대문자를 소문자로 정규화
    token_pattern=r"(?u)\\b\\w\\w+\\b",\t# 2글자 이상 단어(숫자·언더스코어 포함)만 토큰으로 인정
    stop_words=stopwords,\t# 지정된 영어 불용어 123개 자동 필터링
)\t# Vectorizer 설정 완료
vectorizer.fit(train_docs)\t# Train 문서 ${docCount}건에서만 어휘 사전 학습 (Query 제외)
vocabulary_ = vectorizer.vocabulary_\t# 알파벳 순으로 인덱스 고정된 ${vocabSize}개 어휘 사전 획득`,
            note: 'scikit-learn의 CountVectorizer.fit()은 Train 문서만으로 어휘 사전을 학습하고 알파벳 순으로 0..|V|-1 인덱스를 고정합니다.',
          },
        ],
      };

  const step1_2: StepCodeSpec = {
    librariesSummary: 'numpy (np.zeros · np.log) · scikit-learn (TfidfTransformer)',
    variants: [
      {
        id: 'custom',
        label: 'A4_1 구현 (src/tfidf.py)',
        source: 'src/tfidf.py',
        libraries: 'numpy',
        code: `import numpy as np\t# 벡터화된 DF 집계 및 로그(ln) 연산용 NumPy 임포트

self.df_ = np.zeros(len(terms), dtype=np.float64)\t# 어휘 수(${vocabSize}) 크기의 문서 빈도 DF(t) 배열을 0.0으로 초기화
for doc_tokens in tokens:\t# Train 문서별 토큰 리스트를 하나씩 순회
    for term in set(doc_tokens):\t# set()으로 문서 내 중복 단어를 제거해 문서당 최대 1회만 카운트
        self.df_[self.vocabulary_[term]] += 1\t# 해당 단어 열 인덱스의 DF(t) 값을 1 증가

N = len(train_docs)\t# 학습 문서 총 개수 N = ${docCount} (Query는 포함하지 않음)
self.idf_ = np.log((1.0 + N) / (1.0 + self.df_)) + 1.0\t# Smooth IDF 공식 ln((1+N)/(1+df))+1 을 전체 어휘에 벡터 연산`,
        note: '분모·분자에 +1을 더하는 Smooth IDF는 df=0 나눗셈 오류를 방지하고, 마지막 +1 덕분에 모든 문서에 등장하는 단어도 가중치가 0이 되지 않습니다.',
      },
      {
        id: 'library',
        label: '표준 라이브러리 (scikit-learn)',
        source: 'sklearn.feature_extraction.text',
        libraries: 'TfidfTransformer',
        code: `from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer\t# TF 행렬 생성기 및 IDF 변환기 임포트

count_vec = CountVectorizer(token_pattern=r"(?u)\\b\\w\\w+\\b", stop_words=stopwords)\t# Train 문서 TF 카운트용 벡터라이저 생성
X_counts = count_vec.fit_transform(train_docs)\t# (${docCount}, ${vocabSize}) 크기의 문서-단어 빈도(TF) 희소 행렬 구축

tfidf_transformer = TfidfTransformer(use_idf=True, smooth_idf=True)\t# A4_1과 동일한 Smooth IDF(ln((1+N)/(1+df))+1) 모드 설정
tfidf_transformer.fit(X_counts)\t# Train TF 행렬만으로 단어별 DF와 Smooth IDF 학습
idf_weights = tfidf_transformer.idf_\t# 고정된 길이 ${vocabSize}의 Smooth IDF 가중치 벡터 추출`,
        note: 'TfidfTransformer(smooth_idf=True)는 자연로그(ln) 기반 Smooth IDF를 계산하며, Query는 절대 fit()에 참여하지 않습니다.',
      },
    ],
  };

  const step1_3: StepCodeSpec = {
    librariesSummary: 'numpy (ndarray broadcasting) · scipy.sparse · scikit-learn',
    variants: [
      {
        id: 'custom',
        label: 'A4_1 구현 (src/tfidf.py)',
        source: 'src/tfidf.py',
        libraries: 'numpy',
        code: `import numpy as np\t# 2차원 문서-단어 행렬(DTM) 생성 및 브로드캐스팅 곱셈용 임포트

def count_matrix(self, raw_documents):\t# 문서 목록을 (문서 수 × 어휘 수) TF 행렬로 변환하는 메서드
    docs = list(raw_documents)\t# 이터러블 입력을 안전하게 리스트로 변환해 길이 확보
    counts = np.zeros((len(docs), self.n_features_in_), dtype=np.float64)\t# (${docCount}, ${vocabSize}) 크기의 영행렬(0.0) 할당
    for row, doc in enumerate(docs):\t# 각 문서의 행 번호(row)와 원문(doc) 순회
        for token in self.preprocessor.tokenize(doc):\t# 문서를 전처리해 유효 토큰 추출
            col = self.vocabulary_.get(token)\t# 고정 어휘 사전에서 단어의 열 인덱스 조회 (없으면 None)
            if col is not None:\t# 어휘 사전에 존재하는 단어인 경우에만 집계
                counts[row, col] += 1.0\t# 해당 (문서, 단어) 셀의 등장 횟수(TF)를 1 증가
    return counts\t# 완성된 Raw TF 행렬 반환

X_counts = vectorizer.count_matrix(train_docs)\t# Train 문서 ${docCount}건의 TF 행렬 (${docCount}×${vocabSize}) 생성
X_raw_tfidf = X_counts * vectorizer.idf_\t# (${docCount}, ${vocabSize}) × (${vocabSize},) 브로드캐스팅 곱으로 Raw TF-IDF 산출`,
        note: 'NumPy 브로드캐스팅(counts * idf_)으로 문서별 TF 행렬의 각 열에 대응하는 고정 IDF 가중치를 한 번에 곱합니다.',
      },
      {
        id: 'library',
        label: '표준 라이브러리 (scikit-learn)',
        source: 'sklearn.feature_extraction.text',
        libraries: 'TfidfVectorizer · scipy.sparse',
        code: `from sklearn.feature_extraction.text import TfidfVectorizer\t# 토큰화·TF·IDF를 통합 수행하는 scikit-learn 벡터라이저 임포트

raw_vectorizer = TfidfVectorizer(\t# L2 정규화 직전 단계(Raw TF-IDF)를 얻기 위한 인스턴스 생성
    token_pattern=r"(?u)\\b\\w\\w+\\b",\t# 2글자 이상 단어 추출 정규식 지정
    stop_words=stopwords,\t# 불용어 목록 적용
    smooth_idf=True,\t# Smooth IDF 공식 활성화
    norm=None,\t# L2 정규화를 끄고 원시 X[d, t] = tf × idf 값 유지
)\t# Raw TfidfVectorizer 설정 완료
X_raw_sparse = raw_vectorizer.fit_transform(train_docs)\t# (${docCount}×${vocabSize}) CSR 희소 행렬로 비영(non-zero) 원소만 압축 저장`,
        note: 'scikit-learn은 대부분이 0인 Raw TF-IDF 행렬을 scipy.sparse.csr_matrix 형태로 저장해 비영(non-zero) 원소만 효율적으로 보관합니다.',
      },
    ],
  };

  const step1_4: StepCodeSpec = {
    librariesSummary: 'numpy (np.linalg.norm · np.divide) · sklearn.preprocessing',
    variants: [
      {
        id: 'custom',
        label: 'A4_1 구현 (src/tfidf.py)',
        source: 'src/tfidf.py',
        libraries: 'numpy',
        code: `import numpy as np\t# 유클리드 L2 노름 계산 및 안전한 원소별 나눗셈용 NumPy 임포트

norms = np.linalg.norm(X_raw_tfidf, axis=1, keepdims=True)\t# 각 문서 행별 L2 크기 ||d_i||₂ 계산 -> shape (${docCount}, 1)
D_hat = X_raw_tfidf.copy()\t# 원본 Raw TF-IDF 행렬을 보존하기 위해 사본 생성
np.divide(D_hat, norms, out=D_hat, where=norms != 0)\t# norms가 0이 아닌 행만 ||d_i||₂로 나누어 NaN 없는 단위 벡터 D̂ 구축`,
        note: 'np.divide(..., where=norms != 0)로 빈 문서나 불용어만 있는 문서에서 0/0=NaN이 발생하지 않도록 안전하게 처리합니다.',
      },
      {
        id: 'library',
        label: '표준 라이브러리 (scikit-learn)',
        source: 'sklearn.preprocessing · TfidfVectorizer',
        libraries: 'normalize · TfidfVectorizer',
        code: `from sklearn.preprocessing import normalize\t# 행/열 단위 L1·L2 정규화 유틸리티 함수 임포트
from sklearn.feature_extraction.text import TfidfVectorizer\t# L2 정규화가 내장된 통합 TF-IDF 벡터라이저 임포트

D_hat = normalize(X_raw_sparse, norm="l2", axis=1)\t# 방법 A: Raw TF-IDF 행렬의 각 문서 행을 ||d̂||₂ = 1.0으로 정규화

vectorizer = TfidfVectorizer(\t# 방법 B: Step 1-1 ~ 1-4를 한 번에 처리하는 기본 설정
    token_pattern=r"(?u)\\b\\w\\w+\\b",\t# 2글자 이상 토큰 정규식 규칙
    stop_words=stopwords,\t# 불용어 필터링 적용
    smooth_idf=True,\t# Smooth IDF 가중치 적용
    norm="l2",\t# 각 문서 벡터를 자동으로 L2 단위 벡터로 정규화
)\t# 최종 인덱싱 벡터라이저 구성 완료
D_hat = vectorizer.fit_transform(train_docs)\t# Train 문서 ${docCount}건을 (${docCount}×${vocabSize}) 단위 벡터 인덱스 D̂로 구축`,
        note: '문서 행렬 D̂를 단위 벡터(||d̂||₂=1)로 미리 정규화해 두면 검색 시 코사인 유사도가 단순 행렬-벡터 내적(D̂ @ q̂)으로 축약됩니다.',
      },
    ],
  };

  const step2_1: StepCodeSpec = {
    librariesSummary: isKo
      ? 'konlpy / re · dict.get (Read-Only OOV Filter)'
      : 're · dict.get · scikit-learn (build_analyzer)',
    variants: [
      {
        id: 'custom',
        label: 'A4_1 구현 (src/tfidf.py)',
        source: 'src/preprocess.py · src/tfidf.py',
        libraries: 'Python re · dict.get',
        code: `query_tokens = vectorizer.preprocessor.tokenize(query)\t# Phase 1과 동일한 전처리기로 검색어 토큰화 수행

in_vocab = [tok for tok in query_tokens if tok in vectorizer.vocabulary_]\t# 고정 어휘(${vocabSize}개)에 포함된 유효 토큰 ${matchedCount}개 추출
oov_tokens = [tok for tok in query_tokens if tok not in vectorizer.vocabulary_]\t# 학습 사전에 없는 미등록어(OOV) ${oovCount}개는 인덱스 추가 없이 제외`,
        note: '검색 단계에서는 어휘 사전에 없는 OOV 토큰을 무시(vocabulary_.get(token) is None)해 Train과 Query의 벡터 차원(|V|)을 일치시킵니다.',
      },
      {
        id: 'library',
        label: '표준 라이브러리 (scikit-learn)',
        source: 'sklearn.feature_extraction.text',
        libraries: 'TfidfVectorizer.build_analyzer',
        code: `analyzer = vectorizer.build_analyzer()\t# 학습 시 설정된 소문자화·정규식·불용어 파이프라인 함수 추출
query_tokens = analyzer(query)\t# 검색어 문자열에 Train과 100% 동일한 전처리 적용

vocab = vectorizer.vocabulary_\t# Phase 1에서 고정된 읽기 전용 어휘 사전(${vocabSize}개) 참조
matched_indices = [vocab[t] for t in query_tokens if t in vocab]\t# 어휘에 존재하는 토큰만 고정 열 인덱스로 매핑 (${matchedCount}개)
oov_tokens = [t for t in query_tokens if t not in vocab]\t# 사전에 없는 OOV 토큰(${oovCount}개) 분리 및 벡터화 제외`,
        note: 'build_analyzer()는 학습 시 설정한 소문자화·정규식·불용어 규칙을 검색어에도 100% 동일하게 적용합니다.',
      },
    ],
  };

  const step2_2: StepCodeSpec = {
    librariesSummary: 'numpy (transform · np.linalg.norm) · scikit-learn (transform)',
    variants: [
      {
        id: 'custom',
        label: 'A4_1 구현 (src/tfidf.py)',
        source: 'src/tfidf.py · src/search_engine.py',
        libraries: 'numpy',
        code: `q_counts = vectorizer.count_matrix([query])\t# 검색어 1건을 고정 어휘 공간 기준 (1, ${vocabSize}) TF 벡터로 변환
q_raw = q_counts * vectorizer.idf_\t# Train에서 고정한 Smooth IDF를 그대로 곱해 Raw TF-IDF(q) 산출
q_norm = np.linalg.norm(q_raw, axis=1, keepdims=True)\t# 검색어 벡터의 L2 크기 계산 (현재 ||q||₂ = ${queryRawNorm.toFixed(4)})

q_hat = q_raw.copy()\t# 정규화 결과를 저장할 배열 복사
np.divide(q_hat, q_norm, out=q_hat, where=q_norm != 0)\t# ||q||₂ > 0이면 단위 벡터화, 0이면 영벡터 유지(NaN 방지)
query_vector = q_hat[0]\t# 1차원 최종 검색어 단위 벡터 q̂ 추출 (매칭 ${matchedCount}차원)`,
        note: '검색어 변환 시 반드시 fit_transform()이 아닌 transform()만 호출해야 Train에서 학습된 IDF와 어휘 공간이 오염되지 않습니다.',
      },
      {
        id: 'library',
        label: '표준 라이브러리 (scikit-learn)',
        source: 'sklearn.feature_extraction.text',
        libraries: 'TfidfVectorizer.transform',
        code: `q_hat = vectorizer.transform([query])\t# 반드시 transform()만 호출 -> 고정 어휘·IDF 적용 + L2 정규화 (1×${vocabSize})
is_zero_vector = (q_hat.nnz == 0)\t# 비영 원소 수(nnz)가 0이면 OOV/불용어 전용 영벡터로 판별`,
        note: 'scikit-learn의 transform([query])는 내부적으로 고정 vocabulary_ 매핑, Train idf_ 곱셈, L2 정규화를 한 번에 수행합니다.',
      },
    ],
  };

  const step2_3: StepCodeSpec = {
    librariesSummary: 'numpy (@ · np.flatnonzero · np.lexsort) · sklearn (cosine_similarity)',
    variants: [
      {
        id: 'custom',
        label: 'A4_1 구현 (src/search_engine.py)',
        source: 'src/search_engine.py',
        libraries: 'numpy',
        code: `import numpy as np\t# 행렬-벡터 내적(@) 및 결정론적 정렬용 NumPy 임포트

scores = self.doc_vectors @ query_vector\t# 단위 벡터 인덱스 D̂(${docCount}×${vocabSize})와 q̂의 내적 = 코사인 유사도 (${docCount},)
candidates = np.flatnonzero(scores > 0)\t# 유사도가 0보다 큰 문서만 선택 (영벡터 질의면 빈 배열 [] 반환)
order = np.lexsort((candidates, -scores[candidates]))\t# 1차: 유사도 내림차순(-score), 2차: 동점 시 문서 ID 오름차순 정렬
top_indices = candidates[order][:top_k]\t# 정렬된 후보 중 상위 top_k 문서 인덱스 슬라이싱 반환`,
        note: 'D̂와 q̂가 이미 L2 단위 벡터이므로 행렬-벡터 곱(@) 한 번으로 모든 문서의 코사인 유사도를 계산하며, np.lexsort로 동점 순서를 보장합니다.',
      },
      {
        id: 'library',
        label: '표준 라이브러리 (scikit-learn)',
        source: 'sklearn.metrics.pairwise',
        libraries: 'cosine_similarity · numpy',
        code: `import numpy as np\t# 양수 필터링 및 동점 정렬용 NumPy 임포트
from sklearn.metrics.pairwise import cosine_similarity\t# 희소·밀집 행렬 모두 지원하는 scikit-learn 코사인 유사도 함수 임포트

scores = cosine_similarity(D_hat, q_hat).ravel()\t# (${docCount}, 1) 코사인 유사도 행렬 계산 후 1차원 배열 (${docCount},)로 평탄화
candidates = np.flatnonzero(scores > 0)\t# 직교(0.0) 문서 및 영벡터 질의 결과 제외
order = np.lexsort((candidates, -scores[candidates]))\t# 유사도 내림차순, 동점 시 문서 번호 오름차순으로 안정 정렬
top_k_results = [(float(scores[i]), int(i)) for i in candidates[order][:top_k]]\t# 상위 top_k 결과를 (점수, 문서ID) 튜플 리스트로 반환`,
        note: 'cosine_similarity(D_hat, q_hat)는 내부적으로 정규화 후 내적을 계산하며, 영벡터 입력에도 예외 없이 0.0 점수를 안전하게 반환합니다.',
      },
    ],
  };

  return {
    'step1-1': step1_1,
    'step1-2': step1_2,
    'step1-3': step1_3,
    'step1-4': step1_4,
    'step2-1': step2_1,
    'step2-2': step2_2,
    'step2-3': step2_3,
  };
}
