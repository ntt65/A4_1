"""NumPy 기반 TF-IDF 벡터라이저 구현 모듈.

원시 단어 빈도(TF), 스무딩된 역문서 빈도(smooth IDF), 영안전 L2 정규화를 수행합니다.
"""

import numpy as np	# 행렬 연산, 로그, L2 노름 계산을 위한 NumPy 라이브러리

from src.preprocess import TextPreprocessor	# 소문자화·토큰화·불용어 제거 전처리기


class CustomTfidfVectorizer:	# scikit-learn 없이 NumPy만으로 TF-IDF를 직접 구현한 벡터라이저 클래스
    """NumPy count TF, smooth IDF and zero-safe L2 normalization."""

    def __init__(self, preprocessor=None):	# 전처리 주입 및 학습 상태 변수 초기화 생성자
        """전처리기와 어휘/IDF/DF 상태 변수를 초기화합니다."""
        self.preprocessor = preprocessor if preprocessor is not None else TextPreprocessor()	# 전달된 전처리기가 없으면 기본 TextPreprocessor 생성
        self.vocabulary_ = {}	# {단어: 열 인덱스} 매핑 사전(알파벳 순 정렬)
        self.idf_ = np.array([], dtype=np.float64)	# 각 단어의 smooth IDF 가중치 벡터
        self.df_ = np.array([], dtype=np.float64)	# 각 단어가 등장한 문서 수(Document Frequency) 벡터
        self.n_features_in_ = 0	# 학습된 어휘 크기(행렬의 열 개수)

    def fit(self, raw_documents):	# 학습 문서 집합에서 어휘 사전·DF·smooth IDF를 학습하는 메서드
        """학습 문서로부터 정렬된 어휘 사전, 문서 빈도(DF), 스무딩 IDF를 학습합니다."""
        documents = list(raw_documents)	# 이터레이터 입력도 재순회할 수 있도록 리스트로 변환
        tokens = [self.preprocessor.tokenize(doc) for doc in documents]	# 모든 학습 문서를 전처리해 토큰 리스트로 변환
        terms = sorted({term for doc in tokens for term in doc})	# 전체 고유 단어를 추출해 알파벳 순으로 정렬(sklearn 열 순서와 일치)
        if not terms:	# 유효한 토큰이 하나도 없으면 학습 불가 오류 발생
            raise ValueError("Cannot fit an empty vocabulary")	# 빈 어휘 사전 생성 방지 예외
        self.vocabulary_ = {term: i for i, term in enumerate(terms)}	# 정렬된 각 단어에 0부터 시작하는 열 인덱스 부여
        self.n_features_in_ = len(terms)	# 전체 어휘 수 저장
        self.df_ = np.zeros(len(terms), dtype=np.float64)	# 단어별 문서 빈도(DF) 배열을 0으로 초기화
        for doc in tokens:	# 각 문서의 토큰 목록을 순회하며 DF 집계
            for term in set(doc):	# 문서 내 중복 단어를 제거해 한 문서당 최대 1회만 카운트
                self.df_[self.vocabulary_[term]] += 1	# 해당 단어의 문서 빈도 1 증가
        self.idf_ = np.log((1.0 + len(documents)) / (1.0 + self.df_)) + 1.0	# sklearn smooth_idf=True와 동일한 수식 ln((1+N)/(1+df))+1 계산
        return self	# 메서드 체이닝(fit().transform())을 위해 자기 자신 반환

    def count_matrix(self, raw_documents):	# 입력 문서를 원시 단어 빈도(TF) 2차원 행렬로 변환하는 메서드
        """문서 목록을 (문서 수, 어휘 크기) 크기의 원시 단어 빈도 행렬로 변환합니다."""
        if not self.vocabulary_:	# fit() 호출 전 변환을 시도하면 예외 발생
            raise ValueError("Fit the vectorizer before transforming documents")	# 미학습 상태 변환 방지
        documents = list(raw_documents)	# 문서 수 확인과 인덱싱을 위해 리스트로 변환
        counts = np.zeros((len(documents), self.n_features_in_), dtype=np.float64)	# (문서 수 × 어휘 수) 크기의 float64 영행렬 생성
        for row, doc in enumerate(documents):	# 각 문서를 행 인덱스와 함께 순회
            for token in self.preprocessor.tokenize(doc):	# 문서를 토큰화해 각 단어 출현 횟수 집계
                column = self.vocabulary_.get(token)	# 학습 어휘에 있는 단어인지 열 인덱스 조회(OOV는 None)
                if column is not None:	# 학습된 어휘에 포함된 단어만 반영(OOV 무시)
                    counts[row, column] += 1.0	# 해당 (문서, 단어) 위치의 원시 TF 빈도 1 증가
        return counts	# 완성된 원시 TF 행렬 반환

    def transform(self, raw_documents):	# 학습된 어휘·IDF를 적용해 L2 정규화 TF-IDF 행렬을 계산하는 메서드
        """원시 TF 행렬에 IDF 가중치를 곱하고 영벡터를 유지한 채 L2 정규화합니다."""
        weighted = self.count_matrix(raw_documents)	# 먼저 원시 TF 행렬(float64) 생성
        weighted *= self.idf_	# 브로드캐스팅으로 각 열에 IDF 가중치를 제자리 곱셈(TF × IDF)
        norms = np.linalg.norm(weighted, axis=1, keepdims=True)	# 각 문서(행)의 L2 노름을 열 벡터 형태로 계산
        np.divide(weighted, norms, out=weighted, where=norms != 0)	# 노름이 0인 빈 문서·OOV 문서는 0 나눗셈 없이 영벡터로 보존하며 정규화
        return weighted	# 행별 L2 정규화가 완료된 최종 TF-IDF 행렬 반환

    def fit_transform(self, raw_documents):	# 학습과 변환을 한 번에 실행하는 편의 메서드
        """학습 문서에 대해 어휘·IDF 학습과 TF-IDF 변환을 순서대로 수행합니다."""
        documents = list(raw_documents)	# 제너레이터 소진 방지를 위해 리스트로 구체화
        return self.fit(documents).transform(documents)	# 어휘·IDF 학습 후 동일 문서의 TF-IDF 행렬 반환
