"""NumPy 기반 TF-IDF 벡터라이저 구현 모듈.

원시 단어 빈도(TF), 스무딩된 역문서 빈도(smooth IDF), 영안전 L2 정규화를 수행합니다.
"""

import numpy as np

from src.preprocess import TextPreprocessor


class CustomTfidfVectorizer:
    """NumPy count TF, smooth IDF and zero-safe L2 normalization."""

    def __init__(self, preprocessor=None):
        """전처리기와 어휘/IDF/DF 상태 변수를 초기화합니다."""
        self.preprocessor = preprocessor if preprocessor is not None else TextPreprocessor()
        self.vocabulary_ = {}
        self.idf_ = np.array([], dtype=np.float64)
        self.df_ = np.array([], dtype=np.float64)
        self.n_features_in_ = 0

    def fit(self, raw_documents):
        """학습 문서로부터 정렬된 어휘 사전, 문서 빈도(DF), 스무딩 IDF를 학습합니다."""
        documents = list(raw_documents)
        tokens = [self.preprocessor.tokenize(doc) for doc in documents]
        terms = sorted({term for doc in tokens for term in doc})
        if not terms:
            raise ValueError("Cannot fit an empty vocabulary")
        self.vocabulary_ = {term: i for i, term in enumerate(terms)}
        self.n_features_in_ = len(terms)
        self.df_ = np.zeros(len(terms), dtype=np.float64)
        # 문서 내 중복 단어를 제거해 각 단어가 등장한 문서 수(DF)만 집계
        for doc in tokens:
            for term in set(doc):
                self.df_[self.vocabulary_[term]] += 1
        self.idf_ = np.log((1.0 + len(documents)) / (1.0 + self.df_)) + 1.0
        return self

    def count_matrix(self, raw_documents):
        """문서 목록을 (문서 수, 어휘 크기) 크기의 원시 단어 빈도 행렬로 변환합니다."""
        if not self.vocabulary_:
            raise ValueError("Fit the vectorizer before transforming documents")
        documents = list(raw_documents)
        counts = np.zeros((len(documents), self.n_features_in_), dtype=np.float64)
        for row, doc in enumerate(documents):
            for token in self.preprocessor.tokenize(doc):
                column = self.vocabulary_.get(token)
                if column is not None:
                    counts[row, column] += 1.0
        return counts

    def transform(self, raw_documents):
        """원시 TF 행렬에 IDF 가중치를 곱하고 영벡터를 유지한 채 L2 정규화합니다."""
        weighted = self.count_matrix(raw_documents)
        weighted *= self.idf_
        norms = np.linalg.norm(weighted, axis=1, keepdims=True)
        # 노름이 0인 빈 문서나 미등록어 전용 문서는 0 나눗셈 없이 0으로 보존
        np.divide(weighted, norms, out=weighted, where=norms != 0)
        return weighted

    def fit_transform(self, raw_documents):
        """학습 문서에 대해 어휘·IDF 학습과 TF-IDF 변환을 순서대로 수행합니다."""
        documents = list(raw_documents)
        return self.fit(documents).transform(documents)
