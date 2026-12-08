"""Posting lists over nonzero, normalized TF-IDF document weights.

밀집 TF-IDF 행렬에서 0이 아닌 항만 포스팅 리스트로 구축해 희소 내적 기반 코사인 검색을 가속합니다.
"""

import numpy as np


class InvertedIndex:
    """단어별 (문서 ID, 정규화 TF-IDF 가중치) 포스팅 리스트를 저장하는 역색인 클래스."""

    def __init__(self, n_docs):
        """문서 수를 검증하고 빈 포스팅 맵과 어휘 차원 상태를 초기화합니다."""
        if n_docs < 0:
            raise ValueError("Document count must be nonnegative")
        self.n_docs = n_docs
        self.n_features = None
        self.index = {}

    def build_from_dense(self, tfidf_matrix):
        """2차원 밀집 TF-IDF 행렬에서 0이 아닌 원소만 추출해 단어별 포스팅 리스트를 구축합니다."""
        matrix = np.asarray(tfidf_matrix)
        if matrix.ndim != 2 or matrix.shape[0] != self.n_docs:
            raise ValueError("TF-IDF matrix must have one row per document")
        postings = {}
        for document_id, row in enumerate(matrix):
            for term_id in np.flatnonzero(row):
                postings.setdefault(int(term_id), []).append(
                    (document_id, float(row[term_id]))
                )
        self.index = postings
        self.n_features = matrix.shape[1]
        return self

    def search(self, q_vec):
        """질의 벡터에서 0이 아닌 단어의 포스팅만 순회해 전체 문서의 코사인 유사도 벡터를 반환합니다."""
        query = np.asarray(q_vec, dtype=np.float64)
        if self.n_features is None:
            raise ValueError("Build the inverted index before searching")
        if query.ndim != 1 or len(query) != self.n_features:
            raise ValueError("Query vector must match the indexed vocabulary")
        if not np.isfinite(query).all():
            raise ValueError("Query vector must contain finite values")
        scores = np.zeros(self.n_docs, dtype=np.float64)
        # 질의에 존재하는 단어의 포스팅 리스트만 누적해 불필요한 0 항 곱셈 생략
        for term_id in np.flatnonzero(query):
            for document_id, weight in self.index.get(int(term_id), ()):
                scores[document_id] += weight * query[term_id]
        return scores
