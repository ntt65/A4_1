"""코사인 유사도 기반 Top-K 문서 검색 엔진 및 인덱스 직렬화 모듈."""

import os
import pickle
import tempfile
from numbers import Integral
from pathlib import Path

import numpy as np


INDEX_PATH = Path(__file__).resolve().parents[1] / "artifacts" / "index.pkl"


def rank_scores(scores, top_k=5):
    """양수 점수 문서만 추려 점수 내림차순·문서 ID 오름차순으로 상위 top_k 인덱스를 반환합니다."""
    if isinstance(top_k, bool) or not isinstance(top_k, Integral):
        raise TypeError("top_k must be an integer")
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    scores = np.asarray(scores)
    candidates = np.flatnonzero(scores > 0)
    # 후보가 top_k보다 많으면 np.partition으로 경계값 이상만 남겨 정렬 비용 절감
    if len(candidates) > top_k:
        boundary = np.partition(scores[candidates], -top_k)[-top_k]
        candidates = candidates[scores[candidates] >= boundary]
    # 점수 동점 시 문서 ID가 작은 순서로 결정적 정렬
    order = np.lexsort((candidates, -scores[candidates]))
    return candidates[order][:top_k]


class SearchEngine:
    """L2 정규화된 TF-IDF 문서 벡터 행렬을 이용해 코사인 유사도 검색을 수행하는 엔진."""

    def __init__(self, vectorizer, train_docs):
        """벡터라이저와 학습 문서 목록을 받아 정규화된 문서 벡터 행렬을 구축합니다."""
        self.vectorizer = vectorizer
        self.docs = list(train_docs)
        self.doc_vectors = vectorizer.transform(self.docs)

    def search(self, query, top_k=5):
        """질의에 대해 코사인 유사도 상위 top_k건의 (점수, 문서 ID, 150자 스니펫)을 반환합니다."""
        query_vector = self.vectorizer.transform([query])[0]
        # 문서·질의 벡터 모두 L2 정규화되어 있으므로 내적이 곧 코사인 유사도
        scores = self.doc_vectors @ query_vector
        indices = rank_scores(scores, top_k)
        return [(float(scores[i]), int(i), " ".join(self.docs[i].split())[:150])
                for i in indices]

    def save(self, path=INDEX_PATH):
        """검색 엔진 인스턴스를 임시 파일 경유(atomic replace) 방식으로 pickle 저장합니다."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                temporary = stream.name
                pickle.dump(self, stream, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(temporary, path)
        finally:
            if temporary is not None and os.path.exists(temporary):
                os.unlink(temporary)

    @classmethod
    def load(cls, path=INDEX_PATH):
        """저장된 pickle 파일에서 SearchEngine 인스턴스를 로드하고 타입을 검증합니다."""
        with Path(path).open("rb") as stream:
            engine = pickle.load(stream)
        if not isinstance(engine, cls):
            raise ValueError("File does not contain a SearchEngine")
        return engine
