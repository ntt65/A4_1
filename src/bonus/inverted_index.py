"""Posting lists over nonzero, normalized TF-IDF document weights.

밀집 TF-IDF 행렬에서 0이 아닌 항만 포스팅 리스트로 구축해 희소 내적 기반 코사인 검색을 가속합니다.
"""

import numpy as np	# 0이 아닌 원소 추출(flatnonzero) 및 점수 배열 관리용 라이브러리


class InvertedIndex:	# 단어 ID별로 (문서 ID, 정규화 TF-IDF 가중치) 포스팅 리스트를 저장하는 역색인 클래스
    """단어별 (문서 ID, 정규화 TF-IDF 가중치) 포스팅 리스트를 저장하는 역색인 클래스."""

    def __init__(self, n_docs):	# 전체 문서 수 검증 및 내부 인덱스 상태 초기화 생성자
        """문서 수를 검증하고 빈 포스팅 맵과 어휘 차원 상태를 초기화합니다."""
        if n_docs < 0:	# 음수 문서 수 입력 차단
            raise ValueError("Document count must be nonnegative")	# 잘못된 문서 수 예외 발생
        self.n_docs = n_docs	# 인덱싱 대상 전체 문서 수 N 저장
        self.n_features = None	# 어휘 크기 |V| (인덱스 구축 전에는 None)
        self.index = {}	# {단어 ID: [(문서 ID, 정규화 TF-IDF 가중치), ...]} 포스팅 맵

    def build_from_dense(self, tfidf_matrix):	# 2차원 밀집 TF-IDF 행렬에서 비영 항만 추출해 역색인을 구축하는 메서드
        """2차원 밀집 TF-IDF 행렬에서 0이 아닌 원소만 추출해 단어별 포스팅 리스트를 구축합니다."""
        matrix = np.asarray(tfidf_matrix)	# 입력을 NumPy 배열로 변환
        if matrix.ndim != 2 or matrix.shape[0] != self.n_docs:	# 2차원 행렬 여부 및 행 개수(n_docs) 일치 검증
            raise ValueError("TF-IDF matrix must have one row per document")	# 행렬 형태 불일치 예외 발생
        postings = {}	# 새로 구축할 포스팅 딕셔너리 초기화(재구축 시 기존 데이터 교체)
        for document_id, row in enumerate(matrix):	# 각 문서(행)를 순회
            for term_id in np.flatnonzero(row):	# 현재 문서에서 가중치가 0이 아닌 단어 열 인덱스만 추출
                postings.setdefault(int(term_id), []).append(	# 단어별 포스팅 리스트를 가져오거나 생성해 항목 추가
                    (document_id, float(row[term_id]))	# (문서 ID, 정규화 TF-IDF 가중치) 쌍 저장
                )
        self.index = postings	# 완성된 포스팅 맵 반영
        self.n_features = matrix.shape[1]	# 인덱싱된 어휘 차원 수 저장
        return self	# 메서드 체이닝을 위해 자기 자신 반환

    def search(self, q_vec):	# 질의의 비영 단어 포스팅만 누적해 코사인 유사도 점수를 계산하는 메서드
        """질의 벡터에서 0이 아닌 단어의 포스팅만 순회해 전체 문서의 코사인 유사도 벡터를 반환합니다."""
        query = np.asarray(q_vec, dtype=np.float64)	# 질의 벡터를 float64 1차원 배열로 변환
        if self.n_features is None:	# 인덱스 구축 전 검색 호출 방지
            raise ValueError("Build the inverted index before searching")	# 미구축 상태 예외 발생
        if query.ndim != 1 or len(query) != self.n_features:	# 질의 벡터 차원이 인덱싱된 어휘 크기와 일치하는지 검증
            raise ValueError("Query vector must match the indexed vocabulary")	# 차원 불일치 예외 발생
        if not np.isfinite(query).all():	# NaN·Inf 등 비유한 값 입력 차단
            raise ValueError("Query vector must contain finite values")	# 비정상 수치 예외 발생
        scores = np.zeros(self.n_docs, dtype=np.float64)	# 전체 문서 점수 배열을 0으로 초기화(O(N))
        for term_id in np.flatnonzero(query):	# 질의에 실제 등장한(0이 아닌) 단어만 순회해 불필요한 0 항 곱셈 생략
            for document_id, weight in self.index.get(int(term_id), ()):	# 해당 단어의 포스팅 리스트에 있는 후보 문서만 순회
                scores[document_id] += weight * query[term_id]	# 희소 내적 항(문서 가중치 × 질의 가중치)을 문서 점수에 누적
        return scores	# 밀집 행렬 곱과 수치적으로 동일한 전체 문서 코사인 유사도 벡터 반환
