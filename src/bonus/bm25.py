"""NumPy BM25 with positive Robertson-Sparck Jones IDF.

Okapi BM25 점수 계산기와 3문서 토이 코퍼스 수작업 검증 함수를 제공합니다.
"""

import math	# 토이 코퍼스 수작업 검증용 표준 로그 함수(math.log)
from collections import Counter	# 문서별 단어 빈도·DF·질의어 빈도 집계용 카운터

import numpy as np	# 벡터화된 BM25 점수 계산 및 오차 검증용 라이브러리


class BM25Okapi:	# TF 포화(k1)와 문서 길이 보정(b)을 반영하는 Okapi BM25 검색 스코어러
    """Okapi BM25 기반 문서 검색 스코어러."""

    def __init__(self, corpus_tokens, k1=1.5, b=0.75):	# 코퍼스 토큰 목록으로 문서 길이·avgdl·DF·BM25 IDF를 사전 계산
        """코퍼스 토큰열로부터 문서 길이, 평균 길이, DF 및 스무딩 IDF를 계산합니다."""
        if not np.isfinite(k1) or k1 <= 0 or not np.isfinite(b) or not 0 <= b <= 1:	# 하이퍼파라미터 유효성(k1>0, 0<=b<=1, 유한 실수) 검증
            raise ValueError("BM25 requires k1 > 0 and 0 <= b <= 1")	# 잘못된 BM25 파라미터 차단 예외
        self.k1 = k1	# 단어 빈도 포화 강도 파라미터(기본 1.5)
        self.b = b	# 문서 길이 정규화 강도 파라미터(기본 0.75)
        self.corpus_size = len(corpus_tokens)	# 전체 문서 수 N 저장
        self.doc_lens = np.array([len(doc) for doc in corpus_tokens], dtype=np.float64)	# 각 문서의 토큰 길이 |d| 배열 계산
        self.avgdl = float(self.doc_lens.mean()) if self.corpus_size else 0.0	# 코퍼스 평균 문서 길이 avgdl 계산(빈 코퍼스는 0)
        self.doc_freqs = [dict(Counter(document)) for document in corpus_tokens]	# 문서별 {단어: 빈도} 사전 목록 생성
        self.df = Counter(term for document in self.doc_freqs for term in document)	# 각 단어가 등장한 문서 수 df(t) 집계
        self.idf = {	# 고빈도 단어에서 음수 IDF가 나오지 않도록 log(1 + (N-df+0.5)/(df+0.5)) 스무딩 적용
            term: float(np.log1p((self.corpus_size - count + 0.5) / (count + 0.5)))	# Robertson-Sparck Jones 양수 스무딩 IDF 계산
            for term, count in self.df.items()	# 코퍼스의 모든 고유 단어에 대해 계산
        }

    def score(self, query_tokens):	# 질의 토큰열에 대해 모든 문서의 Okapi BM25 점수를 벡터 계산하는 메서드
        """Repeated query terms contribute repeatedly, matching query term counts."""
        scores = np.zeros(self.corpus_size, dtype=np.float64)	# 전체 문서 점수 배열을 0으로 초기화
        if self.avgdl == 0:	# 모든 문서가 비어 있으면 0 나눗셈 없이 영벡터 즉시 반환
            return scores	# 빈 코퍼스 조기 반환
        length_penalty = self.k1 * (1.0 - self.b + self.b * self.doc_lens / self.avgdl)	# 문서 길이 보정항 k1*(1 - b + b*|d|/avgdl) 계산
        for term, query_count in Counter(query_tokens).items():	# 고유 질의어와 질의 내 반복 횟수 c_{q,t}를 순회
            if term not in self.idf:	# 코퍼스에 없는 미등록 질의어(OOV)는 건너뜀
                continue	# 다음 질의어로 이동
            frequencies = np.array(	# 현재 질의어가 각 문서에 등장한 빈도 tf(t, d) 벡터 구성
                [document.get(term, 0) for document in self.doc_freqs],	# 문서별 출현 횟수 조회(없으면 0)
                dtype=np.float64,	# float64 정밀도 배열로 생성
            )
            numerator = query_count * self.idf[term] * frequencies * (self.k1 + 1.0)	# BM25 분자: c_{q,t} * IDF * tf * (k1 + 1)
            denominator = frequencies + length_penalty	# BM25 분모: tf + k1*(1 - b + b*|d|/avgdl)
            scores += np.divide(	# 분모가 0인 위치는 0으로 안전하게 나누어 문서별 점수에 누적
                numerator, denominator, out=np.zeros_like(frequencies),	# 0 나눗셈 방지용 기본 출력 배열 지정
                where=denominator != 0,	# 분모가 0이 아닌 원소만 나눗셈 수행
            )
        return scores	# 모든 문서의 최종 BM25 점수 배열 반환


def verify_bm25_toy_example():	# 3개 문서 토이 코퍼스로 BM25 구현을 수작업 공식 기대값과 검증하는 함수
    """3문서 토이 코퍼스로 BM25 계산 결과를 수작업 기대값과 대조 검증합니다."""
    corpus = [["cat", "sat", "sat"], ["cat", "dog"], ["dog"]]	# 길이가 다른 3문서 토이 코퍼스(N=3, avgdl=2)
    scores = BM25Okapi(corpus, k1=1.5, b=0.75).score(["cat", "sat"])	# 구현된 BM25Okapi로 질의 ["cat", "sat"] 점수 계산
    cat_idf = math.log(1.0 + 1.5 / 2.5)	# 수작업 계산: N=3, df(cat)=2 -> ln(1 + (3-2+0.5)/(2+0.5))
    sat_idf = math.log(1.0 + 2.5 / 1.5)	# 수작업 계산: N=3, df(sat)=1 -> ln(1 + (3-1+0.5)/(1+0.5))
    expected = np.array([	# 각 문서별 수작업 기대 BM25 점수 벡터
        cat_idf * 2.5 / (1.0 + 1.5 * 1.375)	# 문서0(|d|=3, 길이비율 1.375): cat 기여분
        + sat_idf * 5.0 / (2.0 + 1.5 * 1.375),	# 문서0: sat(tf=2) 기여분 합산
        cat_idf,	# 문서1(|d|=2=avgdl, cat tf=1): 분자·분모 약분되어 cat_idf와 동일
        0.0,	# 문서2: 질의어(cat, sat) 미출현으로 0점
    ])
    max_error = float(np.max(np.abs(scores - expected)))	# 구현값과 수작업 기대값 사이의 최대 절대 오차 계산
    if max_error >= 1e-6:	# 허용 오차 1e-6 이상이면 검증 실패 예외 발생
        raise AssertionError(f"BM25 toy error exceeds tolerance: {max_error}")	# 오차 기준 초과 시 중단
    return {	# bonus_metrics.json에 기록할 토이 검증 리포트 딕셔너리 반환
        "corpus": corpus,	# 검증에 사용한 토이 코퍼스
        "query": ["cat", "sat"],	# 검증 질의 토큰
        "k1": 1.5,	# 사용한 k1 파라미터
        "b": 0.75,	# 사용한 b 파라미터
        "expected_scores": expected.tolist(),	# 수작업 기대 점수 목록
        "actual_scores": scores.tolist(),	# 실제 구현 계산 점수 목록
        "max_absolute_error": max_error,	# 최대 절대 오차
        "tolerance": 1e-6,	# 통과 허용 기준
        "passed": True,	# 검증 통과 여부
    }


def test_bm25_toy_example():	# 동일 길이(2토큰) 3문서 토이 코퍼스용 호환 헬퍼 함수
    """Retain the supplied helper's original equal-length corpus and query."""
    corpus = [["cat", "sat"], ["cat", "dog"], ["dog", "sat"]]	# 동일 길이 3문서 토이 코퍼스 정의
    return BM25Okapi(corpus, k1=1.5, b=0.75).score(["cat"])	# 단일 단어 질의 ["cat"]의 BM25 점수 배열 반환
