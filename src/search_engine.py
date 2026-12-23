"""코사인 유사도 기반 Top-K 문서 검색 엔진 및 인덱스 직렬화 모듈."""

import os	# 임시 파일 원자적 교체(replace) 및 정리(unlink)용 표준 라이브러리
import pickle	# SearchEngine 객체 직렬화·역직렬화용 표준 라이브러리
import tempfile	# 안전한 인덱스 저장을 위한 임시 파일 생성 모듈
from numbers import Integral	# Python int·NumPy 정수형을 포괄해 검증하기 위한 추상 기저 클래스
from pathlib import Path	# 인덱스 파일 경로 관리를 위한 클래스

import numpy as np	# 행렬-벡터 내적, partition, lexsort 연산용 라이브러리


INDEX_PATH = Path(__file__).resolve().parents[1] / "artifacts" / "index.pkl"	# 기본 저장 인덱스(pickle) 경로


def rank_scores(scores, top_k=5):	# 점수 배열에서 양수 문서 상위 top_k 인덱스를 결정적으로 선별하는 함수
    """양수 점수 문서만 추려 점수 내림차순·문서 ID 오름차순으로 상위 top_k 인덱스를 반환합니다."""
    if isinstance(top_k, bool) or not isinstance(top_k, Integral):	# bool(int 하위 타입) 제외 정수형 여부 검증
        raise TypeError("top_k must be an integer")	# 정수가 아니면 TypeError 발생
    if top_k <= 0:	# 양의 정수가 아닌 top_k 입력 차단
        raise ValueError("top_k must be positive")	# 0 이하 값에 ValueError 발생
    scores = np.asarray(scores)	# 리스트 등 입력을 NumPy 1차원 배열로 변환
    candidates = np.flatnonzero(scores > 0)	# 코사인 유사도가 양수(>0)인 문서 인덱스만 후보로 추출
    if len(candidates) > top_k:	# 후보가 top_k보다 많으면 전체 정렬 대신 partition으로 경계값 이상만 선별
        boundary = np.partition(scores[candidates], -top_k)[-top_k]	# 상위 top_k 경계에 해당하는 점수 임계값 추출
        candidates = candidates[scores[candidates] >= boundary]	# 경계 동점 문서를 포함해 후보 집합 축소
    order = np.lexsort((candidates, -scores[candidates]))	# 1순위 점수 내림차순(-scores), 2순위 문서 ID 오름차순(candidates) 정렬
    return candidates[order][:top_k]	# 결정적 순서로 정렬된 상위 top_k 문서 ID 배열 반환


class SearchEngine:	# 정규화된 문서 TF-IDF 행렬로 코사인 유사도 검색과 인덱스 저장/로드를 담당하는 클래스
    """L2 정규화된 TF-IDF 문서 벡터 행렬을 이용해 코사인 유사도 검색을 수행하는 엔진."""

    def __init__(self, vectorizer, train_docs):	# 학습된 벡터라이저와 문서 목록으로 검색 행렬을 구축하는 생성자
        """벡터라이저와 학습 문서 목록을 받아 정규화된 문서 벡터 행렬을 구축합니다."""
        self.vectorizer = vectorizer	# 질의 변환에 재사용할 학습 완료 TF-IDF 벡터라이저 저장
        self.docs = list(train_docs)	# 스니펫 반환용 원문 문서 리스트 저장
        self.doc_vectors = vectorizer.transform(self.docs)	# 전체 학습 문서의 L2 정규화 TF-IDF 행렬 미리 계산

    def search(self, query, top_k=5):	# 질의 문자열로 상위 top_k 유사 문서를 검색하는 메서드
        """질의에 대해 코사인 유사도 상위 top_k건의 (점수, 문서 ID, 150자 스니펫)을 반환합니다."""
        query_vector = self.vectorizer.transform([query])[0]	# 질의를 고정 어휘·IDF로 L2 정규화 벡터 변환
        scores = self.doc_vectors @ query_vector	# 문서·질의 모두 L2 정규화되어 있으므로 행렬-벡터 내적이 곧 코사인 유사도
        indices = rank_scores(scores, top_k)	# 양수 점수 문서 중 상위 top_k 인덱스 선택
        return [(float(scores[i]), int(i), " ".join(self.docs[i].split())[:150])	# (점수, 문서 ID, 공백 정리된 앞 150자 스니펫) 튜플 목록 구성
                for i in indices]	# 선별된 상위 문서 인덱스 순서대로 반환

    def save(self, path=INDEX_PATH):	# 검색 엔진 전체 상태를 손상 없이 디스크에 저장하는 메서드
        """검색 엔진 인스턴스를 임시 파일 경유(atomic replace) 방식으로 pickle 저장합니다."""
        path = Path(path)	# 문자열 경로도 Path 객체로 통일
        path.parent.mkdir(parents=True, exist_ok=True)	# 저장 대상 부모 디렉터리가 없으면 생성
        temporary = None	# 예외 시 정리를 위해 임시 파일 경로 변수 초기화
        try:	# 쓰기 도중 중단되어도 기존 인덱스 파일이 깨지지 않도록 임시 파일 경유
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:	# 같은 디렉터리에 임시 파일 생성(원자적 교체 보장)
                temporary = stream.name	# 생성된 임시 파일 경로 기록
                pickle.dump(self, stream, protocol=pickle.HIGHEST_PROTOCOL)	# 최고 프로토콜 버전으로 객체 직렬화 저장
            os.replace(temporary, path)	# 임시 파일을 최종 인덱스 경로로 원자적 교체
        finally:	# 교체 실패·예외 발생 시 남은 임시 파일 정리
            if temporary is not None and os.path.exists(temporary):	# 임시 파일이 아직 디스크에 남아 있으면
                os.unlink(temporary)	# 잔여 임시 파일 삭제

    @classmethod	# 인스턴스 생성 없이 클래스에서 직접 로드할 수 있도록 클래스 메서드로 정의
    def load(cls, path=INDEX_PATH):	# 디스크에 저장된 pickle 인덱스를 불러오는 메서드
        """저장된 pickle 파일에서 SearchEngine 인스턴스를 로드하고 타입을 검증합니다."""
        with Path(path).open("rb") as stream:	# 저장된 인덱스 파일을 바이너리 읽기 모드로 열기
            engine = pickle.load(stream)	# 직렬화된 객체 역직렬화
        if not isinstance(engine, cls):	# 로드한 객체가 SearchEngine 인스턴스인지 타입 검증
            raise ValueError("File does not contain a SearchEngine")	# 다른 타입 파일 로드 방지 예외
        return engine	# 복원된 SearchEngine 인스턴스 반환
