"""직접 구현한 NumPy TF-IDF 벡터라이저와 scikit-learn 참조 모델 간 수치 동등성 검증 스크립트.

어휘 사전·열 순서, 원시 TF 카운트, DF, smooth IDF, Train/Test/질의 TF-IDF 행렬의
최대/평균 절대 오차를 검증하고 결과를 artifacts/tfidf_verification.json에 저장합니다.
"""

import json	# 검증 결과를 JSON 파일로 저장하기 위한 표준 라이브러리
from pathlib import Path	# OS에 독립적인 파일 경로 처리를 위한 클래스

import numpy as np	# 수치 연산 및 배열 오차 검증용 라이브러리
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer	# 비교 기준이 될 scikit-learn 참조 벡터라이저

from src.dataset import load_data	# 20 Newsgroups 전처리·분할 데이터 로더
from src.preprocess import TextPreprocessor	# 소문자화·정규식 토큰화·불용어 제거 전처리기
from src.tfidf import CustomTfidfVectorizer	# 직접 구현한 NumPy 기반 TF-IDF 벡터라이저


ROOT = Path(__file__).resolve().parent	# 현재 스크립트가 위치한 프로젝트 루트 경로


def main():	# TF-IDF 검증 전체 흐름을 실행하는 진입 함수
    """CustomTfidfVectorizer와 scikit-learn TfidfVectorizer를 대조 검증하고 결과를 저장합니다."""
    print("=== NumPy TF-IDF vs Scikit-learn ===", flush=True)	# 검증 시작 배너 출력(버퍼 즉시 비움)
    (train_docs, _), (test_docs, _), _ = load_data()	# 고정 8:2 분할된 학습·테스트 문서만 로드(레이블은 미사용)
    preprocessor = TextPreprocessor()	# 두 모델에 공통으로 쓸 전처리 인스턴스 생성
    custom = CustomTfidfVectorizer(preprocessor).fit(train_docs)	# 동일 토크나이저로 직접 구현 모델 학습(어휘·DF·IDF 계산)
    reference = TfidfVectorizer(	# 비교용 scikit-learn 참조 TF-IDF 모델 설정
        analyzer=preprocessor.tokenize, smooth_idf=True,	# 동일한 토크나이저 함수와 smooth IDF 옵션 지정
        norm="l2", sublinear_tf=False, dtype=np.float64,	# L2 정규화, 원시 TF, float64 정밀도로 조건 통일
    ).fit(train_docs)	# 동일한 학습 문서로 참조 모델 학습
    assert custom.vocabulary_ == reference.vocabulary_, "Vocabulary or column order mismatch"	# 어휘 사전과 열(인덱스) 순서가 완전히 일치하는지 검증
    counter = CountVectorizer(	# 원시 단어 빈도(TF)와 문서 빈도(DF) 대조용 카운터 생성
        analyzer=preprocessor.tokenize, vocabulary=reference.vocabulary_,	# 참조 모델과 동일한 토크나이저·어휘 순서 고정
    )
    reference_counts = counter.transform(train_docs)	# 학습 문서의 원시 TF 희소 행렬 계산
    reference_df = np.asarray((reference_counts > 0).sum(axis=0)).ravel()	# 각 단어가 등장한 문서 수(DF)를 1차원 배열로 산출
    np.testing.assert_array_equal(custom.df_, reference_df)	# 직접 계산한 DF와 sklearn 기준 DF가 완전히 같은지 검증
    np.testing.assert_allclose(custom.idf_, reference.idf_, rtol=0, atol=1e-12)	# smooth IDF 값이 절대 오차 1e-12 이내로 일치하는지 검증
    idf_error = float(np.max(np.abs(custom.idf_ - reference.idf_)))	# IDF 최대 절대 오차를 기록용 실수로 저장
    results = {}	# 데이터 그룹별 검증 결과(shape, 최대/평균 오차)를 담을 딕셔너리
    groups = {	# 검증 대상 3개 그룹(학습, 테스트, 엣지 케이스 포함 질의) 정의
        "train": train_docs, "test": test_docs,	# 학습 문서와 테스트 문서 집합
        "queries": ["space satellite launch orbit", "graphics rendering", "", "the and", "zzzzzzunseenword"],	# 일반 질의 + 빈 문자열·불용어 전용·OOV 질의
    }
    for name, docs in groups.items():	# 각 그룹에 대해 TF 카운트와 TF-IDF 행렬 오차 검증
        maximum, error_sum, count = 0.0, 0.0, 0	# 그룹 내 최대 오차, 오차 누적합, 총 원소 수 초기화
        for start in range(0, len(docs), 64):	# 대용량 밀집 행렬 동시 할당 방지를 위해 64건씩 배치 분할
            batch = docs[start:start + 64]	# 현재 배치 문서 슬라이스 추출
            counts = custom.count_matrix(batch)	# 직접 구현 모델로 배치 원시 TF 행렬 계산
            np.testing.assert_array_equal(counts, counter.transform(batch).toarray())	# 배치 TF 행렬이 CountVectorizer와 완전히 같은지 검증
            actual = custom.transform(batch)	# 직접 구현 모델로 배치 TF-IDF 행렬 계산
            expected = reference.transform(batch).toarray()	# scikit-learn 참조 모델로 동일 배치 TF-IDF 계산 후 밀집 변환
            assert actual.shape == expected.shape	# 두 TF-IDF 행렬의 차원(문서 수 × 어휘 수) 일치 확인
            errors = np.abs(actual - expected)	# 원소별 절대 오차 행렬 계산
            maximum = max(maximum, float(errors.max(initial=0)))	# 전체 배치 기준 최대 절대 오차 갱신
            error_sum += float(errors.sum())	# 평균 오차 계산을 위해 배치 절대 오차 합 누적
            count += errors.size	# 평균 오차 분모용 총 원소 수 누적
        if maximum >= 1e-6:	# 과제 허용 오차 기준(1e-6) 이상이면 실패 처리
            raise AssertionError(f"{name}: TF-IDF error {maximum} exceeds tolerance")	# 기준 초과 시 예외를 발생시켜 스크립트 종료
        results[name] = {	# 통과한 그룹의 검증 수치 저장
            "shape": [len(docs), len(custom.vocabulary_)],	# 행렬 크기 [문서 수, 어휘 수]
            "max_absolute_error": maximum, "mean_absolute_error": error_sum / max(count, 1),	# 최대 절대 오차 및 평균 절대 오차(0 나눗셈 방지)
        }
        print(f"{name}: shape={results[name]['shape']} max_error={maximum:.4e} mean_error={results[name]['mean_absolute_error']:.4e}", flush=True)	# 그룹별 검증 요약 출력
    assert np.all(custom.transform(["", "the and", "zzzzzzunseenword"]) == 0)	# 빈 문자열·불용어 전용·미등록어 입력이 영벡터로 유지되는지 검증
    result = {	# JSON 파일로 내보낼 최종 검증 보고서 딕셔너리 구성
        "status": "PASS", "threshold": 1e-6, "idf_max_error": idf_error,	# 통과 상태, 허용 오차 기준, IDF 최대 오차 기록
        "settings": {"smooth_idf": True, "sublinear_tf": False, "norm": "l2", "dtype": "float64", "analyzer": "TextPreprocessor.tokenize"},	# 비교에 사용한 하이퍼파라미터 설정 기록
        "groups": results,	# train/test/queries 그룹별 오차 결과 포함
    }
    (ROOT / "artifacts" / "tfidf_verification.json").write_text(	# 검증 결과 JSON 파일 경로 지정 및 쓰기 시작
        json.dumps(result, indent=2), encoding="utf-8",	# 2칸 들여쓰기 JSON 문자열로 UTF-8 저장
    )
    print(f"Vocabulary/TF/DF/IDF and Train/Test/query checks PASS; IDF error={idf_error:.4e}")	# 전체 검증 통과 메시지 및 IDF 오차 출력
    return result	# 호출 측에서 활용할 수 있도록 결과 딕셔너리 반환


if __name__ == "__main__":	# 이 파일을 직접 실행했을 때만 아래 코드 수행
    main()	# 메인 검증 함수 실행
