"""Run the three bonus experiments on the same training split and queries.

TF 변형 3종 비교, Okapi BM25 수작업 검증 및 검색 비교, 역색인 동치성·지연 시간 측정을
실행하고 결과를 artifacts/bonus_metrics.json에 저장합니다.
"""

import json	# 보너스 실험 측정 결과를 JSON 파일로 저장하기 위한 표준 라이브러리
from pathlib import Path	# artifacts 저장 경로 계산용 클래스
from statistics import median	# 반복 측정한 질의 지연 시간의 중앙값 산출 함수
from time import perf_counter	# 고해상도 단조 시계 기반 실행 시간 측정 함수

import numpy as np	# 배열 연산, L2 정규화, 오차·순위 일치 검증용 라이브러리
from scipy.sparse import csr_matrix	# TF 변형 분류 학습용 희소 CSR 행렬 변환기
from sklearn.linear_model import LogisticRegression	# TF 변형별 분류 성능 비교용 선형 분류기
from sklearn.metrics import accuracy_score, f1_score	# TF 변형별 정확도·Macro-F1 평가 함수
from threadpoolctl import threadpool_limits	# BLAS 스레드 수(2) 고정으로 측정 조건 통일

from src.bonus.bm25 import BM25Okapi, verify_bm25_toy_example	# Okapi BM25 스코어러 및 3문서 토이 수작업 검증 함수
from src.bonus.inverted_index import InvertedIndex	# TF-IDF 희소 내적 가속용 역색인 클래스
from src.bonus.tf_variations import apply_tf_variant, compute_variant_tfidf	# Raw/Log/Double TF 변형 적용 함수
from src.search_engine import rank_scores	# 양수 점수 기준 결정적 Top-K 랭킹 함수


ARTIFACTS = Path(__file__).resolve().parents[2] / "artifacts"	# 프로젝트 루트 하위 artifacts 디렉터리 경로
QUERIES = [	# 4개 카테고리 주제에 대응하는 공통 평가 질의 목록
    "space satellite launch orbit",	# sci.space 주제 질의
    "computer graphics rendering image",	# comp.graphics 주제 질의
    "baseball pitcher season game",	# rec.sport.baseball 주제 질의
    "middle east peace politics",	# talk.politics.mideast 주제 질의
]


def _top_results(scores, top_k=5):	# 점수 배열에서 상위 top_k 결과를 JSON 직렬화 형식으로 변환하는 내부 헬퍼
    """점수 배열에서 상위 top_k 문서 ID와 점수를 JSON 직렬화 가능한 딕셔너리 리스트로 반환합니다."""
    return [	# 공개 산출물 정책에 따라 원문 스니펫 없이 doc_id와 score만 저장
        {
            "doc_id": int(document_id),	# 학습셋 기준 0 기반 문서 ID
            "score": float(scores[document_id]),	# 해당 문서의 검색 점수(코사인 유사도 또는 BM25)
        }
        for document_id in rank_scores(scores, top_k)	# 결정적 정렬된 상위 top_k 문서 ID 순회
    ]


def _normalize_with_idf(counts, vectorizer, variant):	# 미리 계산된 빈도 행렬에 TF 변형·IDF·L2 정규화를 적용하는 내부 헬퍼
    """단어 빈도 행렬에 TF 변형, 학습된 IDF, 영안전 L2 정규화를 순차 적용합니다."""
    apply_tf_variant(counts, variant)	# 지정된 TF 변형(raw/log/double) 제자리 적용
    counts *= vectorizer.idf_	# 학습된 smooth IDF 가중치 곱셈
    norms = np.linalg.norm(counts, axis=1, keepdims=True)	# 행별 L2 노름 계산
    np.divide(counts, norms, out=counts, where=norms != 0)	# 영벡터 안전 L2 정규화 수행
    return counts	# 정규화된 TF-IDF 행렬 반환


def _compare_tf_variants(vec, train_docs, y_train, test_docs, y_test, raw_matrix):	# 3가지 TF 변형의 분류 성능과 Top-5 검색 순위 변화를 비교하는 함수
    """raw, log, double TF 변형별 분류 성능과 Top-5 검색 결과 겹침 비율을 비교합니다."""
    results = {}	# 변형별 분류 지표·검색 결과·겹침 비율을 저장할 딕셔너리
    test_counts = vec.count_matrix(test_docs)	# 테스트 문서 원시 TF 행렬을 한 번만 계산해 변형 간 재사용
    for variant in ("raw", "log", "double"):	# 세 가지 TF 변형을 순차 실험
        print(f"[TF variant] {variant}", flush=True)	# 현재 실행 중인 TF 변형 이름 출력
        train_matrix = raw_matrix	# raw 변형은 이미 계산된 학습 TF-IDF 행렬 그대로 재사용
        if variant != "raw":	# log/double 변형일 때만 학습 TF-IDF 행렬 새로 생성
            train_matrix = compute_variant_tfidf(train_docs, vec, variant)	# 변형 TF 기반 학습 TF-IDF 행렬 계산
        test_matrix = _normalize_with_idf(test_counts.copy(), vec, variant)	# 테스트 원시 빈도 복사본에 동일 변형·IDF·L2 적용
        classifier = LogisticRegression(max_iter=1000, random_state=42)	# 동일 설정의 Logistic Regression 분류기 생성
        classifier.fit(csr_matrix(train_matrix), y_train)	# 변형 TF-IDF 행렬로 분류기 학습
        prediction = classifier.predict(csr_matrix(test_matrix))	# 테스트셋 예측 수행
        rankings = {}	# 4개 평가 질의별 Top-5 검색 결과를 담을 딕셔너리
        for query in QUERIES:	# 각 주제 질의에 대해 해당 TF 변형으로 검색 실행
            query_vector = compute_variant_tfidf([query], vec, variant)[0]	# 질의도 동일한 TF 변형·IDF·L2로 벡터화
            rankings[query] = _top_results(train_matrix @ query_vector)	# 코사인 유사도 Top-5 문서 ID·점수 기록
        results[variant] = {	# 현재 변형의 분류 정확도, Macro-F1, 검색 결과 저장
            "accuracy": float(accuracy_score(y_test, prediction)),	# 테스트셋 정확도
            "macro_f1": float(f1_score(y_test, prediction, average="macro")),	# 테스트셋 Macro-F1
            "search_results": rankings,	# 4개 질의의 Top-5 검색 결과
        }
        print(	# 변형별 분류 성능 콘솔 출력
            f"  Accuracy={results[variant]['accuracy']:.6f}, "	# 소수 6자리 정확도
            f"Macro-F1={results[variant]['macro_f1']:.6f}",	# 소수 6자리 Macro-F1
            flush=True,	# 출력 버퍼 즉시 비움
        )
        del train_matrix, test_matrix, classifier	# 대용량 밀집 행렬 메모리를 다음 변형 전에 즉시 해제
    for variant, variant_results in results.items():	# 각 변형의 Top-5 집합이 raw 기준과 얼마나 겹치는지 비율 계산
        overlaps = {}	# 질의별 Top-5 집합 일치율 딕셔너리
        for query in QUERIES:	# 4개 평가 질의 순회
            raw_ids = {item["doc_id"] for item in results["raw"]["search_results"][query]}	# raw 기준 Top-5 문서 ID 집합
            variant_ids = {item["doc_id"] for item in variant_results["search_results"][query]}	# 현재 변형 Top-5 문서 ID 집합
            overlaps[query] = len(raw_ids & variant_ids) / len(raw_ids) if raw_ids else 1.0	# 교집합 크기 / raw 집합 크기 비율 계산
        variant_results["top5_overlap_with_raw"] = overlaps	# 변형 결과에 질의별 일치율 추가
    return results	# 3개 변형 비교 결과 반환


def _benchmark_query(score_function, query_vector, repeats=3):	# 워밍업 후 점수 계산 + Top-5 선택 지연 시간 중앙값(ms) 측정 헬퍼
    """워밍업 1회 후 점수 계산과 Top-5 선택 지연 시간의 중앙값(ms)을 측정합니다."""
    rank_scores(score_function(query_vector), 5)	# 캐시·JIT 예열용 워밍업 1회 실행(측정 제외)
    timings = []	# 반복 측정 시간(ms) 기록 리스트
    for _ in range(repeats):	# 지정 횟수(기본 3회)만큼 반복 측정
        started = perf_counter()	# 시작 시각 기록
        rank_scores(score_function(query_vector), 5)	# 점수 계산과 Top-5 선별 수행
        timings.append((perf_counter() - started) * 1000)	# 경과 시간을 밀리초(ms) 단위로 저장
    return median(timings)	# 이상치 영향을 줄이기 위해 중앙값(ms) 반환


def _compare_inverted_index(vec, train_docs, matrix):	# 밀집 행렬 스캔과 역색인 검색의 수치 동등성·속도를 비교하는 함수
    """Dense 행렬 곱과 역색인 검색 간의 수치 동등성, Top-5 일치율 및 질의 지연을 비교합니다."""
    started = perf_counter()	# 역색인 구축 시작 시각 기록
    inverted = InvertedIndex(len(train_docs)).build_from_dense(matrix)	# 학습 TF-IDF 행렬로 역색인 구축
    build_seconds = perf_counter() - started	# 역색인 구축 소요 시간(초) 계산
    experiments = []	# 7개 질의별 검증·벤치마크 결과를 담을 리스트
    for query in [*QUERIES, "", "zzzzunseenquerytoken", "space space satellite"]:	# 4개 주제 질의 + 빈 문자열·OOV·반복 단어 질의 검증
        query_vector = vec.transform([query])[0]	# 질의를 L2 정규화 TF-IDF 벡터로 변환
        dense_scores = matrix @ query_vector	# 기준이 될 밀집 행렬 곱(O(N|V|)) 코사인 점수 계산
        inverted_scores = inverted.search(query_vector)	# 역색인 희소 내적(O(N+P_Q)) 코사인 점수 계산
        max_error = float(np.max(np.abs(dense_scores - inverted_scores), initial=0.0))	# 두 방식 점수 배열 간 최대 절대 오차 계산
        dense_rank = rank_scores(dense_scores, 5)	# 밀집 스캔 Top-5 문서 ID 순위
        inverted_rank = rank_scores(inverted_scores, 5)	# 역색인 Top-5 문서 ID 순위
        same_rank = bool(np.array_equal(dense_rank, inverted_rank))	# Top-5 순위가 순서까지 완전히 일치하는지 확인
        if max_error >= 1e-6 or not same_rank:	# 오차 기준 초과 또는 순위 불일치 시 즉시 실패 처리
            raise AssertionError(f"Inverted-index equivalence failed for {query!r}")	# 역색인 동등성 검증 실패 예외
        experiments.append({	# 질의별 검증 결과와 밀집/역색인 지연 시간 기록
            "query": query,	# 테스트 질의 문자열
            "max_absolute_error": max_error,	# 밀집 대비 최대 점수 오차
            "top5_rank_equal": same_rank,	# Top-5 순위 완전 일치 여부
            "dense_top5": dense_rank.tolist(),	# 밀집 스캔 Top-5 문서 ID 목록
            "inverted_top5": inverted_rank.tolist(),	# 역색인 Top-5 문서 ID 목록
            "dense_query_ms": _benchmark_query(lambda vector: matrix @ vector, query_vector),	# 밀집 스캔 질의 지연 중앙값(ms)
            "inverted_query_ms": _benchmark_query(inverted.search, query_vector),	# 역색인 질의 지연 중앙값(ms)
        })
    return {	# 역색인 구축 시간, 측정 조건, 전체 요약, 질의별 상세 결과 반환
        "build_seconds": build_seconds,	# 역색인 구축 소요 시간(초)
        "query_timing_scope": "score computation and Top-5 selection, excluding tokenization/vectorization",	# 지연 시간 측정 범위 명시
        "timing_repeats": 3,	# 질의별 반복 측정 횟수
        "blas_threads": 2,	# 측정 시 고정한 BLAS 스레드 수
        "max_absolute_error": max(item["max_absolute_error"] for item in experiments),	# 7개 질의 전체 최대 오차
        "top5_rank_match_fraction": sum(item["top5_rank_equal"] for item in experiments) / len(experiments),	# Top-5 순위 일치 비율
        "queries": experiments,	# 질의별 상세 비교 결과 목록
    }


def run_bonus(vec, train_docs, y_train, test_docs, y_test, target_names, X_train=None):	# 3개 보너스 실험을 일괄 실행하고 bonus_metrics.json에 저장하는 진입 함수
    """Save measured metrics and return a JSON-serializable experiment report."""
    matrix = X_train if X_train is not None else vec.transform(train_docs)	# 전달된 학습 TF-IDF 행렬이 있으면 재사용, 없으면 변환
    with threadpool_limits(limits=2):	# 모든 보너스 실험·시간 측정을 BLAS 2스레드로 통일 실행
        variants = _compare_tf_variants(vec, train_docs, y_train, test_docs, y_test, matrix)	# 실험 1: Raw/Log/Double TF 비교
        toy = verify_bm25_toy_example()	# 실험 2-1: BM25 3문서 토이 수작업 검증
        bm25 = BM25Okapi([vec.preprocessor.tokenize(document) for document in train_docs])	# 실험 2-2: 학습 코퍼스 전체로 BM25 인덱스 구축
        search_comparisons = []	# 4개 질의에 대한 TF-IDF 대 BM25 Top-5 비교 목록
        for query in QUERIES:	# 각 주제 질의별로 두 스코어링 방식 결과 수집
            search_comparisons.append({	# 질의별 TF-IDF 및 BM25 Top-5 결과 쌍 저장
                "query": query,	# 평가 질의 문자열
                "tfidf": variants["raw"]["search_results"][query],	# Raw TF-IDF 코사인 Top-5 결과 재사용
                "bm25": _top_results(bm25.score(vec.preprocessor.tokenize(query))),	# 동일 전처리 토큰으로 BM25 Top-5 산출
            })
        inverted = _compare_inverted_index(vec, train_docs, matrix)	# 실험 3: 역색인 동치성 및 지연 시간 비교
    results = {	# bonus_metrics.json에 저장할 통합 보너스 실험 보고서 구성
        "schema_version": 2,	# 비식별 스키마 버전 2 명시
        "train_documents": len(train_docs),	# 학습 문서 수
        "test_documents": len(test_docs),	# 테스트 문서 수
        "target_names": list(target_names),	# 4개 카테고리 이름 목록
        "random_state": 42,	# 실험 고정 난수 시드
        "tf_variants": variants,	# TF 변형 비교 결과
        "bm25_toy": toy,	# BM25 토이 검증 결과
        "bm25_search_comparison": search_comparisons,	# TF-IDF 대 BM25 검색 비교 결과
        "inverted_index": inverted,	# 역색인 동치성·성능 측정 결과
        "public_export": {	# 공개 산출물 포함·제외 항목 정책 메타데이터
            "included": ["metrics", "class_labels", "public_queries", "document_ids", "scores", "synthetic_toy_example"],	# 공개 포함 항목
            "excluded": ["document_text", "document_snippets", "vocabulary_terms"],	# 원문·스니펫·어휘 비포함 명시
            "full_corpus_review": "pending",	# 전체 코퍼스 수동 검수 상태
            "review_issue": "https://github.com/ntt65/A4_1/issues/8",	# 관련 GitHub 이슈 링크
        },
    }
    ARTIFACTS.mkdir(parents=True, exist_ok=True)	# artifacts 디렉터리가 없으면 생성
    destination = ARTIFACTS / "bonus_metrics.json"	# 최종 보너스 결과 JSON 저장 경로
    temporary = destination.with_suffix(".json.tmp")	# 원자적 교체를 위한 임시 파일 경로
    temporary.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")	# 임시 파일에 UTF-8 JSON 기록
    temporary.replace(destination)	# 임시 파일을 최종 경로로 원자적 교체
    print(f"BM25 Toy Max Absolute Error: {toy['max_absolute_error']:.4e}")	# BM25 토이 최대 절대 오차 출력
    print(f"Inverted Index Max Absolute Error: {inverted['max_absolute_error']:.4e}")	# 역색인 최대 점수 오차 출력
    print(f"Top-5 rank match: {inverted['top5_rank_match_fraction']:.0%}")	# 역색인 Top-5 순위 일치율 출력
    print(f"Index build: {inverted['build_seconds']:.6f}s")	# 역색인 구축 시간 출력
    print(f"Bonus measurements saved to {destination}")	# 저장 완료 경로 안내 출력
    return results	# 통합 보너스 실험 결과 딕셔너리 반환
