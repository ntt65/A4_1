"""A4_1 문서 검색 및 분류 시스템의 CLI 및 Python search() 진입점 모듈.

TF-IDF 인덱스 구축·저장, 코사인 유사도 기반 Top-K 검색, Logistic Regression 분류기 학습·평가,
보너스 실험(TF 변형·BM25·역색인) 실행을 단일 진입점에서 제공합니다.
"""

import argparse	# 터미널 CLI 옵션(--query, --topk 등)을 파싱하는 표준 라이브러리
from pathlib import Path	# OS에 독립적인 파일 경로 처리를 위한 클래스
from typing import List, Tuple	# search() 반환값 타입 힌트용 제네릭 타입

from src.dataset import load_data	# 20 Newsgroups 전처리·8:2 분할 데이터 로더
from src.search_engine import INDEX_PATH, SearchEngine	# 저장 인덱스 경로와 코사인 유사도 검색 엔진
from src.tfidf import CustomTfidfVectorizer	# 직접 구현한 NumPy 기반 TF-IDF 벡터라이저


ROOT = Path(__file__).resolve().parent	# 현재 파일이 위치한 프로젝트 루트 경로
_engine = None	# 메모리에 캐싱해 재사용할 전역 SearchEngine 인스턴스(최초 미초기화)


def init_system():	# 데이터 로드·TF-IDF 학습·검색 엔진 생성을 한 번에 수행하는 초기화 함수
    """데이터셋을 로드하고 학습 어휘로 TF-IDF 벡터라이저 및 검색 엔진을 초기화합니다."""
    global _engine	# 모듈 전역 검색 엔진 변수(_engine)를 갱신하기 위해 선언
    (train_docs, y_train), (test_docs, y_test), target_names = load_data()	# 학습/테스트 문서·레이블과 4개 카테고리 이름 로드
    vectorizer = CustomTfidfVectorizer().fit(train_docs)	# 학습 문서만으로 어휘 사전과 IDF를 학습(데이터 누수 방지)
    _engine = SearchEngine(vectorizer, train _docs)	# 학습 문서 전체의 정규화 TF-IDF 행렬로 검색 엔진 구성
    return vectorizer, train_docs, y_train, test_docs, y_test, target_names	# 분류기·보너스 실험에서도 재사용할 수 있게 모두 반환


def search(query: str, top_k: int = 5) -> List[Tuple[float, int, str]]:	# 외부 Python 코드나 CLI에서 호출하는 핵심 검색 진입점
    """질의 문자열에 대해 코사인 유사도 상위 top_k 문서의 (점수, 문서 ID, 스니펫)을 반환합니다."""
    global _engine	# 전역 검색 엔진 인스턴스를 참조·초기화하기 위해 선언
    if _engine is None:	# 아직 메모리에 검색 엔진이 준비되지 않았을 때만 초기화 수행
        if INDEX_PATH.exists():	# 디스크에 저장된 인덱스 파일(artifacts/index.pkl)이 있으면
            _engine = SearchEngine.load()	# 재학습 없이 저장된 인덱스를 즉시 로드
        else:	# 저장된 인덱스 파일이 없으면
            init_system()	# 학습 데이터에서 벡터라이저와 검색 엔진을 새로 구축
    return _engine.search(query, top_k=top_k)	# 질의를 벡터화해 코사인 유사도 상위 top_k 결과 반환


def main():	# 명령줄(CLI) 실행 시 옵션에 따라 각 기능을 분기 실행하는 메인 함수
    """CLI 인자를 파싱해 검증, 인덱스 저장, 분류, 보너스 실험 또는 검색을 실행합니다."""
    parser = argparse.ArgumentParser(description="NumPy TF-IDF document search and classification")	# CLI 인자 파서 생성
    parser.add_argument("--query", type=str, default="space satellite launch orbit")	# 검색할 질의 문자열 옵션(기본값: 우주 관련 질의)
    parser.add_argument("--topk", type=int, default=5)	# 반환할 상위 검색 결과 개수 옵션(기본값: 5)
    operations = parser.add_mutually_exclusive_group()	# 동시에 하나만 선택할 수 있는 실행 모드 옵션 그룹 생성
    operations.add_argument("--verify", action="store_true")	# TF-IDF 수치 검증(verify_tfidf.py) 실행 플래그
    operations.add_argument("--build-index", action="store_true")	# 검색 인덱스를 생성해 파일로 저장하는 플래그
    operations.add_argument("--train-classifier", action="store_true")	# Logistic Regression 분류기 학습·평가 실행 플래그
    operations.add_argument("--bonus", action="store_true")	# 보너스 과제(TF 변형·BM25·역색인) 일괄 실행 플래그
    args = parser.parse_args()	# 터미널에서 전달된 인자를 파싱해 args 객체로 저장
    if args.topk <= 0:	# topk가 0 이하의 잘못된 값이면
        parser.error("--topk must be positive")	# 사용법 오류 메시지를 출력하고 즉시 종료
    if args.verify:	# --verify 옵션이 지정된 경우
        from verify_tfidf import main as verify	# 검증 모듈을 필요할 때만 지연 임포트
        verify()	# NumPy TF-IDF 대 sklearn 검증 실행
        return	# 검증 완료 후 종료
    if args.build_index or args.train_classifier or args.bonus:	# 인덱스 생성·분류·보너스 모드는 동일한 학습 데이터와 벡터라이저를 공유
        vec, train_docs, y_train, test_docs, y_test, target_names = init_system()	# 공통 데이터 로드 및 TF-IDF 벡터라이저·엔진 초기화
        print(f"Train={len(train_docs)} Test={len(test_docs)} Vocabulary={len(vec.vocabulary_)}", flush=True)	# 학습·테스트 문서 수와 어휘 크기 출력
        if args.build_index:	# --build-index 모드: 검색 인덱스를 디스크에 저장
            _engine.save()	# 구축된 벡터라이저·문서 벡터·문서를 pickle 파일로 저장
            print(f"Index saved to {INDEX_PATH}")	# 저장된 인덱스 경로 안내 출력
        elif args.train_classifier:	# --train-classifier 모드: 문서 분류기 학습 및 평가
            from src.classifier import train_and_evaluate_classifier	# 분류 모듈을 필요할 때만 지연 임포트
            _, acc, f1, cm = train_and_evaluate_classifier(	# Logistic Regression 학습 및 테스트셋 평가 수행
                _engine.doc_vectors, y_train, vec.transform(test_docs), y_test,	# 학습 TF-IDF 행렬·레이블과 테스트 TF-IDF 행렬·레이블 전달
                target_names, test_docs=test_docs, vectorizer=vec,	# 카테고리명·원문·벡터라이저를 넘겨 오분류 원인 분석까지 수행
            )
            print(f"Classification Accuracy: {acc:.4%} | Macro-F1: {f1:.6f}")	# 분류 정확도(Accuracy)와 Macro-F1 점수 출력
            print("Confusion matrix (actual rows, predicted columns):")	# 혼동 행렬 행/열 기준 안내 출력
            print(cm)	# 4×4 혼동 행렬 출력
            print("Saved artifacts/confusion_matrix.png and classifier_metrics.json")	# 저장된 시각화 이미지와 지표 JSON 경로 안내
        else:	# --bonus 모드: 보너스 실험 일괄 실행
            from src.bonus.runner import run_bonus	# 보너스 실행 모듈을 필요할 때만 지연 임포트
            run_bonus(vec, train_docs, y_train, test_docs, y_test, target_names,	# Raw/Log/Double TF·BM25·역색인 실험 실행
                      X_train=_engine.doc_vectors)	# 이미 계산된 학습 TF-IDF 행렬을 재사용해 중복 연산 절감
        return	# 선택한 작업 모드 완료 후 종료
    results = search(args.query, args.topk)	# 별도 작업 플래그가 없으면 기본 모드인 코사인 유사도 검색 수행
    print(f"=== Search Results for '{args.query}' (Top {args.topk}) ===")	# 검색 질의와 Top-K 헤더 출력
    for rank, (score, doc_id, snippet) in enumerate(results, start=1):	# 검색 결과를 1위부터 순회하며 출력
        print(f"[{rank}] Score: {score:.4f} | Doc #{doc_id}: {snippet}")	# 순위, 코사인 유사도 점수, Train 문서 ID, 앞부분 스니펫 출력
    if not results:	# 빈 질의·불용어 전용·OOV 등으로 일치 문서가 없으면
        print("No matching documents")	# 결과 없음 메시지 출력


if __name__ == "__main__":	# 이 파일을 직접 실행했을 때만 CLI 진입점 실행
    main()	# 메인 CLI 함수 호출
