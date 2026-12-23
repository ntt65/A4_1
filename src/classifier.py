"""Logistic Regression 기반 문서 분류기 학습, 평가 및 오분류 마진 분석 모듈.

TF-IDF 특징 행렬을 CSR 희소 행렬로 변환해 다중 클래스 분류를 수행하고,
혼동 행렬 이미지(confusion_matrix.png)와 분류 지표·오분류 근거(classifier_metrics.json)를 저장합니다.
"""

import json	# 분류 지표·오분류 분석 결과를 JSON으로 저장하기 위한 표준 라이브러리
from pathlib import Path	# 산출물 저장 경로 관리를 위한 클래스

import matplotlib	# GUI 창 없이 이미지 파일로 저장하기 위한 백엔드 설정용 모듈
matplotlib.use("Agg")	# 비대화형 Agg 백엔드 지정(헤드리스·터미널 환경 호환)
import matplotlib.pyplot as plt	# 혼동 행렬 히트맵 시각화용 pyplot 모듈
import numpy as np	# 배열 연산, 오분류 인덱스·특징 기여도 계산용 라이브러리
from scipy.sparse import csr_matrix	# 밀집 TF-IDF 행렬을 희소 CSR 형식으로 변환해 분류 학습 가속
from sklearn.linear_model import LogisticRegression	# 다중 클래스 선형 분류기 모델
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score	# 정확도·Macro-F1·혼동 행렬·상세 리포트 평가 함수
from threadpoolctl import threadpool_limits	# BLAS 스레드 수 제한으로 환경 간 재현성·안정성 확보


ROOT = Path(__file__).resolve().parents[1]	# 프로젝트 루트 경로


def train_and_evaluate_classifier(	# 분류기 학습·평가·시각화·오분류 기여도 분석 일괄 실행 함수
    X_train, y_train, X_test, y_test, target_names,	# 학습/테스트 TF-IDF 행렬, 정답 레이블, 카테고리 이름 목록
    output_img=ROOT / "artifacts" / "confusion_matrix.png", test_docs=None, vectorizer=None,	# 혼동 행렬 저장 경로 및 오분류 분석용 선택 인자
):
    """LogisticRegression을 학습·평가하고 혼동 행렬 PNG와 지표 JSON을 저장한 뒤 (모델, 정확도, Macro-F1, 혼동행렬)을 반환합니다."""
    clf = LogisticRegression(max_iter=1000, random_state=42)	# 최대 1,000회 반복, 고정 시드(42)로 Logistic Regression 생성
    with threadpool_limits(limits=2):	# BLAS 스레드 수를 2로 제한해 스레드 경합 및 수치 편차 방지
        clf.fit(csr_matrix(X_train), y_train)	# CSR 희소 행렬로 변환한 학습 데이터로 분류기 학습
        y_pred = clf.predict(csr_matrix(X_test))	# 테스트 데이터에 대한 예측 클래스 레이블 산출
    acc = accuracy_score(y_test, y_pred)	# 전체 테스트셋 정확도(Accuracy) 계산
    macro_f1 = f1_score(y_test, y_pred, average="macro")	# 모든 클래스를 동일 비중으로 평균한 Macro-F1 계산
    labels = np.arange(len(target_names))	# 0부터 클래스 수-1까지의 레이블 인덱스 배열 생성
    cm = confusion_matrix(y_test, y_pred, labels=labels)	# 행=실제, 열=예측 기준 혼동 행렬 생성
    output_img = Path(output_img)	# 저장 경로를 Path 객체로 변환
    output_img.parent.mkdir(parents=True, exist_ok=True)	# 출력 디렉터리가 없으면 자동 생성

    fig, ax = plt.subplots(figsize=(9, 7), layout="constrained")	# 9×7 인치 크기의 혼동 행렬 그림·축 생성
    image = ax.imshow(cm, cmap="Blues")	# 파란색 계열 컬러맵으로 혼동 행렬 히트맵 렌더링
    fig.colorbar(image, ax=ax)	# 우측에 수치 스케일 컬러바 추가
    ax.set(	# 제목, 축 라벨, 눈금 위치 및 카테고리명 설정
        title=f"Confusion Matrix (Accuracy {acc:.2%})",	# 정확도를 포함한 그래프 제목
        xlabel="Predicted", ylabel="Actual",	# X축=예측 클래스, Y축=실제 클래스
        xticks=labels, yticks=labels,	# 클래스 수만큼 X/Y 눈금 지정
        xticklabels=target_names, yticklabels=target_names,	# 눈금 라벨에 4개 카테고리명 표시
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")	# X축 카테고리명이 겹치지 않게 35도 회전 정렬
    for row in range(len(labels)):	# 혼동 행렬의 각 행(실제 클래스) 순회
        for column in range(len(labels)):	# 혼동 행렬의 각 열(예측 클래스) 순회
            ax.text(column, row, str(cm[row, column]), ha="center", va="center",	# 각 셀 중앙에 건수 숫자 표시
                    color="white" if cm[row, column] > cm.max() / 2 else "black")	# 배경 명암에 따라 가독성 좋은 글자색(흰색/검정) 선택
    fig.savefig(output_img, dpi=160)	# 160 DPI 해상도의 PNG 파일로 저장
    plt.close(fig)	# 메모리 누수 방지를 위해 matplotlib 그림 객체 해제
    report = classification_report(	# 클래스별 Precision·Recall·F1·Support 상세 리포트 생성
        y_test, y_pred, labels=labels, target_names=target_names,	# 전체 클래스 고정 순서와 이름 지정
        output_dict=True, zero_division=0,	# JSON 직렬화 가능한 딕셔너리 반환 및 0 나눗셈 안전 처리
    )
    errors = []	# 상위 5건 오분류 사례와 특징별 기여도 분해 결과를 담을 리스트
    coefficients = clf.coef_	# 학습된 클래스별 선형 가중치 행렬(클래스 수 × 어휘 수)
    intercepts = clf.intercept_	# 학습된 클래스별 절편(편향) 벡터
    if vectorizer is not None and len(clf.classes_) == 2:	# 이진 분류일 때 단일 행 계수를 2클래스 대칭 형태로 확장
        coefficients = np.vstack([-clf.coef_[0] / 2, clf.coef_[0] / 2])	# 클래스 0/1의 대칭 가중치 행렬 구성
        intercepts = np.array([-clf.intercept_[0] / 2, clf.intercept_[0] / 2])	# 클래스 0/1의 대칭 절편 벡터 구성
    for index in np.flatnonzero(y_pred != y_test)[:5]:	# 예측이 틀린 테스트 문서 중 처음 5건을 순회하며 원인 분석
        example = {	# 공개 산출물용 비식별 오분류 메타 정보 구성
            "test_doc_id": int(index),	# 테스트셋 0 기반 문서 인덱스
            "actual": target_names[int(y_test[index])],	# 실제 정답 카테고리명
            "predicted": target_names[int(y_pred[index])],	# 모델이 잘못 예측한 카테고리명
        }
        if vectorizer is not None:	# 벡터라이저가 제공되면 선형 결정 마진 기여도 분해 수행
            contribution = X_test[index] * (coefficients[y_pred[index]] - coefficients[y_test[index]])	# 각 특징별 기여도 x_t(w_pred - w_true) 계산
            example["intercept_difference"] = float(intercepts[y_pred[index]] - intercepts[y_test[index]])	# 예측 클래스와 실제 클래스 간 절편 차이 기록
            example["decision_margin"] = float(contribution.sum() + example["intercept_difference"])	# 예측 클래스가 실제 클래스를 앞선 총 결정 점수 차이
            positive = np.flatnonzero(contribution > 0)	# 오답(예측 클래스)을 지지한 양수 기여 특징 인덱스
            negative = np.flatnonzero(contribution < 0)	# 정답(실제 클래스)을 지지한 음수 기여 특징 인덱스
            example["top_predicted_features"] = [	# 오답 예측에 가장 크게 기여한 상위 6개 특징 ID와 기여도
                {"feature_id": int(i), "contribution": float(contribution[i])}	# 원문 단어 노출 방지를 위해 feature_id와 수치만 저장
                for i in positive[np.argsort(-contribution[positive])][:6]	# 기여도 내림차순 상위 6개 선택
            ]
            example["top_actual_features"] = [	# 실제 정답을 가장 강하게 지지한 상위 6개 특징 ID와 기여도
                {"feature_id": int(i), "contribution": float(contribution[i])}	# 원문 단어 대신 feature_id와 음수 기여도 저장
                for i in negative[np.argsort(contribution[negative])][:6]	# 음수 기여도가 가장 큰(값이 가장 작은) 상위 6개 선택
            ]
        errors.append(example)	# 분석된 오분류 사례를 목록에 추가
    metrics = {	# classifier_metrics.json에 저장할 최종 평가 보고서 구성
        "schema_version": 2,	# 비식별 스키마 버전 2 명시
        "accuracy": float(acc), "macro_f1": float(macro_f1),	# 전체 정확도와 Macro-F1 저장
        "correct": int(np.count_nonzero(y_pred == y_test)), "test_documents": len(y_test),	# 맞힌 문서 수와 전체 테스트 문서 수
        "confusion_matrix": cm.tolist(), "target_names": list(target_names),	# 혼동 행렬(리스트 변환)과 클래스 이름 목록
        "classification_report": report, "misclassified_examples": errors,	# 클래스별 상세 지표와 오분류 마진 분석 포함
        "iterations": clf.n_iter_.tolist(),	# 최적화 수렴까지 소요된 반복 횟수 기록
        "public_export": {	# 공개 산출물에 포함·제외된 필드 정책 메타데이터
            "included": ["metrics", "class_labels", "document_ids", "feature_ids", "numeric_contributions"],	# 공개 허용 항목 목록
            "excluded": ["document_text", "document_snippets", "vocabulary_terms"],	# 원문·스니펫·원본 단어 비포함 명시
            "full_corpus_review": "pending",	# 전체 코퍼스 수동 검수 상태
            "review_issue": "https://github.com/ntt65/A4_1/issues/8",	# 관련 GitHub 이슈 링크
        },
    }
    destination = output_img.with_name("classifier_metrics.json")	# 혼동 행렬 이미지와 같은 폴더에 저장할 JSON 경로
    temporary = destination.with_suffix(".json.tmp")	# 쓰기 도중 손상을 막기 위한 임시 파일 경로
    temporary.write_text(	# 임시 파일에 UTF-8 JSON 문자열 기록
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8",	# 한글 보존 및 2칸 들여쓰기 포맷 적용
    )
    temporary.replace(destination)	# 임시 파일을 최종 JSON 경로로 원자적 교체
    return clf, acc, macro_f1, cm	# 학습된 분류기, 정확도, Macro-F1, 혼동 행렬 반환
