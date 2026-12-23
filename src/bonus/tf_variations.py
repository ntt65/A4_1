"""Term-frequency variants with a shared, fixed training vocabulary.

고정된 학습 어휘와 IDF를 유지한 채 raw, log(1+tf), double-normalization K 세 가지 TF 변형을 계산합니다.
"""

import numpy as np	# TF 행렬 생성, log1p, L2 노름 계산용 라이브러리


def compute_term_counts(raw_documents, preprocessor, vocabulary):	# 고정 어휘 기준으로 문서별 원시 단어 빈도(TF) 행렬을 계산하는 함수
    """문서 목록과 고정 어휘 사전을 이용해 원시 단어 빈도(TF) 행렬을 생성합니다."""
    counts = np.zeros((len(raw_documents), len(vocabulary)), dtype=np.float64)	# (문서 수 × 어휘 수) 크기의 float64 영행렬 초기화
    for row, document in enumerate(raw_documents):	# 각 문서를 행 인덱스와 함께 순회
        for token in preprocessor.tokenize(document):	# 문서를 토큰화해 개별 단어 빈도 집계
            column = vocabulary.get(token)	# 고정 어휘 사전에서 단어의 열 인덱스 조회(OOV는 None)
            if column is not None:	# 어휘에 존재하는 단어만 빈도 반영
                counts[row, column] += 1.0	# 해당 (문서, 단어) 위치의 출현 횟수 1 증가
    return counts	# 원시 TF 행렬 반환


def apply_tf_variant(counts, variant="raw", K=0.5):	# 원시 TF 행렬에 raw/log/double 변형을 제자리(in-place) 적용하는 함수
    """Modify a count matrix in place and preserve every absent term as zero."""
    if variant == "raw":	# raw 변형: 원시 빈도를 그대로 사용
        return counts	# 변경 없이 즉시 반환
    if variant == "log":	# log 변형: ln(1 + tf)로 고빈도 단어 영향 완화
        np.log1p(counts, out=counts)	# 0은 log(1)=0으로 유지하며 제자리 로그 변환
        return counts	# 변환된 행렬 반환
    if variant != "double":	# 허용된 세 변형(raw, log, double) 외 입력 차단
        raise ValueError("TF variant must be raw, log, or double")	# 잘못된 변형 이름 예외 발생
    if not 0 <= K <= 1:	# Double Normalization 계수 K 범위([0, 1]) 검증
        raise ValueError("Double-normalization K must be between 0 and 1")	# 범위 이탈 시 예외 발생
    for row in counts:	# 각 문서(행)마다 문서 내 최대 빈도로 정규화(미출현 항 0은 그대로 보존)
        nonzero = row > 0	# 문서에 실제로 등장한 양수 빈도 위치 마스크
        maximum = row.max(initial=0.0)	# 현재 문서에서 가장 자주 등장한 단어의 최대 빈도(빈 문서는 0)
        if maximum > 0:	# 빈 문서가 아닌 경우에만 Double Normalization 적용
            row[nonzero] = K + (1.0 - K) * row[nonzero] / maximum	# 양수 빈도에 K + (1-K)*(tf/max_tf) 수식 적용
    return counts	# 변형이 완료된 TF 행렬 반환


def compute_double_norm_tf(raw_documents, preprocessor, vocabulary, K=0.5):	# 원시 TF 집계 후 Double Normalization까지 한 번에 수행하는 편의 함수
    """문서 목록에 대해 Double Normalization K 기반 TF 행렬을 계산합니다."""
    counts = compute_term_counts(raw_documents, preprocessor, vocabulary)	# 먼저 고정 어휘 기준 원시 TF 행렬 계산
    return apply_tf_variant(counts, "double", K=K)	# Double Normalization K 변형 적용 후 반환


def compute_variant_tfidf(raw_documents, vectorizer, variant):	# TF 변형·학습된 IDF·L2 정규화를 결합해 최종 TF-IDF 행렬을 만드는 함수
    """지정된 TF 변형과 학습된 IDF, 영안전 L2 정규화를 결합해 TF-IDF 행렬을 생성합니다."""
    counts = vectorizer.count_matrix(raw_documents)	# 학습 어휘로 원시 TF 행렬 생성
    apply_tf_variant(counts, variant)	# 지정한 TF 변형(raw/log/double) 제자리 적용
    counts *= vectorizer.idf_	# 학습된 smooth IDF 가중치를 열별로 제자리 곱셈
    norms = np.linalg.norm(counts, axis=1, keepdims=True)	# 각 문서 벡터의 L2 노름 계산
    np.divide(counts, norms, out=counts, where=norms != 0)	# 노름이 0인 영벡터는 0 나눗셈 없이 보존하며 L2 정규화
    return counts	# 변형 TF-IDF 행렬 반환
