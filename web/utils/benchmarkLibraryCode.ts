import type { CodeVariant } from '../components/StepCodeAccordion';
import type { VariableInspectorData } from './stepVariableInspector';

export type BenchmarkCodeKey = 'classifier' | 'misclassified' | 'inverted' | 'tf_bm25';

export interface BenchmarkCodeSpec {
  librariesSummary: string;
  variants: [CodeVariant, CodeVariant];
}

export const BENCHMARK_CODE_SPECS: Record<BenchmarkCodeKey, BenchmarkCodeSpec> = {
  classifier: {
    librariesSummary: '필수 과제 · scikit-learn (LogisticRegression · metrics) · scipy.sparse',
    variants: [
      {
        id: 'custom',
        label: 'A4_1 구현 (src/classifier.py)',
        source: 'src/classifier.py',
        libraries: 'scikit-learn · scipy.sparse · numpy',
        code: `import numpy as np\t# 클래스 인덱스 배열 생성 및 정답 건수 집계용 NumPy 임포트
from scipy.sparse import csr_matrix\t# 희소 TF-IDF 행렬을 메모리·연산 효율적인 CSR 포맷으로 변환
from sklearn.linear_model import LogisticRegression\t# 다중 클래스 선형 분류기(scikit-learn) 임포트
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score\t# 정확도·혼동행렬·Precision/Recall/F1 평가 함수 임포트

clf = LogisticRegression(max_iter=1000, random_state=42)\t# L-BFGS 솔버 기준 다중 분류기 생성 (재현성 시드 42 고정, 실제 27회 수렴)
clf.fit(csr_matrix(X_train), y_train)\t# CustomTfidfVectorizer로 만든 Train(3,029×33,297) 희소 행렬로 학습
y_pred = clf.predict(csr_matrix(X_test))\t# Test 758건에 대한 4개 카테고리 예측 레이블 추론

acc = accuracy_score(y_test, y_pred)\t# 전체 정확도 계산: 701 / 758 = 0.924802 (92.48%)
macro_f1 = f1_score(y_test, y_pred, average="macro")\t# 4개 카테고리 F1 단순 평균: Macro-F1 = 0.925329
labels = np.arange(len(target_names))\t# 클래스 인덱스 [0, 1, 2, 3] 고정 배열 생성
cm = confusion_matrix(y_test, y_pred, labels=labels)\t# 4×4 혼동 행렬(행=실제, 열=예측) 계산
report = classification_report(y_test, y_pred, labels=labels, target_names=target_names, output_dict=True)\t# 카테고리별 Precision·Recall·F1·Support 딕셔너리 생성`,
        note: 'TF-IDF 벡터(X_train, X_test)는 직접 구현한 NumPy CustomTfidfVectorizer 출력을 그대로 사용하고, 분류 모델과 평가지표만 scikit-learn을 사용합니다.',
      },
      {
        id: 'library',
        label: '수식 직접 계산 (NumPy)',
        source: 'Confusion Matrix -> P / R / F1',
        libraries: 'numpy',
        code: `import numpy as np\t# 혼동 행렬에서 Precision·Recall·F1을 직접 계산하는 NumPy 코드

tp = np.diag(cm).astype(np.float64)\t# 대각 원소 추출: 각 클래스의 정답 건수 TP = [179, 177, 178, 167]
pred_sum = cm.sum(axis=0)\t# 열 합계(TP + FP): 모델이 각 클래스로 예측한 건수 [189, 194, 204, 171]
actual_sum = cm.sum(axis=1)\t# 행 합계(TP + FN): 각 클래스의 실제 Support 건수 [191, 192, 191, 184]

precision = tp / pred_sum\t# 정밀도 Precision = TP / (TP + FP) -> [0.9471, 0.9124, 0.8725, 0.9766]
recall = tp / actual_sum\t# 재현율 Recall = TP / (TP + FN) -> [0.9372, 0.9219, 0.9319, 0.9076]
f1_scores = 2.0 * (precision * recall) / (precision + recall)\t# 조화평균 F1 -> [0.9421, 0.9171, 0.9013, 0.9408]
macro_f1 = float(f1_scores.mean())\t# 4개 카테고리 F1 단순 평균 = 0.925329`,
        note: 'scikit-learn classification_report가 출력하는 수치는 혼동 행렬 cm의 대각선(TP), 열 합계(TP+FP), 행 합계(TP+FN)로 100% 동일하게 재현됩니다.',
      },
    ],
  },

  misclassified: {
    librariesSummary: '필수 과제 · numpy · scikit-learn (clf.coef_ · clf.intercept_)',
    variants: [
      {
        id: 'custom',
        label: 'A4_1 구현 (src/classifier.py)',
        source: 'src/classifier.py',
        libraries: 'numpy · LogisticRegression coef_',
        code: `import numpy as np\t# 선형 결정 점수 분해 및 상위 기여 단어 정렬용 NumPy 임포트

coefficients = clf.coef_\t# 학습된 클래스별 단어 가중치 행렬 W, shape = (4, 33297)
intercepts = clf.intercept_\t# 학습된 클래스별 편향(절편) 벡터 b, shape = (4,)

for index in np.flatnonzero(y_pred != y_test)[:5]:\t# 오분류된 57건 중 앞선 5건 (Test ID: 3, 5, 13, 19, 25) 순회
    pred_cls, true_cls = int(y_pred[index]), int(y_test[index])\t# 오판된 예측 클래스(ŷ)와 실제 정답 클래스(y) 추출
    contribution = X_test[index] * (coefficients[pred_cls] - coefficients[true_cls])\t# 단어별 선형 기여도 x_t · (w_ŷ,t − w_y,t) 벡터 계산
    intercept_diff = float(intercepts[pred_cls] - intercepts[true_cls])\t# 절편 차이 (b_ŷ − b_y): 양수면 기본 편향이 오분류 클래스 지지
    decision_margin = float(contribution.sum() + intercept_diff)\t# 최종 점수 차 Δ = 절편 차이 + 단어 기여 합 (> 0 이므로 오분류 발생)

    positive = np.flatnonzero(contribution > 0)\t# 오판된 예측 클래스를 지지한 양수(+) 기여 단어 인덱스
    negative = np.flatnonzero(contribution < 0)\t# 실제 정답 클래스를 지지한 음수(−) 기여 단어 인덱스
    top_pred_ids = positive[np.argsort(-contribution[positive])][:6]\t# 오분류에 가장 크게 기여한 상위 6개 단어 추출
    top_true_ids = negative[np.argsort(contribution[negative])][:6]\t# 정답을 가장 강하게 지지했으나 밀린 상위 6개 단어 추출`,
        note: 'LogisticRegression은 선형 모델(score_c = b_c + x · w_c)이므로 두 클래스의 로짓 차이 Δ를 절편 차이와 단어별 기여도 합으로 정확히 분해할 수 있습니다.',
      },
      {
        id: 'library',
        label: '로짓 검증 (decision_function)',
        source: 'sklearn LogisticRegression',
        libraries: 'scikit-learn · numpy',
        code: `logits = clf.decision_function(csr_matrix(X_test))\t# Test 758건의 4개 클래스 선형 점수 행렬, shape = (758, 4)

for index in np.flatnonzero(y_pred != y_test)[:5]:\t# 실제 오분류 5건(Test ID: 3, 5, 13, 19, 25) 검증
    pred_cls, true_cls = int(y_pred[index]), int(y_test[index])\t# 예측 클래스 ŷ와 실제 클래스 y 확인
    margin_from_logits = float(logits[index, pred_cls] - logits[index, true_cls])\t# 모델 로짓 차이 (score_ŷ − score_y) 직접 계산 -> Δ와 일치`,
        note: '분해한 Δ = (b_ŷ − b_y) + Σ x_t(w_ŷ,t − w_y,t)는 clf.decision_function()의 두 클래스 점수 차이와 부동소수점 오차 내에서 정확히 일치합니다.',
      },
    ],
  },

  inverted: {
    librariesSummary: '보너스 과제 · Python dict · numpy (직접 구현, 외부 라이브러리 미사용)',
    variants: [
      {
        id: 'custom',
        label: 'A4_1 구현 (src/bonus/inverted_index.py)',
        source: 'src/bonus/inverted_index.py',
        libraries: 'Python dict · numpy',
        code: `import numpy as np\t# 비영 원소 인덱스 탐색(np.flatnonzero) 및 점수 배열용 NumPy 임포트

class InvertedIndex:\t# 비영(Non-zero) TF-IDF 가중치만 저장하는 역색인 클래스
    def build_from_dense(self, tfidf_matrix):\t# L2 정규화된 문서 행렬 D̂(3029×33297)에서 포스팅 리스트 구축 (0.4633s)
        postings = {}\t# {term_id: [(doc_id, normalized_weight), ...]} 역색인 딕셔너리 초기화
        for document_id, row in enumerate(tfidf_matrix):\t# 3,029개 문서 행을 순회
            for term_id in np.flatnonzero(row):\t# 0이 아닌 단어 열 인덱스만 추출해 희소 원소만 색인
                postings.setdefault(int(term_id), []).append((document_id, float(row[term_id])))\t# 해당 단어의 포스팅 리스트에 (문서ID, 가중치) 추가
        self.index = postings\t# 완성된 역색인 저장
        return self\t# 체이닝 가능하도록 인스턴스 반환

    def search(self, q_vec):\t# 쿼리 단위 벡터 q̂(33297,)로 모든 문서 유사도 점수 계산 (0.3283ms)
        scores = np.zeros(self.n_docs, dtype=np.float64)\t# 문서 수(3,029) 크기의 점수 누적 배열을 0.0으로 초기화
        for term_id in np.flatnonzero(q_vec):\t# 쿼리에 실제 등장한 비영 단어 열만 순회 (0인 33,293개 열 스킵)
            for document_id, weight in self.index.get(int(term_id), ()):\t# 해당 단어를 포함하는 문서 포스팅 리스트만 방문
                scores[document_id] += weight * q_vec[term_id]\t# d̂_t × q̂_t 내적 기여도를 해당 문서 점수에 누적
        return scores\t# Dense 내적(D̂ @ q̂)과 최대 오차 0.0으로 완전 동일한 점수 배열 반환`,
        note: 'Dense 행렬 곱(3,029×33,297 전체 스캔: 24.07ms)과 달리 쿼리 단어의 포스팅 리스트만 누적하므로 0.33ms(약 73.3배 단축) 만에 오차 0.0으로 동일 결과를 얻습니다.',
      },
      {
        id: 'library',
        label: '비교 대상: Dense 행렬 곱',
        source: 'src/search_engine.py',
        libraries: 'numpy (@ 연산자)',
        code: `# 비교 기준: Dense 행렬-벡터 내적 (0 원소까지 3,029 × 33,297 ≈ 1억 칸 전체 스캔)
scores_dense = doc_vectors @ q_vec\t# 평균 24.0746ms 소요 (BLAS 2스레드, 우주 쿼리 3회 중앙값)

# 역색인 결과와의 수치 동치성 검증
max_err = float(np.max(np.abs(scores_dense - scores_inverted)))\t# 실측 최대 오차 = 0.0 (7개 테스트 쿼리 전체 100% 일치)`,
        note: '역색인은 근사(Approximate) 검색이 아니라 수학적으로 100% 동일한 내적 결과를 0 항만 건너뛰어 계산하는 정확(Exact) 가속 구조입니다.',
      },
    ],
  },

  tf_bm25: {
    librariesSummary: '보너스 과제 · numpy · collections.Counter (직접 구현)',
    variants: [
      {
        id: 'custom',
        label: 'TF 변형 (src/bonus/tf_variations.py)',
        source: 'src/bonus/tf_variations.py',
        libraries: 'numpy',
        code: `import numpy as np\t# 로그 스케일링(log1p) 및 L2 정규화용 NumPy 임포트

def apply_tf_variant(counts, variant="raw", K=0.5):\t# 문서-단어 빈도 행렬에 Raw·Log·Double TF 변형 적용 (0 원소 유지)
    if variant == "raw":\t# 기준 방식: 원시 출현 횟수 tf(d, t) 그대로 사용 (Accuracy 92.48%)
        return counts\t# 변형 없이 원본 빈도 반환
    if variant == "log":\t# 로그 정규화: ln(1 + tf)로 고빈도 단어 반복 폭주 완화 (Accuracy 92.48%)
        np.log1p(counts, out=counts)\t# 0은 ln(1)=0으로 보존하고 양수 tf만 로그 스케일 변환
        return counts\t# 변환된 행렬 반환
    for row in counts:\t# Double Normalization (K=0.5): 문서 내 최다 등장 단어 대비 비율 정규화
        nonzero = row > 0\t# 실제로 등장한 단어 위치만 마스크 선택 (미등장 단어 0 보존)
        maximum = row.max(initial=0.0)\t# 현재 문서에서 가장 많이 등장한 단어의 빈도 max(tf)
        if maximum > 0:\t# 빈 문서 나눗셈 오류 방지
            row[nonzero] = K + (1.0 - K) * row[nonzero] / maximum\t# 0.5 + 0.5 · (tf / max_tf) 적용 (Accuracy 91.95%)
    return counts\t# 이후 동일 Smooth IDF 곱셈 및 L2 정규화 수행`,
        note: '보너스 TF 변형은 scikit-learn 없이 NumPy로 직접 구현했으며, Double Normalization에서 미등장 단어(0)가 0.5로 바뀌지 않도록 nonzero 마스크를 적용했습니다.',
      },
      {
        id: 'library',
        label: 'BM25 Okapi (src/bonus/bm25.py)',
        source: 'src/bonus/bm25.py',
        libraries: 'numpy · collections.Counter',
        code: `from collections import Counter\t# 문서·쿼리별 단어 빈도 집계용 표준 라이브러리 임포트
import numpy as np\t# 벡터화된 BM25 점수 계산용 NumPy 임포트

class BM25Okapi:\t# TF 포화(k1=1.5)와 문서 길이 보정(b=0.75)을 결합한 랭킹 모델
    def __init__(self, corpus_tokens, k1=1.5, b=0.75):\t# 코퍼스 토큰으로 평균 길이(avgdl)와 BM25 IDF 사전 구축
        self.doc_lens = np.array([len(doc) for doc in corpus_tokens], dtype=np.float64)\t# 각 문서의 토큰 길이 |d| 배열
        self.avgdl = float(self.doc_lens.mean())\t# 전체 코퍼스 평균 문서 길이 avgdl 계산
        self.idf = {t: float(np.log1p((N - df + 0.5) / (df + 0.5))) for t, df in self.df.items()}\t# 양수 보장 Robertson-Sparck Jones IDF 계산

    def score(self, query_tokens):\t# 쿼리 토큰 목록에 대해 전체 문서 BM25 점수 산출
        scores = np.zeros(self.corpus_size, dtype=np.float64)\t# 문서별 누적 BM25 점수 배열 초기화
        length_penalty = self.k1 * (1.0 - self.b + self.b * self.doc_lens / self.avgdl)\t# 긴 문서에 페널티를 주는 길이 보정 항 k1·(1-b+b·|d|/avgdl)
        for term, q_cnt in Counter(query_tokens).items():\t# 쿼리 내 반복 단어도 출현 횟수(q_cnt)만큼 반영
            if term not in self.idf: continue\t# 코퍼스에 없는 OOV 단어는 건너뜀
            frequencies = np.array([d.get(term, 0) for d in self.doc_freqs], dtype=np.float64)\t# 모든 문서에서의 해당 단어 빈도 tf 벡터
            numerator = q_cnt * self.idf[term] * frequencies * (self.k1 + 1.0)\t# 분자: q_cnt · IDF · tf · (k1 + 1)
            denominator = frequencies + length_penalty\t# 분모: tf + 길이 보정 항 (tf가 커져도 k1+1 상한으로 포화)
            scores += np.divide(numerator, denominator, out=np.zeros_like(frequencies), where=denominator != 0)\t# 0 나눗셈 방지 후 문서별 BM25 점수 누적
        return scores\t# Toy 3건 수식 대조 최대 오차 2.2204e-16 검증 통과`,
        note: 'BM25 역시 rank_bm25 같은 외부 패키지 없이 NumPy로 직접 구현해 Toy 3건 수동 수식과 2.22e-16 정밀도로 일치 검증을 마쳤습니다.',
      },
    ],
  },
};

export const BENCHMARK_VARIABLE_INSPECTORS: Record<string, VariableInspectorData> = {
  clf: {
    name: 'clf',
    title: 'scikit-learn LogisticRegression 다중 분류기',
    typeTag: 'LogisticRegression(max_iter=1000, random_state=42)',
    summary: '4개 뉴스그룹 카테고리(graphics, baseball, space, mideast)를 분류하도록 Train 3,029건으로 학습된 선형 모델입니다.',
    rows: [
      { label: '수렴 반복 수 (n_iter_)', value: '27회 (max_iter=1000 이내 정상 수렴)', tone: 'emerald' },
      { label: '학습 가중치 크기', value: 'coef_: (4, 33297), intercept_: (4,)', tone: 'sky' },
      { label: 'Test 성능', value: 'Accuracy 92.48% (701/758) · Macro-F1 0.9253', tone: 'emerald' },
    ],
  },
  X_train: {
    name: 'X_train',
    title: 'Train L2 정규화 TF-IDF 행렬',
    typeTag: 'ndarray (3029, 33297) · float64',
    summary: '직접 구현한 CustomTfidfVectorizer.fit_transform()으로 구축한 학습 특징 행렬입니다.',
    rows: [
      { label: '크기', value: '3,029개 Train 문서 × 33,297개 고정 어휘', tone: 'emerald' },
      { label: '전달 방식', value: 'csr_matrix(X_train) 희소 행렬로 변환해 LogisticRegression에 입력', tone: 'default' },
    ],
  },
  X_test: {
    name: 'X_test',
    title: 'Test L2 정규화 TF-IDF 행렬',
    typeTag: 'ndarray (758, 33297) · float64',
    summary: 'Train에서 고정한 어휘·IDF로 transform()만 수행해 데이터 누수를 차단한 평가 특징 행렬입니다.',
    rows: [
      { label: '크기', value: '758개 Test 문서 × 33,297개 고정 어휘', tone: 'sky' },
    ],
  },
  y_train: {
    name: 'y_train',
    title: 'Train 정답 카테고리 레이블',
    typeTag: 'ndarray (3029,) · int',
    summary: '층화 8:2 분할(stratify=labels, random_state=42)로 분리된 학습 정답 인덱스(0~3)입니다.',
    rows: [
      { label: '클래스 매핑', value: '0: graphics · 1: baseball · 2: space · 3: mideast', tone: 'default' },
    ],
  },
  y_test: {
    name: 'y_test',
    title: 'Test 정답 카테고리 레이블',
    typeTag: 'ndarray (758,) · int',
    summary: '평가 대상 758건의 실제 카테고리 번호입니다 (191 / 192 / 191 / 184건).',
    rows: [
      { label: '클래스별 Support', value: 'graphics 191 · baseball 192 · space 191 · mideast 184', tone: 'emerald' },
    ],
  },
  y_pred: {
    name: 'y_pred',
    title: '모델 예측 카테고리 레이블',
    typeTag: 'ndarray (758,) · int',
    summary: '학습된 LogisticRegression이 Test 758건에 대해 예측한 카테고리 번호입니다.',
    rows: [
      { label: '예측 결과 요약', value: '정답 701건 (92.48%) · 오분류 57건 (7.52%)', tone: 'sky' },
      { label: '클래스별 예측 합계', value: 'graphics 189 · baseball 194 · space 204 · mideast 171', tone: 'default' },
    ],
  },
  acc: {
    name: 'acc',
    title: '전체 분류 정확도 (Accuracy)',
    typeTag: 'float = 0.924802',
    summary: 'Test 758건 중 실제 카테고리를 정확히 맞힌 701건의 비율입니다.',
    rows: [{ label: '계산', value: '701 / 758 = 0.92480211 (92.48%)', tone: 'emerald' }],
  },
  macro_f1: {
    name: 'macro_f1',
    title: 'Macro Average F1-Score',
    typeTag: 'float = 0.925329',
    summary: '4개 카테고리의 F1-Score를 동일 가중치로 단순 평균 낸 값입니다.',
    rows: [
      { label: '계산', value: '(0.9421 + 0.9171 + 0.9013 + 0.9408) / 4 = 0.925329', tone: 'emerald' },
    ],
  },
  cm: {
    name: 'cm',
    title: '4×4 Test 혼동 행렬 (Confusion Matrix)',
    typeTag: 'ndarray (4, 4) · int64',
    summary: '행은 실제 클래스, 열은 예측 클래스를 나타내며 대각선 합이 정답 701건입니다.',
    rows: [
      { label: 'Row 0 (graphics)', value: '[179,   4,   8,   0]  (Support 191)', tone: 'emerald' },
      { label: 'Row 1 (baseball)', value: '[  4, 177,  10,   1]  (Support 192)', tone: 'default' },
      { label: 'Row 2 (space)', value: '[  5,   5, 178,   3]  (Support 191)', tone: 'default' },
      { label: 'Row 3 (mideast)', value: '[  1,   8,   8, 167]  (Support 184)', tone: 'default' },
    ],
  },
  report: {
    name: 'report',
    title: '범주별 Classification Report 딕셔너리',
    typeTag: 'dict (output_dict=True)',
    summary: '각 카테고리의 precision, recall, f1-score, support와 macro/weighted avg를 담은 결과입니다.',
    rows: [
      { label: 'comp.graphics', value: 'P 0.9471 · R 0.9372 · F1 0.9421', tone: 'emerald' },
      { label: 'sci.space', value: 'P 0.8725 · R 0.9319 · F1 0.9013 (오예측 26건)', tone: 'amber' },
    ],
  },
  tp: {
    name: 'tp',
    title: '클래스별 정답 건수 (True Positives)',
    typeTag: 'ndarray (4,) · float64',
    summary: '혼동 행렬의 대각선 원소 [179, 177, 178, 167] (총합 701건)입니다.',
    rows: [{ label: '값', value: '[179, 177, 178, 167]', tone: 'emerald' }],
  },
  pred_sum: {
    name: 'pred_sum',
    title: '열 합계 (TP + FP, 예측 건수)',
    typeTag: 'ndarray (4,) · int64',
    summary: 'Precision의 분모로, 모델이 각 카테고리로 예측한 총 문서 수입니다.',
    rows: [{ label: '값', value: '[189, 194, 204, 171] (합계 758)', tone: 'sky' }],
  },
  actual_sum: {
    name: 'actual_sum',
    title: '행 합계 (TP + FN, 실제 Support)',
    typeTag: 'ndarray (4,) · int64',
    summary: 'Recall의 분모로, Test 셋에 실제로 존재하는 카테고리별 문서 수입니다.',
    rows: [{ label: '값', value: '[191, 192, 191, 184] (합계 758)', tone: 'sky' }],
  },
  precision: {
    name: 'precision',
    title: '카테고리별 Precision 배열',
    typeTag: 'ndarray (4,) · float64',
    summary: 'TP / (TP + FP) 연산 결과입니다.',
    rows: [{ label: '값', value: '[0.9471, 0.9124, 0.8725, 0.9766]', tone: 'sky' }],
  },
  recall: {
    name: 'recall',
    title: '카테고리별 Recall 배열',
    typeTag: 'ndarray (4,) · float64',
    summary: 'TP / (TP + FN) 연산 결과입니다.',
    rows: [{ label: '값', value: '[0.9372, 0.9219, 0.9319, 0.9076]', tone: 'sky' }],
  },
  f1_scores: {
    name: 'f1_scores',
    title: '카테고리별 F1-Score 배열',
    typeTag: 'ndarray (4,) · float64',
    summary: 'Precision과 Recall의 조화평균 2PR / (P + R) 결과입니다.',
    rows: [{ label: '값', value: '[0.9421, 0.9171, 0.9013, 0.9408]', tone: 'emerald' }],
  },
  coefficients: {
    name: 'coefficients',
    title: 'LogisticRegression 단어 가중치 행렬 (clf.coef_)',
    typeTag: 'ndarray (4, 33297) · float64',
    summary: '각 단어 t가 4개 카테고리 점수에 기여하는 선형 가중치 w_{c,t}입니다.',
    rows: [
      { label: '활용', value: 'w_ŷ,t − w_y,t 차이로 특정 단어가 어느 클래스를 밀었는지 계산', tone: 'sky' },
    ],
  },
  intercepts: {
    name: 'intercepts',
    title: 'LogisticRegression 클래스 절편 벡터 (clf.intercept_)',
    typeTag: 'ndarray (4,) · float64',
    summary: '단어 입력이 0일 때의 기본 클래스 편향 b_c입니다. 짧은 문서일수록 절편 차이의 영향이 커집니다.',
    rows: [
      { label: 'ID #3 · #25 예시', value: 'b_space − b_mideast = +0.2461 (절편 편향이 오분류에 결정적)', tone: 'amber' },
    ],
  },
  contribution: {
    name: 'contribution',
    title: '단어별 선형 마진 기여도 벡터',
    typeTag: 'ndarray (33297,) · float64',
    summary: 'x_t · (w_ŷ,t − w_y,t): 양수(+)는 오분류 예측 클래스 지지, 음수(−)는 실제 정답 클래스 지지.',
    rows: [
      { label: 'Test ID #3 예시', value: 'palestinian(−0.3580) vs idea(+0.2409), stage(+0.0914)', tone: 'amber' },
      { label: 'Test ID #5 예시', value: 'system(+0.1815), base(+0.0935) → 단어 합 +0.2975', tone: 'sky' },
    ],
  },
  intercept_diff: {
    name: 'intercept_diff',
    title: '클래스 간 절편 차이 (b_ŷ − b_y)',
    typeTag: 'float',
    summary: '오판된 예측 클래스와 실제 정답 클래스의 기본 편향 차이입니다.',
    rows: [
      { label: '오분류 5건 실측', value: '#3:+0.2461 · #5:+0.1303 · #13:+0.0532 · #19:+0.0771 · #25:+0.2461', tone: 'amber' },
    ],
  },
  decision_margin: {
    name: 'decision_margin',
    title: '최종 선형 점수 마진 Δ',
    typeTag: 'float (> 0 이면 오분류)',
    summary: 'Δ = (b_ŷ − b_y) + Σ x_t(w_ŷ,t − w_y,t). 0보다 크면 모델이 오판 클래스를 선택합니다.',
    rows: [
      { label: '오분류 5건 실측', value: '#3:+0.0123 · #5:+0.4278 · #13:+0.2199 · #19:+0.0233 · #25:+0.1136', tone: 'rose' },
    ],
  },
  logits: {
    name: 'logits',
    title: '클래스별 선형 결정 점수 행렬',
    typeTag: 'ndarray (758, 4) · float64',
    summary: 'decision_function()이 출력하는 각 문서의 4개 카테고리 원시 점수(argmax가 예측 클래스)입니다.',
    rows: [{ label: '검증', value: 'logits[i, ŷ] − logits[i, y] == decision_margin (Δ)', tone: 'sky' }],
  },
  postings: {
    name: 'postings',
    title: '단어별 포스팅 리스트 딕셔너리',
    typeTag: 'dict[int, list[tuple[int, float]]]',
    summary: '단어 ID를 키로, 그 단어가 등장한 (문서ID, L2 정규화 가중치) 쌍만 압축 저장합니다.',
    rows: [
      { label: '구축 시간', value: '0.4633초 (Train 3,029건 × 33,297어휘)', tone: 'emerald' },
      { label: '핵심 장점', value: '값이 0.0인 희소 원소를 아예 저장·방문하지 않음', tone: 'sky' },
    ],
  },
  'self.index': {
    name: 'self.index',
    title: '구축 완료된 역색인 테이블',
    typeTag: 'dict[int, list[tuple[int, float]]]',
    summary: 'search() 호출 시 쿼리 단어의 포스팅 리스트만 O(1) 해시 조회합니다.',
    rows: [
      { label: '검색 지연 실측', value: 'Dense 24.0746ms → 역색인 0.3283ms (약 73.3× 단축)', tone: 'emerald' },
      { label: '정확도 오차', value: '최대 점수 오차 0.0 · Top-5 일치율 100%', tone: 'sky' },
    ],
  },
  q_vec: {
    name: 'q_vec',
    title: 'L2 정규화 검색어 벡터 q̂',
    typeTag: 'ndarray (33297,) · float64',
    summary: '4어절 우주 쿼리 기준 단 4칸만 양수이고 나머지 33,293칸은 0.0인 초희소 벡터입니다.',
    rows: [{ label: '비영 원소', value: 'np.flatnonzero(q_vec)로 4개 인덱스만 즉시 추출', tone: 'sky' }],
  },
  scores: {
    name: 'scores',
    title: '문서별 누적 점수 배열',
    typeTag: 'ndarray (3029,) · float64',
    summary: '역색인 내적 누적 또는 BM25 점수 합산 결과가 저장되는 문서별 점수 배열입니다.',
    rows: [{ label: '동치성', value: '역색인 scores vs Dense scores 최대 오차 = 0.0', tone: 'emerald' }],
  },
  counts: {
    name: 'counts',
    title: '문서-단어 원시 빈도(TF) 행렬',
    typeTag: 'ndarray (N, 33297) · float64',
    summary: 'apply_tf_variant()에서 Raw / Log(log1p) / Double(0.5 + 0.5·tf/max)로 변환되는 입력 행렬입니다.',
    rows: [
      { label: '분류 성능 비교', value: 'Raw 92.48% · Log 92.48% · Double 91.95%', tone: 'emerald' },
      { label: '우주 쿼리 Top-5 겹침', value: 'Raw 1.0 · Log 0.6 · Double 0.4', tone: 'sky' },
    ],
  },
  'self.idf': {
    name: 'self.idf',
    title: 'BM25 Robertson-Sparck Jones IDF',
    typeTag: 'dict[str, float]',
    summary: 'ln(1 + (N − df + 0.5) / (df + 0.5)) 공식으로 항상 양수 IDF를 보장합니다.',
    rows: [{ label: 'Toy 3건 검증', value: 'cat_idf = 0.4700, sat_idf = 0.9808 (오차 2.22e-16)', tone: 'emerald' }],
  },
  length_penalty: {
    name: 'length_penalty',
    title: 'BM25 문서 길이 보정 항',
    typeTag: 'ndarray (N,) · float64',
    summary: 'k1 · (1 − b + b · |d| / avgdl)로 평균보다 긴 문서에는 분모를 키워 페널티를 부여합니다.',
    rows: [{ label: '파라미터', value: 'k1 = 1.5 (TF 포화 속도), b = 0.75 (길이 보정 강도)', tone: 'sky' }],
  },
  numerator: {
    name: 'numerator',
    title: 'BM25 수식 분자 항',
    typeTag: 'ndarray (N,) · float64',
    summary: 'q_cnt · IDF(t) · tf(d, t) · (k1 + 1) 벡터입니다.',
    rows: [{ label: '특징', value: 'tf가 커질수록 분모의 tf와 상쇄되어 최대 (k1 + 1) = 2.5배로 포화', tone: 'emerald' }],
  },
  denominator: {
    name: 'denominator',
    title: 'BM25 수식 분모 항',
    typeTag: 'ndarray (N,) · float64',
    summary: 'tf(d, t) + length_penalty. tf가 무한히 커져도 점수가 선형 폭주하지 않게 막습니다.',
    rows: [{ label: '안전장치', value: 'where=denominator != 0으로 0 나눗셈(NaN) 원천 차단', tone: 'default' }],
  },
};
