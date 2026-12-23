"""20 Newsgroups 데이터셋 로딩, 개인정보 마스킹 및 층화 분할 모듈.

4개 대상 카테고리의 문서를 로드하고 헤더·푸터·인용문 제거, 이메일·전화번호 마스킹,
빈 본문 제외, 8:2 층화 분할을 수행한 뒤 메타데이터를 artifacts/dataset_metadata.json에 기록합니다.
"""

import hashlib	# 코퍼스·불용어 무결성 검증용 SHA-256 해시 계산 라이브러리
import json	# 데이터셋 메타데이터 JSON 저장·로드용 표준 라이브러리
import re	# 이메일·전화번호 개인정보 마스킹 정규식 라이브러리
from pathlib import Path	# OS 독립적인 파일 경로 처리를 위한 클래스

import numpy as np	# 레이블 배열 변환 및 클래스별 빈도 집계(bincount)용 라이브러리
from sklearn.datasets import fetch_20newsgroups	# 20 Newsgroups 공개 텍스트 데이터셋 로더
from sklearn.model_selection import train_test_split	# 클래스 비율을 유지하는 층화(stratify) 분할 함수


ROOT = Path(__file__).resolve().parents[1]	# 현재 파일(src/)의 상위 디렉터리인 프로젝트 루트 경로
CATEGORIES = ["comp.graphics", "rec.sport.baseball", "sci.space", "talk.politics.mideast"]	# 과제에서 사용할 20 Newsgroups 4개 카테고리 목록


def clean_text(text):	# 이메일 주소와 일반 전화번호 패턴을 마스킹하는 정제 함수
    """Mask email and common telephone formats. Names require separate review."""
    text = re.sub(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", "[EMAIL]", text)	# 이메일 주소 패턴을 [EMAIL] 토큰으로 치환
    return re.sub(	# 다양한 형식의 전화번호 패턴을 [PHONE] 토큰으로 치환해 반환
        r"(?<!\w)(?:\+?\d{1,3}[- .]?)?(?:\(?\d{2,4}\)?[- .]?)?\d{3}[- .]?\d{4}(?!\w)",	# 국가번호·지역번호 선택 포함 전화번호 정규식
        "[PHONE]", text,	# 치환 문자열과 대상 텍스트 전달
    )


def load_data(random_state=42):	# 데이터 로드·정제·빈 문서 제거·층화 분할·메타데이터 기록 함수
    """20 Newsgroups 문서를 로드·정제·분할해 ((train_docs, y_train), (test_docs, y_test), target_names)를 반환합니다."""
    data = fetch_20newsgroups(	# 지정한 4개 카테고리의 전체(train+test) 원본 문서 로드
        subset="all", categories=CATEGORIES,	# 전체 분할 통합 로드 후 직접 8:2 재분할 수행
        remove=("headers", "footers", "quotes"), random_state=random_state,	# 메타데이터 누수·인용 중복 방지를 위해 헤더·푸터·인용문 제거
        data_home=str(ROOT / "artifacts" / "data_cache"),	# 다운로드한 데이터셋을 프로젝트 내부 캐시 경로에 저장·재사용
    )
    cleaned = [clean_text(doc) for doc in data.data]	# 모든 문서에 이메일·전화번호 마스킹 적용
    retained = [i for i, doc in enumerate(cleaned) if doc.strip()]	# 정제 후 공백만 남은 빈 문서(107건)를 제외한 유효 인덱스 추출
    docs = [cleaned[i] for i in retained]	# 유효한 비어 있지 않은 문서만 추출(레이블과 인덱스 동기화 유지)
    labels = np.asarray(data.target)[retained]	# 동일한 유효 인덱스로 정답 클래스 레이블 배열 동기화
    train_docs, test_docs, y_train, y_test = train_test_split(	# 클래스 비율을 보존하는 8:2 층화 분할 수행
        docs, labels, test_size=0.2, random_state=random_state, stratify=labels,	# 20% 테스트셋, 고정 시드(42), 클래스별 층화 추출
    )
    metadata = {	# 재현성·감사 추적용 데이터셋 메타데이터 딕셔너리 구성
        "raw_documents": len(cleaned), "documents": len(docs),	# 원본 문서 수와 빈 문서 제외 후 최종 문서 수
        "removed_empty": len(cleaned) - len(docs),	# 제외된 빈 문서 수 기록
        "train_documents": len(train_docs), "test_documents": len(test_docs),	# 학습(3,029)·테스트(758) 문서 수
        "target_names": list(data.target_names), "random_state": random_state,	# 4개 카테고리 이름 목록과 고정 난수 시드
        "train_counts": np.bincount(y_train).tolist(),	# 학습셋 카테고리별 문서 수 분포
        "test_counts": np.bincount(y_test).tolist(),	# 테스트셋 카테고리별 문서 수 분포
        "corpus_sha256": hashlib.sha256("\0".join(docs).encode("utf-8")).hexdigest(),	# 정제된 전체 코퍼스의 무결성 검증용 SHA-256 해시
        "privacy_review": "Email and common telephone masking only. Manual name review pending.",	# 개인정보 마스킹 범위와 수동 검토 상태 명시
        "source_manifest": "resources/data_sources.json",	# 출처·라이선스 매니페스트 상대 경로
        "data_source": json.loads((ROOT / "resources" / "data_sources.json").read_text(encoding="utf-8"))["dataset"],	# 데이터셋 배포 출처 메타데이터 포함
        "stopwords_normalized_sha256": hashlib.sha256(	# 불용어 목록 변경 여부를 추적하기 위한 정규화 SHA-256 해시 계산
            ((ROOT / "resources" / "stopwords_en.txt").read_text(encoding="utf-8").rstrip() + "\n").encode("utf-8")	# 끝 공백 정리 후 LF 개행 통일하여 UTF-8 인코딩
        ).hexdigest(),	# 16진수 해시 문자열로 변환
    }
    output = ROOT / "artifacts" / "dataset_metadata.json"	# 메타데이터를 저장할 JSON 파일 경로
    output.parent.mkdir(parents=True, exist_ok=True)	# artifacts 디렉터리가 없으면 자동 생성
    output.write_text(json.dumps(metadata, indent=2), encoding="utf-8")	# 2칸 들여쓰기 JSON으로 UTF-8 저장
    return (train_docs, y_train), (test_docs, y_test), data.target_names	# 학습쌍, 테스트쌍, 카테고리 이름 리스트 반환
