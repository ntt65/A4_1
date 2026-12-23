"""텍스트 소문자화, 정규식 토큰화 및 불용어 제거를 담당하는 전처리 모듈."""

import re	# 단어 추출용 정규식 표준 라이브러리
from pathlib import Path	# 모듈 위치 기준 불용어 파일 경로 계산용 클래스


STOPWORDS_PATH = Path(__file__).resolve().parents[1] / "resources" / "stopwords_en.txt"	# 기본 영어 불용어(123개) 파일의 절대 경로


def load_stopwords(filepath=None):	# 불용어 텍스트 파일을 읽어 소문자 집합으로 로드하는 함수
    """불용어 파일에서 공백 구분 단어를 읽어 소문자 집합으로 반환합니다."""
    path = Path(filepath) if filepath is not None else STOPWORDS_PATH	# 사용자 지정 경로가 없으면 기본 불용어 파일 경로 사용
    return set(path.read_text(encoding="utf-8").lower().split())	# UTF-8로 읽고 소문자화·공백 분할해 O(1) 조회용 집합 반환


class TextPreprocessor:	# 검색·분류·검증 전반에서 공통으로 쓰는 텍스트 전처리 클래스
    """소문자화, 2글자 이상 단어 추출 및 불용어 필터링을 수행하는 전처리기."""

    def __init__(self, stopwords=None):	# 불용어 집합과 토큰 추출 패턴을 설정하는 생성자
        """불용어 집합과 토큰 추출 정규식을 초기화합니다."""
        self.stopwords = load_stopwords() if stopwords is None else set(stopwords)	# 외부 불용어가 없으면 파일에서 기본 목록 로드
        self.token_pattern = re.compile(r"(?u)\b\w\w+\b")	# sklearn 기본 규칙과 동일한 2글자 이상 Unicode 단어 정규식 컴파일

    def tokenize(self, text):	# 원문 문자열을 정규화된 토큰 리스트로 변환하는 메서드
        """입력 텍스트를 소문자로 변환해 토큰화하고 불용어를 제외한 토큰 리스트를 반환합니다."""
        return [token for token in self.token_pattern.findall(text.lower())	# 소문자 변환 후 정규식에 매칭되는 단어 추출
                if token not in self.stopwords]	# 불용어 집합에 포함되지 않은 토큰만 남겨 반환
