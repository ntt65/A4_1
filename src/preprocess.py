"""텍스트 소문자화, 정규식 토큰화 및 불용어 제거를 담당하는 전처리 모듈."""

import re
from pathlib import Path


STOPWORDS_PATH = Path(__file__).resolve().parents[1] / "resources" / "stopwords_en.txt"


def load_stopwords(filepath=None):
    """불용어 파일에서 공백 구분 단어를 읽어 소문자 집합으로 반환합니다."""
    path = Path(filepath) if filepath is not None else STOPWORDS_PATH
    return set(path.read_text(encoding="utf-8").lower().split())


class TextPreprocessor:
    """소문자화, 2글자 이상 단어 추출 및 불용어 필터링을 수행하는 전처리기."""

    def __init__(self, stopwords=None):
        """불용어 집합과 토큰 추출 정규식을 초기화합니다."""
        self.stopwords = load_stopwords() if stopwords is None else set(stopwords)
        # scikit-learn 기본 token_pattern과 동일한 2글자 이상 단어 패턴
        self.token_pattern = re.compile(r"(?u)\b\w\w+\b")

    def tokenize(self, text):
        """입력 텍스트를 소문자로 변환해 토큰화하고 불용어를 제외한 토큰 리스트를 반환합니다."""
        return [token for token in self.token_pattern.findall(text.lower())
                if token not in self.stopwords]
