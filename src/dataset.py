"""20 Newsgroups 데이터셋 로딩, 개인정보 마스킹 및 층화 분할 모듈.

4개 대상 카테고리의 문서를 로드하고 헤더·푸터·인용문 제거, 이메일·전화번호 마스킹,
빈 본문 제외, 8:2 층화 분할을 수행한 뒤 메타데이터를 artifacts/dataset_metadata.json에 기록합니다.
"""

import hashlib
import json
import re
from pathlib import Path

import numpy as np
from sklearn.datasets import fetch_20newsgroups
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
CATEGORIES = ["comp.graphics", "rec.sport.baseball", "sci.space", "talk.politics.mideast"]


def clean_text(text):
    """Mask email and common telephone formats. Names require separate review."""
    text = re.sub(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", "[EMAIL]", text)
    return re.sub(
        r"(?<!\w)(?:\+?\d{1,3}[- .]?)?(?:\(?\d{2,4}\)?[- .]?)?\d{3}[- .]?\d{4}(?!\w)",
        "[PHONE]", text,
    )


def load_data(random_state=42):
    """20 Newsgroups 문서를 로드·정제·분할해 ((train_docs, y_train), (test_docs, y_test), target_names)를 반환합니다."""
    data = fetch_20newsgroups(
        subset="all", categories=CATEGORIES,
        remove=("headers", "footers", "quotes"), random_state=random_state,
        data_home=str(ROOT / "artifacts" / "data_cache"),
    )
    # 마스킹 후 공백만 남은 빈 문서는 인덱스 동기화를 유지한 채 제외
    cleaned = [clean_text(doc) for doc in data.data]
    retained = [i for i, doc in enumerate(cleaned) if doc.strip()]
    docs = [cleaned[i] for i in retained]
    labels = np.asarray(data.target)[retained]
    # 클래스 분포를 보존하는 층화 8:2 분할
    train_docs, test_docs, y_train, y_test = train_test_split(
        docs, labels, test_size=0.2, random_state=random_state, stratify=labels,
    )
    metadata = {
        "raw_documents": len(cleaned), "documents": len(docs),
        "removed_empty": len(cleaned) - len(docs),
        "train_documents": len(train_docs), "test_documents": len(test_docs),
        "target_names": list(data.target_names), "random_state": random_state,
        "train_counts": np.bincount(y_train).tolist(),
        "test_counts": np.bincount(y_test).tolist(),
        "corpus_sha256": hashlib.sha256("\0".join(docs).encode("utf-8")).hexdigest(),
        "privacy_review": "Email and common telephone masking only. Manual name review pending.",
        "source_manifest": "resources/data_sources.json",
        "data_source": json.loads((ROOT / "resources" / "data_sources.json").read_text(encoding="utf-8"))["dataset"],
        "stopwords_normalized_sha256": hashlib.sha256(
            ((ROOT / "resources" / "stopwords_en.txt").read_text(encoding="utf-8").rstrip() + "\n").encode("utf-8")
        ).hexdigest(),
    }
    output = ROOT / "artifacts" / "dataset_metadata.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return (train_docs, y_train), (test_docs, y_test), data.target_names
