"""Guard the standalone notebook's implementation and saved execution evidence.

단일 실행 노트북(A4_1_mission.ipynb)의 독립성, 출력 무결성, 비식별화 및 실행 보고서 일치를 검증합니다.
"""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from scripts.verify_notebook import validate_notebook, validate_saved_notebook


ROOT = Path(__file__).resolve().parents[1]


class NotebookTests(unittest.TestCase):
    """단일 노트북 구조·실행 기록·출력 보안 검증 테스트 모음."""

    @classmethod
    def setUpClass(cls):
        """테스트 클래스 시작 시 A4_1_mission.ipynb JSON을 한 번만 로드합니다."""
        cls.notebook = json.loads((ROOT / "A4_1_mission.ipynb").read_text(encoding="utf-8"))

    def modified_code(self):
        """노트북 사본과 첫 번째 코드 셀을 반환해 변형 테스트에 사용합니다."""
        notebook = deepcopy(self.notebook)
        code = next(cell for cell in notebook["cells"] if cell["cell_type"] == "code")
        return notebook, code

    def test_saved_execution_is_complete_and_has_embedded_image(self):
        """저장된 노트북이 순서대로 실행되었고 내장 PNG 그래프가 1개 이상 있는지 확인합니다."""
        result = validate_notebook(self.notebook, require_executed=True)
        self.assertGreaterEqual(result["embedded_png_outputs"], 1)

    def test_repository_imports_are_rejected(self):
        """노트북 코드가 저장소 내부 모듈(src, main 등)을 임포트하면 거부되는지 확인합니다."""
        for source in ("from src.tfidf import CustomTfidfVectorizer", "import main", "from . import tfidf"):
            with self.subTest(source=source):
                notebook, cell = self.modified_code()
                cell["source"] = source
                with self.assertRaises(ValueError):
                    validate_notebook(notebook)

    def test_error_outputs_are_rejected(self):
        """셀 출력에 실행 에러(error output)가 포함되면 거부되는지 확인합니다."""
        notebook, cell = self.modified_code()
        cell["outputs"] = [{"output_type": "error", "ename": "ExampleError", "evalue": "failure", "traceback": []}]
        with self.assertRaisesRegex(ValueError, "error output"):
            validate_notebook(notebook)

    def test_stale_or_skipped_execution_is_rejected(self):
        """실행 번호(execution_count)가 비어 있거나 건너뛴 셀이 있으면 거부되는지 확인합니다."""
        notebook, cell = self.modified_code()
        cell["execution_count"] = None
        with self.assertRaisesRegex(ValueError, "execute once in order"):
            validate_notebook(notebook, require_executed=True)

    def test_private_or_active_output_is_rejected(self):
        """출력에 이메일, 로컬 경로, 스크립트 태그 등 민감·능동 콘텐츠가 포함되면 거부되는지 확인합니다."""
        outputs = [
            {"output_type": "stream", "name": "stdout", "text": "example@example.invalid"},
            {"output_type": "stream", "name": "stdout", "text": "C:\\Users\\example\\secret.txt"},
            {"output_type": "display_data", "metadata": {}, "data": {"text/html": "<script>example()</script>"}},
        ]
        for output in outputs:
            with self.subTest(output=output):
                notebook, cell = self.modified_code()
                cell["outputs"] = [output]
                with self.assertRaises(ValueError):
                    validate_notebook(notebook)

    def test_invalid_embedded_image_is_rejected(self):
        """손상되었거나 유효하지 않은 Base64 PNG 출력이 거부되는지 확인합니다."""
        notebook, cell = self.modified_code()
        cell["outputs"] = [{"output_type": "display_data", "metadata": {}, "data": {"image/png": "YmFk"}}]
        with self.assertRaisesRegex(ValueError, "Invalid embedded PNG"):
            validate_notebook(notebook)

    def test_execution_report_matches_the_delivered_notebook(self):
        """실행 보고서(notebook_verification.json)의 해시와 핵심 수치 조건이 노트북과 일치하는지 확인합니다."""
        report = json.loads((ROOT / "artifacts/notebook_verification.json").read_text(encoding="utf-8"))
        self.assertEqual(report["status"], "PASS")
        self.assertTrue(report["fresh_kernel"] and report["isolated_directory"])
        self.assertFalse(report["external_repository_code"])
        self.assertEqual(report["initial_directory_files"], ["A4_1_mission.ipynb"])
        # LF 줄바꿈 일관성과 실행 보고서 SHA-256 일치 여부 확인
        self.assertNotIn(b"\r\n", (ROOT / "A4_1_mission.ipynb").read_bytes())
        self.assertEqual(report["notebook_sha256"], hashlib.sha256((ROOT / "A4_1_mission.ipynb").read_bytes()).hexdigest())
        results = report["results"]
        for group in results["tfidf"]["groups"].values():
            self.assertLess(group["max_absolute_error"], 1e-6)
        self.assertEqual(len(results["classifier"]["misclassified_examples"]), 5)
        self.assertEqual(results["bonus"]["inverted_index"]["query_count"], 7)
        self.assertEqual(results["bonus"]["inverted_index"]["top5_rank_match_fraction"], 1.0)
        self.assertIn("pending", results["data_review_status"])

    def test_source_edited_after_execution_is_rejected(self):
        """실행 보고서 생성 이후 노트북 소스가 수정되면 해시 불일치로 거부되는지 확인합니다."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "A4_1_mission.ipynb"
            changed = deepcopy(self.notebook)
            changed["cells"][0]["source"] = ["# Edited after execution\n"]
            path.write_text(json.dumps(changed), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "changed after its recorded execution"):
                validate_saved_notebook(path, ROOT / "artifacts/notebook_verification.json")


if __name__ == "__main__":
    unittest.main()
