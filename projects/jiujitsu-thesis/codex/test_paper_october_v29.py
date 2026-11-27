import tempfile
import unittest
from pathlib import Path

from paper_october_v29 import FILES, document_check


class DraftTests(unittest.TestCase):
    def evidence(self):
        return dict(facts=dict(development_clips=6, original_groups=5, confirmed_v26_segments=0,
            pending_v26_segments=11, feature_frames=520, feature_windows=112, tests_C=348,
            tests_D=348, v27_head_training_steps=0, development_seconds=41.956274))

    def fixture(self, folder):
        source = Path(__file__).resolve().parent
        for name in FILES:
            (folder / name).write_bytes((source / name).read_bytes())

    def test_current_draft_is_not_publication_ready(self):
        result = document_check(Path(__file__).resolve().parent, self.evidence())
        self.assertFalse(result['publication_ready']); self.assertTrue(result['results_explicitly_unmeasured'])

    def test_changed_human_counts_require_text_update(self):
        evidence = self.evidence(); evidence['facts']['confirmed_v26_segments'] = 1
        with self.assertRaises(ValueError): document_check(Path(__file__).resolve().parent, evidence)

    def test_changed_feature_counts_require_text_update(self):
        evidence = self.evidence(); evidence['facts']['feature_frames'] = 521
        with self.assertRaises(ValueError): document_check(Path(__file__).resolve().parent, evidence)

    def test_missing_result_marker_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name); self.fixture(folder); path = folder / FILES[0]
            path.write_text(path.read_text(encoding='utf-8').replace('결과 미완료 초안', '초안'), encoding='utf-8')
            with self.assertRaises(ValueError): document_check(folder, self.evidence())

    def test_unverified_score_in_result_table_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name); self.fixture(folder); path = folder / FILES[0]
            path.write_text(path.read_text(encoding='utf-8').replace('| 단일 프레임 | [실험 후 입력]', '| 단일 프레임 | 0.99'), encoding='utf-8')
            with self.assertRaises(ValueError): document_check(folder, self.evidence())

    def test_missing_provisional_deadline_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name); self.fixture(folder); path = folder / FILES[1]
            path.write_text(path.read_text(encoding='utf-8').replace('10월 31일', '마감 미정'), encoding='utf-8')
            with self.assertRaises(ValueError): document_check(folder, self.evidence())


if __name__ == '__main__':
    unittest.main()
