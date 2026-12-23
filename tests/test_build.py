import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import build


class BuildTestCase(unittest.TestCase):
    def test_wikilinks_ignore_code_and_preserve_aliases(self):
        text = "[[Real Note]] and [[Target|alias]]\n`[[Inline]]`\n```md\n[[Block]]\n```"
        self.assertEqual(build.extract_wikilinks(text), ["Real-Note", "Target"])

    def test_math_is_protected_and_restored(self):
        source = "Inline $a_1$ and display $$b_2 = c_3$$\n```\n$code_4$\n```"
        protected, placeholders = build.protect_math(source)
        self.assertNotIn("$a_1$", protected)
        self.assertIn("$code_4$", protected)
        self.assertEqual(build.restore_math(protected, placeholders), source)

    def test_note_type_inference_and_explicit_metadata(self):
        self.assertEqual(build.infer_note_type({"arxiv": "2312.00752"}), "paper")
        self.assertEqual(build.infer_note_type({"tags": ["glossary"]}), "concept")
        self.assertEqual(build.infer_note_type({"tags": ["hardware"]}), "reference")
        self.assertEqual(build.infer_note_type({"tags": ["meta"]}), "navigation")
        self.assertEqual(build.infer_note_type({"note_type": "reference", "arxiv": "2312.00752"}), "reference")

    def test_readme_statistics_are_generated_from_notes(self):
        readme = (
            "1 paper, reference, and research notes + 1 concept/glossary notes (2 total)\n"
            "with 1 backlinks\nshows ← 1, meaning 1 other notes\n"
            "| Paper | 2024 | ~1 | [arXiv:2312.00752](https://arxiv.org/abs/2312.00752) |\n"
        )
        notes = [
            {"tags": [], "backlinks": ["a", "b"], "arxiv": "2312.00752", "citation_count": 1234},
            {"tags": ["glossary"], "backlinks": [], "arxiv": "", "citation_count": None},
        ]
        updated = build.render_readme_stats(readme, notes)
        self.assertIn("1 paper, reference, and research notes + 1 concept/glossary notes (2 total)", updated)
        self.assertIn("with 2 backlinks", updated)
        self.assertIn("shows ← 2, meaning 2 other notes", updated)
        self.assertIn("| ~1,234 |", updated)

    def test_build_reproduces_committed_notes(self):
        with tempfile.TemporaryDirectory(
            prefix=".test-build-", dir=ROOT, ignore_cleanup_errors=True
        ) as tmp:
            with mock.patch.object(build, "DOCS_DIR", Path(tmp)):
                build.build(update_readme=False)
                fresh = json.loads((Path(tmp) / "notes.json").read_text(encoding="utf-8"))
                meta = json.loads((Path(tmp) / "meta.json").read_text(encoding="utf-8"))

        self.assertEqual(meta["note_count"], len(fresh))
        self.assertEqual(meta["paper_count"], sum(n["note_type"] == "paper" for n in fresh))
        self.assertTrue(meta["wiki_updated"])
        self.assertTrue(meta["citations_updated"].startswith("2026-"))

        committed = json.loads((ROOT / "docs" / "notes.json").read_text(encoding="utf-8"))
        self.assertEqual(fresh, committed)


if __name__ == "__main__":
    unittest.main()
