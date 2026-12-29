import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ResearchPathTestCase(unittest.TestCase):
    def test_every_curated_step_resolves_to_a_note(self):
        html = (ROOT / "docs" / "paths.html").read_text(encoding="utf-8")
        start = html.index("const RESEARCH_PATHS = ") + len("const RESEARCH_PATHS = ")
        end = html.index("];", start) + 1
        source = re.sub(r'([{,]\s*)(id|title|goal|outcome|steps):', r'\1"\2":', html[start:end])
        paths = json.loads(source)
        notes = json.loads((ROOT / "docs" / "notes.json").read_text(encoding="utf-8"))
        ids = {note["id"] for note in notes}
        steps = [step for path in paths for step in path["steps"]]

        self.assertEqual(len(paths), 6)
        self.assertEqual(len(steps), 42)
        for path in paths:
            self.assertEqual(len(path["steps"]), len(set(path["steps"])))
        self.assertEqual([step for step in steps if step.replace(" ", "-") not in ids], [])


if __name__ == "__main__":
    unittest.main()
