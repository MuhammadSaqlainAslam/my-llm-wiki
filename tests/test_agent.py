import io
import json
import sys
import tempfile
import types
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

anthropic_stub = types.ModuleType("anthropic")
anthropic_stub.Anthropic = type("Anthropic", (), {})
anthropic_stub.AnthropicVertex = type("AnthropicVertex", (), {})
sys.modules.setdefault("anthropic", anthropic_stub)

import agent


class AgentTestCase(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(
            prefix=".test-agent-", dir=ROOT, ignore_cleanup_errors=True
        )
        self.wiki = Path(self.temp_dir.name)
        self.wiki_patch = mock.patch.object(agent, "WIKI", self.wiki)
        self.wiki_patch.start()

    def tearDown(self):
        self.wiki_patch.stop()
        self.temp_dir.cleanup()

    def write_paper(self, citation_count=1):
        content = (
            "---\n"
            "title: Paper\n"
            "arxiv: 2312.00752\n"
            f"citation_count: {citation_count}\n"
            "---\nBody\n"
        )
        (self.wiki / "Paper.md").write_text(content, encoding="utf-8")
        return content

    def test_dry_run_tools_do_not_write_notes_or_pdfs(self):
        with mock.patch.object(agent, "verify_arxiv_paper", return_value=(True, "Paper")):
            pdf = json.loads(agent.execute_tool(
                "download_pdf",
                {"arxiv_id": "2312.00752", "filename": "preview.pdf"},
                dry_run=True,
            ))
        note = json.loads(agent.execute_tool(
            "write_note",
            {"filename": "preview.md", "content": "---\ntitle: Preview\n---\n"},
            dry_run=True,
        ))

        self.assertEqual(pdf["status"], "dry-run")
        self.assertEqual(note["status"], "dry-run")
        self.assertFalse((agent.RAW / "preview.pdf").exists())
        self.assertFalse((self.wiki / "preview.md").exists())

    def test_citation_preview_does_not_write(self):
        original = self.write_paper(citation_count=1)
        result = agent.update_citations_in_wiki(
            {"Paper.md": {"citation_count": 2, "title": "Paper"}}, dry_run=True
        )

        self.assertEqual((self.wiki / "Paper.md").read_text(encoding="utf-8"), original)
        self.assertEqual(result["updated"][0]["new"], 2)

    def test_citation_update_writes_changed_count(self):
        self.write_paper(citation_count=1)
        agent.update_citations_in_wiki(
            {"Paper.md": {"citation_count": 2, "title": "Paper"}}
        )

        self.assertIn(
            "citation_count: 2", (self.wiki / "Paper.md").read_text(encoding="utf-8")
        )

    def test_implausible_zero_preserves_existing_count(self):
        original = self.write_paper(citation_count=292)
        result = agent.update_citations_in_wiki(
            {"Paper.md": {"citation_count": 0, "title": "Paper"}}
        )

        self.assertEqual((self.wiki / "Paper.md").read_text(encoding="utf-8"), original)
        self.assertEqual(result["unchanged"], 1)
        self.assertEqual(result["updated"], [])

    def test_rate_limited_batch_is_retried(self):
        self.write_paper()
        calls = []

        class Response:
            def __enter__(self):
                return io.BytesIO(json.dumps([{
                    "title": "Paper",
                    "citationCount": 2,
                    "externalIds": {"ArXiv": "2312.00752"},
                }]).encode())

            def __exit__(self, *args):
                return None

        def fake_urlopen(request, timeout):
            calls.append(request)
            if len(calls) == 1:
                raise urllib.error.HTTPError(
                    request.full_url, 429, "rate limited", {}, None
                )
            return Response()

        with mock.patch.object(agent.urllib.request, "urlopen", fake_urlopen), \
                mock.patch.object(agent.time, "sleep", return_value=None):
            result = agent.fetch_citations_bulk()

        self.assertEqual(len(calls), 2)
        self.assertEqual(result["Paper.md"]["citation_count"], 2)

    def test_client_selection_is_lazy_and_supports_both_providers(self):
        created = []

        class PublicClient:
            def __init__(self):
                created.append("public")

        class VertexClient:
            def __init__(self, project_id, region):
                created.append(("vertex", project_id, region))

        with mock.patch.object(agent.anthropic, "Anthropic", PublicClient), \
                mock.patch.object(agent.anthropic, "AnthropicVertex", VertexClient), \
                mock.patch.object(agent, "client", None), \
                mock.patch.object(agent, "_PROJECT", None):
            agent.get_client()
            self.assertEqual(created, ["public"])

        with mock.patch.object(agent.anthropic, "Anthropic", PublicClient), \
                mock.patch.object(agent.anthropic, "AnthropicVertex", VertexClient), \
                mock.patch.object(agent, "client", None), \
                mock.patch.object(agent, "_PROJECT", "test-project"):
            agent.get_client()
            self.assertEqual(created[-1], ("vertex", "test-project", "europe-west1"))


if __name__ == "__main__":
    unittest.main()
