import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from runbook_rag import Index, NO_EVIDENCE, Passage, generate_answer, read_passages


class RunbookTests(unittest.TestCase):
    def setUp(self):
        self.passages = [Passage("access.md", 4, 5, "Contractor VPN access expires after 30 days."),
                         Passage("backups.md", 7, 8, "Snapshots are retained for 14 days.")]

    def test_index_round_trip_preserves_text_and_line_citations(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "access.md").write_text("# Access\n\n## VPN\n\nExpires after 30 days.\n",
                                           encoding="utf-8")
            path = root / "index.json"
            Index(read_passages(root)).save(path)
            result, = Index.load(path).search("When does VPN access expire?", 3)
        self.assertEqual(result[0], Passage("access.md", 5, 5, "VPN\nExpires after 30 days."))

    def test_hybrid_includes_a_semantic_match_and_respects_threshold(self):
        ollama = Mock()
        ollama.embed.return_value = [[0.0, 1.0]]
        index = Index(self.passages, "embedding-model", [[1.0, 0.0], [0.0, 1.0]])
        result, = index.search("recovery window", 3, ollama)
        self.assertEqual(result[0], self.passages[1])

    def test_answer_displays_only_citations_from_retrieved_passages(self):
        ollama = Mock()
        ollama.post.return_value = {"message": {"content": json.dumps({
            "claims": [{"text": "Access expires after 30 days.", "sources": [1]}]})}}
        result = generate_answer("How long is access?", [(self.passages[0], 1.0)], ollama, "model")
        self.assertEqual(result, "Access expires after 30 days. [access.md:4-5]")
        self.assertEqual(ollama.post.call_args.args[0], "/api/chat")

    def test_invalid_citation_fails_closed(self):
        ollama = Mock()
        ollama.post.return_value = {"message": {"content": json.dumps({
            "claims": [{"text": "An unsupported claim.", "sources": [99]}]})}}
        with self.assertRaisesRegex(RuntimeError, "invalid citations"):
            generate_answer("How long is access?", [(self.passages[0], 1.0)], ollama, "model")

    def test_empty_retrieval_abstains_without_calling_model(self):
        ollama = Mock()
        self.assertEqual(generate_answer("Unknown topic", [], ollama, "model"), NO_EVIDENCE)
        ollama.post.assert_not_called()

    def test_model_can_abstain_when_retrieval_has_only_related_evidence(self):
        ollama = Mock()
        ollama.post.return_value = {"message": {"content": '{"claims": []}'}}
        self.assertEqual(generate_answer("What does VPN cost?", [(self.passages[0], 1.0)], ollama, "model"),
                         NO_EVIDENCE)
