"""Unit tests for Part 3 (chatbot) and Part 4 (HTTP API server)."""

from __future__ import annotations

import json
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from p3_guidance.chatbot import apply_extracted_fields, build_status_report, chat
from p3_guidance.schemas import SchemeRules, VerifiedProfile
from p3_guidance.server import GuidanceRequestHandler

MOCKS_DIR = Path(__file__).parent / "mocks"


class TestChatbotAndServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.scheme_dict = json.loads((MOCKS_DIR / "mock_scheme.json").read_text(encoding="utf-8"))
        cls.profiles_list = json.loads((MOCKS_DIR / "mock_profiles.json").read_text(encoding="utf-8"))
        cls.scheme = SchemeRules.from_dict(cls.scheme_dict)
        cls.cit1 = VerifiedProfile.from_dict(cls.profiles_list[0])
        cls.cit3 = VerifiedProfile.from_dict(cls.profiles_list[2])

    def test_status_report_maps_missing_fields_to_docs(self) -> None:
        report = build_status_report(self.cit1, self.scheme)
        self.assertEqual(report["uploaded_docs"], ["aadhaar_id", "income_certificate", "marksheet"])
        self.assertEqual(report["missing_docs"], ["bonafide_certificate"])
        self.assertEqual(report["missing_fields"], ["institution_name"])
        self.assertEqual(report["doc_recommendations"], {"institution_name": ["bonafide_certificate"]})

    def test_chat_uploaded_docs_and_fields_to_upload(self) -> None:
        resp, _ = chat(
            "Which documents have I uploaded and what files should I upload to fill the remaining fields?",
            self.cit1,
            self.scheme,
            use_llm=False,
        )
        self.assertEqual(resp.mode, "deterministic")
        self.assertIn("aadhaar_id", resp.reply)
        self.assertIn("bonafide_certificate", resp.reply)
        self.assertIn("institution_name", resp.reply)

    def test_chat_low_confidence_review_doc_recommendation(self) -> None:
        resp, _ = chat(
            "Which fields are left to be verified?",
            self.cit3,
            self.scheme,
            use_llm=False,
        )
        self.assertEqual(resp.fields_needing_review, ["exam_percentage"])
        self.assertEqual(resp.doc_recommendations, {"exam_percentage": ["marksheet"]})
        self.assertIn("marksheet", resp.reply)

    def test_chat_extracts_institution_name(self) -> None:
        resp, updated = chat(
            "I study at National Polytechnic Institute.",
            self.cit1,
            self.scheme,
            use_llm=False,
        )
        self.assertEqual(resp.extracted_fields.get("institution_name"), "National Polytechnic Institute")
        self.assertEqual(updated.fields["institution_name"].value, "National Polytechnic Institute")
        self.assertEqual(resp.missing_fields, [])

    def test_apply_extracted_fields_protects_verified(self) -> None:
        updated = apply_extracted_fields(
            self.cit1,
            {"full_name": "aarav", "institution_name": "Delhi University"},
        )
        self.assertEqual(updated.fields["full_name"].value, "Aarav Sharma")
        self.assertEqual(updated.fields["full_name"].source_doc, "aadhaar_id")
        self.assertEqual(updated.fields["institution_name"].value, "Delhi University")
        self.assertEqual(updated.fields["institution_name"].source_doc, "citizen_chat")

    def test_http_server_endpoints(self) -> None:
        server = ThreadingHTTPServer(("127.0.0.1", 0), GuidanceRequestHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                health = json.loads(r.read().decode("utf-8"))
                self.assertEqual(health["status"], "ok")

            req_body = json.dumps({
                "message": "What documents have I uploaded?",
                "profile": self.profiles_list[0],
                "use_llm": False,
            }).encode("utf-8")
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/p3/chat",
                data=req_body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as r:
                body = json.loads(r.read().decode("utf-8"))
                self.assertIn("aadhaar_id", body["chat"]["uploaded_docs"])
                self.assertEqual(body["chat"]["missing_docs"], ["bonafide_certificate"])
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
