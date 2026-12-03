"""Unit tests for Step 2 prefill_tool against Step 1 mock contracts."""

from __future__ import annotations

import json
import unittest
from datetime import date
from pathlib import Path

from p3_guidance.prefill_tool import analyze_profile, compute_age
from p3_guidance.schemas import SchemeRules, VerifiedProfile

MOCKS_DIR = Path(__file__).parent / "mocks"


class TestPrefillTool(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        scheme_data = json.loads((MOCKS_DIR / "mock_scheme.json").read_text(encoding="utf-8"))
        profiles_data = json.loads((MOCKS_DIR / "mock_profiles.json").read_text(encoding="utf-8"))
        cls.scheme = SchemeRules.from_dict(scheme_data)
        cls.profiles = {p["citizen_id"]: VerifiedProfile.from_dict(p) for p in profiles_data}
        cls.ref_date = date(2026, 11, 28)

    def test_compute_age(self) -> None:
        self.assertEqual(compute_age("2005-04-12", reference_date=self.ref_date), 21)
        self.assertEqual(compute_age("2005-12-01", reference_date=self.ref_date), 20)
        self.assertIsNone(compute_age("not-a-date", reference_date=self.ref_date))

    def test_needs_info_citizen(self) -> None:
        out = analyze_profile(self.profiles["cit_001"], self.scheme, reference_date=self.ref_date)
        self.assertEqual(out.preliminary_status, "needs_info")
        self.assertEqual(out.missing_fields, ["institution_name"])
        self.assertEqual(out.missing_docs, ["bonafide_certificate"])
        self.assertEqual(out.fields_needing_review, [])
        self.assertEqual(out.prefilled_form["annual_income"].value, 240000)
        self.assertEqual(out.prefilled_form["annual_income"].source_doc, "income_certificate")
        self.assertFalse(out.prefilled_form["annual_income"].needs_review)

    def test_ineligible_income_citizen(self) -> None:
        out = analyze_profile(self.profiles["cit_002"], self.scheme, reference_date=self.ref_date)
        self.assertEqual(out.preliminary_status, "ineligible")
        self.assertEqual(out.missing_fields, [])
        self.assertEqual(out.missing_docs, [])
        self.assertIn("Section 3.2 - Income Limit", out.citations)
        self.assertIn("420000", out.summary_message)

    def test_low_confidence_review_citizen(self) -> None:
        out = analyze_profile(self.profiles["cit_003"], self.scheme, reference_date=self.ref_date)
        self.assertEqual(out.preliminary_status, "likely_eligible")
        self.assertEqual(out.fields_needing_review, ["exam_percentage"])
        self.assertTrue(out.prefilled_form["exam_percentage"].needs_review)
        self.assertIn("exam_percentage", out.summary_message)


if __name__ == "__main__":
    unittest.main()
