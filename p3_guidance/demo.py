"""Quick CLI demo running Step 2 (pre-fill & gap detector) on Step 1 mocks."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from p3_guidance.prefill_tool import analyze_profile
from p3_guidance.schemas import SchemeRules, VerifiedProfile

MOCKS_DIR = Path(__file__).parent / "mocks"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    scheme_data = json.loads((MOCKS_DIR / "mock_scheme.json").read_text(encoding="utf-8"))
    profiles_data = json.loads((MOCKS_DIR / "mock_profiles.json").read_text(encoding="utf-8"))

    scheme = SchemeRules.from_dict(scheme_data)
    print(f"Scheme: {scheme.title} ({scheme.scheme_id})\n" + "=" * 60)

    for raw_profile in profiles_data:
        profile = VerifiedProfile.from_dict(raw_profile)
        result = analyze_profile(profile, scheme)
        print(f"\nCitizen: {result.citizen_id} | Status: {result.preliminary_status}")
        print(f"Summary: {result.summary_message}")
        print(f"Missing fields: {result.missing_fields}")
        print(f"Needs review:   {result.fields_needing_review}")
        print(f"Missing docs:   {result.missing_docs}")
        print(f"Citations:      {result.citations}")


if __name__ == "__main__":
    main()
