"""Shared JSON contract schemas for P3 (Citizen Guidance).

All data contracts are isolated here so that if P1, P2, or P4 update field
names later, only this file and its callers need to be adjusted.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ProfileField:
    value: Any = None
    source_doc: str | None = None
    confidence: float = 0.0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProfileField:
        return cls(
            value=data.get("value"),
            source_doc=data.get("source_doc"),
            confidence=float(data.get("confidence") or 0.0),
        )


@dataclass
class VerifiedProfile:
    citizen_id: str
    fields: dict[str, ProfileField] = field(default_factory=dict)
    verified_docs: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VerifiedProfile:
        raw_fields = data.get("fields", {})
        parsed_fields = {
            name: ProfileField.from_dict(val)
            for name, val in raw_fields.items()
        }
        return cls(
            citizen_id=data["citizen_id"],
            fields=parsed_fields,
            verified_docs=list(data.get("verified_docs", [])),
        )


@dataclass
class SchemeRule:
    id: str
    field: str
    op: str
    value: Any
    description: str
    section: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SchemeRule:
        return cls(
            id=data["id"],
            field=data["field"],
            op=data["op"],
            value=data.get("value"),
            description=data.get("description", ""),
            section=data.get("section"),
        )


@dataclass
class PolicySection:
    section: str
    text: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PolicySection:
        return cls(section=data["section"], text=data["text"])


@dataclass
class SchemeRules:
    scheme_id: str
    title: str
    rules: list[SchemeRule] = field(default_factory=list)
    docs_required: list[str] = field(default_factory=list)
    policy_sections: list[PolicySection] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SchemeRules:
        return cls(
            scheme_id=data["scheme_id"],
            title=data["title"],
            rules=[SchemeRule.from_dict(r) for r in data.get("rules", [])],
            docs_required=list(data.get("docs_required", [])),
            policy_sections=[
                PolicySection.from_dict(s) for s in data.get("policy_sections", [])
            ],
        )


@dataclass
class PrefilledField:
    value: Any
    source_doc: str | None
    confidence: float
    needs_review: bool


@dataclass
class RuleCheckResult:
    rule_id: str
    field: str
    status: str  # "pass" | "fail" | "missing"
    reason: str
    section: str | None = None


@dataclass
class GuidanceOutput:
    citizen_id: str
    scheme_id: str
    preliminary_status: str  # "likely_eligible" | "ineligible" | "needs_info"
    prefilled_form: dict[str, PrefilledField]
    missing_fields: list[str]
    fields_needing_review: list[str]
    missing_docs: list[str]
    rule_checks: list[RuleCheckResult]
    summary_message: str
    citations: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Maps document types (aligned with P1's REQUIRED map) to the profile fields they verify.
DEFAULT_DOC_FIELD_MAP: dict[str, list[str]] = {
    "aadhaar_id": ["full_name", "name", "dob", "age"],
    "income_certificate": ["full_name", "name", "annual_income"],
    "marksheet": ["full_name", "name", "exam_percentage"],
    "bonafide_certificate": ["full_name", "name", "institution_name"],
}


@dataclass
class ChatResponse:
    reply: str
    citations: list[str]
    extracted_fields: dict[str, Any]
    uploaded_docs: list[str]
    missing_docs: list[str]
    missing_fields: list[str]
    fields_needing_review: list[str]
    doc_recommendations: dict[str, list[str]]
    preliminary_status: str
    mode: str  # "llm_gemini" | "llm_openai" | "deterministic"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
