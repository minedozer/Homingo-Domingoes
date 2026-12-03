"""Step 2: Deterministic Pre-fill & Gap Detector for P3 (Citizen Guidance).

Reads a VerifiedProfile (from P1) and SchemeRules (from P2) and produces:
1. Pre-filled form fields with source_doc provenance and review flags.
2. Missing fields and missing required documents.
3. Preliminary rule-by-rule eligibility checks and a citizen-friendly summary.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Callable

from p3_guidance.schemas import (
    GuidanceOutput,
    PrefilledField,
    ProfileField,
    RuleCheckResult,
    SchemeRule,
    SchemeRules,
    VerifiedProfile,
)

DEFAULT_CONFIDENCE_THRESHOLD = 0.85


def compute_age(dob_str: str, reference_date: date | None = None) -> int | None:
    """Compute age in whole years from an ISO date string (YYYY-MM-DD)."""
    try:
        born = date.fromisoformat(dob_str)
    except (TypeError, ValueError):
        return None
    today = reference_date or date.today()
    had_birthday = (today.month, today.day) >= (born.month, born.day)
    return today.year - born.year - (0 if had_birthday else 1)


def _resolve_field_value(
    field_name: str,
    profile: VerifiedProfile,
    reference_date: date | None = None,
) -> Any:
    """Return the field value from profile, deriving 'age' from 'dob' if needed."""
    if field_name in profile.fields and profile.fields[field_name].value is not None:
        return profile.fields[field_name].value

    if field_name == "age" and "dob" in profile.fields:
        dob_val = profile.fields["dob"].value
        if isinstance(dob_val, str):
            return compute_age(dob_val, reference_date=reference_date)

    return None


_COMPARISONS: dict[str, Callable[[Any, Any], bool]] = {
    "<=": lambda actual, target: actual <= target,
    ">=": lambda actual, target: actual >= target,
    "<": lambda actual, target: actual < target,
    ">": lambda actual, target: actual > target,
    "==": lambda actual, target: actual == target,
    "!=": lambda actual, target: actual != target,
    "in": lambda actual, target: actual in target,
    "between": lambda actual, target: target[0] <= actual <= target[1],
    "not_null": lambda actual, _target: actual is not None and str(actual).strip() != "",
}


def evaluate_rule(
    rule: SchemeRule,
    profile: VerifiedProfile,
    reference_date: date | None = None,
) -> RuleCheckResult:
    """Evaluate a single SchemeRule against a VerifiedProfile."""
    actual = _resolve_field_value(rule.field, profile, reference_date=reference_date)

    if actual is None or (isinstance(actual, str) and not actual.strip()):
        return RuleCheckResult(
            rule_id=rule.id,
            field=rule.field,
            status="missing",
            reason=f"{rule.field} is missing. ({rule.description})",
            section=rule.section,
        )

    comparator = _COMPARISONS.get(rule.op)
    if comparator is None:
        return RuleCheckResult(
            rule_id=rule.id,
            field=rule.field,
            status="missing",
            reason=f"Unsupported operator '{rule.op}' for {rule.field}.",
            section=rule.section,
        )

    try:
        passed = comparator(actual, rule.value)
    except TypeError:
        return RuleCheckResult(
            rule_id=rule.id,
            field=rule.field,
            status="missing",
            reason=f"Invalid value type for {rule.field}: {actual!r}.",
            section=rule.section,
        )

    if passed:
        return RuleCheckResult(
            rule_id=rule.id,
            field=rule.field,
            status="pass",
            reason=f"{rule.field} ({actual}) meets requirement: {rule.description}",
            section=rule.section,
        )

    return RuleCheckResult(
        rule_id=rule.id,
        field=rule.field,
        status="fail",
        reason=f"{rule.field} ({actual}) does not meet requirement: {rule.description}",
        section=rule.section,
    )


def _build_summary(
    status: str,
    prefilled_form: dict[str, PrefilledField],
    missing_fields: list[str],
    fields_needing_review: list[str],
    missing_docs: list[str],
    rule_checks: list[RuleCheckResult],
) -> str:
    """Generate a clear, citizen-friendly summary of what was pre-filled and what's next."""
    verified_names = [
        name for name, item in prefilled_form.items() if item.value is not None
    ]

    if status == "ineligible":
        failed = [rc.reason for rc in rule_checks if rc.status == "fail"]
        return (
            "Based on your verified profile, you do not currently meet all eligibility "
            f"criteria: {'; '.join(failed)}"
        )

    parts: list[str] = []
    if verified_names:
        parts.append(
            f"Pre-filled {len(verified_names)} field(s) from your verified profile "
            f"({', '.join(verified_names)})."
        )
    if fields_needing_review:
        parts.append(
            f"Please double-check low-confidence field(s): {', '.join(fields_needing_review)}."
        )
    if missing_fields:
        parts.append(f"Still needed: {', '.join(missing_fields)}.")
    if missing_docs:
        parts.append(f"Missing document(s): {', '.join(missing_docs)}.")
    if not missing_fields and not missing_docs and not fields_needing_review:
        parts.append("All required fields and documents are verified and ready to submit.")

    return " ".join(parts)


def analyze_profile(
    profile: VerifiedProfile,
    scheme: SchemeRules,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    reference_date: date | None = None,
) -> GuidanceOutput:
    """Pre-fill form fields from VerifiedProfile and detect gaps against SchemeRules."""
    prefilled_form: dict[str, PrefilledField] = {}
    missing_fields: list[str] = []
    fields_needing_review: list[str] = []

    # Include all profile fields plus any field referenced by scheme rules (except derived 'age').
    target_fields = list(profile.fields.keys())
    for rule in scheme.rules:
        if rule.field != "age" and rule.field not in target_fields:
            target_fields.append(rule.field)

    for field_name in target_fields:
        pf: ProfileField = profile.fields.get(field_name, ProfileField())
        is_missing = pf.value is None or (isinstance(pf.value, str) and not pf.value.strip())
        low_confidence = not is_missing and pf.confidence < confidence_threshold

        prefilled_form[field_name] = PrefilledField(
            value=pf.value,
            source_doc=pf.source_doc,
            confidence=pf.confidence,
            needs_review=is_missing or low_confidence,
        )

        if is_missing:
            missing_fields.append(field_name)
        elif low_confidence:
            fields_needing_review.append(field_name)

    verified_doc_set = set(profile.verified_docs)
    missing_docs = [doc for doc in scheme.docs_required if doc not in verified_doc_set]

    rule_checks = [
        evaluate_rule(rule, profile, reference_date=reference_date)
        for rule in scheme.rules
    ]

    has_fail = any(rc.status == "fail" for rc in rule_checks)
    has_missing = any(rc.status == "missing" for rc in rule_checks) or bool(missing_docs)

    if has_fail:
        preliminary_status = "ineligible"
    elif has_missing:
        preliminary_status = "needs_info"
    else:
        preliminary_status = "likely_eligible"

    citations = sorted(
        {rc.section for rc in rule_checks if rc.section and rc.status in ("fail", "missing")}
    )

    summary_message = _build_summary(
        status=preliminary_status,
        prefilled_form=prefilled_form,
        missing_fields=missing_fields,
        fields_needing_review=fields_needing_review,
        missing_docs=missing_docs,
        rule_checks=rule_checks,
    )

    return GuidanceOutput(
        citizen_id=profile.citizen_id,
        scheme_id=scheme.scheme_id,
        preliminary_status=preliminary_status,
        prefilled_form=prefilled_form,
        missing_fields=missing_fields,
        fields_needing_review=fields_needing_review,
        missing_docs=missing_docs,
        rule_checks=rule_checks,
        summary_message=summary_message,
        citations=citations,
    )
