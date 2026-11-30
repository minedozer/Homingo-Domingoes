"""Part 3: Grounded Citizen Guidance Chatbot for P3.

Handles citizen questions about:
1. Which documents have been uploaded (and which are missing).
2. Which fields are left to be verified (missing or low-confidence).
3. Which files should be uploaded to fill those fields.
4. Scheme eligibility & policy Q&A with section citations.
5. Extracting missing field values from natural-language replies.

Works in two modes:
- LLM mode (when GEMINI_API_KEY or OPENAI_API_KEY is set): grounded JSON responses.
- Deterministic fallback mode (no API key needed): intent-based responses using
  analyze_profile() and policy_sections.
"""

from __future__ import annotations

import copy
import json
import os
import re
import urllib.error
import urllib.request
from typing import Any

from p3_guidance.prefill_tool import DEFAULT_CONFIDENCE_THRESHOLD, analyze_profile
from p3_guidance.schemas import (
    DEFAULT_DOC_FIELD_MAP,
    ChatResponse,
    GuidanceOutput,
    ProfileField,
    SchemeRules,
    VerifiedProfile,
)


def recommend_docs_for_fields(
    fields_to_fill: list[str],
    doc_field_map: dict[str, list[str]] | None = None,
) -> dict[str, list[str]]:
    """Map each unverified/missing field to the document type(s) that verify it."""
    mapping = doc_field_map or DEFAULT_DOC_FIELD_MAP
    recommendations: dict[str, list[str]] = {}
    for field_name in fields_to_fill:
        matching_docs = [
            doc_type
            for doc_type, covered_fields in mapping.items()
            if field_name in covered_fields
        ]
        if matching_docs:
            recommendations[field_name] = matching_docs
    return recommendations


def build_status_report(
    profile: VerifiedProfile,
    scheme: SchemeRules,
    doc_field_map: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Return a structured status report of docs, unverified fields, and upload advice."""
    guidance = analyze_profile(profile, scheme)
    fields_to_verify = list(
        dict.fromkeys(guidance.missing_fields + guidance.fields_needing_review)
    )
    doc_recs = recommend_docs_for_fields(fields_to_verify, doc_field_map=doc_field_map)

    return {
        "citizen_id": profile.citizen_id,
        "scheme_id": scheme.scheme_id,
        "preliminary_status": guidance.preliminary_status,
        "uploaded_docs": list(profile.verified_docs),
        "missing_docs": guidance.missing_docs,
        "missing_fields": guidance.missing_fields,
        "fields_needing_review": guidance.fields_needing_review,
        "doc_recommendations": doc_recs,
        "guidance": guidance.to_dict(),
    }


def apply_extracted_fields(
    profile: VerifiedProfile,
    extracted_fields: dict[str, Any],
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> VerifiedProfile:
    """Return a new VerifiedProfile with extracted chat fields merged in.

    Fields that are already verified with confidence >= threshold from a real
    document source are NEVER overwritten by chat-extracted values.
    """
    updated = copy.deepcopy(profile)
    for field_name, val in extracted_fields.items():
        if val is None or (isinstance(val, str) and not val.strip()):
            continue
        existing = updated.fields.get(field_name)
        already_verified = (
            existing is not None
            and existing.value is not None
            and existing.source_doc is not None
            and existing.source_doc != "citizen_chat"
            and existing.confidence >= confidence_threshold
        )
        if already_verified:
            print(
                f"[P3 chat] Skipping extraction for '{field_name}': already verified "
                f"from '{existing.source_doc}' (confidence={existing.confidence:.2f})"
            )
            continue
        updated.fields[field_name] = ProfileField(
            value=val,
            source_doc="citizen_chat",
            confidence=0.85,
        )
    return updated


def _extract_fields_heuristic(message: str, missing_fields: list[str]) -> dict[str, Any]:
    """Simple fallback extractor when no LLM key is configured."""
    extracted: dict[str, Any] = {}
    if "institution_name" in missing_fields:
        match = re.search(
            r"(?:study at|enrolled (?:at|in)|college is|institution is)\s+([A-Za-z0-9 &.,'-]{3,80})",
            message,
            flags=re.IGNORECASE,
        )
        if match:
            extracted["institution_name"] = match.group(1).strip(" .")
    return extracted


def _match_policy_sections(message: str, scheme: SchemeRules) -> list[tuple[str, str]]:
    """Find policy sections whose text or title shares keywords with the user's message."""
    tokens = {w for w in re.findall(r"[a-z]{3,}", message.lower())}
    stop = {"what", "which", "have", "that", "this", "with", "from", "for", "the", "are", "how", "can"}
    keywords = tokens - stop
    if not keywords:
        return []

    scored: list[tuple[int, str, str]] = []
    for sec in scheme.policy_sections:
        haystack = f"{sec.section} {sec.text}".lower()
        score = sum(1 for kw in keywords if kw in haystack)
        if score > 0:
            scored.append((score, sec.section, sec.text))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [(sec, txt) for _, sec, txt in scored[:2]]


def _deterministic_reply(
    message: str,
    profile: VerifiedProfile,
    scheme: SchemeRules,
    guidance: GuidanceOutput,
    doc_recs: dict[str, list[str]],
    extracted: dict[str, Any],
) -> tuple[str, list[str]]:
    """Generate an accurate, grounded response without an LLM API key."""
    q = message.lower()
    parts: list[str] = []
    citations = list(guidance.citations)

    if extracted:
        formatted = ", ".join(f"{k} = {v}" for k, v in extracted.items())
        parts.append(f"Got it — I've updated your application with: {formatted}.")

    asks_uploaded = any(k in q for k in ("upload", "uploaded", "submitted", "document", "docs", "file"))
    asks_fields = any(k in q for k in ("field", "left", "verify", "verified", "missing", "review", "remaining"))
    asks_how_to_get = any(k in q for k in ("where", "how to get", "website", "office", "obtain", "apply for"))
    asks_eligibility = any(k in q for k in ("eligible", "qualify", "status", "approved", "rejected"))

    if asks_how_to_get:
        parts.append(
            "For obtaining missing documents (such as a Tehsildar/Revenue income certificate "
            "or a college Bonafide Certificate), live portal/office lookup will be added in Part 5. "
            "In general, your college/institution issues the Bonafide Certificate, and your local "
            "Tehsildar/e-District portal issues the Income Certificate."
        )
        for sec in scheme.policy_sections:
            if "certificate" in sec.text.lower() and sec.section not in citations:
                citations.append(sec.section)

    if asks_uploaded:
        uploaded_str = ", ".join(profile.verified_docs) if profile.verified_docs else "none yet"
        missing_str = ", ".join(guidance.missing_docs) if guidance.missing_docs else "none"
        parts.append(
            f"Uploaded documents: {uploaded_str}. Missing required documents: {missing_str}."
        )

    if asks_fields or (asks_uploaded and (guidance.missing_fields or guidance.fields_needing_review)):
        if guidance.missing_fields:
            parts.append(f"Fields left to verify: {', '.join(guidance.missing_fields)}.")
        else:
            parts.append("No required fields are missing.")

        if guidance.fields_needing_review:
            parts.append(
                f"Low-confidence fields needing your review: {', '.join(guidance.fields_needing_review)}."
            )

        if doc_recs:
            rec_lines = [
                f"{field} <- upload {' or '.join(docs)}"
                for field, docs in doc_recs.items()
            ]
            parts.append("Files to upload to fill/verify those fields: " + "; ".join(rec_lines) + ".")

    if asks_eligibility or not parts:
        parts.append(guidance.summary_message)

    if not asks_uploaded and not asks_fields and not asks_how_to_get:
        matched = _match_policy_sections(message, scheme)
        for sec_name, sec_text in matched:
            parts.append(f"[{sec_name}] {sec_text}")
            if sec_name not in citations:
                citations.append(sec_name)

    return " ".join(parts), citations


def _build_llm_prompt(
    profile: VerifiedProfile,
    scheme: SchemeRules,
    guidance: GuidanceOutput,
    doc_recs: dict[str, list[str]],
) -> str:
    policy_blob = "\n".join(f"- [{s.section}]: {s.text}" for s in scheme.policy_sections)
    rules_blob = "\n".join(
        f"- {r.id} ({r.field} {r.op} {r.value}): {r.description} [{r.section}]"
        for r in scheme.rules
    )
    verified_fields = {
        name: pf.value
        for name, pf in profile.fields.items()
        if pf.value is not None and name not in guidance.missing_fields and name not in guidance.fields_needing_review
    }
    return (
        f"You are the Citizen Guidance Assistant for '{scheme.title}' ({scheme.scheme_id}).\n"
        "RULES:\n"
        "1. LANGUAGE: Always reply in the EXACT same language and script as the user's latest message "
        "(e.g., Hinglish -> Hinglish, Tanglish -> Tanglish, Hindi -> Hindi, Tamil -> Tamil, English -> English). "
        "Keep policy section names in citations as written.\n"
        "2. PROTECT VERIFIED DATA: NEVER modify, overwrite, or re-extract fields that are already verified. "
        "Your `extracted_fields` object MUST ONLY contain fields listed in MISSING FIELDS or FIELDS NEEDING REVIEW.\n"
        "3. Answer ONLY using the provided profile state, rules, and policy sections.\n"
        "4. Do NOT ask for fields that are already verified with high confidence.\n"
        "5. When asked about uploaded docs, missing fields, or what files to upload, use the exact state below.\n"
        "6. If asked how/where to obtain a document from an external website/office, give brief general guidance "
        "based on the policy text and note that live portal search will be added in Part 5.\n"
        "7. Return STRICT JSON with keys: "
        '{"reply": string, "citations": [string], "extracted_fields": {field_name: value}}.\n\n'
        f"VERIFIED FIELDS (LOCKED - DO NOT OVERWRITE): {json.dumps(verified_fields)}\n"
        f"UPLOADED DOCS: {json.dumps(profile.verified_docs)}\n"
        f"MISSING DOCS: {json.dumps(guidance.missing_docs)}\n"
        f"MISSING FIELDS: {json.dumps(guidance.missing_fields)}\n"
        f"FIELDS NEEDING REVIEW: {json.dumps(guidance.fields_needing_review)}\n"
        f"DOC RECOMMENDATIONS FOR UNVERIFIED FIELDS: {json.dumps(doc_recs)}\n"
        f"PRELIMINARY STATUS: {guidance.preliminary_status}\n"
        f"CURRENT SUMMARY: {guidance.summary_message}\n\n"
        f"SCHEME RULES:\n{rules_blob}\n\n"
        f"POLICY SECTIONS:\n{policy_blob}\n"
    )


def _call_gemini(system_prompt: str, message: str, history: list[dict[str, str]], api_key: str) -> dict[str, Any]:
    model = os.environ.get("GEMINI_MODEL", "gemini-flash-latest")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    contents = []
    for turn in history:
        role = "model" if turn.get("role") == "assistant" else "user"
        contents.append({"role": role, "parts": [{"text": turn.get("content", "")}]})
    contents.append({"role": "user", "parts": [{"text": message}]})

    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": contents,
        "generationConfig": {"responseMimeType": "application/json"},
    }
    req_data = json.dumps(payload).encode("utf-8")

    # Retry up to 3 times on 503 (overload) with exponential backoff
    import time
    delays = [2, 5, 12]
    last_exc: Exception | None = None
    for attempt, delay in enumerate(delays, start=1):
        try:
            req = urllib.request.Request(
                url,
                data=req_data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            return json.loads(text)
        except urllib.error.HTTPError as exc:
            if exc.code == 503:
                body = exc.read().decode("utf-8", errors="replace")
                print(f"[P3 LLM] 503 overload (attempt {attempt}/3). Retrying in {delay}s... {body[:120]}")
                last_exc = exc
                time.sleep(delay)
            else:
                raise
        except TimeoutError as exc:
            print(f"[P3 LLM] Timeout (attempt {attempt}/3). Retrying in {delay}s...")
            last_exc = exc
            time.sleep(delay)
    raise last_exc  # re-raise after all retries exhausted


def _call_openai(system_prompt: str, message: str, history: list[dict[str, str]], api_key: str) -> dict[str, Any]:
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    url = "https://api.openai.com/v1/chat/completions"
    messages = [{"role": "system", "content": system_prompt}]
    for turn in history:
        messages.append({"role": turn.get("role", "user"), "content": turn.get("content", "")})
    messages.append({"role": "user", "content": message})

    payload = {
        "model": model,
        "messages": messages,
        "response_format": {"type": "json_object"},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    text = data["choices"][0]["message"]["content"]
    return json.loads(text)


def chat(
    message: str,
    profile: VerifiedProfile,
    scheme: SchemeRules,
    history: list[dict[str, str]] | None = None,
    doc_field_map: dict[str, list[str]] | None = None,
    use_llm: bool = True,
) -> tuple[ChatResponse, VerifiedProfile]:
    """Process one citizen chat turn, returning (ChatResponse, updated_profile)."""
    history = history or []
    guidance = analyze_profile(profile, scheme)
    fields_to_verify = list(
        dict.fromkeys(guidance.missing_fields + guidance.fields_needing_review)
    )
    doc_recs = recommend_docs_for_fields(fields_to_verify, doc_field_map=doc_field_map)

    mode = "deterministic"
    llm_result: dict[str, Any] | None = None

    if use_llm:
        gemini_key = os.environ.get("GEMINI_API_KEY")
        openai_key = os.environ.get("OPENAI_API_KEY")
        system_prompt = _build_llm_prompt(profile, scheme, guidance, doc_recs)
        try:
            if gemini_key:
                llm_result = _call_gemini(system_prompt, message, history, gemini_key)
                mode = "llm_gemini"
            elif openai_key:
                llm_result = _call_openai(system_prompt, message, history, openai_key)
                mode = "llm_openai"
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            print(f"[P3 LLM] HTTP {exc.code} from {'Gemini' if gemini_key else 'OpenAI'}: {body[:400]}")
            llm_result = None
            mode = "deterministic"
        except (urllib.error.URLError, KeyError, json.JSONDecodeError, TimeoutError) as exc:
            print(f"[P3 LLM] Error ({type(exc).__name__}): {exc}")
            llm_result = None
            mode = "deterministic"

    if llm_result is not None:
        reply = str(llm_result.get("reply", ""))
        citations = list(llm_result.get("citations", []))
        raw_extracted = dict(llm_result.get("extracted_fields", {}))
        allowed_fields = set(guidance.missing_fields + guidance.fields_needing_review)
        extracted = {
            k: v for k, v in raw_extracted.items()
            if k in allowed_fields and v is not None and (not isinstance(v, str) or v.strip())
        }
    else:
        extracted = _extract_fields_heuristic(message, guidance.missing_fields)
        updated_preview = apply_extracted_fields(profile, extracted) if extracted else profile
        updated_guidance = analyze_profile(updated_preview, scheme) if extracted else guidance
        updated_fields_to_verify = list(
            dict.fromkeys(updated_guidance.missing_fields + updated_guidance.fields_needing_review)
        )
        updated_doc_recs = recommend_docs_for_fields(
            updated_fields_to_verify, doc_field_map=doc_field_map
        )
        reply, citations = _deterministic_reply(
            message=message,
            profile=updated_preview,
            scheme=scheme,
            guidance=updated_guidance,
            doc_recs=updated_doc_recs,
            extracted=extracted,
        )

    updated_profile = apply_extracted_fields(profile, extracted) if extracted else profile
    final_guidance = analyze_profile(updated_profile, scheme) if extracted else guidance
    final_fields_to_verify = list(
        dict.fromkeys(final_guidance.missing_fields + final_guidance.fields_needing_review)
    )
    final_doc_recs = recommend_docs_for_fields(
        final_fields_to_verify, doc_field_map=doc_field_map
    )

    response = ChatResponse(
        reply=reply,
        citations=citations,
        extracted_fields=extracted,
        uploaded_docs=list(updated_profile.verified_docs),
        missing_docs=final_guidance.missing_docs,
        missing_fields=final_guidance.missing_fields,
        fields_needing_review=final_guidance.fields_needing_review,
        doc_recommendations=final_doc_recs,
        preliminary_status=final_guidance.preliminary_status,
        mode=mode,
    )
    return response, updated_profile
