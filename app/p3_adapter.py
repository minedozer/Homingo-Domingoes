"""Glue between the app and P3's citizen-guidance chatbot (p3_guidance/, untouched
except for one tiny operator addition in prefill_tool.py).

It does three jobs:
  1. Turns a citizen's real, verified documents (P1) into a P3 VerifiedProfile.
  2. Turns an approved P2 scheme into P3 SchemeRules (rules + citable policy sections).
  3. Runs one chat turn and returns everything the Assistant tab needs.

Nothing here imports main.py, so there are no circular imports.
"""
import re
import sys
from pathlib import Path

# Make `import p3_guidance` work whether the folder sits next to this file or one level up.
_here = Path(__file__).resolve().parent
for _p in (_here, _here.parent):
    if (_p / "p3_guidance").is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from p3_guidance.chatbot import apply_extracted_fields, build_status_report, chat
from p3_guidance.schemas import (PolicySection, ProfileField, SchemeRule,
                                 SchemeRules, VerifiedProfile)

from extractor import TYPE_MAP
from p2_rules import all_schemes

NUMERIC_FIELDS = {"annual_income", "exam_percentage", "age"}
CHAT_FIELD_WHITELIST = {"name", "address", "dob", "age", "pincode",
                        "annual_income", "exam_percentage", "institution_name"}


# ---------- value cleaning ----------

def _coerce(field, value):
    """OCR gives strings like 'Rs 2,40,000' or '74.5%'. Rules compare numbers, so convert."""
    if field not in NUMERIC_FIELDS or isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value
    cleaned = re.sub(r"[^\d.]", "", str(value))
    if not cleaned or cleaned.count(".") > 1 or cleaned == ".":
        return value
    n = float(cleaned)
    return int(n) if n.is_integer() else n


def clean_chat_fields(raw, scheme):
    """Values the citizen typed into the chat. Only simple values for known fields."""
    allowed = CHAT_FIELD_WHITELIST | {r.field for r in scheme.rules}
    out = {}
    for k, v in (raw or {}).items():
        if k not in allowed or isinstance(v, bool) or not isinstance(v, (str, int, float)):
            continue
        if isinstance(v, str):
            v = v.strip()[:200]
            if not v:
                continue
        out[k] = _coerce(k, v)
    return out


def clean_history(history):
    out = []
    for t in (history or [])[-10:]:
        if isinstance(t, dict) and t.get("role") in ("user", "assistant") \
                and isinstance(t.get("content"), str):
            out.append({"role": t["role"], "content": t["content"][:2000]})
    return out


# ---------- P1 -> P3 profile ----------

def build_p3_profile(uid, docs):
    """docs = main.usable_docs(uid): read OK, not rejected, no unresolved name conflict."""
    fields, verified = {}, []
    for d in docs:
        canon = TYPE_MAP.get(d.get("doc_type"))
        if canon and canon not in verified:
            verified.append(canon)
        for f in d.get("fields", []):
            key = f.get("key")
            if not key or f.get("value") in (None, "not found"):
                continue
            conf = float(f.get("confidence") or 0.0)
            if key not in fields or conf > fields[key].confidence:
                fields[key] = ProfileField(value=_coerce(key, f["value"]),
                                           source_doc=canon or d.get("doc_type"),
                                           confidence=conf)
    return VerifiedProfile(citizen_id=uid, fields=fields, verified_docs=verified)


# ---------- P2 -> P3 scheme ----------

def _describe(c):
    field = str(c["field"]).replace("_", " ")
    op, v = c["op"], c.get("value")
    try:
        if op == "between":
            return f"{field} must be between {v[0]} and {v[1]}"
        if op == "not_null":
            return f"{field} must be provided"
        if op == "in":
            return f"{field} must be one of: {', '.join(map(str, v))}"
        words = {"==": "equal to", "!=": "not equal to", "<": "less than",
                 "<=": "at most", ">": "more than", ">=": "at least"}
        return f"{field} must be {words[op]} {v}"
    except Exception:
        return f"{field} {op} {v}"


def to_p3_scheme(s):
    """s = one entry from p2_rules.all_schemes()."""
    conds = s["rules"]["conditions"]
    rules, sections = [], {}
    for c in conds:
        desc = _describe(c)
        section = c.get("source") or "Scheme rules"
        rules.append(SchemeRule(id=str(c["id"]), field=c["field"], op=c["op"],
                                value=c.get("value"), description=desc, section=section))
        sections.setdefault(section, []).append(desc)
    policy = [PolicySection(section=k, text="; ".join(v) + ".") for k, v in sections.items()]
    blurb = s.get("description") or ""
    if blurb and not blurb.startswith("Generated from"):
        policy.insert(0, PolicySection(section="Scheme overview", text=blurb))
    return SchemeRules(scheme_id=s["id"], title=s["name"], rules=rules,
                       docs_required=list(s["rules"].get("docs_required", [])),
                       policy_sections=policy)


def load_p3_scheme(scheme_id):
    """Approved schemes only, same as what citizens see elsewhere. None if not found."""
    for s in all_schemes():
        if s["id"] == scheme_id and s.get("status", "approved") == "approved":
            return to_p3_scheme(s)
    return None


# ---------- what the routes call ----------

def _with_chat_fields(profile, scheme, chat_fields):
    overlay = clean_chat_fields(chat_fields, scheme)
    return apply_extracted_fields(profile, overlay) if overlay else profile


def assistant_status(profile, scheme):
    report = build_status_report(profile, scheme)
    report["docs_required"] = list(scheme.docs_required)
    return report


def p3_status(uid, docs, scheme, chat_fields=None):
    profile = _with_chat_fields(build_p3_profile(uid, docs), scheme, chat_fields)
    return assistant_status(profile, scheme)


def p3_chat_turn(uid, docs, scheme, message, history, chat_fields):
    profile = _with_chat_fields(build_p3_profile(uid, docs), scheme, chat_fields)
    response, updated = chat(message=message, profile=profile, scheme=scheme,
                             history=clean_history(history), use_llm=True)
    # Anything the citizen told the chat stays on their screen only. It is never written
    # to their verified profile and never feeds the official /my-decisions result.
    saved = {k: pf.value for k, pf in updated.fields.items() if pf.source_doc == "citizen_chat"}
    return {"chat": response.to_dict(),
            "status": assistant_status(updated, scheme),
            "chat_fields": saved}
