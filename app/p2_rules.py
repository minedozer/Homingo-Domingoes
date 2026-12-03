"""Glue between the app and P2's rule checker (checker.py, untouched).
Schemes live in schemes.json so officers can add new ones (see scheme_converter.py)."""
import json, re
from pathlib import Path
import checker
import storage

# P1's scheme uses two operators P2's checker does not know yet; add them here
checker.OPS["between"] = lambda actual, t: t[0] <= actual <= t[1]
checker.OPS["not_null"] = lambda actual, t: actual is not None

DOC_LABEL = {
    "aadhaar_id": "Aadhaar ID", "income_certificate": "Income certificate",
    "marksheet": "Marksheet", "bonafide_certificate": "Bonafide certificate",
}

FILE = Path("schemes.json")

# Seed scheme (from P1's mock_scheme.json), written to schemes.json on first run
DEFAULT = {
    "post_matric": {
        "name": "State Post-Matric Merit-cum-Means Scholarship",
        "description": "Scholarship for students aged 17 to 25 from families earning up to Rs 3,00,000.",
        "rules": {
            "conditions": [
                {"id": "R1", "field": "age", "op": "between", "value": [17, 25],
                 "source": "Section 2.1 - Age & Residency"},
                {"id": "R2", "field": "annual_income", "op": "<=", "value": 300000,
                 "source": "Section 3.2 - Income Limit"},
                {"id": "R3", "field": "exam_percentage", "op": ">=", "value": 60,
                 "source": "Section 3.3 - Academic Merit"},
                {"id": "R4", "field": "institution_name", "op": "not_null", "value": True,
                 "source": "Section 2.2 - Enrollment"},
            ],
            "docs_required": ["aadhaar_id", "income_certificate", "marksheet", "bonafide_certificate"],
        },
    },
}


def _load():
    schemes = storage.load("schemes", None)
    if schemes is None:
        schemes = DEFAULT
        storage.save("schemes", schemes)
    return schemes


def _save(schemes):
    storage.save("schemes", schemes)

def list_schemes():
    return [{"id": k, "name": v["name"], "description": v["description"]} for k, v in _load().items()]
def prettify(text):
    """'R1' -> 'Rule 1' and 'exam_percentage' -> 'exam percentage'."""
    text = re.sub(r"\b[Rr](\d+)\b", r"Rule \1", str(text))
    return re.sub(r"(?<=[A-Za-z0-9])_(?=[A-Za-z0-9])", " ", text)

def decide(profile, scheme_id):
    """profile = flat dict: {"age": 20, "annual_income": 250000, ..., "confidence": {...}, "documents": [...]}"""
    r = checker.check(profile, _load()[scheme_id]["rules"])
    return {"status": r["decision"], "reasons": [prettify(x) for x in r["reasons"]],
            "missing_docs": [DOC_LABEL.get(d, d) for d in r["missing_docs"]]}


def _validate(rules):
    """Reject malformed output from the AI before it is saved."""
    conds = rules.get("conditions")
    if not isinstance(conds, list) or not conds:
        raise ValueError("no conditions")
    for c in conds:
        if not {"id", "field", "op", "value"} <= set(c) or c["op"] not in checker.OPS:
            raise ValueError(f"bad condition: {c}")
    rules.setdefault("docs_required", [])


def add_scheme(name, description, rules):
    _validate(rules)
    schemes = _load()
    base = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "scheme"
    sid, n = base, 2
    while sid in schemes:
        sid, n = f"{base}_{n}", n + 1
    schemes[sid] = {"name": name, "description": description, "rules": rules}
    FILE.write_text(json.dumps(schemes, indent=2), encoding="utf-8")
    return {"id": sid, **schemes[sid]}
def delete_scheme(scheme_id):
    schemes = _load()
    if scheme_id not in schemes:
        raise KeyError(scheme_id)
    del schemes[scheme_id]
    FILE.write_text(json.dumps(schemes, indent=2), encoding="utf-8")
