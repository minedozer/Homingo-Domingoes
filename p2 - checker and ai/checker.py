"""P2 deliverable 3: the rule checker. Plain code, no AI.
check(profile, rules) -> Decision
"""
import operator

OPS = {
    "==": operator.eq,
    "!=": operator.ne,
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
    "in": lambda actual, allowed: actual in allowed,
    "between": lambda actual, rng: rng[0] <= actual <= rng[1],
}

MIN_CONFIDENCE = 0.8  # below this, we don't trust P1's extracted value


def check(profile, rules):
    reasons = []
    any_failed = False
    any_unknown = False
    confidence = profile.get("confidence", {})

    for rule in rules["conditions"]:
        rid, field, op, target = rule["id"], rule["field"], rule["op"], rule["value"]

        # 1. Missing value -> unknown, not failed
        if profile.get(field) is None:
            any_unknown = True
            reasons.append(f"{rid} unknown: no value for '{field}'")
            continue

        # 2. Low-confidence value -> unknown
        if confidence.get(field, 1.0) < MIN_CONFIDENCE:
            any_unknown = True
            reasons.append(f"{rid} unknown: '{field}' was read with low confidence")
            continue

        # 3. Compare
        actual = profile[field]
        try:
            passed = OPS[op](actual, target)
        except TypeError:
            any_unknown = True
            reasons.append(f"{rid} unknown: cannot compare '{field}' ({actual!r}) with {target!r}")
            continue

        if passed:
            reasons.append(f"{rid} passed: {field} {actual} satisfies {op} {target}")
        else:
            any_failed = True
            reasons.append(f"{rid} FAILED: {field} is {actual}, needs {op} {target}"
                           f" ({rule.get('source', 'no source')})")

    # 4. Documents
    have = set(profile.get("documents", []))
    missing_docs = [d for d in rules.get("docs_required", []) if d not in have]

    # 5. Decide
    if any_failed:
        decision = "rejected"
    elif any_unknown or missing_docs:
        decision = "needs_info"
    else:
        decision = "approved"

    return {"decision": decision, "reasons": reasons, "missing_docs": missing_docs}
