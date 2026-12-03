from generate_rules import generate_rules
from extractor import TYPE_MAP

# Fields P1 actually extracts. A rule on anything else always comes back "unknown".
ALLOWED_FIELDS = ["name", "address", "dob", "age", "pincode",
                  "annual_income", "exam_percentage", "institution_name"]

DOC_NAMES = sorted(set(TYPE_MAP.values()))


def policy_to_rules(policy_text, scheme_name="Scheme"):
    text = (policy_text + "\n\nIn docs_required use ONLY these document names: "
            + ", ".join(DOC_NAMES) + ".")
    rules = generate_rules(scheme_name, text, allowed_fields=ALLOWED_FIELDS)

    notes = rules.get("notes") or []
    description = "Generated from the policy text."
    if notes:
        description += " Needs human review: " + "; ".join(str(n) for n in notes)

    return {
        "description": description,
        "rules": {"conditions": rules["conditions"],
                  "docs_required": rules.get("docs_required", [])},
    }