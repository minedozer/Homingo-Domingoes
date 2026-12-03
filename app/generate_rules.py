"""P2 deliverables 5 and 6: the LLM step plus validation.
generate_rules(scheme_name, policy_text) -> SchemeRules (status: pending_review)

Setup:  pip install google-genai     and set the GEMINI_API_KEY environment variable.
"""
import glob
import json
import time
import random

ALLOWED_OPS = {"==", "!=", "<", "<=", ">", ">=", "in", "between"}
MODEL = "gemini-flash-latest"  # check AI Studio / Google docs for the current model name

SYSTEM = """You convert government scheme policy text into a JSON rules file.

Rules for your output:
- Output ONLY one JSON object. No explanation, no markdown fences.
- Use exactly the same keys and style as the examples.
- Every eligibility condition becomes one entry in "conditions" with:
  id (r1, r2, ...), field, op, value, source.
- op must be one of: ==, !=, <, <=, >, >=, in, between
- For a range with a lower and an upper limit (e.g. age 17 to 25), use ONE condition with op "between" and value [min, max]. Never split a range into two conditions.
- Write exclusions as conditions that must be TRUE to qualify
  (e.g. "income tax payers are excluded" -> pays_income_tax == false).
- "source" must say where in the policy text the rule comes from.
- List required documents in "docs_required".
- Use ONLY field names from the allowed list given below.
- If a condition cannot be expressed in this format, do NOT invent a rule.
  Put it in a "notes" list as plain text for a human to review.
- Never guess a number. If the text does not state it, leave the rule out and add a note."""


def load_examples(folder="rules"):
    """Reads your handwritten files; these are the format examples."""
    examples = []
    for path in sorted(glob.glob(f"{folder}/*.json")):
        examples.append(open(path).read())
    return examples


def validate_rules(rules, allowed_fields=None):
    """Returns a list of problems. Empty list means the rules look well-formed."""
    problems = []
    if not isinstance(rules, dict):
        return ["top level is not an object"]
    if not rules.get("scheme"):
        problems.append("missing 'scheme'")
    conds = rules.get("conditions")
    if not isinstance(conds, list) or not conds:
        problems.append("'conditions' must be a non-empty list")
        conds = []
    seen = set()
    for i, c in enumerate(conds):
        for key in ("id", "field", "op", "value", "source"):
            if key not in c:
                problems.append(f"condition {i}: missing '{key}'")
        if c.get("op") not in ALLOWED_OPS:
            problems.append(f"condition {i}: bad op {c.get('op')!r}")
        if c.get("op") == "in" and not isinstance(c.get("value"), list):
            problems.append(f"condition {i}: 'in' needs a list value")
        if c.get("op") == "between" and not (isinstance(c.get("value"), list) and len(c["value"]) == 2):
            problems.append(f"condition {i}: 'between' needs a [min, max] list")
        if c.get("id") in seen:
            problems.append(f"condition {i}: duplicate id {c.get('id')!r}")
        seen.add(c.get("id"))
        if allowed_fields and c.get("field") not in allowed_fields:
            problems.append(f"condition {i}: unknown field {c.get('field')!r}")
    if not isinstance(rules.get("docs_required", []), list):
        problems.append("'docs_required' must be a list")
    return problems


def generate_rules(scheme_name, policy_text, allowed_fields=None):
    from google import genai  # imported here so validation works without the SDK
    from google.genai import types

    system = SYSTEM
    if allowed_fields:
        system += "\n\nAllowed field names: " + ", ".join(allowed_fields)

    examples = "\n\n".join(f"EXAMPLE {i+1}:\n{e}" for i, e in enumerate(load_examples()))
    user_message = (
        f"{examples}\n\n"
        f"NOW CONVERT THIS SCHEME.\nScheme name: {scheme_name}\n\n"
        f"POLICY TEXT:\n{policy_text}"
    )

    client = genai.Client(http_options=types.HttpOptions(api_version="v1beta"))

    response = None
    max_attempts = 3

    for attempt in range(max_attempts):
        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=user_message,
                config=types.GenerateContentConfig(
                    system_instruction=system,
                    response_mime_type="application/json",
                ),
            )
            break

        except Exception as e:
            code = getattr(e, "code", None)

            if code not in (429, 500, 502, 503, 504):
                raise

            if attempt == max_attempts - 1:
                raise

            delay = (2 ** attempt) + random.uniform(0, 0.5)
            print(
                f"Gemini temporarily unavailable. "
                f"Retrying in {delay:.1f}s..."
            )
            time.sleep(delay)

    if response is None or not response.text:
        raise ValueError("Gemini returned an empty response")

    text = response.text.strip()

    text = text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()

    rules = json.loads(text)  # raises an error if Gemini returned bad JSON
    problems = validate_rules(rules, allowed_fields)
    if problems:
        raise ValueError("Generated rules failed validation: " + "; ".join(problems))

    rules["status"] = "pending_review"  # a human must flip this to "approved"
    return rules


if __name__ == "__main__":
    # Offline self-test of the validator (no API key needed)
    good = json.load(open("rules/pm_kisan_sample.json"))
    print("good file problems:", validate_rules(good))
    bad = {"scheme": "X", "conditions": [{"id": "r1", "field": "age", "op": "approx", "value": 5}]}
    print("bad file problems:", validate_rules(bad))
