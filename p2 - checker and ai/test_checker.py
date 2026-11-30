import json
from checker import check

rules = json.load(open("rules/pm_kisan_sample.json"))

good = {
    "is_farmer_family": True, "pays_income_tax": False,
    "holds_constitutional_post": False, "monthly_pension": 0,
    "documents": ["aadhaar", "land_record", "bank_passbook"],
}

def variant(**changes):
    p = dict(good); p.update(changes); return p

def test_approved():
    assert check(good, rules)["decision"] == "approved"

def test_rejected_income_tax():
    assert check(variant(pays_income_tax=True), rules)["decision"] == "rejected"

def test_edge_pension_exactly_at_limit():
    # rule is "< 10000", so exactly 10000 must fail
    assert check(variant(monthly_pension=10000), rules)["decision"] == "rejected"
    assert check(variant(monthly_pension=9999), rules)["decision"] == "approved"

def test_missing_doc():
    d = check(variant(documents=["aadhaar"]), rules)
    assert d["decision"] == "needs_info"
    assert d["missing_docs"] == ["land_record", "bank_passbook"]

def test_missing_field():
    p = dict(good); del p["monthly_pension"]
    assert check(p, rules)["decision"] == "needs_info"

def test_low_confidence():
    p = variant(confidence={"monthly_pension": 0.4})
    assert check(p, rules)["decision"] == "needs_info"

def test_fail_beats_missing():
    # a clear failure should reject even if a document is missing
    p = variant(pays_income_tax=True, documents=[])
    assert check(p, rules)["decision"] == "rejected"

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok  ", name)
    print("\nExample decision:")
    print(json.dumps(check(variant(documents=["aadhaar"]), rules), indent=2))
