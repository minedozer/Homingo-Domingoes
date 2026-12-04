"""Adapter between the app and P1's OCR pipeline (p1_pipeline.py)."""
import os

# What the upload dropdown says -> P1's document types
TYPE_MAP = {
    "income certificate": "income_certificate",
    "id proof": "aadhaar_id",
    "marksheet": "marksheet",
    "bonafide certificate": "bonafide_certificate",
}


def _row(key, value, conf, doc):
    return {"field": key.replace("_", " "), "key": key, "value": value,
            "confidence": float(conf), "source_doc": doc["filename"]}


def extract_fields(doc, citizen):
    """Returns [{"field", "key", "value", "confidence", "source_doc"}], or [] on failure."""
    try:
        import p1_pipeline
        p = p1_pipeline.build_profile(
            doc["path"],
            use_llm=bool(os.getenv("ANTHROPIC_API_KEY")),
            doc_type_override=TYPE_MAP.get(doc["doc_type"].strip().lower()),
        )
    except Exception as e:
        print("P1 pipeline failed:", e)
        return []

    rows = [_row(k, f["value"], f["confidence"], doc)
            for k, f in p["fields"].items()
            if f.get("value") is not None and k != "financial_year"]
    have = {r["key"] for r in rows}

    # required fields P1 flagged as missing/unreadable show up as 0% so the officer sees them
    for flag in p["flags"]:
        if flag.startswith("income_"):
            key = "annual_income"
        elif flag.endswith("_missing"):
            key = flag[:-len("_missing")]
        else:
            continue
        if key not in have:
            rows.append(_row(key, "not found", 0.0, doc))
            have.add(key)
    return rows
