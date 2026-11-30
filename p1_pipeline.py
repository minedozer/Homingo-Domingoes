# P1 pipeline, cleaned from the Colab export: Colab-only cells removed, logic untouched.
"""
Upgraded Document Verifier & Scheme Evaluator for Google Colab.
Supports: aadhaar_id, income_certificate, marksheet, bonafide_certificate
Evaluates extracted fields against mock_scheme.json rules.
"""
import base64
import difflib
import hashlib
import hmac
import io
import json
import os
import re

from datetime import date, datetime, timezone
from pathlib import Path

import pytesseract
from PIL import Image, ImageOps
import os
if os.name == "nt":      # your Windows laptop
    pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    POPPLER_PATH = r"C:\Users\Santosh\Downloads\Release-26.09.0-0\poppler-26.09.0\Library\bin"
else:                    # the server (Linux), where both are on PATH
    POPPLER_PATH = None
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
POPPLER_PATH = r"C:\Users\Santosh\Downloads\Release-26.09.0-0\poppler-26.09.0\Library\bin"
SECRET = b"change-me-hackathon-key"
REVIEW_THRESHOLD = 0.80
OCR_LANG = "eng"
LLM_MODEL = "claude-sonnet-4-5"
LLM_ONLY_CONF = 0.75

# ---------- 1. EXPANDED LABEL VOCABULARY ----------
ALIASES = {
    "name": [
        "applicant name", "name of applicant", "name of the applicant",
        "student name", "name of student", "name of the student",
        "full name", "candidate name", "name"
    ],
    "address": [
        "residential address", "permanent address", "present address",
        "address of applicant", "place of residence", "address"
    ],
    "income": [
        "annual household income", "annual family income", "total annual income",
        "gross annual income", "annual income", "family income",
        "household income", "income per annum", "yearly income", "total income"
    ],
    "income_words": [
        "income in words", "amount in words", "rupees in words",
        "in words", "rupees"
    ],
    "dob": [
        "date of birth", "birth date", "d.o.b", "dob"
    ],
    "exam_percentage": [
        "percentage", "aggregate percentage", "total percentage",
        "overall percentage", "marks percentage", "aggregate marks",
        "cgpa", "sgpa", "gpa", "result percentage", "percentage of marks"
    ],
    "institution_name": [
        "institution name", "name of institution", "name of the institution",
        "college name", "name of college", "name of the college",
        "university name", "name of university", "school name", "institute name"
    ],
    "period": [
        "assessment period", "period of assessment", "year of assessment", "academic year"
    ],
}

OTHER_LABELS = [
    "sample reference", "reference no", "reference number", "certificate no",
    "certificate number", "certificate id", "record no", "record number",
    "ref no", "financial year", "issue date", "date of issue", "roll no",
    "roll number", "registration no", "register number", "enrolment no",
    "document status", "issuing authority", "issued by", "signature", "seal",
    "date", "place", "remarks", "father's name", "name of father",
    "mother's name", "name of mother", "gender", "caste", "category",
    "occupation", "course", "program", "branch", "semester", "year", "principal"
]

ALL_LABELS = (
    [(l, f) for f, ls in ALIASES.items() for l in ls]
    + [(l, None) for l in OTHER_LABELS]
)

REQUIRED = {
    "aadhaar_id": ["name", "dob", "age"],
    "income_certificate": ["name", "annual_income"],
    "marksheet": ["name", "exam_percentage"],
    "bonafide_certificate": ["name", "institution_name"],
    "unknown": ["name"]
}


# ---------- 2. IMAGE LOADING & OCR ----------
def load_image(path):
    p = Path(path)
    if p.suffix.lower() == ".pdf":
        from pdf2image import convert_from_path
        return convert_from_path(str(p), dpi=200, first_page=1, last_page=1, poppler_path=POPPLER_PATH)[0]
    return Image.open(p)


def preprocess(img):
    g = ImageOps.autocontrast(ImageOps.grayscale(img))
    if g.width < 1000:
        g = g.resize((1600, int(g.height * 1600 / g.width)), Image.LANCZOS)
    return g


def ocr(img, psm):
    cfg = f"--psm {psm}"
    text = pytesseract.image_to_string(img, lang=OCR_LANG, config=cfg)
    d = pytesseract.image_to_data(
        img, lang=OCR_LANG, config=cfg, output_type=pytesseract.Output.DICT
    )
    words = [
        (w, float(c) / 100)
        for w, c in zip(d["text"], d["conf"])
        if w.strip() and float(c) >= 0
    ]
    return text, words


def conf_for(raw, words):
    toks = {t.strip(".,:%") for t in str(raw).split()}
    hits = [c for w, c in words if w.strip(".,:%") in toks]
    pool = hits or [c for _, c in words]
    return sum(pool) / len(pool) if pool else 0.0


# ---------- 3. PARSERS & HELPERS ----------
UNITS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30,
    "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90
}
SCALES = {"thousand": 1_000, "lakh": 100_000, "lac": 100_000, "crore": 10_000_000}


def words_to_number(text):
    total, cur, seen = 0, 0, False
    for w in re.findall(r"[a-z]+", text.lower()):
        if w in UNITS:
            cur += UNITS[w]
            seen = True
        elif w == "hundred":
            cur = max(cur, 1) * 100
            seen = True
        elif w in SCALES:
            total += max(cur, 1) * SCALES[w]
            cur = 0
            seen = True
    return total + cur if seen else None


def match_label(line):
    toks, low, best = line.split(), line.lower(), None
    for lab, field in ALL_LABELS:
        n = len(lab.split())
        cands = []
        if len(toks) >= n:
            head = " ".join(toks[:n]).lower().rstrip(":-–—|. ")
            r = difflib.SequenceMatcher(None, head, lab).ratio()
            if r >= 0.85:
                cands.append((r, " ".join(toks[n:]).lstrip(":-–—|. ").strip(), False))
        if field == "income" and n >= 3 and len(line) >= len(lab):
            r = difflib.SequenceMatcher(None, low[:len(lab)], lab).ratio()
            if r >= 0.80:
                cands.append((r, line[len(lab):].lstrip(":-–—|. ").strip(), r < 0.97))
        for r, value, damaged in cands:
            if best is None or (n, r) > best[:2]:
                best = (n, r, field, value, damaged)
    return best[2:] if best else None


def parse_amount(s):
    s = re.sub(r"\s*,\s*", ",", s)
    for m in re.finditer(r"(\d[\d,]*(?:\.\d+)?)\s*(lakhs?|lacs?|crores?)?", s, re.I):
        num, unit = m.group(1), (m.group(2) or "").lower()
        v = float(num.replace(",", ""))
        if unit:
            v *= 10_000_000 if unit.startswith("crore") else 100_000
        elif "," not in num and 1990 <= v <= 2100:
            continue
        if v >= 1000:
            return int(v)
    return None


def parse_percentage(s):
    """Extracts percentage (0-100) or converts 10-point CGPA to percentage."""
    m = re.search(r"(\d{1,3}(?:\.\d{1,2})?)\s*%", s)
    if m:
        val = float(m.group(1))
        if 0 <= val <= 100:
            return round(val, 2)
    m_cgpa = re.search(r"(?:cgpa|sgpa|gpa)\s*[:=-]?\s*(\d{1,2}(?:\.\d{1,2})?)", s, re.I)
    if m_cgpa:
        val = float(m_cgpa.group(1))
        if 0 < val <= 10.0:
            return round(val * 9.5, 2)
    m_num = re.search(r"\b(\d{2}(?:\.\d{1,2})?)\b", s)
    if m_num:
        val = float(m_num.group(1))
        if 30 <= val <= 100:
            return round(val, 2)
    return None


def parse_date(s):
    m = re.search(r"(\d{1,2})\s*[-/.]\s*(\d{1,2})\s*[-/.]\s*(\d{4})", s)
    if not m:
        return None
    d, mo, y = map(int, m.groups())
    try:
        return datetime(y, mo, d).date().isoformat()
    except ValueError:
        return None


def compute_age(dob_iso, ref_date=None):
    if not dob_iso:
        return None
    born = date.fromisoformat(dob_iso)
    today = ref_date or date.today()
    return today.year - born.year - ((today.month, today.day) < (born.month, born.day))


def wraps(prev, nxt):
    return (
        prev.rstrip().endswith((",", "–", "-", "—"))
        or re.fullmatch(r"\d{6}", nxt.strip()) is not None
        or nxt[:1].islower()
    )


def detect_type(text, f):
    t = re.sub(r"\s+", " ", text.lower())
    if any(k in t for k in ("aadhaar", "aadhar", "uidai", "unique identification")) or (
        "dob" in f and "income" not in f and "exam_percentage" not in f
    ):
        return "aadhaar_id"
    if "income certificate" in t or "income" in f or "income_overlap" in f:
        return "income_certificate"
    if any(k in t for k in ("bonafide", "bona fide", "to whomsoever it may concern")) or (
        "institution_name" in f and "exam_percentage" not in f
    ):
        return "bonafide_certificate"
    if any(k in t for k in ("marksheet", "mark sheet", "statement of marks", "grade card", "transcript", "sgpa", "cgpa")) or (
        "exam_percentage" in f
    ):
        return "marksheet"
    return "unknown"


# ---------- 4. FIELD EXTRACTION ----------
def extract_fields(text):
    flat = re.sub(r"\s+", " ", text)
    lines = [re.sub(r"[ \t]+", " ", l).strip() for l in text.splitlines() if l.strip()]
    f = {}

    def put(key, value, method, raw=None):
        if value not in (None, "") and key not in f:
            f[key] = {"value": value, "raw": raw or str(value), "method": method}

    # (a) Label-based extraction
    matches = [match_label(l) for l in lines]
    labelled = {i for i, m in enumerate(matches) if m}
    for i, m in enumerate(matches):
        if not m:
            continue
        field, value, damaged = m
        if field is None or field in f:
            continue
        if field == "address":
            if value:
                extra = 0
                while (
                    i + 1 + extra < len(lines)
                    and i + 1 + extra not in labelled
                    and extra < 2
                    and wraps(value, lines[i + 1 + extra])
                ):
                    value = (value + " " + lines[i + 1 + extra]).strip()
                    extra += 1
            else:
                after, k = [], i + 1
                while k < len(lines) and k not in labelled and len(after) < 2:
                    if after and not wraps(after[-1], lines[k]):
                        break
                    after.append(lines[k])
                    k += 1
                before, j = [], i - 1
                while j >= 0 and j not in labelled and len(before) < 2:
                    before.insert(0, lines[j])
                    j -= 1
                if not (j >= 0 and j in labelled and matches[j][1]):
                    before = []
                value = " ".join(before + after).strip()
        elif not value and i + 1 < len(lines) and i + 1 not in labelled:
            value = lines[i + 1]

        if field == "income":
            if damaged:
                put("income_overlap", True, "label", value)
            else:
                put("income", parse_amount(value), "label", value)
        elif field == "exam_percentage":
            put("exam_percentage", parse_percentage(value), "label", value)
        elif field == "address":
            put("address", re.sub(r"^[^A-Za-z0-9]+", "", value).replace("—", "–"), "label")
        elif field == "dob":
            put("dob", parse_date(value), "label", value)
        else:
            put(field, re.sub(r"^[^A-Za-z0-9]+", "", value), "label")

    # (b) Paragraph & Header Fallbacks
    # Name in certificates ("This is to certify that Mr./Ms. <Name>...")
    m = re.search(
        r"certif(?:y|ied) that\s+(?:(?:shri|smt|sri|mr|mrs|ms|miss|kumari|dr)\.?\s+)?"
        r"([A-Z][A-Za-z.' ]{2,40}?)\s*(?:,|\bs/o\b|\bd/o\b|\bw/o\b|\bson\b|"
        r"\bdaughter\b|\bwife\b|\bresident\b|\br/o\b|\baged\b|\bbearing\b|\bis\b)",
        flat, re.I,
    )
    put("name", m and m.group(1).strip(), "pattern")

    # Aadhaar layout fallback (Name line right above DOB / Year of Birth)
    if "name" not in f:
        for idx, line in enumerate(lines):
            if re.search(r"\b(?:dob|date of birth|year of birth|yob)\b", line, re.I) and idx > 0:
                cand = re.sub(r"[^A-Za-z. ]", "", lines[idx - 1]).strip()
                if len(cand.split()) >= 2 and "government" not in cand.lower():
                    put("name", cand, "pattern")
                    break

    # DOB fallback anywhere on Aadhaar
    if "dob" not in f:
        m_dob = re.search(r"(?:dob|birth)\s*[:/-]?\s*(\d{1,2}[-/.]\d{1,2}[-/.]\d{4})", flat, re.I)
        if m_dob:
            put("dob", parse_date(m_dob.group(1)), "pattern", m_dob.group(1))

    # Address fallback
    m = re.search(
        r"(?:resident of|r/o|residing at|residing in)\s+(.+?)"
        r"(?:,?\s+(?:has|have|is|whose|belongs|and)\b|\.\s)",
        flat, re.I,
    )
    put("address", m and m.group(1).strip(), "pattern")

    # Income fallback
    if "income" not in f and "income_overlap" not in f:
        for m in re.finditer(r"income[^\d]{0,80}?(\d[\d,]*(?:\.\d+)?\s*(?:lakhs?|lacs?)?)", flat, re.I):
            amt = parse_amount(m.group(1))
            if amt:
                put("income", amt, "pattern", m.group(1))
                break

    # Percentage / CGPA fallback for marksheets
    if "exam_percentage" not in f:
        for pat in [
            r"(?:percentage|aggregate|overall|total)\s*(?:marks)?\s*[:=-]?\s*(\d{1,3}(?:\.\d{1,2})?)\s*%?",
            r"(\d{2}(?:\.\d{1,2})?)\s*%",
            r"(?:cgpa|sgpa)\s*[:=-]?\s*(\d{1,2}(?:\.\d{1,2})?)",
        ]:
            m_pct = re.search(pat, flat, re.I)
            if m_pct:
                val = parse_percentage(m_pct.group(0))
                if val is not None:
                    put("exam_percentage", val, "pattern", m_pct.group(0))
                    break

    # Institution name fallback (top header lines or "student of <College>")
    if "institution_name" not in f:
        m_inst = re.search(
            r"(?:bonafide student of|enrolled in|studying in)\s+"
            r"([A-Z][A-Za-z0-9&.,'() \-]{4,80}?(?:College|University|Institute|Academy|Polytechnic|School))",
            flat, re.I,
        )
        if m_inst:
            put("institution_name", m_inst.group(1).strip(" ,."), "pattern")
        else:
            for line in lines[:5]:
                if re.search(r"\b(college|university|institute of|polytechnic|academy)\b", line, re.I):
                    put("institution_name", line.strip(" ,."), "pattern")
                    break

    # (c) Metadata anywhere on page
    m = re.search(r"(?:rupees|rs\.?)\s+((?:[A-Za-z\-]+\s+){1,12}?)only", flat, re.I)
    put("income_words", m and m.group(1).strip(), "pattern")
    m = re.search(
        r"(?:reference|ref\.?|certificate|record)\s*(?:no\.?|number|id)?\s*:?\s*"
        r"((?=[A-Z0-9\-/]*\d)[A-Z0-9][A-Z0-9\-/]{3,})",
        flat, re.I,
    )
    put("reference", m and m.group(1), "pattern")
    m = re.search(r"(?:financial year|f\.?y\.?)\s*:?\s*(\d{4}\s*\D\s*\d{2,4})", flat, re.I)
    put("financial_year", m and m.group(1), "pattern")
    return f


def best_pass(path):
    img = preprocess(load_image(path))
    best = None
    for psm in (6, 4, 3):
        text, words = ocr(img, psm)
        f = extract_fields(text)
        score = sum(
            k in f
            for k in (
                "name", "address", "income", "income_overlap",
                "income_words", "dob", "exam_percentage", "institution_name"
            )
        )
        score += (sum(c for _, c in words) / max(len(words), 1)) * 0.1
        if best is None or score > best[0]:
            best = (score, f, words, psm, text)
    return best[1], best[2], best[3], best[4]


# ---------- OPTIONAL: VISION LLM FALLBACK ----------
def llm_fill(f, path, missing):
    import anthropic
    buf = io.BytesIO()
    load_image(path).convert("RGB").save(buf, "PNG")
    data = base64.b64encode(buf.getvalue()).decode()
    prompt = (
        "Read this Indian student/citizen document. Reply with ONLY JSON with keys: "
        "name, address, dob (YYYY-MM-DD), annual_income (integer rupees), "
        "income_in_words, exam_percentage (float 0-100, convert CGPA*9.5 if needed), "
        "institution_name, financial_year, reference. "
        "Use null for anything not on the document. Do NOT extract Aadhaar numbers."
    )
    msg = anthropic.Anthropic().messages.create(
        model=LLM_MODEL,
        max_tokens=800,
        messages=[{
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}},
                {"type": "text", "text": prompt}
            ]
        }]
    )
    raw = re.sub(r"^```(?:json)?|```$", "", msg.content[0].text.strip(), flags=re.M).strip()
    got = json.loads(raw)
    mapping = [
        ("name", "name"), ("address", "address"), ("dob", "dob"),
        ("income", "annual_income"), ("income_words", "income_in_words"),
        ("exam_percentage", "exam_percentage"), ("institution_name", "institution_name"),
        ("financial_year", "financial_year"), ("reference", "reference")
    ]
    for key, src in mapping:
        if key in missing and got.get(src) is not None:
            f[key] = {"value": got[src], "raw": str(got[src]), "method": "llm"}
    if "income" in f:
        f.pop("income_overlap", None)
    return f


# ---------- 5. VALIDATE & SCORE SINGLE DOCUMENT ----------
def build_profile(path, use_llm=True, doc_type_override=None):
    path = Path(path)
    f, words, psm, text = best_pass(path)
    doc_type = doc_type_override or detect_type(text, f)

    need_map = {
        "aadhaar_id": ("name", "dob"),
        "income_certificate": ("name", "income"),
        "marksheet": ("name", "exam_percentage"),
        "bonafide_certificate": ("name", "institution_name"),
    }
    need = need_map.get(doc_type, ("name",))
    missing = [k for k in need if k not in f]
    if use_llm and os.getenv("ANTHROPIC_API_KEY") and missing:
        try:
            f = llm_fill(f, path, missing)
        except Exception as e:
            print("LLM fallback failed:", e)

    flags, notes = [], []

    def conf(key):
        e = f.get(key)
        if not e:
            return 0.0
        return LLM_ONLY_CONF if e["method"] == "llm" else conf_for(e["raw"], words)

    def field(key, src=None):
        e = f.get(src or key)
        return {
            "value": e["value"] if e else None,
            "source_doc": path.name,
            "confidence": round(conf(src or key), 3),
            "method": e["method"] if e else None
        }

    out = {k: field(k) for k in ("name", "address", "financial_year")}

    if doc_type == "aadhaar_id" or "dob" in f:
        out["dob"] = field("dob")
        age_val = compute_age(out["dob"]["value"])
        out["age"] = {
            "value": age_val,
            "source_doc": path.name,
            "confidence": out["dob"]["confidence"] if age_val is not None else 0.0,
            "method": "derived" if age_val is not None else None
        }

    pin = re.search(r"\b[1-9]\d{5}\b", out["address"]["value"] or "")
    if pin:
        out["pincode"] = {
            "value": pin.group(0),
            "source_doc": path.name,
            "confidence": out["address"]["confidence"],
            "method": "derived"
        }

    if doc_type == "income_certificate" or "income" in f:
        inc, c = f.get("income"), conf("income")
        from_words = words_to_number(f["income_words"]["value"]) if "income_words" in f else None
        if inc is None and "income_overlap" in f:
            flags.append("income_unreadable_label_overlap")
        elif inc is None:
            flags.append("income_missing")
        elif from_words is None:
            notes.append("income_words_not_found: single reading, could not cross-check")
            c = min(c, 0.95) * 0.9
        elif from_words == inc["value"]:
            c = 0.5 + 0.5 * max(c, conf("income_words"))
        else:
            flags.append(f"income_mismatch: figure={inc['value']} words={from_words}")
            c *= 0.4
        out["annual_income"] = {
            "value": inc["value"] if inc else None,
            "source_doc": path.name,
            "confidence": round(c, 3),
            "method": inc["method"] if inc else None
        }

    if doc_type == "marksheet" or "exam_percentage" in f:
        out["exam_percentage"] = field("exam_percentage")

    if doc_type == "bonafide_certificate" or "institution_name" in f:
        out["institution_name"] = field("institution_name")

    for k in REQUIRED[doc_type]:
        v = out.get(k)
        if v is None or v["value"] is None:
            if k == "annual_income" and any(x.startswith("income_") for x in flags):
                continue
            flags.append(f"{k}_missing")
        elif v["confidence"] < REVIEW_THRESHOLD:
            flags.append(f"{k}_low_confidence")

    return sign({
        "doc_type": doc_type,
        "doc_reference": f.get("reference", {}).get("value"),
        "fields": out,
        "needs_review": bool(flags),
        "flags": flags,
        "notes": notes,
        "ocr_mode": f"psm{psm}",
        "verified_at": datetime.now(timezone.utc).isoformat(timespec="seconds")
    })


# ---------- 6. SIGNING & MERGING ----------
def sign(profile):
    body = json.dumps(profile, sort_keys=True, ensure_ascii=False).encode()
    return {**profile, "signature": hmac.new(SECRET, body, hashlib.sha256).hexdigest()}


def _norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", (s or "").lower())).strip()


def _sim(a, b):
    return difflib.SequenceMatcher(None, _norm(a), _norm(b)).ratio()


def merge_by_citizen(profiles, required_docs=None, name_threshold=0.80, agree_threshold=0.9):
    required_docs = required_docs or [
        "aadhaar_id", "income_certificate", "marksheet", "bonafide_certificate"
    ]
    groups = []
    for p in profiles:
        nm = p["fields"]["name"]["value"] or ""
        for g in groups:
            if nm and _sim(nm, g[0]["fields"]["name"]["value"]) >= name_threshold:
                g.append(p)
                break
        else:
            groups.append([p])

    merged = []
    all_keys = (
        "name", "address", "dob", "age", "pincode",
        "annual_income", "exam_percentage", "institution_name"
    )
    for docs in groups:
        flags, fields = [], {}
        for key in all_keys:
            seen = [
                (d["fields"][key], d) for d in docs
                if key in d["fields"] and d["fields"][key]["value"] is not None
            ]
            if not seen:
                continue
            best = max(seen, key=lambda s: s[0]["confidence"])[0]
            conf = best["confidence"]
            if len(seen) > 1 and key in ("name", "address", "pincode"):
                sims = [_sim(str(s[0]["value"]), str(best["value"])) for s in seen]
                if min(sims) >= agree_threshold:
                    conf = 0.5 + 0.5 * max(s[0]["confidence"] for s in seen)
                else:
                    flags.append(f"{key}_mismatch_across_documents")
                    conf *= 0.5
            fields[key] = {
                "value": best["value"],
                "confidence": round(conf, 3),
                "source_docs": sorted({s[0]["source_doc"] for s in seen})
            }

        for d in docs:
            flags += [f"{d['fields']['name']['source_doc']}: {x}" for x in d["flags"]]
        for key, v in fields.items():
            if key not in ("pincode", "age") and v["confidence"] < REVIEW_THRESHOLD:
                flags.append(f"{key}_low_confidence")

        have = {d["doc_type"] for d in docs}
        missing_docs = [t for t in required_docs if t not in have]
        merged.append(sign({
            "citizen": fields.get("name", {}).get("value"),
            "fields": fields,
            "documents": [
                {
                    "file": d["fields"]["name"]["source_doc"],
                    "type": d["doc_type"],
                    "reference": d["doc_reference"]
                }
                for d in docs
            ],
            "missing_documents": missing_docs,
            "needs_review": bool(flags),
            "flags": flags,
            "verified_at": datetime.now(timezone.utc).isoformat(timespec="seconds")
        }))
    return merged


# ---------- 7. SCHEME RULE EVALUATION (mock_scheme.json FORMAT) ----------
def evaluate_rule(rule, extracted_values):
    field = rule["field"]
    op = rule["op"]
    target = rule["value"]
    actual = extracted_values.get(field)

    if op == "not_null":
        passed = (actual is not None and str(actual).strip() != "") if target else (actual is None)
    elif actual is None:
        passed = False
    elif op == "between":
        passed = target[0] <= actual <= target[1]
    elif op == "<=":
        passed = actual <= target
    elif op == ">=":
        passed = actual >= target
    elif op == "<":
        passed = actual < target
    elif op == ">":
        passed = actual > target
    elif op == "==":
        passed = actual == target
    else:
        passed = False

    return {
        "id": rule["id"],
        "field": field,
        "op": op,
        "expected": target,
        "actual_value": actual,
        "passed": passed,
        "description": rule["description"],
        "section": rule["section"]
    }


def run_scheme_pipeline(doc_map, scheme_path="mock_scheme.json", out_path="verified_scheme_result.json", use_llm=True):
    """
    doc_map: dict mapping doc_type -> file_path, e.g.
      {
        "aadhaar_id": "aadhaar.pdf",
        "income_certificate": "income.pdf",
        "marksheet": "marksheet.pdf",
        "bonafide_certificate": "bonafide.pdf"
      }
    """
    scheme = json.loads(Path(scheme_path).read_text(encoding="utf-8"))
    profiles = [
        build_profile(path, use_llm=use_llm, doc_type_override=dtype)
        for dtype, path in doc_map.items()
        if Path(path).exists()
    ]
    merged_list = merge_by_citizen(profiles, required_docs=scheme.get("docs_required"))

    evaluations = []
    for citizen_profile in merged_list:
        flat_fields = {k: v["value"] for k, v in citizen_profile["fields"].items()}
        rule_results = [evaluate_rule(r, flat_fields) for r in scheme.get("rules", [])]
        docs_complete = len(citizen_profile["missing_documents"]) == 0
        all_rules_passed = all(r["passed"] for r in rule_results)

        evaluations.append({
            "scheme_id": scheme["scheme_id"],
            "title": scheme["title"],
            "citizen_name": citizen_profile["citizen"],
            "eligible": docs_complete and all_rules_passed and not citizen_profile["needs_review"],
            "docs_required": scheme["docs_required"],
            "missing_documents": citizen_profile["missing_documents"],
            "extracted_fields": flat_fields,
            "detailed_fields": citizen_profile["fields"],
            "rules_evaluation": rule_results,
            "needs_review": citizen_profile["needs_review"],
            "flags": citizen_profile["flags"],
            "signature": citizen_profile["signature"],
            "verified_at": citizen_profile["verified_at"]
        })

    output = evaluations[0] if len(evaluations) == 1 else {"applicants": evaluations}
    Path(out_path).write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved output to {out_path}")
    return output
