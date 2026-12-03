import secrets, time, threading, os, re, difflib, json, hashlib, hmac
from datetime import date, datetime
from pathlib import Path
from fastapi import FastAPI, Header, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from docstore import save_document, get_documents, get_all_documents, update_document, ensure_local
import storage
from extractor import extract_fields, TYPE_MAP
from p2_rules import list_schemes, decide, add_scheme, delete_scheme, all_schemes, approve_scheme
from scheme_converter import policy_to_rules
from p3_adapter import load_p3_scheme, p3_status, p3_chat_turn

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---- settings you can tune ----
SIMULATE_DELAY = 0     # seconds; pretends the AI model is slow. Keep 0 for now.
LOW_CONF = 0.80        # any field below this sends the document to officer review

ACCOUNTS_FILE = Path("accounts.json")


def hash_pw(password, salt=None):
    salt = salt or secrets.token_hex(8)
    h = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 100_000).hex()
    return f"{salt}${h}"


def check_pw(password, stored):
    salt = stored.split("$")[0]
    return hmac.compare_digest(hash_pw(password, salt), stored)


CITIZENS = {}      # user id -> {"name": name given at sign-up}
USERS = {"officer1": {"password_hash": hash_pw(os.environ.get("OFFICER_PASSWORD", "officer123")),
                      "role": "officer"}}
SESSIONS = {}
ACCOUNT_DATA = {}  # what gets saved in accounts.json


def load_accounts():
    ACCOUNT_DATA.clear()
    ACCOUNT_DATA.update(storage.load("accounts", {}))
    for uid, a in ACCOUNT_DATA.items():
        USERS[uid] = {"password_hash": a["password_hash"], "role": "citizen"}
        CITIZENS[uid] = {"name": a["name"]}


def save_accounts():
    storage.save("accounts", ACCOUNT_DATA)
    
load_accounts()
class LoginData(BaseModel):
    user_id: str
    password: str


class UploadData(BaseModel):
    doc_type: str
    filename: str
    content: str  # base64


class ReviewAction(BaseModel):
    doc_id: str
    action: str       # approve | reject | more_info
    note: str = ""
def _norm(s):
    return " ".join(re.sub(r"[^a-z ]", " ", str(s).lower()).split())


def names_match(a, b):
    """Loose match: ignores case, punctuation, word order and small OCR slips."""
    a, b = _norm(a), _norm(b)
    if not a or not b or a == b:
        return True
    if sorted(a.split()) == sorted(b.split()):
        return True
    return difflib.SequenceMatcher(None, a, b).ratio() >= 0.85


def doc_unresolved_mismatch(d):
    return d.get("name_mismatch") and d.get("review_status") != "approved"


def usable_docs(uid):
    """Documents allowed to feed the profile: read OK, not rejected, no unresolved name conflict."""
    return [d for d in get_documents(uid)
            if d.get("status") == "done"
            and d.get("review_status") != "rejected"
            and not doc_unresolved_mismatch(d)]


def check_name_consistency(uid):
    """Flags documents whose name doesn't match the name registered at sign-up."""
    ref = CITIZENS.get(uid, {}).get("name", "")
    for d in get_documents(uid):
        if d.get("status") != "done" or d.get("review_status") == "rejected":
            continue
        best = None
        for f in d.get("fields", []):
            if f.get("key") == "name" and f["value"] != "not found":
                if best is None or f["confidence"] > best["confidence"]:
                    best = f
        was = d.get("name_mismatch", False)
        if best and not names_match(ref, best["value"]):
            changes = {"name_mismatch": True,
                       "mismatch_note": f'Name "{best["value"]}" on this document does not match '
                                        f'the registered name "{ref}"'}
            if not was or d.get("review_status") == "none":
                changes["review_status"] = "pending"
            update_document(d["id"], **changes)
        elif was:
            changes = {"name_mismatch": False, "mismatch_note": ""}
            if d.get("review_status") == "pending":
                changes["review_status"] = "pending" if d.get("needs_review") else "none"
            update_document(d["id"], **changes)

def safe_check(uid):
    try:
        check_name_consistency(uid)
    except Exception as e:
        print("Name check failed:", e)
def display_name(uid):
    return CITIZENS.get(uid, {}).get("name") or f"Citizen {uid}"

def current_user(authorization):
    token = (authorization or "").replace("Bearer ", "")
    user_id = SESSIONS.get(token)
    if not user_id:
        raise HTTPException(status_code=401, detail="Please sign in")
    return user_id


def require_officer(authorization):
    uid = current_user(authorization)
    if USERS[uid]["role"] != "officer":
        raise HTTPException(status_code=403, detail="Officers only")
    return uid

def age_from_dob(dob):
    """Whole years from a date of birth like 2005-04-12, 12/04/2005 or 12-04-2005. None if unreadable."""
    s = str(dob).strip()
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y"):
        try:
            born = datetime.strptime(s, fmt).date()
        except ValueError:
            continue
        today = date.today()
        age = today.year - born.year - ((today.month, today.day) < (born.month, born.day))
        return age if 0 <= age < 120 else None
    return None


def profile_for(uid):
    prof = {"name": display_name(uid), "confidence": {}, "documents": []}
    for d in usable_docs(uid):
        if TYPE_MAP.get(d["doc_type"]):
            prof["documents"].append(TYPE_MAP[d["doc_type"]])
        for f in d.get("fields", []):
            k = f.get("key")
            if not k or f["value"] == "not found":
                continue
            if f["confidence"] >= prof["confidence"].get(k, 0):
                prof[k] = f["value"]
                prof["confidence"][k] = f["confidence"]
    if "age" not in prof and "dob" in prof:      # rules often ask for age, documents give a date of birth
        age = age_from_dob(prof["dob"])
        if age is not None:
            prof["age"] = age
            prof["confidence"]["age"] = prof["confidence"].get("dob", 0)
    for d in get_documents(uid):
        if (d.get("status") == "done" and d.get("review_status") != "rejected"
                and doc_unresolved_mismatch(d)):
            prof["name_conflict"] = d.get("mismatch_note", "Name differs between documents")
            break
    return prof
def safe_decide(profile, scheme_id):
    """Calls P2's decide(). If it crashes, the page still works."""
    try:
        return decide(profile, scheme_id)
    except Exception as e:
        print("Rule check failed:", e)
        return {"status": "needs_info",
                "reasons": ["Rule check unavailable, an officer will review this"],
                "missing_docs": []}


def all_results(profile):
    """One result per scheme. A name conflict blocks approval until an officer resolves it."""
    out = []
    for s in list_schemes():
        d = dict(safe_decide(profile, s["id"]))
        d["reasons"] = list(d["reasons"])
        if profile.get("name_conflict"):
            d["reasons"].insert(0, "Name mismatch between documents: "
                                + profile["name_conflict"] + ". An officer must review this first.")
            if d["status"] == "approved":
                d["status"] = "needs_info"
        out.append({"scheme": s, "decision": d})
    return out
def process_document(record, citizen):
    """Runs in the background after upload. Safe to be slow or to fail."""
    decided = record.get("review_status") in ("approved", "rejected", "more_info")
    try:
        ensure_local(record["path"])
        if SIMULATE_DELAY:
            time.sleep(SIMULATE_DELAY)
        fields = extract_fields(record, citizen)       # <- P1's function
        low = [f for f in fields if f["confidence"] < LOW_CONF]
        needs_review = len(fields) == 0 or len(low) > 0
        changes = dict(status="done", fields=fields, needs_review=needs_review)
        if not decided:
            changes["review_status"] = "pending" if needs_review else "none"
        update_document(record["id"], **changes)
        safe_check(record["citizen_id"])
    except Exception as e:
        print("Extraction failed:", e)
        changes = dict(status="failed", fields=[], needs_review=True)
        if not decided:
            changes["review_status"] = "pending"
        update_document(record["id"], **changes)


@app.get("/")
def home():
    return FileResponse("index.html")


@app.post("/login")
def login(data: LoginData):
    uid = data.user_id.strip().lower()
    user = USERS.get(uid)
    if not user or not check_pw(data.password, user["password_hash"]):
        raise HTTPException(status_code=401, detail="Wrong ID or password")
    token = secrets.token_hex(16)
    SESSIONS[token] = uid
    name = display_name(uid) if uid in CITIZENS else "Officer"
    return {"token": token, "role": user["role"], "name": name}

@app.get("/schemes")
def schemes(authorization: str = Header(None)):
    current_user(authorization)
    return list_schemes()


@app.get("/my-decisions")
def my_decisions(authorization: str = Header(None)):
    uid = current_user(authorization)
    if uid not in CITIZENS:
        raise HTTPException(status_code=403, detail="Citizens only")
    return all_results(profile_for(uid))


@app.get("/officer/applications")
def applications(authorization: str = Header(None)):
    require_officer(authorization)
    return [{"id": k, "name": display_name(k), "results": all_results(profile_for(k))}
            for k, v in CITIZENS.items()]


@app.get("/officer/reviews")
def reviews(authorization: str = Header(None)):
    require_officer(authorization)
    out = []
    for d in get_all_documents():
        if d["citizen_id"] not in CITIZENS:
            continue
        if d.get("review_status", "none") == "none":
            continue
        out.append({
            "id": d["id"],
            "citizen_name": display_name(d["citizen_id"]),
            "doc_type": d["doc_type"],
            "filename": d["filename"],
            "status": d["status"],
            "fields": d["fields"],
            "review_status": d["review_status"],
            "review_note": d["review_note"],
            "reviewed_by": d["reviewed_by"],
            "flag_note": d.get("mismatch_note", ""),
        })
    return out


@app.post("/officer/reviews")
def review_action(data: ReviewAction, authorization: str = Header(None)):
    uid = require_officer(authorization)
    mapping = {"approve": "approved", "reject": "rejected", "more_info": "more_info"}
    if data.action not in mapping:
        raise HTTPException(status_code=400, detail="Unknown action")
    update_document(data.doc_id, review_status=mapping[data.action],
                    review_note=data.note.strip(), reviewed_by=uid)
    return {"ok": True}


@app.post("/documents")
def upload_document(data: UploadData, background: BackgroundTasks,
                    authorization: str = Header(None)):
    uid = current_user(authorization)
    if uid not in CITIZENS:
        raise HTTPException(status_code=403, detail="Citizens only")
    if not data.filename.lower().endswith((".pdf", ".png", ".jpg", ".jpeg")):
        raise HTTPException(status_code=400, detail="Only PDF, PNG or JPG files")
    if len(data.content) > 7_000_000:
        raise HTTPException(status_code=413, detail="File too large (max about 5 MB)")

    record = save_document(uid, data.doc_type, data.filename, data.content)
    background.add_task(process_document, record, CITIZENS[uid])   # returns immediately
    return record


@app.get("/documents")
def my_documents(authorization: str = Header(None)):
    uid = current_user(authorization)
    return get_documents(uid)


@app.get("/extracted")
def extracted(authorization: str = Header(None)):
    uid = current_user(authorization)
    if uid not in CITIZENS:
        raise HTTPException(status_code=403, detail="Citizens only")
    return [{
        "id": d["id"],
        "doc_type": d["doc_type"],
        "filename": d["filename"],
        "status": d.get("status", "processing"),
        "review_status": d.get("review_status", "none"),
        "review_note": d.get("review_note", ""),
        "flag_note": d.get("mismatch_note", ""),
        "fields": d.get("fields", []),
    } for d in get_documents(uid)]


@app.on_event("startup")
def recover_documents():
    """On every start, re-read documents that are stuck, failed, empty or from an older version."""
    for d in get_all_documents():
        if d.get("citizen_id") not in CITIZENS or not ensure_local(d["path"]):
            continue
        fields = d.get("fields", [])
        stale = (d["status"] != "done" or not fields
                 or any("key" not in f for f in fields))
        attempts = d.get("attempts", 0)
        if stale and attempts < 3:           # 3 tries at most, so a bad file can't loop forever
            update_document(d["id"], status="processing", attempts=attempts + 1)
            d["status"] = "processing"
            threading.Thread(target=process_document,
                             args=(d, CITIZENS[d["citizen_id"]]),
                             daemon=True).start()
        elif d["status"] == "processing":    # out of retries: stop it blocking the page
            update_document(d["id"], status="failed", needs_review=True,
                            review_status=d["review_status"] if d["review_status"] != "none" else "pending")
    for uid in CITIZENS:
        safe_check(uid)
@app.get("/my-profile")
def my_profile(authorization: str = Header(None)):
    uid = current_user(authorization)
    if uid not in CITIZENS:
        raise HTTPException(status_code=403, detail="Citizens only")
    ok_ids = {d["id"] for d in usable_docs(uid)}
    best, docs = {}, []
    for d in get_documents(uid):
        if d.get("status") != "done":
            continue
        docs.append({"doc_type": d["doc_type"], "filename": d["filename"],
                     "review_status": d.get("review_status", "none"),
                     "flag_note": d.get("mismatch_note", "")})
        if d["id"] not in ok_ids:
            continue
        for f in d.get("fields", []):
            k = f.get("key")
            if not k or f["value"] == "not found":
                continue
            if k not in best or f["confidence"] > best[k]["confidence"]:
                best[k] = {"key": k, "label": f["field"], "value": f["value"],
                           "confidence": f["confidence"],
                           "source_doc": f.get("source_doc", d["filename"]),
                           "doc_type": d["doc_type"]}
    return {"name": display_name(uid), "fields": list(best.values()), "documents": docs}
class SignupData(BaseModel):
    user_id: str
    name: str
    password: str


@app.post("/signup")
def signup(data: SignupData):
    uid = data.user_id.strip().lower()
    name = " ".join(data.name.split())
    if not re.fullmatch(r"[a-z0-9_]{3,20}", uid):
        raise HTTPException(status_code=400, detail="User ID must be 3 to 20 letters, numbers or underscores")
    if len(name) < 3 or len(name) > 60 or not re.search(r"[^\W\d_]", name):
        raise HTTPException(status_code=400, detail="Enter your full name as it appears on your documents")
    if len(data.password) < 6:
        raise HTTPException(status_code=400, detail="Password must be at least 6 characters")
    if uid in USERS or any(d.get("citizen_id") == uid for d in get_all_documents()):
        raise HTTPException(status_code=409, detail="That user ID is taken")

    ph = hash_pw(data.password)
    ACCOUNT_DATA[uid] = {"name": name, "password_hash": ph}
    save_accounts()
    USERS[uid] = {"password_hash": ph, "role": "citizen"}
    CITIZENS[uid] = {"name": name}

    token = secrets.token_hex(16)
    SESSIONS[token] = uid
    return {"token": token, "role": "citizen", "name": name}
class SchemeUpload(BaseModel):
    name: str
    policy_text: str


@app.post("/officer/schemes")
def create_scheme(data: SchemeUpload, authorization: str = Header(None)):
    require_officer(authorization)
    try:
        converted = policy_to_rules(data.policy_text, data.name.strip())
        return add_scheme(data.name.strip(), converted["description"], converted["rules"], status="pending_review")
    except Exception as e:
        print("Scheme conversion failed:", e)
        raise HTTPException(status_code=422, detail="Could not turn this policy into rules: " + str(e)[:250])
@app.get("/officer/schemes")
def officer_schemes(authorization: str = Header(None)):
    require_officer(authorization)
    return all_schemes()


@app.post("/officer/schemes/{scheme_id}/approve")
def approve_scheme_route(
    scheme_id: str,
    authorization: str = Header(None)
):
    require_officer(authorization)

    if not approve_scheme(scheme_id):
        raise HTTPException(status_code=404, detail="Scheme not found")

    return {"ok": True, "message": "Scheme approved"}

@app.delete("/officer/schemes/{scheme_id}")
def remove_scheme(scheme_id: str, authorization: str = Header(None)):
    require_officer(authorization)
    try:
        delete_scheme(scheme_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Scheme not found")
    return {"ok": True}


# ---------------- Assistant (P3 citizen guidance chatbot) ----------------

class AssistantStatusData(BaseModel):
    scheme_id: str
    chat_fields: dict = {}


class AssistantChatData(BaseModel):
    scheme_id: str
    message: str
    history: list[dict] = []
    chat_fields: dict = {}


def _assistant_scheme(authorization, scheme_id):
    uid = current_user(authorization)
    if uid not in CITIZENS:
        raise HTTPException(status_code=403, detail="Citizens only")
    scheme = load_p3_scheme(scheme_id)
    if scheme is None:
        raise HTTPException(status_code=404, detail="Scheme not found")
    return uid, scheme


@app.post("/assistant/status")
def assistant_status_route(data: AssistantStatusData, authorization: str = Header(None)):
    uid, scheme = _assistant_scheme(authorization, data.scheme_id)
    return p3_status(uid, usable_docs(uid), scheme, data.chat_fields)


@app.post("/assistant/chat")
def assistant_chat_route(data: AssistantChatData, authorization: str = Header(None)):
    uid, scheme = _assistant_scheme(authorization, data.scheme_id)
    message = data.message.strip()[:1000]
    if not message:
        raise HTTPException(status_code=400, detail="Type a question first")
    try:
        return p3_chat_turn(uid, usable_docs(uid), scheme, message, data.history, data.chat_fields)
    except Exception as e:
        print("Assistant failed:", e)
        raise HTTPException(status_code=502, detail="The assistant is unavailable right now")
