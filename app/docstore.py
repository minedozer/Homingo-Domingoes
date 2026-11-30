import json, time, base64, re, threading, uuid
from pathlib import Path

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)
INDEX = UPLOAD_DIR / "index.json"
LOCK = threading.Lock()

DEFAULTS = {
    "status": "processing",
    "fields": [],
    "needs_review": False,
    "review_status": "none",
    "review_note": "",
    "reviewed_by": "",
    "attempts": 0,
}


def _save(records):
    INDEX.write_text(json.dumps(records, indent=2), encoding="utf-8")


def _load():
    """Reads the index and repairs old or damaged records instead of crashing."""
    if not INDEX.exists():
        return []
    try:
        records = json.loads(INDEX.read_text(encoding="utf-8"))
    except Exception:
        # unreadable index: keep a backup and start fresh
        INDEX.rename(UPLOAD_DIR / f"index_broken_{int(time.time())}.json")
        return []

    changed = False
    for r in records:
        if not r.get("id"):
            r["id"] = uuid.uuid4().hex[:8]
            changed = True
        for k, v in DEFAULTS.items():
            if k not in r:
                r[k] = list(v) if isinstance(v, list) else v
                changed = True
    if changed:
        _save(records)
    return records


def save_document(citizen_id, doc_type, filename, data_base64):
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", filename)
    folder = UPLOAD_DIR / citizen_id
    folder.mkdir(exist_ok=True)
    path = folder / f"{int(time.time())}_{safe}"
    path.write_bytes(base64.b64decode(data_base64))

    record = {
        "id": uuid.uuid4().hex[:8],
        "citizen_id": citizen_id,
        "doc_type": doc_type,
        "filename": filename,
        "path": str(path),
        "uploaded_at": int(time.time()),
        **{k: (list(v) if isinstance(v, list) else v) for k, v in DEFAULTS.items()},
    }
    with LOCK:
        records = _load()
        records.append(record)
        _save(records)
    return record


def get_documents(citizen_id):
    with LOCK:
        return [r for r in _load() if r["citizen_id"] == citizen_id]


def get_all_documents():
    with LOCK:
        return _load()


def update_document(doc_id, **changes):
    with LOCK:
        records = _load()
        for r in records:
            if r["id"] == doc_id:
                r.update(changes)
        _save(records)
