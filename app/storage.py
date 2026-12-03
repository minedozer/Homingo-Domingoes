"""Persistent storage. Uses Postgres (Neon) when the DATABASE_URL environment variable is set,
and plain local files otherwise, so the app still runs on your laptop with no database."""
import json, os, threading
from pathlib import Path

DB_URL = os.getenv("DATABASE_URL")
LOCAL = Path("localdata")
_lock = threading.RLock()
_conn = None


def _connect():
    import psycopg
    c = psycopg.connect(DB_URL, autocommit=True, connect_timeout=15)
    c.execute("CREATE TABLE IF NOT EXISTS kv (key text PRIMARY KEY, value jsonb NOT NULL)")
    c.execute("CREATE TABLE IF NOT EXISTS files (path text PRIMARY KEY, data bytea NOT NULL)")
    return c


def _run(fn):
    """Runs fn(connection). Reconnects once if the database dropped an idle connection."""
    global _conn
    with _lock:
        for attempt in (1, 2):
            try:
                if _conn is None or _conn.closed:
                    _conn = _connect()
                return fn(_conn)
            except Exception:
                try:
                    _conn.close()
                except Exception:
                    pass
                _conn = None
                if attempt == 2:
                    raise


def load(key, default=None):
    if not DB_URL:
        p = LOCAL / f"{key}.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default

    def q(c):
        row = c.execute("SELECT value FROM kv WHERE key = %s", (key,)).fetchone()
        return row[0] if row else default
    return _run(q)


def save(key, value):
    if not DB_URL:
        LOCAL.mkdir(exist_ok=True)
        (LOCAL / f"{key}.json").write_text(json.dumps(value, indent=2), encoding="utf-8")
        return
    _run(lambda c: c.execute(
        "INSERT INTO kv (key, value) VALUES (%s, %s::jsonb) "
        "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value", (key, json.dumps(value))))


def put_file(path, data):
    """Keeps a copy of an uploaded file in the database (no-op without a database)."""
    if DB_URL:
        _run(lambda c: c.execute(
            "INSERT INTO files (path, data) VALUES (%s, %s) "
            "ON CONFLICT (path) DO UPDATE SET data = EXCLUDED.data", (path, data)))


def ensure_local(path):
    """Makes sure the file exists on disk, restoring it from the database after a restart.
    Returns True if the file is there."""
    p = Path(path)
    if p.exists():
        return True
    if not DB_URL:
        return False
    row = _run(lambda c: c.execute("SELECT data FROM files WHERE path = %s", (path,)).fetchone())
    if not row:
        return False
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(bytes(row[0]))
    return True
