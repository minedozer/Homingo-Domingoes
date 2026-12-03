"""Part 4: Lightweight HTTP API server for P3 (Citizen Guidance).

Zero external dependencies (uses Python's built-in ThreadingHTTPServer) and
includes CORS headers so P4's frontend can call it directly.

Endpoints:
  GET  /health       -> {"status": "ok", "service": "p3_guidance"}
  GET  /p3/scheme    -> default mock SchemeRules JSON
  POST /p3/prefill   -> pre-filled form, missing fields/docs, rule checks
  POST /p3/status    -> uploaded docs, fields left to verify, doc upload advice
  POST /p3/chat      -> grounded chatbot turn + updated profile state

Run:
  python -m p3_guidance.server
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from p3_guidance.chatbot import build_status_report, chat
from p3_guidance.prefill_tool import analyze_profile
from p3_guidance.schemas import SchemeRules, VerifiedProfile

MOCKS_DIR = Path(__file__).parent / "mocks"


def load_default_scheme() -> dict[str, Any]:
    return json.loads((MOCKS_DIR / "mock_scheme.json").read_text(encoding="utf-8"))


def handle_prefill(payload: dict[str, Any]) -> dict[str, Any]:
    profile = VerifiedProfile.from_dict(payload["profile"])
    scheme = SchemeRules.from_dict(payload.get("scheme") or load_default_scheme())
    return analyze_profile(profile, scheme).to_dict()


def handle_status(payload: dict[str, Any]) -> dict[str, Any]:
    profile = VerifiedProfile.from_dict(payload["profile"])
    scheme = SchemeRules.from_dict(payload.get("scheme") or load_default_scheme())
    return build_status_report(profile, scheme)


def handle_chat(payload: dict[str, Any]) -> dict[str, Any]:
    profile = VerifiedProfile.from_dict(payload["profile"])
    scheme = SchemeRules.from_dict(payload.get("scheme") or load_default_scheme())
    message = str(payload["message"])
    history = list(payload.get("history") or [])
    use_llm = bool(payload.get("use_llm", True))

    response, updated_profile = chat(
        message=message,
        profile=profile,
        scheme=scheme,
        history=history,
        use_llm=use_llm,
    )
    return {
        "chat": response.to_dict(),
        "updated_profile": asdict(updated_profile),
    }


_POST_ROUTES = {
    "/p3/prefill": handle_prefill,
    "/p3/status": handle_status,
    "/p3/chat": handle_chat,
}


class GuidanceRequestHandler(BaseHTTPRequestHandler):
    def _send_json(self, status: int, body: dict[str, Any]) -> None:
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(raw)

    def do_OPTIONS(self) -> None:
        self._send_json(HTTPStatus.NO_CONTENT, {})

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send_json(HTTPStatus.OK, {"status": "ok", "service": "p3_guidance"})
            return
        if self.path == "/p3/scheme":
            self._send_json(HTTPStatus.OK, load_default_scheme())
            return
        if self.path == "/p3/list_models":
            import os, urllib.request, urllib.error
            key = os.environ.get("GEMINI_API_KEY")
            if not key:
                self._send_json(HTTPStatus.OK, {"error": "GEMINI_API_KEY not set"})
                return
            try:
                url = f"https://generativelanguage.googleapis.com/v1beta/models?key={key}&pageSize=50"
                req = urllib.request.Request(url)
                with urllib.request.urlopen(req, timeout=30) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                names = [m["name"] for m in data.get("models", []) if "generateContent" in m.get("supportedGenerationMethods", [])]
                self._send_json(HTTPStatus.OK, {"models": names, "total": len(names)})
            except urllib.error.HTTPError as exc:
                self._send_json(HTTPStatus.OK, {"error": f"HTTP {exc.code}: {exc.read().decode()[:200]}"})
            except Exception as exc:
                self._send_json(HTTPStatus.OK, {"error": str(exc)})
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {self.path}"})

    def do_POST(self) -> None:
        handler = _POST_ROUTES.get(self.path)
        if handler is None:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {self.path}"})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length).decode("utf-8")
            payload = json.loads(raw_body) if raw_body.strip() else {}
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"})
            return

        try:
            result = handler(payload)
        except KeyError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Missing required key: {exc}"})
            return

        self._send_json(HTTPStatus.OK, result)


def handle_debug(payload: dict[str, Any]) -> dict[str, Any]:
    """Test the LLM connection directly and return any error message."""
    import os
    import urllib.error
    gemini_key = os.environ.get("GEMINI_API_KEY")
    openai_key = os.environ.get("OPENAI_API_KEY")

    if not gemini_key and not openai_key:
        return {"llm_available": False, "error": "No API key found in environment (GEMINI_API_KEY or OPENAI_API_KEY)."}

    provider = "gemini" if gemini_key else "openai"
    key = gemini_key or openai_key

    # Minimal test call
    try:
        if provider == "gemini":
            model = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
            payload_data = json.dumps({
                "contents": [{"role": "user", "parts": [{"text": "Reply with the single word: OK"}]}],
                "generationConfig": {"responseMimeType": "text/plain"},
            }).encode("utf-8")
            req = urllib.request.Request(url, data=payload_data, headers={"Content-Type": "application/json"}, method="POST")
        else:
            url = "https://api.openai.com/v1/chat/completions"
            payload_data = json.dumps({"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "Reply with the single word: OK"}]}).encode("utf-8")
            req = urllib.request.Request(url, data=payload_data, headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"}, method="POST")

        with urllib.request.urlopen(req, timeout=15) as resp:
            resp_data = json.loads(resp.read().decode("utf-8"))

        return {"llm_available": True, "provider": provider, "model": os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"), "raw_response_keys": list(resp_data.keys())}

    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        return {"llm_available": False, "provider": provider, "http_status": exc.code, "error": body}
    except Exception as exc:
        return {"llm_available": False, "provider": provider, "error": str(exc)}


_POST_ROUTES["/p3/debug_llm"] = handle_debug


def run_server(host: str = "127.0.0.1", port: int = 8000) -> None:
    server = ThreadingHTTPServer((host, port), GuidanceRequestHandler)
    print(f"P3 Guidance API listening on http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down P3 Guidance API.")
        server.server_close()


if __name__ == "__main__":
    port = int(os.environ.get("P3_PORT", "8000"))
    run_server(port=port)
