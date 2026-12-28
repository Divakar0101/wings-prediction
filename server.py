#!/usr/bin/env python3
"""Local HTTP server with continuous background polling for WinGo 1M Adaptive Analyzer."""

import base64
import hmac
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DIR = os.path.dirname(os.path.abspath(__file__))
if DIR not in sys.path:
    sys.path.insert(0, DIR)

import analyze  # noqa: E402

HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "8080"))
APP_USER = os.environ.get("APP_USER", "")
APP_PASS = os.environ.get("APP_PASS", "")
INDEX_PATH = os.path.join(DIR, "index.html")
POLL_INTERVAL_SEC = 8

_CACHE_LOCK = threading.Lock()
_FETCH_LOCK = threading.Lock()
_AUTO_ENABLED = True
_POLLING_NOW = False
_LATEST_SNAPSHOT = None
_LAST_ERROR = None


def refresh_once():
    """Fetch live data, score settled predictions, update weights, and cache result."""
    global _POLLING_NOW, _LATEST_SNAPSHOT, _LAST_ERROR
    with _FETCH_LOCK:
        with _CACHE_LOCK:
            _POLLING_NOW = True
        try:
            data = analyze.run_analysis(save_pending=True)
            with _CACHE_LOCK:
                _LATEST_SNAPSHOT = data
                _LAST_ERROR = None
            print(
                f"[auto] updated open={data['open_issue']} "
                f"call={data['prediction']['bs']}/{data['prediction']['col']} {data['prediction']['nums']} "
                f"settled={data['stats']['total']}",
                flush=True,
            )
            return data
        except Exception as exc:
            with _CACHE_LOCK:
                _LAST_ERROR = str(exc)
            print(f"[auto] transient fetch error: {exc}", flush=True)
            raise
        finally:
            with _CACHE_LOCK:
                _POLLING_NOW = False


def background_poller():
    """Continuously poll upstream feeds on startup and after every round."""
    while True:
        with _CACHE_LOCK:
            enabled = _AUTO_ENABLED
        if enabled:
            try:
                refresh_once()
            except Exception:
                pass
        # Smart sleep: wake up quickly right after a round closes, else POLL_INTERVAL_SEC
        sleep_s = POLL_INTERVAL_SEC
        with _CACHE_LOCK:
            snap = _LATEST_SNAPSHOT
        if snap and snap.get("open_end_ms"):
            ms_left = snap["open_end_ms"] - int(time.time() * 1000)
            if 0 < ms_left < (POLL_INTERVAL_SEC * 1000):
                sleep_s = max(2.0, ms_left / 1000.0 + 2.0)
        time.sleep(sleep_s)


def build_status_payload():
    with _CACHE_LOCK:
        snap = _LATEST_SNAPSHOT
        err = _LAST_ERROR
        auto_on = _AUTO_ENABLED
        polling = _POLLING_NOW
    return {
        "auto_enabled": auto_on,
        "polling": polling,
        "poll_interval_sec": POLL_INTERVAL_SEC,
        "last_error": err,
        "data": snap,
        "cached_state": analyze.get_cached_state() if snap is None else None,
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        # Suppress noisy /api/latest polling logs
        if args and "/api/latest" in str(args[0]):
            return
        print(f"[{self.log_date_time_string()}] {format % args}", flush=True)

    def _send_json(self, code, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_csv(self, path, download_name):
        with open(path, "rb") as f:
            body = f.read()
        self.send_response(200)
        self.send_header("Content-Type", "text/csv; charset=utf-8")
        self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, path):
        with open(path, "rb") as f:
            body = f.read()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _check_auth(self):
        if not (APP_USER and APP_PASS):
            return True
        auth = self.headers.get("Authorization", "")
        if not auth.startswith("Basic "):
            self._send_unauthorized()
            return False
        try:
            decoded = base64.b64decode(auth[6:].strip()).decode("utf-8")
            user, _, pw = decoded.partition(":")
        except Exception:
            self._send_unauthorized()
            return False
        if hmac.compare_digest(user, APP_USER) and hmac.compare_digest(pw, APP_PASS):
            return True
        self._send_unauthorized()
        return False

    def _send_unauthorized(self):
        self.send_response(401)
        self.send_header("WWW-Authenticate", 'Basic realm="WinGo Analyzer"')
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        route = self.path.split("?", 1)[0]
        if route == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        if not self._check_auth():
            return
        if route in ("/", "/index.html"):
            self._send_html(INDEX_PATH)
            return
        if route == "/api/latest":
            self._send_json(200, build_status_payload())
            return
        if route == "/api/state":
            try:
                self._send_json(200, analyze.get_cached_state())
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
            return
        if route == "/api/history":
            try:
                self._send_json(200, analyze.get_full_history())
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
            return
        if route == "/api/history.csv":
            try:
                analyze.sync_csv_exports(force=True)
                self._send_csv(analyze.LOG_PATH, "history.csv")
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
            return
        if route == "/api/draws.csv":
            try:
                analyze.sync_csv_exports(force=True)
                self._send_csv(analyze.DRAWS_CSV_PATH, "draws.csv")
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
            return
        if route == "/api/predict":
            try:
                data = refresh_once()
                self._send_json(200, data)
            except Exception as exc:
                with _CACHE_LOCK:
                    snap = _LATEST_SNAPSHOT
                if snap:
                    self._send_json(200, {**snap, "warning": str(exc)})
                else:
                    self._send_json(502, {"error": str(exc)})
            return
        self._send_json(404, {"error": "Not found"})

    def do_POST(self):
        global _AUTO_ENABLED, _LATEST_SNAPSHOT
        if not self._check_auth():
            return
        route = self.path.split("?", 1)[0]
        if route == "/api/predict":
            try:
                data = refresh_once()
                self._send_json(200, data)
            except Exception as exc:
                with _CACHE_LOCK:
                    snap = _LATEST_SNAPSHOT
                if snap:
                    self._send_json(200, {**snap, "warning": str(exc)})
                else:
                    self._send_json(502, {"error": str(exc)})
            return
        if route == "/api/toggle":
            with _CACHE_LOCK:
                _AUTO_ENABLED = not _AUTO_ENABLED
                enabled = _AUTO_ENABLED
            print(f"[auto] polling {'RESUMED' if enabled else 'PAUSED'}", flush=True)
            self._send_json(200, build_status_payload())
            return
        if route == "/api/reset":
            try:
                analyze.reset_state()
                with _CACHE_LOCK:
                    _LATEST_SNAPSHOT = None
                self._send_json(200, build_status_payload())
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
            return
        self._send_json(404, {"error": "Not found"})


def main():
    t = threading.Thread(target=background_poller, daemon=True)
    t.start()
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(
        f"WinGo Adaptive Analyzer running at http://{HOST}:{PORT}/ "
        f"(auto-polling every {POLL_INTERVAL_SEC}s)",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
        server.server_close()


if __name__ == "__main__":
    main()
