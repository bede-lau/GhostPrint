"""Single-user, read-only Ghostprint server. No external endpoints or credentials."""
import argparse
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit, unquote

import polars as pl

from .review import Catalog, Session
from .scoring import load_model, write_csv

WEB = Path(__file__).resolve().parent / "web"
if not WEB.is_dir():
    WEB = WEB.parent.parent / "web"
ASSETS = {"index.html": "text/html", "styles.css": "text/css",
          "assistant.css": "text/css", "case.css": "text/css",
          "favicon.svg": "image/svg+xml", "favicon-32.png": "image/png",
          "apple-touch-icon.png": "image/png", "ghostprint-share.png": "image/png",
          **{name + ".js": "text/javascript" for name in ("model", "charts", "app", "transport", "case", "assistant")}}


class ReviewApp:
    def __init__(self, root, model=None):
        self.catalog = Catalog(root, model or load_model())
        self.active = None
        self.lock = Lock()

    def get(self, path):
        if path == "/api/sessions":
            return self.catalog.listing()
        parts = path.strip("/").split("/")
        if len(parts) < 3 or parts[:2] != ["api", "sessions"] or parts[2] not in self.catalog.rows:
            raise KeyError("Session not found.")
        key, subpath = parts[2], parts[3:]
        with self.lock:
            if self.active is None or self.active.meta["file_id"] != key:
                self.active = None
                self.active = Session(self.catalog, key)
            day = self.active
            match subpath:
                case []:
                    return day.overview
                case ["orders", oid]:
                    return day.lookup(oid)
                case ["reveal"] if day.validation:
                    return day.validation[1]
                case ["predictions.csv"]:
                    buffer = io.StringIO()
                    write_csv(day.ranked, buffer)
                    return buffer.getvalue().encode()
                case _:
                    raise KeyError("This resource is unavailable for the selected session.")


def handler(app):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, value, mime="application/json"):
            if not isinstance(value, bytes):
                value = json.dumps(value, allow_nan=False, separators=(",", ":")).encode()
            self.send_response(status)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(value)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy",
                             "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                             "frame-ancestors 'none'; base-uri 'none'")
            if mime == "text/csv":
                self.send_header("Content-Disposition", 'attachment; filename="predictions.csv"')
            self.end_headers()
            self.wfile.write(value)

        def do_GET(self):
            if self.headers.get("Host", "").partition(":")[0] not in {"127.0.0.1", "localhost"}:
                return self.reply(403, {"error": "Local access only."})
            path = unquote(urlsplit(self.path).path)
            try:
                if path == "/favicon.ico":
                    return self.reply(204, b"")
                asset = path[1:] or "index.html"
                if asset in ASSETS:
                    return self.reply(200, (WEB / asset).read_bytes(), ASSETS[asset])
                result = app.get(path)
                return self.reply(200, result, "text/csv" if isinstance(result, bytes) else "application/json")
            except KeyError as exc:
                self.reply(404, {"error": exc.args[0]})
            except (BrokenPipeError, ConnectionResetError):
                return
            except (OSError, ValueError, pl.exceptions.PolarsError) as exc:
                self.log_error("Session read failed: %s", exc)
                self.reply(422, {"error": "Cannot read this session. Check the local files and retry."})
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/train"))
    parser.add_argument("--port", type=int, default=8794)
    args = parser.parse_args()
    app = ReviewApp(args.input)
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler(app)) as server:
        print(f"Ghostprint · http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
