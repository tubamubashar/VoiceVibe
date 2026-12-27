"""Zero-extra-dependency VoiceVibe Studio web server.

Serves the exact VoiceVibe Awwwards 3D WebGL frontend (static/index.html) backed by
the real PyTorch model in artifacts/. Requires NO extra pip packages beyond requirements.txt.

Run:
    python server.py
    (or from nested folder: ..\.venv\Scripts\python.exe server.py)
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import sys
import tempfile
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.extract_features import discover_balanced_samples
from src.inference import VoiceVibeBundle

MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB safety limit
STATIC_DIR = ROOT_DIR / "static"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"

BUNDLE = VoiceVibeBundle(ARTIFACTS_DIR)


def get_sample_catalog() -> tuple[list[dict], dict[str, dict]]:
    items = discover_balanced_samples(
        per_emotion=2,
        include_custom=True,
        folders=(ROOT_DIR / "samples", ROOT_DIR / "data" / "raw"),
    )
    public_list = [
        {
            "id": item["id"],
            "name": item["name"],
            "emotion": item["emotion"],
            "actor": item["actor"],
            "source": item["source"],
            "label": item["label"],
        }
        for item in items
    ]
    lookup = {item["id"]: item for item in items}
    return public_list, lookup


class VoiceVibeHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        # Keep console output crisp and readable
        sys.stderr.write(f"[VoiceVibe] {self.address_string()} - {format % args}\n")

    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path, content_type: str | None = None) -> None:
        if not path.exists() or not path.is_file():
            self._send_json({"error": f"File not found: {path.name}"}, status=404)
            return
        data = path.read_bytes()
        ctype = content_type or mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        route = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if route in ("/", "/index.html"):
            self._send_file(STATIC_DIR / "index.html", "text/html; charset=utf-8")
            return

        if route == "/api/meta":
            BUNDLE.reload_if_changed()
            self._send_json(BUNDLE.get_metadata())
            return

        if route == "/api/samples":
            samples, _ = get_sample_catalog()
            emotions_present = sorted({s["emotion"] for s in samples if s["emotion"] != "custom"})
            self._send_json({"samples": samples, "emotions": emotions_present})
            return

        if route == "/api/sample-audio":
            sample_id = (qs.get("id") or [""])[0]
            _, lookup = get_sample_catalog()
            item = lookup.get(sample_id)
            if not item:
                self._send_json({"error": "Sample clip not found."}, status=404)
                return
            self._send_file(Path(item["path"]))
            return

        if route == "/artifacts/confusion_matrix.png":
            self._send_file(ARTIFACTS_DIR / "confusion_matrix.png", "image/png")
            return

        self._send_json({"error": "Endpoint not found"}, status=404)

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        route = parsed.path

        if route == "/api/predict-sample":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(min(length, 65536))
                payload = json.loads(raw.decode("utf-8") or "{}")
                sample_id = str(payload.get("id", ""))
                _, lookup = get_sample_catalog()
                item = lookup.get(sample_id)
                if not item:
                    self._send_json({"error": "Sample clip not found."}, status=404)
                    return

                if not BUNDLE.is_ready:
                    BUNDLE.reload_if_changed()
                result = BUNDLE.predict_file(item["path"])
                result["source"] = "sample"
                result["filename"] = item["name"]
                result["true_emotion"] = item["emotion"] if item["emotion"] != "custom" else None
                self._send_json(result)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)
            return

        if route == "/api/predict":
            temp_path: Path | None = None
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0:
                    self._send_json({"error": "Empty audio payload received."}, status=400)
                    return
                if length > MAX_UPLOAD_BYTES:
                    self._send_json({"error": "Audio file exceeds 25 MB limit."}, status=413)
                    return

                raw_bytes = self.rfile.read(length)
                raw_name = urllib.parse.unquote(self.headers.get("X-Filename", "upload.wav"))
                source = self.headers.get("X-Source", "upload")
                suffix = Path(raw_name).suffix.lower()
                if suffix not in {".wav", ".mp3", ".ogg", ".webm", ".flac", ".m4a"}:
                    suffix = ".wav"

                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(raw_bytes)
                    temp_path = Path(tmp.name)

                if not BUNDLE.is_ready:
                    BUNDLE.reload_if_changed()
                result = BUNDLE.predict_file(temp_path)
                result["source"] = source
                result["filename"] = Path(raw_name).name
                self._send_json(result)
            except Exception as exc:
                self._send_json(
                    {
                        "error": (
                            f"Could not analyze audio: {exc}. "
                            "Make sure artifacts/ exist and the clip is valid speech (.wav/.mp3)."
                        )
                    },
                    status=400,
                )
            finally:
                if temp_path is not None and temp_path.exists():
                    try:
                        os.remove(temp_path)
                    except OSError:
                        pass
            return

        self._send_json({"error": "Endpoint not found"}, status=404)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VoiceVibe Studio Web Server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"
    status_str = "READY (model loaded)" if BUNDLE.is_ready else f"NOT READY (missing: {BUNDLE.missing})"
    print(f"VoiceVibe Studio running at {url}")
    print(f"Model status: {status_str}")
    print("Press Ctrl+C to stop.")

    server = ThreadingHTTPServer((args.host, args.port), VoiceVibeHandler)
    if not args.no_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping VoiceVibe Studio...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
