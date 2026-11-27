"""v77 loopback-only evaluation annotation UI (copy of review_app; v77 schema, no model overlay)."""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import re
import secrets
import sys
import threading
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from landmark_review_v77 import validate_review


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Conflict(Exception):
    pass


class ReviewStore:
    def __init__(self, packet, output):
        self.packet, self.output = Path(packet).resolve(), Path(output).resolve()
        self.manifest = read(self.packet / "manifest.json")
        self.mutex = threading.RLock()
        self.images = {}
        for row in self.manifest["images"]:
            name = f"{row['source_frame_index']:05d}.png"
            path = self.packet / "frames" / name
            if sha(path) != row["sha256"]:
                raise ValueError("Raw frame hash mismatch")
            self.images[name] = path
        self.output.mkdir(parents=True, exist_ok=True)
        for slot in ("1", "2"):
            directory = self.directory(slot)
            (directory / "revisions").mkdir(parents=True, exist_ok=True)
            if not (directory / "head.json").exists():
                review = read(self.packet / f"reviewer_{slot}.json")
                self._commit(slot, review, None)
            else:
                self.load(slot)

    def directory(self, slot):
        if slot not in ("1", "2"):
            raise ValueError("Invalid reviewer slot")
        return self.output / f"reviewer_{slot}"

    def load(self, slot):
        with self.mutex:
            directory = self.directory(slot)
            head = read(directory / "head.json")
            revision = head["revision"]
            if not re.fullmatch(r"[0-9a-f]{64}", revision):
                raise ValueError("Invalid revision")
            path = directory / "revisions" / f"{revision}.json"
            if sha(path) != revision:
                raise ValueError("Saved revision integrity failure")
            commit = read(path)
            validation = validate_review(commit["review"], self.manifest)
            return {"revision": revision, "review": commit["review"],
                    "saved_at": commit["saved_at"], "validation": validation}

    def _commit(self, slot, review, parent):
        validate_review(review, self.manifest)
        commit = {"parent_revision": parent, "saved_at": datetime.now(timezone.utc).isoformat(),
                  "review": review}
        data = encoded(commit)
        revision = hashlib.sha256(data).hexdigest()
        directory = self.directory(slot)
        path = directory / "revisions" / f"{revision}.json"
        with path.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        temporary = directory / "head.tmp"
        with temporary.open("wb") as stream:
            stream.write(encoded({"revision": revision}))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, directory / "head.json")
        return self.load(slot)

    def save(self, slot, review, expected):
        with self.mutex:
            current = self.load(slot)
            if current["revision"] != expected:
                raise Conflict("Another window has saved a newer revision")
            validate_review(review, self.manifest)
            # Only annotation fields are editable; source, schema and mask metadata stay fixed.
            base = copy.deepcopy(current["review"])
            if not isinstance(review.get("reviewer_id"), (str, type(None))):
                raise ValueError("Invalid reviewer ID")
            base["reviewer_id"] = review["reviewer_id"]
            for old, new in zip(base["frames"], review["frames"]):
                if not isinstance(new.get("notes"), str) or len(new["notes"]) > 4000:
                    raise ValueError("Invalid frame notes")
                for key in ("review_status", "shot_or_replay_transition", "position_name", "notes"):
                    old[key] = new[key]
                for a, b in zip(old["athletes"], new["athletes"]):
                    for key in ("identity_visibility", "body_box", "lr_uncertain", "keypoints"):
                        a[key] = b[key]
            if base != review:
                raise ValueError("Attempted change to immutable review fields")
            if base == current["review"]:
                return current
            return self._commit(slot, base, expected)


class Handler(BaseHTTPRequestHandler):
    def headers_for(self, status, content_type, length):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' blob:; media-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self'; frame-ancestors 'none'")

    def json_response(self, status, value):
        data = encoded(value)
        self.headers_for(status, "application/json; charset=utf-8", len(data))
        self.end_headers()
        self.wfile.write(data)

    def valid_host(self):
        return self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"

    def do_GET(self):
        if not self.valid_host():
            return self.json_response(403, {"error": "Invalid host"})
        parsed = urlparse(self.path)
        try:
            if parsed.path == "/api/session":
                slot = parse_qs(parsed.query).get("reviewer", [""])[0]
                return self.json_response(200, {**self.server.store.load(slot),
                                               "manifest": self.server.store.manifest,
                                               "second_annotator_subset": (self.server.store.packet / "second_annotator_v78.json").exists(),
                                               "csrf": self.server.csrf})
            if parsed.path.startswith("/images/"):
                path = self.server.store.images.get(parsed.path.removeprefix("/images/"))
            elif parsed.path == "/video":
                return self.video()
            else:
                names = {"/": "index.html", "/app.js": "app.js", "/style.css": "style.css",
                         "/lucide.js": "lucide.js"}
                name = names.get(parsed.path)
                path = self.server.assets / name if name else None
            if path is None or not path.is_file():
                return self.json_response(404, {"error": "Not found"})
            data = path.read_bytes()
            self.headers_for(200, mimetypes.guess_type(path.name)[0] or "application/octet-stream", len(data))
            self.end_headers()
            self.wfile.write(data)
        except (ValueError, KeyError, TypeError):
            self.json_response(400, {"error": "Invalid session or stored review"})

    def video(self):
        path = self.server.video_path
        size = path.stat().st_size
        start, end, status = 0, size-1, 200
        if self.headers.get("Range"):
            match = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers["Range"])
            if not match:
                return self.json_response(416, {"error": "Unsupported range"})
            start = int(match[1])
            end = min(int(match[2]) if match[2] else size-1, size-1)
            if not 0 <= start <= end < size:
                return self.json_response(416, {"error": "Invalid range"})
            status = 206
        self.headers_for(status, "video/mp4", end-start+1)
        self.send_header("Accept-Ranges", "bytes")
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        try:
            with path.open("rb") as stream:
                stream.seek(start)
                remaining = end-start+1
                while remaining:
                    block = stream.read(min(65536, remaining))
                    if not block:
                        break
                    self.wfile.write(block)
                    remaining -= len(block)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def do_POST(self):
        origin = f"http://127.0.0.1:{self.server.server_port}"
        if (not self.valid_host() or self.headers.get("Origin") != origin
                or self.headers.get("X-Review-CSRF") != self.server.csrf):
            return self.json_response(403, {"error": "Request origin/token rejected"})
        if self.path != "/api/save":
            return self.json_response(404, {"error": "Not found"})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 1_000_000 or self.headers.get_content_type() != "application/json":
                raise ValueError("Invalid payload size/type")
            data = json.loads(self.rfile.read(length))
            result = self.server.store.save(data["reviewer"], data["review"], data["expected_revision"])
            self.json_response(200, result)
        except Conflict:
            self.json_response(409, {"error": "다른 창의 저장 내용과 충돌했습니다. 현재 작업을 내보낸 뒤 다시 불러오세요."})
        except (ValueError, KeyError, TypeError, AttributeError):
            self.json_response(400, {"error": "입력 검증 실패: 선수 소유권, 좌표, 미검토 항목과 검토자 ID를 확인하세요."})


def make_server(store, assets, video_path, port):
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.store, server.assets, server.video_path = store, Path(assets), Path(video_path)
    server.csrf = secrets.token_urlsafe(32)
    return server


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    lock = args.output / ".server.lock"
    with lock.open("x", encoding="ascii") as stream:
        stream.write(str(os.getpid()))
    server = None
    try:
        store = ReviewStore(args.packet, args.output)
        if sha(args.video) != store.manifest["source_sha256"]:
            raise ValueError("Video source hash mismatch")
        for port in range(args.port, args.port+10):
            try:
                server = make_server(store, Path(__file__).parent, args.video, port)
                break
            except OSError:
                continue
        if server is None:
            raise RuntimeError("No free port in requested range")
        (args.output / "server_state.json").write_bytes(encoded({"pid": os.getpid(), "port": server.server_port,
                                                               "url": f"http://127.0.0.1:{server.server_port}"}))
        print(f"Review server: http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()
    finally:
        if server:
            server.server_close()
        lock.unlink()


if __name__ == "__main__":
    main()
