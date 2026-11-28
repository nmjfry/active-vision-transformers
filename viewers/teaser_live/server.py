"""The web server of the live-session viewer: static files only.

It serves viewer.html (at /), layout.js, the sessions made by extract.py (/sessions/...) and the local copy of three.js (/vendor/...),
and nothing else in this folder (not the recordings in download/, not work/, not a Python environment).

One thing is computed: /api/mask?session=NAME&frame=I&x=X&y=Y gives the mask decoded from frame I's features for a point
(x, y px of the frame): P x P bytes, probability x 255. It needs torch in the Python that runs the server (run.sh: PY=...),
decoders/ and the session's files in work/ (decode_fit.py, dump_features.py); without them it answers 501 or 404 and the
rest of the viewer works as before.

One thing is written: a POST to /api/defaults with the page's settings (its "Save as default" button) replaces defaults.json,
which the page reads at its start as its default settings (/defaults.json). The one before is kept as defaults.json.bak_prev.

Run: python3 server.py [--bind 127.0.0.1] [--port 8804]      (run.sh)
"""
import argparse
import json
import mimetypes
import posixpath
import re
import sys
import threading
import urllib.parse
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOTS = ("sessions", "vendor")
TYPES = {".js": "text/javascript", ".json": "application/json", ".bin": "application/octet-stream", ".jpg": "image/jpeg",
         ".html": "text/html; charset=utf-8"}


DECODE = {"lock": threading.Lock(), "torch": None, "error": None, "sessions": {}}


def decode_mask(session, frame, x, y):
    """The mask decoded from a frame's features for the point (x, y): bytes (P x P, probability x 255); None if the session
    has no map or features on this machine. The features are mapped linearly to DINOv3 ViT-B/16's space (decode_fit.py) and
    read by the first teaser viewer's mask decoder (decoders/head_mask.pt), on the CPU."""
    with DECODE["lock"]:
        if DECODE["error"]:
            raise RuntimeError(DECODE["error"])
        if DECODE["torch"] is None:
            try:
                import numpy as np
                import torch
                sys.path.insert(0, str(HERE / "decoders"))
                from decoders import load_heads
                torch.set_num_threads(4)
                DECODE.update(torch=torch, np=np, head=load_heads([HERE / "decoders" / "head_mask.pt"], "cpu")["mask"])
            except Exception as e:                                           # no torch in this Python, or no decoders
                DECODE["error"] = f"{type(e).__name__}: {e}"
                raise RuntimeError(DECODE["error"])
        torch, np = DECODE["torch"], DECODE["np"]
        s = DECODE["sessions"].get(session)
        if s is None:
            a, f, m = HERE / "work" / f"{session}_adapter.pt", HERE / "work" / f"{session}_features.npy", HERE / "sessions" / session / "meta.json"
            if not (a.exists() and f.exists() and m.exists()):
                return None
            ad, meta = torch.load(a), json.loads(m.read_text())
            s = DECODE["sessions"][session] = {"W": ad["W"], "b": ad["b"], "X": np.load(f, mmap_mode="r"), "G": meta["features"]["grid"][0],
                                               "size": meta["size"], "cache": OrderedDict()}
        if not 0 <= frame < s["X"].shape[0]:
            raise ValueError("frame")
        feat = s["cache"].get(frame)
        if feat is None:
            feat = (torch.from_numpy(np.asarray(s["X"][frame], np.float32)) @ s["W"] + s["b"]).reshape(1, s["G"], s["G"], 768)
            s["cache"][frame] = feat
            if len(s["cache"]) > 64:
                s["cache"].popitem(last=False)
        with torch.no_grad():
            pt = torch.tensor([[(x + 0.5) / s["size"], (y + 0.5) / s["size"]]], dtype=torch.float32).clamp(0, 1)
            return (torch.sigmoid(DECODE["head"](feat, pt)[0]) * 255).round().to(torch.uint8).numpy().tobytes()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self):
        self.reply(True)

    def do_HEAD(self):
        self.reply(False)

    def reply(self, body):
        url = urllib.parse.urlsplit(self.path)
        path = posixpath.normpath(urllib.parse.unquote(url.path))
        if path == "/api/mask":
            return self.api_mask(urllib.parse.parse_qs(url.query), body)
        if path in ("/", "/viewer.html", "/layout.js", "/defaults.json"):    # read on every request: page edits need no restart
            target, cache = HERE / ("viewer.html" if path in ("/", "/viewer.html") else path[1:]), "no-cache"
        else:
            parts = [p for p in path.split("/") if p]
            if not parts or parts[0] not in ROOTS or any(p.startswith(".") for p in parts):
                return self.fail(404)
            target = HERE.joinpath(*parts)
            # sessions/index.json and a session's meta.json change when extract.py runs again; the rest does not
            cache = "no-cache" if target.suffix == ".json" else "public, max-age=86400"
            if HERE not in target.resolve().parents:
                return self.fail(404)
        if not target.is_file():
            return self.fail(404)
        data = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", TYPES.get(target.suffix) or mimetypes.guess_type(target.name)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", cache)
        self.end_headers()
        if body:
            self.wfile.write(data)

    def do_POST(self):
        """The page's "Save as default": its settings (a JSON object with the settings under "S") become defaults.json."""
        if posixpath.normpath(urllib.parse.urlsplit(self.path).path) != "/api/defaults":
            return self.fail(404)
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if not 0 < n <= 200_000:
                raise ValueError("size")
            data = json.loads(self.rfile.read(n))
            if not isinstance(data, dict) or not isinstance(data.get("S"), dict):
                raise ValueError("shape")
        except (ValueError, json.JSONDecodeError):
            return self.fail(400)
        target = HERE / "defaults.json"
        if target.exists():
            target.replace(HERE / "defaults.json.bak_prev")
        target.write_text(json.dumps(data, indent=1))
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"{}")

    def api_mask(self, query, body):
        try:
            session, frame = query["session"][0], int(query["frame"][0])
            x, y = float(query["x"][0]), float(query["y"][0])
            if not re.fullmatch(r"[A-Za-z0-9_.-]+", session):
                raise ValueError("session")
            data = decode_mask(session, frame, x, y)
        except RuntimeError:
            return self.fail(501)                                             # no decoders in this server
        except (KeyError, ValueError, IndexError):
            return self.fail(400)
        if data is None:
            return self.fail(404)
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "public, max-age=3600")
        self.end_headers()
        if body:
            self.wfile.write(data)

    def fail(self, code):
        self.send_response(code)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, fmt, *a):                                           # errors only: a session is hundreds of requests
        if a and str(a[1] if len(a) > 1 else "").startswith(("4", "5")):
            super().log_message(fmt, *a)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bind", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8804)
    args = ap.parse_args()
    server = ThreadingHTTPServer((args.bind, args.port), Handler)
    server.daemon_threads = True
    print(f"live-session viewer: http://{args.bind}:{args.port}/", flush=True)
    server.serve_forever()
