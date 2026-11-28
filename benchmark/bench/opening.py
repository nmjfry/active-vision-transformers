"""bench open: collect finished work and serve the pages and the viewer's files on this machine only. Closing it stops everything."""
from __future__ import annotations

import ctypes
from functools import partial
import http.server
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import threading
import time
import traceback
import urllib.parse
import urllib.request
import webbrowser

from . import config, site, viewer_data


def rerun_binary() -> str:
    """The real program. The `rerun` script in the environment's bin folder only starts it and would leave it running when stopped."""
    import rerun_cli

    return str(Path(rerun_cli.__file__).parent / "rerun")


def stop_with_parent() -> None:
    """Runs in the child: Linux stops it when this process dies by any means, so a closed terminal or a crash leaves nothing behind."""
    ctypes.CDLL(None).prctl(1, signal.SIGTERM)   # PR_SET_PDEATHSIG


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def wait_port(port: int, seconds: float = 30.0) -> None:
    deadline = time.time() + seconds
    while time.time() < deadline:
        with socket.socket() as probe:
            probe.settimeout(0.5)
            if probe.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.1)
    raise SystemExit(f"nothing answered on port {port}")


def analytics_off() -> None:
    """Rerun's own usage analytics are separate from the SDK switch. The setting lives inside BENCH_ROOT."""
    marker = config.bench_root() / ".rerun" / "analytics_off"
    if marker.exists():
        return
    marker.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([rerun_binary(), "analytics", "disable"], env=config.rerun_env(), capture_output=True, check=False)
    marker.write_text("done\n")


def vendor_viewer() -> None:
    """The web viewer's two files, taken once from Rerun's own server, so the page can run it under its own security policy."""
    target = config.site_dir() / "vendor" / config.RERUN_VERSION
    if (target / "re_viewer_bg.wasm").exists():
        return
    target.mkdir(parents=True, exist_ok=True)
    web, grpc = free_port(), free_port()
    process = subprocess.Popen([rerun_binary(), "--serve-web", "--bind", "127.0.0.1", "--port", str(grpc), "--web-viewer-port", str(web), "--hide-welcome-screen"],
                               env=config.rerun_env(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, preexec_fn=stop_with_parent)
    try:
        wait_port(web)
        for name in ("re_viewer.js", "re_viewer_bg.wasm"):
            with urllib.request.urlopen(f"http://127.0.0.1:{web}/{name}", timeout=60) as reply, open(target / name, "wb") as out:
                shutil.copyfileobj(reply, out)
    finally:
        process.terminate()
        process.wait(timeout=10)


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, ".wasm": "application/wasm", ".js": "text/javascript", ".json": "application/json"}

    def do_GET(self):
        """Recordings, layouts and side panels are built the first time someone opens them."""
        path = urllib.parse.urlsplit(self.path).path.lstrip("/")
        if path.startswith(("rrd/", "layouts/")):
            try:
                viewer_data.ensure(path)
            except viewer_data.NotFound as missing:
                self.send_error(404, str(missing))
                return
            except Exception as failure:  # noqa: BLE001 - the page shows it, and the terminal has the details
                traceback.print_exc()
                self.send_error(500, str(failure))
                return
        super().do_GET()

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, *args):
        pass


def pid_file(port: int) -> Path:
    return config.bench_root() / f".open_{port}.pid"


def stop_sites(port: int | None = None, wait: float = 10.0) -> int:
    """bench stop: ends the bench open of this BENCH_ROOT (on one port, or all) from any terminal, for when Ctrl-C does not reach it,
    as in some remote terminals. SIGTERM takes the same path as Ctrl-C; SIGKILL only if that has not worked within `wait` seconds."""
    paths = [pid_file(port)] if port else sorted(config.bench_root().glob(".open_*.pid"))
    found = 0
    for path in paths:
        if not path.exists():
            continue
        pid = int(path.read_text().split()[0])
        try:
            command = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except FileNotFoundError:
            command = ""
        if "bench" not in command or "open" not in command:     # the process is gone, or the number now belongs to something else
            path.unlink(missing_ok=True)
            continue
        found += 1
        os.kill(pid, signal.SIGTERM)
        deadline = time.time() + wait
        while time.time() < deadline and Path(f"/proc/{pid}").exists():
            time.sleep(0.2)
        if Path(f"/proc/{pid}").exists():
            os.kill(pid, signal.SIGKILL)
            print(f"bench open {pid} ({path.stem.split('_')[-1]}) did not stop within {wait:.0f} s: killed")
        else:
            print(f"bench open {pid} on port {path.stem.split('_')[-1]} stopped")
        path.unlink(missing_ok=True)
    if not found:
        print("no bench open is running for this BENCH_ROOT")
    return 0


def open_browser(url: str, env: dict) -> None:
    """The browser starts with the user's own settings: given Rerun's (config.rerun_env), it kept its cache, with every page it showed,
    inside BENCH_ROOT, where bench remove would have to clear a removed model's pages from it."""
    rerun = dict(os.environ)
    os.environ.clear()
    os.environ.update(env)
    try:
        webbrowser.open(url)
    finally:
        os.environ.clear()
        os.environ.update(rerun)


def open_site(port: int, browser: bool) -> int:
    from .dispatch import collect

    collect()
    (config.bench_root() / ".rerun").mkdir(parents=True, exist_ok=True)
    own = dict(os.environ)
    os.environ.update(config.rerun_env())
    analytics_off()
    vendor_viewer()
    config.viewer_dir().mkdir(parents=True, exist_ok=True)
    site.build()
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), partial(Handler, directory=str(config.site_dir())))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{port}/"
    pid_file(port).write_text(f"{os.getpid()}\n")
    print(f"open {url}  (this machine only; stop with Ctrl-C, or `bench stop` from another terminal; nothing keeps running)", flush=True)
    if browser:
        open_browser(url, own)
    stop = threading.Event()
    for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, lambda *_: stop.set())
    try:
        while not stop.wait(1.0):
            pass
    finally:
        server.shutdown()
        server.server_close()
        pid_file(port).unlink(missing_ok=True)
    return 0
