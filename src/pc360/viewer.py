"""360 video + map viewer: local web server and app window.

<env python> -m pc360.viewer --work data/work/<ws> [--port 8360] [--no-open]

Serves the app (pc360/viewer_app) and the data built by pc360.viewer_build (<work>/viewer: data.json, layer PNGs,
video proxies) on http://127.0.0.1:<port>/ and opens it as an app window in Microsoft Edge (or the default browser).
HTTP range requests are supported, so the video seeks instantly. Close the console window to stop the server.
"""
from __future__ import annotations

import argparse
import http.server
import os
import re
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path

APP = Path(__file__).with_name("viewer_app")
EDGE = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"]


class Handler(http.server.SimpleHTTPRequestHandler):
    data_dir: Path = Path(".")

    def translate_path(self, path):
        p = path.split("?", 1)[0].split("#", 1)[0]
        p = http.server.urllib.parse.unquote(p)
        if p.startswith("/data/"):
            base, rel = self.data_dir, p[len("/data/"):]
        else:
            base, rel = APP, p.lstrip("/") or "index.html"
        full = (base / rel).resolve()
        if base.resolve() not in full.parents and full != base.resolve():
            return str(base / "__forbidden__")
        return str(full)

    def end_headers(self):
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def send_head(self):
        rng = self.headers.get("Range")
        path = self.translate_path(self.path)
        if not rng or not os.path.isfile(path):
            return super().send_head()
        m = re.match(r"bytes=(\d*)-(\d*)", rng)
        size = os.path.getsize(path)
        if not m:
            self.send_error(416); return None
        a, b = m.group(1), m.group(2)
        if a == "":
            start, end = max(0, size - int(b)), size - 1
        else:
            start, end = int(a), min(int(b) if b else size - 1, size - 1)
        if start >= size or start > end:
            self.send_response(416); self.send_header("Content-Range", f"bytes */{size}"); self.end_headers()
            return None
        f = open(path, "rb")
        f.seek(start)
        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(path))
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        self._remaining = end - start + 1
        return f

    def copyfile(self, source, outputfile):
        n = getattr(self, "_remaining", None)
        if n is None:
            return super().copyfile(source, outputfile)
        try:
            while n > 0:
                buf = source.read(min(1 << 20, n))
                if not buf:
                    break
                outputfile.write(buf)
                n -= len(buf)
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
            pass  # the browser cancels range requests when seeking
        finally:
            self._remaining = None

    def log_message(self, fmt, *args):
        pass


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--data", default="viewer")
    ap.add_argument("--port", type=int, default=8360)
    ap.add_argument("--no-open", action="store_true")
    a = ap.parse_args()
    Handler.data_dir = (a.work / a.data).resolve()
    if not (Handler.data_dir / "data.json").exists():
        sys.exit(f"{Handler.data_dir / 'data.json'} missing: run pc360.viewer_build first")
    url = f"http://127.0.0.1:{a.port}/"
    try:
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    except OSError:  # already running: just open another window
        srv = None
        print(f"Port {a.port} is busy (viewer already running?); opening {url}")
    print(f"Cave viewer on {url}  (data: {Handler.data_dir}). Close this window to stop.")
    if not a.no_open:
        edge = next((p for p in EDGE if os.path.exists(p)), None)
        if edge:
            subprocess.Popen([edge, f"--app={url}", "--start-maximized"])
        else:
            threading.Timer(0.5, webbrowser.open, [url]).start()
    if srv is None:
        return
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
