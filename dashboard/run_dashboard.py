"""Launch the TrafficMARL Digital Twin dashboard in your default browser.

Zero third-party dependencies required — uses Python's built-in http.server.
Usage:
    python run_dashboard.py
"""

from __future__ import annotations

import functools
import http.server
import socketserver
import threading
import webbrowser
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
PORT = 8765


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:  # noqa: A002
        pass


def main() -> None:
    handler = functools.partial(QuietHandler, directory=str(APP_DIR))
    socketserver.TCPServer.allow_reuse_address = True

    port = PORT
    httpd = None
    for candidate in range(PORT, PORT + 20):
        try:
            httpd = socketserver.TCPServer(("127.0.0.1", candidate), handler)
            port = candidate
            break
        except OSError:
            continue

    if httpd is None:
        raise RuntimeError("Could not find an available local port (8765-8784).")

    url = f"http://127.0.0.1:{port}/index.html"
    print("=" * 64)
    print("  TrafficMARL Digital Twin — Project SoAI-197")
    print(f"  Dashboard running at: {url}")
    print("  Press Ctrl+C to stop the server.")
    print("=" * 64)

    threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
