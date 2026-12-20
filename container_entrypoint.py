
import os
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer


DASHBOARD_DIR = "/app"
DASHBOARD_PORT = 8000


class DashboardHandler(SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/":
            self.path = "/dashboard.html"
        super().do_GET()


def serve_dashboard():
    handler = partial(
        DashboardHandler,
        directory=DASHBOARD_DIR
    )

    server = ThreadingHTTPServer(
        ("0.0.0.0", DASHBOARD_PORT),
        handler
    )

    print("RL Solar Battery Dashboard")
    print("Open http://localhost:8000 in your browser.")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nDashboard server stopped.")
    finally:
        server.server_close()


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "dashboard":
        serve_dashboard()
        return

    if len(sys.argv) > 1:
        print("Usage:")
        print("  docker run IMAGE")
        print("  docker run -p 8000:8000 IMAGE dashboard")
        sys.exit(2)

    print("Starting saved-model CPU evaluation...")
    os.execv(
        sys.executable,
        [sys.executable, "/app/evaluate_submission.py"]
    )


if __name__ == "__main__":
    main()
