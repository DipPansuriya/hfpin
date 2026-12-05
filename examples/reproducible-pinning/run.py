"""Exercise the real CLI against a synthetic, loopback-only Hub."""

import difflib
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REVISIONS = {
    "/api/models/example-org/review-classifier/revision/main": ("a" * 40, "c" * 40),
    "/api/datasets/example-org/reviews/revision/main": ("b" * 40, "d" * 40),
}


def main():
    state = {"generation": 0, "requests": 0}

    class HubFixture(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path not in REVISIONS:
                self.send_error(404, "No such fixture")
                return
            state["requests"] += 1
            body = json.dumps({"sha": REVISIONS[self.path][state["generation"]]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    with TemporaryDirectory(prefix="hfpin-example-") as directory:
        work = Path(directory)
        original = (HERE / "train.py").read_text()
        train = work / "train.py"
        train.write_text(original)
        server = ThreadingHTTPServer(("127.0.0.1", 0), HubFixture)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        env = {
            **os.environ,
            "PYTHONPATH": str(ROOT / "src"),
            "HF_ENDPOINT": f"http://127.0.0.1:{server.server_port}",
            "HF_HOME": str(work / "empty-hf-home"),
            "NO_PROXY": "127.0.0.1",
            "no_proxy": "127.0.0.1",
        }
        for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
            env.pop(key, None)

        def cli(*args, expected=0):
            result = subprocess.run(
                [sys.executable, "-m", "hfpin", *args],
                cwd=work, env=env, capture_output=True, text=True, timeout=30,
            )
            if result.returncode != expected:
                raise RuntimeError(f"hfpin {args}: exit {result.returncode}\n{result.stdout}\n{result.stderr}")
            return result

        try:
            before = json.loads(cli("check", "train.py", "--format", "json", expected=1).stdout)
            assert len(before) == 3 and {p["kind"] for p in before} == {"unpinned", "mutable"}
            assert state["requests"] == 0
            print("Before: 3 mutable/unpinned downloads; check exits 1 without network access.")

            preview = cli("pin", "train.py", "--dry-run")
            assert train.read_text() == original and 'revision="' in preview.stdout
            cli("pin", "train.py")
            pinned = train.read_text()
            assert pinned.count('revision="' + "a" * 40 + '"') == 2
            assert pinned.count('revision="' + "b" * 40 + '"') == 1
            assert json.loads(cli("check", "train.py", "--format", "json").stdout) == []
            print("After: 3 downloads pinned; check exits 0.")
            print("".join(difflib.unified_diff(
                original.splitlines(True), pinned.splitlines(True), fromfile="before/train.py", tofile="after/train.py",
            )), end="")

            state["generation"] = 1
            (work / "fresh.py").write_text(original)
            cli("pin", "fresh.py")
            fresh = (work / "fresh.py").read_text()
            assert fresh.count('revision="' + "c" * 40 + '"') == 2
            assert fresh.count('revision="' + "d" * 40 + '"') == 1
            requests = state["requests"]
            cli("pin", "train.py")
            assert train.read_text() == pinned and state["requests"] == requests
            assert json.loads(cli("check", "train.py", "--format", "json").stdout) == []
            print("After simulated main-branch drift: fresh source selects new revisions; pinned source stays unchanged.")
            print("PASS: dry-run is read-only, pins are explicit, and existing pins do not silently advance.")
        finally:
            server.shutdown()
            server.server_close()
            thread.join()


if __name__ == "__main__":
    main()
