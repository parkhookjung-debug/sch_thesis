"""Launch the local review service without a visible console window."""
import argparse
from pathlib import Path
import subprocess
import sys
import time
import json


def main():
    parser = argparse.ArgumentParser()
    for name in ("packet", "output", "video"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / ".server.lock").exists():
        raise RuntimeError("A server lock exists. Check server_state.json and its process before restarting.")
    state = output / "server_state.json"
    stale = json.loads(state.read_text(encoding="utf-8"))["pid"] if state.exists() else None
    command = [sys.executable, "-B", str(Path(__file__).with_name("review_server.py")),
               "--packet", str(args.packet.resolve()), "--output", str(output),
               "--video", str(args.video.resolve()), "--port", str(args.port)]
    options = {"creationflags": subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP} if sys.platform == "win32" else {"start_new_session": True}
    with (output / "server.stdout.log").open("ab") as stdout, (output / "server.stderr.log").open("ab") as stderr:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                                   close_fds=True, **options)
    for _ in range(600):   # v79: up to 60 s (video hashing); venv python.exe is a shim, so the server pid can differ
        if state.exists():
            value = json.loads(state.read_text(encoding="utf-8"))
            if value["pid"] != stale and (value["pid"] == process.pid or process.poll() is None):
                print(json.dumps(value), flush=True)
                return
        if process.poll() is not None:
            raise RuntimeError("Review service exited; see server.stderr.log")
        time.sleep(.1)
    raise RuntimeError(f"Service startup not confirmed; inspect process {process.pid} and logs before retrying")


if __name__ == "__main__":
    main()
