"""Command-line entry point for Apex Studio."""

from __future__ import annotations

import argparse
import errno
import shutil
import signal
import subprocess
import sys
import webbrowser
from pathlib import Path

from .api.system import REQUIRED_CHECKS, System
from .paths import DEFAULT_WORKSPACE, REPO
from .server import StudioServer
from .sim import select_docker_host


def _open_browser(url: str) -> None:
    for name in ("google-chrome", "chromium", "chromium-browser"):
        if executable := shutil.which(name):
            try:
                subprocess.Popen([executable, f"--app={url}"], start_new_session=True,
                                 stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return
            except OSError:
                continue
    webbrowser.open(url)


def _listen(port: int, workspace: Path, runs_dir: Path | None) -> StudioServer:
    for candidate in (range(port, 65536) if port else (0,)):
        try:
            return StudioServer(candidate, workspace, runs_dir=runs_dir)
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                raise
    raise OSError("No available port at or above the requested port.")


def _restore_interrupt() -> None:
    """Jobs inherit an ignored SIGINT from a server started with `&` or nohup, and Stop could not interrupt them."""
    signal.signal(signal.SIGINT, signal.default_int_handler)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Apex Studio on the local machine.")
    parser.add_argument("--port", type=int, default=8700, help="first port to try (0 selects a free port)")
    parser.add_argument("--workspace", type=Path, default=DEFAULT_WORKSPACE, help="Studio data directory")
    parser.add_argument("--runs-dir", type=Path, help="trial recordings directory (default: repository live_runs)")
    parser.add_argument("--no-browser", action="store_true", help="print the URL without opening a browser")
    parser.add_argument("--check", action="store_true", help="print a prerequisite report")
    args = parser.parse_args(argv)
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")
    workspace = args.workspace.expanduser().resolve()
    select_docker_host()
    if args.check:
        snapshot = System(REPO, workspace).snapshot()
        print("Apex Studio prerequisites")
        print(f"Workspace  {workspace}")
        print(f"Python     {snapshot['python']['executable']}")
        for check in snapshot["checks"]:
            print(f"{check['status'].upper():4}  {check['label']} — {check['detail']}")
            if check["hint"]:
                print(f"      {check['hint']}")
        return int(any(check["id"] in REQUIRED_CHECKS and check["status"] != "ok" for check in snapshot["checks"]))
    try:
        server = _listen(args.port, workspace, args.runs_dir.expanduser() if args.runs_dir else None)
    except OSError as exc:
        print(f"Apex Studio: {exc}", file=sys.stderr)
        return 1
    _restore_interrupt()
    with server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"Apex Studio: {url}", flush=True)
        if not args.no_browser:
            _open_browser(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
