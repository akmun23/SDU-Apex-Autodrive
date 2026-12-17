"""Command-line entry point for Apex Studio."""

from __future__ import annotations

import argparse
import errno
import os
import shutil
import signal
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path

from apex_studio.core.system import REQUIRED_CHECKS, System
from apex_studio.core.paths import DEFAULT_WORKSPACE, REPO
from apex_studio.core.server import WEB, StudioServer
from apex_studio.sim.trials import select_docker_host


WINDOW_PROBE = "import gi; gi.require_version('Gtk', '3.0'); gi.require_version('WebKit2', '4.1')"
DESKTOP_ENTRY = """[Desktop Entry]
Type=Application
Name=Apex Studio
Comment=Run, record and inspect the SDU Apex Autodrive stack
Exec="{command}"
Icon={icon}
Terminal=false
Categories=Development;Science;
StartupWMClass=apex-studio
"""


def _window_python() -> str | None:
    """The interpreter that can host the window: this one, else the system Python that carries PyGObject."""
    for python in dict.fromkeys((sys.executable, "/usr/bin/python3")):
        if subprocess.run([python, "-c", WINDOW_PROBE], capture_output=True).returncode == 0:
            return python
    return None


def _open_window(url: str) -> subprocess.Popen | None:
    python = _window_python()
    if python is None:
        return None
    return subprocess.Popen([python, "-B", "-m", "apex_studio.window", url], cwd=REPO, stdin=subprocess.DEVNULL)


def _stop_with(window: subprocess.Popen, server: StudioServer) -> None:
    """Closing the window ends Studio; a window that crashed says so instead of vanishing silently."""
    if status := window.wait():
        print(f"Apex Studio: the window exited with status {status}.", file=sys.stderr)
    server.shutdown()


def _install_launcher() -> Path:
    data = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    entry = data / "applications" / "apex-studio.desktop"
    entry.parent.mkdir(parents=True, exist_ok=True)
    entry.write_text(DESKTOP_ENTRY.format(command=REPO / "apex", icon=WEB / "assets" / "mark.svg"))
    return entry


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
    parser.add_argument("--no-window", action="store_true", help="print the URL without opening the application window")
    parser.add_argument("--check", action="store_true", help="print a prerequisite report")
    parser.add_argument("--install-launcher", action="store_true", help="add Apex Studio to the desktop application menu")
    args = parser.parse_args(argv)
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")
    if args.install_launcher:
        print(f"Apex Studio launcher: {_install_launcher()}")
        return 0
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
        window = None
        if not args.no_window:
            window = _open_window(url)
            if window is None:
                print("Apex Studio: the application window needs WebKitGTK (apt install gir1.2-webkit2-4.1); "
                      "opening a browser instead.", file=sys.stderr)
                _open_browser(url)
            else:
                threading.Thread(target=_stop_with, args=(window, server), daemon=True).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            if window is not None and window.poll() is None:
                window.terminate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
