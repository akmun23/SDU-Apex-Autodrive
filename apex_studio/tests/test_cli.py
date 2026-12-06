from __future__ import annotations

import errno
import threading

import pytest

from apex_studio import __main__ as cli


@pytest.mark.parametrize(("status", "code"), [("ok", 0), ("warn", 1)])
def test_check_prints_report_without_creating_workspace(tmp_path, capsys, monkeypatch, status, code):
    workspace = tmp_path / "workspace"
    monkeypatch.setattr(cli.System, "snapshot", lambda _: {
        "python": {"executable": "/usr/bin/python3"},
        "checks": [{"id": "docker", "label": "Docker daemon", "status": status, "detail": "Daemon status", "hint": ""}],
    })
    assert cli.main(["--check", "--workspace", str(workspace)]) == code
    assert not workspace.exists()
    assert "Apex Studio prerequisites" in capsys.readouterr().out


def test_start_reports_actual_port_without_window(tmp_path, monkeypatch, capsys):
    class Server:
        server_port = 41234

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def serve_forever(self):
            raise KeyboardInterrupt

    visited = []

    def listen(port, workspace, *, runs_dir):
        visited.append((port, workspace, runs_dir))
        if port == 8700:
            raise OSError(errno.EADDRINUSE, "Port in use")
        return Server()

    def window(_):
        pytest.fail("The CLI opens a window with --no-window.")

    monkeypatch.setattr(cli, "StudioServer", listen)
    monkeypatch.setattr(cli, "_open_window", window)
    monkeypatch.setattr(cli, "_open_browser", window)
    assert cli.main(["--workspace", str(tmp_path), "--no-window", "--port", "8700"]) == 0
    assert visited == [(8700, tmp_path, None), (8701, tmp_path, None)]
    visited.clear()
    assert cli.main(["--workspace", str(tmp_path), "--no-window", "--port", "0", "--runs-dir", str(tmp_path / "runs")]) == 0
    assert visited == [(0, tmp_path, tmp_path / "runs")]
    assert capsys.readouterr().out == "Apex Studio: http://127.0.0.1:41234/\n" * 2


def test_restore_interrupt_undoes_an_inherited_ignore():
    import signal

    previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        cli._restore_interrupt()
        assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
    finally:
        signal.signal(signal.SIGINT, previous)


class FakeServer:
    server_port = 41234

    def __init__(self):
        self.stopped = False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def serve_forever(self):
        while not self.stopped:
            threading.Event().wait(0.01)

    def shutdown(self):
        self.stopped = True


class FakeWindow:
    def __init__(self):
        self.closed = threading.Event()
        self.terminated = False
        self.status = 0

    def wait(self):
        self.closed.wait()
        return self.status

    def poll(self):
        return 0 if self.closed.is_set() else None

    def terminate(self):
        self.terminated = True


def test_closing_the_window_stops_the_server(tmp_path, monkeypatch):
    server, window, opened = FakeServer(), FakeWindow(), []
    monkeypatch.setattr(cli, "StudioServer", lambda *_, **__: server)
    monkeypatch.setattr(cli, "_open_window", lambda url: opened.append(url) or window)
    monkeypatch.setattr(cli, "_open_browser", lambda _: pytest.fail("The window opened, so no browser is needed."))
    threading.Timer(0.05, window.closed.set).start()
    assert cli.main(["--workspace", str(tmp_path), "--port", "0"]) == 0
    assert opened == ["http://127.0.0.1:41234/"] and server.stopped and not window.terminated


def test_a_crashed_window_is_reported_and_stops_the_server(tmp_path, monkeypatch, capsys):
    server, window = FakeServer(), FakeWindow()
    window.status = 134
    monkeypatch.setattr(cli, "StudioServer", lambda *_, **__: server)
    monkeypatch.setattr(cli, "_open_window", lambda _: window)
    threading.Timer(0.05, window.closed.set).start()
    assert cli.main(["--workspace", str(tmp_path), "--port", "0"]) == 0
    assert server.stopped and "window exited with status 134" in capsys.readouterr().err


def test_missing_webkit_falls_back_to_a_browser(tmp_path, monkeypatch, capsys):
    server, opened = FakeServer(), []
    monkeypatch.setattr(cli, "StudioServer", lambda *_, **__: server)
    monkeypatch.setattr(cli, "_open_window", lambda _: None)
    monkeypatch.setattr(cli, "_open_browser", lambda url: (opened.append(url), threading.Timer(0.05, server.shutdown).start()))
    assert cli.main(["--workspace", str(tmp_path), "--port", "0"]) == 0
    assert opened == ["http://127.0.0.1:41234/"] and "gir1.2-webkit2-4.1" in capsys.readouterr().err


def test_install_launcher_writes_an_absolute_desktop_entry(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    assert cli.main(["--install-launcher"]) == 0
    entry = (tmp_path / "applications" / "apex-studio.desktop").read_text()
    assert f'Exec="{cli.REPO / "apex"}"' in entry and f"Icon={cli.WEB / 'assets' / 'mark.svg'}" in entry
    assert "StartupWMClass=apex-studio" in entry and str(tmp_path) in capsys.readouterr().out
