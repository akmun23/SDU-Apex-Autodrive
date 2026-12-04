from __future__ import annotations

import errno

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


def test_start_reports_actual_port_without_browser(tmp_path, monkeypatch, capsys):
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

    def browser(_):
        pytest.fail("The CLI opens a browser with --no-browser.")

    monkeypatch.setattr(cli, "StudioServer", listen)
    monkeypatch.setattr(cli, "_open_browser", browser)
    assert cli.main(["--workspace", str(tmp_path), "--no-browser", "--port", "8700"]) == 0
    assert visited == [(8700, tmp_path, None), (8701, tmp_path, None)]
    visited.clear()
    assert cli.main(["--workspace", str(tmp_path), "--no-browser", "--port", "0", "--runs-dir", str(tmp_path / "runs")]) == 0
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
