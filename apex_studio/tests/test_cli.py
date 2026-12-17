from __future__ import annotations

import errno

import pytest

from apex_studio import __main__ as cli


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


def test_install_launcher_writes_an_absolute_desktop_entry(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    assert cli.main(["--install-launcher"]) == 0
    entry = (tmp_path / "applications" / "apex-studio.desktop").read_text()
    assert f'Exec="{cli.REPO / "apex"}"' in entry and f"Icon={cli.WEB / 'assets' / 'mark.svg'}" in entry
    assert "StartupWMClass=apex-studio" in entry and str(tmp_path) in capsys.readouterr().out
