from __future__ import annotations

import subprocess

from apex_studio.api import system
from apex_studio.paths import WORKSPACE_DIRS


def test_system_uses_injected_probes_and_refreshes_cache(tmp_path, monkeypatch):
    probes = []
    git = {"branch": "work", "commit": "abc", "dirty": True, "ahead": 2}
    docker = {"available": True, "version": "28.1", "containers": [],
              "images": dict.fromkeys(system.IMAGES, True)}
    monkeypatch.setattr(system, "probe_git", lambda root: git)
    monkeypatch.setattr(system, "probe_docker", lambda: probes.append("docker") or docker)
    monkeypatch.setattr(system, "probe_gpu", lambda: {"name": "GPU", "memory_mb": 8192})
    monkeypatch.setattr(system, "probe_power", lambda: "performance")
    monkeypatch.setattr(system, "probe_host", lambda: {"cpus": 8, "mem_gb": 16, "load": (0.25, 0.5, 0.75)})
    monkeypatch.setattr(system, "probe_python", lambda: {"version": "3.12.3", "executable": "/usr/bin/python3", "venv": True,
                                                       "modules": dict.fromkeys(("numpy", "yaml", "PIL", "casadi"), True)})
    workspace = tmp_path / "data"
    service = system.System(tmp_path, workspace)
    result = service.snapshot()
    assert result["workspace"] == {"root": str(workspace), "dirs": list(WORKSPACE_DIRS)}
    assert result["repo"] == {"root": str(tmp_path), **git}
    assert result["host"]["power_profile"] == "performance"
    assert result["docker"] == docker
    assert result["gpu"]["memory_mb"] == 8192
    assert all(check["status"] == "ok" for check in result["checks"])
    service.snapshot()
    assert probes == ["docker"]
    service.refresh()
    service.snapshot()
    assert probes == ["docker", "docker"]
    assert not workspace.exists()


def test_probe_errors_degrade_to_warnings(tmp_path, monkeypatch):
    def unavailable(*_):
        raise OSError("Service unavailable")

    def timed_out():
        raise subprocess.TimeoutExpired(["powerprofilesctl"], 2)

    monkeypatch.setattr(system, "probe_git", unavailable)
    monkeypatch.setattr(system, "probe_docker", unavailable)
    monkeypatch.setattr(system, "probe_gpu", unavailable)
    monkeypatch.setattr(system, "probe_power", timed_out)
    result = system.System(tmp_path, tmp_path).snapshot()
    checks = {check["id"]: check for check in result["checks"]}
    assert result["gpu"] is None and not result["docker"]["available"]
    assert result["host"]["power_profile"] is None
    for name in ("git", "docker", "gpu", "power"):
        assert checks[name]["status"] == "warn"
        assert checks[name]["hint"]
    assert checks["docker"]["detail"] == "Service unavailable"
    assert checks["power"]["detail"] == "Probe timed out after 2 seconds."


def test_docker_probe_uses_local_image_inventory(monkeypatch):
    calls = []

    def command(argv, timeout=2):
        calls.append(argv)
        assert 0 < timeout <= 2
        if argv[1] == "version":
            return "28.1"
        if argv[1] == "ps":
            return '{"Names":"controller","Image":"sdu-apex-autodrive:dev","Status":"Up 1 minute"}'
        repository, digest = system.IMAGES["simulator_iros"].split("@")
        return f"sdu-apex-autodrive dev <none>\n{repository} <none> {digest}"

    monkeypatch.setattr(system, "_command", command)
    assert system.probe_docker() == {
        "available": True, "version": "28.1",
        "containers": [{"name": "controller", "image": "sdu-apex-autodrive:dev", "status": "Up 1 minute"}],
        "images": {"dev": True, "competition": False, "simulator_practice": False, "simulator_iros": True, "simulator_icra": False},
    }
    assert [argv[1] for argv in calls] == ["version", "ps", "image"]
