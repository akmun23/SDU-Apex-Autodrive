from __future__ import annotations

import json
import subprocess
import sys
import time

import pytest

from apex_studio.core import jobs
from apex_studio.core.paths import ApiError, init_workspace


@pytest.fixture
def manager(tmp_path, monkeypatch):
    init_workspace(tmp_path)
    monkeypatch.setattr(jobs.tempfile, "gettempdir", lambda: str(tmp_path))
    return jobs.JobManager(tmp_path)


def wait_until(read, accept):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        value = read()
        if accept(value):
            return value
        time.sleep(0.02)
    pytest.fail("Job did not reach the expected condition.")


def start(manager, code, kind="test", **metadata):
    return manager.start(kind, "Example", [sys.executable, "-u", "-c", code], manager.directory.parent, **metadata)


def test_job_state_metadata_and_log_cursor(manager):
    events = manager.subscribe()
    job = start(manager, "import os, sys; print(os.environ['APEX_CASE'] + 'é'); print('err', file=sys.stderr)",
                env={"APEX_CASE": "log"}, links={"run_id": "sample"}, summary="Example command")
    done = wait_until(lambda: manager.get(job["id"]), lambda row: row["state"] == "succeeded")
    assert done["exit_code"] == 0
    assert done["started"] and done["ended"] and done["pid_start_ticks"]
    assert done["argv_summary"] == "Example command"
    assert done["links"] == {"run_id": "sample"}
    assert done["env_summary"] == {"APEX_CASE": "log"}
    assert manager.list() == [done]
    assert [events.get(timeout=1)["state"] for _ in range(3)] == ["queued", "running", "succeeded"]
    first = manager.read_log(job["id"], 0, limit=4)
    assert first == {"offset": 0, "next_offset": 3, "text": "log", "finished": False}
    last = manager.read_log(job["id"], first["next_offset"])
    assert last["text"] == "é\nerr\n"
    assert last["next_offset"] == len("logé\nerr\n".encode())
    assert last["finished"]
    assert manager.read_log(job["id"], 10**30)["text"] == ""
    manager.unsubscribe(events)


def test_job_history_reads_replacement_and_contained_links(manager):
    job_id = "20261204T120000-test-0001"
    path = manager.directory / f"{job_id}.json"
    record = {"id": job_id, "kind": "test", "state": "running"}
    path.write_text(json.dumps(record))
    assert manager.list() == [record]

    replacement = path.with_suffix(".tmp")
    record["state"] = "stopped"
    replacement.write_text(json.dumps(record))
    replacement.replace(path)
    assert manager.list() == [record]

    contained = path.with_suffix(".data")
    path.rename(contained)
    path.symlink_to(contained.name)
    assert manager.list() == [record]

    outside = manager.directory.parent / contained.name
    contained.rename(outside)
    path.unlink()
    path.symlink_to(outside)
    assert manager.list() == []
    with pytest.raises(ApiError, match="Job does not exist"):
        manager.get(job_id)


def test_exclusive_resource_and_stop(manager):
    job = start(manager, "import time; print('ready'); time.sleep(60)", kind="trial")
    job_id = job["id"]
    try:
        wait_until(lambda: manager.read_log(job_id, 0), lambda output: "ready" in output["text"])
        second_manager = jobs.JobManager(manager.directory.parent)
        with pytest.raises(ApiError) as error:
            start(second_manager, "pass", kind="analysis-docker")
        assert error.value.status == 409
        assert len(manager.list()) == 1
        manager.stop(job_id)
        done = wait_until(lambda: manager.get(job_id), lambda row: row["state"] == "stopped")
        assert done["exit_code"] == -2
        second = start(second_manager, "pass", kind="analysis-docker")
        wait_until(lambda: second_manager.get(second["id"]), lambda row: row["state"] == "succeeded")
    finally:
        if manager.get(job_id)["state"] == "running":
            manager.stop(job_id)


def test_stop_escalates_to_children_after_leader_exits(manager, monkeypatch):
    monkeypatch.setattr(jobs, "TERM_AFTER", 0.1)
    monkeypatch.setattr(jobs, "KILL_AFTER", 0.25)
    child = "import signal, time; signal.signal(signal.SIGINT, signal.SIG_IGN); " \
            "signal.signal(signal.SIGTERM, signal.SIG_IGN); print('ready', flush=True); time.sleep(60)"
    script = f"""import signal, subprocess, sys
signal.signal(signal.SIGINT, lambda *_: sys.exit(0))
subprocess.Popen([sys.executable, '-c', {child!r}]).wait()
"""
    job = start(manager, script)
    try:
        wait_until(lambda: manager.read_log(job["id"], 0), lambda output: "ready" in output["text"])
        manager.stop(job["id"])
        done = wait_until(lambda: manager.get(job["id"]), lambda row: row["state"] == "stopped")
        assert done["exit_code"] == 0
        assert not jobs._group_has_children(job["pid"])
    finally:
        if manager.get(job["id"])["state"] == "running":
            manager._signal(job, jobs.signal.SIGKILL, zombie=True)


def test_recover_validates_pid_identity_and_polls(manager):
    def record(id_, proc, ticks):
        identifier = f"20261204T120000-test-{id_}"
        data = {"id": identifier, "state": "running", "pid": proc.pid, "pid_start_ticks": ticks}
        (manager.directory / f"{identifier}.json").write_text(json.dumps(data))
        return identifier

    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    try:
        identity = jobs._process(proc.pid)
        assert identity
        matching = record("0001", proc, identity[1])
        mismatch = record("0002", proc, identity[1] + 1)
        manager.recover()
        manager.recover()
        assert manager.get(matching)["state"] == "running"
        assert manager.get(mismatch)["state"] == "failed"
        assert manager.get(mismatch)["exit_code"] is None
        proc.terminate()
        proc.wait(timeout=2)
        done = wait_until(lambda: manager.get(matching), lambda row: row["state"] == "failed")
        assert done["exit_code"] is None
        assert done["ended"]
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def test_job_survives_studio_process_exit(manager):
    workspace = manager.directory.parent
    script = """import json, sys
from pathlib import Path
from apex_studio.core.jobs import JobManager
workspace = Path(sys.argv[1])
job = JobManager(workspace).start(
    "test", "Detached", [sys.executable, "-u", "-c", "import time; print('ready'); time.sleep(60)"], workspace,
)
print(json.dumps(job))
"""
    starter = subprocess.run([sys.executable, "-B", "-c", script, str(workspace)],
                             check=True, capture_output=True, timeout=3)
    job = json.loads(starter.stdout)
    try:
        manager.recover()
        assert manager.get(job["id"])["state"] == "running"
        wait_until(lambda: manager.read_log(job["id"], 0), lambda output: "ready" in output["text"])
        manager.stop(job["id"])
        done = wait_until(lambda: manager.get(job["id"]), lambda row: row["state"] == "stopped")
        assert done["exit_code"] is None
    finally:
        if manager.get(job["id"])["state"] == "running":
            manager._signal(job, jobs.signal.SIGKILL, zombie=True)
