"""Persistent subprocess jobs, process-group stopping and state subscriptions."""

from __future__ import annotations

import codecs
import fcntl
import json
import os
import re
import secrets
import shlex
import signal
import stat
import subprocess
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from queue import Empty, Queue
from typing import Any, Sequence

from apex_studio.core.paths import ApiError, TEXT_LIMIT, open_child_file, open_file

_ID = re.compile(r"[0-9]{8}T[0-9]{6}-[A-Za-z0-9_-]{1,64}-[0-9a-f]{4}")
_KIND = re.compile(r"[A-Za-z0-9_-]{1,64}")
_ACTIVE = {"queued", "running"}
_RESOURCES = {"trial": "simulator", "analysis-docker": "simulator", "mapping": "simulator"}
# Jobs that cannot run beside each other: they share the simulator and the host's CPU cores.
_CONFLICTS = {"trial": {"optimizer", "mapping"}, "optimizer": {"trial", "mapping"}, "mapping": {"trial", "optimizer"}}
TERM_AFTER = 8
KILL_AFTER = 20

Job = dict[str, Any]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _process(pid: int) -> tuple[str, int, int] | None:
    try:
        # The command name in parentheses can contain spaces and parentheses.
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return fields[0], int(fields[19]), int(fields[2])
    except (OSError, ValueError, IndexError):
        return None


def _matches(job: Job, *, zombie: bool = False) -> bool:
    pid, ticks = job.get("pid"), job.get("pid_start_ticks")
    if type(pid) is not int or pid < 2 or type(ticks) is not int:
        return False
    process = _process(pid)
    return process is not None and (zombie or process[0] != "Z") and process[1:] == (ticks, pid)


def _group_has_children(leader: int) -> bool:
    for path in Path("/proc").iterdir():
        if not path.name.isascii() or not path.name.isdigit():
            continue
        pid = int(path.name)
        if pid != leader and (process := _process(pid)) and process[0] != "Z" and process[2] == leader:
            return True
    return False


def _lock_resource(kind: str) -> int | None:
    if (resource := _RESOURCES.get(kind)) is None:
        return None
    path = Path(tempfile.gettempdir()) / f"apex-studio-{os.getuid()}-{resource}.lock"
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_nlink != 1:
            raise OSError("Job resource lock must be a regular file owned by the Studio user.")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        os.close(fd)
        raise ApiError(409, "resource_busy", "The simulator resource is in use.") from exc
    except BaseException:
        os.close(fd)
        raise
    return fd


class JobManager:
    def __init__(self, workspace: Path):
        self.directory = workspace / "jobs"
        self._lock = threading.RLock()
        self._watching: set[str] = set()
        self._stopping: set[str] = set()
        self._subscribers: set[Queue[Job]] = set()

    def subscribe(self) -> Queue[Job]:
        events: Queue[Job] = Queue(maxsize=64)
        with self._lock:
            self._subscribers.add(events)
        return events

    def unsubscribe(self, events: Queue[Job]) -> None:
        with self._lock:
            self._subscribers.discard(events)

    def _save(self, job: Job) -> None:
        with tempfile.NamedTemporaryFile(mode="w", dir=self.directory, prefix=".job-", delete=False) as stream:
            temporary = Path(stream.name)
            try:
                json.dump(job, stream, allow_nan=False)
                stream.close()
                temporary.replace(self.directory / f"{job['id']}.json")
            finally:
                temporary.unlink(missing_ok=True)
        for events in self._subscribers:
            if events.full():
                try:
                    events.get_nowait()
                except Empty:
                    pass
            events.put_nowait(job.copy())

    def start(
        self, kind: str, title: str, argv: Sequence[str], cwd: Path,
        env: dict[str, str] | None = None, links: dict[str, str] | None = None,
        summary: str | None = None,
    ) -> Job:
        """Start a validated action in its own session and record its metadata."""
        if not _KIND.fullmatch(kind) or not argv or isinstance(argv, str):
            raise ApiError(400, "invalid_job", "Provide a valid job kind and command.")
        with self._lock:
            # Recheck under admission control in case both preflights passed together.
            if any(j["kind"] in _CONFLICTS.get(kind, ()) and j["state"] in _ACTIVE for j in self.list()):
                raise ApiError(409, "resource_busy", "Unity trials, mapping runs and optimizer jobs cannot run together.")
            lease = _lock_resource(kind)
            try:
                stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
                while True:
                    job_id = f"{stamp}-{kind}-{secrets.token_hex(2)}"
                    try:
                        log = (self.directory / f"{job_id}.log").open("xb", buffering=0)
                    except FileExistsError:
                        continue
                    break
                with log:
                    job: Job = {
                        "id": job_id, "kind": kind, "title": title,
                        "argv_summary": summary if summary is not None else shlex.join(argv),
                        "cwd": str(cwd), "env_summary": dict(env or {}),
                        "state": "queued", "pid": None, "pid_start_ticks": None,
                        "started": None, "ended": None, "exit_code": None, "links": dict(links or {}),
                    }
                    self._save(job)
                    try:
                        process = subprocess.Popen(
                            list(argv), cwd=cwd, env={**os.environ, **env} if env is not None else None,
                            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True, pass_fds=(lease,) if lease is not None else (),
                        )
                    except (OSError, ValueError) as exc:
                        log.write(f"Unable to start job: {exc}\n".encode(errors="replace"))
                        self._finish(job, None)
                        return job.copy()
                identity = _process(process.pid)
                job.update(state="running", pid=process.pid, pid_start_ticks=identity[1] if identity else None,
                           started=_now())
                try:
                    self._save(job)
                except OSError:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()
                    raise
                self._watch(job, process)
                return job.copy()
            finally:
                if lease is not None:
                    os.close(lease)

    def get(self, job_id: str) -> Job:
        if not _ID.fullmatch(job_id):
            raise ApiError(404, "job_not_found", "Job does not exist.")
        try:
            with open_child_file(self.directory, f"{job_id}.json") as (stream, info):
                if info.st_size > TEXT_LIMIT:
                    raise ValueError("Job metadata exceeds its size limit.")
                job = json.loads(stream.read(TEXT_LIMIT + 1))
            if isinstance(job, dict) and job.get("id") == job_id and job.get("state") in {
                "queued", "running", "succeeded", "failed", "stopped",
            }:
                return job
        except (ApiError, OSError, ValueError):
            pass
        raise ApiError(404, "job_not_found", "Job does not exist.")

    def list(self) -> list[Job]:
        jobs = []
        for path in self.directory.glob("*.json"):
            try:
                jobs.append(self.get(path.stem))
            except ApiError:
                continue
        return sorted(jobs, key=lambda job: (job["id"][:15], job.get("started") or "", job["id"]), reverse=True)

    def read_log(self, job_id: str, offset: int, limit: int = 65536) -> dict[str, Any]:
        if offset < 0 or not 1 <= limit <= 65536:
            raise ApiError(400, "invalid_log_range", "Choose a nonnegative offset and a limit of 1–65,536 bytes.")
        finished = self.get(job_id)["state"] not in _ACTIVE
        with open_file(self.directory, f"{job_id}.log") as (stream, info):
            stream.seek(min(offset, info.st_size))
            data = stream.read(limit) if offset <= info.st_size else b""
            end = os.fstat(stream.fileno()).st_size
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        text = decoder.decode(data, final=finished and offset + len(data) >= end)
        pending = len(decoder.getstate()[0])
        if pending == limit:
            text, pending = data.decode(errors="replace"), 0
        next_offset = offset + len(data) - pending
        return {"offset": offset, "next_offset": next_offset, "text": text,
                "finished": finished and next_offset >= end}

    def stop(self, job_id: str) -> Job:
        with self._lock:
            job = self.get(job_id)
            if job_id in self._stopping:
                return job
            if job["state"] != "running" or not self._signal(job, signal.SIGINT):
                raise ApiError(409, "job_not_running", "Job is not running.")
            self._stopping.add(job_id)
            threading.Thread(target=self._escalate, args=(job,), daemon=True).start()
            return job

    @staticmethod
    def _signal(job: Job, sig: signal.Signals, *, zombie: bool = False) -> bool:
        if not _matches(job, zombie=zombie):
            return False
        try:
            os.killpg(job["pid"], sig)
        except ProcessLookupError:
            return False
        return True

    def _escalate(self, job: Job) -> None:
        sent = time.monotonic()
        for delay, sig in ((TERM_AFTER, signal.SIGTERM), (KILL_AFTER, signal.SIGKILL)):
            while (remaining := sent + delay - time.monotonic()) > 0:
                with self._lock:
                    if job["id"] not in self._stopping:
                        return
                time.sleep(min(remaining, 0.25))
            with self._lock:
                if job["id"] not in self._stopping or not self._signal(job, sig, zombie=True):
                    return

    def _finish(self, job: Job, code: int | None) -> None:
        stopped = job["id"] in self._stopping
        self._stopping.discard(job["id"])
        job.update(state="stopped" if stopped else "succeeded" if code == 0 else "failed",
                   ended=_now(), exit_code=code)
        self._save(job)

    def _watch(self, job: Job, process: subprocess.Popen[bytes] | None = None) -> None:
        self._watching.add(job["id"])
        threading.Thread(target=self._wait, args=(job, process), daemon=True).start()

    def _wait(self, job: Job, process: subprocess.Popen[bytes] | None) -> None:
        if process is not None:
            # Keep the group leader's identity reserved while its children handle a stop.
            os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOWAIT)
            while True:
                with self._lock:
                    if job["id"] not in self._stopping or not _group_has_children(process.pid):
                        self._watching.discard(job["id"])
                        self._finish(job, process.wait())
                        return
                time.sleep(0.25)
        else:
            while _matches(job):
                time.sleep(0.25)
        with self._lock:
            self._watching.discard(job["id"])
            if self.get(job["id"])["state"] in _ACTIVE:
                self._finish(job, None)

    def recover(self) -> None:
        """Watch matching live process identities and close orphaned job records."""
        with self._lock:
            for job in self.list():
                if job["state"] not in _ACTIVE or job["id"] in self._watching:
                    continue
                if job["state"] == "running" and _matches(job):
                    self._watch(job)
                else:
                    self._finish(job, None)
