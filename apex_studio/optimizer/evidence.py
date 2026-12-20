"""Read optimizer evidence; witness archives are opened only for their path."""

from __future__ import annotations

from collections import deque
from datetime import datetime
import hashlib
import io
from itertools import islice
import json
import os
from pathlib import Path
import re
import time
import zipfile

import numpy as np

from apex_studio.core.paths import ApiError, TEXT_LIMIT, open_directory, open_file, read_bounded

WITNESS_LIMIT = 2_000_000  # optimizer_variable_witness.load_fixture
WITNESS = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,119}\.npz")
LOG_LIMIT = 64 << 10
ACTIVE = ("running", "queued")
POLL_BYTES = 4 * TEXT_LIMIT
INDEX_BYTES = 32 * TEXT_LIMIT
HISTORY_BYTES = 2 * TEXT_LIMIT
HISTORY_ROWS = 2048
RECENT_ATTEMPTS = 128
PROOF_EVENTS = {"verified_speed", "verified_margin", "verified_distributed_margin", "verified_direct_sidecar"}
STATUS_GROUPS = {kind: group for group, kinds in {
    "foreground": ("direct_attempt_start", "direct_attempt_progress"),
    "sidecar": ("direct_sidecar_start", "direct_sidecar_stage", "direct_sidecar_progress", "direct_sidecar_terminal"),
    "phase": ("phase", "search_redirect"),
    "proposal": ("proposal",),
}.items() for kind in kinds}


def witness_line(data):
    """Path and speed from the knot member of a witness archive, for display only.

    The optimizer checks identity and replays; this reads one bounded float array."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            member = archive.getinfo("knots.npy")
            if member.file_size > WITNESS_LIMIT or member.flag_bits & 1:
                raise ValueError("knots member")
            with archive.open(member) as raw:
                payload = raw.read(member.file_size + 1)
        knots = np.load(io.BytesIO(payload), allow_pickle=False, max_header_size=1024)
    except (KeyError, NotImplementedError, OSError, EOFError, zipfile.BadZipFile) as error:
        raise ValueError("unreadable archive") from error
    if (knots.dtype.kind != "f" or knots.ndim != 2 or knots.shape[1] != 21 or not 2 <= len(knots) <= 4097
            or not np.isfinite(knots[:, [0, 1, 3]]).all()):
        raise ValueError("knot array")
    return dict(x=knots[:, 0].round(4).tolist(), y=knots[:, 1].round(4).tolist(), speed=knots[:, 3].round(3).tolist())


def _number(value):
    if type(value) in (float, int) and -1e100 < value < 1e100:
        return value
    return None


def _text(value):
    return value[:2048] if isinstance(value, str) else None


def _object(raw: bytes) -> dict:
    try:
        value = json.loads(raw)
        return value if isinstance(value, dict) else {}
    except (ValueError, RecursionError):
        return {}


def receipt(workspace, path):
    try:
        return _object(read_bounded(workspace, str(path), LOG_LIMIT, follow_links=False))
    except (ApiError, OSError, ValueError):
        return {}


SECTOR_KEYS = ("length_m", "min_mm", "p10_mm", "p25_mm", "median_mm")


def _clearance(value):
    """Clearance of the four route sectors above the 50 mm requirement, or None if any value is unusable."""
    rows = value.get("sectors") if isinstance(value, dict) else None
    if not isinstance(rows, list) or len(rows) != 4:
        return None
    sectors = [{key: _number(row.get(key)) for key in SECTOR_KEYS} if isinstance(row, dict) and row.get("sector") == i else None
               for i, row in enumerate(rows)]
    if any(s is None or None in s.values() for s in sectors):
        return None
    return dict(sectors=sectors, mean_p10_mm=_number(value.get("mean_sector_p10_mm")))


def _proof(value):
    if not isinstance(value, dict):
        value = {}
    return dict(lap_s=_number(value.get("lap_s")), extra_mm=_number(value.get("extra_mm")),
                witness=_text(value.get("witness")), witness_sha=_text(value.get("witness_sha")),
                clearance=_clearance(value.get("clearance_profile")))


def _sectors(value):
    return sorted({i for i in value if type(i) is int and 0 <= i < 4}) if isinstance(value, list) else []


def _elapsed(job, fallback):
    if job and job.get("started"):
        try:
            start = datetime.fromisoformat(job["started"]).timestamp()
            end = datetime.fromisoformat(job["ended"]).timestamp() if job.get("ended") else time.time()
            if job.get("ended") or job["state"] in ACTIVE:
                return max(0, end - start)
        except (ValueError, TypeError, OSError, OverflowError):
            pass
    return fallback


class OptimizerObserver:
    """One append-only log. Only consume through the last complete newline."""

    def __init__(self, workspace: Path, folder: Path):
        self.workspace, self.folder = workspace, folder
        self.digests = {}
        self._reset()

    def _reset(self):
        self.identity = self.stamp = self.logged = None
        self.offset = self.size = 0
        self.head = self.tail = b""
        self.skipping = self.history_limited = self.backlog = False
        self.history_bytes = 0
        self.history, self.status = [], {}
        self.recent = deque(maxlen=RECENT_ATTEMPTS)

    def _keep(self, event, size):
        kind = event.get("event")
        if not isinstance(kind, str):
            return
        row = self.offset, event
        if kind in STATUS_GROUPS:
            self.status[STATUS_GROUPS[kind]] = row
        elif kind == "candidate" and not isinstance(event.get("verified"), dict):
            self.recent.append(row)
        elif kind in PROOF_EVENTS or kind in ("candidate", "resume", "direct_sidecar_promoted", "complete"):
            if len(self.history) >= HISTORY_ROWS or self.history_bytes + size > HISTORY_BYTES:
                self.history_limited = True
                # Still show current targets and the terminal outcome without claiming a new proof.
                if kind == "candidate":
                    self.recent.append((self.offset, dict(event, verified=None)))
                elif kind == "complete":
                    self.status["complete"] = row
            else:
                self.history.append(row)
                self.history_bytes += size

    def _poll(self, max_bytes):
        try:
            with open_file(self.workspace, str(self.folder / "run.jsonl"), follow_links=False) as (stream, info):
                identity = (info.st_dev, info.st_ino)
                unchanged = identity == self.identity and self.stamp == info.st_ctime_ns and self.size == info.st_size
                if unchanged and not self.backlog:
                    return
                if (identity != self.identity or info.st_size < self.size
                        or (info.st_size == self.size and not unchanged)):
                    self._reset()
                elif self.offset and self.stamp != info.st_ctime_ns:
                    # Detect ordinary truncate-and-regrow without re-reading the whole prefix on append.
                    head = stream.read(len(self.head))
                    stream.seek(self.offset - len(self.tail))
                    if head != self.head or stream.read(len(self.tail)) != self.tail:
                        self._reset()
                self.identity, self.stamp, self.logged = identity, info.st_ctime_ns, info.st_mtime
                self.size = info.st_size
                index_end = min(self.size, INDEX_BYTES)
                stop = min(index_end, self.offset + max_bytes)
                stream.seek(self.offset)
                while self.offset < stop:
                    # Finish a line that starts in this slice, but never allocate an oversized record.
                    line = stream.readline(min(LOG_LIMIT + 2, index_end - self.offset))
                    if not line:
                        break
                    complete = line.endswith(b"\n")
                    if not complete and len(line) <= LOG_LIMIT and not self.skipping:
                        break
                    self.offset += len(line)
                    if complete and not self.skipping and len(line) <= LOG_LIMIT + 1:
                        if event := _object(line):
                            self._keep(event, len(line))
                    self.skipping = not complete
                self.backlog = self.offset >= stop and self.offset < index_end
                stream.seek(0)
                self.head = stream.read(min(self.offset, 256))
                stream.seek(max(0, self.offset - 256))
                self.tail = stream.read(min(self.offset, 256))
        except (ApiError, OSError):
            self._reset()

    def _files(self):
        with open_directory(self.workspace, str(self.folder), follow_links=False) as (fd, _):
            with os.scandir(fd) as entries:
                return sorted(e.name for e in islice(entries, 512)
                              if WITNESS.fullmatch(e.name) and e.is_file(follow_symlinks=False))

    def _digest(self, name):
        with open_file(self.workspace, str(self.folder / name), follow_links=False) as (stream, info):
            if not 0 < info.st_size <= WITNESS_LIMIT:
                return None
            key = info.st_dev, info.st_ino, info.st_size, info.st_ctime_ns
            cached = self.digests.get(name)
            if cached and cached[0] == key:
                return cached[1]
            data = stream.read(WITNESS_LIMIT + 1)
            if len(data) != info.st_size or os.fstat(stream.fileno()).st_ctime_ns != info.st_ctime_ns:
                return None
            digest = hashlib.sha256(data).hexdigest()
            self.digests[name] = key, digest
            return digest

    def snapshot(self, job=None, metadata=None, *, witness_name=None):
        metadata = metadata or {}
        # Explicit witness lookups start from fresh on-disk evidence. UI polls
        # can incrementally catch up and never confer export authority themselves.
        self._poll(INDEX_BYTES if witness_name is not None else POLL_BYTES)
        summary = receipt(self.workspace, self.folder / "run-summary.json")
        proposal = baseline = target = paid = note = None
        sidecar = foreground = promoted = initial = None
        candidates, proofs, claims = [], [], {}
        sidecar_proofs = {}
        for _, event in sorted((*self.history, *self.recent, *self.status.values())):
            kind = event.get("event")
            if kind == "proposal":
                paid = _number(event.get("paid_s"))
                proposal = dict(score=_number(event.get("score")), profile_sha=_text(event.get("profile_sha")),
                                paid_s=paid)
            elif kind == "resume" and isinstance(event.get("baseline"), dict):
                row = event["baseline"]
                paid = _number(row.get("paid_s"))
                baseline = dict(_proof(row), proof_paid_s=_number(row.get("proof_paid_s")), paid_s=paid)
                target = _number(event.get("target_ms"))
                initial = baseline
                claims.clear()
            elif kind == "candidate":
                foreground = None
                target, paid = _number(event.get("target_ms")), _number(event.get("paid_s"))
                candidates.append(dict(_proof(event.get("verified")), target_ms=target, paid_s=paid,
                                       cut_ms=_number(event.get("cut_ms")), solver=_text(event.get("solver")),
                                       iterations=_number(event.get("iterations")), refused=_text(event.get("refused")),
                                       last_defect=_number(event.get("last_defect"))))
                if isinstance(event.get("verified"), dict):
                    initial = initial or candidates[-1]
                    claims.clear()
            elif kind in PROOF_EVENTS:
                proofs.append(dict(_proof(event), paid_s=_number(event.get("paid_s")),
                                   kind=kind, target_ms=_number(event.get("target_ms"))))
                initial = initial or proofs[-1]
                if kind == "verified_direct_sidecar":
                    row = proofs[-1]
                    sidecar_proofs[row["witness"], row["witness_sha"]] = row
                if kind == "verified_speed":
                    claims.clear()
                elif kind == "verified_distributed_margin":
                    claims.update(dict.fromkeys(_sectors(event.get("sectors")), _text(event.get("witness"))))
            elif kind in ("direct_attempt_start", "direct_attempt_progress"):
                foreground = dict(target_ms=_number(event.get("target_ms")),
                                  stage=_text(event.get("stage")))
            elif kind in ("direct_sidecar_start", "direct_sidecar_stage", "direct_sidecar_progress", "direct_sidecar_terminal"):
                sidecar = dict(target_ms=_number(event.get("target_ms")), stage=_text(event.get("stage")),
                               active=kind != "direct_sidecar_terminal")
            elif kind == "direct_sidecar_promoted":
                row = _proof(event)
                earlier = sidecar_proofs.get((row["witness"], row["witness_sha"]))
                if earlier and all(row[k] == earlier[k] for k in ("lap_s", "extra_mm")):
                    promoted = earlier
            elif kind == "phase":
                note = dict(phase=_text(event.get("phase")), reason=_text(event.get("reason")))
            elif kind == "search_redirect":
                note = dict(phase="redirect", reason=_text(event.get("reason")))
            elif kind == "complete" and not summary:
                summary = event

        try:
            names = self._files()
        except (ApiError, OSError):
            names = []
        if witness_name is not None:
            # One archive's digest cannot affect another's verification.
            # Keep the same bounded directory admission and log checks.
            names = [name for name in names if name == witness_name]
        else:
            self.digests = {name: self.digests[name] for name in names if name in self.digests}
        files = {}
        for name in names:
            try:
                digest = self._digest(name)
            except (ApiError, OSError):
                continue
            files[name] = dict(witness=name, witness_sha=digest, verified=False)
        for row in ([baseline] if baseline else []) + candidates + proofs:
            entry = files.get(row.get("witness"))
            clearance = row.pop("clearance")
            row["verified"] = bool(entry and entry["witness_sha"] and row["witness_sha"] == entry["witness_sha"]
                                   and (row["lap_s"] or 0) > 0 and row["extra_mm"] is not None)
            if row["verified"]:
                entry.update(verified=True, lap_s=row["lap_s"], extra_mm=row["extra_mm"], clearance=clearance,
                             widest_sectors=[s for s, name in sorted(claims.items()) if name == row["witness"]])
        best = min((f for f in files.values() if f["verified"]), key=lambda f: (round(f["lap_s"] * 1000), -f["extra_mm"]), default=None)
        state = job["state"] if job else None
        wins = [row for row in proofs if row["verified"]]
        if promoted and not promoted["verified"]:
            promoted = None
        if initial:
            initial = files[initial["witness"]] if initial["verified"] else None
        stop = _text(summary.get("stop"))
        if stop:
            phase = {"search error": "failed", "user interrupted": "stopped"}.get(stop, "finished")
        elif state in ACTIVE:
            phase = "searching" if proposal or baseline or candidates else "starting"
        elif state == "failed":
            phase = "failed"
        elif state:
            phase = "stopped"
        else:
            phase = "unknown"  # A CLI directory alone cannot establish process liveness.
        return dict(phase=phase, job_id=job["id"] if job else None, job_state=state,
                    elapsed_s=_elapsed(job, _number(summary.get("paid_s")) if stop else paid),
                    budget_s=_number(summary.get("budget_s")) or _number(metadata.get("budget_s")),
                    workers=_number(summary.get("workers")) or _number(metadata.get("workers")),
                    map_id=_text(metadata.get("map_id")), map_sha256=_text(metadata.get("map_sha256")),
                    direction=_text(metadata.get("direction")), resume_source=_text(metadata.get("resume_source")),
                    note=note, logged_at=self.logged, log_limited=self.history_limited or self.size > INDEX_BYTES or self.backlog, log_backlog=self.backlog,
                    foreground=foreground, sidecar=sidecar,
                    initial=initial, promoted=promoted, proof_updates=wins,
                    proposal=proposal, baseline=baseline, candidates=candidates, best=best,
                    last_target_ms=_number(summary.get("last_target_ms")) if stop else target,
                    stop=stop, failure=_text(summary.get("failure")), witnesses=list(files.values()))
