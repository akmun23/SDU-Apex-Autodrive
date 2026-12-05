"""Read-only, held local Docker transport for Studio Practice qualification.

Only versioned daemon-info and full immutable local image/owned-ID inspection.
No child process, ambient Docker CLI/context, mutation, reconnect, role startup,
or launch authority. Kept separate from the guarded file/recording adapter.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import http.client
import json
import math
import os
import re
import socket
import stat
import struct


API = "/v1.41"
MAX_RESPONSE = 2 * 1024 * 1024
MAX_CHUNKS = 8192
_UCRED = struct.Struct("3i")
_LABEL_PREFIX = "org.sdu-apex.studio."
_NNP = frozenset(("no-new-privileges", "no-new-privileges:true", "no-new-privileges=true"))


class LocalDockerRefused(ValueError):
    """No clean exact local Docker observation was available."""


def _check(actual, message):
    if not actual:
        raise LocalDockerRefused(message)


def _hex(value, size):
    return type(value) is str and re.fullmatch(r"[a-f0-9]{" + str(size) + r"}", value) is not None


def _positive(value):
    return type(value) is int and value > 0


def _uid(value):
    return type(value) is int and value >= 0


def _empty(value):
    return value is None or value == [] or value == {}


@dataclass(frozen=True, slots=True)
class LocalEndpointPin:
    # Established independently on the local PC; never from GUI/ambient env.
    uid: int
    socket_identity: tuple[int, int]
    peer_pid: int
    daemon_id: str


@dataclass(frozen=True, slots=True)
class OwnedRolePin:
    run_id: str
    lease_id: str
    role: str
    returned_id: str
    image_id: str  # lower-case bare config SHA256
    controller_id: str
    environment_sha256: str
    startup_sha256: str
    container_runtime: str
    gpu_uuid: str
    gpu_driver_capabilities: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class OwnedRoleInspection:
    role: str
    returned_id: str
    host_pid: int
    image_id: str

    @property
    def live_launch_enabled(self):
        return False


class _HeldHttp(http.client.HTTPConnection):
    def connect(self):
        raise LocalDockerRefused("Held Docker connection closed; no automatic reconnect")


def _pin_endpoint(pin):
    _check(type(pin) is LocalEndpointPin and _positive(pin.uid) and pin.uid == os.getuid()
           and _positive(pin.peer_pid) and type(pin.socket_identity) is tuple
           and len(pin.socket_identity) == 2 and _uid(pin.socket_identity[0])
           and _positive(pin.socket_identity[1])
           and type(pin.daemon_id) is str and re.fullmatch(r"[A-Za-z0-9:_-]{1,128}", pin.daemon_id),
           "Invalid independently pinned local Docker endpoint")
    # No supplied path, inherited DOCKER_HOST/CONTEXT or sudo fallback.
    return f"/run/user/{pin.uid}/docker.sock"


def _stat_socket(path, pin):
    current = os.lstat(path)
    _check(stat.S_ISSOCK(current.st_mode) and current.st_uid == pin.uid
           and (current.st_dev, current.st_ino) == pin.socket_identity,
           "Pinned rootless Docker socket path or inode changed")


def _same_peer(raw, pin):
    _check(raw.family == socket.AF_UNIX
           and _UCRED.unpack(raw.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, _UCRED.size))[:2]
           == (pin.peer_pid, pin.uid), "Held rootless Docker peer PID/UID changed")


def _role_pin(pin):
    _check(type(pin) is OwnedRolePin and _hex(pin.run_id, 32) and _hex(pin.lease_id, 32)
           and pin.lease_id != pin.run_id
           and type(pin.role) is str and pin.role in ("controller", "unity")
           and all(_hex(v, 64) for v in (pin.returned_id, pin.image_id, pin.controller_id,
                                            pin.environment_sha256, pin.startup_sha256))
           and type(pin.container_runtime) is str and pin.container_runtime in ("runc", "nvidia")
           and (pin.returned_id == pin.controller_id) == (pin.role == "controller")
           and type(pin.gpu_uuid) is str
           and re.fullmatch(r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", pin.gpu_uuid),
           "Invalid owned Studio role identity")
    capability_sets = ((("compute", "utility"),) if pin.role == "controller"
                       else (("graphics", "utility"), ("display", "graphics", "utility")))
    _check(type(pin.gpu_driver_capabilities) is tuple
           and all(type(x) is str for x in pin.gpu_driver_capabilities)
           and pin.gpu_driver_capabilities in capability_sets,
           "GPU capabilities not within the qualified role policy")


def _device_request(raw, pin):
    _check(type(raw) is list and len(raw) == 1 and type(raw[0]) is dict,
           "Need exactly one pinned NVIDIA request")
    request = raw[0]
    groups = request.get("Capabilities")
    expected = {"gpu", *pin.gpu_driver_capabilities}
    _check(request.get("Driver") == "nvidia" and type(request.get("Count")) is int
           and request["Count"] == 0 and request.get("DeviceIDs") == [pin.gpu_uuid]
           and _empty(request.get("Options")) and type(groups) is list and len(groups) == 1
           and type(groups[0]) is list and len(groups[0]) == len(expected)
           and all(type(x) is str for x in groups[0]) and set(groups[0]) == expected,
           "Role requested devices/capabilities outside its narrow NVIDIA pin")


def _environment(raw, pin):
    _check(type(raw) is list and all(type(v) is str and "=" in v for v in raw),
           "Missing pinned container environment")
    keys = [v.split("=", 1)[0] for v in raw]
    _check(len(set(keys)) == len(keys) and
           not set(keys) & {"DOCKER_CONTEXT", "DOCKER_HOST", "DOCKER_CONFIG", "SSH_AUTH_SOCK"},
           "Role includes ambient host connection settings")
    _check(pin.role != "controller" or "ROS_LOCALHOST_ONLY=1" in raw,
           "Controller ROS environment is not explicitly local-only")
    payload = json.dumps(sorted(raw), ensure_ascii=True, separators=(",", ":")).encode()
    _check(hashlib.sha256(payload).hexdigest() == pin.environment_sha256,
           "Container environment differs from reviewed source and literals")


def _startup(data, config, pin):
    path = data.get("Path")
    argv = (data.get("Args"), config.get("Entrypoint"), config.get("Cmd"))
    _check(type(path) is str and path.startswith("/") and "\x00" not in path
           and all(v is None or (type(v) is list and all(type(x) is str and "\x00" not in x for x in v))
                   for v in argv)
           and type(argv[0]) is list, "Invalid inspected startup executable or arguments")
    payload = json.dumps([path, *argv], ensure_ascii=True, separators=(",", ":")).encode()
    _check(hashlib.sha256(payload).hexdigest() == pin.startup_sha256,
           "Container startup executable/arguments differ from the reviewed image role")


def _role(data, pin):
    _check(data.get("Id") == pin.returned_id and data.get("Image") == "sha256:" + pin.image_id,
           "Docker returned foreign container or changed image")
    host, config, state = (data.get(key) for key in ("HostConfig", "Config", "State"))
    _check(all(type(obj) is dict for obj in (host, config, state)),
           "Docker role response lacks config and state")
    labels = config.get("Labels")
    pin_labels = {"run_id": pin.run_id, "lease": pin.lease_id, "role": pin.role}
    _check(type(labels) is dict and
           {k[len(_LABEL_PREFIX):]: v for k, v in labels.items() if k.startswith(_LABEL_PREFIX)}
           == pin_labels, "Docker role ownership labels changed")
    _environment(config.get("Env"), pin)
    _startup(data, config, pin)
    mode = "none" if pin.role == "controller" else "container:" + pin.controller_id
    _check(host.get("NetworkMode") == mode and host.get("IpcMode") == "private"
           and host.get("PidMode") == "" and host.get("UsernsMode") == "" and host.get("UTSMode") == ""
           and host.get("CgroupnsMode") in ("", "private") and host.get("Runtime") == pin.container_runtime
           and host.get("Privileged") is False
           and host.get("PublishAllPorts") is False and host.get("CapDrop") == ["ALL"]
           and _empty(host.get("CapAdd")) and host.get("AutoRemove") is False,
           "Docker role does not meet the isolated execution policy")
    restart = host.get("RestartPolicy")
    _check(type(restart) is dict and restart.get("Name") in ("", "no")
           and type(restart.get("MaximumRetryCount")) is int and restart["MaximumRetryCount"] == 0,
           "Role must not restart automatically")
    opts = host.get("SecurityOpt")
    _check(type(opts) is list and len(opts) == 1 and type(opts[0]) is str and opts[0] in _NNP,
           "Docker role lacks the exact no-new-privileges policy")
    _check(all(_empty(host.get(key)) for key in (
        "Binds", "Mounts", "VolumesFrom", "Devices", "DeviceCgroupRules", "PortBindings", "Links",
        "ExtraHosts", "Dns", "DnsOptions", "DnsSearch", "GroupAdd"))
           and data.get("Mounts") == [], "Docker role has a host mount, device map or network exposure")
    network = data.get("NetworkSettings")
    _check(type(network) is dict and "Ports" in network
           and (network["Ports"] is None or (type(network["Ports"]) is dict
                 and all(value is None or value == [] for value in network["Ports"].values()))),
           "Docker reports effective published ports")
    _device_request(host.get("DeviceRequests"), pin)
    _check(state.get("Running") is True and state.get("Status") == "running"
           and all(state.get(key) is False for key in ("Paused", "Restarting", "Dead", "OOMKilled"))
           and _positive(state.get("Pid")),
           "Exact owned role has no running process")
    return OwnedRoleInspection(pin.role, pin.returned_id, state["Pid"], pin.image_id)


def _read_chunks(response):
    """Bound a plain Docker Go-style chunk stream; no extensions/trailers."""
    body = bytearray()
    for _ in range(MAX_CHUNKS):
        line = response.fp.readline(64)
        _check(re.fullmatch(rb"[0-9a-fA-F]{1,6}\r\n", line) is not None,
               "Malformed Docker chunk size or extension")
        n = int(line[:-2], 16)
        if n == 0:
            _check(response.fp.read(2) == b"\r\n", "Docker chunk stream missing terminal CRLF")
            return bytes(body)
        _check(n <= MAX_RESPONSE - len(body), "Docker response exceeds size limit")
        chunk = response.fp.read(n)
        _check(len(chunk) == n and response.fp.read(2) == b"\r\n",
               "Truncated Docker chunk data or delimiter")
        body.extend(chunk)
    raise LocalDockerRefused("Too many Docker HTTP chunks")


def _read_response(response):
    h = response.headers
    _check(response.status == 200 and len(h.get_all("Content-Type", [])) == 1
           and h.get_content_type() == "application/json"
           and h.get_content_charset() in (None, "utf-8")
           and h.get_all("Content-Encoding", []) in ([], ["identity"]),
           "Unexpected local Docker response, no redirect or fallback")
    lengths = h.get_all("Content-Length", [])
    transfers = h.get_all("Transfer-Encoding", [])
    _check(not h.get_all("Trailer", []), "Docker HTTP trailers are not qualified")
    if transfers:
        _check(transfers == ["chunked"] and lengths == [] and response.chunked is True,
               "Docker transfer framing is mixed or unsupported")
        return _read_chunks(response)
    _check(len(lengths) == 1 and re.fullmatch(r"[1-9][0-9]{0,9}", lengths[0]) is not None
           and response.chunked is False, "Need one exact bounded Docker Content-Length")
    expected = int(lengths[0])
    _check(expected <= MAX_RESPONSE, "Docker response exceeds size limit")
    raw = response.read(expected)
    _check(type(raw) is bytes and len(raw) == expected, "Truncated Docker response body")
    return raw


def _json_object(raw):
    _check(type(raw) is bytes and 0 < len(raw) <= MAX_RESPONSE, "Unbounded local Docker response")
    def pairs(items):
        data = {}
        for k, v in items:
            k.encode("utf-8", "strict")
            _check(k not in data, "Duplicate key in Docker observation")
            data[k] = v
        return data
    def number(x):
        n = float(x)
        _check(math.isfinite(n), "Nonfinite Docker JSON number")
        return n
    def bad_constant(_):
        raise LocalDockerRefused("Nonstandard Docker JSON constant")
    try:
        value = json.loads(raw.decode("utf-8", "strict"), object_pairs_hook=pairs,
                           parse_float=number, parse_constant=bad_constant)
        pending = [value]
        while pending:
            item = pending.pop()
            if isinstance(item, str):
                item.encode("utf-8", "strict")
            elif isinstance(item, dict):
                pending.extend(item.values())
            elif isinstance(item, list):
                pending.extend(item)
    except (UnicodeError, ValueError, RecursionError) as e:
        raise LocalDockerRefused("Invalid local Docker response data") from e
    _check(type(value) is dict, "Unexpected local Docker response data")
    return value


class _LocalRuntimeReader:
    def __init__(self, http, raw, path, pin):
        self._http, self._raw, self._path, self._pin = http, raw, path, pin
        self._poisoned = False

    def _poison(self):
        if not self._poisoned:
            self._poisoned = True
            for held in (self._http, self._raw):
                try:
                    held.close()
                except OSError:
                    pass  # The first inspection failure remains visible.

    @contextmanager
    def _operation(self):
        _check(not self._poisoned, "Docker inspection session rejected; no further GET")
        try:
            yield
        except BaseException:
            self._poison()
            raise

    def _boundary(self):
        _check(not self._poisoned, "Docker inspection session rejected; no further GET")
        _stat_socket(self._path, self._pin)
        _same_peer(self._raw, self._pin)
        _check(self._http.sock is self._raw, "Docker API would reconnect outside the held socket")

    def _get(self, tail):
        with self._operation():
            _check(type(tail) is str and (tail == "/info" or re.fullmatch(
                r"/(?:images/sha256:[a-f0-9]{64}|containers/[a-f0-9]{64})/json", tail)),
                "Docker inspection endpoint not allowlisted")
            self._boundary()
            self._http.request("GET", API + tail, headers={"Accept": "application/json"})
            with self._http.getresponse() as response:
                raw = _read_response(response)
            self._boundary()
            return _json_object(raw)

    def _verify_daemon(self):
        with self._operation():
            info = self._get("/info")
            sec = info.get("SecurityOptions")
            _check(info.get("ID") == self._pin.daemon_id and type(sec) is list
                   and "name=rootless" in sec and info.get("OSType") == "linux",
                   "Unexpected or non-rootless local Docker daemon")

    def inspect_image(self, image_id):
        with self._operation():
            _check(_hex(image_id, 64), "Need a pinned local image ID, not a mutable name")
            found = self._get("/images/sha256:" + image_id + "/json")
            _check(found.get("Id") == "sha256:" + image_id, "Local image differs from the frozen pin")
            return image_id

    def inspect_owned_role(self, pin):
        with self._operation():
            _role_pin(pin)
            return _role(self._get("/containers/" + pin.returned_id + "/json"), pin)

@contextmanager
def hold_local_docker(pin):
    """Hold only a reviewed local Unix socket; no startup, pull, or auto-open."""
    path = _pin_endpoint(pin)
    _stat_socket(path, pin)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as raw:
        raw.settimeout(4.0)
        raw.connect(path)
        _stat_socket(path, pin)
        _same_peer(raw, pin)
        connection = _HeldHttp("localhost", timeout=4.0)
        connection.sock = raw  # request over this only; connect() always refuses
        try:
            reader = _LocalRuntimeReader(connection, raw, path, pin)
            reader._verify_daemon()
            yield reader
        finally:
            connection.close()
