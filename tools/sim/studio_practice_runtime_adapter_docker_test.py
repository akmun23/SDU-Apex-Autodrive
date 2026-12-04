"""Fake HTTP and socket peers; no native daemon request or process."""
from contextlib import contextmanager
from dataclasses import replace
from email.message import Message
import hashlib
import http.client
import io
import json
import stat
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import studio_practice_runtime_adapter_docker as adapter


ROOT_UID, PEER_PID = 1000, 5678
SOCKET_ID = (4, 707)
CONTAINER_ID = "a" * 64
UNITY_ID = "d" * 64
IMG = "b" * 64
GPU_UUID = "GPU-12345678-9876-1234-aaaa-bbbbbbbbbbbb"
ENV = ["ROS_LOCALHOST_ONLY=1", "PATH=/usr/bin"]
ENV_SHA = hashlib.sha256(json.dumps(sorted(ENV), separators=(",", ":")).encode()).hexdigest()
ENV_PATH = "/run/user/1000/docker.sock"
STARTUP = ["/usr/bin/sleep", ["infinity"], ["/usr/bin/sleep"], ["infinity"]]
STARTUP_SHA = hashlib.sha256(json.dumps(STARTUP, separators=(",", ":")).encode()).hexdigest()


def observed_socket(mode=stat.S_IFSOCK|0o660, ino=SOCKET_ID[1]):
    return SimpleNamespace(st_mode=mode, st_uid=ROOT_UID, st_dev=SOCKET_ID[0], st_ino=ino)


def make_role(role):
    anchor = role == "controller"
    own = CONTAINER_ID if anchor else UNITY_ID
    return adapter.OwnedRolePin("1"*32, "2"*32, role, own, IMG, CONTAINER_ID,
                                ENV_SHA, STARTUP_SHA, "runc", GPU_UUID,
                                ("compute", "utility") if anchor else ("graphics", "utility"))


def role_response(pin):
    return dict(Id=pin.returned_id, Image="sha256:"+pin.image_id, Path=STARTUP[0],
                Args=STARTUP[1][:], NetworkSettings={"Ports":{"4567/tcp":None}},
                State=dict(Running=True, Status="running", Paused=False, Restarting=False,
                           Dead=False, OOMKilled=False, Pid=462),
                Config=dict(Env=ENV[:], Entrypoint=STARTUP[2][:], Cmd=STARTUP[3][:],
                            Labels={"org.sdu-apex.studio."+k:v for k,v in (
                    ("run_id", pin.run_id), ("lease", pin.lease_id), ("role", pin.role))}), Mounts=[],
                HostConfig=dict(NetworkMode="none" if pin.role == "controller" else "container:"+pin.controller_id,
                                IpcMode="private", PidMode="", UsernsMode="", UTSMode="",
                                CgroupnsMode="private", Runtime="runc", Privileged=False, PublishAllPorts=False,
                                CapDrop=["ALL"], CapAdd=None, AutoRemove=False, SecurityOpt=["no-new-privileges"],
                                RestartPolicy={"Name":"no", "MaximumRetryCount":0},
                                Binds=None, Devices=None, PortBindings={},
                                DeviceRequests=[dict(Driver="nvidia", Count=0, DeviceIDs=[pin.gpu_uuid],
                                                     Capabilities=[["gpu", *pin.gpu_driver_capabilities]], Options={})]))


class FakeSocket:
    family = adapter.socket.AF_UNIX
    def __init__(self):
        self.target = None
        self.closed = False
        self.uid = ROOT_UID
        self.pid = PEER_PID

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self.closed = True

    def settimeout(self, n):
        self.timeout = n

    def connect(self, target):
        self.target = target
        self.closed = False

    def getsockopt(self, level, what, size):
        assert level == adapter.socket.SOL_SOCKET and what == adapter.socket.SO_PEERCRED
        assert size == adapter._UCRED.size
        return adapter._UCRED.pack(self.pid, self.uid, self.uid)


class Response:
    def __init__(self, payload, status=200, typ="application/json"):
        self.status = status
        self.headers = Message()
        self.headers["Content-Type"] = typ
        self.payload = payload if type(payload) is bytes else json.dumps(payload).encode()
        self.headers["Content-Length"] = str(len(self.payload))
        self.chunked = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None

    def read(self, n):
        return self.payload[:n]


class FakeHttp:
    def __init__(self, responses):
        self.responses = responses
        self.requests = []
        self.sock = None
        self.current = None

    def request(self, method, uri, *, headers):
        assert self.sock is not None
        self.requests.append((method, uri))
        self.current = self.responses[uri]

    def getresponse(self):
        return self.current

    def close(self):
        self.sock = None


class LocalReadTests(unittest.TestCase):
    def setUp(self):
        self.pin = adapter.LocalEndpointPin(ROOT_UID, SOCKET_ID, PEER_PID, "approved-rootless-daemon")
        self.sock = FakeSocket()
        self.socket_sighting = observed_socket()
        self.roles = (make_role("controller"), make_role("unity"))
        self.http = FakeHttp({adapter.API+"/info": Response(
            dict(ID=self.pin.daemon_id, SecurityOptions=["name=seccomp,profile=builtin", "name=rootless"],
                 OSType="linux")),
            **{adapter.API+"/containers/"+p.returned_id+"/json": Response(role_response(p))
               for p in self.roles},
            adapter.API+"/images/sha256:"+IMG+"/json": Response(dict(Id="sha256:"+IMG))})

    @contextmanager
    def held(self, pin=None):
        def lstat(path):
            self.assertEqual(path, ENV_PATH)
            return self.socket_sighting
        with patch.object(adapter.os, "getuid", return_value=ROOT_UID), \
             patch.object(adapter.os, "lstat", side_effect=lstat), \
             patch.object(adapter.socket, "socket", return_value=self.sock) as make_socket, \
             patch.object(adapter, "_HeldHttp", return_value=self.http), \
             patch.dict(adapter.os.environ, {"DOCKER_HOST":"tcp://external:2375","DOCKER_CONTEXT":"recall"}, clear=False):
            self.make_socket = make_socket
            with adapter.hold_local_docker(self.pin if pin is None else pin) as reader:
                yield reader

    def test_exact_local_identity_rootless_roles_and_image_only(self):
        with self.held() as reader:
            self.assertEqual(reader.inspect_image(IMG), IMG)
            for role in self.roles:
                result = reader.inspect_owned_role(role)
                self.assertEqual(result.returned_id, role.returned_id)
                self.assertEqual(result.host_pid, 462)
                self.assertFalse(result.live_launch_enabled)
            with self.assertRaises(adapter.LocalDockerRefused):
                reader.inspect_image("latest")
            with self.assertRaises(adapter.LocalDockerRefused):
                reader.inspect_owned_role(replace(self.roles[0], returned_id=CONTAINER_ID[:12]))
            with self.assertRaises(adapter.LocalDockerRefused):
                reader._get("/containers/json")
        self.assertEqual(self.sock.target, ENV_PATH)
        self.assertTrue(self.sock.closed)
        self.make_socket.assert_called_once_with(adapter.socket.AF_UNIX, adapter.socket.SOCK_STREAM)
        self.assertEqual(len(self.http.requests), 4)
        self.assertTrue(all(method == "GET" for method, _ in self.http.requests))

    def test_path_socket_swap_symlink_or_peer_change_no_context_fallback(self):
        for suspicious in (observed_socket(mode=stat.S_IFLNK|0o777),
                           observed_socket(ino=SOCKET_ID[1]+1)):
            self.socket_sighting = suspicious
            with self.subTest(suspicious=suspicious), self.assertRaises(adapter.LocalDockerRefused):
                with self.held():
                    self.fail("filesystem alias admitted")
            self.make_socket.assert_not_called()
        self.socket_sighting = observed_socket()
        self.sock.uid = ROOT_UID + 1
        with self.assertRaisesRegex(adapter.LocalDockerRefused, "peer"):
            with self.held():
                self.fail("peer replacement accepted")
        self.sock.uid = ROOT_UID
        with self.held() as reader:
            initial = list(self.http.requests)
            self.socket_sighting = observed_socket(ino=SOCKET_ID[1]+1)
            with self.assertRaisesRegex(adapter.LocalDockerRefused, "inode changed"):
                reader.inspect_image(IMG)
            self.socket_sighting = observed_socket()
            with self.assertRaisesRegex(adapter.LocalDockerRefused, "no further GET"):
                reader.inspect_image(IMG)
            self.assertEqual(initial, self.http.requests)
            self.assertTrue(self.sock.closed)

    def test_swap_during_response_and_connection_reuse_refuse(self):
        with self.held() as reader:
            endpoint = adapter.API+"/images/sha256:"+IMG+"/json"
            response = self.http.responses[endpoint]
            read = response.read
            def swap(n):
                self.socket_sighting = observed_socket(ino=SOCKET_ID[1]+1)
                return read(n)
            with patch.object(response, "read", side_effect=swap), \
                 self.assertRaisesRegex(adapter.LocalDockerRefused, "inode changed"):
                reader.inspect_image(IMG)
            self.socket_sighting = observed_socket()
            with self.assertRaisesRegex(adapter.LocalDockerRefused, "no further GET"):
                reader.inspect_image(IMG)
        with self.held() as reader:
            self.http.sock = None  # Peer's HTTP sent a connection close.
            with self.assertRaisesRegex(adapter.LocalDockerRefused, "reconnect"):
                reader.inspect_image(IMG)
        with self.assertRaisesRegex(adapter.LocalDockerRefused, "no automatic reconnect"):
            adapter._HeldHttp("localhost").connect()

    def test_no_different_daemon_redirect_duplicate_or_unbounded_response(self):
        uri = adapter.API+"/info"
        for bad in (Response(dict(ID=self.pin.daemon_id, SecurityOptions=[], OSType="linux")),
                    Response(dict(ID="changed", SecurityOptions=["name=rootless"], OSType="linux")),
                    Response({}, status=302), Response(b"{}", typ="text/plain"),
                    Response(b'{"ID":"foo","ID":"bar"}'),
                    Response(b"z" * (adapter.MAX_RESPONSE + 1))):
            self.http.responses[uri] = bad
            with self.subTest(bad=bad), self.assertRaises(adapter.LocalDockerRefused):
                with self.held():
                    self.fail("unverified local daemon admitted")

    def test_role_refuses_configuration_before_any_further_request(self):
        role = self.roles[1]
        uri = adapter.API+"/containers/"+role.returned_id+"/json"
        alterations = []
        for changes in (
            {"NetworkMode":"host"}, {"NetworkMode":"container:"+CONTAINER_ID[:12]},
            {"IpcMode":"host"}, {"PidMode":"host"}, {"UsernsMode":"host"}, {"UTSMode":"host"},
            {"CgroupnsMode":"host"}, {"Runtime":"runsc"},
            {"Privileged":True}, {"PublishAllPorts":True},
            {"Binds":["/tmp:/tmp"]}, {"SecurityOpt":[]}, {"CapAdd":["SYS_ADMIN"]},
            {"RestartPolicy":{"Name":"always","MaximumRetryCount":0}},
            {"PortBindings":{"4567/tcp": [{"HostPort":"4567"}]}},
        ):
            alterations.append(lambda d, changes=changes: d["HostConfig"].update(**changes))
        alterations.extend((
            lambda d: d["Config"]["Env"].append("DOCKER_HOST=tcp://external"),
            lambda d: d["Config"]["Labels"].update({"org.sdu-apex.studio.lease":"elsewhere"}),
            lambda d: d.update(Image="sha256:"+"2"*64),
            lambda d: d["Config"].update(Entrypoint=["/bin/another"]),
            lambda d: d.update(Args=["different"]),
            lambda d: d["HostConfig"]["DeviceRequests"][0].update(Count=-1),
            lambda d: d["State"].update(Pid=True),
            lambda d: d["State"].update(Paused=True),
            lambda d: d["State"].update(Restarting=True),
            lambda d: d["State"].update(Status="paused"),
            lambda d: d["NetworkSettings"].update(Ports={"4567/tcp":[{"HostIp":"0.0.0.0","HostPort":"4567"}]}),
            lambda d: d.update(Mounts=[{"Source":"/dev"}]),
        ))
        for bad in alterations:
            changed = role_response(role)
            bad(changed)
            self.http.responses[uri] = Response(changed)
            with self.subTest(changed=changed), self.held() as reader:
                with self.assertRaises(adapter.LocalDockerRefused):
                    reader.inspect_owned_role(role)
                requested = list(self.http.requests)
                self.http.responses[uri] = Response(role_response(role))
                with self.assertRaisesRegex(adapter.LocalDockerRefused, "no further GET"):
                    reader.inspect_owned_role(role)
                self.assertEqual(requested, self.http.requests)
                self.assertTrue(self.sock.closed)

    def test_real_http_parser_framing_positive_and_corrupted_same_session(self):
        body = json.dumps({"Id":"sha256:"+IMG}).encode()
        endpoint = adapter.API+"/images/sha256:"+IMG+"/json"
        def wire(headers, contents):
            raw = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n" + headers + b"\r\n" + contents
            peer = SimpleNamespace(makefile=lambda *_: io.BytesIO(raw))
            response = http.client.HTTPResponse(peer)
            response.begin()
            return response
        def chunk(chunk):
            return f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n"
        chunks = chunk(body[:7]) + chunk(body[7:]) + b"0\r\n\r\n"
        cl = b"Content-Length: " + str(len(body)).encode() + b"\r\n"
        te = b"Transfer-Encoding: chunked\r\n"
        for headers, contents in ((cl, body), (te, chunks)):
            self.http.responses[endpoint] = wire(headers, contents)
            with self.held() as reader:
                self.assertEqual(reader.inspect_image(IMG), IMG)
        invalid = (
            (b"Content-Length: " + str(len(body)+100).encode() + b"\r\n", body),
            (cl + b"Content-Length: 1\r\n", body),
            (cl + cl, body),
            (cl + b"Transfer-Encoding: gzip\r\n", body),
            (cl + te, chunks), (te + te, chunks),
            (b"Content-Length: 00" + str(len(body)).encode() + b"\r\n", body),
            (b"", body), (te, chunks[:-2]), (te, chunks[:-5]),
            (te, chunks[:-2] + b"X-Unqualified: trailer\r\n\r\n"),
            (te+b"Trailer: Abc\r\n", chunks),
            (te, b"9;ext=1\r\n" + body + b"\r\n0\r\n\r\n"),
            (te, b"ffff\r\n" + body + b"\r\n0\r\n\r\n"),
        )
        for h, data in invalid:
            self.http.responses[endpoint] = wire(h, data)
            with self.subTest(h=h, data=data), self.held() as reader:
                with self.assertRaises(adapter.LocalDockerRefused):
                    reader.inspect_image(IMG)
                requested = list(self.http.requests)
                self.http.responses[endpoint] = wire(cl, body)
                with self.assertRaisesRegex(adapter.LocalDockerRefused, "no further GET"):
                    reader.inspect_image(IMG)
                self.assertEqual(requested, self.http.requests)

    def test_utf8_finite_unknown_values_and_foreign_image_poison_session(self):
        endpoint = adapter.API+"/images/sha256:"+IMG+"/json"
        good = b'{"Id":"sha256:' + IMG.encode() + b'"}'
        for invalid in (
            good.decode().encode("utf-16"),
            good[:-1] + b',"foo":NaN}',
            good[:-1] + b',"foo":Infinity}',
            good[:-1] + b',"foo":1e309}',
            good[:-1] + b',"foo":"\\ud800"}',
            b"\xef\xbb\xbf" + good,
            good.replace(IMG.encode(), b"4"*64),
        ):
            self.http.responses[endpoint] = Response(invalid)
            with self.subTest(invalid=invalid), self.held() as reader:
                with self.assertRaises(adapter.LocalDockerRefused):
                    reader.inspect_image(IMG)
                requested = list(self.http.requests)
                self.http.responses[endpoint] = Response(good)
                with self.assertRaisesRegex(adapter.LocalDockerRefused, "no further GET"):
                    reader.inspect_image(IMG)
                self.assertEqual(requested, self.http.requests)


    def test_transport_failure_permanently_closes_session(self):
        with self.held() as reader:
            with patch.object(self.http, "getresponse", side_effect=OSError("lost held peer")):
                with self.assertRaisesRegex(OSError, "lost held peer"):
                    reader.inspect_image(IMG)
            requested = list(self.http.requests)
            with self.assertRaisesRegex(adapter.LocalDockerRefused, "no further GET"):
                reader.inspect_image(IMG)
            self.assertEqual(requested, self.http.requests)
            self.assertTrue(self.sock.closed)
