"""Deterministic adapter tests: no Docker/ROS, no host files or directory writes."""
from contextlib import contextmanager
from dataclasses import replace
import hashlib
import json
import sqlite3
import stat
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import studio_practice_runtime_adapter as adapter


GOOD_ID = "a" * 32
GOOD_CONTAINER = "2" * 64
GOOD_META = b"""rosbag2_bagfile_information:
  version: 5
  storage_identifier: sqlite3
  relative_file_paths:
    - recording_0.db3
  message_count: 2
  duration:
    nanoseconds: 300000000
  topics_with_message_count:
    - topic_metadata:
        name: /odom
        type: nav_msgs/msg/Odometry
      message_count: 2
"""


def manifest_data(**updates):
    return dict(schema="sdu-studio-practice-input/v1", track="practice", run_id=GOOD_ID,
                reference_sha256="b" * 64, witness_sha256="c" * 64, map_pgm_sha256="d" * 64,
                map_yaml_sha256="e" * 64, controller_image_id="f" * 64,
                unity_image_id="1" * 64, runtime_sha256="3" * 64) | updates


def signed(data):
    raw = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode() + b"\n"
    return raw, hashlib.sha256(raw).hexdigest()


def proof(ino, data=b"", mode=stat.S_IFDIR | 0o700, uid=1000, nlink=1):
    return SimpleNamespace(st_dev=7, st_ino=ino, st_size=len(data), st_ctime_ns=13,
                           st_mtime_ns=14, st_nlink=nlink, st_uid=uid, st_mode=mode)


class SyntheticStorage:
    def __init__(self):
        self.open_calls, self.mkdir_calls, self.closed = [], [], []
        self.table = {"home": proof(100)}
        self.names = {"/canonical/home": "home"}
        self.data = {}
        self.next_fd = 20
        self.fds = {}

    def add(self, parent, leaf, kind=None, content=b"", *, st=None):
        fd_label = f"{parent}/{leaf}"
        default_mode = ((stat.S_IFREG | 0o600) if kind == "file" else (stat.S_IFDIR | 0o700))
        self.table[fd_label] = st or proof(len(self.table) + 200, content, mode=default_mode)
        self.names[parent, leaf] = fd_label
        self.data[fd_label] = content
        return fd_label

    def getuid(self):
        return 1000

    def open(self, name, flags, *, dir_fd=None):
        self.open_calls.append((str(name), flags, dir_fd))
        key = str(name) if dir_fd is None else (self.fds[dir_fd], name)
        if key not in self.names:
            raise FileNotFoundError(name)
        self.next_fd += 1
        self.fds[self.next_fd] = self.names[key]
        return self.next_fd

    def mkdir(self, name, mode, *, dir_fd):
        self.mkdir_calls.append((name, mode, dir_fd))
        parent = self.fds[dir_fd]
        if (parent, name) in self.names:
            raise FileExistsError(name)
        self.add(parent, name)

    def close(self, fd):
        self.closed.append(self.fds.pop(fd))

    def fstat(self, fd):
        return self.table[self.fds[fd]]

    def stat(self, name, *, dir_fd, follow_symlinks):
        assert follow_symlinks is False
        key = (self.fds[dir_fd], name)
        if key not in self.names:
            raise FileNotFoundError(name)
        return self.table[self.names[key]]

    def listdir(self, fd):
        parent = self.fds[fd]
        return [k[1] for k in self.names if type(k) is tuple and k[0] == parent]

    def pread(self, fd, n, offset):
        return self.data[self.fds[fd]][offset:offset+n]


class StubPath:
    def __init__(self, value):
        self.value = value
    def __str__(self):
        return self.value
    def __eq__(self, other):
        return self.value == other.value
    def is_absolute(self):
        return self.value.startswith("/")
    def resolve(self, strict):
        assert strict
        return self
    def lstat(self):
        return proof(100)


@contextmanager
def mock_fs(fake):
    with patch.object(adapter, "os", fake), patch.object(adapter, "Path", StubPath), \
         patch.object(adapter.pwd, "getpwuid", return_value=SimpleNamespace(pw_dir="/canonical/home")):
        yield


class PracticeAdapterTests(unittest.TestCase):
    def setUp(self):
        self.fs = SyntheticStorage()
        self.raw, self.pol = signed(manifest_data())
        with sqlite3.connect(":memory:") as db:
            db.execute("CREATE TABLE topics(id INTEGER, name TEXT, type TEXT, serialization_format TEXT)")
            db.execute("CREATE TABLE messages(id INTEGER, topic_id INTEGER, timestamp INTEGER, data BLOB)")
            db.execute("INSERT INTO topics VALUES(1, '/odom', 'nav_msgs/msg/Odometry', 'cdr')")
            db.executemany("INSERT INTO messages VALUES(?,1,?,?)", ((1,1,b"x"), (2,2,b"y")))
            self.sqlite = db.serialize()

    def fixture(self, meta=GOOD_META, bag=None):
        with mock_fs(self.fs), adapter.reserve_practice_run(self.raw, expected_input_manifest_sha256=self.pol) as run:
            self.anchor = self.fs.fds[run.fd]
            self.recording = self.fs.add(self.anchor, adapter.RECORDING_DIR)
            self.meta = self.fs.add(self.recording, adapter.METADATA_NAME, "file", meta)
            self.part = self.fs.add(self.recording, adapter.RECORDING_NAME, "file",
                                    self.sqlite if bag is None else bag)

    def test_digest_pinned_manifest_rejects_noncanonical_extra_or_wrong_track(self):
        m = adapter.admit_input_manifest(self.raw, expected_sha256=self.pol)
        self.assertEqual(m.run_id, GOOD_ID)
        for obj in (manifest_data(track="iros"), manifest_data(path="/tmp"), manifest_data(run_id="../run"),
                    manifest_data(reference_sha256="a"), manifest_data(runtime_sha256=True)):
            with self.subTest(obj=obj), self.assertRaises(adapter.PracticeArtifactError):
                b, d = signed(obj)
                adapter.admit_input_manifest(b, expected_sha256=d)
        duplicate = self.raw.replace(b'"track":"practice"', b'"track":"iros","track":"practice"')
        for b in (duplicate, self.raw + b"\n", self.raw.replace(b'":"', b'": "')):
            with self.subTest(b=b), self.assertRaises(adapter.PracticeArtifactError):
                adapter.admit_input_manifest(b, expected_sha256=hashlib.sha256(b).hexdigest())
        with self.assertRaises(adapter.PracticeArtifactError):
            adapter.admit_input_manifest(self.raw, expected_sha256="a" * 64)

    def test_passive_open_never_creates_default_and_start_is_exclusive(self):
        with mock_fs(self.fs):
            with self.assertRaises(FileNotFoundError):
                with adapter.default_practice_run(GOOD_ID):
                    self.fail("opening a missing run must not create it")
            self.assertEqual(self.fs.mkdir_calls, [])
            with self.assertRaises(adapter.PracticeArtifactError):
                with adapter.reserve_practice_run(self.raw, expected_input_manifest_sha256="7"*64):
                    self.fail("unadmitted run can reserve storage")
            self.assertEqual(self.fs.mkdir_calls, [])
            with adapter.default_practice_run(GOOD_ID, start=True) as run:
                self.assertIn(run.fd, self.fs.fds)
                self.assertEqual(run.run_id, GOOD_ID)
            self.assertEqual([x[0] for x in self.fs.mkdir_calls], [*adapter.ACCOUNT_STORAGE, GOOD_ID])
            self.assertTrue(all(x[1] == 0o700 for x in self.fs.mkdir_calls))
            count = len(self.fs.mkdir_calls)
            with adapter.default_practice_run(GOOD_ID):
                self.assertEqual(len(self.fs.mkdir_calls), count)
            with self.assertRaisesRegex(adapter.PracticeArtifactError, "already"):
                with adapter.default_practice_run(GOOD_ID, start=True):
                    self.fail("must not reuse the existing run")
            self.assertFalse(self.fs.fds)

    def test_root_unsafe_app_dir_path_and_group_write_refused(self):
        with mock_fs(self.fs), patch.object(self.fs, "getuid", return_value=0):
            with self.assertRaisesRegex(adapter.PracticeArtifactError, "root"):
                with adapter.default_practice_run(GOOD_ID, start=True):
                    self.fail("must refuse root")
        self.fixture()
        label = self.anchor.rsplit("/", 1)[0]
        self.fs.table[label] = proof(self.fs.table[label].st_ino, mode=stat.S_IFDIR | 0o770)
        with mock_fs(self.fs), self.assertRaises(adapter.PracticeArtifactError):
            with adapter.default_practice_run(GOOD_ID):
                self.fail("group-writable app storage accepted")
        with mock_fs(self.fs), self.assertRaises(adapter.PracticeArtifactError):
            with adapter.default_practice_run("../foreign"):
                self.fail("nonopaque id accepted")

    def test_closed_sqlite_recorder_argv_no_real_execution(self):
        cmd = adapter.sqlite_recorder_command(GOOD_CONTAINER)
        self.assertEqual(cmd.owned_controller_id, GOOD_CONTAINER)
        self.assertEqual(cmd.argv[:7], ("/opt/ros/humble/bin/ros2", "bag", "record", "--storage",
                                      "sqlite3", "--output", adapter.GUEST_RECORDING))
        self.assertIn("/odom", cmd.argv)
        self.assertIn(("--max-bag-size", "0"), list(zip(cmd.argv, cmd.argv[1:])))
        self.assertNotIn("--all", cmd.argv)
        self.assertNotIn("--regex", cmd.argv)
        self.assertFalse(cmd.execution_enabled)
        with self.assertRaises(TypeError):
            adapter.RecorderCommand(GOOD_CONTAINER, ("/bin/sh",))
        for ident in (None, "some-name", GOOD_CONTAINER[:12], "/tmp"):
            with self.subTest(ident=ident), self.assertRaises(adapter.PracticeArtifactError):
                adapter.sqlite_recorder_command(ident)

    def test_exact_recording_receipt_only_and_held_fd(self):
        self.fixture()
        count = len(self.fs.mkdir_calls)
        with mock_fs(self.fs), adapter.read_same_run_capture(self.raw, expected_input_manifest_sha256=self.pol) as cap:
            self.assertEqual(self.fs.fds[cap.recording_fd], self.part)
            self.assertEqual(cap.receipt.recording_storage, "sqlite3")
            self.assertEqual(cap.receipt.recording_sha256, hashlib.sha256(self.sqlite).hexdigest())
            self.assertEqual(cap.receipt.metadata_sha256, hashlib.sha256(GOOD_META).hexdigest())
            self.assertEqual(cap.receipt.input_manifest_sha256, self.pol)
            self.assertEqual(cap.receipt.reference_sha256, manifest_data()["reference_sha256"])
            self.assertEqual(cap.receipt.reported_messages, 2)
            self.assertEqual(json.loads(cap.receipt.canonical_bytes())["evidence"], "files_only")
        self.assertNotIn(cap.recording_fd, self.fs.fds)
        self.assertEqual(len(self.fs.mkdir_calls), count)
        foreign, pin = signed(manifest_data(run_id="e"*32))
        with mock_fs(self.fs), self.assertRaises(FileNotFoundError):
            with adapter.read_same_run_capture(foreign, expected_input_manifest_sha256=pin):
                self.fail("foreign run received our recorded bag")

    def test_refuse_sidecars_missing_part_links_changed_inode_or_non_sqlite(self):
        self.fixture()
        files = self.fs.names.copy()
        for extra in ("recording_0.db3-wal", "recording_0.db3-shm", "recording_0.db3-journal", "recording_1.db3"):
            self.fs.add(self.recording, extra, "file", b"unfinished")
            with mock_fs(self.fs), self.assertRaisesRegex(adapter.PracticeArtifactError, "unfinished"):
                with adapter.read_same_run_capture(self.raw, expected_input_manifest_sha256=self.pol):
                    self.fail("unfinished recording announced")
            self.fs.names = files.copy()
        bag_st = self.fs.table[self.part]
        self.fs.table[self.part] = proof(bag_st.st_ino, self.sqlite, stat.S_IFREG | 0o600, nlink=2)
        with mock_fs(self.fs), self.assertRaises(adapter.PracticeArtifactError):
            with adapter.read_same_run_capture(self.raw, expected_input_manifest_sha256=self.pol):
                self.fail("linked DB announced")
        self.fs.table[self.part] = bag_st
        with mock_fs(self.fs), self.assertRaisesRegex(adapter.PracticeArtifactError, "changed"):
            with adapter.read_same_run_capture(self.raw, expected_input_manifest_sha256=self.pol):
                self.fs.table[self.part] = proof(bag_st.st_ino + 1, self.sqlite, stat.S_IFREG | 0o600)
        self.fs.table[self.part] = bag_st
        self.fs.data[self.part] = b"\x00" + self.sqlite[1:]
        with mock_fs(self.fs), self.assertRaisesRegex(adapter.PracticeArtifactError, "not SQLite3"):
            with adapter.read_same_run_capture(self.raw, expected_input_manifest_sha256=self.pol):
                self.fail("other format under SQLite3 name accepted")
        self.fs.data[self.part] = self.sqlite
        del self.fs.names[self.recording, adapter.RECORDING_NAME]
        with mock_fs(self.fs), self.assertRaisesRegex(adapter.PracticeArtifactError, "missing"):
            with adapter.read_same_run_capture(self.raw, expected_input_manifest_sha256=self.pol):
                self.fail("missing DB announced")

    def test_reject_unfinalized_multipart_mismatch_and_untrusted_yaml(self):
        for other in (GOOD_META.replace(b"sqlite3", b"mcap"),
                      GOOD_META + b"  files:\n    - path: wrong.db3\n",
                      GOOD_META.replace(b"recording_0.db3", b"../recording_0.db3"),
                      GOOD_META.replace(b"- recording_0.db3", b"- recording_0.db3\n    - foo.db3"),
                      GOOD_META.replace(b"message_count: 2", b"message_count: 0", 1),
                      GOOD_META.replace(b"message_count: 2", b"message_count: 2\n  message_count: 3", 1),
                      GOOD_META.replace(b"message_count: 2", b"message_count: &note 2", 1),
                      GOOD_META.replace(b"nanoseconds: 300000000", b"nanoseconds: false")):
            with self.subTest(other=other), self.assertRaises(adapter.PracticeArtifactError):
                adapter._recording_metadata(other)


    def test_return_read_only_import_only_after_final_stability_check(self):
        self.fixture()
        def decode(name, fd):
            self.assertEqual(name, adapter.RECORDING_NAME)
            self.assertEqual(self.fs.fds[fd], self.part)
            return "visible samples"
        with mock_fs(self.fs):
            receipt, samples = adapter.import_same_run_capture(
                self.raw, expected_input_manifest_sha256=self.pol, decode_readonly=decode)
            self.assertEqual(samples, "visible samples")
            self.assertEqual(receipt.run_id, GOOD_ID)
        def unstable(name, fd):
            _ = decode(name, fd)
            self.fs.add(self.recording, "recording_0.db3-wal", "file", b"new")
            return "do not render"
        with mock_fs(self.fs), self.assertRaisesRegex(adapter.PracticeArtifactError, "unfinished"):
            adapter.import_same_run_capture(self.raw, expected_input_manifest_sha256=self.pol,
                                            decode_readonly=unstable)
