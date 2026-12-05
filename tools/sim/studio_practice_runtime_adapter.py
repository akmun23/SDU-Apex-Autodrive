"""Small, disarmed local Unity Practice adapter: storage + recording admission.

No subprocess, Docker RPC, bridge start, or authority to run Unity in this
module. A future owned local executor provides the observed run, stages its
closed recorder's output into that run, and consumes the held SQLite fd.
"""
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import pwd
import re
import stat

import yaml


ACCOUNT_STORAGE = (".local", "share", "sdu-apex-raceline-studio", "practice-runs")
RECORDING_DIR = "recording"
RECORDING_NAME = "recording_0.db3"
METADATA_NAME = "metadata.yaml"
STORAGE = "sqlite3"
GUEST_RECORDING = "/tmp/sdu-studio-practice/recording"
MAX_METADATA_BYTES = 64 * 1024
MAX_BAG_BYTES = 1024 * 1024 * 1024
SQLITE_MAGIC = b"SQLite format 3\x00"
_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW
_FILE_FLAGS = os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC | os.O_NOFOLLOW
_RECORDER_TOPICS = (
    "/autodrive/roboracer_1/lap_count",
    "/autodrive/roboracer_1/last_lap_time",
    "/autodrive/roboracer_1/collision_count",
    "/odom",
    "/current_map_pose",
    "/mpc/diagnostics",
    "/mpc/drive_command",
    "/actuators/drive_command",
)


class PracticeArtifactError(ValueError):
    """Invalid or incomplete Practice input/recording, never a successful run."""


def _check(actual, message):
    if not actual:
        raise PracticeArtifactError(message)


def _hex(value, size):
    return type(value) is str and re.fullmatch(r"[a-f0-9]{" + str(size) + r"}", value) is not None


def _positive(value):
    return type(value) is int and value > 0


def _json_bytes(value):
    return (json.dumps(value, allow_nan=False, ensure_ascii=True,
                       separators=(",", ":"), sort_keys=True) + "\n").encode()


def _same_inode(a, b):
    return (a.st_dev, a.st_ino) == (b.st_dev, b.st_ino)


def _file_identity(st):
    return (st.st_dev, st.st_ino, st.st_size, st.st_ctime_ns, st.st_mtime_ns, st.st_nlink)


@dataclass(frozen=True, slots=True)
class RuntimeInputManifest:
    run_id: str
    reference_sha256: str
    witness_sha256: str
    map_pgm_sha256: str
    map_yaml_sha256: str
    controller_image_id: str
    unity_image_id: str
    runtime_sha256: str


_INPUT_KEYS = set(RuntimeInputManifest.__dataclass_fields__)


def admit_input_manifest(raw, *, expected_sha256):
    """Check exact canonical bytes expected out-of-band by reviewed local worker.

    This proves byte binding, not that the expected digest is trusted, that
    staged files match, or that any runtime/Unity action is authorized.
    """
    _check(type(raw) is bytes and 0 < len(raw) <= 8192 and _hex(expected_sha256, 64)
           and hashlib.sha256(raw).hexdigest() == expected_sha256,
           "Practice input manifest bytes do not match the reviewed pin")
    try:
        tree = json.loads(raw)
    except (UnicodeError, ValueError, RecursionError) as e:
        raise PracticeArtifactError("Invalid Practice input manifest JSON") from e
    _check(type(tree) is dict and set(tree) == _INPUT_KEYS | {"schema", "track"}
           and tree["schema"] == "sdu-studio-practice-input/v1" and tree["track"] == "practice"
           and _hex(tree["run_id"], 32)
           and all(_hex(tree[key], 64) for key in _INPUT_KEYS - {"run_id"}),
           "Invalid Practice input manifest schema or pin")
    _check(_json_bytes(tree) == raw, "Practice input manifest is not canonical")
    return RuntimeInputManifest(**{key: tree[key] for key in _INPUT_KEYS})


@dataclass(frozen=True, slots=True)
class RecorderCommand:
    """Closed in-container command and target, not a launch permission."""
    owned_controller_id: str

    def __post_init__(self):
        _check(_hex(self.owned_controller_id, 64), "Need exact returned controller container ID")

    @property
    def argv(self):
        return ("/opt/ros/humble/bin/ros2", "bag", "record", "--storage", STORAGE,
                "--output", GUEST_RECORDING, "--max-bag-size", "0",
                "--max-bag-duration", "0", "--compression-mode", "none",
                "--max-cache-size", "10485760", *_RECORDER_TOPICS)

    @property
    def execution_enabled(self):
        return False


def sqlite_recorder_command(owned_controller_id):
    """Bind the bag to this anchor only; the worker must separately prove it."""
    return RecorderCommand(owned_controller_id)


def _ensure_dir(st, uid, *, private):
    _check(stat.S_ISDIR(st.st_mode) and st.st_uid == uid and
           (stat.S_IMODE(st.st_mode) == 0o700 if private else not (st.st_mode & 0o022)),
           "Practice storage directory owner, type, or permissions changed")


def _subdirectory(stack, parent_fd, name, uid, *, create, private, exclusive=False):
    if create:
        try:
            os.mkdir(name, 0o700, dir_fd=parent_fd)
        except FileExistsError:
            if exclusive:
                raise PracticeArtifactError("Practice run ID already has local storage") from None
    opened = os.open(name, _DIR_FLAGS, dir_fd=parent_fd)
    stack.callback(os.close, opened)
    current = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    held = os.fstat(opened)
    _ensure_dir(held, uid, private=private)
    _check(_same_inode(current, held), "Practice storage directory changed while opening")
    return opened


@dataclass(frozen=True, slots=True)
class RunDirectory:
    run_id: str
    fd: int
    uid: int


@contextmanager
def default_practice_run(run_id, *, start=False):
    """Open one opaque app-owned run, with no GUI path chooser.

    start=True exclusively creates a fresh run; the default read path never
    creates a directory. No environment-supplied HOME, XDG override, repo folder
    or caller path can redirect launch output. The yielded dir fd is held until
    the invocation returns; do not cache it or expose it to UI data readers.
    """
    _check(_hex(run_id, 32) and type(start) is bool, "Invalid local Practice run selection")
    uid = os.getuid()
    _check(_positive(uid), "Refuse to use root's account as Studio storage")
    home = Path(pwd.getpwuid(uid).pw_dir)
    _check(home.is_absolute() and home != Path("/") and home.resolve(strict=True) == home,
           "Studio account home is not a canonical local directory")
    with ExitStack() as stack:
        parent_fd = os.open(home, _DIR_FLAGS)
        stack.callback(os.close, parent_fd)
        home_proof = os.fstat(parent_fd)
        _ensure_dir(home_proof, uid, private=False)
        _check(_same_inode(home.lstat(), home_proof), "Studio account home changed while opening")
        for idx, part in enumerate(ACCOUNT_STORAGE):
            parent_fd = _subdirectory(stack, parent_fd, part, uid,
                                      create=start, private=idx >= 2)
        child = _subdirectory(stack, parent_fd, run_id, uid, create=start,
                              private=True, exclusive=start)
        yield RunDirectory(run_id, child, uid)


@contextmanager
def reserve_practice_run(raw_input_manifest, *, expected_input_manifest_sha256):
    """Exclusive app-owned run reservation for the explicit Start action."""
    inputs = admit_input_manifest(raw_input_manifest, expected_sha256=expected_input_manifest_sha256)
    with default_practice_run(inputs.run_id, start=True) as owned_run:
        yield owned_run


class _StrictYamlLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        result = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            _check(type(key) is str and key not in result, "Invalid or duplicate ROS bag metadata key")
            result[key] = self.construct_object(value_node, deep=deep)
        return result


def _recording_metadata(raw):
    _check(type(raw) is bytes and 0 < len(raw) <= MAX_METADATA_BYTES,
           "Invalid metadata length")
    try:
        text = raw.decode("utf-8", errors="strict")
        for i, tok in enumerate(yaml.scan(text)):
            _check(i < 4096 and not isinstance(tok, (yaml.tokens.AliasToken, yaml.tokens.AnchorToken,
                                                     yaml.tokens.TagToken, yaml.tokens.DirectiveToken)),
                   "Unsupported ROS bag metadata syntax")
        depth = 0
        for event in yaml.parse(text):
            if isinstance(event, yaml.events.CollectionStartEvent):
                depth += 1
            elif isinstance(event, yaml.events.CollectionEndEvent):
                depth -= 1
            _check(depth <= 20, "ROS bag metadata is nested too deeply")
        top = yaml.load(text, Loader=_StrictYamlLoader)
    except (UnicodeError, yaml.YAMLError, RecursionError) as e:
        raise PracticeArtifactError("Invalid ROS bag metadata") from e
    info = top.get("rosbag2_bagfile_information") if type(top) is dict else None
    _check(type(info) is dict and info.get("storage_identifier") == STORAGE
           and type(info.get("relative_file_paths")) is list
           and info["relative_file_paths"] == [RECORDING_NAME],
           "Recorder metadata does not declare this single SQLite3 part")
    files = info.get("files")
    if files is not None:
        _check(type(files) is list and len(files) == 1 and type(files[0]) is dict
               and files[0].get("path") == RECORDING_NAME,
               "Recorder metadata file details disagree with the admitted SQLite3 part")
    messages = info.get("message_count")
    duration = info.get("duration")
    nanos = duration.get("nanoseconds") if type(duration) is dict else None
    _check(_positive(messages) and _positive(nanos), "Recording has no finalized messages or duration")
    return messages, nanos


def _members_exact(fd):
    _check(set(os.listdir(fd)) == {METADATA_NAME, RECORDING_NAME},
           "Recording metadata/part missing or unfinished WAL/SHM/journal/extra files present")


def _open_member(stack, dir_fd, name, uid, cap):
    fd = os.open(name, _FILE_FLAGS, dir_fd=dir_fd)
    stack.callback(os.close, fd)
    st = os.fstat(fd)
    _check(stat.S_ISREG(st.st_mode) and st.st_uid == uid and st.st_nlink == 1
           and not (st.st_mode & 0o022) and 0 < st.st_size <= cap
           and _same_inode(st, os.stat(name, dir_fd=dir_fd, follow_symlinks=False)),
           "Recorder output is not an owned, bounded regular file")
    return fd, st


def _check_unchanged(dir_fd, name, fd, initial):
    check = _file_identity(initial)
    _check(_file_identity(os.fstat(fd)) == check
           and _file_identity(os.stat(name, dir_fd=dir_fd, follow_symlinks=False)) == check,
           "Recorder file changed during inspection or read-only import")


def _recording_digest(fd, length):
    _check(os.pread(fd, len(SQLITE_MAGIC), 0) == SQLITE_MAGIC,
           "Declared recording is not SQLite3")
    result = hashlib.sha256()
    pos = 0
    while pos < length:
        chunk = os.pread(fd, min(2 << 20, length - pos), pos)
        _check(bool(chunk), "Recorder output shortened during read")
        pos += len(chunk)
        result.update(chunk)
    return result.hexdigest()


@dataclass(frozen=True, slots=True)
class CaptureReceipt:
    """Same-run byte evidence only; not a claim about actual run or timing."""
    run_id: str
    input_manifest_sha256: str
    reference_sha256: str
    witness_sha256: str
    recording_storage: str
    recording_name: str
    recording_sha256: str
    metadata_sha256: str
    size_bytes: int
    reported_messages: int
    reported_duration_ns: int

    def canonical_bytes(self):
        result = {k: getattr(self, k) for k in self.__dataclass_fields__}
        result.update(schema="sdu-studio-practice-capture-files/v1", evidence="files_only")
        return _json_bytes(result)


@dataclass(frozen=True, slots=True)
class HeldCapture:
    receipt: CaptureReceipt
    recording_fd: int


@contextmanager
def read_same_run_capture(raw_input_manifest, *, expected_input_manifest_sha256):
    """Verify one finalized capture in the app-owned directory and hold its fd.

    No directory creation, no materialization elsewhere, no bag execution and
    no success/Unity completion claim. Import via the existing read-only
    SQLite decoder while the fd is held; copy out the digest receipt only
    after the context exits successfully. The recorder exit and actual
    run identity require a separate trusted owned-executor receipt.
    """
    inputs = admit_input_manifest(raw_input_manifest, expected_sha256=expected_input_manifest_sha256)
    with default_practice_run(inputs.run_id) as run, ExitStack() as stack:
        dir_fd = _subdirectory(stack, run.fd, RECORDING_DIR, run.uid, create=False, private=True)
        initial_dir = os.fstat(dir_fd)
        _members_exact(dir_fd)
        meta_fd, meta_st = _open_member(stack, dir_fd, METADATA_NAME, run.uid, MAX_METADATA_BYTES)
        bag_fd, bag_st = _open_member(stack, dir_fd, RECORDING_NAME, run.uid, MAX_BAG_BYTES)
        raw_meta = os.pread(meta_fd, meta_st.st_size + 1, 0)
        _check(len(raw_meta) == meta_st.st_size, "Recorder metadata changed while reading")
        messages, duration = _recording_metadata(raw_meta)
        digest = _recording_digest(bag_fd, bag_st.st_size)
        def stable():
            _check(_same_inode(os.stat(RECORDING_DIR, dir_fd=run.fd, follow_symlinks=False), initial_dir),
                   "Recording directory was replaced")
            _members_exact(dir_fd)
            _check_unchanged(dir_fd, METADATA_NAME, meta_fd, meta_st)
            _check_unchanged(dir_fd, RECORDING_NAME, bag_fd, bag_st)
        stable()
        rec = CaptureReceipt(run.run_id, expected_input_manifest_sha256, inputs.reference_sha256,
                             inputs.witness_sha256, STORAGE, RECORDING_NAME, digest,
                             hashlib.sha256(raw_meta).hexdigest(), bag_st.st_size, messages, duration)
        yield HeldCapture(rec, bag_fd)
        stable()


def import_same_run_capture(raw_input_manifest, *, expected_input_manifest_sha256, decode_readonly):
    """Call the installed Studio read-only decoder on this held bag, not a path.

    The caller supplies its trusted in-process decoder interface
    (name, borrowed_fd). Only return its result and file receipt after the
    final stability check. This still does not attest a clean Unity trial.
    """
    with read_same_run_capture(raw_input_manifest,
                               expected_input_manifest_sha256=expected_input_manifest_sha256) as capture:
        data = decode_readonly(capture.receipt.recording_name, capture.recording_fd)
        receipt = capture.receipt
    return receipt, data
