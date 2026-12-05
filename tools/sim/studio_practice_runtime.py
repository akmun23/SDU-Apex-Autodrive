"""Pure planning and observation checks for a local Unity Practice trial.

No Docker adapter, filesystem access, subprocess, ROS, or live authorization.
The eventual trusted local collector must build observations from the selected
daemon and the actual held handles, not from request/GUI payloads.
"""
from dataclasses import dataclass
import re

PRACTICE_PLAYER = (
    "autodriveecosystem/autodrive_roboracer_sim"
    "@sha256:b4bbda41fdb1da7a2eadba4350ed3a0cb5020e7eb783454e78399ef5852dbd76"
)
PORT = 4567
MAX_PROOF_AGE_NS = 5_000_000_000


class PracticeRefused(ValueError):
    """The tentative plan or observation must not be used."""


def _check(test, reason):
    if not test:
        raise PracticeRefused(reason)


def _hex(value, size):
    return type(value) is str and re.fullmatch(r"[a-f0-9]{" + str(size) + r"}", value) is not None


def _same_text(value, expected):
    return type(value) is str and value == expected


def _same_text_tuple(value, expected):
    return (type(value) is tuple and len(value) == len(expected)
            and all(_same_text(v, e) for v, e in zip(value, expected, strict=True)))


def _positive(value):
    return type(value) is int and value > 0


def _identity(value):
    return (type(value) is tuple and len(value) == 2 and
            type(value[0]) is int and value[0] >= 0 and _positive(value[1]))


@dataclass(frozen=True, slots=True)
class PracticeRequest:
    run_id: str
    reference_sha256: str
    witness_sha256: str


@dataclass(frozen=True, slots=True)
class DaemonEvidence:
    uid: int
    peer_uid: int
    socket_path: str
    socket_identity: tuple[int, int]
    daemon_id: str
    rootless: bool


@dataclass(frozen=True, slots=True)
class GpuGrant:
    # Evidence names exactly one previously qualified local graphics GPU.
    uuid: str
    controller_capabilities: tuple[str, ...]
    unity_capabilities: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class QualifiedPracticeInputs:
    checkout_commit: str
    reference_sha256: str
    witness_sha256: str
    map_pgm_sha256: str
    map_yaml_sha256: str
    controller_image_id: str
    unity_image_id: str
    unity_repo_digest: str
    launch_contract_sha256: str
    bridge_source_sha256: str
    qualification_receipt_sha256: str
    daemon: DaemonEvidence
    gpu: GpuGrant


@dataclass(frozen=True, slots=True)
class TrialStatus:
    code: str
    run_id: str
    reference_sha256: str
    witness_sha256: str
    def __post_init__(self):
        _request(PracticeRequest(self.run_id, self.reference_sha256, self.witness_sha256))
        _check(type(self.code) is str and self.code in ("local_qualification_missing", "mock_plan_only"),
               "unsupported non-authoritative status")

    @property
    def live_launch_enabled(self):
        return False


@dataclass(frozen=True, slots=True)
class PracticePlan:
    request: PracticeRequest
    qualified: QualifiedPracticeInputs
    lease_id: str
    warmup_laps: int = 1
    scored_laps: int = 5

    @property
    def status(self):
        _validate_plan(self)
        return TrialStatus("mock_plan_only", self.request.run_id,
                           self.request.reference_sha256, self.request.witness_sha256)


def unqualified_status(request):
    _request(request)
    return TrialStatus("local_qualification_missing", request.run_id,
                       request.reference_sha256, request.witness_sha256)


def _request(request):
    _check(type(request) is PracticeRequest and _hex(request.run_id, 32)
           and _hex(request.reference_sha256, 64) and _hex(request.witness_sha256, 64),
           "invalid Practice request identity")


def _daemon(proof):
    _check(type(proof) is DaemonEvidence and _positive(proof.uid)
           and type(proof.peer_uid) is int and proof.peer_uid == proof.uid
           and _same_text(proof.socket_path, f"/run/user/{proof.uid}/docker.sock")
           and _identity(proof.socket_identity) and proof.rootless is True
           and type(proof.daemon_id) is str
           and re.fullmatch(r"[a-zA-Z0-9:_-]{1,128}", proof.daemon_id) is not None,
           "expected exact rootless local Unix daemon owner/identity")


def _gpu(grant):
    _check(type(grant) is GpuGrant and type(grant.uuid) is str
           and re.fullmatch(r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", grant.uuid) is not None
           and _same_text_tuple(grant.controller_capabilities, ("compute", "utility"))
           and any(_same_text_tuple(grant.unity_capabilities, caps) for caps in (
               ("graphics", "utility"), ("display", "graphics", "utility"))),
           "expected narrow qualified NVIDIA allocation")


def make_practice_plan(request, qualified, *, lease_id):
    """Validate identities and return a non-executable plan with no side effects."""
    _request(request)
    _check(type(qualified) is QualifiedPracticeInputs and _hex(qualified.checkout_commit, 40)
           and all(_hex(v, 64) for v in (
               qualified.reference_sha256, qualified.witness_sha256, qualified.map_pgm_sha256,
               qualified.map_yaml_sha256, qualified.controller_image_id, qualified.unity_image_id,
               qualified.launch_contract_sha256, qualified.bridge_source_sha256,
               qualified.qualification_receipt_sha256))
           and _same_text(qualified.unity_repo_digest, PRACTICE_PLAYER),
           "qualified Practice inputs/software identity missing")
    _check((request.reference_sha256, request.witness_sha256)
           == (qualified.reference_sha256, qualified.witness_sha256),
           "requested reference/witness is not the accepted Practice pair")
    _check(_hex(lease_id, 32) and lease_id != request.run_id, "missing separate private ownership token")
    _daemon(qualified.daemon)
    _gpu(qualified.gpu)
    return PracticePlan(request, qualified, lease_id)


def _validate_plan(plan):
    _check(type(plan) is PracticePlan
           and type(plan.warmup_laps) is int and plan.warmup_laps == 1
           and type(plan.scored_laps) is int and plan.scored_laps == 5,
           "expected structurally valid fixed Practice mock plan")
    make_practice_plan(plan.request, plan.qualified, lease_id=plan.lease_id)


@dataclass(frozen=True, slots=True)
class RoleEvidence:
    container_id: str
    lease_id: str
    image_id: str
    network_mode: str
    ipc_mode: str
    pid_mode: str
    running: bool
    privileged: bool
    cap_drop_all: bool
    no_new_privileges: bool
    ports_published: bool
    explicit_devices: tuple[str, ...]
    external_mounts: tuple[str, ...]
    guest_env_is_exact: bool
    gpu_driver: str
    gpu_device_ids: tuple[str, ...]
    gpu_request_entries: int
    gpu_request_count: int  # Raw DeviceRequest.Count: zero when DeviceIDs is explicit.
    gpu_options_empty: bool
    visible_gpu_uuids: tuple[str, ...]
    gpu_capabilities: tuple[str, ...]
    netns_identity: tuple[int, int]


@dataclass(frozen=True, slots=True)
class ListenerEvidence:
    owner_id: str
    process_identity: tuple[int, int]  # held PID and process start ticks
    bridge_source_sha256: str
    protocol: str
    address: str
    port: int


@dataclass(frozen=True, slots=True)
class TopologyEvidence:
    run_id: str
    daemon: DaemonEvidence
    observed_ns: int
    controller: RoleEvidence
    unity: RoleEvidence
    host_netns: tuple[int, int]
    namespace_container_ids: tuple[str, ...]
    interfaces: tuple[str, ...]
    loopback_up: bool
    ipv4_default_route: bool
    ipv6_default_route: bool
    host_forward_or_publish: bool
    # Collector supplies all TCP listener endpoints on PORT, not only matches.
    listeners: tuple[ListenerEvidence, ...]
    # None of Unity, recorder or race controller is activated by this gate.
    # A qualified in-anchor bridge-only phase is required first.
    loopback_probe_netns: tuple[int, int]
    loopback_probe_endpoint: tuple[str, int]
    unity_inert: bool
    recorder_target_container_id: str
    ros_localhost_only: bool


@dataclass(frozen=True, slots=True)
class TopologyObservation:
    run_id: str
    controller_id: str
    unity_id: str
    observed_ns: int

    @property
    def live_launch_enabled(self):
        return False


def _role(role, lease_id, image_id, mode, gpu_uuid, gpu_caps):
    _check(type(role) is RoleEvidence and _hex(role.container_id, 64)
           and _same_text(role.lease_id, lease_id) and _same_text(role.image_id, image_id)
           and _same_text(role.network_mode, mode)
           and _same_text(role.ipc_mode, "private") and _same_text(role.pid_mode, "private")
           and role.running is True and role.privileged is False
           and role.no_new_privileges is True and role.cap_drop_all is True
           and role.ports_published is False and _same_text_tuple(role.explicit_devices, ())
           and _same_text_tuple(role.external_mounts, ()) and role.guest_env_is_exact is True
           and _same_text(role.gpu_driver, "nvidia") and _same_text_tuple(role.gpu_device_ids, (gpu_uuid,))
           and type(role.gpu_request_entries) is int and role.gpu_request_entries == 1
           and type(role.gpu_request_count) is int and role.gpu_request_count == 0
           and role.gpu_options_empty is True and _same_text_tuple(role.visible_gpu_uuids, (gpu_uuid,))
           and _same_text_tuple(role.gpu_capabilities, gpu_caps)
           and _identity(role.netns_identity), "container ownership or host boundary mismatch")


def verify_topology(plan, proof, *, now_ns, owned_ids):
    """Accept an exact observation, never authorize live commands.

    Qualification identities, owned full IDs and clock are out-of-band trusted
    inputs from a future independently reviewed local worker.
    This validator cannot prove that a supplied observation really occurred.
    """
    _validate_plan(plan)
    _check(type(proof) is TopologyEvidence and _same_text(proof.run_id, plan.request.run_id),
           "foreign Practice run")
    _daemon(proof.daemon)
    _check(proof.daemon == plan.qualified.daemon, "daemon identity changed")
    _check(_positive(proof.observed_ns) and _positive(now_ns)
           and 0 <= now_ns - proof.observed_ns <= MAX_PROOF_AGE_NS,
           "stale or invalid topology observation")
    _check(type(owned_ids) is tuple and len(owned_ids) == 2
           and all(_hex(v, 64) for v in owned_ids) and owned_ids[0] != owned_ids[1]
           and type(proof.controller) is RoleEvidence and type(proof.unity) is RoleEvidence
           and _same_text(proof.controller.container_id, owned_ids[0])
           and _same_text(proof.unity.container_id, owned_ids[1]),
           "containers are not this worker's exact owned instances")
    qualified = plan.qualified
    _role(proof.controller, plan.lease_id, qualified.controller_image_id, "none",
          qualified.gpu.uuid, qualified.gpu.controller_capabilities)
    _role(proof.unity, plan.lease_id, qualified.unity_image_id, "container:" + owned_ids[0],
          qualified.gpu.uuid, qualified.gpu.unity_capabilities)
    _check(_identity(proof.host_netns)
           and proof.controller.netns_identity == proof.unity.netns_identity != proof.host_netns
           and _same_text_tuple(proof.namespace_container_ids, tuple(sorted(owned_ids)))
           and _same_text_tuple(proof.interfaces, ("lo",)) and proof.loopback_up is True
           and proof.ipv4_default_route is False and proof.ipv6_default_route is False
           and proof.host_forward_or_publish is False,
           "topology is not an exclusive loopback-only non-host namespace")
    _check(type(proof.listeners) is tuple and len(proof.listeners) == 1
           and type(proof.listeners[0]) is ListenerEvidence,
           "expected exactly one observed Practice bridge listener")
    listener = proof.listeners[0]
    _check(_same_text(listener.bridge_source_sha256, qualified.bridge_source_sha256)
           and _same_text(listener.owner_id, owned_ids[0])
           and _identity(listener.process_identity) and _positive(listener.process_identity[0])
           and _same_text(listener.protocol, "tcp4")
           and _same_text(listener.address, "127.0.0.1") and type(listener.port) is int and listener.port == PORT,
           "missing exact owned IPv4 loopback bridge")
    endpoint = proof.loopback_probe_endpoint
    _check(_identity(proof.loopback_probe_netns) and proof.loopback_probe_netns == proof.controller.netns_identity
           and type(endpoint) is tuple and len(endpoint) == 2 and _same_text(endpoint[0], "127.0.0.1")
           and type(endpoint[1]) is int and endpoint[1] == PORT,
           "expected successful loopback probe from the owned namespace")
    _check(proof.unity_inert is True and _same_text(proof.recorder_target_container_id, owned_ids[0])
           and proof.ros_localhost_only is True,
           "Unity must remain inert; recording and ROS must stay in the owned anchor")
    return TopologyObservation(plan.request.run_id, *owned_ids, proof.observed_ns)
