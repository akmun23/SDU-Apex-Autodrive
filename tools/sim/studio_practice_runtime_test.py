"""Pure mock observations; never runs a daemon, container or simulator."""
from dataclasses import replace
import unittest

from studio_practice_runtime import (
    DaemonEvidence, GpuGrant, ListenerEvidence, MAX_PROOF_AGE_NS, PORT,
    PRACTICE_PLAYER, PracticePlan, PracticeRefused, PracticeRequest, QualifiedPracticeInputs,
    RoleEvidence, TopologyEvidence, TopologyObservation, TrialStatus, make_practice_plan, unqualified_status,
    verify_topology,
)


class PracticeRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.request = PracticeRequest("a" * 32, "b" * 64, "c" * 64)
        self.daemon = DaemonEvidence(1000, 1000, "/run/user/1000/docker.sock", (1, 200), "TEST123", True)
        self.gpu = GpuGrant("GPU-01234567-0123-4567-89ab-0123456789ab",
                            ("compute", "utility"), ("display", "graphics", "utility"))
        self.qualified = QualifiedPracticeInputs(
            "d" * 40, "b" * 64, "c" * 64, "c" * 64, "d" * 64,
            "e" * 64, "f" * 64, PRACTICE_PLAYER, "1" * 64, "6" * 64, "2" * 64,
            self.daemon, self.gpu,
        )
        self.plan = make_practice_plan(self.request, self.qualified, lease_id="3" * 32)
        self.ids = ("4" * 64, "5" * 64)
        self.ns = (4, 1212)
        controller = RoleEvidence(
            self.ids[0], self.plan.lease_id, self.qualified.controller_image_id, "none",
            "private", "private", True, False, True, True, False,
            (), (), True, "nvidia", (self.gpu.uuid,), 1, 0, True, (self.gpu.uuid,),
            self.gpu.controller_capabilities, self.ns,
        )
        unity = replace(controller, container_id=self.ids[1],
                        image_id=self.qualified.unity_image_id,
                        network_mode="container:" + self.ids[0],
                        gpu_capabilities=self.gpu.unity_capabilities)
        self.listener = ListenerEvidence(self.ids[0], (44, 5000),
                    self.qualified.bridge_source_sha256, "tcp4", "127.0.0.1", PORT)
        self.proof = TopologyEvidence(
            self.request.run_id, self.daemon, 1000, controller, unity, (4, 1),
            self.ids, ("lo",), True, False, False, False, (self.listener,),
            self.ns, ("127.0.0.1", PORT), True, self.ids[0], True,
        )

    def verify(self, p=None, *, ids=None, now=2000, plan=None):
        return verify_topology(self.plan if plan is None else plan,
                               self.proof if p is None else p,
                               now_ns=now, owned_ids=self.ids if ids is None else ids)

    def test_exact_plan_and_observation_never_enable_launch(self):
        self.assertEqual(unqualified_status(self.request).code, "local_qualification_missing")
        self.assertFalse(unqualified_status(self.request).live_launch_enabled)
        self.assertEqual(self.plan.status.code, "mock_plan_only")
        self.assertFalse(self.plan.status.live_launch_enabled)
        self.assertEqual((self.plan.warmup_laps, self.plan.scored_laps), (1, 5))
        observed = self.verify()
        self.assertEqual((observed.controller_id, observed.unity_id), self.ids)
        self.assertFalse(observed.live_launch_enabled)

    def test_requested_artifact_and_policy_cannot_be_substituted(self):
        for value in (replace(self.request, run_id="../some-run"),
                      replace(self.request, reference_sha256="7" * 64),
                      replace(self.request, witness_sha256="7" * 64)):
            with self.subTest(value=value), self.assertRaises(PracticeRefused):
                make_practice_plan(value, self.qualified, lease_id="3" * 32)
        with self.assertRaises(PracticeRefused):
            self.verify(plan=replace(self.plan, scored_laps=10))
        with self.assertRaises(PracticeRefused):
            make_practice_plan(self.request, self.qualified, lease_id=self.request.run_id)
        with self.assertRaises(PracticeRefused):
            make_practice_plan(self.request, replace(self.qualified, unity_repo_digest="remote:latest"),
                               lease_id="3" * 32)

    def test_private_daemon_observation_not_remote_or_reused(self):
        for daemon in (replace(self.daemon, socket_path="tcp://127.0.0.1"),
                       replace(self.daemon, socket_identity=(1, 201)),
                       replace(self.daemon, daemon_id="OTHER"),
                       replace(self.daemon, peer_uid=0), replace(self.daemon, rootless=False)):
            with self.subTest(daemon=daemon), self.assertRaises(PracticeRefused):
                self.verify(replace(self.proof, daemon=daemon))
        for now in (999, 1001 + MAX_PROOF_AGE_NS):
            with self.subTest(now=now), self.assertRaises(PracticeRefused):
                self.verify(now=now)

    def test_unqualified_or_broad_devices_cannot_pass(self):
        for gpu in (replace(self.gpu, uuid="all"),
                    replace(self.gpu, controller_capabilities=("all",)),
                    replace(self.gpu, unity_capabilities=("video", "graphics"))):
            with self.subTest(gpu=gpu), self.assertRaises(PracticeRefused):
                make_practice_plan(self.request, replace(self.qualified, gpu=gpu), lease_id="3" * 32)
        for field in ({"explicit_devices": ("/dev/something",)}, {"gpu_device_ids": ("all",)},
                      {"gpu_device_ids": (self.gpu.uuid, "another")}, {"gpu_request_count": -1},
                      {"gpu_request_count": 1}, {"gpu_request_entries": 2}, {"gpu_options_empty": False},
                      {"visible_gpu_uuids": (self.gpu.uuid, "another")}, {"gpu_driver": "unknown"},
                      {"gpu_capabilities": ("all",)}, {"external_mounts": ("/tmp",)},
                      {"privileged": True}, {"no_new_privileges": False}, {"cap_drop_all": False},
                      {"guest_env_is_exact": False}, {"ports_published": True}, {"ipc_mode": "host"},
                      {"pid_mode": "host"}, {"network_mode": "host"}, {"image_id": "7" * 64}):
            with self.subTest(field=field), self.assertRaises(PracticeRefused):
                self.verify(replace(self.proof, controller=replace(self.proof.controller, **field)))

    def test_peer_exact_anchor_and_loopback_only(self):
        for ids in ((self.ids[1], self.ids[0]), (self.ids[0][:12], self.ids[1]), self.ids[:1]):
            with self.subTest(ids=ids), self.assertRaises(PracticeRefused):
                self.verify(ids=ids)
        for change in ({"host_netns": self.ns}, {"interfaces": ("lo", "eth0")},
                       {"ipv4_default_route": True}, {"ipv6_default_route": True},
                       {"host_forward_or_publish": True}, {"loopback_up": False},
                       {"namespace_container_ids": self.ids + ("8" * 64,)},
                       {"loopback_probe_netns": (4, 1)}, {"unity_inert": False},
                       {"recorder_target_container_id": self.ids[1]}, {"ros_localhost_only": False}):
            with self.subTest(change=change), self.assertRaises(PracticeRefused):
                self.verify(replace(self.proof, **change))
        for unity in (replace(self.proof.unity, network_mode="container:" + self.ids[0][:12]),
                      replace(self.proof.unity, netns_identity=(4, 999)),
                      replace(self.proof.unity, lease_id="8" * 32)):
            with self.subTest(unity=unity), self.assertRaises(PracticeRefused):
                self.verify(replace(self.proof, unity=unity))

    def test_listener_must_be_unique_owned_pinned_and_ipv4_loopback(self):
        options = [(), (self.listener, self.listener)]
        options += [(replace(self.listener, **change),) for change in (
            {"address": "0.0.0.0"}, {"address": "::1"}, {"port": PORT + 1},
            {"owner_id": self.ids[1]}, {"bridge_source_sha256": "7" * 64},
            {"process_identity": (0, 5)}, {"protocol": "udp4"})]
        for listeners in options:
            with self.subTest(listeners=listeners), self.assertRaises(PracticeRefused):
                self.verify(replace(self.proof, listeners=listeners))

    def test_bad_direct_plan_and_authority_fields_are_not_constructible_as_ready(self):
        for altered in (
            PracticePlan(PracticeRequest("other", "bad", "bad"), self.qualified, "bad", 9, 0),
            replace(self.plan, warmup_laps=True),
            replace(self.plan, scored_laps=5.0),
        ):
            with self.subTest(altered=altered), self.assertRaises(PracticeRefused):
                _ = altered.status
            with self.assertRaises(PracticeRefused):
                self.verify(plan=altered)
        for obj, args in (
            (TrialStatus, ("mock_plan_only", self.request.run_id,
                           self.request.reference_sha256, self.request.witness_sha256)),
            (TopologyObservation, (self.request.run_id, *self.ids, 2000)),
        ):
            with self.assertRaises(TypeError):
                obj(*args, live_launch_enabled=True)
        with self.assertRaises(PracticeRefused):
            TrialStatus("isolated_plan_ready", self.request.run_id, self.request.reference_sha256,
                        self.request.witness_sha256)

    def test_raw_identity_and_sequences_need_exact_primitive_types(self):
        class Pretend(str):
            def __eq__(self, _):
                return True

        class PretendSequence(tuple):
            def __eq__(self, _):
                return True

        for change in (
            {"run_id": Pretend("bad")},
            {"recorder_target_container_id": Pretend("bad")},
            {"interfaces": PretendSequence(("eth0",))},
            {"namespace_container_ids": (Pretend("bad"), Pretend("bad"))},
            {"loopback_probe_endpoint": (Pretend("wildcard"), PORT)},
            {"controller": replace(self.proof.controller, lease_id=Pretend("wrong"))},
            {"controller": replace(self.proof.controller, gpu_device_ids=(Pretend("all"),))},
            {"daemon": replace(self.daemon, socket_path=Pretend("/other/socket"))},
            {"listeners": (replace(self.listener, address=Pretend("0.0.0.0")),)},
        ):
            with self.subTest(change=change), self.assertRaises(PracticeRefused):
                self.verify(replace(self.proof, **change))
