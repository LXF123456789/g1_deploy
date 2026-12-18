"""MuJoCo regression checks for operator pauses, base support and command disconnects."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("motion_sim", ROOT / "apps/simulation/motion_sim.py")
motion_sim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(motion_sim)


def packet(physics, phase, session=1, tag=None):
    cfg = physics.cfg
    positions = np.array(cfg["reset_joint_pos"])[np.argsort(cfg["joint_ids_map"])]
    motors = [SimpleNamespace(mode=1, q=q, dq=0., kp=kp, kd=kd, tau=0.)
              for q, kp, kd in zip(positions, cfg["stiffness"], cfg["damping"])]
    return SimpleNamespace(motor_cmd=motors,
        reserve=[motion_sim.SESSION_TAGS[cfg["policy_type"]] if tag is None else tag, phase, session, 0])


class StartupTests(unittest.TestCase):
    def physics(self, app="jump", legacy=True, **options):
        cfg = json.loads((ROOT / f"apps/{app}/config/g1_{app}.json").read_text())
        if legacy:
            cfg.pop("entry_profile", None)
            cfg.pop("jump_policy_hold", None)
            if app == "claw":
                binary = (ROOT/"apps/claw/models/reference.bin").read_bytes()
                cfg["reset_joint_pos"] = np.frombuffer(binary[16:], dtype="<f4")[:29].tolist()
        return motion_sim.MotionPhysics(cfg, **options)

    def test_jump_manual_start_uses_hold_phase_without_stability_gate(self):
        physics = self.physics(legacy=False)
        self.assertFalse(physics.jump_hold_initial)
        physics.receive(packet(physics, motion_sim.JUMP_RESET), now=0.)
        self.assertTrue(physics.advance(now=0.))
        self.assertTrue(physics.data.eq_active[physics.support])
        self.assertEqual(physics.command_monitor.samples, 1)
        self.assertGreater(physics.data.time, 0.)
        self.assertEqual(physics.loaded_state_reserve(), [motion_sim.JUMP_READY_TAG, 0, 1, 0])
        physics.receive(packet(physics, motion_sim.JUMP_ENTRY), now=.001)
        self.assertTrue(physics.advance(now=.001))
        self.assertFalse(physics.data.eq_active[physics.support])
        physics.receive(packet(physics, motion_sim.RUNNING), now=.002)
        with self.assertRaisesRegex(RuntimeError, "before policy hold"):
            physics.advance(now=.002)
        physics.receive(packet(physics, motion_sim.JUMP_HOLD), now=.002)
        self.assertTrue(physics.advance(now=.002))
        self.assertFalse(physics.data.eq_active[physics.support])
        self.assertEqual(physics.running_steps, 0)
        physics.data.qfrc_applied[2] = 1.
        with self.assertRaisesRegex(RuntimeError, "External support"):
            physics.advance(now=.003)
        physics.data.qfrc_applied[:] = 0.
        self.assertFalse(physics.jump_hold.ready)
        self.assertFalse(physics.jump_hold.report()["stability_required_for_J"])
        physics.receive(packet(physics, motion_sim.RUNNING), now=.003)
        self.assertTrue(physics.advance(now=.003))
        self.assertTrue(physics.jump_hold.started)
        self.assertEqual(physics.running_steps, 1)

    def test_jump_rejects_skipped_prefix_and_old_stance_commands(self):
        physics = self.physics(legacy=False)
        for phase in (7, 8, motion_sim.PREPARING):
            physics.receive(packet(physics, phase), now=0.)
        self.assertEqual(physics.ignored_commands, 3)
        self.assertFalse(physics.advance(now=0.))
        physics.receive(packet(physics, motion_sim.JUMP_RESET), now=0.)
        self.assertTrue(physics.advance(now=0.))
        physics.receive(packet(physics, motion_sim.JUMP_HOLD), now=.002)
        with self.assertRaisesRegex(RuntimeError, "requires a free policy entry"):
            physics.advance(now=.002)

    def test_jump_foot_load_is_telemetry_only_and_speed_loss_revokes_readiness(self):
        physics = self.physics(legacy=False)
        gate = physics.jump_hold
        dt = physics.model.opt.timestep
        physics.session = (7, 8)
        physics.status = "jump_hold"
        physics.foot_loads = lambda: np.zeros(2)
        physics.data.qvel[0] = .04
        physics.data.qvel[4] = .23
        physics.data.qvel[physics.dadr[5]] = .23
        steps = round(gate.params["stable_seconds"]/dt)
        for _ in range(steps-1):
            gate.observe(physics, motion_sim.JUMP_HOLD)
        self.assertFalse(gate.ready)
        gate.observe(physics, motion_sim.JUMP_HOLD)
        self.assertEqual(physics.loaded_state_reserve(), [motion_sim.JUMP_READY_TAG, 1, 7, 8])
        self.assertFalse(gate.report()["foot_load_required"])
        self.assertEqual(gate.measurement["foot_loads_n"], [0., 0.])
        physics.foot_loads = lambda: np.array([gate.weight, 0.])
        gate.observe(physics, motion_sim.JUMP_HOLD)
        self.assertTrue(gate.ready)
        self.assertEqual(gate.measurement["foot_loads_n"], [gate.weight, 0.])
        # Two components individually below 0.05 m/s, but their norm exceeds it.
        physics.data.qvel[1] = .04
        gate.observe(physics, motion_sim.JUMP_HOLD)
        self.assertFalse(gate.ready)
        self.assertEqual(gate.quiet, 0.)
        self.assertEqual(physics.loaded_state_reserve(), [motion_sim.JUMP_READY_TAG, 0, 7, 8])
        physics.data.qvel[:] = 0.
        for _ in range(steps):
            gate.observe(physics, motion_sim.JUMP_HOLD)
        self.assertTrue(gate.ready)
        physics.receive(packet(physics, motion_sim.JUMP_RESET, session=9), now=2.)
        self.assertTrue(physics.advance(now=2.))
        self.assertEqual(physics.loaded_state_reserve(), [motion_sim.JUMP_READY_TAG, 0, 9, 0])
        self.assertEqual(gate.quiet, 0.)

    def test_jump_numeric_load_threshold_preserves_both_legacy_checks(self):
        physics = self.physics(legacy=False)
        physics.cfg["jump_policy_hold"]["min_foot_load_n"] = 60.
        gate = motion_sim.JumpHoldMonitor(physics.cfg, physics.model)
        self.assertTrue(gate.report()["foot_load_required"])
        for forces, valid in (([gate.weight/2]*2, True), ([gate.weight, 0.], False),
                              ([gate.weight/3]*2, False)):
            physics.foot_loads = lambda: np.array(forces)
            gate.quiet = gate.params["stable_seconds"]
            gate.observe(physics, motion_sim.JUMP_HOLD)
            self.assertEqual(gate.ready, valid)
        for invalid in (0., -1., False, float("nan")):
            physics.cfg["jump_policy_hold"]["min_foot_load_n"] = invalid
            with self.assertRaisesRegex(ValueError, "min_foot_load_n"):
                motion_sim.JumpHoldMonitor(physics.cfg, physics.model)

    def test_jump_posture_and_velocity_diagnostics(self):
        physics = self.physics(legacy=False)
        gate = physics.jump_hold
        physics.foot_loads = lambda: np.full(2, gate.weight/2)
        for signal, index in ((physics.data.qpos, physics.qadr[14]), (physics.data.qvel, physics.dadr[5]),
                              (physics.data.qvel, 4), (physics.data.qvel, 2)):
            gate.quiet = gate.params["stable_seconds"]
            saved = signal[index]
            signal[index] += .3
            gate.observe(physics, motion_sim.JUMP_HOLD)
            signal[index] = saved
            self.assertFalse(gate.ready)
            self.assertEqual(gate.quiet, 0.)
        # The tracking tolerance differs only on shoulder roll, never on the legs.
        for motor, valid in ((16, True), (23, True), (4, False), (15, False)):
            q = physics.qadr[motor]
            saved = physics.data.qpos[q]
            physics.data.qpos[q] += .033
            gate.quiet = gate.params["stable_seconds"]
            gate.observe(physics, motion_sim.JUMP_HOLD)
            self.assertEqual(gate.ready, valid)
            physics.data.qpos[q] = saved
        physics.data.qpos[3:7] = [np.cos(.1), 0, np.sin(.1), 0]
        gate.quiet = gate.params["stable_seconds"]
        gate.observe(physics, motion_sim.JUMP_HOLD)
        self.assertFalse(gate.ready)

    def test_jump_initial_hold_preserves_pose_and_command_delay_only_for_first_start(self):
        physics = self.physics(legacy=False, jump_hold_initial=True)
        initial = physics.data.qpos.copy()
        hold = packet(physics, motion_sim.JUMP_RESET)
        for now in (0., 3., 5.):
            physics.receive(hold, now=now)
            self.assertFalse(physics.advance(now=now))
            self.assertEqual(physics.status, "initial_hold")
        np.testing.assert_array_equal(physics.data.qpos, initial)
        np.testing.assert_array_equal(physics.data.qvel, 0.)
        self.assertEqual(physics.data.time, 0.)
        self.assertEqual(physics.command_monitor.samples, 0)

        run = packet(physics, motion_sim.JUMP_ENTRY)
        run.motor_cmd[0].q += .01
        physics.receive(run, now=5.001)
        delay = physics.cfg["command_delay_steps"]
        for i in range(delay + 1):
            self.assertTrue(physics.advance(now=5.001+i*physics.model.opt.timestep))
            self.assertFalse(physics.data.eq_active[physics.support])
            expected = hold if i < delay else run
            self.assertEqual(physics.data.ctrl[0], expected.motor_cmd[0].q)
        self.assertEqual(physics.command_monitor.samples, delay+1)
        self.assertEqual(physics.running_steps, 0)
        physics.receive(packet(physics, motion_sim.JUMP_RESET, session=2), now=6.)
        self.assertTrue(physics.advance(now=6.))
        self.assertEqual(physics.status, "jump_reset")

    def test_jump_initial_hold_respects_contract_and_disconnect(self):
        with self.assertRaisesRegex(ValueError, "requires a jump policy"):
            self.physics("claw", jump_hold_initial=True)
        physics = self.physics(jump_hold_initial=True)
        physics.receive(packet(physics, motion_sim.PREPARING), now=0.)
        self.assertFalse(physics.advance(now=0.))
        self.assertFalse(physics.advance(now=.6))
        self.assertEqual(physics.status, "disconnected")
        physics.receive(packet(physics, motion_sim.RUNNING), now=.7)
        self.assertFalse(physics.advance(now=.7))
        invalid = packet(physics, motion_sim.PREPARING, session=2)
        invalid.motor_cmd[0].q = 10.
        with self.assertRaisesRegex(ValueError, "target outside"):
            physics.receive(invalid, now=.8)
        with self.assertRaisesRegex(RuntimeError, "command rejected"):
            physics.advance(now=.8)

    def test_loaded_stance_requires_free_support_and_resets_readiness_per_session(self):
        physics = self.physics("claw", legacy=False)
        if physics.entry_profile is None:
            self.skipTest("Current claw bundle does not use a loaded entry")
        dt = physics.model.opt.timestep
        now = 0.
        def advance_for(seconds, phase, session=1):
            nonlocal now
            for _ in range(round(seconds/dt)):
                physics.receive(packet(physics, phase, session=session), now=now)
                self.assertTrue(physics.advance(now=now))
                now += dt
        # Operator waiting is supported. Free readiness may only be advertised
        # after the explicitly requested release and actual two-foot loading.
        advance_for(3.5, motion_sim.PREPARING)
        self.assertFalse(physics.loaded_ready)
        self.assertEqual(physics.running_steps, 0)
        advance_for(.5, motion_sim.RELEASING)
        self.assertFalse(physics.loaded_ready)
        self.assertGreaterEqual(physics.release_elapsed, .5)
        self.assertEqual(physics.loaded_state_reserve(), [motion_sim.LOADED_READY_TAG, 2, 1, 0])
        advance_for(.1, motion_sim.LOADED_HOLD)
        self.assertTrue(physics.loaded_ready)
        self.assertGreater(min(physics.loaded_loads), 60.)
        self.assertFalse(physics.data.eq_active[physics.support])
        np.testing.assert_array_equal(physics.data.qfrc_applied[:6], 0.)
        self.assertEqual(physics.loaded_state_reserve(), [motion_sim.LOADED_READY_TAG, 1, 1, 0])
        advance_for(dt, motion_sim.PREPARING, session=2)
        self.assertFalse(physics.loaded_ready)
        self.assertEqual(physics.loaded_state_reserve(), [motion_sim.LOADED_READY_TAG, 0, 2, 0])

    def test_loaded_hold_uses_saved_reference_root_for_acceptance(self):
        cfg = json.loads((ROOT/"apps/claw/config/g1_claw.json").read_text())
        if cfg.get("entry_profile") is None:
            self.skipTest("Current claw bundle does not use a loaded entry")
        cfg["entry_reference_root_pos"] = [0., 0., .783]
        cfg["entry_reference_root_quat"] = [1., 0., 0., 0.]
        physics = motion_sim.MotionPhysics(cfg)
        np.testing.assert_array_equal(physics.entry_reference_position, cfg["entry_reference_root_pos"])
        np.testing.assert_array_equal(physics.entry_reference_quat, cfg["entry_reference_root_quat"])
        self.assertFalse(np.array_equal(physics.entry_reference_quat, cfg["initial_root_quat"]))

    def test_loaded_policy_cannot_start_on_fixture_or_failed_hold(self):
        physics = self.physics("claw", legacy=False)
        if physics.entry_profile is None:
            self.skipTest("Current claw bundle does not use a loaded entry")
        physics.receive(packet(physics, motion_sim.PREPARING), now=0.)
        physics.advance(now=0.)
        physics.receive(packet(physics, motion_sim.RUNNING), now=.005)
        with self.assertRaisesRegex(RuntimeError, "before verified free double support"):
            physics.advance(now=.005)
        # The initial HOLD gate uses the maximum command change across all
        # physics substeps in each policy window, and blocks DOWN on failure.
        physics.entry_running_s = physics.cfg.get("entry_initial_hold_s", 2.)-.01
        physics.entry_sample_s = .015
        physics.entry_window_peak_step = .1
        physics.entry_previous_target = physics.entry_target.copy()
        with self.assertRaisesRegex(RuntimeError, "DOWN inhibited"):
            physics.check_entry_hold(physics.entry_target, .01)

    def test_idle_foreign_commands_and_existing_running_session_do_not_start_physics(self):
        physics = self.physics()
        initial = physics.data.qpos.copy()
        self.assertFalse(physics.advance(now=0))
        physics.receive(packet(physics, motion_sim.RUNNING, tag=0), now=0)
        self.assertFalse(physics.advance(now=1))
        self.assertEqual(physics.ignored_commands, 1)
        physics.receive(packet(physics, motion_sim.RUNNING), now=2)
        self.assertFalse(physics.advance(now=2))
        self.assertEqual(physics.status, "waiting_reset")
        physics.receive(packet(physics, motion_sim.TAKING_OVER, session=2), now=3)
        self.assertFalse(physics.advance(now=3))
        self.assertEqual(physics.status, "waiting_reset")
        np.testing.assert_array_equal(physics.data.qpos, initial)

    def test_claw_takeover_keeps_support_and_physics_until_explicit_running(self):
        physics = self.physics("claw")
        initial = physics.data.qpos[physics.root:physics.root+3].copy()
        physics.receive(packet(physics, motion_sim.PREPARING), now=0)
        self.assertTrue(physics.advance(now=0))
        before = physics.data.time
        for step in range(round(1/physics.model.opt.timestep)):
            now = .01+step*physics.model.opt.timestep
            physics.receive(packet(physics, motion_sim.TAKING_OVER), now=now)
            self.assertTrue(physics.advance(now=now))
            self.assertTrue(physics.data.eq_active[physics.support])
        self.assertEqual(physics.status, "taking_over")
        self.assertGreater(physics.data.time, before+.99)
        self.assertEqual(physics.running_steps, 0)
        self.assertEqual(physics.takeover_steps, round(1/physics.model.opt.timestep))
        self.assertIsNone(physics.first_policy_root_position)
        np.testing.assert_allclose(physics.data.qpos[physics.root:physics.root+3], initial, atol=.005)
        physics.receive(packet(physics, motion_sim.RUNNING), now=1.1)
        self.assertTrue(physics.advance(now=1.1))
        self.assertFalse(physics.data.eq_active[physics.support])
        self.assertEqual(physics.running_steps, 1)
        self.assertIsNotNone(physics.first_policy_root_position)

    def test_legacy_apps_remain_supported_during_reset_and_a_long_operator_wait(self):
        for app in ("jump", "claw"):
            with self.subTest(app=app):
                physics = self.physics(app)
                initial = physics.data.qpos[physics.root:physics.root+3].copy()
                hold = packet(physics, motion_sim.PREPARING)
                for step in range(round(6/physics.model.opt.timestep)):
                    now = step*physics.model.opt.timestep
                    physics.receive(hold, now=now)
                    self.assertTrue(physics.advance(now=now))
                np.testing.assert_allclose(physics.data.qpos[physics.root:physics.root+3], initial, atol=.005)
                self.assertTrue(physics.data.eq_active[physics.support])
                self.assertEqual(physics.running_steps, 0)
                physics.receive(packet(physics, motion_sim.RUNNING), now=6)
                self.assertTrue(physics.advance(now=6))
                self.assertFalse(physics.data.eq_active[physics.support])
                self.assertEqual(physics.running_steps, 1)

    def test_timeout_freezes_and_only_a_new_reset_session_can_resume(self):
        physics = self.physics()
        physics.receive(packet(physics, motion_sim.PREPARING), now=0)
        physics.advance(now=0)
        physics.receive(packet(physics, motion_sim.RUNNING), now=.01)
        physics.advance(now=.01)
        pose, simulation_time = physics.data.qpos.copy(), physics.data.time
        self.assertFalse(physics.advance(now=.6))
        self.assertEqual(physics.status, "disconnected")
        self.assertEqual(physics.timeouts, 1)
        physics.receive(packet(physics, motion_sim.RUNNING), now=.7)
        self.assertFalse(physics.advance(now=.7))
        physics.receive(packet(physics, motion_sim.TAKING_OVER), now=.71)
        self.assertFalse(physics.advance(now=.71))
        self.assertEqual(physics.data.time, simulation_time)
        np.testing.assert_array_equal(physics.data.qpos, pose)
        physics.receive(packet(physics, motion_sim.PREPARING, session=2), now=.8)
        self.assertTrue(physics.advance(now=.8))
        self.assertTrue(physics.data.eq_active[physics.support])
        physics.receive(packet(physics, motion_sim.TAKING_OVER, session=2), now=.81)
        self.assertTrue(physics.advance(now=.81))
        self.assertTrue(physics.data.eq_active[physics.support])
        physics.receive(packet(physics, motion_sim.STOPPED, session=2), now=.9)
        self.assertFalse(physics.advance(now=.9))
        self.assertEqual(physics.status, "stopped")
        physics.receive(packet(physics, motion_sim.TAKING_OVER, session=2), now=.91)
        self.assertFalse(physics.advance(now=.91))


if __name__ == "__main__":
    unittest.main()
