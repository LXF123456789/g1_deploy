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
    def physics(self, app="jump"):
        cfg = json.loads((ROOT / f"apps/{app}/config/g1_{app}.json").read_text())
        return motion_sim.MotionPhysics(cfg)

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

    def test_both_apps_remain_supported_during_reset_and_a_long_operator_wait(self):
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
