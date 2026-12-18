"""Check the trained jump collision/solver profile without DDS or policy output."""
import copy
import importlib.util
import json
from pathlib import Path
import unittest

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("jump_profile_sim", ROOT/"apps/simulation/motion_sim.py")
simulation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(simulation)


class JumpProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = json.loads((ROOT/"apps/jump/config/g1_jump.json").read_text())

    def profile(self):
        cfg = copy.deepcopy(self.cfg)
        cfg.update(landing_profile="g1_rubber_hands_v1",
                   mujoco_options=dict(iterations=50, ls_iterations=30, tolerance=1e-8))
        return cfg

    def test_saved_profile_preserves_contact_materials_and_enables_massless_palms(self):
        cfg = self.profile()
        model, _, _, dadr, _ = simulation.load_model(cfg)
        original = mujoco.MjModel.from_xml_path(cfg["simulation_model"])
        np.testing.assert_array_equal(model.body_mass, original.body_mass)
        np.testing.assert_array_equal(model.body_inertia, original.body_inertia)
        for side in ("left", "right"):
            palm = model.geom(f"{side}_rubber_hand_collision")
            visual = original.geom(f"{side}_wrist_yaw_link_visual_2")
            donor = original.geom(f"{side}_wrist_yaw_link_collision_1")
            self.assertEqual(int(palm.type[0]), mujoco.mjtGeom.mjGEOM_MESH)
            self.assertEqual(int(palm.contype[0]), 1)
            self.assertEqual(int(palm.conaffinity[0]), 1)
            self.assertEqual(int(palm.condim[0]), 3)
            np.testing.assert_array_equal(palm.pos, visual.pos)
            np.testing.assert_array_equal(palm.quat, visual.quat)
            np.testing.assert_array_equal(palm.group, donor.group)
            np.testing.assert_array_equal(palm.friction, donor.friction)
            np.testing.assert_array_equal(palm.solref, donor.solref)
        # Ground is a new default MuJoCo plane. Robot collision material and
        # sole-pad priority belong to the saved robot, and must not be flattened.
        np.testing.assert_array_equal(model.geom("deployment_floor").friction, [1., .005, .0001])
        for i in range(original.ngeom):
            geom = original.geom(i)
            name = geom.name
            if name.endswith("wrist_yaw_link_visual_2"):
                continue
            np.testing.assert_array_equal(model.geom(name).friction, geom.friction)
            np.testing.assert_array_equal(model.geom(name).priority, geom.priority)
        self.assertEqual(model.opt.iterations, 50)
        self.assertEqual(model.opt.ls_iterations, 30)
        self.assertEqual(model.opt.tolerance, 1e-8)
        self.assertEqual(model.opt.integrator, mujoco.mjtIntegrator.mjINT_IMPLICITFAST)
        self.assertEqual(model.nu, 29)
        np.testing.assert_array_equal(model.dof_armature[dadr], cfg["armature"])
        np.testing.assert_array_equal(model.dof_damping[dadr], 0)
        np.testing.assert_array_equal(model.actuator_forcerange[:, 1], cfg["effort_limit"])

    def test_legacy_jump_keeps_previous_material_and_solver_behavior(self):
        cfg = copy.deepcopy(self.cfg)
        cfg.pop("landing_profile", None)
        cfg.pop("mujoco_options", None)
        model, *_ = simulation.load_model(cfg)
        for side in ("left", "right"):
            visual = model.geom(f"{side}_wrist_yaw_link_visual_2")
            self.assertEqual(int(visual.contype[0]), 0)
            self.assertEqual(int(visual.conaffinity[0]), 0)
        np.testing.assert_array_equal(model.geom_friction,
                                      np.tile([.6, .005, .0001], (model.ngeom, 1)))
        self.assertEqual(model.opt.iterations, 100)

    def test_unknown_or_invalid_profile_is_rejected(self):
        cfg = self.profile()
        cfg["landing_profile"] = "unknown"
        with self.assertRaisesRegex(ValueError, "Unsupported deployment landing"):
            simulation.load_model(cfg)
        for invalid in ({"iterations": 1.5}, {"ls_iterations": 0},
                        {"tolerance": float("nan")}, {"integrator": "euler"}):
            cfg = self.profile()
            cfg["mujoco_options"] = invalid
            with self.subTest(options=invalid), self.assertRaisesRegex(ValueError, "MuJoCo option"):
                simulation.load_model(cfg)

    def test_new_jump_gyro_uses_post_step_velocity_without_forward_side_effects(self):
        cfg = self.profile()
        model, data, _, _, _ = simulation.load_model(cfg)
        pelvis = model.body("pelvis").id
        joint = int(model.body_jntadr[pelvis])
        dof = int(model.jnt_dofadr[joint])
        data.eq_active[:] = 0
        data.qvel[dof+3:dof+6] = [.2, -.1, .3]
        data.ctrl[:] = np.asarray(cfg["reset_joint_pos"])[np.argsort(cfg["joint_ids_map"])]
        mujoco.mj_forward(model, data)
        mujoco.mj_step(model, data)
        warmstart = data.qacc_warmstart.copy()
        actual = simulation.read_pelvis_gyro(cfg, model, data, pelvis)
        np.testing.assert_array_equal(data.qacc_warmstart, warmstart)
        # Old profiles retain their former observation path.
        legacy_cfg = dict(cfg, landing_profile="")
        old = simulation.read_pelvis_gyro(legacy_cfg, model, data, pelvis)
        legacy_expected = np.zeros(6)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, pelvis, legacy_expected, 1)
        np.testing.assert_array_equal(old, legacy_expected[:3])
        # Source NativeJump refreshes its identity pelvis-site gyro after the
        # integration. This is a verification oracle, not part of deployment.
        mujoco.mj_forward(model, data)
        sensor = model.sensor("imu_ang_vel").id
        adr = int(model.sensor_adr[sensor])
        np.testing.assert_allclose(actual, data.sensordata[adr:adr+3], rtol=1e-12, atol=1e-12)
        self.assertGreater(float(np.abs(old-actual).max()), 1e-3)
        model.site("imu_in_pelvis").quat[:] = [0., 0., 0., 1.]
        with self.assertRaisesRegex(ValueError, "identity pelvis IMU"):
            simulation.read_pelvis_gyro(cfg, model, data, pelvis)


if __name__ == "__main__":
    unittest.main()
