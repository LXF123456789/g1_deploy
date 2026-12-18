"""MuJoCo DDS bridge for the claw/jump robot profiles, with optional auto smoke run.

Start this simulator, then ./g1 claw|jump sim in another terminal. --auto starts
the same C++ controller and sends 9 -> p -> wait -> r through its keyboard pipe.
For C2 jump it waits for the policy hold and --jump-wait, then sends j once.
The scene uses the imported training robot; this is a deployment integration
check, not a replacement for the training repository's acceptance evaluator.
"""
if __name__ == "__main__":
    from pathlib import Path as _Path
    import runpy as _runpy
    _runpy.run_path(str(_Path(__file__).resolve().parents[1] / "python_runtime.py"))["ensure_runtime"](__file__, simulation=True)

import argparse
from collections import deque
from contextlib import nullcontext
import json
from pathlib import Path
import queue
import subprocess
import threading
import time
import xml.etree.ElementTree as ET
import importlib.util

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SESSION_TAGS = {"claw": 0x434c4157, "jump": 0x4a554d50}
PREPARING, RUNNING, STOPPED, TAKING_OVER, LOADED_HOLD, RELEASING = 1, 2, 3, 4, 5, 6
LOADED_READY_TAG = 0x56313148
JUMP_RESET, JUMP_ENTRY, JUMP_HOLD = 9, 10, 11
JUMP_READY_TAG = 0x4A484C44
_contract_spec=importlib.util.spec_from_file_location(
    '_deployment_position_contract',Path(__file__).with_name('position_contract.py'))
_contract_module=importlib.util.module_from_spec(_contract_spec)
_contract_spec.loader.exec_module(_contract_module)


def read_pelvis_gyro(cfg, model, data, pelvis):
    """Read angular speed at the same state time as published joint q/dq.

    mj_step leaves derived cvel/sensors at their pre-integration time. The new
    jump source refreshes those sensors before inference. Its identity-oriented
    pelvis IMU measures exactly the free-joint local angular qvel, so read that
    directly without an extra mj_forward changing solver state.
    """
    if cfg["policy_type"] == "jump" and cfg.get("landing_profile"):
        imu = model.site("imu_in_pelvis")
        joint = int(model.body_jntadr[pelvis])
        if (int(imu.bodyid[0]) != pelvis or
                not np.allclose(imu.quat, [1., 0., 0., 0.], rtol=0, atol=1e-12) or
                model.body_jntnum[pelvis] != 1 or joint < 0 or
                model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE):
            raise ValueError("Jump post-step gyro requires an identity pelvis IMU and free pelvis joint")
        dof = int(model.jnt_dofadr[joint])
        return data.qvel[dof+3:dof+6].copy()
    velocity = np.zeros(6)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, pelvis, velocity, 1)
    return velocity[:3]


def load_model(cfg, model_path=None):
    path = Path(model_path or cfg["simulation_model"]).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Training robot not found: {path}; set --model to the relocated URDF/MJCF")
    spec = mujoco.MjSpec.from_file(str(path))
    landing_profile = cfg.get("landing_profile", "")
    if landing_profile:
        if cfg["policy_type"] != "jump" or landing_profile != "g1_rubber_hands_v1":
            raise ValueError("Unsupported deployment landing profile")
        # Source training activates the existing massless, mounted hand meshes
        # for contacts. The archived robot XML still marks these as visuals.
        for side in ("left", "right"):
            palm = spec.geom(f"{side}_wrist_yaw_link_visual_2")
            wrist = spec.geom(f"{side}_wrist_yaw_link_collision_1")
            if (palm is None or wrist is None or palm.meshname != f"{side}_rubber_hand"
                    or palm.parent.name != f"{side}_wrist_yaw_link" or palm.density != 0
                    or palm.contype or palm.conaffinity):
                raise ValueError(f"Expected original massless {side} rubber hand visual")
            palm.name = f"{side}_rubber_hand_collision"
            palm.group = wrist.group
            palm.contype = palm.conaffinity = 1
            palm.condim = 3
            palm.friction = wrist.friction
            palm.solref = wrist.solref
    if cfg["simulation_format"] == "urdf":
        urdf = ET.parse(path).getroot()
        if spec.meshes and all(Path(mesh.file).parent == Path(".") for mesh in spec.meshes):
            directories = {(path.parent / item.get("filename")).resolve().parent for item in urdf.findall(".//mesh")}
            if len(directories) == 1:
                directory = str(next(iter(directories)))
                if hasattr(spec.compiler, "meshdir"):
                    spec.compiler.meshdir = directory
                else:
                    spec.meshdir = directory
        spec.compiler.fusestatic = False
        roots = list(spec.worldbody.bodies)
        if len(roots) != 1 or roots[0].name != "pelvis":
            raise ValueError("Expected one pelvis-rooted G1")
        roots[0].add_freejoint(name="floating_base")
    spec.worldbody.add_geom(name="deployment_floor", type=mujoco.mjtGeom.mjGEOM_PLANE,
                            size=[20, 20, .1], rgba=[.78, .82, .87, 1])
    spec.worldbody.add_light(pos=[1, -2, 4], dir=[0, 0, -1])
    spec.add_equality(name="deployment_base_support", type=mujoco.mjtEq.mjEQ_WELD,
                      objtype=mujoco.mjtObj.mjOBJ_BODY, name1="world", name2="pelvis", active=True)
    names = [None]*29
    for name, motor in zip(cfg["joint_names"], cfg["joint_ids_map"]):
        names[motor] = name
    if cfg["policy_type"] == "jump":
        # Jump was trained with built-in position actuators. Keep their damping
        # derivative in MuJoCo's implicit solver, including force saturation.
        for i, name in enumerate(names):
            actuator = spec.add_actuator(name=f"deployment_{name}", target=name,
                trntype=mujoco.mjtTrn.mjTRN_JOINT, gaintype=mujoco.mjtGain.mjGAIN_FIXED,
                biastype=mujoco.mjtBias.mjBIAS_AFFINE, forcelimited=True,
                forcerange=[-cfg["effort_limit"][i], cfg["effort_limit"][i]])
            actuator.gainprm[0] = cfg["stiffness"][i]
            actuator.biasprm[1:3] = [-cfg["stiffness"][i], -cfg["damping"][i]]
    model = spec.compile()
    model.opt.timestep = cfg["physics_dt"]
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    model.opt.iterations = 100
    if not landing_profile:
        model.geom_friction[:] = [1., .005, .0001] if cfg["policy_type"] == "claw" else [.6, .005, .0001]
    # The new jump profile preserves XML collision material and the plane's
    # MuJoCo defaults. Sole pads retain their own higher-priority friction.
    options = cfg.get("mujoco_options", {})
    if options:
        if cfg["policy_type"] != "jump" or set(options) - {"iterations", "ls_iterations", "tolerance"}:
            raise ValueError("Unsupported deployment MuJoCo options")
        for key, value in options.items():
            if not np.isfinite(value) or value <= 0 or (key != "tolerance" and int(value) != value):
                raise ValueError(f"Invalid deployment MuJoCo option: {key}")
            setattr(model.opt, key, value if key == "tolerance" else int(value))
    joints = [model.joint(name).id for name in names]
    qadr, dadr = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
    model.dof_armature[dadr] = cfg["armature"]
    model.dof_damping[dadr] = model.dof_frictionloss[dadr] = 0
    if model.nu != (29 if cfg["policy_type"] == "jump" else 0):
        raise ValueError("Unexpected training robot actuator layout")
    data = mujoco.MjData(model)
    _contract_module.validate_deployment_contract(cfg,model)
    free = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
    if len(free) != 1:
        raise ValueError("Expected exactly one floating base")
    root = int(model.jnt_qposadr[free[0]])
    data.qpos[root:root+3] = cfg["initial_root_pos"]
    data.qpos[root+3:root+7] = cfg["initial_root_quat"]
    data.qpos[qadr] = np.array(cfg["reset_joint_pos"])[np.argsort(cfg["joint_ids_map"])]
    if cfg.get("entry_profile") is not None:
        profile = cfg["entry_profile"]
        data.qpos[root:root+7] = profile["handoff"]["root"]
        data.qpos[qadr] = np.asarray(profile["handoff"]["q"])[np.argsort(cfg["joint_ids_map"])]
    support = model.equality("deployment_base_support").id
    model.eq_data[support, :3] = 0
    model.eq_data[support, 3:10] = data.qpos[root:root+7]
    mujoco.mj_forward(model, data)
    return model, data, qadr, dadr, root


class JumpHoldMonitor:
    """Record hold stability on the physics clock without gating operator J."""
    def __init__(self, cfg, model):
        self.params = cfg["jump_policy_hold"]
        # Explicit null makes both foot loads diagnostic only. Older configurations
        # with a numeric threshold retain their per-foot and total load checks.
        self.min_load = self.params["min_foot_load_n"]
        if self.min_load is not None and (type(self.min_load) not in (int, float)
                                          or not np.isfinite(self.min_load) or self.min_load <= 0):
            raise ValueError("Invalid jump hold threshold: min_foot_load_n")
        for key in ("stable_seconds", "max_joint_error_rad", "max_shoulder_roll_error_rad",
                    "max_joint_speed_rad_s", "max_orientation_error_rad",
                    "max_angular_speed_rad_s", "max_base_speed_m_s"):
            if not np.isfinite(self.params[key]) or self.params[key] <= 0:
                raise ValueError("Invalid jump hold threshold: " + key)
        self.pose = np.asarray(cfg["reset_joint_pos"])[np.argsort(cfg["joint_ids_map"])]
        self.orientation = np.asarray(cfg["initial_root_quat"])
        self.weight = -model.opt.gravity[2] * model.body_mass.sum()
        self.frame = self.params["frame"]
        if type(self.frame) is not int or not 1 <= self.frame < cfg["reference_frames"]-1:
            raise ValueError("Invalid jump hold frame")
        self.position_tolerance = np.full(29, float(self.params["max_joint_error_rad"]))
        # DDS shoulder roll settles about 0.033 rad from the reference under C2.
        self.position_tolerance[[16, 23]] = self.params["max_shoulder_roll_error_rad"]
        self.reset()

    def reset(self):
        self.ready = self.started = False
        self.elapsed = self.quiet = self.hold_seconds = 0.
        self.measurement = None
        self.peak_effort = self.peak_reset_effort = self.peak_hold_effort = 0.

    def observe(self, physics, phase):
        data = physics.data
        dt = physics.model.opt.timestep
        fraction = float(np.max(np.abs(data.qfrc_actuator[physics.dadr]) / physics.effort))
        self.peak_effort = max(self.peak_effort, fraction)
        if not np.isfinite(fraction) or fraction > 1+1e-6:
            raise RuntimeError("Jump actuator exceeded the contracted effort limit")
        if phase == RUNNING:
            return
        if phase == JUMP_RESET:
            self.peak_reset_effort = max(self.peak_reset_effort, fraction)
            self.elapsed += dt
            return
        self.peak_hold_effort = max(self.peak_hold_effort, fraction)
        if phase != JUMP_HOLD:
            return
        self.hold_seconds += dt
        load = physics.foot_loads()
        quat = data.qpos[physics.root+3:physics.root+7]
        orientation_error = 2*np.arccos(np.clip(abs(quat @ self.orientation), 0., 1.))
        position_error = np.abs(data.qpos[physics.qadr]-self.pose)
        errors = dict(max_joint_speed_rad_s=float(np.max(np.abs(data.qvel[physics.dadr]))),
                      max_orientation_error_rad=float(orientation_error),
                      max_angular_speed_rad_s=float(np.linalg.norm(data.qvel[3:6])),
                      max_base_speed_m_s=float(np.linalg.norm(data.qvel[:3])))
        quiet = (np.all(position_error <= self.position_tolerance)
                 and all(value <= self.params[key] for key, value in errors.items()))
        if self.min_load is not None:
            quiet = quiet and min(load) >= self.min_load and abs(load.sum()-self.weight) <= .1*self.weight
        self.quiet = self.quiet+dt if quiet else 0.
        self.ready = self.quiet >= self.params["stable_seconds"]-1e-9
        self.measurement = dict(foot_loads_n=load.tolist(), max_joint_error_rad=float(position_error.max()),
                                worst_joint_dds=int(position_error.argmax()), **errors)

    def report(self):
        return dict(started=self.started, frame=self.frame, reset_physics_s=self.elapsed,
                    start_condition="keyboard_after_policy_hold", stability_required_for_J=False,
                    foot_load_required=self.min_load is not None, thresholds=self.params,
                    hold_s=self.hold_seconds, continuous_stable_s=self.quiet, last_hold=self.measurement,
                    peak_reset_applied_effort_fraction=self.peak_reset_effort,
                    peak_hold_applied_effort_fraction=self.peak_hold_effort,
                    peak_applied_effort_fraction=self.peak_effort)


class MotionPhysics:
    """Supported reset/takeover, explicitly released policy, frozen disconnect."""
    def __init__(self, cfg, model_path=None, *, jump_hold_initial=False):
        if jump_hold_initial and (cfg["policy_type"] != "jump" or not cfg.get("execution_contract")):
            raise ValueError("--jump-hold-initial requires a jump policy with an execution contract")
        self.jump_hold_initial = jump_hold_initial
        self.cfg = cfg
        self.model, self.data, self.qadr, self.dadr, self.root = load_model(cfg, model_path)
        self.support = self.model.equality("deployment_base_support").id
        self.lock = threading.Lock()
        self.packet = None
        self.commands_received = self.ignored_commands = self.timeouts = 0
        self.max_velocity_target = 0.
        self.session = None
        self.blocked_session = None
        self.status = "waiting"
        self.prepare_steps = self.takeover_steps = self.running_steps = 0
        self.first_policy_root_position = None
        self.preparing_root_min = self.preparing_root_max = float(self.data.qpos[self.root+2])
        self.delay = deque(maxlen=cfg["command_delay_steps"]+1)
        self.effort = np.array(cfg["effort_limit"])
        self.command_monitor = _contract_module.CommandMonitor(cfg,self.model)
        self.contract_failure = None
        self.entry_profile = cfg.get("entry_profile")
        self.loaded_ready = False
        self.loaded_quiet_s = self.loaded_hold_steps = 0
        self.loaded_elapsed = self.entry_running_s = self.entry_sample_s = self.entry_steady_s = 0.
        self.release_elapsed = self.loaded_check_elapsed = 0.
        self.entry_accepted = False
        self.entry_peak_step = self.entry_window_peak_step = 0.
        self.loaded_start = self.entry_initial_q = None
        self.peak_base_auxiliary_wrench = 0.
        self.loaded_loads = [0., 0.]
        self.jump_hold = None
        if "jump_sim_stance" in cfg:
            raise ValueError("Obsolete jump_sim_stance configuration. Reimport the C2 bundle for P/R/J.")
        if cfg.get("jump_policy_hold") is not None:
            if cfg["policy_type"] != "jump" or self.command_monitor.contract is None:
                raise ValueError("Jump policy hold requires a contracted jump policy")
            self.jump_hold = JumpHoldMonitor(cfg, self.model)
        if self.jump_hold or self.entry_profile is not None:
            self.entry_floor = self.model.geom("deployment_floor").id
            self.entry_feet = [self.model.body(name).id for name in
                               ("left_ankle_roll_link", "right_ankle_roll_link")]
        if self.entry_profile is not None:
            if cfg["policy_type"] != "claw" or self.entry_profile.get("schema") != 1:
                raise ValueError("Loaded entry requires a claw schema-1 profile")
            if self.entry_profile.get("joint_names") != cfg["joint_names"]:
                raise ValueError("Loaded entry joint order mismatch")
            order = np.argsort(cfg["joint_ids_map"])
            self.entry_pose = np.asarray(self.entry_profile["pose"])[order]
            self.entry_target = np.asarray(self.entry_profile["target"])[order]
            self.entry_previous_target = self.entry_target.copy()
            self.entry_position = np.asarray(self.entry_profile["position"])
            self.entry_orientation = np.asarray(self.entry_profile["orientation"])
            self.entry_reference_position = np.asarray(cfg.get("entry_reference_root_pos", cfg["initial_root_pos"]))
            self.entry_reference_quat = np.asarray(cfg.get("entry_reference_root_quat", cfg["initial_root_quat"]))

    def loaded_state_reserve(self):
        if self.jump_hold:
            ready = self.jump_hold.ready and self.status == "jump_hold"
            return [JUMP_READY_TAG, int(ready), *(self.session or (0, 0))]
        if self.entry_profile is None or self.session is None:
            return [0, 0, 0, 0]
        # The release acknowledgement follows the physics clock. The C++
        # controller must not switch to free checking merely because .5 s
        # elapsed on its own wall clock while physics ran fewer substeps.
        status = 1 if self.loaded_ready else 2 if self.release_elapsed >= .5 else 0
        return [LOADED_READY_TAG, status, *self.session]

    def foot_loads(self):
        forces = np.zeros(2)
        wrench = np.zeros(6)
        for index, contact in enumerate(self.data.contact):
            if self.entry_floor not in (contact.geom1, contact.geom2):
                continue
            geom = contact.geom1 if contact.geom2 == self.entry_floor else contact.geom2
            body = int(self.model.geom_bodyid[geom])
            for foot, foot_body in enumerate(self.entry_feet):
                current = body
                while current and current != foot_body:
                    current = int(self.model.body_parentid[current])
                if current == foot_body:
                    mujoco.mj_contactForce(self.model, self.data, index, wrench)
                    forces[foot] += max(0., wrench[0])
        return forces

    @staticmethod
    def yaw(quaternion):
        w, x, y, z = quaternion
        return np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))

    def check_loaded_support(self, dt):
        self.loaded_loads = self.foot_loads().tolist()
        error = self.yaw(self.data.qpos[self.root+3:self.root+7])-self.yaw(self.entry_orientation)
        error = np.arctan2(np.sin(error), np.cos(error))
        quiet = (min(self.loaded_loads) > 60. and np.linalg.norm(self.data.qvel[:3]) < .08
                 and np.linalg.norm(self.data.qvel[3:6]) < .15
                 and np.max(np.abs(self.data.qvel[self.dadr])) < .30
                 and np.max(np.abs(self.data.qpos[self.qadr]-self.entry_pose)) < .04
                 and abs(error) < .035)
        self.loaded_quiet_s = self.loaded_quiet_s+dt if quiet else 0.
        self.loaded_ready = self.loaded_quiet_s >= .1-1.e-9

    def reset_entry_fixture(self, kp, kd, release_progress=0.):
        """Hold the V11 reset until R, then fade this fixture over 0.5 s."""
        t = self.loaded_elapsed
        blend = lambda x: (lambda u: u**3*(10-15*u+6*u*u))(np.clip(x, 0., 1.))
        w, lower, release = blend(t/1.5), blend((t-1.5)/.6), blend(release_progress)
        start_q, start_root = self.loaded_start
        goal = (1-w)*start_q+w*self.entry_pose
        pos = (1-lower)*start_root[:3]+lower*self.entry_position
        quat = (1-w)*start_root[3:]+w*self.entry_orientation
        quat /= np.linalg.norm(quat)
        error = np.zeros(self.model.nv)
        error[:3] = pos-self.data.qpos[self.root:self.root+3]
        mujoco.mju_subQuat(error[3:6], quat, self.data.qpos[self.root+3:self.root+7])
        error[self.dadr] = goal-self.data.qpos[self.qadr]
        auxiliary = np.zeros(self.model.nv)
        mujoco.mj_mulM(self.model, self.data, auxiliary, 900*error-60*self.data.qvel)
        self.data.qfrc_applied[:] = (1-release)*(auxiliary+self.data.qfrc_bias)
        self.peak_base_auxiliary_wrench = max(self.peak_base_auxiliary_wrench,
                                            float(np.abs(self.data.qfrc_applied[:6]).max()))
        pd = kp*(self.entry_target-self.data.qpos[self.qadr])-kd*self.data.qvel[self.dadr]
        self.data.qfrc_applied[self.dadr] = np.clip(
            self.data.qfrc_applied[self.dadr]+release*pd, -self.effort, self.effort)

    def check_entry_hold(self, target, dt):
        """Keep DOWN inhibited when the source V11 HOLD acceptance fails."""
        self.entry_running_s += dt
        step = float(np.max(np.abs(target-self.entry_previous_target)))
        self.entry_previous_target = target.copy()
        self.entry_window_peak_step = max(self.entry_window_peak_step, step)
        if self.entry_running_s < .5+dt:
            self.entry_peak_step = max(self.entry_peak_step, step)
        self.entry_sample_s += dt
        if self.entry_sample_s < self.cfg["step_dt"]-1.e-9:
            return
        self.entry_sample_s -= self.cfg["step_dt"]
        step = self.entry_window_peak_step
        self.entry_window_peak_step = 0.
        quat = self.data.qpos[self.root+3:self.root+7]
        orientation_error = 2*np.arccos(np.clip(abs(quat @ self.entry_reference_quat), 0., 1.))
        quiet = (min(self.foot_loads()) > 40. and np.linalg.norm(self.data.qvel[:3]) < .15
                 and np.linalg.norm(self.data.qvel[3:6]) < .5
                 and orientation_error < .25
                 and abs(self.data.qpos[self.root+2]-self.entry_reference_position[2]) < .04
                 and step < .065)
        self.entry_steady_s = self.entry_steady_s+self.cfg["step_dt"] if quiet else 0.
        if self.entry_running_s >= self.cfg.get("entry_initial_hold_s", 2.)-1.e-9:
            self.entry_accepted = self.entry_steady_s >= .2-1.e-9 and self.entry_peak_step < .065
            if not self.entry_accepted:
                raise RuntimeError("V11 entry continuity or free-support stability failed; DOWN inhibited")

    def receive(self, message, now=None):
        tag, phase, low, high = message.reserve
        phases = ((JUMP_RESET, JUMP_ENTRY, JUMP_HOLD, RUNNING, STOPPED) if self.jump_hold else
                  (PREPARING, RUNNING, STOPPED, TAKING_OVER, LOADED_HOLD, RELEASING))
        if (tag != SESSION_TAGS[self.cfg["policy_type"]] or phase not in phases or
                phase in (LOADED_HOLD, RELEASING) and self.entry_profile is None):
            with self.lock:
                self.ignored_commands += 1
            return
        values = np.array([[m.q, m.dq, m.kp, m.kd, m.tau] if m.mode else [0.]*5
                           for m in message.motor_cmd[:29]], dtype=float).T
        if values.shape != (5, 29) or not np.isfinite(values).all():
            if self.command_monitor.contract is not None:
                with self.lock:
                    self.contract_failure='Nonfinite or invalid contracted command'
                    self.packet=None
                raise ValueError(self.contract_failure)
            return
        # Reject rather than silently applying a different action transform
        # from training. Preparing gains may ramp; running gains must match.
        try:
            if phase != STOPPED:
                self.command_monitor.observe_command(values, now if now is not None else time.monotonic(),
                    (low,high),check_gains=phase in (RUNNING, JUMP_RESET, JUMP_ENTRY, JUMP_HOLD))
        except ValueError as error:
            # SDK callbacks may catch exceptions. Latch the fault so the main
            # physics loop also stops before using any previous command.
            with self.lock:
                self.contract_failure=str(error);self.packet=None
            raise
        with self.lock:
            self.packet = (values, phase, (low, high), time.monotonic() if now is None else now)
            self.commands_received += 1
            self.max_velocity_target = max(self.max_velocity_target, float(np.abs(values[1]).max()))

    def advance(self, now=None):
        now = time.monotonic() if now is None else now
        with self.lock:
            packet = self.packet
            fault = self.contract_failure
        if fault is not None:
            raise RuntimeError('Execution contract command rejected: '+fault)
        if packet is None:
            return False
        current, phase, session, received = packet
        if now-received > .5:
            if self.status not in ("disconnected", "stopped"):
                self.timeouts += 1
                self.status = "disconnected"
                self.blocked_session = session
                self.delay.clear()
            return False
        if phase == STOPPED:
            self.status = "stopped"
            self.blocked_session = session
            self.delay.clear()
            return False
        # Reconnection requires an explicit P/reset with a new session number.
        # Running/takeover packets must never start a newly launched simulator.
        if session == self.blocked_session:
            return False
        if session != self.session:
            if phase != (JUMP_RESET if self.jump_hold else PREPARING):
                self.status = "waiting_reset"
                return False
            self.session = session
            self.delay.clear()
            self.model.eq_data[self.support, 3:10] = self.data.qpos[self.root:self.root+7]
            if self.jump_hold:
                self.jump_hold.reset()
                self.status = "jump_reset"
            if self.entry_profile is not None:
                self.loaded_ready = self.entry_accepted = False
                self.loaded_quiet_s = self.loaded_elapsed = self.entry_running_s = 0.
                self.release_elapsed = self.loaded_check_elapsed = 0.
                self.entry_sample_s = self.entry_steady_s = self.entry_peak_step = self.entry_window_peak_step = 0.
                self.loaded_start = (self.data.qpos[self.qadr].copy(),
                                     self.data.qpos[self.root:self.root+7].copy())
                self.entry_previous_target = self.entry_target.copy()
        # C2: only P uses the reset fixture. R releases it on the first policy
        # command. Entry, hold, J and the landing all share free physics.
        supported = phase in (PREPARING, TAKING_OVER, RELEASING, JUMP_RESET)
        self.data.eq_active[self.support] = supported and self.entry_profile is None
        if self.jump_hold:
            if ((phase != JUMP_RESET and self.data.eq_active[self.support])
                    or np.any(self.data.qfrc_applied) or np.any(self.data.xfrc_applied)):
                raise RuntimeError("External support or force during free jump simulation")
            if phase == RUNNING and not self.jump_hold.started:
                if self.status != "jump_hold":
                    raise RuntimeError("Jump started before policy hold")
                self.jump_hold.started = True
                self.jump_hold.ready = False
            if phase != RUNNING and self.jump_hold.started:
                raise RuntimeError("Jump reset requires a new session")
            if phase == JUMP_HOLD and self.status not in ("jump_entry", "jump_hold"):
                raise RuntimeError("Jump hold requires a free policy entry")
            if phase == JUMP_ENTRY and self.status not in ("jump_reset", "initial_hold", "jump_entry"):
                raise RuntimeError("Jump entry requires a reset")
            if phase == JUMP_RESET and self.status in ("jump_entry", "jump_hold"):
                raise RuntimeError("Jump reset requires a new session")
        if self.entry_profile is not None and phase == RUNNING and self.entry_running_s == 0:
            if not self.loaded_ready:
                raise RuntimeError("V11 policy started before verified free double support")
        if phase in (JUMP_ENTRY, RUNNING) and self.first_policy_root_position is None:
            self.first_policy_root_position = self.data.qpos[self.root:self.root+3].tolist()
        self.status = {JUMP_RESET: "jump_reset", JUMP_ENTRY: "jump_entry", JUMP_HOLD: "jump_hold",
                       RELEASING: "releasing", LOADED_HOLD: "loaded_hold", TAKING_OVER: "taking_over",
                       PREPARING: "supported", RUNNING: "running"}[phase]
        if not self.delay:
            self.delay.extend(current.copy() for _ in range(self.delay.maxlen))
        else:
            self.delay.append(current)
        # The calibrated jump starts from the saved state, before any PD settling.
        # Keep publishing that state and priming the delay queue during the first
        # reset. Never rewind a running simulation or freeze a subsequent reset.
        if self.jump_hold_initial and phase in (PREPARING, JUMP_RESET) and self.data.time == 0:
            self.status = "initial_hold"
            return False
        q, dq, kp, kd, tau = self.delay[0]
        before_q=self.data.qpos[self.qadr].copy();before_dq=self.data.qvel[self.dadr].copy()
        if self.cfg["policy_type"] == "jump":
            self.model.actuator_gainprm[:, 0] = kp
            self.model.actuator_biasprm[:, 0] = kd*dq+tau
            self.model.actuator_biasprm[:, 1] = -kp
            self.model.actuator_biasprm[:, 2] = -kd
            self.data.ctrl[:] = q
        elif self.entry_profile is not None and phase == PREPARING:
            self.loaded_elapsed += self.model.opt.timestep
            self.reset_entry_fixture(kp, kd)
        elif self.entry_profile is not None and phase == RELEASING:
            self.release_elapsed += self.model.opt.timestep
            self.reset_entry_fixture(kp, kd, self.release_elapsed/.5)
        else:
            self.data.qfrc_applied[:] = 0.
            self.data.qfrc_applied[self.dadr] = np.clip(
                kp*(q-self.data.qpos[self.qadr])+kd*(dq-self.data.qvel[self.dadr])+tau, -self.effort, self.effort)
        mujoco.mj_step(self.model, self.data)
        if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
            raise FloatingPointError("Non-finite MuJoCo state")
        if self.entry_profile is not None:
            if phase == LOADED_HOLD:
                self.loaded_check_elapsed += self.model.opt.timestep
                self.loaded_hold_steps += 1
                self.check_loaded_support(self.model.opt.timestep)
                if self.loaded_check_elapsed > 3. and not self.loaded_ready:
                    raise RuntimeError("V11 free double support unavailable; policy was not started")
            elif phase == RUNNING and not self.entry_accepted:
                self.check_entry_hold(q, self.model.opt.timestep)
        self.command_monitor.observe_state(before_q,before_dq,self.delay[0],self.data.qpos[self.qadr])
        if self.jump_hold:
            self.jump_hold.observe(self, phase)
        if supported:
            self.prepare_steps += 1
            self.takeover_steps += phase == TAKING_OVER
            self.preparing_root_min = min(self.preparing_root_min, float(self.data.qpos[self.root+2]))
            self.preparing_root_max = max(self.preparing_root_max, float(self.data.qpos[self.root+2]))
        elif phase == RUNNING:
            self.running_steps += 1
        return True


def run(args, *, observe_step=None):
    from unitree_sdk2py.core import channel as sdk_channel
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_, LowCmd_
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_

    config = args.config or ROOT / f"apps/{args.app}/config/g1_{args.app}.json"
    cfg = json.loads(config.read_text())
    if cfg["policy_type"] != args.app:
        raise ValueError("Simulator/config application mismatch")
    jump_hold_initial = getattr(args, "jump_hold_initial", False)
    physics = MotionPhysics(cfg, args.model, jump_hold_initial=jump_hold_initial)
    hold = physics.jump_hold
    jump_wait = getattr(args, "jump_wait", None)
    if jump_wait is None:
        jump_wait = 1.5 if args.auto and hold else 0.
    if jump_wait and (not args.auto or not hold or not np.isfinite(jump_wait) or jump_wait < 0):
        raise ValueError("--jump-wait needs --auto, a jump policy hold and a finite nonnegative delay")
    model, data, qadr, dadr, root = physics.model, physics.data, physics.qadr, physics.dadr, physics.root
    pelvis = model.body("pelvis").id
    # SDK defaults to verbose config tracing. CycloneDDS 0.10.2's formatter
    # aborts under glibc FORTIFY=3; no config trace is needed by this bridge.
    sdk_channel.ChannelConfigHasInterface = sdk_channel.ChannelConfigHasInterface.replace(
        "<Verbosity>config</Verbosity>", "<Verbosity>none</Verbosity>")
    ChannelFactoryInitialize(args.domain, "lo")
    publisher = ChannelPublisher("rt/lowstate", LowState_)
    publisher.Init()
    subscriber = ChannelSubscriber("rt/lowcmd", LowCmd_)
    subscriber.Init(physics.receive, 1)
    state = unitree_hg_msg_dds__LowState_()
    state.mode_machine = 5
    lines = queue.Queue()
    controller = None
    reader = None
    policy_started = jump_sent = False
    controller_log = []
    duration = args.duration
    hold_announced = False
    # Start the remaining clip plus ten-second landing check at the J result.
    # Time spent on the fixed reference before J does not count.
    run_steps = 0
    startup = cfg.get("startup", {})
    startup_enabled = args.app == "claw" and startup.get("enabled", False)
    if args.auto and duration == 0:
        if hold:
            run_steps = round(((cfg["reference_frames"]-1-hold.frame)*cfg["step_dt"]+10.)/model.opt.timestep)
        duration = cfg["reference_frames"]*cfg["step_dt"] + 2
        if not jump_hold_initial:
            duration += cfg["reset_seconds"]
        if startup_enabled:
            duration += startup["stable_seconds"]
            if startup.get("mode", "compatible") == "frozen_reference":
                duration += startup["takeover_seconds"]
    if args.auto:
        controller = subprocess.Popen([str(ROOT / "g1"), args.app, "sim", "--domain", str(args.domain),
                                       "--config", str(config.resolve())], stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        def read_output():
            for line in controller.stdout:
                lines.put(line.rstrip())
        reader = threading.Thread(target=read_output, daemon=True)
        reader.start()
    window_context = nullcontext(None)
    if not args.headless:
        from mujoco import viewer
        window_context = viewer.launch_passive(model, data)
    start_position = data.qpos[root:root+3].copy()
    min_height = max_height = float(start_position[2])
    ticks = 0
    started = time.monotonic()
    deadline = started
    previous_status = "waiting"
    ignored_reported = False
    mode = "reset fixture until R, free policy hold until J" if hold else "base supported until controller Running phase"
    print(f"{args.app} MuJoCo DDS: domain={args.domain}, lo, dt={model.opt.timestep}; {mode}; timeout pauses physics", flush=True)
    if hold:
        load_mode = "recorded only" if hold.min_load is None else "required"
        print(f"Jump hold diagnostics: foot loads {load_mode}, base speed threshold {hold.params['max_base_speed_m_s']} m/s. "
              "J is an operator request; stability diagnostics do not block it.", flush=True)
    if jump_hold_initial:
        print("Jump simulation: holding the saved initial state until first policy command. "
              "Restart the simulator to repeat this start.", flush=True)
    try:
        with window_context as window:
            if window is not None:
                window.cam.distance = 3
                window.cam.elevation = -15
            while (physics.running_steps < run_steps if run_steps else not duration or data.time < duration):
                if window is not None and not window.is_running():
                    break
                while not lines.empty():
                    line = lines.get_nowait()
                    controller_log.append(line)
                    print(line, flush=True)
                    if "Ready. DRY RUN" in line:
                        controller.stdin.write("9p")
                        controller.stdin.flush()
                    if (startup_enabled and line.startswith("Startup stability ready.") or
                            not startup_enabled and "Target interpolation complete." in line):
                        controller.stdin.write("r")
                        controller.stdin.flush()
                    if hold and line.startswith("Jump hold active."):
                        hold_announced = True
                    if "motion policy ON" in line:
                        policy_started = True
                if controller is not None and controller.poll() is not None:
                    raise RuntimeError(f"C++ controller exited early: {controller.returncode}")
                if (args.auto and hold and hold_announced and not jump_sent
                        and hold.hold_seconds >= jump_wait-1e-9):
                    controller.stdin.write("j")
                    controller.stdin.flush()
                    jump_sent = True
                if args.auto and time.monotonic()-started > max(15., duration*3, (run_steps*model.opt.timestep+jump_wait)*3):
                    raise TimeoutError("Auto run did not complete within its wall-clock deadline")
                advanced = physics.advance()
                if physics.status != previous_status:
                    messages = {
                        "jump_reset": "Jump reset: base fixture ON. Wait for reset completion, then press R.",
                        "jump_entry": "Base support OFF: jump policy tracking its quiet prefix.",
                        "jump_hold": "Free policy hold. Keyboard J starts one jump on operator request.",
                        "initial_hold": "Physics paused at jump initial state. Wait for Target interpolation complete, then press r.",
                        "supported": "Base support ON: reset/hold. Wait for startup readiness before pressing r.",
                        "taking_over": "Base support ON: policy takeover; reference paused, closed-loop inference continues.",
                        "loaded_hold": "Base support OFF: checking V11 free double support before policy start.",
                        "releasing": "Base reset fixture fading: V11 free-support handover requested.",
                        "running": "Base support OFF: policy running.",
                        "disconnected": "LowCmd stale for over 500 ms: physics PAUSED. Restart controller if needed, then repeat the reset sequence.",
                        "stopped": "Controller stopped: physics PAUSED. A new P/reset session is required to resume.",
                        "waiting_reset": "Waiting for P/reset from this controller; ignoring an already-running session.",
                    }
                    print(messages.get(physics.status, physics.status), flush=True)
                    previous_status = physics.status
                if physics.ignored_commands and not ignored_reported:
                    print("Ignoring LowCmd from another application or an old controller build. Rebuild claw/jump and use the same --domain.", flush=True)
                    ignored_reported = True
                if advanced:
                    if observe_step is not None:
                        observe_step(physics)
                    min_height = min(min_height, float(data.qpos[root+2]))
                    max_height = max(max_height, float(data.qpos[root+2]))
                # Publish pelvis IMU explicitly; torso IMU is a different frame.
                if ticks % max(1, round(.002/model.opt.timestep)) == 0:
                    for i, motor in enumerate(state.motor_state[:29]):
                        motor.q, motor.dq = float(data.qpos[qadr[i]]), float(data.qvel[dadr[i]])
                    state.imu_state.quaternion = data.qpos[root+3:root+7].tolist()
                    state.imu_state.gyroscope = read_pelvis_gyro(cfg, model, data, pelvis).tolist()
                    state.reserve = physics.loaded_state_reserve()
                    state.tick = ticks
                    publisher.Write(state)
                if window is not None and ticks % max(1, round(.02/model.opt.timestep)) == 0:
                    window.cam.lookat[:] = data.qpos[root:root+3]
                    window.sync()
                ticks += 1
                deadline += model.opt.timestep
                time.sleep(max(0., deadline-time.monotonic()))
    except Exception as error:
        if args.output:
            args.output.parent.mkdir(parents=True,exist_ok=True)
            args.output.write_text(json.dumps(dict(app=args.app,accepted=False,completed=False,
                jump_hold_initial=jump_hold_initial,
                jump_hold=hold.report() if hold else None,
                simulation_seconds=float(data.time),failure=str(error),
                position_execution=physics.command_monitor.report()),indent=2)+'\n')
        raise
    finally:
        if controller is not None:
            if controller.poll() is None:
                try:
                    controller.stdin.write(" ")
                    controller.stdin.flush()
                    controller.wait(timeout=3)
                except (BrokenPipeError, subprocess.TimeoutExpired):
                    controller.terminate()
                    controller.wait(timeout=3)
            reader.join(timeout=1)
        subscriber.Close()
        publisher.Close()
    summary = dict(app=args.app, simulation_seconds=float(data.time), commands_received=physics.commands_received,
                   jump_hold_initial=jump_hold_initial,
                   jump_hold=hold.report() if hold else None,
                   policy_started=physics.first_policy_root_position is not None, controller_exit=None if controller is None else controller.returncode,
                   finite=True, root_height_range=[min_height, max_height], final_root_position=data.qpos[root:root+3].tolist(),
                   displacement=(data.qpos[root:root+3]-start_position).tolist(), max_velocity_target=physics.max_velocity_target,
                   preparing_steps=physics.prepare_steps, takeover_steps=physics.takeover_steps, running_steps=physics.running_steps,
                   command_timeouts=physics.timeouts, ignored_commands=physics.ignored_commands,
                   preparing_root_height_range=[physics.preparing_root_min, physics.preparing_root_max],
                   first_policy_root_position=physics.first_policy_root_position,
                   loaded_entry=None if physics.entry_profile is None else dict(
                       free_support_ready=physics.loaded_ready, free_support_steps=physics.loaded_hold_steps,
                       foot_loads_n=physics.loaded_loads, hold_accepted=physics.entry_accepted,
                       peak_initial_target_step_rad=physics.entry_peak_step,
                       peak_reset_base_auxiliary_wrench=physics.peak_base_auxiliary_wrench,
                       reset_fixture_scope="PREPARING fixture held until R, faded during Releasing; zero base auxiliary force throughout LoadedHold/Running"),
                   position_execution=physics.command_monitor.report(),
                   scope="DDS deployment integration; motion quality requires the source acceptance evaluator")
    print(json.dumps(summary, indent=2), flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2)+"\n")
        args.output.with_suffix(".controller.log").write_text("\n".join(controller_log)+"\n")
    if args.auto and (not policy_started or controller.returncode or physics.running_steps < run_steps
                      or hold and not hold.started):
        raise RuntimeError("Auto integration check failed: policy did not start or controller failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", choices=("claw", "jump"), required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--domain", type=int, default=1)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--auto", action="store_true")
    parser.add_argument("--jump-wait", type=float, default=None,
                        help="C2 --auto only: seconds in policy hold before sending J (default 1.5; zero sends immediately)")
    parser.add_argument("--jump-hold-initial", action="store_true",
                        help="Jump simulation only: pause physics during the first reset and start from the saved pose")
    parser.add_argument("--duration", type=float, default=0., help="Physics seconds; zero runs continuously (auto: complete reference plus hold)")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.domain <= 0 or not np.isfinite(args.duration) or args.duration < 0:
        parser.error("Use a positive simulation domain and a finite nonnegative duration")
    run(args)


if __name__ == "__main__":
    main()
