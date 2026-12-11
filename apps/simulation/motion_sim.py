"""MuJoCo DDS bridge for the claw/jump robot profiles, with optional auto smoke run.

Start this simulator, then ./g1 claw|jump sim in another terminal. --auto starts
the same C++ controller and sends 9 -> p -> wait -> r through its keyboard pipe.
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
PREPARING, RUNNING, STOPPED, TAKING_OVER = 1, 2, 3, 4
_contract_spec=importlib.util.spec_from_file_location(
    '_deployment_position_contract',Path(__file__).with_name('position_contract.py'))
_contract_module=importlib.util.module_from_spec(_contract_spec)
_contract_spec.loader.exec_module(_contract_module)


def load_model(cfg, model_path=None):
    path = Path(model_path or cfg["simulation_model"]).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Training robot not found: {path}; set --model to the relocated URDF/MJCF")
    spec = mujoco.MjSpec.from_file(str(path))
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
    model.geom_friction[:] = [1., .005, .0001] if cfg["policy_type"] == "claw" else [.6, .005, .0001]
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
    support = model.equality("deployment_base_support").id
    model.eq_data[support, :3] = 0
    model.eq_data[support, 3:10] = data.qpos[root:root+7]
    mujoco.mj_forward(model, data)
    return model, data, qadr, dadr, root


class MotionPhysics:
    """Supported reset/takeover, explicitly released policy, frozen disconnect."""
    def __init__(self, cfg, model_path=None):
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

    def receive(self, message, now=None):
        tag, phase, low, high = message.reserve
        if tag != SESSION_TAGS[self.cfg["policy_type"]] or phase not in (PREPARING, RUNNING, STOPPED, TAKING_OVER):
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
                    (low,high),check_gains=phase==RUNNING)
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
            if phase != PREPARING:
                self.status = "waiting_reset"
                return False
            self.session = session
            self.delay.clear()
            self.model.eq_data[self.support, 3:10] = self.data.qpos[self.root:self.root+7]
        # A weld is binary: takeover continues full supported physics and state
        # feedback. Only the controller's explicit Running phase releases it.
        supported = phase in (PREPARING, TAKING_OVER)
        self.data.eq_active[self.support] = supported
        if phase == RUNNING and self.first_policy_root_position is None:
            self.first_policy_root_position = self.data.qpos[self.root:self.root+3].tolist()
        self.status = "taking_over" if phase == TAKING_OVER else "supported" if supported else "running"
        if not self.delay:
            self.delay.extend(current.copy() for _ in range(self.delay.maxlen))
        else:
            self.delay.append(current)
        q, dq, kp, kd, tau = self.delay[0]
        before_q=self.data.qpos[self.qadr].copy();before_dq=self.data.qvel[self.dadr].copy()
        if self.cfg["policy_type"] == "jump":
            self.model.actuator_gainprm[:, 0] = kp
            self.model.actuator_biasprm[:, 0] = kd*dq+tau
            self.model.actuator_biasprm[:, 1] = -kp
            self.model.actuator_biasprm[:, 2] = -kd
            self.data.ctrl[:] = q
        else:
            self.data.qfrc_applied[self.dadr] = np.clip(
                kp*(q-self.data.qpos[self.qadr])+kd*(dq-self.data.qvel[self.dadr])+tau, -self.effort, self.effort)
        mujoco.mj_step(self.model, self.data)
        if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
            raise FloatingPointError("Non-finite MuJoCo state")
        self.command_monitor.observe_state(before_q,before_dq,self.delay[0],self.data.qpos[self.qadr])
        if supported:
            self.prepare_steps += 1
            self.takeover_steps += phase == TAKING_OVER
            self.preparing_root_min = min(self.preparing_root_min, float(self.data.qpos[self.root+2]))
            self.preparing_root_max = max(self.preparing_root_max, float(self.data.qpos[self.root+2]))
        else:
            self.running_steps += 1
        return True


def run(args):
    from unitree_sdk2py.core import channel as sdk_channel
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_, LowCmd_
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_

    config = args.config or ROOT / f"apps/{args.app}/config/g1_{args.app}.json"
    cfg = json.loads(config.read_text())
    if cfg["policy_type"] != args.app:
        raise ValueError("Simulator/config application mismatch")
    physics = MotionPhysics(cfg, args.model)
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
    policy_started = False
    controller_log = []
    duration = args.duration
    startup = cfg.get("startup", {})
    startup_enabled = args.app == "claw" and startup.get("enabled", False)
    if args.auto and duration == 0:
        duration = cfg["reset_seconds"] + cfg["reference_frames"]*cfg["step_dt"] + 2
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
    print(f"{args.app} MuJoCo DDS: domain={args.domain}, lo, dt={model.opt.timestep}; base supported until controller Running phase; timeout pauses physics", flush=True)
    try:
        with window_context as window:
            if window is not None:
                window.cam.distance = 3
                window.cam.elevation = -15
            while not duration or data.time < duration:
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
                    if "motion policy ON" in line:
                        policy_started = True
                if controller is not None and controller.poll() is not None:
                    raise RuntimeError(f"C++ controller exited early: {controller.returncode}")
                if args.auto and time.monotonic()-started > max(15., duration*3):
                    raise TimeoutError("Auto run did not complete within its wall-clock deadline")
                advanced = physics.advance()
                if physics.status != previous_status:
                    messages = {
                        "supported": "Base support ON: reset/hold. Wait for startup readiness before pressing r.",
                        "taking_over": "Base support ON: policy takeover; reference paused, closed-loop inference continues.",
                        "running": "Base support OFF: policy running; free motion starts.",
                        "disconnected": "LowCmd stale for over 500 ms: physics PAUSED. Restart controller if needed, then 9 -> p -> wait -> r.",
                        "stopped": "Controller stopped: physics PAUSED. A new P/reset session is required to resume.",
                        "waiting_reset": "Waiting for P/reset from this controller; ignoring an already-running session.",
                    }
                    print(messages.get(physics.status, physics.status), flush=True)
                    previous_status = physics.status
                if physics.ignored_commands and not ignored_reported:
                    print("Ignoring LowCmd from another application or an old controller build. Rebuild claw/jump and use the same --domain.", flush=True)
                    ignored_reported = True
                if advanced:
                    min_height = min(min_height, float(data.qpos[root+2]))
                    max_height = max(max_height, float(data.qpos[root+2]))
                # Publish pelvis IMU explicitly; torso IMU is a different frame.
                if ticks % max(1, round(.002/model.opt.timestep)) == 0:
                    for i, motor in enumerate(state.motor_state[:29]):
                        motor.q, motor.dq = float(data.qpos[qadr[i]]), float(data.qvel[dadr[i]])
                    state.imu_state.quaternion = data.qpos[root+3:root+7].tolist()
                    velocity = np.zeros(6)
                    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, pelvis, velocity, 1)
                    state.imu_state.gyroscope = velocity[:3].tolist()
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
                   policy_started=physics.running_steps > 0, controller_exit=None if controller is None else controller.returncode,
                   finite=True, root_height_range=[min_height, max_height], final_root_position=data.qpos[root:root+3].tolist(),
                   displacement=(data.qpos[root:root+3]-start_position).tolist(), max_velocity_target=physics.max_velocity_target,
                   preparing_steps=physics.prepare_steps, takeover_steps=physics.takeover_steps, running_steps=physics.running_steps,
                   command_timeouts=physics.timeouts, ignored_commands=physics.ignored_commands,
                   preparing_root_height_range=[physics.preparing_root_min, physics.preparing_root_max],
                   first_policy_root_position=physics.first_policy_root_position,
                   position_execution=physics.command_monitor.report(),
                   scope="DDS deployment integration; motion quality requires the source acceptance evaluator")
    print(json.dumps(summary, indent=2), flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2)+"\n")
        args.output.with_suffix(".controller.log").write_text("\n".join(controller_log)+"\n")
    if args.auto and (not policy_started or controller.returncode):
        raise RuntimeError("Auto integration check failed: policy did not start or controller failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", choices=("claw", "jump"), required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--domain", type=int, default=1)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--auto", action="store_true")
    parser.add_argument("--duration", type=float, default=0., help="Physics seconds; zero runs continuously (auto: complete reference plus hold)")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.domain <= 0 or not np.isfinite(args.duration) or args.duration < 0:
        parser.error("Use a positive simulation domain and a finite nonnegative duration")
    run(args)


if __name__ == "__main__":
    main()
