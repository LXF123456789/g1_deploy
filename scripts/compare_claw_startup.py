#!/usr/bin/env python3
"""Compare legacy entry and smooth takeover using identical v8 artifacts and MuJoCo.

G1_SIM_PYTHON=/path/to/python python3 scripts/compare_claw_startup.py
Runs C++ DDS controllers on positive loopback domains; does not change artifacts.
The first onset window includes supported takeover; the free-motion window starts
after weld release, so both phases are reported rather than conflated.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def prepare_runtime():
    interpreter = shutil.which(os.environ.get("G1_SIM_PYTHON") or sys.executable)
    if interpreter is None:
        raise SystemExit("G1_SIM_PYTHON interpreter not found")
    if os.environ.pop("_G1_STARTUP_COMPARE_RUNTIME", None) == "1":
        return
    env = os.environ.copy()
    env["_G1_STARTUP_COMPARE_RUNTIME"] = "1"
    env.pop("PYTHONHOME", None)
    persistent = Path(env.get("G1_DEPS_DIR") or Path.home()/".local/share/g1-deploy"/platform.machine())
    for directory in (persistent, ROOT/".deps"):
        if (directory/"cyclonedds/lib/libddsc.so").is_file():
            env["LD_LIBRARY_PATH"] = str(directory/"cyclonedds/lib")+os.pathsep+env.get("LD_LIBRARY_PATH", "")
            break
    if (ROOT/".python-deps").is_dir():
        env["PYTHONPATH"] = str(ROOT/".python-deps")+os.pathsep+env.get("PYTHONPATH", "")
    os.execve(interpreter, [interpreter, "-u", str(Path(__file__).resolve()), *sys.argv[1:]], env)


def run_variant(args):
    import mujoco
    import numpy as np
    spec = importlib.util.spec_from_file_location("claw_startup_sim", ROOT/"apps/simulation/motion_sim.py")
    simulation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(simulation)
    observers = []

    class ObservedPhysics(simulation.MotionPhysics):
        def __init__(self, *positional, **keywords):
            super().__init__(*positional, **keywords)
            self.pelvis = self.model.body("pelvis").id
            self.previous_command = None
            self.policy_onset_time = self.release_time = None
            self.release_snapshot = None
            self.onset_step = None
            self.windows = {}
            observers.append(self)

        def receive(self, message, now=None):
            super().receive(message, now)
            if args.release_on_takeover:
                # Diagnostic only: release on the explicit takeover phase while
                # the controller still freezes reference time and fades actions.
                with self.lock:
                    if self.packet is not None and self.packet[1] == simulation.TAKING_OVER:
                        command, _, session, received = self.packet
                        self.packet = (command, simulation.RUNNING, session, received)

        def advance(self, now=None):
            before_q = self.data.qpos[self.qadr].copy()
            before_dq = self.data.qvel[self.dadr].copy()
            before_quat = self.data.qpos[self.root+3:self.root+7].copy()
            before_angular = np.zeros(6)
            mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self.pelvis, before_angular, 1)
            before_contacts = [dict(
                body1=self.model.body(self.model.geom_bodyid[c.geom1]).name,
                body2=self.model.body(self.model.geom_bodyid[c.geom2]).name,
                distance_m=float(c.dist)) for c in self.data.contact]
            advanced = super().advance(now)
            if not advanced:
                return False
            command = self.delay[0][0]
            step = np.zeros(29) if self.previous_command is None else np.abs(command-self.previous_command)
            if self.status in ("taking_over", "running") and self.policy_onset_time is None:
                self.policy_onset_time = float(self.data.time)
                self.onset_step = step.tolist()
            if self.status == "running" and self.release_time is None:
                self.release_time = float(self.data.time)
                q, dq, kp, kd, tau = self.delay[0]
                self.release_snapshot = dict(
                    description="State immediately before the first free physics step; command used for that step",
                    joint_names=[self.model.joint(self.model.dof_jntid[i]).name for i in self.dadr],
                    q=before_q.tolist(), dq=before_dq.tolist(), target_q=q.tolist(), target_dq=dq.tolist(),
                    kp=kp.tolist(), kd=kd.tolist(), tau_ff=tau.tolist(),
                    requested_torque=(kp*(q-before_q)+kd*(dq-before_dq)+tau).tolist(),
                    root_quaternion_wxyz=before_quat.tolist(), body_omega=before_angular[:3].tolist(),
                    contacts=before_contacts)
            angular = np.zeros(6)
            mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self.pelvis, angular, 1)
            orientation = self.data.qpos[self.root+3:self.root+7]
            w, x, y, z = orientation/np.linalg.norm(orientation)
            yaw = float(np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z)))
            tilt = float(np.arccos(np.clip(1-2*(x*x+y*y), -1., 1.)))
            for name, start in (("first_policy_second", self.policy_onset_time),
                                ("first_free_motion_second", self.release_time)):
                if start is None or self.data.time-start >= 1.:
                    continue
                b = self.windows.setdefault(name, dict(samples=0, max_target_step_rad=0.,
                    max_arm_target_step_rad=0., max_joint_speed_rad_s=0., max_arm_speed_rad_s=0.,
                    max_body_angular_speed_rad_s=0., max_body_tilt_rad=0., initial_yaw_rad=yaw,
                    max_yaw_change_rad=0., root_height_range=[float("inf"), float("-inf")]))
                speed = np.abs(self.data.qvel[self.dadr])
                b["samples"] += 1
                for key, value in (("max_target_step_rad", step.max()),
                    ("max_arm_target_step_rad", step[15:].max()), ("max_joint_speed_rad_s", speed.max()),
                    ("max_arm_speed_rad_s", speed[15:].max()),
                    ("max_body_angular_speed_rad_s", np.linalg.norm(angular[:3])),
                    ("max_body_tilt_rad", tilt),
                    ("max_yaw_change_rad", abs(np.arctan2(np.sin(yaw-b["initial_yaw_rad"]), np.cos(yaw-b["initial_yaw_rad"]))))):
                    b[key] = max(b[key], float(value))
                z = float(self.data.qpos[self.root+2])
                b["root_height_range"] = [min(b["root_height_range"][0], z), max(b["root_height_range"][1], z)]
            self.previous_command = command.copy()
            return True

    simulation.MotionPhysics = ObservedPhysics
    run_status, error = "completed", None
    try:
        simulation.run(argparse.Namespace(app="claw", config=args.config.resolve(), domain=args.domain,
            model=None, headless=True, auto=True, duration=args.duration,
            output=args.output.with_name(args.output.stem+"_dds.json")))
    except (RuntimeError, TimeoutError) as exc:
        # A bounded safety-gate rejection is a useful comparison outcome.
        # Preserve the observed windows even when no free-motion phase occurs.
        run_status, error = "controller_or_simulation_rejected", str(exc)
    physics = observers[0]
    cfg = physics.cfg
    quat = physics.data.qpos[physics.root+3:physics.root+7]
    tilt = float(np.arccos(np.clip(1-2*(quat[1]**2+quat[2]**2)/np.dot(quat,quat), -1., 1.)))
    artifact = lambda key: hashlib.sha256((args.config.resolve().parent/Path(cfg[key])).read_bytes()).hexdigest()
    result = dict(variant=args.variant, run_status=run_status, error=error,
        mujoco_version=mujoco.__version__, policy_sha256=artifact("policy_path"),
        reference_sha256=artifact("reference_path"), physics_dt=cfg["physics_dt"],
        simulation_seconds=float(physics.data.time), policy_onset_time_s=physics.policy_onset_time,
        diagnostic_release_on_takeover=args.release_on_takeover,
        final_root_position=physics.data.qpos[physics.root:physics.root+3].tolist(),
        final_root_quaternion_wxyz=quat.tolist(), final_body_tilt_rad=tilt,
        release_time_s=physics.release_time, takeover_steps=physics.takeover_steps,
        release_snapshot=physics.release_snapshot,
        onset_target_step_rad=physics.onset_step,
        max_onset_target_step_rad=max(physics.onset_step or [0]), windows=physics.windows,
        command_timeouts=physics.timeouts,
        scope="Observed physics-step command differences in one DDS run; not task-quality acceptance")
    args.output.write_text(json.dumps(result, indent=2)+"\n")


def main():
    prepare_runtime()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT/"apps/claw/config/g1_claw.json")
    parser.add_argument("--domain", type=int, default=113)
    parser.add_argument("--duration", type=float, default=12.)
    parser.add_argument("--output", type=Path, default=ROOT/"diagnostics/claw_startup_comparison/comparison.json")
    parser.add_argument("--variant", choices=("legacy", "takeover"), help=argparse.SUPPRESS)
    parser.add_argument("--release-on-takeover", action="store_true", help="Diagnostic: release weld on takeover rather than Running")
    args = parser.parse_args()
    if args.domain <= 0 or args.duration < 6:
        parser.error("Use a positive loopback domain and duration >= 6 physics seconds")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.variant:
        run_variant(args)
        return
    cfg = json.loads(args.config.read_text())
    for key in ("policy_path", "reference_path", "simulation_model"):
        cfg[key] = str((args.config.resolve().parent/cfg[key]).resolve())
    reports = {}
    for offset, variant in enumerate(("legacy", "takeover")):
        config = json.loads(json.dumps(cfg))
        config["startup"]["enabled"] = variant == "takeover"
        # This tool explicitly reproduces the frozen-reference experiment,
        # independently of the compatible default used by normal claw sim.
        config["startup"]["mode"] = "frozen_reference"
        config_path = args.output.parent/f"{variant}_config.json"
        config_path.write_text(json.dumps(config, indent=2)+"\n")
        output = args.output.parent/f"{variant}.json"
        with output.with_suffix(".run.log").open("w") as log:
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--variant", variant,
                "--config", str(config_path), "--domain", str(args.domain+offset),
                "--duration", str(args.duration), "--output", str(output),
                *(["--release-on-takeover"] if args.release_on_takeover else [])], stdout=log, stderr=subprocess.STDOUT, check=True)
        reports[variant] = json.loads(output.read_text())
        print(f"{variant}: {output}", flush=True)
    reports["identical_artifacts"] = all(reports["legacy"][key] == reports["takeover"][key]
        for key in ("policy_sha256", "reference_sha256", "mujoco_version", "physics_dt"))
    args.output.write_text(json.dumps(reports, indent=2)+"\n")
    print(f"Startup comparison: {args.output}", flush=True)


if __name__ == "__main__":
    main()
