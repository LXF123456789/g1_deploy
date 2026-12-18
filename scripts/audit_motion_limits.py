#!/usr/bin/env python3
"""Audit current claw/jump DDS sim-to-sim limits without changing control targets.

G1_SIM_PYTHON=/path/to/python python3 scripts/audit_motion_limits.py --app jump
Uses a positive loopback DDS domain, runs the complete reference, and writes
per-joint limits/torque statistics alongside the usual simulation summary.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import shutil
import sys
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]


def prepare_runtime(script=__file__):
    interpreter = os.environ.get("G1_SIM_PYTHON") or sys.executable
    interpreter = shutil.which(interpreter)
    if interpreter is None:
        raise SystemExit("G1_SIM_PYTHON interpreter not found")
    if os.environ.pop("_G1_LIMIT_AUDIT_RUNTIME", None) == "1":
        return
    env = os.environ.copy()
    env["_G1_LIMIT_AUDIT_RUNTIME"] = "1"
    env.pop("PYTHONHOME", None)
    persistent = Path(env.get("G1_DEPS_DIR") or Path.home()/".local/share/g1-deploy"/platform.machine())
    for directory in (persistent, ROOT/".deps"):
        if (directory/"cyclonedds/lib/libddsc.so").is_file():
            env["LD_LIBRARY_PATH"] = str(directory/"cyclonedds/lib")+os.pathsep+env.get("LD_LIBRARY_PATH", "")
            break
    if (ROOT/".python-deps").is_dir():
        env["PYTHONPATH"] = str(ROOT/".python-deps")+os.pathsep+env.get("PYTHONPATH", "")
    os.execve(interpreter, [interpreter, "-u", str(Path(script).resolve()), *sys.argv[1:]], env)


class LimitStatistics:
    """Only observes arrays; does not clamp, stop, or modify commands/physics."""
    def __init__(self, cfg, model, qadr):
        import numpy as np
        self.cfg = cfg
        names = [None]*29
        for name, motor in zip(cfg["joint_names"], cfg["joint_ids_map"]):
            names[motor] = name
        self.names = names
        joints = [model.joint(name).id for name in names]
        self.ranges = model.jnt_range[joints].copy()
        self.limited = model.jnt_limited[joints].astype(bool)
        self.effort = np.asarray(cfg["effort_limit"])
        self.angle_tolerance = 1e-4
        self.torque_tolerance = 1e-5
        self.buckets = {}
        self.physics_dt = float(cfg.get('physics_dt', .001))
        if not math.isfinite(self.physics_dt) or self.physics_dt<=0:
            raise ValueError('Invalid audit physics timestep')
        self.last_stage = self.last_time = None

    def observe(self, stage, simulation_time, command, q_before, dq_before, q_after, applied_torque):
        import numpy as np
        if stage not in self.buckets:
            self.buckets[stage] = dict(
                samples=0, target_min=np.full(29, np.inf), target_max=np.full(29, -np.inf),
                q_min=np.full(29, np.inf), q_max=np.full(29, -np.inf),
                target_excess=np.zeros(29), q_excess=np.zeros(29),
                requested_peak=np.zeros(29), applied_peak=np.zeros(29),
                target_over=np.zeros(29, dtype=np.int64), q_over=np.zeros(29, dtype=np.int64),
                requested_over=np.zeros(29, dtype=np.int64), applied_over=np.zeros(29, dtype=np.int64),
                at_limit=np.zeros(29, dtype=np.int64), first_events={},
                requested_run=np.zeros(29,dtype=np.int64), requested_longest=np.zeros(29,dtype=np.int64),
                at_limit_run=np.zeros(29,dtype=np.int64), at_limit_longest=np.zeros(29,dtype=np.int64))
        b = self.buckets[stage]
        if self.last_stage!=stage or (self.last_time is not None and
            abs(simulation_time-self.last_time-self.physics_dt)>self.physics_dt*1e-4):
            b['requested_run'][:]=0; b['at_limit_run'][:]=0
        q, dq, kp, kd, tau = command
        requested = kp*(q-q_before)+kd*(dq-dq_before)+tau
        target_excess = np.where(self.limited, np.maximum(self.ranges[:, 0]-q, q-self.ranges[:, 1]), 0).clip(0)
        q_excess = np.where(self.limited, np.maximum(self.ranges[:, 0]-q_after, q_after-self.ranges[:, 1]), 0).clip(0)
        target_over, q_over = target_excess > self.angle_tolerance, q_excess > self.angle_tolerance
        requested_over = np.abs(requested) > self.effort+self.torque_tolerance
        applied_over = np.abs(applied_torque) > self.effort+self.torque_tolerance
        b["samples"] += 1
        for key, values, operation in (
            ("target_min", q, np.minimum), ("target_max", q, np.maximum),
            ("q_min", q_after, np.minimum), ("q_max", q_after, np.maximum),
            ("target_excess", target_excess, np.maximum), ("q_excess", q_excess, np.maximum),
            ("requested_peak", np.abs(requested), np.maximum),
            ("applied_peak", np.abs(applied_torque), np.maximum)):
            b[key] = operation(b[key], values)
        for key, mask in (("target_over", target_over), ("q_over", q_over),
                          ("requested_over", requested_over), ("applied_over", applied_over)):
            b[key] += mask
            if np.any(mask) and key not in b["first_events"]:
                b["first_events"][key] = dict(time_s=float(simulation_time),
                    joints=[self.names[i] for i in np.flatnonzero(mask)])
        at_limit=np.abs(applied_torque) >= self.effort-self.torque_tolerance
        b["at_limit"] += at_limit
        b['requested_run']=np.where(requested_over,b['requested_run']+1,0)
        b['requested_longest']=np.maximum(b['requested_longest'],b['requested_run'])
        b['at_limit_run']=np.where(at_limit,b['at_limit_run']+1,0)
        b['at_limit_longest']=np.maximum(b['at_limit_longest'],b['at_limit_run'])
        self.last_stage=stage;self.last_time=simulation_time

    def report(self):
        result = dict(angle_tolerance_rad=self.angle_tolerance, torque_tolerance_nm=self.torque_tolerance,
                      angle_limits_source="loaded simulation model jnt_range/jnt_limited, in DDS motor order",
                      requested_torque_definition="kp*(target_q - q_before_step) + kd*(target_dq - dq_before_step) + tau_ff; implicit solver can change actuator force",
                      applied_torque_definition="claw: bounded qfrc_applied; jump: qfrc_actuator, excludes contact and equality constraint forces",
                      physics_dt_s=self.physics_dt,
                      projection_metrics_available=False,
                      projection_note='DDS audit sees executed targets only; no unprojected policy target was recorded',
                      duration_note='Longest runs use contiguous physics samples; cumulative durations are not continuous durations',
                      stages={})
        for stage, b in self.buckets.items():
            joints = []
            for i, name in enumerate(self.names):
                joints.append(dict(name=name, motor_id=i, joint_limited=bool(self.limited[i]),
                    joint_lower_rad=float(self.ranges[i, 0]), joint_upper_rad=float(self.ranges[i, 1]),
                    effort_limit_nm=float(self.effort[i]),
                    target_range_rad=[float(b["target_min"][i]), float(b["target_max"][i])],
                    measured_range_rad=[float(b["q_min"][i]), float(b["q_max"][i])],
                    max_target_violation_rad=float(b["target_excess"][i]),
                    max_measured_violation_rad=float(b["q_excess"][i]),
                    max_requested_torque_nm=float(b["requested_peak"][i]),
                    max_applied_torque_nm=float(b["applied_peak"][i]),
                    target_violation_samples=int(b["target_over"][i]),
                    measured_violation_samples=int(b["q_over"][i]),
                    requested_torque_over_limit_samples=int(b["requested_over"][i]),
                    applied_torque_over_limit_samples=int(b["applied_over"][i]),
                    applied_at_limit_samples=int(b["at_limit"][i]),
                    requested_over_cumulative_s=float(b['requested_over'][i]*self.physics_dt),
                    requested_over_longest_contiguous_s=float(b['requested_longest'][i]*self.physics_dt),
                    applied_at_limit_cumulative_s=float(b['at_limit'][i]*self.physics_dt),
                    applied_at_limit_longest_contiguous_s=float(b['at_limit_longest'][i]*self.physics_dt)))
            result["stages"][stage] = dict(physics_samples=b["samples"], first_events=b["first_events"],
                joints_with_target_violation=sum(j["target_violation_samples"] > 0 for j in joints),
                joints_with_measured_violation=sum(j["measured_violation_samples"] > 0 for j in joints),
                joints_with_requested_torque_over_limit=sum(j["requested_torque_over_limit_samples"] > 0 for j in joints),
                joints_with_applied_torque_over_limit=sum(j["applied_torque_over_limit_samples"] > 0 for j in joints),
                max_target_violation_rad=max(j["max_target_violation_rad"] for j in joints),
                max_measured_violation_rad=max(j["max_measured_violation_rad"] for j in joints),
                joints=joints)
        return result


def main():
    prepare_runtime()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", choices=("claw", "jump"), required=True)
    parser.add_argument("--domain", type=int, default=101)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--duration", type=float, default=0.)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.domain <= 0 or not math.isfinite(args.duration) or args.duration < 0:
        parser.error("Use a positive simulation domain and nonnegative duration")
    config = (args.config or ROOT/f"apps/{args.app}/config/g1_{args.app}.json").resolve()
    output = args.output or ROOT/f"diagnostics/{args.app}_limits_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(config.read_text())
    model_path = (config.parent/cfg["policy_path"]).resolve()
    spec = importlib.util.spec_from_file_location("motion_limits_sim", ROOT/"apps/simulation/motion_sim.py")
    simulation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(simulation)
    observers = []

    class AuditedPhysics(simulation.MotionPhysics):
        def __init__(self, *positional, **keywords):
            super().__init__(*positional, **keywords)
            self.audit = LimitStatistics(self.cfg, self.model, self.qadr)
            observers.append(self.audit)

        def advance(self, now=None):
            q = self.data.qpos[self.qadr].copy()
            dq = self.data.qvel[self.dadr].copy()
            advanced = super().advance(now)
            if advanced:
                forces = self.data.qfrc_applied if self.cfg["policy_type"] == "claw" else self.data.qfrc_actuator
                self.audit.observe(self.status, self.data.time, self.delay[0], q, dq,
                                   self.data.qpos[self.qadr], forces[self.dadr])
            return advanced

    simulation.MotionPhysics = AuditedPhysics
    status = "failed"
    try:
        simulation.run(argparse.Namespace(app=args.app, domain=args.domain, config=config,
            model=None, duration=args.duration, headless=True, auto=True,
            output=output.with_name(output.stem+"_dds.json")))
        status = "completed"
    finally:
        report = dict(app=args.app, run_status=status, config=str(config), settings=cfg,
            policy_path=str(model_path), policy_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),
            reference_sha256=hashlib.sha256((config.parent/cfg["reference_path"]).read_bytes()).hexdigest(),
            observation_only=True, limits=observers[0].report() if observers else None)
        output.write_text(json.dumps(report, indent=2)+"\n")
        print(f"Limit audit: {output}", flush=True)


if __name__ == "__main__":
    main()
