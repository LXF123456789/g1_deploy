"""Score a DDS jump from a free C2 policy hold with SuperMimic's rollout checks.

The simulator and C++ policy run normally. The observer reads the deployed
model at 1 kHz, and only the offline scoring function needs the training repo.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

from audit_motion_limits import prepare_runtime

ROOT = Path(__file__).resolve().parents[1]


def main():
    prepare_runtime(__file__)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", type=int, default=1)
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument("--jump-wait", type=float, default=1.5, help="Seconds in policy hold before automated J")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--supermimic", type=Path, default=ROOT.parent / "supermimic")
    args = parser.parse_args()
    if args.domain <= 0:
        parser.error("Use a positive simulation domain")
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(args.supermimic / "src"))
    import numpy as np
    import mujoco
    from apps.simulation import motion_sim
    from supermimic.scripts.evaluate_jump import score_rollout

    config = ROOT / "apps/jump/config/g1_jump.json"
    cfg = json.loads(config.read_text())
    if not cfg.get("jump_policy_hold"):
        parser.error("This validation requires a jump policy hold")
    dec = round(cfg["step_dt"] / cfg["physics_dt"])
    rows = []
    contacts = np.empty((dec, 2), dtype=bool)
    soles = np.empty((dec, 2, 3))
    other = np.empty(dec, dtype=bool)
    peak = np.zeros(3)
    sites = None

    def sample(p):
        nonlocal sites
        if p.status != "jump_hold" and not p.jump_hold.started:
            return
        m, d = p.model, p.data
        if sites is None:
            sites = [m.site(name).id for name in ("foot_sole_l", "foot_sole_r")]
        # The last pre-J hold sample is row zero. Each later row closes
        # one control interval, with all physics substeps preserved for flight.
        initial = not p.jump_hold.started
        i = 0 if initial else (p.running_steps - 1) % dec
        if i == 0:
            peak.fill(0)
        force = np.zeros((2, 3))
        wrench = np.empty(6)
        other[i] = False
        for index, c in enumerate(d.contact):
            a, b = (int(m.geom_bodyid[g]) for g in c.geom)
            mujoco.mj_contactForce(m, d, index, wrench)
            if a and b:
                peak[0] = max(peak[0], np.linalg.norm(wrench[:3]))
                peak[1] = max(peak[1], -c.dist)
            elif (a or b) in p.entry_feet:
                world = c.frame.reshape(3, 3).T @ wrench[:3]
                force[p.entry_feet.index(a or b)] += world if b else -world
            elif np.linalg.norm(wrench[:3]) > 5 or c.dist < -.001:
                other[i] = True
        peak[2] = max(peak[2], np.abs(d.qvel[p.dadr[15:]]).max())
        contacts[i] = np.linalg.norm(force, axis=1) > 5.
        soles[i] = d.site_xpos[sites]
        if initial:
            contacts[:] = contacts[i]
            soles[:] = soles[i]
            other[:] = other[i]
            rows.clear()
        elif i != dec-1:
            return
        rows.append(dict(sole_pos=soles[i].copy(), foot_contact=contacts[i].copy(),
                         substep_sole_pos=soles.copy(), substep_foot_contact=contacts.copy(),
                         substep_other_ground_contact=other.copy(), other_ground_contact=other.any(),
                         self_force=peak[0], self_penetration=peak[1], arm_speed=peak[2],
                         root_quat=d.qpos[p.root+3:p.root+7].copy(), root_vel=d.qvel[:6].copy(),
                         joint_vel=d.qvel[p.dadr].copy(), joint_target=p.delay[-1][0].copy()))

    dds = args.output.with_suffix(".dds.json")
    motion_sim.run(argparse.Namespace(app="jump", model=None, config=config, duration=0., auto=True,
                                      headless=not args.viewer, domain=args.domain, output=dds, jump_wait=args.jump_wait),
                   observe_step=sample)
    run = json.loads(dds.read_text())
    complete = (run["running_steps"] == (len(rows)-1)*dec and run["command_timeouts"] == 0
                and not run["jump_hold_initial"] and run["jump_hold"]["started"])
    samples = {key: np.asarray([row[key] for row in rows]) for key in rows[0]}
    names = [cfg["joint_names"][i] for i in np.argsort(cfg["joint_ids_map"])]
    result = score_rollout(samples, cfg["step_dt"], 1., .02, complete, joint_names=names, stability_version=2)
    # The source scorer's boolean describes its motion checks only.
    result["motion_checks_passed"] = result.pop("accepted")
    result.update(scope="Observed DDS motion, excluding hardware eligibility and pre-limit PD demand",
                  dds_report=str(dds), mujoco=mujoco.__version__,
                  policy_sha256=hashlib.sha256((config.parent/cfg["policy_path"]).read_bytes()).hexdigest())
    args.output.write_text(json.dumps(result, indent=2)+"\n")
    print("Motion report:", args.output, "failed:", [k for k,v in result["checks"].items() if not v])
    return 0 if result["motion_checks_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
