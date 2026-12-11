#!/usr/bin/env python3
"""Bundle the trained claw/jump contracts; only this importer needs training repos."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import struct
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_contract_spec = importlib.util.spec_from_file_location(
    '_deployment_position_contract', ROOT / 'apps/simulation/position_contract.py')
_contract_module = importlib.util.module_from_spec(_contract_spec)
_contract_spec.loader.exec_module(_contract_module)
DDS_NAMES = [
    f"{s}_{n}_joint" for s in ("left", "right")
    for n in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
] + [f"waist_{n}_joint" for n in ("yaw", "roll", "pitch")] + [
    f"{s}_{n}_joint" for s in ("left", "right")
    for n in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_bundle(app, model, rows, cfg, sources):
    destination = ROOT / "apps" / app
    (destination / "models").mkdir(parents=True, exist_ok=True)
    (destination / "config").mkdir(exist_ok=True)
    shutil.copyfile(model, destination / "models/policy.onnx")
    rows = np.asarray(rows, dtype="<f4")
    if rows.ndim != 2 or rows.shape[1] != 72 or not np.isfinite(rows).all():
        raise ValueError("Expected finite reference rows of width 72")
    with (destination / "models/reference.bin").open("wb") as stream:
        stream.write(b"G1REF001" + struct.pack("<II", *rows.shape))
        stream.write(rows.tobytes())
    cfg.update(policy_type=app, policy_path="../models/policy.onnx",
               reference_path="../models/reference.bin", reset_seconds=3.0,
               reference_frames=len(rows))
    # Startup commissioning belongs to deployment, not the training artifact.
    config_path = destination / "config" / f"g1_{app}.json"
    if app == "claw" and config_path.exists():
        existing = json.loads(config_path.read_text())
        if "startup" in existing:
            cfg["startup"] = existing["startup"]
    config_path.write_text(json.dumps(cfg, indent=2) + "\n")
    provenance = {"sources": {str(p): digest(p) for p in sources},
                  "artifacts": {name: digest(destination / "models" / name)
                                for name in ("policy.onnx", "reference.bin")}}
    (destination / "models/provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"{app}: {len(rows)} reference frames, {cfg['step_dt']} s, {model}")


def import_claw(repo, run):
    script = repo / "scripts/mimic/Sim2Sim_mujoco_Unitree_G1_crawl.py"
    spec = importlib.util.spec_from_file_location("crawl_deployment", script)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    metadata = json.loads((run / "exported/policy.json").read_text())
    model = run / "exported/policy.onnx"
    checkpoint = run / Path(metadata["checkpoint"]).name
    if digest(model) != metadata["onnx_sha256"] or digest(checkpoint) != metadata["checkpoint_sha256"]:
        raise ValueError("Crawl checkpoint/export hash mismatch")
    saved = module.DeploymentConfig(checkpoint)
    sequence = module.ReferenceSequence(saved)
    names = module.POLICY_JOINTS
    ids = [DDS_NAMES.index(n) for n in names]
    motor = lambda array: np.asarray(array)[np.argsort(ids)].tolist()
    rows = []
    while True:
        ref = sequence.sample()
        rows.append(np.r_[ref["q"], ref["dq"], ref["quat"], ref["lin"], ref["ang"], ref["pos"], sequence.state])
        if sequence.finished:
            break
        sequence.advance()
        if len(rows) > 100000:
            raise ValueError("Crawl reference did not terminate")
    initial = sequence.clips[1]
    cfg = dict(step_dt=saved.control_dt, physics_dt=saved.dt,
               joint_names=names, joint_ids_map=ids, default_joint_pos=saved.default_q.tolist(),
               reset_joint_pos=rows[0][:29].tolist(), stiffness=motor(saved.kp), damping=motor(saved.kd),
               effort_limit=motor(saved.effort), armature=motor(saved.armature),
               joint_lower=saved.limits[:, 0].tolist(), joint_upper=saved.limits[:, 1].tolist(),
               residual_bounds=saved.residual_bounds.tolist(), action_scale=float(saved.action["scale"]),
               initial_root_pos=(initial["pos"][0] + [0, 0, initial["lift"][0]]).tolist(),
               initial_root_quat=initial["quat"][0].tolist(),
               simulation_model=str(saved.urdf), simulation_format="urdf", command_delay_steps=0,
               velocity_feedforward=bool(saved.action["velocity_feedforward"]))
    sources = [checkpoint, run / "params/env.yaml", run / "params/agent.yaml", *map(Path, saved.env["motion_loader"]["motion_files_glob"])]
    write_bundle("claw", model, rows, cfg, sources)


def import_jump(pipeline, allow_legacy_diagnostic=False, dry_run=False):
    checkpoint = pipeline / "checkpoint"
    metadata = json.loads((checkpoint / "config.json").read_text())
    profile = metadata["robot_profile"]
    contract = profile.get('execution_contract')
    if contract is not None:
        _contract_module.validate_contract(contract, profile['joint_names'])
        if metadata.get('execution_contract_sha256') != contract['sha256']:
            raise ValueError('Checkpoint execution contract hash mismatch')
        if metadata.get('command_processing') != 'safe_box_then_rate_canonical_v1':
            raise ValueError('Checkpoint does not use contracted action processing')
    elif metadata.get('execution_contract_sha256'):
        raise ValueError('Checkpoint execution contract is missing')
    elif not allow_legacy_diagnostic:
        raise ValueError('Legacy jump checkpoint has no execution contract; '
                         'use --allow-legacy-diagnostic-jump only for diagnostic replay')
    motion_file = Path(metadata["motion_file"])
    if digest(motion_file) != metadata["motion_sha256"]:
        raise ValueError("Jump motion hash mismatch")
    names = profile["joint_names"]
    ids = [DDS_NAMES.index(n) for n in names]
    motor = lambda array: np.asarray(array)[np.argsort(ids)].tolist()
    with np.load(motion_file, allow_pickle=False) as motion:
        order = [list(motion["joint_names"]).index(n) for n in names]
        q, dq = motion["joint_pos"][:, order], motion["joint_vel"][:, order]
        n = len(q)
        if abs(float(motion["fps"]) * metadata["control_dt_s"] - 1) > 1e-6:
            raise ValueError("Jump FPS/control period mismatch")
        rows = np.column_stack((q, dq, motion["root_quat_w"], np.zeros((n, 6)), motion["root_pos_w"], np.ones(n)))
    actuators = profile["actuators"]
    if [a["name"] for a in actuators] != names:
        raise ValueError("Actuator order differs from policy order")
    kp, kd, effort = (np.array([a[k] for a in actuators]) for k in ("stiffness", "damping", "effort_limit"))
    # The motion graph embeds reference tables; copy it intact, including time_step input.
    cfg = dict(step_dt=metadata["control_dt_s"], physics_dt=profile["physics_dt_s"],
               joint_names=names, joint_ids_map=ids, default_joint_pos=profile.get("action_offset", profile["initial_joint_pos"]),
               reset_joint_pos=profile["initial_joint_pos"], stiffness=motor(kp), damping=motor(kd),
               effort_limit=motor(effort), armature=motor([a["armature"] for a in actuators]),
               action_scale=contract['action_scale'] if contract is not None else (.25 * effort / kp).tolist(),
               history_length=metadata["runner_cfg"]["history_length"],
               initial_root_pos=profile["initial_root_pos"], initial_root_quat=profile["initial_root_quat"],
               simulation_model=str(motion_file.parent / "robot/robot.xml"), simulation_format="mjcf",
               command_delay_steps=profile["command_delay_steps"])
    if contract is not None:
        cfg.update(execution_contract=contract, execution_contract_sha256=contract['sha256'],
            execution_contract_canonical_json=json.dumps(
                {k:v for k,v in contract.items() if k!='sha256'}, sort_keys=True,
                separators=(',', ':'), allow_nan=False),
            command_processing='safe_box_then_rate_canonical_v1', legacy_diagnostic=False)
        # Validate the contract before writing any artifacts. This import must
        # not certify an old model merely by attaching a new configuration.
        _contract_module.validate_deployment_contract(cfg)
        import mujoco
        model=mujoco.MjModel.from_xml_path(cfg['simulation_model'])
        _contract_module.validate_deployment_contract(cfg,model)
        if digest(motion_file.parent/'robot/robot.xml') != metadata['robot_xml_sha256']:
            raise ValueError('Jump robot XML hash mismatch')
    else:
        cfg.update(legacy_diagnostic=True, command_processing='legacy_unbounded_targets')
        print('WARNING: importing legacy diagnostic jump without contracted target protection; real control is blocked',file=sys.stderr)
    if dry_run:
        return cfg
    write_bundle("jump", checkpoint / "policy_motion.onnx", rows, cfg, [checkpoint / "config.json", motion_file])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crawl-repo", type=Path, default=ROOT.parent / "rl_sim_env")
    parser.add_argument("--crawl-run", type=Path)
    parser.add_argument("--jump-pipeline", type=Path, default=ROOT.parent / "supermimic/logs/jump_pipeline/jump_1m_v2_pad_guarded_v1")
    parser.add_argument('--allow-legacy-diagnostic-jump',action='store_true',
                        help='Explicitly import an old unbounded jump only for diagnostic replay')
    parser.add_argument("--only-jump", action="store_true", help="Import jump without changing any Claw bundle")
    args = parser.parse_args()
    run = args.crawl_run or args.crawl_repo / "logs/mimic/Unitree_g1_29dof_crawl_support_v8/2026-12-05_16-05-12_g1_support_v8"
    # Reject a bad jump before any independent bundle is written.
    import_jump(args.jump_pipeline,allow_legacy_diagnostic=args.allow_legacy_diagnostic_jump,dry_run=True)
    if not args.only_jump:
        import_claw(args.crawl_repo, run)
    import_jump(args.jump_pipeline,allow_legacy_diagnostic=args.allow_legacy_diagnostic_jump)


if __name__ == "__main__":
    main()
