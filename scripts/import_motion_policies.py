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


def write_bundle(app, model, rows, cfg, sources, source_metadata=None):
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
    if source_metadata is not None:
        (destination / "models/policy_source.json").write_text(json.dumps(source_metadata, indent=2) + "\n")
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
    if metadata["joint_names"] != names or metadata["input_dim"] != 830 or metadata["output_dim"] != 29:
        raise ValueError("Crawl export metadata does not match the deployment interface")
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
    action_type = saved.action["class_type"].split(":")[-1]
    profile = saved.env.get("entry_profile")
    profile_sources = []
    if action_type == "G1StandV11Action":
        if not profile:
            raise ValueError("Stand V11 requires the saved entry_profile")
        profile_path = module.CONFIG / "entry_profile.py"
        spec = importlib.util.spec_from_file_location("claw_saved_entry_contract", profile_path)
        helper = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(helper)
        helper.validate(profile, names)
        if "handoff" not in profile or not np.allclose(rows[0][:29], profile["reference"], atol=1e-6):
            raise ValueError("V11 entry handoff or HOLD reference mismatch")
        if not np.allclose(saved.target(rows[0][:29], np.asarray(profile["action"])), profile["target"], atol=1e-6):
            raise ValueError("V11 entry target differs from trained residual mapping")
        if abs(saved.control_dt-.02)>1e-7 or abs(saved.dt-.005)>1e-7 or sequence.initial_hold<2:
            raise ValueError("V11 entry requires the saved 50 Hz / 200 Hz HOLD timing")
        cfg.update(entry_profile=profile, entry_initial_hold_s=float(sequence.initial_hold),
                   entry_reference_root_pos=rows[0][68:71].tolist(),
                   entry_reference_root_quat=rows[0][58:62].tolist(),
                   reset_joint_pos=profile["target"],
                   initial_root_pos=profile["handoff"]["root"][:3],
                   initial_root_quat=profile["handoff"]["root"][3:])
        profile_sources = [profile_path, module.CONFIG / "stand_v11_env.py", script.with_name("g1_entry.py")]
    elif profile:
        raise ValueError("Unexpected entry_profile for the trained action type")
    sources = [checkpoint, run / "params/env.yaml", run / "params/agent.yaml",
               run / "exported/policy.json", script, *profile_sources,
               *map(Path, saved.env["motion_loader"]["motion_files_glob"])]
    write_bundle("claw", model, rows, cfg, sources)
    shutil.copyfile(run / "exported/policy.json", ROOT / "apps/claw/models/policy_source.json")


# Only this C2 actor/clip was evaluated with an extended quiet prefix.
# Frame 1 is the launch transient. The actor identifies later frames from
# their entire 10-goal preview, including its own trained ankle feedback.
C2_POLICY_SHA256 = "102e532be5a6c658006529f515fbc2bcd4d2865e6ebd3d4de15b968921dcc2f1"
C2_MOTION_SHA256 = "9d2b8bc686c15458128554165ee522a72cb456d1d3559432d5225fadbbe0f30f"


def c2_policy_hold():
    return dict(frame=11, stable_seconds=1., min_foot_load_n=None,
                max_joint_error_rad=.02, max_shoulder_roll_error_rad=.04,
                max_joint_speed_rad_s=.25, max_orientation_error_rad=.02,
                max_angular_speed_rad_s=.25, max_base_speed_m_s=.05)


def import_jump(pipeline, allow_legacy_diagnostic=False, dry_run=False):
    # A selected snapshot is a checkpoint in its own right; never substitute
    # its parent pipeline's latest weights or parameters.
    checkpoint = pipeline if (pipeline / "config.json").is_file() else pipeline / "checkpoint"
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
    for key in ("diagnostic_training", "training_mode", "training_reference_eligible", "hardware_ready"):
        if key in metadata:
            cfg[key] = metadata[key]
    landing_profile = metadata["runner_cfg"].get("jump_landing", {}).get("landing_profile")
    if landing_profile:
        if landing_profile != "g1_rubber_hands_v1":
            raise ValueError("Unsupported jump landing profile: " + landing_profile)
        cfg['landing_profile'] = landing_profile
        cfg['mujoco_options'] = dict(iterations=50, ls_iterations=30, tolerance=1e-8)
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
        if (metadata["motion_sha256"] == C2_MOTION_SHA256 and
                digest(checkpoint / "policy_motion.onnx") == C2_POLICY_SHA256):
            cfg["jump_policy_hold"] = c2_policy_hold()
    else:
        cfg.update(legacy_diagnostic=True, command_processing='legacy_unbounded_targets')
        print('WARNING: importing legacy diagnostic jump without contracted target protection; real control is blocked',file=sys.stderr)
    if dry_run:
        return cfg
    model = checkpoint / "policy_motion.onnx"
    sources = [checkpoint / "config.json", model, motion_file]
    if Path(cfg['simulation_model']).is_file():
        sources.append(Path(cfg['simulation_model']))
    snapshot = checkpoint / "snapshot_source.json"
    if snapshot.is_file():
        sources.append(snapshot)
    source = dict(checkpoint_directory=str(checkpoint.resolve()), policy_path=str(model.resolve()),
                  onnx_sha256=digest(model), config_sha256=digest(checkpoint / "config.json"),
                  task=metadata.get("task_id"), step=metadata.get("step"),
                  motion_file=str(motion_file), motion_sha256=metadata["motion_sha256"],
                  execution_contract_sha256=metadata.get("execution_contract_sha256"))
    for key in ("diagnostic_training", "training_mode", "training_reference_eligible", "hardware_ready"):
        if key in metadata:
            source[key] = metadata[key]
    if snapshot.is_file():
        source['snapshot_source'] = json.loads(snapshot.read_text())
    write_bundle("jump", model, rows, cfg, sources, source_metadata=source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crawl-repo", type=Path, default=ROOT.parent / "rl_sim_env")
    parser.add_argument("--crawl-run", type=Path)
    parser.add_argument("--jump-pipeline", type=Path,
                        default=ROOT.parent / "supermimic/logs/jump_pipeline/jump_1m_v2_pad_guarded_v1",
                        help="Jump pipeline root or exact checkpoint/snapshot directory")
    parser.add_argument('--allow-legacy-diagnostic-jump',action='store_true',
                        help='Explicitly import an old unbounded jump only for diagnostic replay')
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--only-claw", action="store_true", help="Import claw without reading or changing any Jump bundle")
    selection.add_argument("--only-jump", action="store_true", help="Import jump without changing any Claw bundle")
    args = parser.parse_args()
    run = args.crawl_run or args.crawl_repo / "logs/mimic/Unitree_g1_29dof_crawl_support_v8/2026-12-05_16-05-12_g1_support_v8"
    # Reject a bad jump before any independent bundle is written.
    if not args.only_claw:
        import_jump(args.jump_pipeline,allow_legacy_diagnostic=args.allow_legacy_diagnostic_jump,dry_run=True)
    if not args.only_jump:
        import_claw(args.crawl_repo, run)
    if not args.only_claw:
        import_jump(args.jump_pipeline,allow_legacy_diagnostic=args.allow_legacy_diagnostic_jump)


if __name__ == "__main__":
    main()
