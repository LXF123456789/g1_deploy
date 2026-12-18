"""Compare complete C++ policy sequences with independent NumPy/ONNX inputs.

Run after building: python -m unittest discover -s tests -p test_motion_policies.py
Requires numpy and onnxruntime. Does not connect to DDS or actuators.
"""
from collections import deque
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]


def rotation(quaternion):
    w, x, y, z = quaternion / np.linalg.norm(quaternion)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                     [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                     [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]], dtype=np.float32)


class MotionPolicyTests(unittest.TestCase):
    def compare(self, app):
        cfg = json.loads((ROOT / f"apps/{app}/config/g1_{app}.json").read_text())
        binary = (ROOT / f"apps/{app}/models/reference.bin").read_bytes()
        self.assertEqual(binary[:8], b"G1REF001")
        count, width = struct.unpack("<II", binary[8:16])
        reference = np.frombuffer(binary[16:], dtype="<f4").reshape(count, width)
        ids = np.array(cfg["joint_ids_map"])
        default = np.array(cfg["default_joint_pos"], dtype=np.float32)
        # Cover every crawl phase, jump future-frame clamping and the final hold.
        steps = count + 8
        rng = np.random.default_rng(20261208)
        states = rng.normal(0, .02, (steps, 65)).astype(np.float32)
        states[:, ids] += default
        states[:, 58:62] += np.array([.98, .03, -.04, .07], dtype=np.float32)
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        network = ort.InferenceSession(str(ROOT / f"apps/{app}/models/policy.onnx"), options,
                                       providers=["CPUExecutionProvider"])
        history = deque(maxlen=5 if app == "claw" else cfg["history_length"])
        profile = cfg.get("entry_profile") if app == "claw" else None
        contract = cfg.get("execution_contract") if app == "jump" else None
        hold_action = np.array(profile["action"], dtype=np.float32) if profile else None
        action = hold_action.copy() if profile else np.zeros(29, dtype=np.float32)
        hold_steps = 0
        maxima = dict(observation=0., actions=0., position=0., velocity=0.)
        with tempfile.TemporaryDirectory() as temporary:
            temporary = Path(temporary)
            np.savetxt(temporary / "states.txt", states, fmt="%.9g")
            command = [str(ROOT / "g1"), app, "check", "--check-steps", str(steps),
                       "--state-input", str(temporary / "states.txt"), "--trace", str(temporary / "trace.jsonl")]
            subprocess.run(command, check=True, capture_output=True, text=True)
            with (temporary / "trace.jsonl").open() as stream:
                for step, state in enumerate(states):
                    frame = min(step + (app == "jump"), count-1)
                    ref = reference[frame]
                    rot = rotation(state[58:62])
                    if app == "claw":
                        ref_rot = rotation(ref[58:62])
                        sample = np.r_[state[62:65]*.25, rot[:, :2].T.flatten(),
                                       state[ids]-default, state[29+ids]*.05, action,
                                       ref[62:65]*2, ref[65:68]*.25, ref_rot[:, :2].T.flatten(),
                                       ref[:29]-default, ref[29:58]*.05]
                    else:
                        sample = np.r_[-rot[2], state[62:65], state[ids]-default, state[29+ids], action]
                    if not history:
                        history.extend(sample.copy() for _ in range(history.maxlen))
                    else:
                        history.append(sample)
                    if app == "claw":
                        obs = np.clip(np.concatenate(history), -100, 100)
                        feeds = {network.get_inputs()[0].name: obs[None].astype(np.float32)}
                    else:
                        terms = np.split(np.array(history), [3, 6, 35, 64], axis=-1)
                        sensors = np.concatenate([term.flatten() for term in terms])
                        future = reference[np.minimum(frame + np.arange(10)*5, count-1)]
                        relative = np.array([rot.T @ rotation(row[58:62]) for row in future])
                        goal = np.r_[future[:, :58].flatten(), relative[:, :, :2].flatten()]
                        obs = np.r_[sensors, goal]
                        feeds = {"obs": obs[None].astype(np.float32), "time_step": np.array([[frame]], dtype=np.float32)}
                    proposed = network.run(["actions"], feeds)[0][0]
                    position, velocity = np.zeros(29), np.zeros(29)
                    if app == "claw":
                        action = np.clip(proposed, -10, 10)
                        if profile and ref[-1] == 0:
                            hold_steps += 1
                            progress = min(1., hold_steps*cfg["step_dt"]/profile["blend_s"])
                            if progress < 1:
                                blend = progress**3*(10+progress*(6*progress-15))
                                action = hold_action + blend*(action-hold_action)
                        bounds = np.array(cfg["residual_bounds"])
                        position[ids] = np.clip(ref[:29] + bounds*np.tanh(action*cfg["action_scale"]/bounds),
                                                cfg["joint_lower"], cfg["joint_upper"])
                        velocity[ids] = ref[29:58]
                    else:
                        if contract:
                            # Reproduce the physical command constraints independently
                            # of the production Python/C++ helpers. The graph may
                            # already return a canonical action; processing it on
                            # this SAME previous target must remain idempotent.
                            offset = np.asarray(contract["position_offset"], dtype=np.float64)
                            scale = np.asarray(contract["action_scale"], dtype=np.float64)
                            previous_target = offset+scale*action
                            desired = np.clip(offset+scale*proposed,
                                              contract["q_target_lower"], contract["q_target_upper"])
                            maximum = np.asarray(contract["max_target_rate"])*contract["control_dt_s"]
                            target = np.clip(desired, previous_target-maximum, previous_target+maximum)
                            action = ((target-offset)/scale).astype(np.float32)
                        else:
                            action = proposed
                        position[ids] = default + np.array(cfg["action_scale"])*action
                    actual = json.loads(next(stream))
                    for key, expected in dict(observation=obs, actions=action, position=position, velocity=velocity).items():
                        error = float(np.max(np.abs(np.asarray(actual[key])-expected)))
                        maxima[key] = max(maxima[key], error)
                        np.testing.assert_allclose(actual[key], expected, rtol=2e-4, atol=2e-4,
                                                   err_msg=f"{app} step {step} {key}")
                self.assertEqual(stream.read(), "")
        print(f"{app}: {steps} steps, max absolute errors {maxima}")

    def test_claw_complete_reference_and_hold(self):
        self.compare("claw")

    def test_claw_rejects_corrupt_entry_profile(self):
        original = ROOT/"apps/claw/config/g1_claw.json"
        cfg = json.loads(original.read_text())
        if "entry_profile" not in cfg:
            self.skipTest("Current claw bundle does not use a loaded entry profile")
        for key in ("policy_path", "reference_path", "simulation_model"):
            cfg[key] = str((original.parent/cfg[key]).resolve())
        corruptions = {
            "schema": lambda c: c["entry_profile"].update(schema=2),
            "joint order": lambda c: c["entry_profile"]["joint_names"].reverse(),
            "control clock": lambda c: c["entry_profile"].update(control_dt=.01),
            "zero blend": lambda c: c["entry_profile"].update(blend_s=0),
            "nonfinite action": lambda c: c["entry_profile"]["action"].__setitem__(0, float("nan")),
            "wrong reference": lambda c: c["entry_profile"]["reference"].__setitem__(0, .5),
            "wrong target": lambda c: c["entry_profile"]["target"].__setitem__(0, .5),
            "insufficient load": lambda c: c["entry_profile"]["handoff"]["load_n"].__setitem__(0, 0),
            "frozen reference mode": lambda c: c["startup"].update(mode="frozen_reference"),
        }
        with tempfile.TemporaryDirectory(prefix="claw-entry-invalid-") as directory:
            config = Path(directory)/"claw.json"
            for name, corrupt in corruptions.items():
                with self.subTest(name=name):
                    invalid = json.loads(json.dumps(cfg))
                    corrupt(invalid)
                    config.write_text(json.dumps(invalid))
                    result = subprocess.run([str(ROOT/"g1"), "claw", "check", "--config", str(config)],
                                            capture_output=True, text=True)
                    self.assertNotEqual(result.returncode, 0, result.stdout+result.stderr)

    def test_jump_complete_reference_and_hold(self):
        self.compare("jump")

    def test_reject_wrong_contract_and_invalid_options(self):
        for arguments in (["claw", "check", "--config", str(ROOT / "apps/jump/config/g1_jump.json")],
                          ["jump", "check", "--check-steps", "0"],
                          ["claw", "sim", "--trace", "/tmp/unused-motion-trace"]):
            result = subprocess.run([str(ROOT / "g1"), *arguments], capture_output=True)
            self.assertNotEqual(result.returncode, 0)


if __name__ == "__main__":
    unittest.main()
