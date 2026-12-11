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
        action = np.zeros(29, dtype=np.float32)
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
                    action = network.run(["actions"], feeds)[0][0]
                    position, velocity = np.zeros(29), np.zeros(29)
                    if app == "claw":
                        action = np.clip(action, -10, 10)
                        bounds = np.array(cfg["residual_bounds"])
                        position[ids] = np.clip(ref[:29] + bounds*np.tanh(action*cfg["action_scale"]/bounds),
                                                cfg["joint_lower"], cfg["joint_upper"])
                        velocity[ids] = ref[29:58]
                    else:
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
