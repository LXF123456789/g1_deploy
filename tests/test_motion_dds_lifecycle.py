"""Opt-in real DDS test: G1_TEST_DDS=1 python -m unittest discover -s tests -p test_motion_dds_lifecycle.py."""
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import threading
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]


class Process:
    def __init__(self, args):
        self.lines = []
        self.events = []
        self.pending = queue.Queue()
        self.process = subprocess.Popen(args, cwd=ROOT, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
            env={**os.environ, "G1_SIM_PYTHON": sys.executable})
        self.reader = threading.Thread(target=self.read, daemon=True)
        self.reader.start()

    def read(self):
        for line in self.process.stdout:
            event = (time.monotonic(), line.rstrip())
            self.lines.append(event[1])
            self.events.append(event)
            self.pending.put(event)

    def wait_for(self, text, timeout=10):
        deadline = time.monotonic()+timeout
        while time.monotonic() < deadline:
            try:
                timestamp, line = self.pending.get(timeout=.1)
                if text in line:
                    return timestamp
            except queue.Empty:
                if self.process.poll() is not None:
                    break
        raise AssertionError(f"Missing {text!r}:\n"+"\n".join(self.lines))

    def keys(self, text):
        self.process.stdin.write(text)
        self.process.stdin.flush()

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=3)
        self.reader.join(timeout=1)
        self.process.stdin.close()
        self.process.stdout.close()


@unittest.skipUnless(os.environ.get("G1_TEST_DDS") == "1", "Requires loopback DDS/network permission")
class DdsLifecycleTests(unittest.TestCase):
    def test_claw_compatible_entry_runs_after_startup_stability(self):
        """The default entry keeps the pre-R gate and original policy."""
        processes = []
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)/"claw_startup.json"
            try:
                sim = Process([sys.executable, str(ROOT/"apps/simulation/motion_sim.py"),
                    "--app", "claw", "--headless", "--domain", "96", "--duration", "7", "--output", str(output)])
                processes.append(sim)
                sim.wait_for("MuJoCo DDS")
                controller = Process([str(ROOT/"g1"), "claw", "sim", "--domain", "96"])
                processes.append(controller)
                controller.wait_for("Ready. DRY RUN")
                controller.keys("9p")
                reset_at = controller.wait_for("Target interpolation complete.")
                controller.keys("r")
                controller.wait_for("Startup stability not ready:")
                self.assertFalse(any("motion policy ON" in line for line in controller.lines))
                self.assertFalse(any("Base support OFF" in line for line in sim.lines))
                ready_at = controller.wait_for("Startup stability ready.")
                self.assertGreater(ready_at-reset_at, .4)
                controller.keys("r")
                controller.wait_for("motion policy ON")
                sim.wait_for("Base support OFF")
                self.assertEqual(sim.process.wait(timeout=10), 0, "\n".join(sim.lines))
                controller.keys(" ")
                self.assertEqual(controller.process.wait(timeout=3), 0)
                self.assertFalse(any("TakingOver: closed-loop inference" in line for line in controller.lines))
                self.assertFalse(any("Claw takeover rejected" in line for line in controller.lines))
                summary = json.loads(output.read_text())
                self.assertTrue(summary["policy_started"])
                self.assertEqual(summary["takeover_steps"], 0)
                self.assertGreater(summary["running_steps"], 0)
                self.assertEqual(summary["command_timeouts"], 0)
                self.assertLess(summary["preparing_root_height_range"][1]-summary["preparing_root_height_range"][0], .005)
                self.assertGreater(summary["first_policy_root_position"][2], .78)
                print("Claw compatible entry:", json.dumps(summary))
            finally:
                for process in reversed(processes):
                    process.close()

    def test_manual_wait_disconnect_and_restart(self):
        processes = []
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)/"result.json"
            try:
                sim = Process([sys.executable, str(ROOT/"apps/simulation/motion_sim.py"),
                    "--app", "jump", "--headless", "--domain", "95", "--duration", "9", "--output", str(output)])
                processes.append(sim)
                sim.wait_for("MuJoCo DDS")
                controller = Process([str(ROOT/"g1"), "jump", "sim", "--domain", "95"])
                processes.append(controller)
                controller.wait_for("Ready. DRY RUN")
                controller.keys("9")
                time.sleep(.7) # Operator waits before P: no physics release.
                self.assertFalse(any("Base support OFF" in line for line in sim.lines))
                controller.keys("p")
                controller.wait_for("Target interpolation complete.")
                time.sleep(1) # Operator waits after reset: base must still be supported.
                self.assertFalse(any("Base support OFF" in line for line in sim.lines))
                controller.process.kill() # Exercise disconnect without the graceful stop packet.
                controller.process.wait(timeout=3)
                sim.wait_for("LowCmd stale for over 500 ms")
                self.assertIsNone(sim.process.poll())
                replacement = Process([str(ROOT/"g1"), "jump", "sim", "--domain", "95"])
                processes.append(replacement)
                replacement.wait_for("Ready. DRY RUN")
                replacement.keys("9p")
                replacement.wait_for("Target interpolation complete.")
                replacement.keys("r")
                sim.wait_for("Base support OFF")
                self.assertEqual(sim.process.wait(timeout=10), 0, "\n".join(sim.lines))
                replacement.keys(" ")
                self.assertEqual(replacement.process.wait(timeout=3), 0)
                summary = json.loads(output.read_text())
                self.assertTrue(summary["policy_started"])
                self.assertEqual(summary["command_timeouts"], 1)
                self.assertLess(summary["preparing_root_height_range"][1]-summary["preparing_root_height_range"][0], .005)
                self.assertGreater(summary["first_policy_root_position"][2], .78)
                print("Manual DDS lifecycle:", json.dumps(summary))
            finally:
                for process in reversed(processes):
                    process.close()


if __name__ == "__main__":
    unittest.main()
