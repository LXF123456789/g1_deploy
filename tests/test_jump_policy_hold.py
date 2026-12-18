"""Run the deployed C++ Jump hold and release policy offline, without DDS."""
import json
from pathlib import Path
import shlex
import struct
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "apps/jump/config/g1_jump.json"


class JumpPolicyHoldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory(prefix="jump-hold-")
        cls.addClassCleanup(temporary.cleanup)
        cls.directory = Path(temporary.name)
        cls.binary = cls.directory / "jump_hold_checks"
        target = ROOT / "build/CMakeFiles/g1_jump.dir"
        flags = (target / "flags.make").read_text().splitlines()
        includes = next(line.split(" = ", 1)[1] for line in flags if line.startswith("CXX_INCLUDES = "))
        link = shlex.split((target / "link.txt").read_text())
        yaml = next(arg for arg in link if arg.endswith("/libyaml-cpp.a"))
        onnx = next(arg for arg in link if "/libonnxruntime.so" in arg)
        subprocess.run([link[0], "-std=c++17", "-O2", "-DYAML_CPP_STATIC_DEFINE",
                        *shlex.split(includes), ROOT / "tests/jump_policy_hold_checks.cpp",
                        yaml, onnx, f"-Wl,-rpath,{Path(onnx).parent}", "-o", cls.binary], check=True)
        cls.hardware_binary = cls.directory / "jump_hardware_checks"
        libraries = [arg for arg in link[link.index("-o")+2:] if arg != "libg1_motion_runtime.a"]
        subprocess.run([link[0], "-std=c++17", "-O1", "-DYAML_CPP_STATIC_DEFINE",
                        *shlex.split(includes), ROOT / "tests/jump_hardware_checks.cpp",
                        *libraries, "-o", cls.hardware_binary], check=True)

    def test_closed_loop_hold_release_and_reset(self):
        subprocess.run([self.binary, CONFIG], check=True)

    def test_jump_hardware_configuration_without_dds(self):
        subprocess.run([self.hardware_binary, CONFIG], check=True)

    def test_observe_j_requires_read_only(self):
        for mode in ("check", "sim"):
            with self.subTest(mode=mode):
                result = subprocess.run([ROOT / "g1", "jump", mode, "--observe-j"],
                                        capture_output=True, text=True, timeout=3)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("--observe-j requires hardware read-only mode", result.stderr)

    def test_reject_invalid_hold_frame_or_moving_prefix(self):
        cfg = json.loads(CONFIG.read_text())
        for key in ("policy_path", "reference_path"):
            cfg[key] = str((CONFIG.parent / cfg[key]).resolve())
        invalid = self.directory / "invalid.json"

        def rejected(pattern):
            invalid.write_text(json.dumps(cfg))
            result = subprocess.run([self.binary, invalid], capture_output=True, text=True)
            self.assertEqual(result.returncode, 1)
            self.assertRegex(result.stderr, pattern)

        cfg["jump_policy_hold"]["stable_seconds"] = 0
        rejected("Invalid jump readiness threshold")
        cfg["jump_policy_hold"]["stable_seconds"] = 1
        for frame in (0, cfg["reference_frames"]-1, cfg["reference_frames"]):
            with self.subTest(frame=frame):
                cfg["jump_policy_hold"]["frame"] = frame
                rejected("Invalid jump policy hold frame")
        cfg["jump_policy_hold"]["frame"] = 11
        original = Path(cfg["reference_path"]).read_bytes()
        altered = self.directory / "moving.bin"
        cfg["reference_path"] = str(altered)
        # Corrupt an intermediate frame only. Checking frame 11 alone would miss it.
        for column in (4, 29+4, 68):
            with self.subTest(column=column):
                raw = bytearray(original)
                struct.pack_into("<f", raw, 16 + 4*(5*72+column), .1)
                altered.write_bytes(raw)
                rejected("quiet reset prefix" if column < 58 else "Moving root")


if __name__ == "__main__":
    unittest.main()
