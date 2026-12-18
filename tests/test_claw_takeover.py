"""Exercise the real C++ claw entry policy and shared command helpers without DDS.

Uses the native ONNX/yaml dependencies from the configured deployment build.
Run: python3 -m unittest discover -s tests -p test_claw_takeover.py
"""
import json
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class ClawTakeoverTests(unittest.TestCase):
    def test_actual_cpp_policy_and_startup_helpers(self):
        flags = ROOT / "build/CMakeFiles/g1_claw.dir/flags.make"
        link = ROOT / "build/CMakeFiles/g1_claw.dir/link.txt"
        self.assertTrue(flags.is_file() and link.is_file(), "Configure the deployment CMake build first")
        values = dict(line.split(" = ", 1) for line in flags.read_text().splitlines() if " = " in line)
        include_flags = shlex.split(values["CXX_INCLUDES"])
        link_parts = shlex.split(link.read_text())
        yaml = next(part for part in link_parts if part.endswith("/libyaml-cpp.a"))
        onnx = next(part for part in link_parts if "/libonnxruntime.so" in part)
        with tempfile.TemporaryDirectory(prefix="claw-takeover-") as temporary:
            binary = Path(temporary) / "takeover_checks"
            subprocess.run([link_parts[0], "-std=c++17", "-O2", "-DYAML_CPP_STATIC_DEFINE",
                            *include_flags, str(ROOT / "tests/claw_takeover_checks.cpp"),
                            yaml, onnx, f"-Wl,-rpath,{Path(onnx).parent}", "-o", str(binary)],
                           check=True, capture_output=True, text=True)
            original = ROOT/"apps/claw/config/g1_claw.json"
            cfg = json.loads(original.read_text())
            profile = cfg.pop("entry_profile", None)
            for key in ("policy_path", "reference_path", "simulation_model"):
                cfg[key] = str((original.parent/cfg[key]).resolve())
            legacy = Path(temporary)/"legacy.json"
            legacy.write_text(json.dumps(cfg))
            result = subprocess.run([str(binary), str(legacy)],
                                    check=True, capture_output=True, text=True)
            print(result.stdout.strip())
            if profile:
                result = subprocess.run([str(binary), str(original)],
                                        check=True, capture_output=True, text=True)
                print(result.stdout.strip())


if __name__ == "__main__":
    unittest.main()
