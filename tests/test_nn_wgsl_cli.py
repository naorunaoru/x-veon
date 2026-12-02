#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""nn_wgsl.cli.generate: the four files, the manifest field, and when `verified` survives."""

from __future__ import annotations

import copy
import hashlib
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from nn_wgsl import GENERATOR_VERSION  # noqa: E402
from nn_wgsl.cli import generate  # noqa: E402

SHIPPED = REPO_ROOT / "shared" / "public" / "checkpoints" / "unified_w18_base.onnx"
KEY = "unified_w18_base"


def _verified(info: dict) -> dict:
    return {"sha256": info["sha256"], "weights_sha256": info["weights"]["sha256"], "max_abs": 1e-6,
            "tolerance": 1e-3, "tiles": 7, "at": "2026-11-08T00:00:00+00:00"}


class GenerateTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.out = Path(self._tmp.name)
        shutil.copy(SHIPPED, self.out / SHIPPED.name)

    def _generate(self, previous: dict | None = None) -> dict:
        return generate(self.out / SHIPPED.name, self.out, KEY, previous)

    def test_generate_writes_files_and_field(self) -> None:
        field = self._generate()
        self.assertEqual(field["generator_version"], GENERATOR_VERSION)
        self.assertEqual(set(field["programs"]), {"fp32", "fp16"})
        for precision, info in field["programs"].items():
            self.assertEqual(info["file"], f"{KEY}.{precision}.program.json")
            program_file = self.out / info["file"]
            self.assertEqual(info["sha256"], hashlib.sha256(program_file.read_bytes()).hexdigest())
            weights = info["weights"]
            self.assertEqual(weights["file"], f"{KEY}.{precision}.weights.bin")
            blob = (self.out / weights["file"]).read_bytes()
            self.assertEqual(weights["bytes"], len(blob))
            self.assertEqual(weights["sha256"], hashlib.sha256(blob).hexdigest())
            self.assertNotIn("verified", info)
        self.assertEqual(self._generate(), field)           # deterministic

    def test_regenerate_keeps_verified_when_unchanged(self) -> None:
        field = self._generate()
        previous = copy.deepcopy(field)
        for info in previous["programs"].values():
            info["verified"] = _verified(info)
        again = self._generate(previous)
        for precision, info in again["programs"].items():
            self.assertEqual(info["verified"], previous["programs"][precision]["verified"])

    def test_regenerate_drops_verified_when_changed(self) -> None:
        previous = self._generate()
        for info in previous["programs"].values():
            info["verified"] = _verified(info)
        previous["programs"]["fp32"]["sha256"] = "0" * 64                 # program changed
        previous["programs"]["fp16"]["weights"]["sha256"] = "0" * 64      # weights changed
        again = self._generate(previous)
        self.assertNotIn("verified", again["programs"]["fp32"])
        self.assertNotIn("verified", again["programs"]["fp16"])

    def test_generate_does_not_import_wgpu(self) -> None:
        code = ("import sys, tempfile, shutil\n"
                "from pathlib import Path\n"
                "from nn_wgsl.cli import generate\n"
                f"d = Path(tempfile.mkdtemp()); shutil.copy({str(SHIPPED)!r}, d)\n"
                f"generate(d / {SHIPPED.name!r}, d, {KEY!r}, None)\n"
                "assert 'wgpu' not in sys.modules, 'wgpu imported'\n")
        result = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
