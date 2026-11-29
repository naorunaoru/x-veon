# SPDX-License-Identifier: MIT
import hashlib
import unittest

import numpy as np

from nn_wgsl import GENERATOR_VERSION
from nn_wgsl.program import program_bytes

try:
    import wgpu

    HAVE_GPU = wgpu.gpu.request_adapter_sync() is not None
except Exception:  # no wgpu or no adapter
    HAVE_GPU = False

TILE = 8
HW = TILE * TILE

COPY_KERNEL = """
struct Run { count: u32 }
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(15) var<uniform> run: Run;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let tile = wid.z / 1u;
  if (tile >= run.count) { return; }
  let i = wid.x * 64u + li;
  dst[tile * 320u + i] = src[tile * 320u + i];
}
"""

DOUBLE_KERNEL = """
struct Run { count: u32 }
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(15) var<uniform> run: Run;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let tile = wid.z / 1u;
  if (tile >= run.count) { return; }
  let i = wid.x * 64u + li;
  dst[tile * 192u + i] = 2.0 * src[tile * 320u + i];
}
"""


def hand_program() -> dict:
    return {
        "format": "x-veon-wgsl-program",
        "format_version": 1,
        "generator_version": GENERATOR_VERSION,
        "model_key": "hand",
        "precision": "fp32",
        "requires": [],
        "limits": {"maxComputeWorkgroupStorageSize": 0, "maxComputeInvocationsPerWorkgroup": 64},
        "io": {"tile": TILE, "in_channels": 5, "out_channels": 3},
        "weights": {"file": "hand.bin", "bytes": 0, "sha256": hashlib.sha256(b"").hexdigest()},
        "buffers": [{"name": "t0", "bytes_per_tile": 5 * HW * 4}],
        "kernels": [{"name": "copy", "code": COPY_KERNEL}, {"name": "double", "code": DOUBLE_KERNEL}],
        "steps": [
            {"kernel": "copy",
             "bindings": [{"binding": 0, "buffer": "input"}, {"binding": 1, "buffer": "t0"}],
             "workgroups": [5, 1, 1]},
            {"kernel": "double",
             "bindings": [{"binding": 0, "buffer": "t0"}, {"binding": 1, "buffer": "output"}],
             "workgroups": [3, 1, 1]},
        ],
    }


class ProgramBytesTest(unittest.TestCase):
    def test_program_bytes_stable(self) -> None:
        program = hand_program()
        self.assertEqual(program_bytes(program), program_bytes(program))
        reordered = dict(reversed(list(program.items())))
        self.assertEqual(program_bytes(program), program_bytes(reordered))
        self.assertNotIn(b" ", program_bytes({"a": 1, "b": [1, 2]}))


@unittest.skipUnless(HAVE_GPU, "no wgpu adapter")
class RunnerTest(unittest.TestCase):
    def setUp(self) -> None:
        from nn_wgsl.run_wgpu import run_program

        self.run_program = run_program
        self.rng = np.random.default_rng(0)

    def x(self, n: int) -> np.ndarray:
        return self.rng.standard_normal((n, 5, TILE, TILE)).astype(np.float32)

    def test_runs_hand_program(self) -> None:
        x = self.x(2)
        out = self.run_program(hand_program(), b"", x)
        self.assertEqual(out.shape, (2, 3, TILE, TILE))
        self.assertEqual(out.dtype, np.float32)
        np.testing.assert_array_equal(out, 2 * x[:, :3])

    def test_partial_batch_after_full(self) -> None:
        x = self.x(4)
        program = hand_program()
        self.run_program(program, b"", x)
        partial = self.run_program(program, b"", x[:3])
        fresh_program = hand_program()
        fresh_program["model_key"] = "hand-fresh"  # different SHA, so a different cache entry
        fresh = self.run_program(fresh_program, b"", x[:3])
        self.assertEqual(partial.shape, (3, 3, TILE, TILE))
        np.testing.assert_array_equal(partial, fresh)
        np.testing.assert_array_equal(partial, 2 * x[:3, :3])

    def test_dispatch_limit_is_an_error(self) -> None:
        with self.assertRaises(ValueError):
            self.run_program(hand_program(), b"", np.zeros((70000, 5, TILE, TILE), np.float32))

    def test_wrong_input_shape(self) -> None:
        with self.assertRaises(ValueError):
            self.run_program(hand_program(), b"", np.zeros((1, 4, TILE, TILE), np.float32))


if __name__ == "__main__":
    unittest.main()
