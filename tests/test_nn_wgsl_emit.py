#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""nn_wgsl.emit: generated fp32 programs compute what ONNX Runtime computes on CPU."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from nn_wgsl import GENERATOR_VERSION  # noqa: E402
from nn_wgsl.emit import build_program  # noqa: E402
from nn_wgsl.graph import load_graph  # noqa: E402
from nn_wgsl.program import FORMAT, FORMAT_VERSION, RESERVED_BUFFERS, RUN_BINDING, program_bytes  # noqa: E402

try:
    import wgpu

    HAVE_GPU = wgpu.gpu.request_adapter_sync() is not None
except Exception:  # no wgpu or no adapter
    HAVE_GPU = False

CKPT = REPO_ROOT / "shared" / "public" / "checkpoints"
XTRANS = CKPT / "xtrans_w16_base.onnx"
BAYER = CKPT / "bayer_w16_base.onnx"
INT64_MAX = 2**63 - 1
MiB = 1 << 20


def within_tolerance(ref: np.ndarray, got: np.ndarray) -> tuple[bool, float, float]:
    """Per tile: max|d| <= 1e-4 * max|ref| + 1e-7. Returns (ok, worst max|d|, its tile's scale)."""
    ok, worst, worst_scale = True, 0.0, 0.0
    for r, g in zip(ref, got):
        diff = float(np.max(np.abs(r.astype(np.float64) - g.astype(np.float64))))
        scale = float(np.max(np.abs(r)))
        if not np.isfinite(g).all() or diff > 1e-4 * scale + 1e-7:
            ok = False
        if diff >= worst:
            worst, worst_scale = diff, scale
    return ok, worst, worst_scale


class Net:
    """A small ONNX graph from "input" [batch, in_ch, tile, tile] to "output" [batch, out_ch, tile, tile]."""

    def __init__(self, in_ch: int, out_ch: int, tile: int, seed: int = 0) -> None:
        self.in_ch, self.out_ch, self.tile = in_ch, out_ch, tile
        self.nodes: list[onnx.NodeProto] = []
        self.inits: dict[str, np.ndarray] = {}
        self.rng = np.random.default_rng(seed)

    def const(self, value: np.ndarray) -> str:
        name = f"c{len(self.inits)}"
        self.inits[name] = value
        return name

    def op(self, op: str, inputs: list[str], out: str | None = None, **attrs: Any) -> str:
        out = out or f"t{len(self.nodes)}"
        self.nodes.append(helper.make_node(op, inputs, [out], **attrs))
        return out

    def conv(self, x: str, cin: int, cout: int, k: int, stride: int = 1, pad: int | None = None,
             bias: bool = True, out: str | None = None) -> str:
        pad = (k - 1) // 2 if pad is None else pad
        w = self.rng.standard_normal((cout, cin, k, k)) / np.sqrt(cin * k * k)
        inputs = [x, self.const(w.astype(np.float32))]
        if bias:
            inputs.append(self.const((0.1 * self.rng.standard_normal(cout)).astype(np.float32)))
        return self.op("Conv", inputs, out, kernel_shape=[k, k], strides=[stride, stride], pads=[pad] * 4)

    def unshuffle(self, x: str, c: int, size: int, r: int, out: str | None = None) -> str:
        """pixel_unshuffle as torch exports it: Reshape, Transpose, Reshape."""
        s = size // r
        a = self.op("Reshape", [x, self.const(np.array([-1, c, s, r, s, r], np.int64))])
        b = self.op("Transpose", [a], perm=[0, 1, 3, 5, 2, 4])
        return self.op("Reshape", [b, self.const(np.array([-1, c * r * r, s, s], np.int64))], out)

    def slice(self, x: str, start: int, end: int, axis: int = 1) -> str:
        return self.op("Slice", [x, self.const(np.array([start], np.int64)),
                                 self.const(np.array([end], np.int64)), self.const(np.array([axis], np.int64))])

    def save(self, path: Path) -> Path:
        graph = helper.make_graph(
            self.nodes, "g",
            [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["batch", self.in_ch, self.tile, self.tile])],
            [helper.make_tensor_value_info("output", TensorProto.FLOAT, ["batch", self.out_ch, self.tile, self.tile])],
            [numpy_helper.from_array(v, k) for k, v in self.inits.items()],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
        model.ir_version = 10  # onnxruntime 1.30 reads IR <= 13
        onnx.save(model, str(path))
        return path


def ort_run(path: Path, x: np.ndarray) -> np.ndarray:
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    out: np.ndarray = session.run(None, {session.get_inputs()[0].name: x})[0]
    return out


def model_input(cfa_type: str) -> np.ndarray:
    """export_onnx.verify_tiles(288) as the five-channel model input: a tile, a clipped tile, an all-zero tile."""
    import torch

    from cfa import CFA_REGISTRY, make_channel_masks, make_model_input
    from export_onnx import verify_tiles

    tiles = verify_tiles(288)
    masks = make_channel_masks(288, 288, CFA_REGISTRY[cfa_type])
    x: np.ndarray = make_model_input(torch.cat(list(tiles.values())), masks).numpy()
    return np.ascontiguousarray(x, np.float32)


class ProgramTests(unittest.TestCase):
    """Properties of the generated program that need no GPU."""

    xtrans: tuple[dict[str, Any], bytes]
    bayer: tuple[dict[str, Any], bytes]

    @classmethod
    def setUpClass(cls) -> None:
        cls.xtrans = build_program(load_graph(XTRANS), "xtrans_w16_base", "fp32")
        cls.bayer = build_program(load_graph(BAYER), "bayer_w16_base", "fp32")

    def test_activation_budget(self) -> None:
        program, _ = self.xtrans
        total = sum(b["bytes_per_tile"] for b in program["buffers"])
        print(f"\n  X-Trans fp32 activation bytes per tile: {total} ({total / MiB:.2f} MiB, "
              f"{len(program['buffers'])} buffers)", file=sys.stderr)
        self.assertLessEqual(total, 16 * MiB)

    def test_deterministic(self) -> None:
        program, weights = self.xtrans
        again, weights_again = build_program(load_graph(XTRANS), "xtrans_w16_base", "fp32")
        self.assertEqual(program_bytes(program), program_bytes(again))
        self.assertEqual(weights, weights_again)
        # Set iteration order changes with the hash seed; the output must not.
        script = ("import hashlib, sys; from nn_wgsl.emit import build_program; from nn_wgsl.graph import load_graph;"
                  "from nn_wgsl.program import program_bytes;"
                  f"p, w = build_program(load_graph({str(XTRANS)!r}), 'xtrans_w16_base', 'fp32');"
                  "print(hashlib.sha256(program_bytes(p)).hexdigest(), hashlib.sha256(w).hexdigest())")
        digests = set()
        for seed in ("1", "2"):
            env = dict(os.environ, PYTHONHASHSEED=seed)
            out = subprocess.run([sys.executable, "-c", script], cwd=REPO_ROOT, env=env,
                                 capture_output=True, text=True, check=True).stdout.strip()
            digests.add(out)
        digests.add(f"{hashlib.sha256(program_bytes(program)).hexdigest()} {hashlib.sha256(weights).hexdigest()}")
        self.assertEqual(len(digests), 1, digests)

    def test_fp32_requires_nothing(self) -> None:
        for program, _ in (self.xtrans, self.bayer):
            self.assertEqual(program["precision"], "fp32")
            self.assertEqual(program["requires"], [])
            for kernel in program["kernels"]:
                self.assertNotIn("enable f16", kernel["code"], kernel["name"])

    def test_fp16_not_yet(self) -> None:
        with self.assertRaises(NotImplementedError):
            build_program(load_graph(XTRANS), "xtrans_w16_base", "fp16")

    def test_program_is_well_formed(self) -> None:
        for (program, weights), key in ((self.xtrans, "xtrans_w16_base"), (self.bayer, "bayer_w16_base")):
            with self.subTest(key=key):
                self.assertEqual((program["format"], program["format_version"]), (FORMAT, FORMAT_VERSION))
                self.assertEqual(program["generator_version"], GENERATOR_VERSION)
                self.assertEqual(program["model_key"], key)
                self.assertEqual(program["io"], {"tile": 288, "in_channels": 5, "out_channels": 3})
                self.assertEqual(program["weights"], {"file": f"{key}.fp32.weights.bin", "bytes": len(weights),
                                                      "sha256": hashlib.sha256(weights).hexdigest()})
                self.assertLessEqual(program["limits"]["maxComputeWorkgroupStorageSize"], 16384)
                self.assertLessEqual(program["limits"]["maxComputeInvocationsPerWorkgroup"], 256)
                names = [b["name"] for b in program["buffers"]]
                self.assertEqual(len(names), len(set(names)))
                self.assertFalse(set(names) & set(RESERVED_BUFFERS))
                kernels = {k["name"]: k["code"] for k in program["kernels"]}
                self.assertEqual(len(kernels), len(program["kernels"]))
                for code in kernels.values():
                    self.assertIn(f"@binding({RUN_BINDING}) var<uniform> run: Run", code)
                    self.assertIn("run.count", code)
                used = set()
                for step in program["steps"]:
                    self.assertIn(step["kernel"], kernels)
                    used.add(step["kernel"])
                    self.assertEqual(len(step["workgroups"]), 3)
                    for b in step["bindings"]:
                        self.assertIn(b["buffer"], set(names) | set(RESERVED_BUFFERS))
                        self.assertNotEqual(b["binding"], RUN_BINDING)
                        if b["buffer"] == "weights":
                            self.assertEqual(b["offset"] % 256, 0)
                            self.assertLessEqual(b["offset"] + b["size"], len(weights))
                    buffers = [b["buffer"] for b in step["bindings"] if b["buffer"] != "weights"]
                    self.assertEqual(len(buffers), len(set(buffers)), "a buffer bound twice in one step")
                self.assertEqual(used, set(kernels))
                self.assertEqual(program["steps"][-1]["bindings"][0]["buffer"], "output")
                # ReduceMean, the pack, nine Convs (each with its bias, Relu, DepthToSpace and Concat
                # fused in) and the output tail: Relu, DepthToSpace and Concat are never steps of their own.
                self.assertEqual(len(program["steps"]), 12)


@unittest.skipUnless(HAVE_GPU, "no wgpu adapter")
class OpTests(unittest.TestCase):
    """Small graphs through build_program and run_program, against ONNX Runtime on CPU."""

    def check(self, net: Net, x: np.ndarray | None = None) -> None:
        from nn_wgsl.run_wgpu import run_program

        if x is None:
            x = np.random.default_rng(1).standard_normal((2, net.in_ch, net.tile, net.tile)).astype(np.float32)
        with tempfile.TemporaryDirectory() as d:
            path = net.save(Path(d) / "net.onnx")
            program, weights = build_program(load_graph(path), "op", "fp32")
            ref = ort_run(path, x)
        got = run_program(program, weights, x)
        self.assertEqual(got.shape, ref.shape)
        ok, worst, scale = within_tolerance(ref, got)
        self.assertTrue(ok, f"max|d| {worst:.3e} at scale {scale:.3e}")

    def test_op_conv3x3_relu(self) -> None:
        # 27 and 12 output channels leave partial channel blocks; 18 and 15 px rows take 2 and 1 px per thread.
        for tile, cout, bias in ((24, 27, True), (18, 12, False), (15, 8, True)):
            with self.subTest(tile=tile, cout=cout, bias=bias):
                net = Net(5, cout, tile)
                net.op("Relu", [net.conv("input", 5, cout, 3, bias=bias)], "output")
                self.check(net)

    def test_op_conv2x2_stride2(self) -> None:
        for tile in (24, 20):
            with self.subTest(tile=tile):
                net = Net(6, 3, tile)
                down = net.conv("input", 6, 8, 2, stride=2)
                net.op("DepthToSpace", [net.conv(down, 8, 12, 1)], "output", blocksize=2, mode="CRD")
                self.check(net)

    def test_op_conv1x1(self) -> None:
        net = Net(45, 27, 24)
        net.conv("input", 45, 27, 1, out="output")
        self.check(net)

    def _depth_to_space(self, mode: str) -> None:
        for r in (2, 3):
            c = 3 * r * r
            with self.subTest(r=r, path="gather"):
                net = Net(3, 3, 24)
                net.op("DepthToSpace", [net.unshuffle("input", 3, 24, r)], "output", blocksize=r, mode=mode)
                self.check(net)
            with self.subTest(r=r, path="conv store"):
                net = Net(3, 3, 24)
                packed = net.conv(net.unshuffle("input", 3, 24, r), c, c, 1)
                net.op("DepthToSpace", [packed], "output", blocksize=r, mode=mode)
                self.check(net)
            with self.subTest(r=r, path="conv store, then a conv"):
                net = Net(3, 2, 24)
                packed = net.conv(net.unshuffle("input", 3, 24, r), c, 4 * r * r, 1)
                shuffled = net.op("DepthToSpace", [packed], blocksize=r, mode=mode)
                net.conv(shuffled, 4, 2, 3, out="output")
                self.check(net)

    def test_op_depth_to_space_crd(self) -> None:
        self._depth_to_space("CRD")

    def test_op_depth_to_space_dcr(self) -> None:
        self._depth_to_space("DCR")

    def test_op_pixel_unshuffle_reshape_transpose(self) -> None:
        for tile, r, k in ((18, 3, 1), (24, 2, 3)):
            with self.subTest(tile=tile, r=r):
                net = Net(5, 3, tile)
                packed = net.unshuffle("input", 5, tile, r)
                net.op("DepthToSpace", [net.conv(packed, 5 * r * r, 3 * r * r, k)], "output", blocksize=r, mode="CRD")
                self.check(net)

    def test_op_reduce_mean_clip_div(self) -> None:
        rng = np.random.default_rng(2)
        with self.subTest(graph="div"):
            net = Net(1, 1, 24)
            mean = net.op("ReduceMean", ["input", net.const(np.array([2, 3], np.int64))], keepdims=1)
            clamp = net.op("Clip", [mean, net.const(np.array(1e-4, np.float32))])
            net.op("Div", ["input", clamp], "output")
            x = np.stack([0.2 * rng.random((1, 24, 24)), np.zeros((1, 24, 24)),
                          1e-6 * rng.random((1, 24, 24))]).astype(np.float32)
            self.check(net, x)
        with self.subTest(graph="model tail, broadcasting"):
            net = Net(5, 3, 24)
            cfa, masks = net.slice("input", 0, 1), net.slice("input", 1, 4)
            mean = net.op("ReduceMean", [cfa, net.const(np.array([3, 2], np.int64))], keepdims=1)
            clamp = net.op("Clip", [mean, net.const(np.array(1e-4, np.float32)), net.const(np.array(0.05, np.float32))])
            norm = net.op("Div", [cfa, clamp])
            net.op("Mul", [net.op("Add", [net.op("Mul", [norm, masks]), masks]), clamp], "output")
            x = rng.random((3, 5, 24, 24)).astype(np.float32)
            x[1, 0] *= 0.01
            x[2, 0] = 0.0
            self.check(net, x)

    def test_op_slice_concat(self) -> None:
        with self.subTest(path="gather"):
            net = Net(5, 5, 24)
            last = net.slice("input", 4, INT64_MAX)
            first = net.slice("input", 0, 1)
            middle = net.slice("input", -4, -1)
            net.op("Concat", [last, first, middle], "output", axis=-3)
            self.check(net)
        with self.subTest(path="conv over two conv outputs"):
            net = Net(5, 4, 24)
            a = net.op("Relu", [net.conv("input", 5, 3, 1)])
            b = net.conv("input", 5, 6, 3)
            net.conv(net.op("Concat", [a, b], axis=1), 9, 4, 3, out="output")
            self.check(net)
        with self.subTest(path="conv over a conv output and a slice"):
            net = Net(5, 4, 24)
            a = net.op("Relu", [net.conv("input", 5, 3, 3)])
            net.conv(net.op("Concat", [a, net.slice("input", 0, 2)], axis=1), 5, 4, 3, out="output")
            self.check(net)


@unittest.skipUnless(HAVE_GPU, "no wgpu adapter")
class FullModelTests(unittest.TestCase):
    """The shipped models on export_onnx.verify_tiles(288), against ONNX Runtime on CPU."""

    def run_model(self, path: Path, key: str, cfa_type: str) -> tuple[dict[str, Any], bytes, np.ndarray, np.ndarray]:
        from nn_wgsl.run_wgpu import run_program

        x = model_input(cfa_type)
        program, weights = build_program(load_graph(path), key, "fp32")
        ref = ort_run(path, x)
        got = run_program(program, weights, x)
        names = ("tile", "clipped tile", "all-zero tile")
        for name, r, g in zip(names, ref, got):
            diff = float(np.max(np.abs(r.astype(np.float64) - g)))
            scale = float(np.max(np.abs(r)))
            print(f"\n  {key} {name}: max|d| {diff:.3e}, max|ref| {scale:.3e}, "
                  f"tolerance {1e-4 * scale + 1e-7:.3e}", file=sys.stderr)
        ok, worst, scale = within_tolerance(ref, got)
        self.assertTrue(ok, f"{key}: max|d| {worst:.3e} at scale {scale:.3e}")
        return program, weights, x, got

    def test_xtrans_full_model(self) -> None:
        from nn_wgsl.run_wgpu import run_program

        program, weights, x, got = self.run_model(XTRANS, "xtrans_w16_base", "xtrans")
        # A smaller batch after a larger one reuses the buffers and gives the same tiles (Review Focus 1).
        np.testing.assert_array_equal(run_program(program, weights, x[1:]), got[1:])

    def test_bayer_full_model(self) -> None:
        self.run_model(BAYER, "bayer_w16_base", "bayer")


if __name__ == "__main__":
    unittest.main()
