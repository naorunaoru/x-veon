#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""nn_wgsl.emit: generated fp32 and fp16 programs compute what ONNX Runtime computes on CPU."""

from __future__ import annotations

import functools
import hashlib
import os
import re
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
UNIFIED = CKPT / "unified_w18_base.onnx"
KEY = "unified_w18_base"
INT64_MAX = 2**63 - 1
MiB = 1 << 20


def tolerance(scale: float, precision: str) -> float:
    """Per tile: fp32 1e-4 * max|ref| + 1e-7; fp16 2e-2 * max|ref| + 1e-7."""
    return 1e-4 * scale + 1e-7 if precision == "fp32" else 2e-2 * scale + 1e-7


def within_tolerance(ref: np.ndarray, got: np.ndarray, precision: str = "fp32") -> tuple[bool, float, float]:
    """Per tile: finite, and max|d| <= tolerance(max|ref|). Returns (ok, worst max|d|, its tile's scale)."""
    ok, worst, worst_scale = True, 0.0, 0.0
    for r, g in zip(ref, got):
        diff = float(np.max(np.abs(r.astype(np.float64) - g.astype(np.float64))))
        scale = float(np.max(np.abs(r)))
        if not np.isfinite(g).all() or diff > tolerance(scale, precision):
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
             bias: bool = True, group: int = 1, out: str | None = None) -> str:
        pad = (k - 1) // 2 if pad is None else pad
        w = self.rng.standard_normal((cout, cin // group, k, k)) / np.sqrt((cin // group) * k * k)
        inputs = [x, self.const(w.astype(np.float32))]
        if bias:
            inputs.append(self.const((0.1 * self.rng.standard_normal(cout)).astype(np.float32)))
        return self.op("Conv", inputs, out, group=group, kernel_shape=[k, k],
                       strides=[stride, stride], pads=[pad] * 4)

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


def model_input(cfa_type: str, mosaic: np.ndarray | None = None) -> np.ndarray:
    """The 7-channel model input for `mosaic` [n, 1, 288, 288]; by default export_onnx.verify_tiles(288)."""
    import torch

    from cfa import CFA_REGISTRY, make_channel_masks, make_model_input
    from export_onnx import verify_tiles

    tiles = torch.cat(list(verify_tiles(288).values())) if mosaic is None else torch.from_numpy(mosaic)
    masks = make_channel_masks(288, 288, CFA_REGISTRY[cfa_type])
    x: np.ndarray = make_model_input(tiles, masks).numpy()
    return np.ascontiguousarray(x, np.float32)


@functools.cache
def built(path: Path, key: str, precision: str) -> tuple[dict[str, Any], bytes]:
    return build_program(load_graph(path), key, precision)  # type: ignore[arg-type]


def binding_type(code: str, binding: int) -> str:
    """The element type of storage binding `binding` in a kernel: "f32" for array<f32>."""
    m = re.search(rf"@binding\({binding}\) var<storage, [a-z_]+> \w+: array<(\w+)>;", code)
    assert m is not None, f"no storage binding {binding}"
    return m.group(1)


class ProgramTests(unittest.TestCase):
    """Properties of the generated program that need no GPU."""

    unified32: tuple[dict[str, Any], bytes]
    unified16: tuple[dict[str, Any], bytes]

    @classmethod
    def setUpClass(cls) -> None:
        cls.unified32 = built(UNIFIED, KEY, "fp32")
        cls.unified16 = built(UNIFIED, KEY, "fp16")

    def test_activation_budget(self) -> None:
        p32, _ = self.unified32
        p16, _ = self.unified16
        total32 = sum(b["bytes_per_tile"] for b in p32["buffers"])
        total16 = sum(b["bytes_per_tile"] for b in p16["buffers"])
        print(f"\n  {KEY} activation bytes/tile: fp32 {total32 / MiB:.2f} MiB, fp16 {total16 / MiB:.2f} MiB "
              f"({len(p16['buffers'])} buffers)", file=sys.stderr)
        self.assertLessEqual(total32, 48 * MiB)
        self.assertLessEqual(total16, 32 * MiB)
        self.assertLess(total16, total32)

    def test_deterministic(self) -> None:
        program, weights = self.unified32
        again, weights_again = build_program(load_graph(UNIFIED), KEY, "fp32")
        self.assertEqual(program_bytes(program), program_bytes(again))
        self.assertEqual(weights, weights_again)
        script = ("import hashlib, sys; from nn_wgsl.emit import build_program; from nn_wgsl.graph import load_graph;"
                  "from nn_wgsl.program import program_bytes;"
                  f"p, w = build_program(load_graph({str(UNIFIED)!r}), {KEY!r}, 'fp32');"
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
        program, _ = self.unified32
        self.assertEqual(program["precision"], "fp32")
        self.assertEqual(program["requires"], [])
        for kernel in program["kernels"]:
            self.assertNotIn("enable f16", kernel["code"], kernel["name"])

    def test_unknown_precision(self) -> None:
        with self.assertRaises(ValueError):
            build_program(load_graph(UNIFIED), KEY, "bf16")  # type: ignore[arg-type]

    def test_fp16_program(self) -> None:
        p32, w32 = self.unified32
        program, weights = self.unified16
        self.assertEqual(program["precision"], "fp16")
        self.assertEqual(program["requires"], ["shader-f16"])
        self.assertEqual(program["weights"]["file"], f"{KEY}.fp16.weights.bin")
        for kernel in program["kernels"]:
            self.assertTrue(kernel["code"].startswith("enable f16;\n"), kernel["name"])
            if kernel["name"].startswith("conv"):
                self.assertIn("var<storage, read> wts: array<vec4<f16>>;", kernel["code"])
            elif kernel["name"].startswith("dwconv"):
                self.assertIn("var<storage, read> wts: array<f16>;", kernel["code"])
        self.assertLess(len(weights), len(w32))
        self.assertEqual([s["workgroups"] for s in program["steps"]],
                         [s["workgroups"] for s in p32["steps"]])

    def test_fp16_keeps_spatial_reductions_and_io_f32(self) -> None:
        """Spatial sums, input and output remain f32 storage; U-Net feature maps use f16."""
        program, _ = self.unified16
        kernels = {k["name"]: k["code"] for k in program["kernels"]}
        means = [s for s in program["steps"] if s["kernel"].startswith(("mean_", "sum_"))]
        self.assertEqual(len(means), 4)
        for s in means:
            self.assertEqual(binding_type(kernels[s["kernel"]], 0), "f32")
        f16_convs = 0
        for step in program["steps"]:
            code = kernels[step["kernel"]]
            for b in step["bindings"]:
                if b["buffer"] in ("input", "output"):
                    self.assertEqual(binding_type(code, b["binding"]), "f32")
            if step["kernel"].startswith("conv") and binding_type(code, 0) == "f16":
                f16_convs += 1
        self.assertGreaterEqual(f16_convs, 30)

    def test_program_is_well_formed(self) -> None:
        for (program, weights), precision in ((self.unified32, "fp32"), (self.unified16, "fp16")):
            with self.subTest(precision=precision):
                self.assertEqual((program["format"], program["format_version"]), (FORMAT, FORMAT_VERSION))
                self.assertEqual(program["generator_version"], GENERATOR_VERSION)
                self.assertEqual(program["model_key"], KEY)
                self.assertEqual(program["io"], {"tile": 288, "in_channels": 7, "out_channels": 3})
                self.assertEqual(program["weights"], {"file": f"{KEY}.{precision}.weights.bin", "bytes": len(weights),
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
                    storage_count = 0
                    for b in step["bindings"]:
                        self.assertIn(b["buffer"], set(names) | set(RESERVED_BUFFERS))
                        self.assertNotEqual(b["binding"], RUN_BINDING)
                        storage_count += 1
                        if b["buffer"] == "weights":
                            self.assertEqual(b["offset"] % 256, 0)
                            self.assertLessEqual(b["offset"] + b["size"], len(weights))
                    self.assertLessEqual(storage_count, 8, f"{step['kernel']} exceeds 8 storage bindings")
                    buffers = [b["buffer"] for b in step["bindings"] if b["buffer"] != "weights"]
                    self.assertEqual(len(buffers), len(set(buffers)), "a buffer bound twice in one step")
                self.assertEqual(used, set(kernels))
                self.assertEqual(program["steps"][-1]["bindings"][0]["buffer"], "output")


@unittest.skipUnless(HAVE_GPU, "no wgpu adapter")
class OpTests(unittest.TestCase):
    """Small graphs through build_program and run_program, against ONNX Runtime on CPU."""

    def check(self, net: Net, x: np.ndarray | None = None) -> None:
        """The fp32 and the fp16 program of `net`, each within its precision's tolerance."""
        from nn_wgsl.run_wgpu import run_program

        if x is None:
            x = np.random.default_rng(1).standard_normal((2, net.in_ch, net.tile, net.tile)).astype(np.float32)
        with tempfile.TemporaryDirectory() as d:
            path = net.save(Path(d) / "net.onnx")
            graph = load_graph(path)
            ref = ort_run(path, x)
        for precision in ("fp32", "fp16"):
            program, weights = build_program(graph, "op", precision)
            got = run_program(program, weights, x)
            self.assertEqual(got.shape, ref.shape)
            ok, worst, scale = within_tolerance(ref, got, precision)
            self.assertTrue(ok, f"{precision}: max|d| {worst:.3e} at scale {scale:.3e}")

    def test_op_conv3x3_relu(self) -> None:
        for tile, cout, bias in ((24, 27, True), (18, 12, False), (15, 8, True)):
            with self.subTest(tile=tile, cout=cout, bias=bias):
                net = Net(5, cout, tile)
                net.op("Relu", [net.conv("input", 5, cout, 3, bias=bias)], "output")
                self.check(net)

    def test_op_depthwise_and_9x9_conv(self) -> None:
        net = Net(4, 3, 24)
        dw = net.op("Relu", [net.conv("input", 4, 4, 5, bias=False, group=4)])
        net.conv(dw, 4, 3, 9, out="output")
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

    def test_op_maxpool_reduces_and_logic(self) -> None:
        net = Net(4, 1, 16)
        gt0 = net.op("Greater", [net.slice("input", 0, 2), net.const(np.array(0.0, np.float32))])
        gt1 = net.op("Greater", [net.slice("input", 2, 4), net.const(np.array(-0.2, np.float32))])
        mask = net.op("Cast", [net.op("And", [gt0, gt1])], to=int(TensorProto.FLOAT))
        pooled = net.op("MaxPool", [net.op("Neg", [net.slice("input", 0, 2)])],
                        kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1])
        diff = net.op("Abs", [net.op("Sub", [pooled, mask])])
        ch_min = net.op("ReduceMin", [diff, net.const(np.array([1], np.int64))], keepdims=1)
        ch_sum = net.op("ReduceSum", [diff, net.const(np.array([1], np.int64))], keepdims=1)
        tot = net.op("ReduceSum", [diff, net.const(np.array([1, 2, 3], np.int64))], keepdims=1)
        denom = net.op("Add", [net.op("Max", [ch_sum, tot]), net.const(np.array(1.0, np.float32))])
        inv = net.op("Reciprocal", [denom])
        net.op("Min", [ch_min, inv], "output")
        self.check(net)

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
    """The shipped v8 unified model on X-Trans, Bayer, CA-splatted, and extreme-contrast tiles."""

    def run_model(self, cfa_type: str, precision: str = "fp32", x: np.ndarray | None = None,
                  names: tuple[str, ...] = ("tile", "clipped tile", "all-zero tile"),
                  ) -> tuple[dict[str, Any], bytes, np.ndarray, np.ndarray]:
        from nn_wgsl.run_wgpu import run_program

        x = model_input(cfa_type) if x is None else x
        program, weights = built(UNIFIED, KEY, precision)
        ref = ort_run(UNIFIED, x)
        got = run_program(program, weights, x)
        for name, r, g in zip(names, ref, got):
            diff = float(np.max(np.abs(r.astype(np.float64) - g)))
            scale = float(np.max(np.abs(r)))
            print(f"\n  {KEY} ({cfa_type}) {precision} {name}: max|d| {diff:.3e}, max|ref| {scale:.3e}, "
                  f"tolerance {tolerance(scale, precision):.3e}", file=sys.stderr)
        ok, worst, scale = within_tolerance(ref, got, precision)
        self.assertTrue(ok, f"{KEY} ({cfa_type}) {precision}: max|d| {worst:.3e} at scale {scale:.3e}")
        return program, weights, x, got

    def test_xtrans_full_model(self) -> None:
        from nn_wgsl.run_wgpu import run_program

        program, weights, x, got = self.run_model("xtrans")
        np.testing.assert_array_equal(run_program(program, weights, x[1:]), got[1:])

    def test_bayer_full_model(self) -> None:
        self.run_model("bayer")

    def test_fp16_xtrans_full_model(self) -> None:
        self.run_model("xtrans", "fp16")

    def test_fp16_bayer_full_model(self) -> None:
        self.run_model("bayer", "fp16")

    def test_ca_splatted_tile_fp32_and_fp16(self) -> None:
        import torch

        from cfa import CFA_REGISTRY
        from export_onnx import verify_tiles
        from splat import splat_raw_cfa_gather

        p = 288
        pat_x = torch.from_numpy(np.tile(CFA_REGISTRY["xtrans"], ((p + 5) // 6, (p + 5) // 6))[:p, :p]).long().unsqueeze(0)
        dr = torch.full((1, 2, p, p), 1.35)
        db = torch.full((1, 2, p, p), -1.10)
        x = np.ascontiguousarray(splat_raw_cfa_gather(verify_tiles(p)["tile"], pat_x, dr, db).numpy(), np.float32)
        for precision in ("fp32", "fp16"):
            with self.subTest(precision=precision):
                self.run_model("xtrans", precision, x, ("ca-splatted tile",))

    def test_fp16_extreme_contrast_tile(self) -> None:
        """Review Focus 3: a dark tile (1e-3) with 20 photosites at 1.0, so signal / mean reaches ~800."""
        mosaic = np.full((1, 1, 288, 288), 1e-3, np.float32)
        spots = np.random.default_rng(3).choice(288 * 288, 20, replace=False)
        mosaic.reshape(-1)[spots] = 1.0
        self.assertGreater(1.0 / max(float(mosaic.mean()), 1e-4), 500)
        for cfa_type in ("xtrans", "bayer"):
            with self.subTest(cfa_type=cfa_type):
                self.run_model(cfa_type, "fp16", model_input(cfa_type, mosaic), ("extreme-contrast tile",))


if __name__ == "__main__":
    unittest.main()
