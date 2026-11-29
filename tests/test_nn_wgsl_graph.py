#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""nn_wgsl.graph: the exported demosaic graph loads into a typed IR; anything else is refused."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from nn_wgsl.graph import Graph, UnsupportedModel, load_graph  # noqa: E402

CKPT = REPO_ROOT / "shared" / "public" / "checkpoints"
XTRANS = CKPT / "xtrans_w16_base.onnx"
BAYER = CKPT / "bayer_w16_base.onnx"


def _save(tmp: Path, nodes: list[onnx.NodeProto], inits: list[onnx.TensorProto], name: str) -> Path:
    graph = helper.make_graph(
        nodes, "g",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["batch", 2, 8, 8])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, ["batch", 2, 8, 8])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    path = tmp / name
    onnx.save(model, str(path))
    return path


class GraphTests(unittest.TestCase):
    def test_xtrans_conv_shapes(self) -> None:
        g = load_graph(XTRANS)
        got = [g.initializers[n.inputs[1]].shape for n in g.nodes if n.op == "Conv"]
        self.assertEqual(got, [(72, 45, 3, 3), (72, 72, 3, 3), (72, 72, 2, 2), (144, 72, 3, 3),
                               (144, 144, 3, 3), (288, 144, 1, 1), (72, 144, 3, 3), (72, 72, 3, 3),
                               (27, 72, 1, 1)])

    def test_bayer_loads(self) -> None:
        g = load_graph(BAYER)
        first = next(n for n in g.nodes if n.op == "Conv")
        self.assertEqual(g.initializers[first.inputs[1]].shape[1], 8)

    def test_output_shape(self) -> None:
        for p in (XTRANS, BAYER):
            g = load_graph(p)
            self.assertEqual(g.shapes["output"], (1, 3, 288, 288))
            self.assertEqual((g.input, g.output), ("input", "output"))

    def test_unknown_op_rejected(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            p = _save(Path(d), [helper.make_node("Sigmoid", ["input"], ["output"])], [], "s.onnx")
            with self.assertRaises(UnsupportedModel) as cm:
                load_graph(p)
            self.assertIn("Sigmoid", str(cm.exception))

    def test_grouped_conv_rejected(self) -> None:
        import tempfile
        w = numpy_helper.from_array(np.zeros((2, 1, 1, 1), np.float32), "w")
        with tempfile.TemporaryDirectory() as d:
            node = helper.make_node("Conv", ["input", "w"], ["output"], group=2, kernel_shape=[1, 1])
            p = _save(Path(d), [node], [w], "c.onnx")
            with self.assertRaises(UnsupportedModel) as cm:
                load_graph(p)
            self.assertIn("group", str(cm.exception))

    def test_small_input_shapes_follow_the_model(self) -> None:
        import tempfile
        w = numpy_helper.from_array(np.zeros((2, 2, 3, 3), np.float32), "w")
        with tempfile.TemporaryDirectory() as d:
            node = helper.make_node("Conv", ["input", "w"], ["output"], kernel_shape=[3, 3], pads=[1, 1, 1, 1])
            g = load_graph(_save(Path(d), [node], [w], "ok.onnx"))
            self.assertEqual(g.shapes["output"], (1, 2, 8, 8))

    def _load(self, node: onnx.NodeProto, **inits: np.ndarray) -> Graph:
        import tempfile
        t = [numpy_helper.from_array(v, k) for k, v in inits.items()]
        with tempfile.TemporaryDirectory() as d:
            return load_graph(_save(Path(d), [node], t, "n.onnx"))

    def _slice(self, starts: list[int], ends: list[int], axes: list[int]) -> Graph:
        i = lambda v: np.array(v, np.int64)  # noqa: E731
        node = helper.make_node("Slice", ["input", "st", "en", "ax"], ["output"])
        return self._load(node, st=i(starts), en=i(ends), ax=i(axes))

    def test_slice_is_normalised(self) -> None:
        g = self._slice([-1], [2**63 - 1], [-3])
        self.assertEqual(g.nodes[0].attrs, {"starts": (1,), "ends": (2,), "axes": (1,)})
        self.assertEqual(g.shapes["output"], (1, 1, 8, 8))

    def test_slice_bad_values_rejected(self) -> None:
        for args in ([[0], [1], [4]], [[0], [1], [-5]], [[3], [3], [2]], [[5], [2], [2]], [[9], [20], [2]]):
            with self.subTest(args=args), self.assertRaises(UnsupportedModel):
                self._slice(*args)

    def _conv(self, k: int, pads: list[int]) -> Graph:
        node = helper.make_node("Conv", ["input", "w"], ["output"], kernel_shape=[k, k], pads=pads)
        return self._load(node, w=np.zeros((2, 2, k, k), np.float32))

    def test_conv_pad_bounds(self) -> None:
        self._conv(3, [1, 1, 1, 1])
        self._conv(2, [0, 0, 0, 0])
        for k, p in ((3, 5), (2, 1), (1, 1)):
            with self.subTest(k=k, p=p), self.assertRaises(UnsupportedModel):
                self._conv(k, [p] * 4)

    def test_missing_or_bad_attrs_rejected(self) -> None:
        bad = [
            helper.make_node("Transpose", ["input"], ["output"], perm=[0, 0, 2, 3]),
            helper.make_node("DepthToSpace", ["input"], ["output"]),
            helper.make_node("DepthToSpace", ["input"], ["output"], blocksize=4),
            helper.make_node("Concat", ["input", "input"], ["output"]),
            helper.make_node("Concat", ["input", "input"], ["output"], axis=2),
            helper.make_node("Relu", ["input"], ["output"], foo=1),
            helper.make_node("Clip", ["input"], ["output"], min=0.0),
        ]
        for node in bad:
            with self.subTest(op=node.op_type), self.assertRaises(UnsupportedModel):
                self._load(node)

    def test_default_transpose_and_negative_concat_axis(self) -> None:
        g = self._load(helper.make_node("Transpose", ["input"], ["output"]))
        self.assertEqual(g.nodes[0].attrs["perm"], (3, 2, 1, 0))
        g = self._load(helper.make_node("Concat", ["input", "input"], ["output"], axis=-3))
        self.assertEqual(g.nodes[0].attrs["axis"], 1)

    def test_no_wgpu_import(self) -> None:
        code = "import sys, nn_wgsl.graph; sys.exit(1 if 'wgpu' in sys.modules else 0)"
        r = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT)
        self.assertEqual(r.returncode, 0)


if __name__ == "__main__":
    unittest.main()
