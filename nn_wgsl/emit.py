# SPDX-License-Identifier: MIT
"""Turn a loaded demosaic Graph into a WGSL program (see program.py) and its weights blob.

Plan, general over the supported op set:
- A tensor is *materialised* (written to a buffer by a step) when it is the graph input or
  output, a spatial or channel reduction output, a MaxPool output, a Conv output, a Conv input
  not already in a buffer, a shared spatial subexpression above the recompute threshold, or a
  spill needed to keep every step within WebGPU's 8 storage-buffer binding cap.
  Every other tensor is *virtual*: an index expression over materialised ones, evaluated in f32
  where it is used.
- A dense Conv absorbs its bias and the single-consumer chain of Relu and DepthToSpace after it;
  a depthwise Conv absorbs its bias and an optional single-consumer Relu. A dense Conv over a
  Concat of materialised tensors reads the parts directly.
- Buffers are reused by liveness: a step's output takes a free buffer, and a buffer is freed
  after the last step that reads its tensor.
- fp16 programs store Conv weights and exposure-normalised U-Net activations as f16, while the
  graph input/output, spatial reductions, and unnormalised full-resolution anchor stages stay f32.

Only numpy, the graph and the WGSL templates are used here; no wgpu.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from . import GENERATOR_VERSION
from .graph import Graph, Node, UnsupportedModel
from .kernels import (CONV_THREADS, GATHER_THREADS, MEAN_THREADS, MEAN_WORKGROUP_BYTES,
                      ConvSpec, DType, DwConvSpec, Expr, conv_kernel, conv_weights,
                      dwconv_kernel, dwconv_weights, gather_kernel, reduce_spatial_kernel,
                      ravel, unravel)
from .program import FORMAT, FORMAT_VERSION, RESERVED_BUFFERS

MAX_STORAGE_BINDINGS = 8   # WebGPU's default maxStorageBuffersPerShaderStage
RECOMPUTE_CALLS = 24       # shared spatial subexpressions at or above this call count materialise
WEIGHT_ALIGN = 256
BUFFER_ALIGN = 16
BINARY = {"Add": "+", "Sub": "-", "Mul": "*", "Div": "/"}
BINARY_FN = {"Max": "max", "Min": "min"}
VIEW_OPS = {"Slice", "Reshape", "Transpose", "Concat", "DepthToSpace", "Cast", "Relu"}
ELEM_BYTES = {"f32": 4, "f16": 2}


@dataclass
class _Step:
    label: str
    code: str
    workgroups: list[int]
    out: str
    reads: list[str]            # tensors bound from binding 1, in order
    params: list[np.ndarray]    # weight tensors bound after the reads
    threads: int                # invocations per workgroup
    shared: int = 0             # workgroup memory bytes


def _f32(v: float) -> str:
    f = float(np.float32(v))
    if not math.isfinite(f):
        raise UnsupportedModel(f"constant {v} is not finite")
    return f"{f!r}f"


def _clean(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", name)


def _is_spatial_reduce(n: Node) -> bool:
    return n.op in ("ReduceMean", "ReduceSum") and 2 in n.attrs["axes"]


class _Exprs:
    """Builds the WGSL functions that evaluate tensors element by element, in f32. Materialised
    tensors (keys of `dtypes`) are leaves, read from storage bindings 1, 2, ... in the order first
    met, and widened to f32 when stored as f16."""

    def __init__(self, graph: Graph, producer: dict[str, Node], dtypes: dict[str, DType]) -> None:
        self.g, self.producer, self.mat = graph, producer, dtypes
        self.names: dict[str, str] = {}
        self.fns: list[str] = []
        self.leaves: list[str] = []

    def build(self, tensor: str, compute: bool) -> Expr:
        """The expression of `tensor`: computed from its producer when `compute` (the step that
        materialises it), else read from its buffer if it has one."""
        root = self._fn(tensor, as_leaf=not compute)
        decls = tuple(f"@group(0) @binding({k + 1}) var<storage, read> src{k}: array<{self.mat[t]}>;"
                      for k, t in enumerate(self.leaves))
        return Expr(decls, tuple(self.fns), root)

    def _shape(self, t: str) -> tuple[int, ...]:
        return self.g.shapes[t]

    def _fn(self, t: str, as_leaf: bool = True) -> str:
        key = t if as_leaf else f"\0{t}"
        if key not in self.names:
            name = f"t{len(self.names)}"
            self.names[key] = name
            body = self._leaf(t) if as_leaf and t in self.mat else self._body(t)
            self.fns.append(f"// {_clean(t)}\nfn {name}(tile: u32, i: u32) -> f32 {{\n{body}\n}}")
        return self.names[key]

    def _leaf(self, t: str) -> str:
        k = len(self.leaves)
        self.leaves.append(t)
        load = f"src{k}[tile * {math.prod(self._shape(t))}u + i]"
        return f"  return {load if self.mat[t] == 'f32' else f'f32({load})'};"

    def _call(self, t: str, index: str) -> str:
        """WGSL for element `index` of t; scalar constants are inlined."""
        if t in self.g.initializers:
            value = self.g.initializers[t]
            if value.size != 1:
                raise UnsupportedModel(f"constant operand {t!r} of shape {value.shape}")
            return _f32(float(value.reshape(-1)[0]))
        return f"{self._fn(t)}(tile, {index})"

    def _body(self, t: str) -> str:
        if t not in self.producer:
            raise UnsupportedModel(f"tensor {t!r} has no producer")
        n = self.producer[t]
        lines: list[str] = []
        if n.op in BINARY:
            op = "Binary"
        elif n.op in BINARY_FN:
            op = "BinaryFn"
        elif n.op in ("ReduceSum", "ReduceMin") and n.attrs.get("axes") == (1,):
            op = "ReduceChannel"
        else:
            op = n.op
        method = getattr(self, f"_op_{op}", None)
        if method is None:
            raise UnsupportedModel(f"{n.op}: output {t!r} must be materialised")
        value = method(n, self._shape(t), lines)
        return "\n".join(lines + [f"  return {value};"])

    @staticmethod
    def _let_index(shape: tuple[int, ...], lines: list[str]) -> list[str]:
        """Declare d<axis> for the multi-index of i in `shape`; returns the per-axis expressions."""
        idx = unravel("i", shape)
        for a, e in enumerate(idx):
            if e != "0u":
                lines.append(f"  let d{a} = {e};")
        return [e if e == "0u" else f"d{a}" for a, e in enumerate(idx)]

    def _broadcast_operands(self, n: Node, so: tuple[int, ...], lines: list[str]) -> list[str]:
        """Evaluate binary operands with numpy-style broadcasting; deduplicate identical inputs."""
        if len(n.inputs) == 2 and n.inputs[0] == n.inputs[1]:
            sx = self._shape(n.inputs[0])
            if sx == so:
                lines.append(f"  let v0 = {self._call(n.inputs[0], 'i')};")
                return ["v0", "v0"]
            if math.prod(sx) == 1:
                lines.append(f"  let v0 = {self._call(n.inputs[0], '0u')};")
                return ["v0", "v0"]
        operands = []
        idx: list[str] | None = None
        for x in n.inputs:
            sx = self._shape(x)
            if sx == so:
                operands.append(self._call(x, "i"))
            elif math.prod(sx) == 1:
                operands.append(self._call(x, "0u"))
            else:
                idx = idx or self._let_index(so, lines)
                padded = (1,) * (len(so) - len(sx)) + sx
                operands.append(self._call(x, ravel([e if d != 1 else "0u" for e, d in zip(idx, padded)], padded)))
        return operands

    def _op_Reshape(self, n: Node, so: tuple[int, ...], lines: list[str]) -> str:
        return self._call(n.inputs[0], "i")

    def _op_Cast(self, n: Node, so: tuple[int, ...], lines: list[str]) -> str:
        return self._call(n.inputs[0], "i")

    def _op_Slice(self, n: Node, so: tuple[int, ...], lines: list[str]) -> str:
        idx = self._let_index(so, lines)
        for a, start in zip(n.attrs["axes"], n.attrs["starts"]):
            if start:
                idx[a] = f"{start}u" if idx[a] == "0u" else f"({idx[a]} + {start}u)"
        return self._call(n.inputs[0], ravel(idx, self._shape(n.inputs[0])))

    def _op_Transpose(self, n: Node, so: tuple[int, ...], lines: list[str]) -> str:
        out = self._let_index(so, lines)
        idx = ["0u"] * len(so)
        for a, p in enumerate(n.attrs["perm"]):
            idx[p] = out[a]
        return self._call(n.inputs[0], ravel(idx, self._shape(n.inputs[0])))

    def _op_DepthToSpace(self, n: Node, so: tuple[int, ...], lines: list[str]) -> str:
        r, mode = n.attrs["blocksize"], n.attrs["mode"]
        h, w = self._shape(n.inputs[0])[2:]
        lines += [f"  let c = i / {so[2] * so[3]}u;", f"  let yy = (i / {so[3]}u) % {so[2]}u;",
                  f"  let xx = i % {so[3]}u;", f"  let dy = yy % {r}u;", f"  let dx = xx % {r}u;"]
        cin = f"c * {r * r}u + dy * {r}u + dx" if mode == "CRD" else f"(dy * {r}u + dx) * {so[1]}u + c"
        return self._call(n.inputs[0], f"({cin}) * {h * w}u + (yy / {r}u) * {w}u + xx / {r}u")

    def _op_Concat(self, n: Node, so: tuple[int, ...], lines: list[str]) -> str:
        plane = math.prod(so[2:])
        lines += [f"  let c = i / {plane}u;", f"  let r = i % {plane}u;"]
        off = 0
        for x in n.inputs[:-1]:
            end = off + self._shape(x)[1]
            index = "i" if off == 0 else f"(c - {off}u) * {plane}u + r"
            lines.append(f"  if (c < {end}u) {{ return {self._call(x, index)}; }}")
            off = end
        return self._call(n.inputs[-1], f"(c - {off}u) * {plane}u + r")

    def _op_Binary(self, n: Node, so: tuple[int, ...], lines: list[str]) -> str:
        """Add, Sub, Mul, Div with ONNX (numpy-style) broadcasting."""
        a, b = self._broadcast_operands(n, so, lines)
        rhs = f"({b})" if b.startswith("-") else b
        return f"{a} {BINARY[n.op]} {rhs}"

    def _op_BinaryFn(self, n: Node, so: tuple[int, ...], lines: list[str]) -> str:
        a, b = self._broadcast_operands(n, so, lines)
        return f"{BINARY_FN[n.op]}({a}, {b})"

    def _op_Greater(self, n: Node, so: tuple[int, ...], lines: list[str]) -> str:
        a, b = self._broadcast_operands(n, so, lines)
        return f"select(0.0, 1.0, {a} > {b})"

    def _op_And(self, n: Node, so: tuple[int, ...], lines: list[str]) -> str:
        a, b = self._broadcast_operands(n, so, lines)
        return f"select(0.0, 1.0, ({a} != 0.0) && ({b} != 0.0))"

    def _op_Relu(self, n: Node, so: tuple[int, ...], lines: list[str]) -> str:
        return f"max({self._call(n.inputs[0], 'i')}, 0.0)"

    def _op_Neg(self, n: Node, so: tuple[int, ...], lines: list[str]) -> str:
        return f"-({self._call(n.inputs[0], 'i')})"

    def _op_Abs(self, n: Node, so: tuple[int, ...], lines: list[str]) -> str:
        return f"abs({self._call(n.inputs[0], 'i')})"

    def _op_Reciprocal(self, n: Node, so: tuple[int, ...], lines: list[str]) -> str:
        return f"(1.0 / ({self._call(n.inputs[0], 'i')}))"

    def _op_Clip(self, n: Node, so: tuple[int, ...], lines: list[str]) -> str:
        value = self._call(n.inputs[0], "i")
        if n.attrs["min"] is not None:
            value = f"max({value}, {_f32(n.attrs['min'])})"
        if n.attrs["max"] is not None:
            value = f"min({value}, {_f32(n.attrs['max'])})"
        return value

    def _op_MaxPool(self, n: Node, so: tuple[int, ...], lines: list[str]) -> str:
        kh = int(n.attrs["kernel_shape"][0])
        pad = kh // 2
        _, _, h, w = so
        plane = h * w
        src = n.inputs[0]
        lines += [
            f"  let c_base = (i / {plane}u) * {plane}u;",
            f"  let rem = i % {plane}u;",
            f"  let y = i32(rem / {w}u);",
            f"  let x = i32(rem % {w}u);",
            f"  var m = {self._call(src, 'i')};",
        ]
        for dy in range(-pad, pad + 1):
            for dx in range(-pad, pad + 1):
                if dy == 0 and dx == 0:
                    continue
                iy = "y" if dy == 0 else (f"y + {dy}" if dy > 0 else f"y - {-dy}")
                ix = "x" if dx == 0 else (f"x + {dx}" if dx > 0 else f"x - {-dx}")
                conds = []
                if dy < 0:
                    conds.append(f"{iy} >= 0")
                elif dy > 0:
                    conds.append(f"{iy} < {h}")
                if dx < 0:
                    conds.append(f"{ix} >= 0")
                elif dx > 0:
                    conds.append(f"{ix} < {w}")
                idx_expr = f"c_base + u32({iy}) * {w}u + u32({ix})"
                lines.append(f"  if ({' && '.join(conds)}) {{ m = max(m, {self._call(src, idx_expr)}); }}")
        return "m"

    def _op_ReduceChannel(self, n: Node, so: tuple[int, ...], lines: list[str]) -> str:
        src = n.inputs[0]
        c_in, h, w = self._shape(src)[1:]
        plane = h * w
        lines.append(f"  var acc = {self._call(src, 'i')};")
        if c_in > 1:
            step = f"acc = min(acc, {self._call(src, f'c * {plane}u + i')});" if n.op == "ReduceMin" \
                else f"acc += {self._call(src, f'c * {plane}u + i')};"
            lines.append(f"  for (var c = 1u; c < {c_in}u; c++) {{ {step} }}")
        return "acc"


def _conv_blocking(cout: int, out_w: int) -> tuple[int, int]:
    """(output pixels per invocation, output channels per workgroup)."""
    px = next(v for v in (4, 2, 1) if out_w % v == 0)
    cb = 4 if cout <= 4 or (cout % 8 and cout % 4 == 0) else 8
    return px, cb


class _Planner:
    def __init__(self, g: Graph, half: bool) -> None:
        self.g, self.half = g, half
        producer = {o: n for n in g.nodes for o in n.outputs}
        needed: set[str] = set()
        todo = [g.output]
        while todo:
            t = todo.pop()
            if t in needed or t not in producer:
                continue
            needed.add(t)
            todo.extend(producer[t].inputs)
        self.nodes = [n for n in g.nodes if any(o in needed for o in n.outputs)]
        for n in self.nodes:
            if len(n.outputs) != 1:
                raise UnsupportedModel(f"{n.op}: {len(n.outputs)} outputs")
        self.producer = {n.outputs[0]: n for n in self.nodes}
        consumers: dict[str, list[Node]] = {}
        for n in self.nodes:
            for x in n.inputs:
                if x:
                    consumers.setdefault(x, []).append(n)

        # Dense Convs absorb single-consumer Relu / DepthToSpace; depthwise Convs absorb Relu.
        self.absorbed: set[int] = set()
        self.epilogue: dict[int, tuple[str, bool, tuple[int, str] | None]] = {}
        index = {id(n): i for i, n in enumerate(self.nodes)}
        for i, n in enumerate(self.nodes):
            if n.op != "Conv":
                continue
            t, relu, d2s = n.outputs[0], False, None
            dense = int(n.attrs.get("group", 1)) == 1
            while t != g.output and len(consumers.get(t, [])) == 1:
                c = consumers[t][0]
                if c.op == "Relu" and not relu:
                    relu = True
                elif c.op == "DepthToSpace" and d2s is None and dense:
                    d2s = (int(c.attrs["blocksize"]), str(c.attrs["mode"]))
                else:
                    break
                self.absorbed.add(index[id(c)])
                t = c.outputs[0]
            self.epilogue[i] = (t, relu, d2s)

        base = {g.input} | {t for t, _, _ in self.epilogue.values()}
        base |= {n.outputs[0] for n in self.nodes
                 if n.op in ("ReduceMean", "ReduceSum", "ReduceMin", "MaxPool")}
        self.mat = set(base) | {g.output}
        self.conv_inputs: dict[int, list[str]] = {}

        # Topological pass: materialise nontrivial shared spatial DAG nodes and Conv inputs.
        for i, n in enumerate(self.nodes):
            if i in self.absorbed:
                continue
            t = n.outputs[0]
            if n.op == "Conv":
                x = n.inputs[0]
                if x in g.initializers:
                    raise UnsupportedModel(f"Conv: constant input {x!r}")
                cat = self.producer.get(x)
                dense = int(n.attrs.get("group", 1)) == 1
                if x in self.mat:
                    parts = [x]
                elif (dense and cat is not None and cat.op == "Concat" and x != g.output
                      and all(p in self.mat for p in cat.inputs)
                      and len(set(cat.inputs)) == len(cat.inputs)
                      and len(cat.inputs) + 3 <= MAX_STORAGE_BINDINGS):
                    parts = list(cat.inputs)
                else:
                    parts = [x]
                    self.mat.add(x)
                self.conv_inputs[i] = parts
            elif (len(consumers.get(t, [])) >= 2 and n.op not in VIEW_OPS
                  and math.prod(self._shape(t)) > 1):
                _, calls = self._trace_stats(t, compute=True)
                if calls >= RECOMPUTE_CALLS:
                    self.mat.add(t)

        # Ensure every materialised non-Conv step stays within MAX_STORAGE_BINDINGS - 1 read leaves.
        self._spill_excess_leaves()

        # Dtype selection for fp16:
        # - If all Convs live in the normalised U-Net (as in v7 or small op graphs), every
        #   materialised tensor except input, output and spatial reductions is f16.
        # - When full-resolution bias-free analytical Convs exist alongside biased U-Net Convs
        #   (as in v8 SparseRGBUNet's directional/guided anchors), keep those unnormalised
        #   full-resolution anchor tensors in f32 so dark/extreme-contrast ratios never overflow f16.
        tile_h = self._shape(g.input)[2]
        spatial_reduces = {n.outputs[0] for n in self.nodes if _is_spatial_reduce(n)}
        has_biased_conv = any(n.op == "Conv" and len(n.inputs) > 2 and bool(n.inputs[2]) for n in self.nodes)
        has_unbiased_fullres_conv = any(
            n.op == "Conv" and not (len(n.inputs) > 2 and bool(n.inputs[2])) and self._shape(n.outputs[0])[2] == tile_h
            for n in self.nodes
        )
        if half and has_biased_conv and has_unbiased_fullres_conv:
            f16_set: set[str] = set()
            for i, n in enumerate(self.nodes):
                if n.op == "Conv" and len(n.inputs) > 2 and bool(n.inputs[2]):
                    f16_set.add(self.epilogue[i][0])
                    f16_set.update(self.conv_inputs[i])
            for t in self.mat:
                sh = self._shape(t)
                if len(sh) == 4 and 1 < sh[2] < tile_h:
                    f16_set.add(t)
            f16_set -= {g.input, g.output} | spatial_reduces
            self.dtypes: dict[str, DType] = {t: "f16" if t in f16_set else "f32" for t in self.mat}
        else:
            keep = {g.input, g.output} | spatial_reduces
            self.dtypes = {t: "f16" if half and t not in keep else "f32" for t in self.mat}

        self.steps: list[_Step] = []
        for i, n in enumerate(self.nodes):
            if n.op == "Conv":
                self.steps.append(self._conv(i, n))
            elif _is_spatial_reduce(n):
                self.steps.append(self._spatial_reduce(n))
            elif i not in self.absorbed and n.outputs[0] in self.mat:
                self.steps.append(self._gather(n.outputs[0]))

    def _shape(self, t: str) -> tuple[int, ...]:
        return self.g.shapes[t]

    def _trace_stats(self, root: str, compute: bool) -> tuple[list[str], int]:
        leaves: list[str] = []
        calls = 0

        def visit(t: str, as_leaf: bool) -> None:
            nonlocal calls
            if t in self.g.initializers:
                return
            calls += 1
            if as_leaf and t in self.mat:
                if t not in leaves:
                    leaves.append(t)
                return
            n = self.producer[t]
            for x in dict.fromkeys(inp for inp in n.inputs if inp):
                visit(x, True)

        visit(root, not compute)
        return leaves, calls

    def _spill_excess_leaves(self) -> None:
        max_leaves = MAX_STORAGE_BINDINGS - 1
        changed = True
        while changed:
            changed = False
            for i, n in enumerate(self.nodes):
                if i in self.absorbed:
                    continue
                t = n.outputs[0]
                if t not in self.mat or n.op == "Conv":
                    continue
                spatial = _is_spatial_reduce(n)
                root = n.inputs[0] if spatial else t
                compute = not spatial
                leaves, _ = self._trace_stats(root, compute)
                while len(leaves) > max_leaves:
                    cands: list[tuple[int, int, str]] = []

                    def collect(u: str, is_root: bool) -> None:
                        if u in self.g.initializers or (not is_root and u in self.mat):
                            return
                        pu = self.producer[u]
                        for x in pu.inputs:
                            if x:
                                collect(x, False)
                        if not is_root and pu.op not in ("Slice", "Reshape", "Transpose", "Cast"):
                            ul, uc = self._trace_stats(u, compute=True)
                            if 2 <= len(ul) <= max_leaves:
                                cands.append((len(ul), uc, u))

                    collect(root, compute)
                    if not cands:
                        raise UnsupportedModel(f"{t!r} reads {len(leaves)} tensors and cannot be split")
                    cands.sort(key=lambda item: (item[0], item[1]))
                    self.mat.add(cands[-1][2])
                    changed = True
                    leaves, _ = self._trace_stats(root, compute)

    def _exprs(self, tensor: str, compute: bool) -> tuple[Expr, list[str]]:
        e = _Exprs(self.g, self.producer, self.dtypes)
        expr = e.build(tensor, compute)
        if len(e.leaves) + 1 > MAX_STORAGE_BINDINGS:
            raise UnsupportedModel(f"{tensor!r} reads {len(e.leaves)} tensors")
        return expr, e.leaves

    def _gather(self, t: str) -> _Step:
        expr, leaves = self._exprs(t, compute=True)
        code, groups = gather_kernel(expr, math.prod(self._shape(t)), self.dtypes[t])
        return _Step(f"gather_{_clean(t)}", code, groups, t, leaves, [], GATHER_THREADS)

    def _spatial_reduce(self, n: Node) -> _Step:
        x = n.inputs[0]
        shape = self._shape(x)
        if len(shape) != 4:
            raise UnsupportedModel(f"{n.op}: input rank {len(shape)}")
        expr, leaves = self._exprs(x, compute=False)
        axes = n.attrs["axes"]
        if axes == (1, 2, 3):
            channels, plane = 1, shape[1] * shape[2] * shape[3]
        else:
            channels, plane = shape[1], shape[2] * shape[3]
        divide = n.op == "ReduceMean"
        prefix = "mean" if divide else "sum"
        code, groups = reduce_spatial_kernel(expr, channels, plane, divide=divide)
        return _Step(f"{prefix}_{_clean(n.outputs[0])}", code, groups, n.outputs[0], leaves, [],
                     MEAN_THREADS, MEAN_WORKGROUP_BYTES)

    def _conv(self, i: int, n: Node) -> _Step:
        final, relu, d2s = self.epilogue[i]
        parts = self.conv_inputs[i]
        w = self.g.initializers[n.inputs[1]].astype(np.float32)
        b = self.g.initializers[n.inputs[2]].astype(np.float32) if len(n.inputs) > 2 and n.inputs[2] else None
        cout, cin_per_group, k, _ = w.shape
        group = int(n.attrs.get("group", 1))
        x_shape, y_shape = self._shape(n.inputs[0]), self._shape(n.outputs[0])
        ho, wo = y_shape[2:]
        pads = n.attrs["pads"]
        wts: DType = "f16" if self.half else "f32"

        if group > 1:
            if len(parts) != 1 or len(x_shape) != 4 or x_shape[1] != cout or cin_per_group != 1 or d2s is not None:
                raise UnsupportedModel(f"Conv: bad depthwise shape {x_shape} for weight {w.shape}")
            dw_spec = DwConvSpec(
                channels=cout, k=k, pads=(int(pads[0]), int(pads[1])),
                hw=(ho, wo), relu=relu, src=self.dtypes[parts[0]], dst=self.dtypes[final], wts=wts,
            )
            code, groups = dwconv_kernel(dw_spec)
            label = f"dwconv{k}x{k}_{cout}ch_{ho}x{wo}" + "_relu" * relu
            params = list(dwconv_weights(w, b, wts))
            if not all(np.isfinite(p).all() for p in params):
                raise UnsupportedModel(f"Conv {n.inputs[1]!r}: weights overflow {wts}")
            return _Step(label, code, groups, final, parts, params, GATHER_THREADS)

        cin = cin_per_group
        if len(x_shape) != 4 or x_shape[1] != cin:
            raise UnsupportedModel(f"Conv: input shape {x_shape} for weight {w.shape}")
        if d2s is not None:
            r = d2s[0]
            if self._shape(final) != (1, cout // (r * r), ho * r, wo * r) or cout % (r * r):
                raise UnsupportedModel(f"DepthToSpace: shape {self._shape(final)} after Conv {y_shape}")
        px, cb = _conv_blocking(cout, wo)
        spec = ConvSpec(segments=tuple(self._shape(p)[1] for p in parts), cout=cout, k=k,
                        stride=int(n.attrs["strides"][0]), pads=(int(pads[0]), int(pads[1])),
                        in_hw=(x_shape[2], x_shape[3]), out_hw=(ho, wo), relu=relu, d2s=d2s, px=px, cb=cb,
                        srcs=tuple(self.dtypes[p] for p in parts), dst=self.dtypes[final], wts=wts)
        code, groups = conv_kernel(spec)
        label = (f"conv{k}x{k}s{spec.stride}_{cin}to{cout}_{x_shape[2]}x{x_shape[3]}"
                 + "_relu" * relu + (f"_d2s{d2s[0]}{d2s[1].lower()}" if d2s else "")
                 + (f"_{len(parts)}parts" if len(parts) > 1 else ""))
        params = list(conv_weights(w, b, cb, wts))
        if not all(np.isfinite(p).all() for p in params):
            raise UnsupportedModel(f"Conv {n.inputs[1]!r}: weights overflow {wts}")
        return _Step(label, code, groups, final, parts, params, CONV_THREADS)


def _io(g: Graph) -> tuple[int, int, int]:
    si, so = g.shapes[g.input], g.shapes[g.output]
    if len(si) != 4 or si[0] != 1 or si[2] != si[3]:
        raise UnsupportedModel(f"io: input shape {si}")
    if len(so) != 4 or so[0] != 1 or so[2:] != si[2:]:
        raise UnsupportedModel(f"io: output shape {so} for input {si}")
    if g.output == g.input:
        raise UnsupportedModel("io: the output is the input")
    return si[2], si[1], so[1]


def _allocate(steps: list[_Step], g: Graph,
              dtypes: dict[str, DType]) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Buffers by liveness: best fit among the free ones, else grow the largest free one, else a new one."""
    last: dict[str, int] = {}
    for s_idx, step in enumerate(steps):
        for t in step.reads:
            last[t] = s_idx
    sizes: list[int] = []
    free: list[int] = []
    where: dict[str, int] = {}
    for s_idx, step in enumerate(steps):
        if step.out != g.output:
            nbytes = math.prod(g.shapes[step.out]) * ELEM_BYTES[dtypes[step.out]]
            need = -(-nbytes // BUFFER_ALIGN) * BUFFER_ALIGN
            fits = sorted((sizes[b], b) for b in free if sizes[b] >= need)
            if fits:
                buf = fits[0][1]
            elif free:
                buf = max(free, key=lambda b: (sizes[b], -b))
                sizes[buf] = need
            else:
                buf = len(sizes)
                sizes.append(need)
            if buf in free:
                free.remove(buf)
            where[step.out] = buf
            if step.out not in last:
                free.append(buf)
        for t in dict.fromkeys(step.reads):
            if last[t] == s_idx and t in where:
                free.append(where[t])
    names = {t: f"a{b}" for t, b in where.items()}
    names[g.input], names[g.output] = "input", "output"
    return [{"name": f"a{b}", "bytes_per_tile": size} for b, size in enumerate(sizes)], names


def build_program(graph: Graph, model_key: str,
                  precision: Literal["fp32", "fp16"]) -> tuple[dict[str, Any], bytes]:
    """The program dict (program.py) and its weights blob for `graph`."""
    if precision not in ("fp32", "fp16"):
        raise ValueError(f"precision {precision!r}")
    half = precision == "fp16"
    tile, in_channels, out_channels = _io(graph)
    planner = _Planner(graph, half)
    steps = planner.steps
    buffers, names = _allocate(steps, graph, planner.dtypes)
    assert not {b["name"] for b in buffers} & set(RESERVED_BUFFERS)

    blob = bytearray()
    kernels: dict[str, str] = {}      # code -> name
    taken: set[str] = set()
    program_steps = []
    for step in steps:
        code = "enable f16;\n" + step.code if half else step.code
        if code not in kernels:
            name, n = step.label, 2
            while name in taken:
                name, n = f"{step.label}_{n}", n + 1
            kernels[code] = name
            taken.add(name)
        bindings: list[dict[str, Any]] = [{"binding": 0, "buffer": names[step.out]}]
        bindings += [{"binding": k + 1, "buffer": names[t]} for k, t in enumerate(step.reads)]
        for k, param in enumerate(step.params):
            blob += b"\0" * (-len(blob) % WEIGHT_ALIGN)
            bindings.append({"binding": len(step.reads) + 1 + k, "buffer": "weights",
                             "offset": len(blob), "size": param.nbytes})
            blob += param.tobytes()
        program_steps.append({"kernel": kernels[code], "bindings": bindings, "workgroups": step.workgroups})

    weights = bytes(blob)
    program: dict[str, Any] = {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "generator_version": GENERATOR_VERSION,
        "model_key": model_key,
        "precision": precision,
        "requires": ["shader-f16"] if half else [],
        "limits": {"maxComputeWorkgroupStorageSize": max(s.shared for s in steps),
                   "maxComputeInvocationsPerWorkgroup": max(s.threads for s in steps)},
        "io": {"tile": tile, "in_channels": in_channels, "out_channels": out_channels},
        "weights": {"file": f"{model_key}.{precision}.weights.bin", "bytes": len(weights),
                    "sha256": hashlib.sha256(weights).hexdigest()},
        "buffers": buffers,
        "kernels": [{"name": name, "code": code} for code, name in kernels.items()],
        "steps": program_steps,
    }
    return program, weights
