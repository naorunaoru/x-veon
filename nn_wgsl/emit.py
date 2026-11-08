# SPDX-License-Identifier: MIT
"""Turn a loaded demosaic Graph into a WGSL program (see program.py) and its weights blob.

Plan, general over the supported op set:
- A tensor is *materialised* (written to a buffer by a step) when it is the graph input or
  output, a ReduceMean output, a Conv output, or a Conv input that is not already in a buffer.
  Every other tensor is *virtual*: an index expression over materialised ones (Slice, Concat,
  Reshape, Transpose, DepthToSpace, Relu, Clip, Mul, Div, Add), evaluated where it is used.
- A Conv absorbs its bias and the single-consumer chain of Relu and DepthToSpace after it; the
  chain's last tensor is what it stores. A Conv over a Concat of materialised tensors reads the
  parts directly. Each Conv, ReduceMean and other materialised tensor is one step.
- Buffers are reused by liveness: a step's output takes a free buffer, and a buffer is freed
  after the last step that reads its tensor.
- fp16 programs store the Conv weights and every materialised tensor other than the graph input,
  the graph output and the ReduceMean outputs as f16: from the first Conv's input to the last
  Conv's (fused) output. Expressions, and so the normalisation and the tail, evaluate in f32;
  Convs accumulate in f32 with an f32 bias. fp32 programs store everything as f32.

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
from .kernels import (CONV_THREADS, GATHER_THREADS, MEAN_THREADS, MEAN_WORKGROUP_BYTES, ConvSpec, DType, Expr,
                      conv_kernel, conv_weights, gather_kernel, mean_kernel, ravel, unravel)
from .program import FORMAT, FORMAT_VERSION, RESERVED_BUFFERS

MAX_STORAGE_BINDINGS = 8   # WebGPU's default maxStorageBuffersPerShaderStage
WEIGHT_ALIGN = 256
BUFFER_ALIGN = 16
BINARY = {"Add": "+", "Mul": "*", "Div": "/"}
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
        op = "Binary" if n.op in BINARY else n.op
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

    def _op_Reshape(self, n: Node, so: tuple[int, ...], lines: list[str]) -> str:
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
        """Add, Mul, Div with ONNX (numpy-style) broadcasting."""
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
        return f"{operands[0]} {BINARY[n.op]} {operands[1]}"

    def _op_Relu(self, n: Node, so: tuple[int, ...], lines: list[str]) -> str:
        return f"max({self._call(n.inputs[0], 'i')}, 0.0)"

    def _op_Clip(self, n: Node, so: tuple[int, ...], lines: list[str]) -> str:
        value = self._call(n.inputs[0], "i")
        if n.attrs["min"] is not None:
            value = f"max({value}, {_f32(n.attrs['min'])})"
        if n.attrs["max"] is not None:
            value = f"min({value}, {_f32(n.attrs['max'])})"
        return value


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
                consumers.setdefault(x, []).append(n)

        # Each Conv absorbs the single-consumer Relu / DepthToSpace chain after it.
        self.absorbed: set[int] = set()
        self.epilogue: dict[int, tuple[str, bool, tuple[int, str] | None]] = {}
        index = {id(n): i for i, n in enumerate(self.nodes)}
        for i, n in enumerate(self.nodes):
            if n.op != "Conv":
                continue
            t, relu, d2s = n.outputs[0], False, None
            while t != g.output and len(consumers.get(t, [])) == 1:
                c = consumers[t][0]
                if c.op == "Relu":
                    relu = True
                elif c.op == "DepthToSpace" and d2s is None:
                    d2s = (int(c.attrs["blocksize"]), str(c.attrs["mode"]))
                else:
                    break
                self.absorbed.add(index[id(c)])
                t = c.outputs[0]
            self.epilogue[i] = (t, relu, d2s)

        base = {g.input} | {t for t, _, _ in self.epilogue.values()}
        base |= {n.outputs[0] for n in self.nodes if n.op == "ReduceMean"}
        self.mat = set(base) | {g.output}
        self.conv_inputs: dict[int, list[str]] = {}
        for i, n in enumerate(self.nodes):
            if n.op != "Conv":
                continue
            x = n.inputs[0]
            if x in g.initializers:
                raise UnsupportedModel(f"Conv: constant input {x!r}")
            cat = self.producer.get(x)
            if x in base:
                parts = [x]
            elif (cat is not None and cat.op == "Concat" and x != g.output and all(p in base for p in cat.inputs)
                  and len(set(cat.inputs)) == len(cat.inputs) and len(cat.inputs) + 3 <= MAX_STORAGE_BINDINGS):
                parts = list(cat.inputs)
            else:
                parts = [x]
                self.mat.add(x)
            self.conv_inputs[i] = parts

        # The graph input and output and the ReduceMean outputs stay f32; in fp16, the rest is f16.
        keep = {g.input, g.output} | {n.outputs[0] for n in self.nodes if n.op == "ReduceMean"}
        self.dtypes: dict[str, DType] = {t: "f16" if half and t not in keep else "f32" for t in self.mat}

        self.steps: list[_Step] = []
        for i, n in enumerate(self.nodes):
            if n.op == "Conv":
                self.steps.append(self._conv(i, n))
            elif n.op == "ReduceMean":
                self.steps.append(self._mean(n))
            elif i not in self.absorbed and n.outputs[0] in self.mat:
                self.steps.append(self._gather(n.outputs[0]))

    def _shape(self, t: str) -> tuple[int, ...]:
        return self.g.shapes[t]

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

    def _mean(self, n: Node) -> _Step:
        x = n.inputs[0]
        shape = self._shape(x)
        if len(shape) != 4:
            raise UnsupportedModel(f"ReduceMean: input rank {len(shape)}")
        expr, leaves = self._exprs(x, compute=False)
        code, groups = mean_kernel(expr, shape[1], shape[2] * shape[3])
        return _Step(f"mean_{_clean(n.outputs[0])}", code, groups, n.outputs[0], leaves, [], MEAN_THREADS,
                     MEAN_WORKGROUP_BYTES)

    def _conv(self, i: int, n: Node) -> _Step:
        final, relu, d2s = self.epilogue[i]
        parts = self.conv_inputs[i]
        w = self.g.initializers[n.inputs[1]].astype(np.float32)
        b = self.g.initializers[n.inputs[2]].astype(np.float32) if len(n.inputs) > 2 and n.inputs[2] else None
        cout, cin, k, _ = w.shape
        x_shape, y_shape = self._shape(n.inputs[0]), self._shape(n.outputs[0])
        if len(x_shape) != 4 or x_shape[1] != cin:
            raise UnsupportedModel(f"Conv: input shape {x_shape} for weight {w.shape}")
        ho, wo = y_shape[2:]
        if d2s is not None:
            r = d2s[0]
            if self._shape(final) != (1, cout // (r * r), ho * r, wo * r) or cout % (r * r):
                raise UnsupportedModel(f"DepthToSpace: shape {self._shape(final)} after Conv {y_shape}")
        px, cb = _conv_blocking(cout, wo)
        pads = n.attrs["pads"]
        wts: DType = "f16" if self.half else "f32"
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
