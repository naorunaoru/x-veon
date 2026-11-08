# SPDX-License-Identifier: MIT
"""Load the exported demosaic ONNX into a small typed IR and refuse anything it cannot express.

Only `onnx` and `numpy` are used here; the export runs on machines without wgpu.
Shapes come from the model's own static input dimensions with the batch set to 1.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import helper, numpy_helper, shape_inference


class UnsupportedModel(ValueError):
    pass


@dataclass(frozen=True)
class Node:
    op: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    attrs: dict[str, Any]


@dataclass(frozen=True)
class Graph:
    nodes: tuple[Node, ...]
    initializers: dict[str, np.ndarray]   # float32 weights, int64 shape and axis tensors
    shapes: dict[str, tuple[int, ...]]    # every tensor, with the batch dimension as 1
    input: str
    output: str


SUPPORTED_OPS = {"Slice", "ReduceMean", "Clip", "Div", "Concat", "Reshape", "Transpose",
                 "Conv", "Relu", "DepthToSpace", "Mul", "Add"}


def _reject(op: str, attr: str, value: Any) -> UnsupportedModel:
    return UnsupportedModel(f"{op}: {attr}={value}")


def _attr_value(a: onnx.AttributeProto) -> Any:
    v = helper.get_attribute_value(a)
    if isinstance(v, bytes):
        return v.decode()
    if isinstance(v, (list, tuple)):
        return tuple(x.decode() if isinstance(x, bytes) else x for x in v)
    return v


def _const_ints(op: str, name: str, what: str, inits: dict[str, np.ndarray]) -> tuple[int, ...]:
    if name not in inits:
        raise _reject(op, what, f"non-constant {name!r}")
    return tuple(int(x) for x in inits[name].reshape(-1))


def _const_float(op: str, name: str, what: str, inits: dict[str, np.ndarray]) -> float:
    if name not in inits or inits[name].size != 1:
        raise _reject(op, what, f"non-constant {name!r}")
    return float(inits[name].reshape(-1)[0])


def _check_conv(attrs: dict[str, Any], inputs: tuple[str, ...], inits: dict[str, np.ndarray]) -> dict[str, Any]:
    if attrs.get("auto_pad", "NOTSET") != "NOTSET":
        raise _reject("Conv", "auto_pad", attrs["auto_pad"])
    if attrs.get("group", 1) != 1:
        raise _reject("Conv", "group", attrs["group"])
    if inputs[1] not in inits or inits[inputs[1]].ndim != 4:
        raise _reject("Conv", "weight", f"non-constant or not 4-D {inputs[1]!r}")
    if len(inputs) > 2 and inputs[2] and inputs[2] not in inits:
        raise _reject("Conv", "bias", f"non-constant {inputs[2]!r}")
    kh, kw = inits[inputs[1]].shape[2:]
    kernel = tuple(attrs.get("kernel_shape", (kh, kw)))
    if kernel != (kh, kw) or kh != kw or kh not in (1, 2, 3):
        raise _reject("Conv", "kernel_shape", kernel)
    dil = tuple(attrs.get("dilations", (1, 1)))
    if dil != (1, 1):
        raise _reject("Conv", "dilations", dil)
    strides = tuple(attrs.get("strides", (1, 1)))
    if len(strides) != 2 or strides[0] != strides[1] or strides[0] not in (1, 2):
        raise _reject("Conv", "strides", strides)
    pads = tuple(attrs.get("pads", (0, 0, 0, 0)))
    if (len(pads) != 4 or pads[0] != pads[2] or pads[1] != pads[3]
            or any(p < 0 or p > (kh - 1) // 2 for p in pads)):
        raise _reject("Conv", "pads", pads)
    return {"group": 1, "dilations": dil, "kernel_shape": kernel, "strides": strides, "pads": pads}


ALLOWED_ATTRS: dict[str, set[str]] = {
    "Conv": {"auto_pad", "group", "kernel_shape", "dilations", "strides", "pads"},
    "DepthToSpace": {"blocksize", "mode"},
    "ReduceMean": {"keepdims", "noop_with_empty_axes"},
    "Reshape": {"allowzero"},
    "Transpose": {"perm"},
    "Concat": {"axis"},
}


def _check_node(op: str, inputs: tuple[str, ...], attrs: dict[str, Any],
                inits: dict[str, np.ndarray], shapes: dict[str, tuple[int, ...]]) -> dict[str, Any]:
    for k, v in attrs.items():
        if k not in ALLOWED_ATTRS.get(op, set()):
            raise _reject(op, k, v)
    if op == "Conv":
        return _check_conv(attrs, inputs, inits)
    if op == "DepthToSpace":
        mode = attrs.get("mode", "DCR")
        if mode not in ("CRD", "DCR"):
            raise _reject(op, "mode", mode)
        if "blocksize" not in attrs:
            raise _reject(op, "blocksize", "absent")
        if attrs["blocksize"] not in (2, 3):
            raise _reject(op, "blocksize", attrs["blocksize"])
        return {"blocksize": int(attrs["blocksize"]), "mode": mode}
    if op == "ReduceMean":
        if attrs.get("keepdims", 1) != 1:
            raise _reject(op, "keepdims", attrs["keepdims"])
        if attrs.get("noop_with_empty_axes", 0) != 0:
            raise _reject(op, "noop_with_empty_axes", attrs["noop_with_empty_axes"])
        if len(inputs) < 2:
            raise _reject(op, "axes", "absent")
        axes = _const_ints(op, inputs[1], "axes", inits)
        if sorted(axes) != [2, 3]:
            raise _reject(op, "axes", axes)
        return {"axes": (2, 3), "keepdims": 1}
    if op == "Clip":
        out: dict[str, Any] = {"min": None, "max": None}
        for i, key in ((1, "min"), (2, "max")):
            if len(inputs) > i and inputs[i]:
                out[key] = _const_float(op, inputs[i], key, inits)
        return out
    if op == "Slice":
        if len(inputs) < 4:
            raise _reject(op, "axes", "absent")
        starts = _const_ints(op, inputs[1], "starts", inits)
        ends = _const_ints(op, inputs[2], "ends", inits)
        axes = _const_ints(op, inputs[3], "axes", inits)
        steps = _const_ints(op, inputs[4], "steps", inits) if len(inputs) > 4 and inputs[4] else (1,) * len(axes)
        if any(s != 1 for s in steps):
            raise _reject(op, "steps", steps)
        if not len(starts) == len(ends) == len(axes):
            raise _reject(op, "starts/ends/axes", (starts, ends, axes))
        dims = shapes[inputs[0]]
        n_axes: list[int] = []
        n_starts: list[int] = []
        n_ends: list[int] = []
        for s, e, a in zip(starts, ends, axes):
            if not -len(dims) <= a < len(dims):
                raise _reject(op, "axes", axes)
            a %= len(dims)
            dim = dims[a]
            s = min(max(s + dim if s < 0 else s, 0), dim)
            e = min(max(e + dim if e < 0 else e, 0), dim)
            if s >= e or a in n_axes:
                raise _reject(op, "starts/ends/axes", (starts, ends, axes))
            n_axes.append(a)
            n_starts.append(s)
            n_ends.append(e)
        return {"starts": tuple(n_starts), "ends": tuple(n_ends), "axes": tuple(n_axes)}
    if op == "Reshape":
        if attrs.get("allowzero", 0) != 0:
            raise _reject(op, "allowzero", attrs["allowzero"])
        return {"shape": _const_ints(op, inputs[1], "shape", inits)}
    if op == "Transpose":
        rank = len(shapes[inputs[0]])
        perm = tuple(attrs["perm"]) if "perm" in attrs else tuple(reversed(range(rank)))
        if sorted(perm) != list(range(rank)):
            raise _reject(op, "perm", perm)
        return {"perm": perm}
    if op == "Concat":
        if "axis" not in attrs:
            raise _reject(op, "axis", "absent")
        rank = len(shapes[inputs[0]])
        axis = int(attrs["axis"])
        if not -rank <= axis < rank or axis % rank != 1:
            raise _reject(op, "axis", axis)
        return {"axis": 1}
    return {}


def _pin_batch(model: onnx.ModelProto) -> None:
    """Set the input's batch dimension to 1; every other dimension must already be static."""
    for vi in model.graph.input:
        dims = vi.type.tensor_type.shape.dim
        if len(dims) != 4:
            raise UnsupportedModel(f"input {vi.name}: rank {len(dims)}")
        dims[0].ClearField("dim_param")
        dims[0].dim_value = 1
        for d in list(dims)[1:]:
            if d.WhichOneof("value") != "dim_value":
                raise UnsupportedModel(f"input {vi.name}: dynamic dimension")


def load_graph(path: str | Path) -> Graph:
    model = onnx.load(str(path))
    if len(model.graph.input) != 1 or len(model.graph.output) != 1:
        raise UnsupportedModel("graph must have exactly one input and one output")
    _pin_batch(model)
    # The output's batch dimension is symbolic too; drop it so inference fills it in as 1.
    for vo in model.graph.output:
        vo.type.tensor_type.ClearField("shape")
    try:
        g = shape_inference.infer_shapes(model, strict_mode=True).graph
    except shape_inference.InferenceError as e:
        raise UnsupportedModel(f"shape inference failed: {e}") from e

    inits = {t.name: numpy_helper.to_array(t) for t in g.initializer}
    shapes: dict[str, tuple[int, ...]] = {}
    for t in g.initializer:
        shapes[t.name] = tuple(int(x) for x in t.dims)
    for vi in list(g.input) + list(g.value_info) + list(g.output):
        if vi.name in shapes:
            continue
        dims = vi.type.tensor_type.shape.dim
        if not all(d.WhichOneof("value") == "dim_value" for d in dims):
            raise UnsupportedModel(f"tensor {vi.name}: shape not static")
        shapes[vi.name] = tuple(int(d.dim_value) for d in dims)

    nodes: list[Node] = []
    for n in g.node:
        if n.op_type not in SUPPORTED_OPS:
            raise UnsupportedModel(f"unsupported op {n.op_type}")
        if n.domain not in ("", "ai.onnx"):
            raise UnsupportedModel(f"{n.op_type}: domain={n.domain}")
        inputs = tuple(n.input)
        raw = {a.name: _attr_value(a) for a in n.attribute}
        attrs = _check_node(n.op_type, inputs, raw, inits, shapes)
        nodes.append(Node(n.op_type, inputs, tuple(n.output), attrs))
        for o in n.output:
            if o not in shapes:
                raise UnsupportedModel(f"{n.op_type}: no inferred shape for {o}")

    return Graph(tuple(nodes), inits, shapes, g.input[0].name, g.output[0].name)
