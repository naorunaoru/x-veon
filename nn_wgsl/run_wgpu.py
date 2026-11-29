# SPDX-License-Identifier: MIT
"""Run a WGSL program (see program.py) with wgpu-py. Only this module imports wgpu."""
import hashlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import wgpu

from .program import FORMAT, FORMAT_VERSION, RUN_BINDING, program_bytes

_STORAGE = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC | wgpu.BufferUsage.COPY_DST
_devices: dict[tuple[str, ...], Any] = {}


@dataclass
class _Cached:
    pipelines: dict[str, Any]
    run_buffer: Any
    weights: Any
    capacity: int = 0
    buffers: dict[str, Any] = field(default_factory=dict)
    groups: list[Any] = field(default_factory=list)


_cache: dict[tuple[tuple[str, ...], str], _Cached] = {}


def _device(requires: tuple[str, ...]) -> Any:
    if requires not in _devices:
        adapter = wgpu.gpu.request_adapter_sync()
        if adapter is None:
            raise RuntimeError("no WebGPU adapter available")
        missing = [f for f in requires if f not in adapter.features]
        if missing:
            raise RuntimeError(f"adapter lacks required features: {missing}")
        _devices[requires] = adapter.request_device_sync(required_features=list(requires))
    return _devices[requires]


def _max_dispatch(device: Any) -> int:
    limits = device.limits
    for key in ("max-compute-workgroups-per-dimension", "max_compute_workgroups_per_dimension"):
        if key in limits:
            return int(limits[key])
    raise RuntimeError("device limits lack max compute workgroups per dimension")


def _check_dispatch(program: dict[str, Any], n: int, limit: int) -> None:
    for step in program["steps"]:
        z = step["workgroups"][2] * n
        if z > limit:
            raise ValueError(
                f"step {step['kernel']!r}: z workgroups {step['workgroups'][2]} * {n} tiles = {z} "
                f"exceeds the device limit {limit}; run fewer tiles per call")


def _build(device: Any, program: dict[str, Any], weights: bytes) -> _Cached:
    if program.get("format") != FORMAT or program.get("format_version") != FORMAT_VERSION:
        raise ValueError("not an x-veon-wgsl-program of format_version 1")
    info = program["weights"]
    if len(weights) != info["bytes"] or hashlib.sha256(weights).hexdigest() != info["sha256"]:
        raise ValueError("weights do not match the program's weights bytes/sha256")
    pipelines = {}
    for kernel in program["kernels"]:
        module = device.create_shader_module(code=kernel["code"])
        pipelines[kernel["name"]] = device.create_compute_pipeline(
            layout="auto", compute={"module": module, "entry_point": "main"})
    uniform = wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST
    run_buffer = device.create_buffer(size=16, usage=uniform)
    # WebGPU buffers need size > 0.
    padded = weights.ljust(max(4, -(-len(weights) // 4) * 4), b"\0")
    return _Cached(pipelines, run_buffer, device.create_buffer_with_data(data=padded, usage=_STORAGE))


def _allocate(device: Any, program: dict[str, Any], cached: _Cached, n: int) -> None:
    for buf in cached.buffers.values():
        buf.destroy()
    io = program["io"]
    plane = io["tile"] * io["tile"] * 4
    sizes = {"input": io["in_channels"] * plane, "output": io["out_channels"] * plane}
    sizes.update({b["name"]: b["bytes_per_tile"] for b in program["buffers"]})
    cached.buffers = {name: device.create_buffer(size=max(4, per_tile * n), usage=_STORAGE)
                      for name, per_tile in sizes.items()}
    cached.groups = []
    for step in program["steps"]:
        entries = []
        for b in step["bindings"]:
            if b["buffer"] == "weights":
                resource = {"buffer": cached.weights, "offset": b["offset"], "size": b["size"]}
            else:
                resource = {"buffer": cached.buffers[b["buffer"]]}
            entries.append({"binding": b["binding"], "resource": resource})
        entries.append({"binding": RUN_BINDING, "resource": {"buffer": cached.run_buffer}})
        layout = cached.pipelines[step["kernel"]].get_bind_group_layout(0)
        cached.groups.append(device.create_bind_group(layout=layout, entries=entries))
    cached.capacity = n


def run_program(program: dict[str, Any], weights: bytes, x: np.ndarray) -> np.ndarray:
    """Run `program` on x (n, in_channels, tile, tile) f32; returns (n, out_channels, tile, tile) f32."""
    io = program["io"]
    tile = io["tile"]
    if x.ndim != 4 or x.shape[1:] != (io["in_channels"], tile, tile):
        raise ValueError(f"x must be (n, {io['in_channels']}, {tile}, {tile}), got {x.shape}")
    n = x.shape[0]
    if n < 1:
        raise ValueError("x has no tiles")
    requires = tuple(sorted(program["requires"]))
    device = _device(requires)
    _check_dispatch(program, n, _max_dispatch(device))

    key = (requires, hashlib.sha256(program_bytes(program)).hexdigest())
    if key not in _cache:
        _cache[key] = _build(device, program, weights)
    cached = _cache[key]
    if cached.capacity < n:
        _allocate(device, program, cached, n)

    queue = device.queue
    queue.write_buffer(cached.buffers["input"], 0, np.ascontiguousarray(x, np.float32))
    queue.write_buffer(cached.run_buffer, 0, np.array([n, 0, 0, 0], np.uint32))
    encoder = device.create_command_encoder()
    for step, group in zip(program["steps"], cached.groups):
        compute = encoder.begin_compute_pass()
        compute.set_pipeline(cached.pipelines[step["kernel"]])
        compute.set_bind_group(0, group)
        wx, wy, wz = step["workgroups"]
        compute.dispatch_workgroups(wx, wy, wz * n)
        compute.end()
    queue.submit([encoder.finish()])
    out_bytes = n * io["out_channels"] * tile * tile * 4
    data = queue.read_buffer(cached.buffers["output"], 0, out_bytes)
    out: np.ndarray = np.frombuffer(data, np.float32).reshape(n, io["out_channels"], tile, tile).copy()
    return out
