# SPDX-License-Identifier: MIT
"""The WGSL program format shared by the Python and TypeScript runners.

A program is a JSON-serialisable dict:

    { "format": "x-veon-wgsl-program", "format_version": 1, "generator_version": str,
      "model_key": str, "precision": "fp32" | "fp16", "requires": ["shader-f16"] or [],
      "limits": { "maxComputeWorkgroupStorageSize": int, "maxComputeInvocationsPerWorkgroup": int },
      "io": { "tile": int, "in_channels": int, "out_channels": int },
      "weights": { "file": str, "bytes": int, "sha256": str },
      "buffers": [ { "name": str, "bytes_per_tile": int } ],
      "kernels": [ { "name": str, "code": str } ],
      "steps": [ { "kernel": str,
                   "bindings": [ { "binding": int, "buffer": str, "offset": int, "size": int } ],
                   "workgroups": [x, y, z_per_tile] } ] }

Rules:
- Input and output are f32 NCHW, contiguous per tile: input is n * in_channels * tile^2
  floats, output n * out_channels * tile^2. Activation buffers are n * bytes_per_tile bytes.
- "input", "output" and "weights" are reserved buffer names. Activation, input and output
  bindings bind the whole buffer (all n tiles); kernels index tiles themselves. Weight
  bindings carry a byte offset (256-byte aligned) and size.
- Every kernel's entry point is "main". It declares
  `@group(0) @binding(15) var<uniform> run: Run;` with `struct Run { count: u32 }`, uses it
  (a binding the shader does not statically use is an error with auto layouts), finds its
  tile as `workgroup_id.z / z_per_tile` and returns when that is >= run.count.
- A step is dispatched as [x, y, z_per_tile * n] workgroups.
"""
import json
from typing import Any

FORMAT = "x-veon-wgsl-program"
FORMAT_VERSION = 1
RESERVED_BUFFERS = ("input", "output", "weights")
RUN_BINDING = 15


def program_bytes(program: dict[str, Any]) -> bytes:
    """Canonical JSON (sorted keys, no spaces); the input to the program SHA-256 and the file."""
    return json.dumps(program, sort_keys=True, separators=(",", ":")).encode("utf-8")
