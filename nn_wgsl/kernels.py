# SPDX-License-Identifier: MIT
"""WGSL text for the emitter's kernel kinds, and the weight layouts the conv kernels read.

- conv: a dense Conv with its bias, an optional Relu and an optional DepthToSpace on the store; its
  input may be several tensors read as one channel concatenation.
- dwconv: a depthwise Conv (group == cin == cout) with its bias and an optional Relu.
- gather: one output element per invocation from an expression (data movement, elementwise ops,
  local 3x3/5x5 MaxPool, and small channel reductions).
- mean / sum: per-tile spatial reductions into f32.

Every kernel binds its destination at 0, its inputs from 1, and the program's `Run` uniform at 15.
Tensors are NCHW, stored as f32 or f16 (`DType`); a tile's elements are contiguous, and a tensor's
tile stride is its own element count (its bytes are at most its buffer's bytes_per_tile).
Expressions always evaluate in f32: f16 tensors are widened on load and narrowed on store.
Kernels that use f16 need `enable f16;` in front, which the emitter adds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

DType = Literal["f32", "f16"]
RUN = "struct Run { count: u32 }\n@group(0) @binding(15) var<uniform> run: Run;"
MAX_GROUPS = 65535
CONV_THREADS = 64
GATHER_THREADS = 256
MEAN_THREADS = 256
MEAN_WORKGROUP_BYTES = MEAN_THREADS * 4
NUMPY = {"f32": "<f4", "f16": "<f2"}


def ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def unravel(var: str, shape: tuple[int, ...]) -> list[str]:
    """WGSL expressions for the multi-index of linear index `var` within `shape` (row-major)."""
    exprs: list[str] = []
    stride, outer = math.prod(shape), 1
    for d in shape:
        stride //= d
        if d == 1:
            exprs.append("0u")
        else:
            e = var if stride == 1 else f"({var} / {stride}u)"
            exprs.append(e if outer == 1 else f"({e} % {d}u)")
        outer *= d
    return exprs


def ravel(index: list[str], shape: tuple[int, ...]) -> str:
    """WGSL expression for the linear index of multi-index `index` within `shape`."""
    terms: list[str] = []
    stride = math.prod(shape)
    for e, d in zip(index, shape):
        stride //= d
        if e == "0u":
            continue
        terms.append(e if stride == 1 else f"{e} * {stride}u")
    return " + ".join(terms) if terms else "0u"


def _groups(n: int) -> tuple[int, int]:
    """Workgroup counts (x, y) covering n workgroups, each at most MAX_GROUPS."""
    gy = ceil_div(n, MAX_GROUPS)
    return ceil_div(n, gy), gy


@dataclass(frozen=True)
class Expr:
    """Functions `fn name(tile: u32, i: u32) -> f32` for element i of a tile of a tensor."""
    decls: tuple[str, ...]   # the storage bindings the functions read, from binding 1
    fns: tuple[str, ...]
    root: str


def gather_kernel(expr: Expr, elems: int, dst: DType = "f32") -> tuple[str, list[int]]:
    """dst[tile, i] = root(tile, i) for every element of a tile of `elems` elements."""
    gx, gy = _groups(ceil_div(elems, GATHER_THREADS))
    value = f"{expr.root}(tile, i)"
    code = "\n".join([
        RUN,
        f"@group(0) @binding(0) var<storage, read_write> dst: array<{dst}>;",
        *expr.decls, *expr.fns,
        f"@compute @workgroup_size({GATHER_THREADS})",
        "fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {",
        "  let tile = wid.z;",
        "  if (tile >= run.count) { return; }",
        f"  let i = (wid.y * {gx}u + wid.x) * {GATHER_THREADS}u + li;",
        f"  if (i >= {elems}u) {{ return; }}",
        f"  dst[tile * {elems}u + i] = {value if dst == 'f32' else f'{dst}({value})'};",
        "}", ""])
    return code, [gx, gy, 1]


def reduce_spatial_kernel(expr: Expr, channels: int, plane: int, divide: bool = True) -> tuple[str, list[int]]:
    """dst[tile, c] = sum (or mean when `divide`) of root(tile, c * plane + k) over k < plane."""
    n = MEAN_THREADS
    store = f"part[0] / {float(plane)!r}f" if divide else "part[0]"
    code = "\n".join([
        RUN,
        "@group(0) @binding(0) var<storage, read_write> dst: array<f32>;",
        *expr.decls, *expr.fns,
        f"var<workgroup> part: array<f32, {n}>;",
        f"@compute @workgroup_size({n})",
        "fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {",
        f"  let tile = wid.z / {channels}u;",
        "  if (tile >= run.count) { return; }",
        f"  let c = wid.z % {channels}u;",
        "  var s = 0.0;",
        f"  for (var k = li; k < {plane}u; k += {n}u) {{ s += {expr.root}(tile, c * {plane}u + k); }}",
        "  part[li] = s;",
        "  workgroupBarrier();",
        f"  for (var w = {n // 2}u; w > 0u; w = w >> 1u) {{",
        "    if (li < w) { part[li] = part[li] + part[li + w]; }",
        "    workgroupBarrier();",
        "  }",
        f"  if (li == 0u) {{ dst[tile * {channels}u + c] = {store}; }}",
        "}", ""])
    return code, [1, 1, channels]


def mean_kernel(expr: Expr, channels: int, plane: int) -> tuple[str, list[int]]:
    """dst[tile, c] = mean of root(tile, c * plane + k) over k < plane; one workgroup per (tile, c)."""
    return reduce_spatial_kernel(expr, channels, plane, divide=True)


@dataclass(frozen=True)
class DwConvSpec:
    channels: int
    k: int
    pads: tuple[int, int]
    hw: tuple[int, int]
    relu: bool
    src: DType = "f32"
    dst: DType = "f32"
    wts: DType = "f32"


def dwconv_weights(w: np.ndarray, b: np.ndarray | None, wts: DType = "f32") -> tuple[np.ndarray, np.ndarray]:
    """Depthwise weights [C, k*k] padded to 4-element alignment in `wts`, and bias [C] padded to 4 in f32."""
    c, _, kh, kw = w.shape
    flat_w = w.reshape(-1)
    pad_w = ceil_div(flat_w.size, 4) * 4
    wp = np.zeros(pad_w, np.float32)
    wp[:flat_w.size] = flat_w
    pad_b = ceil_div(c, 4) * 4
    bp = np.zeros(pad_b, np.float32)
    if b is not None:
        bp[:c] = b
    return np.ascontiguousarray(wp, NUMPY[wts]), np.ascontiguousarray(bp, "<f4")


def dwconv_kernel(s: DwConvSpec) -> tuple[str, list[int]]:
    """Depthwise k×k stride-1 convolution: one invocation per (c, y, x) output element."""
    h, w = s.hw
    c, k, (ph, pw) = s.channels, s.k, s.pads
    elems = c * h * w
    plane = h * w
    gx, gy = _groups(ceil_div(elems, GATHER_THREADS))
    load_x = "src0[base + u32(iy) * {w}u + u32(ix)]".format(w=w)
    if s.src != "f32":
        load_x = f"f32({load_x})"
    load_w = f"wts[wb + ky * {k}u + kx]"
    if s.wts != "f32":
        load_w = f"f32({load_w})"
    out_expr = "max(acc, 0.0)" if s.relu else "acc"
    if s.dst != "f32":
        out_expr = f"{s.dst}({out_expr})"
    code = "\n".join([
        RUN,
        f"@group(0) @binding(0) var<storage, read_write> dst: array<{s.dst}>;",
        f"@group(0) @binding(1) var<storage, read> src0: array<{s.src}>;",
        f"@group(0) @binding(2) var<storage, read> wts: array<{s.wts}>;",
        "@group(0) @binding(3) var<storage, read> bias: array<f32>;",
        f"@compute @workgroup_size({GATHER_THREADS})",
        "fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {",
        "  let tile = wid.z;",
        "  if (tile >= run.count) { return; }",
        f"  let i = (wid.y * {gx}u + wid.x) * {GATHER_THREADS}u + li;",
        f"  if (i >= {elems}u) {{ return; }}",
        f"  let ch = i / {plane}u;",
        f"  let rem = i % {plane}u;",
        f"  let y = i32(rem / {w}u);",
        f"  let x = i32(rem % {w}u);",
        f"  let base = tile * {elems}u + ch * {plane}u;",
        f"  let wb = ch * {k * k}u;",
        "  var acc = bias[ch];",
        f"  for (var ky = 0u; ky < {k}u; ky++) {{",
        f"    let iy = y + i32(ky) - {ph};",
        f"    if (iy >= 0 && iy < {h}) {{",
        f"      for (var kx = 0u; kx < {k}u; kx++) {{",
        f"        let ix = x + i32(kx) - {pw};",
        f"        if (ix >= 0 && ix < {w}) {{",
        f"          acc = fma({load_w}, {load_x}, acc);",
        "        }",
        "      }",
        "    }",
        "  }",
        f"  dst[tile * {elems}u + i] = {out_expr};",
        "}", ""])
    return code, [gx, gy, 1]


@dataclass(frozen=True)
class ConvSpec:
    segments: tuple[int, ...]          # input channels of each bound input; together, Conv's input
    cout: int
    k: int
    stride: int
    pads: tuple[int, int]              # (rows, columns), each applied on both sides
    in_hw: tuple[int, int]
    out_hw: tuple[int, int]
    relu: bool
    d2s: tuple[int, str] | None        # DepthToSpace (blocksize, mode) applied on the store
    px: int                            # output pixels along x per invocation; divides out width
    cb: int                            # output channels per workgroup; a multiple of 4
    srcs: tuple[DType, ...] = ()       # storage type of each segment; f32 for all when empty
    dst: DType = "f32"                 # storage type of the output
    wts: DType = "f32"                 # storage type of the weights; the bias is always f32


def conv_weights(w: np.ndarray, b: np.ndarray | None, cb: int,
                 wts: DType = "f32") -> tuple[np.ndarray, np.ndarray]:
    """Weights as [cout block][cin][ky*k+kx][cb] in `wts`, and bias as [cout block][cb] in f32,
    zero-padded, little-endian."""
    cout, cin, kh, kw = w.shape
    n = ceil_div(cout, cb)
    wp = np.zeros((n * cb, cin, kh, kw), np.float32)
    wp[:cout] = w
    bp = np.zeros(n * cb, np.float32)
    if b is not None:
        bp[:cout] = b
    arranged = wp.reshape(n, cb, cin, kh * kw).transpose(0, 2, 3, 1)
    return np.ascontiguousarray(arranged, NUMPY[wts]), np.ascontiguousarray(bp, "<f4")


def conv_kernel(s: ConvSpec) -> tuple[str, list[int]]:
    """One invocation computes px output pixels of one row for cb output channels (cb/4 vec4
    accumulators each). A workgroup shares one block of output channels, so its weight reads are
    uniform. Row and column padding checks are emitted only where an edge can reach them.
    Accumulation is f32: f16 loads and weights are widened, and an f16 result narrowed on store."""
    h, w = s.in_hw
    ho, wo = s.out_hw
    k, st, (ph, pw), px = s.k, s.stride, s.pads, s.px
    cb4, cin = s.cb // 4, sum(s.segments)
    n_cob = ceil_div(s.cout, s.cb)
    xb = wo // px
    npb = ho * xb
    nv = (px - 1) * st + k
    nb = len(s.segments)
    srcs = s.srcs or ("f32",) * nb
    if px * xb != wo or s.cb % 4 or len(srcs) != nb:
        raise ValueError(f"bad conv blocking {s}")
    groups = ceil_div(npb, CONV_THREADS)
    L = [RUN, f"@group(0) @binding(0) var<storage, read_write> dst: array<{s.dst}>;"]
    L += [f"@group(0) @binding({i + 1}) var<storage, read> src{i}: array<{t}>;" for i, t in enumerate(srcs)]
    L += [f"@group(0) @binding({nb + 1}) var<storage, read> wts: array<vec4<{s.wts}>>;",
          f"@group(0) @binding({nb + 2}) var<storage, read> bias: array<vec4<f32>>;",
          f"@compute @workgroup_size({CONV_THREADS})",
          "fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {",
          f"  let tile = wid.z / {n_cob}u;",
          "  if (tile >= run.count) { return; }",
          f"  let cob = wid.z % {n_cob}u;",
          f"  let pb = wid.x * {CONV_THREADS}u + li;"]
    if groups * CONV_THREADS != npb:
        L.append(f"  if (pb >= {npb}u) {{ return; }}")
    L += [f"  let y = pb / {xb}u;", f"  let x0 = (pb % {xb}u) * {px}u;"]

    # Row offsets and validity per ky, column offsets and validity per loaded column.
    rows: list[str | None] = []   # validity condition per ky, None when always valid
    if ph:
        L.append(f"  let iy0 = i32(y * {st}u) - {ph};")
    for ky in range(k):
        lo, hi = ky < ph, (ho - 1) * st - ph + ky >= h
        if not ph:
            L.append(f"  let ry{ky} = (y * {st}u + {ky}u) * {w}u;")
        else:
            iy = f"iy0 + {ky}"
            L.append(f"  let ry{ky} = u32(clamp({iy}, 0, {h - 1})) * {w}u;")
        conds = ([f"iy0 + {ky} >= 0"] if lo else []) + ([f"iy0 + {ky} < {h}"] if hi else [])
        rows.append(" && ".join(conds) if conds else None)
    cols: list[str | None] = []
    if pw:
        L.append(f"  let ix0 = i32(x0 * {st}u) - {pw};")
    for j in range(nv):
        lo, hi = j < pw, (wo - px) * st - pw + j >= w
        if not pw:
            L.append(f"  let cx{j} = x0 * {st}u + {j}u;")
            cols.append(None)
            continue
        L.append(f"  let cx{j} = u32(clamp(ix0 + {j}, 0, {w - 1}));")
        conds = ([f"ix0 + {j} >= 0"] if lo else []) + ([f"ix0 + {j} < {w}"] if hi else [])
        if conds:
            L.append(f"  let ok{j} = {' && '.join(conds)};")
        cols.append(f"ok{j}" if conds else None)

    for j in range(cb4):
        L.append(f"  let b{j} = bias[cob * {cb4}u + {j}u];")
    for p in range(px):
        for j in range(cb4):
            L.append(f"  var a{p}_{j} = b{j};")

    off = 0
    for i, c in enumerate(s.segments):
        L += [f"  for (var ci = 0u; ci < {c}u; ci++) {{",
              f"    let cb = tile * {c * h * w}u + ci * {h * w}u;",
              f"    let wb = (cob * {cin}u + {off}u + ci) * {k * k * cb4}u;"]
        for ky in range(k):
            cond = rows[ky]
            L.append(f"    if ({cond}) {{" if cond else "    {")
            L.append(f"      let rb = cb + ry{ky};")
            for j in range(nv):
                load = f"src{i}[rb + cx{j}]"
                load = load if srcs[i] == "f32" else f"f32({load})"
                L.append(f"      let v{j} = select(0.0, {load}, {cols[j]});" if cols[j] else f"      let v{j} = {load};")
            for kx in range(k):
                for j in range(cb4):
                    wt = f"wts[wb + {(ky * k + kx) * cb4 + j}u]"
                    L.append(f"      let w{kx}_{j} = {wt if s.wts == 'f32' else f'vec4f({wt})'};")
                    for p in range(px):
                        L.append(f"      a{p}_{j} = fma(w{kx}_{j}, vec4f(v{p * st + kx}), a{p}_{j});")
            L.append("    }")
        L.append("  }")
        off += c

    # Store, through Relu and DepthToSpace when fused.
    r = s.d2s[0] if s.d2s else 1
    elems = s.cout * ho * wo
    plane = ho * r * wo * r
    for p in range(px):
        for j in range(cb4):
            a = f"a{p}_{j}"
            o = f"max({a}, vec4f(0.0))" if s.relu else a
            L.append(f"  let o{p}_{j} = {o if s.dst == 'f32' else f'vec4h({o})'};")
    for j in range(cb4):
        for q in range(4):
            local = j * 4 + q
            L.append(f"  {{ let co = cob * {s.cb}u + {local}u;")
            guard = s.cout % s.cb != 0
            if guard:
                L.append(f"    if (co < {s.cout}u) {{")
            if s.d2s is None:
                L.append(f"    let ob = tile * {elems}u + co * {ho * wo}u + y * {wo}u + x0;")
            else:
                c2 = s.cout // (r * r)
                if s.d2s[1] == "CRD":
                    L.append(f"    let c2 = co / {r * r}u; let dy = (co / {r}u) % {r}u; let dx = co % {r}u;")
                else:
                    L.append(f"    let dy = co / {r * c2}u; let dx = (co / {c2}u) % {r}u; let c2 = co % {c2}u;")
                L.append(f"    let ob = tile * {elems}u + c2 * {plane}u + (y * {r}u + dy) * {wo * r}u + x0 * {r}u + dx;")
            for p in range(px):
                L.append(f"    dst[ob + {p * r}u] = o{p}_{j}.{'xyzw'[q]};")
            if guard:
                L.append("    }")
            L.append("  }")
    L += ["}", ""]
    if groups > MAX_GROUPS:
        raise ValueError(f"conv needs {groups} workgroups along x")
    return "\n".join(L), [groups, 1, n_cob]
