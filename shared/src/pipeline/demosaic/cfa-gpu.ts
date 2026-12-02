/**
 * Upload the u16 CFA (half the bytes of float32), normalise it on the GPU through the
 * per-colour table, and—when `input.caRemap` is provided—align R and B photosites onto Green
 * via Green-guided lateral-CA correction in the same command buffer before demosaicing.
 */
import { CA_RATIO_TAU_G, CA_TABLE_DOMAIN, CA_TABLE_SIZE } from '@/lib/lens/raw-ca-correct';
import { NORM_LUT_SIZE } from '../preprocess/preprocessor';
import type { DemosaicInput } from './strategy';

const WG = 16;
const G_HALO = 3;
const G_TILE = WG + 2 * G_HALO; // 22 × 22 shared-memory Green tile

export const SHADER_NORMALIZE = /* wgsl */ `
struct Params {
  width: u32,
  height: u32,
  period: u32,
  _pad: u32,
}

@group(0) @binding(0) var<storage, read> raw: array<u32>;       // two u16 per word, little-endian
@group(0) @binding(1) var<storage, read> lut: array<f32>;       // 3 × ${NORM_LUT_SIZE}
@group(0) @binding(2) var<storage, read> pattern: array<u32>;   // period², canonical
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;

@compute @workgroup_size(${WG}, ${WG})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.width || gid.y >= params.height) { return; }
  let i = gid.y * params.width + gid.x;
  let v = (raw[i >> 1u] >> ((i & 1u) * 16u)) & 0xffffu;
  let p = params.period;
  let c = pattern[(gid.y % p) * p + gid.x % p];
  out[i] = lut[c * ${NORM_LUT_SIZE}u + v];
}
`;

/**
 * Green-guided pre-demosaic lateral-CA alignment (shader twin of `correctRawCfaCpu` in
 * `lib/lens/raw-ca-correct.ts`). Leaves Green photosites bit-identical and shifts R/B
 * colour ratios onto local Green using a radius-2 separable tent kernel.
 */
export const SHADER_CA_CORRECT = /* wgsl */ `
struct CaParams {
  width: u32,
  height: u32,
  period: u32,
  pad_left: u32,
  pad_top: u32,
  table_len: u32,
  centre_x: f32,
  centre_y: f32,
  inv_half_diag: f32,
  table_domain: f32,
  raw_scale_r: f32,
  raw_scale_b: f32,
}

@group(0) @binding(0) var<storage, read> raw: array<f32>;
@group(0) @binding(1) var<storage, read> pattern: array<u32>;
@group(0) @binding(2) var<storage, read> ca_table: array<vec2f>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> params: CaParams;

var<workgroup> tile_g: array<f32, ${G_TILE * G_TILE}>;

fn color_at(x: u32, y: u32) -> u32 {
  let p = params.period;
  return pattern[(y % p) * p + (x % p)];
}

fn green_at(x: i32, y: i32) -> f32 {
  let w = i32(params.width);
  let h = i32(params.height);
  let cx = clamp(x, 0, w - 1);
  let cy = clamp(y, 0, h - 1);
  let ux = u32(cx);
  let uy = u32(cy);
  let raw_here = raw[uy * params.width + ux];
  if (color_at(ux, uy) == 1u) { return raw_here; }

  if (cx < 2 || cy < 2 || cx >= w - 2 || cy >= h - 2) {
    var s: f32 = 0.0;
    var cnt: f32 = 0.0;
    for (var dy: i32 = -1; dy <= 1; dy++) {
      let ny = u32(clamp(cy + dy, 0, h - 1));
      for (var dx: i32 = -1; dx <= 1; dx++) {
        let nx = u32(clamp(cx + dx, 0, w - 1));
        if (color_at(nx, ny) == 1u) {
          s += raw[ny * params.width + nx];
          cnt += 1.0;
        }
      }
    }
    return select(raw_here, s / cnt, cnt > 0.0);
  }

  let dirs = array<vec2i, 4>(vec2i(1, 0), vec2i(0, 1), vec2i(1, 1), vec2i(1, -1));
  var w_sum: f32 = 0.0;
  var g_sum: f32 = 0.0;
  for (var d: u32 = 0u; d < 4u; d++) {
    let dir = dirs[d];
    var l: i32 = 1;
    loop {
      if (l > 2 || color_at(u32(cx - l * dir.x), u32(cy - l * dir.y)) == 1u) { break; }
      l += 1;
    }
    if (l > 2) { continue; }
    var r: i32 = 1;
    loop {
      if (r > 2 || color_at(u32(cx + r * dir.x), u32(cy + r * dir.y)) == 1u) { break; }
      r += 1;
    }
    if (r > 2) { continue; }

    let gl = raw[u32(cy - l * dir.y) * params.width + u32(cx - l * dir.x)];
    let gr = raw[u32(cy + r * dir.y) * params.width + u32(cx + r * dir.x)];
    let span = f32(l + r);
    let interp = (f32(r) * gl + f32(l) * gr) / span;
    let slope = abs(gr - gl) / span + 1e-4;
    let wt = 1.0 / (span * slope * slope);
    w_sum += wt;
    g_sum += wt * interp;
  }
  return select(raw_here, g_sum / w_sum, w_sum > 0.0);
}

fn lookup_ca(rho: f32, is_blue: bool) -> f32 {
  let last = f32(params.table_len - 1u);
  let x = clamp((rho / params.table_domain) * last, 0.0, last);
  let i = min(u32(floor(x)), params.table_len - 2u);
  let a = ca_table[i];
  let b = ca_table[i + 1u];
  let v = a + (b - a) * (x - f32(i));
  return select(v.x, v.y, is_blue);
}

fn sample_tile_g(gx: f32, gy: f32, origin_x: i32, origin_y: i32) -> f32 {
  let cx = clamp(gx, 0.0, f32(params.width) - 1.0001);
  let cy = clamp(gy, 0.0, f32(params.height) - 1.0001);
  let tx = clamp(cx - f32(origin_x), 0.0, f32(${G_TILE - 1}) - 0.0001);
  let ty = clamp(cy - f32(origin_y), 0.0, f32(${G_TILE - 1}) - 0.0001);
  let x0 = u32(floor(tx));
  let y0 = u32(floor(ty));
  let fx = tx - f32(x0);
  let fy = ty - f32(y0);
  let i0 = y0 * ${G_TILE}u + x0;
  let a = tile_g[i0];
  let b = tile_g[i0 + 1u];
  let c = tile_g[i0 + ${G_TILE}u];
  let d = tile_g[i0 + ${G_TILE}u + 1u];
  return (a + (b - a) * fx) * (1.0 - fy) + (c + (d - c) * fx) * fy;
}

@compute @workgroup_size(${WG}, ${WG})
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
) {
  let origin_x = i32(wid.x * ${WG}u) - ${G_HALO};
  let origin_y = i32(wid.y * ${WG}u) - ${G_HALO};
  let tid = lid.y * ${WG}u + lid.x;

  // Cooperatively populate the 22 × 22 shared-memory Green tile (484 elements over 256 threads)
  for (var idx = tid; idx < ${G_TILE * G_TILE}u; idx += ${WG * WG}u) {
    let ty = i32(idx / ${G_TILE}u);
    let tx = i32(idx % ${G_TILE}u);
    tile_g[idx] = green_at(origin_x + tx, origin_y + ty);
  }
  workgroupBarrier();

  if (gid.x >= params.width || gid.y >= params.height) { return; }

  let x = gid.x;
  let y = gid.y;
  let flat_idx = y * params.width + x;
  let col = color_at(x, y);
  if (col == 1u) {
    out[flat_idx] = raw[flat_idx];
    return;
  }

  let is_blue = col == 2u;
  let vx = f32(i32(x) - i32(params.pad_left)) + 0.5 - params.centre_x;
  let vy = f32(i32(y) - i32(params.pad_top)) + 0.5 - params.centre_y;
  let rho = length(vec2f(vx, vy)) * params.inv_half_diag;
  let m = lookup_ca(rho, is_blue);
  let delta_x = (m - 1.0) * vx;
  let delta_y = (m - 1.0) * vy;

  let fx = f32(x);
  let fy = f32(y);
  let sx = clamp(fx + delta_x, 0.0, f32(params.width - 1u));
  let sy = clamp(fy + delta_y, 0.0, f32(params.height - 1u));
  let eff_dx = sx - fx;
  let eff_dy = sy - fy;

  let tau_g: f32 = ${CA_RATIO_TAU_G};
  let tau_c: f32 = tau_g * select(params.raw_scale_r, params.raw_scale_b, is_blue);
  let gp = tile_g[(lid.y + ${G_HALO}u) * ${G_TILE}u + (lid.x + ${G_HALO}u)];

  let ix0 = i32(floor(sx)) - 1;
  let iy0 = i32(floor(sy)) - 1;
  let w_i32 = i32(params.width);
  let h_i32 = i32(params.height);

  var w_sum: f32 = 0.0;
  var ratio_sum: f32 = 0.0;
  var direct_sum: f32 = 0.0;
  var max_val: f32 = gp;

  for (var ky: i32 = 0; ky < 4; ky++) {
    let iy = iy0 + ky;
    if (iy < 0 || iy >= h_i32) { continue; }
    let wy = max(0.0, 1.0 - abs(sy - f32(iy)) * 0.5);
    if (wy <= 0.0) { continue; }
    let uiy = u32(iy);
    let k_row = uiy * params.width;

    for (var kx: i32 = 0; kx < 4; kx++) {
      let ix = ix0 + kx;
      if (ix < 0 || ix >= w_i32) { continue; }
      let uix = u32(ix);
      if (color_at(uix, uiy) != col) { continue; }
      let wx = max(0.0, 1.0 - abs(sx - f32(ix)) * 0.5);
      let wt = wx * wy;
      if (wt <= 0.0) { continue; }

      let c_val = raw[k_row + uix];
      let gk = sample_tile_g(f32(ix) - eff_dx, f32(iy) - eff_dy, origin_x, origin_y);
      let ratio = (c_val + tau_c) / (max(gk, 0.0) + tau_g);

      w_sum += wt;
      ratio_sum += wt * ratio;
      direct_sum += wt * c_val;
      max_val = max(max_val, max(c_val, gk));
    }
  }

  if (w_sum <= 0.0) {
    out[flat_idx] = raw[flat_idx];
    return;
  }

  let inv_w = 1.0 / w_sum;
  let guided = (max(gp, 0.0) + tau_g) * (ratio_sum * inv_w) - tau_c;
  let direct = direct_sum * inv_w;
  let hi = clamp((max_val - 0.80) / 0.15, 0.0, 1.0);
  var corrected = guided + (direct - guided) * hi;
  if (max_val < 0.94 && corrected > 0.94) { corrected = 0.94; }
  out[flat_idx] = corrected;
}
`;

interface CachedPipelines {
  normalize: GPUComputePipeline;
  caCorrect?: GPUComputePipeline;
}

const pipelineCache = new WeakMap<GPUDevice, CachedPipelines>();

function normalizePipelineFor(device: GPUDevice): GPUComputePipeline {
  let cached = pipelineCache.get(device);
  if (!cached) {
    cached = {
      normalize: device.createComputePipeline({
        layout: 'auto',
        compute: { module: device.createShaderModule({ code: SHADER_NORMALIZE }), entryPoint: 'main' },
      }),
    };
    pipelineCache.set(device, cached);
  }
  return cached.normalize;
}

function caPipelineFor(device: GPUDevice): GPUComputePipeline {
  let cached = pipelineCache.get(device);
  if (!cached) {
    normalizePipelineFor(device);
    cached = pipelineCache.get(device)!;
  }
  if (!cached.caCorrect) {
    cached.caCorrect = device.createComputePipeline({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code: SHADER_CA_CORRECT }), entryPoint: 'main' },
    });
  }
  return cached.caCorrect;
}

/** Write a typed array whose byte length may not be a multiple of 4 (WebGPU requires it). */
function writePadded(device: GPUDevice, buffer: GPUBuffer, data: Uint16Array): void {
  const even = data.length & ~1;
  if (even > 0) device.queue.writeBuffer(buffer, 0, data.buffer, data.byteOffset, even * 2);
  if (even < data.length) {
    device.queue.writeBuffer(buffer, even * 2, new Uint16Array([data[even], 0]));
  }
}

/**
 * The normalised float32 CFA (padded size) on `device`, with optional pre-demosaic lateral-CA
 * alignment applied in the same submission. The caller owns the returned buffer; `extraUsage`
 * adds usages beyond STORAGE.
 */
export function uploadNormalizedCfa(
  device: GPUDevice,
  input: DemosaicInput,
  extraUsage: GPUBufferUsageFlags = 0,
  opts?: { applyCa?: boolean },
): GPUBuffer {
  const { width, height } = input;
  const caRemap = opts?.applyCa === false ? null : input.caRemap;
  const n = width * height;
  const S = GPUBufferUsage.STORAGE;
  const D = GPUBufferUsage.COPY_DST;
  const temporaries: GPUBuffer[] = [];
  const temp = (size: number, usage: GPUBufferUsageFlags) => {
    const b = device.createBuffer({ size: Math.max(4, Math.ceil(size / 4) * 4), usage });
    temporaries.push(b);
    return b;
  };
  const out = device.createBuffer({ size: Math.max(4, n * 4), usage: S | extraUsage });
  try {
    const rawBuf = temp(n * 2, S | D);
    writePadded(device, rawBuf, input.cfa);
    const lutBuf = temp(input.lut.byteLength, S | D);
    device.queue.writeBuffer(lutBuf, 0, input.lut.buffer, input.lut.byteOffset, input.lut.byteLength);
    const patternBuf = temp(input.pattern.byteLength, S | D);
    device.queue.writeBuffer(patternBuf, 0, input.pattern.buffer, input.pattern.byteOffset, input.pattern.byteLength);
    const paramBuf = temp(16, GPUBufferUsage.UNIFORM | D);
    device.queue.writeBuffer(paramBuf, 0, new Uint32Array([width, height, input.period, 0]));

    const normDest = caRemap ? temp(n * 4, S) : out;
    const normPipe = normalizePipelineFor(device);
    const wgX = Math.ceil(width / WG);
    const wgY = Math.ceil(height / WG);

    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(normPipe);
    pass.setBindGroup(0, device.createBindGroup({
      layout: normPipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: rawBuf } },
        { binding: 1, resource: { buffer: lutBuf } },
        { binding: 2, resource: { buffer: patternBuf } },
        { binding: 3, resource: { buffer: normDest } },
        { binding: 4, resource: { buffer: paramBuf } },
      ],
    }));
    pass.dispatchWorkgroups(wgX, wgY);
    pass.end();

    if (caRemap) {
      const caTableBuf = temp(caRemap.table.byteLength, S | D);
      device.queue.writeBuffer(caTableBuf, 0, caRemap.table.buffer, caRemap.table.byteOffset, caRemap.table.byteLength);

      const caParamData = new ArrayBuffer(48);
      new Uint32Array(caParamData, 0, 6).set([
        width, height, input.period, input.padLeft, input.padTop, CA_TABLE_SIZE,
      ]);
      new Float32Array(caParamData, 24, 6).set([
        caRemap.centre[0],
        caRemap.centre[1],
        1 / caRemap.halfDiagPx,
        CA_TABLE_DOMAIN,
        caRemap.rawScale[0],
        caRemap.rawScale[1],
      ]);
      const caParamBuf = temp(48, GPUBufferUsage.UNIFORM | D);
      device.queue.writeBuffer(caParamBuf, 0, caParamData);

      const caPipe = caPipelineFor(device);
      const caPass = enc.beginComputePass();
      caPass.setPipeline(caPipe);
      caPass.setBindGroup(0, device.createBindGroup({
        layout: caPipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: normDest } },
          { binding: 1, resource: { buffer: patternBuf } },
          { binding: 2, resource: { buffer: caTableBuf } },
          { binding: 3, resource: { buffer: out } },
          { binding: 4, resource: { buffer: caParamBuf } },
        ],
      }));
      caPass.dispatchWorkgroups(wgX, wgY);
      caPass.end();
    }

    device.queue.submit([enc.finish()]);
    return out;
  } catch (error) {
    out.destroy();
    throw error;
  } finally {
    // Destroying after submit is safe: submitted work keeps its resources alive.
    for (const b of temporaries) b.destroy();
  }
}
