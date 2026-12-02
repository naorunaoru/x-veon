// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2024-present X-Veon contributors
/**
 * Fully GPU-resident neural demosaic pipeline (v8):
 *   0. Extract:    tile the normalised CFA → 7-channel sub-pixel forward-splatted NCHW batch
 *                  `[S_R, S_G, S_B, W_R, W_G, W_B, clip]` for WGSL inference
 *   1. Accumulate: weighted scatter of each tile into the padded output buffer
 *   2. Finalize:   divide accumulated values by weight sums (in-place)
 *
 * Everything stays on GPU — no CPU↔GPU transfers per batch. The padded blend buffer goes to the
 * post-process as is, with the visible image's offset, instead of through a cropped copy.
 */

import { CA_TABLE_DOMAIN, CA_TABLE_SIZE, type CaRemapTable } from '@/lib/lens/raw-ca-correct';

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

const WG = 16;
const BUF_ALIGN = 256; // WebGPU min offset alignment (storage + uniform)
const IN_CHANNELS = 7;

function roundUp(x: number, a: number): number {
  return Math.ceil(x / a) * a;
}

// ---------------------------------------------------------------------------
// WGSL Shaders
// ---------------------------------------------------------------------------

/**
 * Extract tiles from an unshifted normalised CFA image into 7-channel NCHW batch format:
 * `[S_R, S_G, S_B, W_R, W_G, W_B, clip]`.
 * When `params.has_ca != 0u`, Red and Blue photosites are forward-splatted onto Green-aligned
 * continuous sub-pixel positions via a lock-free 4×4 sensor gather (identical to `splat.py`).
 */
export const SHADER_EXTRACT = /* wgsl */ `
struct ExtractParams {
  ps: u32,
  cfa_w: u32,
  cfa_h: u32,
  count: u32,
  tile_stride: u32,   // floats between consecutive tiles (aligned)
  start: u32,         // index of the batch's first tile in tile_pos
  period: u32,
  has_ca: u32,
  pad_left: u32,
  pad_top: u32,
  table_len: u32,
  _pad0: u32,
  centre_x: f32,
  centre_y: f32,
  inv_half_diag: f32,
  table_domain: f32,
  clip_r: f32,
  clip_g: f32,
  clip_b: f32,
  _pad1: f32,
}

@group(0) @binding(0) var<storage, read> cfa: array<f32>;
@group(0) @binding(1) var<storage, read> pattern: array<u32>;    // period², canonical
@group(0) @binding(2) var<storage, read> tile_pos: array<u32>;   // all tiles × 2 (x, y)
@group(0) @binding(3) var<storage, read> ca_table: array<vec2f>; // [mR, mB] radial table
@group(0) @binding(4) var<storage, read_write> out: array<f32>;
@group(0) @binding(5) var<uniform> params: ExtractParams;

fn pos_mod(a: i32, p: u32) -> u32 {
  let pi = i32(p);
  return u32(((a % pi) + pi) % pi);
}

fn same_phase_coord(k: i32, size: u32, p: u32) -> u32 {
  let sz = i32(size);
  if (sz <= 0) { return 0u; }
  if (k >= 0 && k < sz) { return u32(k); }
  let pi = i32(p);
  if (sz < pi) { return u32(clamp(k, 0, sz - 1)); }
  if (k < 0) { return pos_mod(k, p); }
  let last = sz - 1;
  let d = (pi - (((k - last) % pi + pi) % pi)) % pi;
  return u32(last - d);
}

fn color_signed(x: i32, y: i32) -> u32 {
  let p = params.period;
  return pattern[pos_mod(y, p) * p + pos_mod(x, p)];
}

fn clip_ratio(v: f32, cl: f32) -> f32 {
  return clamp(clamp(v / cl, 0.0, 1.0) * 2.0 - 1.0, 0.0, 1.0);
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

fn ca_delta(fx: f32, fy: f32, is_blue: bool) -> vec2f {
  let vx = (fx - f32(params.pad_left)) + 0.5 - params.centre_x;
  let vy = (fy - f32(params.pad_top)) + 0.5 - params.centre_y;
  let rho = length(vec2f(vx, vy)) * params.inv_half_diag;
  let m = lookup_ca(rho, is_blue);
  return (m - 1.0) * vec2f(vx, vy);
}

fn gather_channel(fx: f32, fy: f32, ch: u32, is_blue: bool, cl: f32) -> vec3f {
  let max_x = f32(max(params.cfa_w, 1u) - 1u);
  let max_y = f32(max(params.cfa_h, 1u) - 1u);
  let d0 = ca_delta(fx, fy, is_blue);
  let rx = clamp(round(fx + d0.x), 0.0, max_x);
  let ry = clamp(round(fy + d0.y), 0.0, max_y);
  let d_ref = ca_delta(rx, ry, is_blue);
  let kx_base = i32(floor(fx + d_ref.x)) - 1;
  let ky_base = i32(floor(fy + d_ref.y)) - 1;

  var s_acc: f32 = 0.0;
  var w_acc: f32 = 0.0;
  var c_acc: f32 = 0.0;

  for (var oy: i32 = 0; oy < 4; oy++) {
    let ky = ky_base + oy;
    let sy = same_phase_coord(ky, params.cfa_h, params.period);
    let dy_clamped = clamp(f32(ky), 0.0, max_y);
    let row = sy * params.cfa_w;
    for (var ox: i32 = 0; ox < 4; ox++) {
      let kx = kx_base + ox;
      if (color_signed(kx, ky) != ch) { continue; }
      let dx_clamped = clamp(f32(kx), 0.0, max_x);
      let dk = ca_delta(dx_clamped, dy_clamped, is_blue);
      let px_k = f32(kx) - dk.x;
      let py_k = f32(ky) - dk.y;
      let wx = max(0.0, 1.0 - abs(px_k - fx));
      let wy = max(0.0, 1.0 - abs(py_k - fy));
      let wt = wx * wy;
      if (wt <= 0.0) { continue; }

      let sx = same_phase_coord(kx, params.cfa_w, params.period);
      let val_k = cfa[row + sx];
      s_acc += wt * val_k;
      w_acc += wt;
      c_acc += wt * clip_ratio(val_k, cl);
    }
  }
  return vec3f(s_acc, w_acc, c_acc);
}

@compute @workgroup_size(${WG}, ${WG})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let px = gid.x;
  let py = gid.y;
  let tile_idx = gid.z;
  if (px >= params.ps || py >= params.ps || tile_idx >= params.count) { return; }

  let n = params.ps * params.ps;
  let ti = py * params.ps + px;

  // Tile origin in full padded CFA image
  let tx = tile_pos[(params.start + tile_idx) * 2u];
  let ty = tile_pos[(params.start + tile_idx) * 2u + 1u];
  let eff_x = same_phase_coord(i32(tx + px), params.cfa_w, params.period);
  let eff_y = same_phase_coord(i32(ty + py), params.cfa_h, params.period);

  let p = params.period;
  let col = pattern[(eff_y % p) * p + (eff_x % p)];
  let val = cfa[eff_y * params.cfa_w + eff_x];
  let base = tile_idx * params.tile_stride;

  if (params.has_ca == 0u) {
    let mr = select(0.0, 1.0, col == 0u);
    let mg = select(0.0, 1.0, col == 1u);
    let mb = select(0.0, 1.0, col == 2u);
    let cl = mr * params.clip_r + mg * params.clip_g + mb * params.clip_b;
    let ratio = clip_ratio(val, cl);

    out[base + ti]           = val * mr;
    out[base + n + ti]       = val * mg;
    out[base + 2u * n + ti]  = val * mb;
    out[base + 3u * n + ti]  = mr;
    out[base + 4u * n + ti]  = mg;
    out[base + 5u * n + ti]  = mb;
    out[base + 6u * n + ti]  = ratio;
    return;
  }

  let mg = select(0.0, 1.0, col == 1u);
  let sg = val * mg;
  let clip_g = clip_ratio(val, params.clip_g) * mg;

  let fx = f32(eff_x);
  let fy = f32(eff_y);
  let r_splat = gather_channel(fx, fy, 0u, false, params.clip_r);
  let b_splat = gather_channel(fx, fy, 2u, true, params.clip_b);
  let clip_out = max(clip_g, max(r_splat.z, b_splat.z));

  out[base + ti]           = r_splat.x;
  out[base + n + ti]       = sg;
  out[base + 2u * n + ti]  = b_splat.x;
  out[base + 3u * n + ti]  = r_splat.y;
  out[base + 4u * n + ti]  = mg;
  out[base + 5u * n + ti]  = b_splat.y;
  out[base + 6u * n + ti]  = clip_out;
}
`;

/**
 * Accumulate one tile into the padded output buffer.
 * Dispatched once per tile — each thread handles one pixel in the tile.
 * No atomics needed: dispatches are serialized within the command buffer.
 */
const SHADER_ACCUMULATE = /* wgsl */ `
struct TileParams {
  tx: u32,
  ty: u32,
  patch_size: u32,
  w_pad: u32,
}

@group(0) @binding(0) var<storage, read> tile: array<f32>;
@group(0) @binding(1) var<storage, read> w2d: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<storage, read_write> weights: array<f32>;
@group(0) @binding(4) var<uniform> params: TileParams;

@compute @workgroup_size(${WG}, ${WG})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let px = gid.x;
  let py = gid.y;
  if (px >= params.patch_size || py >= params.patch_size) { return; }

  let pp = params.patch_size * params.patch_size;
  let ti = py * params.patch_size + px;
  let w = w2d[ti];

  let oy = params.ty + py;
  let ox = params.tx + px;
  let oi = (oy * params.w_pad + ox) * 3u;
  let wi = oy * params.w_pad + ox;

  output[oi]      += tile[ti] * w;
  output[oi + 1u] += tile[pp + ti] * w;
  output[oi + 2u] += tile[2u * pp + ti] * w;
  weights[wi] += w;
}
`;

/**
 * Finalize: divide each pixel by accumulated weight.
 * Dispatched over the full padded image.
 */
const SHADER_FINALIZE_BLEND = /* wgsl */ `
struct Params {
  w_pad: u32,
  h_pad: u32,
}

@group(0) @binding(0) var<storage, read_write> output: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(${WG}, ${WG})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.w_pad || gid.y >= params.h_pad) { return; }
  let idx = gid.y * params.w_pad + gid.x;
  let w = weights[idx];
  if (w > 1e-8) {
    let inv = 1.0 / w;
    let i3 = idx * 3u;
    output[i3]      *= inv;
    output[i3 + 1u] *= inv;
    output[i3 + 2u] *= inv;
  }
}
`;

// ---------------------------------------------------------------------------
// Pipeline cache
// ---------------------------------------------------------------------------

interface Pipelines {
  extract: GPUComputePipeline;
  accumulate: GPUComputePipeline;
  finalizeBlend: GPUComputePipeline;
}

const pipelineCache = new WeakMap<GPUDevice, Pipelines>();

function makePipeline(device: GPUDevice, code: string): GPUComputePipeline {
  return device.createComputePipeline({
    layout: 'auto',
    compute: { module: device.createShaderModule({ code }), entryPoint: 'main' },
  });
}

function getPipelines(device: GPUDevice): Pipelines {
  let p = pipelineCache.get(device);
  if (p) return p;
  p = {
    extract: makePipeline(device, SHADER_EXTRACT),
    accumulate: makePipeline(device, SHADER_ACCUMULATE),
    finalizeBlend: makePipeline(device, SHADER_FINALIZE_BLEND),
  };
  pipelineCache.set(device, p);
  return p;
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function buf(device: GPUDevice, size: number, usage: GPUBufferUsageFlags): GPUBuffer {
  return device.createBuffer({ size: Math.max(size, 4), usage });
}

function asGpu(data: ArrayBufferView): GPUAllowSharedBufferSource {
  return data as unknown as GPUAllowSharedBufferSource;
}

/** The finalized blend: padded HWC float32, `stride` pixels per row, visible image at the offset. */
export interface BlendResult {
  buffer: GPUBuffer;
  stride: number;
  offsetX: number;
  offsetY: number;
}

// ---------------------------------------------------------------------------
// Public interface
// ---------------------------------------------------------------------------

export interface GpuNNPipeline {
  /**
   * Extract a batch of tiles from the CFA image on the GPU.
   * Returns a STORAGE GPUBuffer in [count, 7, ps, ps] NCHW layout, the model's input. It stays
   * the pipeline's and is reused by later batches of the same size: queue order puts the next
   * extract after the inference that read this one.
   */
  extractBatch(startIdx: number, count: number): GPUBuffer;
  /**
   * Accumulate inference output (CHW, 3×ps² per tile) into the blend buffer.
   * @param inferOut  GPUBuffer of the model's output (count × 3 × ps²)
   * @param startIdx  Index of first tile in this batch
   * @param count     Number of tiles in this batch
   */
  accumulateBatch(inferOut: GPUBuffer, startIdx: number, count: number): void;
  /**
   * Finalize blending and return the padded HWC float32 blend buffer (ownership transfers to
   * the caller) with the visible image's offset, ready for gpuPostprocess.
   */
  finalize(): Promise<BlendResult>;
  /** Release all GPU resources. */
  destroy(): void;
}

/**
 * 1-D tile blend weights: linear ramps over the overlap, 1 elsewhere. Every weight is positive
 * and opposing ramps sum to 1.
 */
export function blendWeights1d(patchSize: number, overlap: number): Float32Array {
  const w = new Float32Array(patchSize).fill(1);
  for (let i = 0; i < overlap; i++) {
    w[i] = (i + 1) / (overlap + 1);
    w[patchSize - 1 - i] = (i + 1) / (overlap + 1);
  }
  return w;
}

/** `cfaBuf` is the unshifted normalised float32 CFA (cfaW × cfaH); the pipeline takes ownership of it. */
export function createGpuNNPipeline(
  device: GPUDevice,
  cfaBuf: GPUBuffer, cfaW: number, cfaH: number,
  pattern: Uint32Array, period: number,
  clips: readonly [number, number, number],
  tiles: ReadonlyArray<{ x: number; y: number }>,
  hPad: number, wPad: number,
  patchSize: number, overlap: number,
  padTop: number, padLeft: number,
  maxBatch: number,
  caRemap: CaRemapTable | null = null,
): GpuNNPipeline {
  const pipes = getPipelines(device);

  const S = GPUBufferUsage.STORAGE;
  const D = GPUBufferUsage.COPY_DST;
  const C = GPUBufferUsage.COPY_SRC;
  const U = GPUBufferUsage.UNIFORM;

  const pp = patchSize * patchSize;
  const padPixels = hPad * wPad;

  // --- Precompute 2D weight grid ---
  const w2dCpu = new Float32Array(pp);
  const w1d = blendWeights1d(patchSize, overlap);
  for (let py = 0; py < patchSize; py++) {
    const wy = w1d[py];
    const row = py * patchSize;
    for (let px = 0; px < patchSize; px++) {
      w2dCpu[row + px] = wy * w1d[px];
    }
  }

  // --- Buffer strides (aligned for WebGPU offset requirements) ---
  // Model output: 3 channels per tile (CHW)
  const outTileBytes = pp * 3 * 4;
  const outTileStride = roundUp(outTileBytes, BUF_ALIGN);
  const extractTileFloats = IN_CHANNELS * pp;
  const extractTileBytes = extractTileFloats * 4;
  const extractTileStride = roundUp(extractTileBytes, BUF_ALIGN);
  const extractTileStrideFloats = extractTileStride / 4;
  const paramStride = roundUp(16, BUF_ALIGN);

  // --- Allocation tracking ---
  const owned = new Set<GPUBuffer>([cfaBuf]);

  function alloc(size: number, usage: GPUBufferUsageFlags): GPUBuffer {
    const b = buf(device, size, usage);
    owned.add(b);
    return b;
  }

  function release(b: GPUBuffer): void {
    if (!owned.delete(b)) return;
    try { b.destroy(); } catch { /* already destroyed */ }
  }

  const {
    patternBuf, tilePosBuf, caTableBuf, extractParamBuf,
    blendOutBuf, weightsBuf, w2dBuf, batchParamBuf,
  } = (() => {
    try {
      // Canonical period × period pattern
      const patternBuf = alloc(pattern.byteLength, S | D);
      device.queue.writeBuffer(patternBuf, 0, asGpu(pattern));

      // Tile positions: flat array of [x0, y0, x1, y1, ...]
      const tilePosCpu = new Uint32Array(tiles.length * 2);
      for (let i = 0; i < tiles.length; i++) {
        tilePosCpu[i * 2] = tiles[i].x;
        tilePosCpu[i * 2 + 1] = tiles[i].y;
      }
      const tilePosBuf = alloc(tilePosCpu.byteLength, S | D);
      device.queue.writeBuffer(tilePosBuf, 0, asGpu(tilePosCpu));

      // Radial lateral-CA table (or 2-entry identity table when CA is inactive)
      const caTableCpu = caRemap ? caRemap.table : new Float32Array([1, 1, 1, 1]);
      const caTableBuf = alloc(caTableCpu.byteLength, S | D);
      device.queue.writeBuffer(caTableBuf, 0, asGpu(caTableCpu));

      // Extract params (80 bytes: words 0..5 rewritten per batch, words 6..19 static per image)
      const extractParamBuf = alloc(80, U | D);
      const staticParams = new ArrayBuffer(56);
      new Uint32Array(staticParams, 0, 6).set([
        period,
        caRemap ? 1 : 0,
        padLeft,
        padTop,
        caRemap ? CA_TABLE_SIZE : 2,
        0,
      ]);
      new Float32Array(staticParams, 24, 8).set([
        caRemap ? caRemap.centre[0] : 0,
        caRemap ? caRemap.centre[1] : 0,
        caRemap ? 1 / caRemap.halfDiagPx : 0,
        CA_TABLE_DOMAIN,
        clips[0],
        clips[1],
        clips[2],
        0,
      ]);
      device.queue.writeBuffer(extractParamBuf, 24, staticParams);

      // --- Blend buffers ---
      const blendOutBuf = alloc(padPixels * 3 * 4, S);
      const weightsBuf = alloc(padPixels * 4, S);
      const w2dBuf = alloc(pp * 4, S | D);
      device.queue.writeBuffer(w2dBuf, 0, asGpu(w2dCpu));

      const batchParamBuf = alloc(maxBatch * paramStride, U | D);

      return {
        patternBuf, tilePosBuf, caTableBuf, extractParamBuf,
        blendOutBuf, weightsBuf, w2dBuf, batchParamBuf,
      };
    } catch (e) {
      for (const b of owned) {
        try { b.destroy(); } catch { /* already destroyed */ }
      }
      owned.clear();
      throw e;
    }
  })();

  const accWg = Math.ceil(patchSize / WG);
  const extractOuts = new Map<number, GPUBuffer>();

  return {
    extractBatch(startIdx: number, count: number): GPUBuffer {
      let extractOut = extractOuts.get(count);
      if (!extractOut) {
        extractOut = alloc(count * extractTileStride, S | C);
        extractOuts.set(count, extractOut);
      }

      device.queue.writeBuffer(extractParamBuf, 0, asGpu(new Uint32Array([
        patchSize, cfaW, cfaH, count, extractTileStrideFloats, startIdx,
      ])));

      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(pipes.extract);
      pass.setBindGroup(0, device.createBindGroup({
        layout: pipes.extract.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: cfaBuf } },
          { binding: 1, resource: { buffer: patternBuf } },
          { binding: 2, resource: { buffer: tilePosBuf } },
          { binding: 3, resource: { buffer: caTableBuf } },
          { binding: 4, resource: { buffer: extractOut } },
          { binding: 5, resource: { buffer: extractParamBuf } },
        ],
      }));
      pass.dispatchWorkgroups(accWg, accWg, count);
      pass.end();
      device.queue.submit([enc.finish()]);

      return extractOut;
    },

    accumulateBatch(inferOut: GPUBuffer, startIdx: number, count: number): void {
      const paramData = new ArrayBuffer(count * paramStride);
      for (let i = 0; i < count; i++) {
        new Uint32Array(paramData, i * paramStride, 4).set([
          tiles[startIdx + i].x, tiles[startIdx + i].y, patchSize, wPad,
        ]);
      }
      device.queue.writeBuffer(batchParamBuf, 0, paramData, 0, count * paramStride);

      // The model output is [count, 3, ps, ps] — contiguous CHW, outTileBytes per tile.
      // Bind each tile's slice via offset into inferOut.
      const enc = device.createCommandEncoder();
      for (let i = 0; i < count; i++) {
        const pass = enc.beginComputePass();
        pass.setPipeline(pipes.accumulate);
        pass.setBindGroup(0, device.createBindGroup({
          layout: pipes.accumulate.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: inferOut, offset: i * outTileStride, size: outTileBytes } },
            { binding: 1, resource: { buffer: w2dBuf } },
            { binding: 2, resource: { buffer: blendOutBuf } },
            { binding: 3, resource: { buffer: weightsBuf } },
            { binding: 4, resource: { buffer: batchParamBuf, offset: i * paramStride, size: 16 } },
          ],
        }));
        pass.dispatchWorkgroups(accWg, accWg);
        pass.end();
      }
      device.queue.submit([enc.finish()]);
    },

    async finalize(): Promise<BlendResult> {
      const finParamBuf = alloc(8, U | D);
      device.queue.writeBuffer(finParamBuf, 0, asGpu(new Uint32Array([wPad, hPad])));

      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(pipes.finalizeBlend);
      pass.setBindGroup(0, device.createBindGroup({
        layout: pipes.finalizeBlend.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: blendOutBuf } },
          { binding: 1, resource: { buffer: weightsBuf } },
          { binding: 2, resource: { buffer: finParamBuf } },
        ],
      }));
      pass.dispatchWorkgroups(Math.ceil(wPad / WG), Math.ceil(hPad / WG));
      pass.end();
      device.queue.submit([enc.finish()]);

      for (const b of [...owned]) {
        if (b !== blendOutBuf) release(b);
      }
      owned.delete(blendOutBuf);

      return { buffer: blendOutBuf, stride: wPad, offsetX: padLeft, offsetY: padTop };
    },

    destroy(): void {
      for (const b of owned) {
        try { b.destroy(); } catch { /* already destroyed */ }
      }
      owned.clear();
    },
  };
}
