import type { LensCurves } from './curves';

/** Radial table resolution and domain, matching `renderer/lens-table.ts`. */
export const CA_TABLE_SIZE = 1024;
export const CA_TABLE_DOMAIN = 1.25;

/** Pedestal (in Green raw units, 1.0 = clip) keeping colour ratios smooth into deep shadows. */
export const CA_RATIO_TAU_G = 0.015;

export interface CaRemapTable {
  /** Interleaved `[mR_0, mB_0, mR_1, mB_1, ...]` of length `CA_TABLE_SIZE * 2` over ρ ∈ [0, 1.25]. */
  table: Float32Array;
  /** Optical centre `[cx, cy]` in visible-image pixel coordinates. */
  centre: [number, number];
  /** Half-diagonal in pixels. */
  halfDiagPx: number;
  /** Raw sensor channel ratios `[kR, kB] = [1 / wbR, 1 / wbB]` (with wbG = 1) for neutral pedestals. */
  rawScale: [number, number];
}

const IDENTITY_EPS = 1e-6;

const finiteOrOne = (x: number) => (Number.isFinite(Math.fround(x)) ? x : 1);

/**
 * Sample relative lateral-CA curves (`caRed`, `caBlue`) into a radial table for pre-demosaic
 * raw-CFA alignment. Returns `null` when both curves are absent or everywhere trivial (`≈ 1`).
 */
export function buildCaRemapTable(
  curves: Pick<LensCurves, 'caRed' | 'caBlue'>,
  centre: readonly [number, number],
  halfDiagPx: number,
  wbCoeffs?: ArrayLike<number>,
): CaRemapTable | null {
  if (!curves.caRed && !curves.caBlue) return null;

  const table = new Float32Array(CA_TABLE_SIZE * 2);
  let nontrivial = false;
  for (let i = 0; i < CA_TABLE_SIZE; i++) {
    const rho = (CA_TABLE_DOMAIN * i) / (CA_TABLE_SIZE - 1);
    const mR = curves.caRed ? finiteOrOne(curves.caRed(rho)) : 1;
    const mB = curves.caBlue ? finiteOrOne(curves.caBlue(rho)) : 1;
    table[i * 2] = mR;
    table[i * 2 + 1] = mB;
    if (Math.abs(mR - 1) > IDENTITY_EPS || Math.abs(mB - 1) > IDENTITY_EPS) {
      nontrivial = true;
    }
  }
  if (!nontrivial) return null;

  const wbG = wbCoeffs && wbCoeffs[1] > 0 ? wbCoeffs[1] : 1;
  const wbR = wbCoeffs && wbCoeffs[0] > 0 ? wbCoeffs[0] / wbG : 2.0;
  const wbB = wbCoeffs && wbCoeffs[2] > 0 ? wbCoeffs[2] / wbG : 1.5;

  return {
    table,
    centre: [centre[0], centre[1]],
    halfDiagPx,
    rawScale: [
      Math.min(2.0, Math.max(0.2, 1 / wbR)),
      Math.min(2.0, Math.max(0.2, 1 / wbB)),
    ],
  };
}

/** Linearly interpolate `mR` (ch=0) or `mB` (ch=1) from `table` at radius `rho`, clamped to ends. */
export function lookupCaMultiplier(table: Float32Array, rho: number, ch: 0 | 1): number {
  const x = Math.min(Math.max((rho / CA_TABLE_DOMAIN) * (CA_TABLE_SIZE - 1), 0), CA_TABLE_SIZE - 1);
  const i = Math.min(Math.floor(x), CA_TABLE_SIZE - 2);
  const a = table[i * 2 + ch];
  return a + (table[(i + 1) * 2 + ch] - a) * (x - i);
}

/** Map an integer coordinate `k` to the nearest index in `[0, size)` with the same `mod period` phase. */
export function samePhaseCoord(k: number, size: number, period: number): number {
  if (size <= 0) return 0;
  if (k >= 0 && k < size) return k;
  if (size < period) return Math.min(Math.max(k, 0), size - 1);
  if (k < 0) return ((k % period) + period) % period;
  const last = size - 1;
  const d = (period - ((((k - last) % period) + period) % period)) % period;
  return last - d;
}

/**
 * Reference CPU twin of `SHADER_EXTRACT` (`tile-blend-gpu.ts`): extracts a `[7, patchSize, patchSize]`
 * sub-pixel forward-splatted tile `[S_R, S_G, S_B, W_R, W_G, W_B, clip]` from an unshifted normalised
 * float32 CFA mosaic (`width × height`).
 */
export function splatRawCfaCpu(opts: {
  raw: Float32Array;
  width: number;
  height: number;
  pattern: ArrayLike<number>;
  period: number;
  padTop: number;
  padLeft: number;
  clips: readonly [number, number, number];
  remap?: CaRemapTable | null;
  tileX?: number;
  tileY?: number;
  patchSize?: number;
}): Float32Array {
  const { raw, width, height, pattern, period, padTop, padLeft, clips, remap = null } = opts;
  const tileX = opts.tileX ?? 0;
  const tileY = opts.tileY ?? 0;
  const ps = opts.patchSize ?? width;
  const pp = ps * ps;
  const out = new Float32Array(7 * pp);

  const patFlat = new Uint8Array(period * period);
  for (let i = 0; i < patFlat.length; i++) patFlat[i] = pattern[i];
  const posMod = (a: number) => ((a % period) + period) % period;
  const colorSigned = (x: number, y: number) => patFlat[posMod(y) * period + posMod(x)];
  const clipRatio = (v: number, cl: number) => Math.min(Math.max(Math.min(Math.max(v / cl, 0), 1) * 2 - 1, 0), 1);

  const maxX = Math.max(width, 1) - 1;
  const maxY = Math.max(height, 1) - 1;
  const invHalfDiag = remap ? 1 / remap.halfDiagPx : 0;
  const cx = remap ? remap.centre[0] : 0;
  const cy = remap ? remap.centre[1] : 0;

  const caDelta = (fx: number, fy: number, ch: 0 | 1): [number, number] => {
    const vx = fx - padLeft + 0.5 - cx;
    const vy = fy - padTop + 0.5 - cy;
    const rho = Math.hypot(vx, vy) * invHalfDiag;
    const m = lookupCaMultiplier(remap!.table, rho, ch);
    return [(m - 1) * vx, (m - 1) * vy];
  };

  const gatherChannel = (
    fx: number,
    fy: number,
    colorCh: 0 | 2,
    tableCh: 0 | 1,
    clipVal: number,
  ): [number, number, number] => {
    const [dx0, dy0] = caDelta(fx, fy, tableCh);
    const rx = Math.min(Math.max(Math.round(fx + dx0), 0), maxX);
    const ry = Math.min(Math.max(Math.round(fy + dy0), 0), maxY);
    const [dxRef, dyRef] = caDelta(rx, ry, tableCh);
    const kxBase = Math.floor(fx + dxRef) - 1;
    const kyBase = Math.floor(fy + dyRef) - 1;

    let sAcc = 0;
    let wAcc = 0;
    let cAcc = 0;
    for (let oy = 0; oy < 4; oy++) {
      const ky = kyBase + oy;
      const sy = samePhaseCoord(ky, height, period);
      const dyClamped = Math.min(Math.max(ky, 0), maxY);
      for (let ox = 0; ox < 4; ox++) {
        const kx = kxBase + ox;
        if (colorSigned(kx, ky) !== colorCh) continue;
        const dxClamped = Math.min(Math.max(kx, 0), maxX);
        const [dkx, dky] = caDelta(dxClamped, dyClamped, tableCh);
        const pxK = kx - dkx;
        const pyK = ky - dky;
        const wx = Math.max(0, 1 - Math.abs(pxK - fx));
        const wy = Math.max(0, 1 - Math.abs(pyK - fy));
        const wt = wx * wy;
        if (wt <= 0) continue;
        const sx = samePhaseCoord(kx, width, period);
        const valK = raw[sy * width + sx];
        sAcc += wt * valK;
        wAcc += wt;
        cAcc += wt * clipRatio(valK, clipVal);
      }
    }
    return [sAcc, wAcc, cAcc];
  };

  for (let py = 0; py < ps; py++) {
    const effY = samePhaseCoord(tileY + py, height, period);
    for (let px = 0; px < ps; px++) {
      const effX = samePhaseCoord(tileX + px, width, period);
      const ti = py * ps + px;
      const col = patFlat[(effY % period) * period + (effX % period)];
      const val = raw[effY * width + effX];

      if (!remap) {
        const mr = col === 0 ? 1 : 0;
        const mg = col === 1 ? 1 : 0;
        const mb = col === 2 ? 1 : 0;
        out[ti] = val * mr;
        out[pp + ti] = val * mg;
        out[2 * pp + ti] = val * mb;
        out[3 * pp + ti] = mr;
        out[4 * pp + ti] = mg;
        out[5 * pp + ti] = mb;
        out[6 * pp + ti] = clipRatio(val, clips[col]);
        continue;
      }

      const mg = col === 1 ? 1 : 0;
      const sg = val * mg;
      const clipG = clipRatio(val, clips[1]) * mg;

      const fx = effX;
      const fy = effY;
      const [sr, wr, clipR] = gatherChannel(fx, fy, 0, 0, clips[0]);
      const [sb, wb, clipB] = gatherChannel(fx, fy, 2, 1, clips[2]);

      out[ti] = sr;
      out[pp + ti] = sg;
      out[2 * pp + ti] = sb;
      out[3 * pp + ti] = wr;
      out[4 * pp + ti] = mg;
      out[5 * pp + ti] = wb;
      out[6 * pp + ti] = Math.max(clipG, clipR, clipB);
    }
  }

  return out;
}

const DIRS: readonly (readonly [number, number])[] = [
  [1, 0],
  [0, 1],
  [1, 1],
  [1, -1],
];

/**
 * Reconstruct Green at integer pixel `(x, y)` using only exact Green photosites (identical to
 * `SHADER_CA_CORRECT`'s `green_at` in `cfa-gpu.ts`).
 */
function greenAt(
  raw: Float32Array,
  width: number,
  height: number,
  patFlat: Uint8Array,
  period: number,
  phaseY: number,
  phaseX: number,
  x: number,
  y: number,
): number {
  const cx = Math.min(Math.max(x, 0), width - 1);
  const cy = Math.min(Math.max(y, 0), height - 1);
  const color = (px: number, py: number) =>
    patFlat[((py + phaseY) % period) * period + ((px + phaseX) % period)];

  if (color(cx, cy) === 1) return raw[cy * width + cx];

  // Near image borders (< 2 px), average immediate 3×3 Green neighbours
  if (cx < 2 || cy < 2 || cx >= width - 2 || cy >= height - 2) {
    let sum = 0;
    let cnt = 0;
    for (let dy = -1; dy <= 1; dy++) {
      const ny = Math.min(Math.max(cy + dy, 0), height - 1);
      for (let dx = -1; dx <= 1; dx++) {
        const nx = Math.min(Math.max(cx + dx, 0), width - 1);
        if (color(nx, ny) === 1) {
          sum += raw[ny * width + nx];
          cnt++;
        }
      }
    }
    return cnt > 0 ? sum / cnt : raw[cy * width + cx];
  }

  const eps = 1e-4;
  let wSum = 0;
  let gSum = 0;
  for (let d = 0; d < 4; d++) {
    const [dx, dy] = DIRS[d];
    let l = 1;
    while (l <= 2 && color(cx - l * dx, cy - l * dy) !== 1) l++;
    if (l > 2) continue;
    let r = 1;
    while (r <= 2 && color(cx + r * dx, cy + r * dy) !== 1) r++;
    if (r > 2) continue;

    const gl = raw[(cy - l * dy) * width + (cx - l * dx)];
    const gr = raw[(cy + r * dy) * width + (cx + r * dx)];
    const span = l + r;
    const interp = (r * gl + l * gr) / span;
    const slope = Math.abs(gr - gl) / span + eps;
    const w = 1 / (span * slope * slope);
    wSum += w;
    gSum += w * interp;
  }
  return wSum > 0 ? gSum / wSum : raw[cy * width + cx];
}

/**
 * Reference CPU twin of `SHADER_CA_CORRECT` (`cfa-gpu.ts`).
 * Aligns R and B photosites onto Green along `remap` while leaving every Green photosite untouched.
 *
 * Supports operating on a horizontal strip (`stripStartRow` in full padded coordinates) so
 * `DemosaicPool` workers get the exact same pre-demosaic alignment as the GPU strategies.
 */
export function correctRawCfaCpu(opts: {
  raw: Float32Array;
  width: number;
  height: number;
  pattern: ArrayLike<number>;
  period: number;
  padTop: number;
  padLeft: number;
  remap: CaRemapTable;
  /** Row offset of `raw` inside the full padded CFA (0 for a full-frame buffer). */
  stripStartRow?: number;
  /** Optional row sub-range `[outRowStart, outRowEnd)` within `raw` to compute (defaults to all rows). */
  outRowStart?: number;
  outRowEnd?: number;
}): Float32Array {
  const { raw, width, height, pattern, period, padTop, padLeft, remap } = opts;
  const stripStartRow = opts.stripStartRow ?? 0;
  const yFrom = opts.outRowStart ?? 0;
  const yTo = opts.outRowEnd ?? height;

  const patFlat = new Uint8Array(period * period);
  for (let i = 0; i < patFlat.length; i++) patFlat[i] = pattern[i];
  const phaseY = ((stripStartRow % period) + period) % period;
  const phaseX = 0;

  // Precompute dense Green across [max(0, yFrom - 3) .. min(height, yTo + 3)) once per pixel!
  const gY0 = Math.max(0, yFrom - 3);
  const gY1 = Math.min(height, yTo + 3);
  const green = new Float32Array(width * height);
  for (let y = gY0; y < gY1; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      green[row + x] = greenAt(raw, width, height, patFlat, period, phaseY, phaseX, x, y);
    }
  }

  const sampleGreen = (gx: number, gy: number): number => {
    const cx = Math.min(Math.max(gx, 0), width - 1.0001);
    const cy = Math.min(Math.max(gy, gY0), Math.max(gY0, gY1 - 1.0001));
    const x0 = Math.floor(cx);
    const y0 = Math.floor(cy);
    const fx = cx - x0;
    const fy = cy - y0;
    const i0 = y0 * width + x0;
    const a = green[i0];
    const b = green[i0 + 1];
    const c = green[i0 + width];
    const d = green[i0 + width + 1];
    return (a + (b - a) * fx) * (1 - fy) + (c + (d - c) * fx) * fy;
  };

  const out = raw.slice();
  const [cx, cy] = remap.centre;
  const invHalfDiag = 1 / remap.halfDiagPx;

  for (let y = yFrom; y < yTo; y++) {
    const fullY = y + stripStartRow;
    const patRow = (fullY % period) * period;
    const vy = fullY - padTop + 0.5 - cy;
    const row = y * width;

    for (let x = 0; x < width; x++) {
      const col = patFlat[patRow + (x % period)];
      // Green photosites stay 100% untouched on their exact integer positions
      if (col === 1) continue;

      const ch: 0 | 1 = col === 0 ? 0 : 1;
      const vx = x - padLeft + 0.5 - cx;
      const rho = Math.hypot(vx, vy) * invHalfDiag;
      const m = lookupCaMultiplier(remap.table, rho, ch);
      const deltaX = (m - 1) * vx;
      const deltaY = (m - 1) * vy;

      const sx = Math.min(Math.max(x + deltaX, 0), width - 1);
      const sy = Math.min(Math.max(y + deltaY, 0), height - 1);
      const effectiveDx = sx - x;
      const effectiveDy = sy - y;

      const tauG = CA_RATIO_TAU_G;
      const tauC = CA_RATIO_TAU_G * remap.rawScale[ch];
      const gp = green[row + x];

      const ix0 = Math.floor(sx) - 1;
      const iy0 = Math.floor(sy) - 1;
      let wSum = 0;
      let ratioSum = 0;
      let directSum = 0;
      let maxVal = gp;

      for (let ky = 0; ky < 4; ky++) {
        const iy = iy0 + ky;
        if (iy < 0 || iy >= height) continue;
        const wy = Math.max(0, 1 - Math.abs(sy - iy) * 0.5);
        if (wy <= 0) continue;
        const kPatRow = ((iy + stripStartRow) % period) * period;
        const kRow = iy * width;

        for (let kx = 0; kx < 4; kx++) {
          const ix = ix0 + kx;
          if (ix < 0 || ix >= width) continue;
          if (patFlat[kPatRow + (ix % period)] !== col) continue;
          const wx = Math.max(0, 1 - Math.abs(sx - ix) * 0.5);
          const w = wx * wy;
          if (w <= 0) continue;

          const cVal = raw[kRow + ix];
          const gk = sampleGreen(ix - effectiveDx, iy - effectiveDy);
          const ratio = (cVal + tauC) / (Math.max(gk, 0) + tauG);

          wSum += w;
          ratioSum += w * ratio;
          directSum += w * cVal;
          if (cVal > maxVal) maxVal = cVal;
          if (gk > maxVal) maxVal = gk;
        }
      }

      if (wSum <= 0) continue;

      const invW = 1 / wSum;
      const guided = (Math.max(gp, 0) + tauG) * (ratioSum * invW) - tauC;
      const direct = directSum * invW;

      // Ramp smoothly to direct unguided interpolation near highlight saturation (0.80 → 0.95)
      const hi = Math.min(1, Math.max(0, (maxVal - 0.80) / 0.15));
      let corrected = guided + (direct - guided) * hi;
      // Prevent guided ratio amplification from inventing false ≥ 0.96 clipping when samples are unclipped
      if (maxVal < 0.94 && corrected > 0.94) corrected = 0.94;
      out[row + x] = corrected;
    }
  }

  return out;
}
