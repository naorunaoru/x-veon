import type { LensCurves } from './curves';

/**
 * 7-knot radial lateral-CA curve for m(ρ) = 1 + δm(ρ²), with knots spaced uniformly in
 * ξ = ρ² ∈ [0, 1] (matching equal-area optical Seidel coordinates, like Fujifilm's K9 table).
 * At radius ρ, the radial pixel offset from green is (m(ρ) − 1) · ρ · halfDiagPx.
 */
export type AutoCaPoly = readonly [
  k0: number, k1: number, k2: number, k3: number, k4: number, k5: number, k6: number,
];

export interface AutoCaFit {
  red: AutoCaPoly;
  blue: AutoCaPoly;
  /** Number of inlier spatial blocks retained by IRLS for each channel. */
  inliersRed: number;
  inliersBlue: number;
}

export interface RawCaInput {
  /** Either a u16 mosaic + 3×65536 normalisation LUT (decode-worker), or a pre-normalised f32 mosaic. */
  data: Uint16Array | Float32Array;
  lut?: Float32Array;
  /** Row stride of `data` in pixels. */
  width: number;
  height: number;
  /** Offset of the visible image inside `data` (from phase-alignment padding). */
  padTop?: number;
  padLeft?: number;
  visibleWidth?: number;
  visibleHeight?: number;
  /** Canonical period × period colour pattern aligned to `data`'s (0, 0): R=0, G=1, B=2. */
  pattern: readonly (readonly number[])[];
  period: number;
  /** Optical centre in visible-image pixels; defaults to [visibleWidth / 2, visibleHeight / 2]. */
  centre?: readonly [number, number] | null;
  /** Half-diagonal in pixels; defaults to hypot(visibleWidth, visibleHeight) / 2. */
  halfDiagPx?: number;
}

const NORM_LUT_SIZE = 65536;
const BLOCK = 72;              // divisible by both 2 (Bayer) and 6 (X-Trans)
const MARGIN = 8;              // margin inside each 72×72 block so ±7.5 px shifts stay inside
const INNER = BLOCK - 2 * MARGIN; // 56 px = 4 × 14 px sub-windows
const SUB = 14;
const SUB_GRID = INNER / SUB;  // 4 × 4 sub-windows per block

const MIN_RHO = 0.16;          // inside 0.16, radial leverage on m(ρ) − 1 is too small
const MAX_RHO = 1.12;          // allow off-centre corners where ρ slightly exceeds 1.0
const RINGS = 5;
const QUADRANTS = 4;
const PER_BIN_QUOTA = 4;
const MAX_BLOCKS = 80;

const CLIP_REJECT = 0.90;      // avoid highlight bloom / channel-asymmetric clipping
const MAX_SHIFT_PX = 7.5;
const COARSE_STEP = 0.5;
const FINE_HALF_STEPS = 3;
const FINE_STEP = 0.18;        // 7-point window [-0.54, +0.54] px inside the quadratic core of J(δ)

const MIN_SUB_G_VAR = 1e-5;
const MIN_BLOCK_R2 = 0.78;     // rejects defocused axial-CA fringes & multi-colour corners
const MIN_UNIQUENESS = 0.15;   // rejects periodic stripes with competing local minima
const MIN_INLIER_BLOCKS = 8;
const MIN_MAX_RHO = 0.42;      // require sharp edges outside the central circle
const MAX_CORNER_SE_PX = 0.45; // predictive standard error ceiling at ρ = 1

const KNOT_COUNT = 7;

/** Evaluate m(ρ) = 1 + lerp_ξ(knots, ρ²), clamping ρ to [0, 1]. */
export function evalAutoCaPoly(knots: AutoCaPoly, rho: number): number {
  const r = Math.min(Math.max(rho, 0), 1);
  const s = r * r * (KNOT_COUNT - 1);
  const i = Math.min(Math.floor(s), KNOT_COUNT - 2);
  const t = s - i;
  return 1 + knots[i] * (1 - t) + knots[i + 1] * t;
}

/** Convert a fitted `AutoCaFit` into `LensCurves` callbacks (`caRed`, `caBlue`). */
export function autoCaCurves(fit: AutoCaFit | null | undefined): Pick<LensCurves, 'caRed' | 'caBlue'> {
  if (!fit) return { caRed: null, caBlue: null };
  return {
    caRed: (rho) => evalAutoCaPoly(fit.red, rho),
    caBlue: (rho) => evalAutoCaPoly(fit.blue, rho),
  };
}

interface CandidateBlock {
  vx: number;
  vy: number;
  dist: number;
  rho: number;
  bin: number;
  energy: number;
}

interface BlockMeasurement {
  rho: number;
  shiftPx: number;
  weight: number;
}

const DIRECTIONS: readonly (readonly [number, number])[] = [
  [1, 0],
  [0, 1],
  [1, 1],
  [1, -1],
];

/**
 * Reconstruct dense Green across a `BLOCK × BLOCK` patch using only exact Green photosites.
 * Along H, V, and both 45° diagonals, every non-Green site in Bayer (H, V) and X-Trans (all 4)
 * is bracketed by exact Green sites within 1–2 pixels, avoiding any CA contamination from R/B.
 */
function interpolateGreen(
  raw: Float32Array,
  color: Uint8Array,
  outG: Float32Array,
  tmpG: Float32Array,
): void {
  tmpG.set(raw);
  const eps = 1e-4;
  for (let y = 2; y < BLOCK - 2; y++) {
    const row = y * BLOCK;
    for (let x = 2; x < BLOCK - 2; x++) {
      const idx = row + x;
      if (color[idx] === 1) continue;

      let wSum = 0;
      let gSum = 0;
      for (let d = 0; d < 4; d++) {
        const [dx, dy] = DIRECTIONS[d];
        let l = 1;
        while (l <= 2 && color[(y - l * dy) * BLOCK + (x - l * dx)] !== 1) l++;
        if (l > 2) continue;
        let r = 1;
        while (r <= 2 && color[(y + r * dy) * BLOCK + (x + r * dx)] !== 1) r++;
        if (r > 2) continue;

        const gl = raw[(y - l * dy) * BLOCK + (x - l * dx)];
        const gr = raw[(y + r * dy) * BLOCK + (x + r * dx)];
        const span = l + r;
        const interp = (r * gl + l * gr) / span;
        const slope = Math.abs(gr - gl) / span + eps;
        const w = 1 / (span * slope * slope);
        wSum += w;
        gSum += w * interp;
      }
      tmpG[idx] = wSum > 0 ? gSum / wSum : 0;
    }
  }

  // Zero-phase [1, 6, 1]/8 separable smoothing equalises Nyquist energy between measured
  // Green sites and interpolated sites so Var(G_d) has no CFA-period pixel-locking ripple.
  outG.set(tmpG);
  for (let y = 2; y < BLOCK - 2; y++) {
    const row = y * BLOCK;
    for (let x = 3; x < BLOCK - 3; x++) {
      const i = row + x;
      raw[i] = (tmpG[i - 1] + 6 * tmpG[i] + tmpG[i + 1]) * 0.125;
    }
  }
  for (let y = 3; y < BLOCK - 3; y++) {
    const row = y * BLOCK;
    for (let x = 3; x < BLOCK - 3; x++) {
      const i = row + x;
      outG[i] = (raw[i - BLOCK] + 6 * raw[i] + raw[i + BLOCK]) * 0.125;
    }
  }
}

/** Bilinear sample of `img` (BLOCK × BLOCK) at interior coordinates (x, y). */
function sampleBilinear(img: Float32Array, x: number, y: number): number {
  const x0 = Math.floor(x);
  const y0 = Math.floor(y);
  const fx = x - x0;
  const fy = y - y0;
  const i0 = y0 * BLOCK + x0;
  const a = img[i0];
  const b = img[i0 + 1];
  const c = img[i0 + BLOCK];
  const d = img[i0 + BLOCK + 1];
  return (a + (b - a) * fx) * (1 - fy) + (c + (d - c) * fx) * fy;
}

function catmull1d(p0: number, p1: number, p2: number, p3: number, t: number): number {
  const t2 = t * t;
  const t3 = t2 * t;
  return 0.5 * (
    (-t3 + 2 * t2 - t) * p0 +
    (3 * t3 - 5 * t2 + 2) * p1 +
    (-3 * t3 + 4 * t2 + t) * p2 +
    (t3 - t2) * p3
  );
}

/** Bicubic Catmull-Rom sample of `img` (BLOCK × BLOCK) for pixel-locking-free sub-pixel refinement. */
function sampleBicubic(img: Float32Array, x: number, y: number): number {
  const x0 = Math.floor(x);
  const y0 = Math.floor(y);
  const fx = x - x0;
  const fy = y - y0;
  const row = (ry: number) => {
    const base = ry * BLOCK + x0;
    return catmull1d(img[base - 1], img[base], img[base + 1], img[base + 2], fx);
  };
  return catmull1d(row(y0 - 1), row(y0), row(y0 + 1), row(y0 + 2), fy);
}

interface SubWindowSites {
  xs: Uint8Array;
  ys: Uint8Array;
  vals: Float32Array;
  count: number;
  varC: number;
  scaleWeight: number;
  /** Sub-window's own unit radial vector × (rho_sub / rho_block) for intra-block accuracy. */
  ux: number;
  uy: number;
}

/** Pre-extract unclipped R or B photosites per active 14×14 sub-window inside the block. */
function collectSubWindows(
  raw: Float32Array,
  color: Uint8Array,
  green: Float32Array,
  targetColor: number,
  blkVx: number,
  blkVy: number,
  cx: number,
  cy: number,
  halfDiagPx: number,
): { subs: SubWindowSites[]; effRho: number } {
  const subs: SubWindowSites[] = [];
  const subDists: number[] = [];
  const xsTmp = new Uint8Array(SUB * SUB);
  const ysTmp = new Uint8Array(SUB * SUB);
  const valsTmp = new Float32Array(SUB * SUB);
  let wDistSum = 0;
  let wTotal = 0;

  for (let sy = 0; sy < SUB_GRID; sy++) {
    for (let sx = 0; sx < SUB_GRID; sx++) {
      const xStart = MARGIN + sx * SUB;
      const yStart = MARGIN + sy * SUB;

      const sdx = blkVx + xStart + SUB * 0.5 - cx;
      const sdy = blkVy + yStart + SUB * 0.5 - cy;
      const sDist = Math.hypot(sdx, sdy);
      if (sDist < 1) continue;
      const rx = sdx / sDist;
      const ry = sdy / sDist;

      // Reject sub-windows with near-clipped samples (including ±3 px halo around the window)
      let clipped = false;
      for (let y = yStart - 3; y < yStart + SUB + 3 && !clipped; y++) {
        const row = y * BLOCK;
        for (let x = xStart - 3; x < xStart + SUB + 3; x++) {
          if (raw[row + x] >= CLIP_REJECT) {
            clipped = true;
            break;
          }
        }
      }
      if (clipped) continue;

      // Require relative radial Green gradient contrast (exposure-invariant down to dark RAWs)
      let radGradSq = 0;
      let sumGSub = 0;
      let count = 0;
      let sumC = 0;
      let sumX = 0;
      let sumY = 0;
      for (let y = yStart; y < yStart + SUB; y++) {
        const row = y * BLOCK;
        for (let x = xStart; x < xStart + SUB; x++) {
          const idx = row + x;
          sumGSub += green[idx];
          const gp = sampleBilinear(green, x + rx, y + ry);
          const gm = sampleBilinear(green, x - rx, y - ry);
          const dg = gp - gm;
          radGradSq += dg * dg;

          if (color[idx] === targetColor) {
            const v = raw[idx];
            xsTmp[count] = x;
            ysTmp[count] = y;
            valsTmp[count] = v;
            sumC += v;
            sumX += x + 0.5;
            sumY += y + 0.5;
            count++;
          }
        }
      }
      const meanGSub = sumGSub / (SUB * SUB);
      if (count < 16 || meanGSub < 1.5e-3) continue;
      const relGradMin = 0.08 * (meanGSub * meanGSub + 1e-6);
      if (radGradSq < relGradMin) continue;

      const meanC = sumC / count;
      if (meanC < 1e-3) continue;
      let varC = 0;
      const vals = new Float32Array(count);
      for (let i = 0; i < count; i++) {
        const dc = valsTmp[i] - meanC;
        vals[i] = dc;
        varC += dc * dc;
      }
      if (varC < 2e-3 * (meanC * meanC + 1e-6)) continue;

      const sw = 1 / (meanC + 1e-3);
      const exactDx = blkVx + sumX / count - cx;
      const exactDy = blkVy + sumY / count - cy;
      const exactDist = Math.hypot(exactDx, exactDy);
      if (exactDist < 1) continue;

      wDistSum += sw * varC * exactDist;
      wTotal += sw * varC;
      subDists.push(exactDist);
      subs.push({
        xs: xsTmp.slice(0, count),
        ys: ysTmp.slice(0, count),
        vals,
        count,
        varC,
        scaleWeight: sw,
        ux: exactDx / exactDist,
        uy: exactDy / exactDist,
      });
    }
  }

  if (subs.length === 0 || wTotal <= 0) return { subs: [], effRho: 0 };
  const meanDist = wDistSum / wTotal;
  for (let i = 0; i < subs.length; i++) {
    const ratio = subDists[i] / meanDist;
    subs[i].ux *= ratio;
    subs[i].uy *= ratio;
  }
  return { subs, effRho: meanDist / halfDiagPx };
}

/**
 * Evaluate local affine unexplained variance J(δ) and total weighted C variance across sub-windows:
 *   J(δ) = Σ_w scaleWeight_w · (Var_w(C) − Cov_w(C, G(p − δ·u_w))² / (Var_w(G) + ε))
 */
function evalShiftObjective(
  subs: readonly SubWindowSites[],
  green: Float32Array,
  delta: number,
  cubic: boolean,
): { cost: number; totalVar: number } {
  let cost = 0;
  let totalVar = 0;
  const gBuf = new Float32Array(SUB * SUB);

  for (let w = 0; w < subs.length; w++) {
    const sub = subs[w];
    const dx = delta * sub.ux;
    const dy = delta * sub.uy;
    const n = sub.count;
    let sumG = 0;
    for (let i = 0; i < n; i++) {
      const gx = sub.xs[i] - dx;
      const gy = sub.ys[i] - dy;
      const g = cubic ? sampleBicubic(green, gx, gy) : sampleBilinear(green, gx, gy);
      gBuf[i] = g;
      sumG += g;
    }
    const meanG = sumG / n;
    let varG = 0;
    let cov = 0;
    for (let i = 0; i < n; i++) {
      const dg = gBuf[i] - meanG;
      varG += dg * dg;
      cov += sub.vals[i] * dg;
    }
    const sw = sub.scaleWeight;
    totalVar += sw * sub.varC;
    if (varG < MIN_SUB_G_VAR) {
      cost += sw * sub.varC;
    } else {
      const explained = (cov * cov) / (varG + 1e-12);
      cost += sw * Math.max(0, sub.varC - explained);
    }
  }
  return { cost, totalVar };
}

/** Measure sub-pixel radial shift for one colour channel in one 72×72 block. */
function measureBlockChannel(
  raw: Float32Array,
  color: Uint8Array,
  green: Float32Array,
  targetColor: number,
  blkVx: number,
  blkVy: number,
  cx: number,
  cy: number,
  halfDiagPx: number,
): BlockMeasurement | null {
  const { subs, effRho } = collectSubWindows(raw, color, green, targetColor, blkVx, blkVy, cx, cy, halfDiagPx);
  if (subs.length === 0) return null;

  const nCoarse = Math.round((2 * MAX_SHIFT_PX) / COARSE_STEP) + 1;
  const coarseDeltas = new Float64Array(nCoarse);
  const coarseCosts = new Float64Array(nCoarse);
  let totalVar = 0;
  let bestIdx = 0;

  for (let i = 0; i < nCoarse; i++) {
    const d = -MAX_SHIFT_PX + i * COARSE_STEP;
    coarseDeltas[i] = d;
    const res = evalShiftObjective(subs, green, d, false);
    coarseCosts[i] = res.cost;
    totalVar = res.totalVar;
    if (res.cost < coarseCosts[bestIdx]) bestIdx = i;
  }

  // Reject boundary hits where true shift may exceed ±MAX_SHIFT_PX or be monotonic drift
  if (bestIdx === 0 || bestIdx === nCoarse - 1 || totalVar <= 0) return null;

  const bestCoarse = coarseCosts[bestIdx];
  const bestDeltaCoarse = coarseDeltas[bestIdx];

  // Uniqueness check: ensure no competing local minimum ≥ 2.0 px away is nearly as deep
  let runnerUp = Infinity;
  for (let i = 1; i < nCoarse - 1; i++) {
    if (Math.abs(coarseDeltas[i] - bestDeltaCoarse) < 2.0) continue;
    if (coarseCosts[i] <= coarseCosts[i - 1] && coarseCosts[i] <= coarseCosts[i + 1]) {
      if (coarseCosts[i] < runnerUp) runnerUp = coarseCosts[i];
    }
  }
  if (runnerUp < Infinity && (runnerUp - bestCoarse) / totalVar < MIN_UNIQUENESS) {
    return null;
  }

  // Fine search with C¹ bicubic Catmull-Rom + 9-point orthogonal-polynomial parabola fit
  const nFine = 2 * FINE_HALF_STEPS + 1; // 9 points at t_k = (k − 4) · 0.2 ∈ [-0.8, +0.8]
  let s1 = 0;
  let s2 = 0;
  let minFineCost = Infinity;
  let sumT2 = 0;
  let sumT2CenteredSq = 0;
  const meanT2 = (FINE_HALF_STEPS * (FINE_HALF_STEPS + 1) * FINE_STEP * FINE_STEP) / 3;

  for (let i = 0; i < nFine; i++) {
    const t = (i - FINE_HALF_STEPS) * FINE_STEP;
    const y = evalShiftObjective(subs, green, bestDeltaCoarse + t, true).cost;
    if (y < minFineCost) minFineCost = y;
    const t2 = t * t;
    const c2 = t2 - meanT2;
    s1 += t * y;
    s2 += c2 * y;
    sumT2 += t2;
    sumT2CenteredSq += c2 * c2;
  }

  const bLin = s1 / sumT2;
  const cQuad = s2 / sumT2CenteredSq; // J(t) ≈ a + bLin·t + cQuad·t²
  const curvature = 2 * cQuad;
  if (!(curvature > 1e-6)) return null;

  const maxOffset = FINE_HALF_STEPS * FINE_STEP;
  const offset = Math.max(-maxOffset, Math.min(maxOffset, -bLin / curvature));
  const shiftPx = bestDeltaCoarse + offset;
  const minCost = Math.max(0, minFineCost);

  const r2 = 1 - minCost / totalVar;
  if (r2 < MIN_BLOCK_R2) return null;

  // Normalised Fisher curvature (1 / px²) scaled by explained variance
  const fisherWeight = (curvature / totalVar) * r2;
  if (!(fisherWeight > 0.05)) return null;

  return { rho: effRho, shiftPx, weight: fisherWeight };
}

/** Solve n×n linear system A·x = b via Gaussian elimination with partial pivoting. */
function solveNxN(n: number, A: Float64Array, b: Float64Array): Float64Array | null {
  const M = new Float64Array(n * (n + 1));
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) M[r * (n + 1) + c] = A[r * n + c];
    M[r * (n + 1) + n] = b[r];
  }
  for (let i = 0; i < n; i++) {
    let piv = i;
    for (let r = i + 1; r < n; r++) {
      if (Math.abs(M[r * (n + 1) + i]) > Math.abs(M[piv * (n + 1) + i])) piv = r;
    }
    if (Math.abs(M[piv * (n + 1) + i]) < 1e-15) return null;
    if (piv !== i) {
      for (let c = i; c <= n; c++) {
        const tmp = M[i * (n + 1) + c];
        M[i * (n + 1) + c] = M[piv * (n + 1) + c];
        M[piv * (n + 1) + c] = tmp;
      }
    }
    const diag = M[i * (n + 1) + i];
    for (let r = i + 1; r < n; r++) {
      const f = M[r * (n + 1) + i] / diag;
      for (let c = i; c <= n; c++) M[r * (n + 1) + c] -= f * M[i * (n + 1) + c];
    }
  }
  const x = new Float64Array(n);
  for (let i = n - 1; i >= 0; i--) {
    let s = M[i * (n + 1) + n];
    for (let c = i + 1; c < n; c++) s -= M[i * (n + 1) + c] * x[c];
    x[i] = s / M[i * (n + 1) + i];
    if (!Number.isFinite(x[i])) return null;
  }
  return x;
}

/**
 * Add smoothing spline regularisation onto 7×7 normal matrix `A` in ξ = ρ² coordinates.
 * Every Seidel primary + secondary curve m(ρ) = 1 + c0 + c2·ρ² is linear in ξ = ρ² (zero
 * second difference). Beyond `maxXi` (empty sky/bokeh in outer frame), first-difference
 * damping holds m(ρ) flat instead of extrapolating wildly into unmeasured corners.
 */
function addSplinePrior(A: Float64Array, maxXi: number): void {
  const n = KNOT_COUNT;
  const wRidge = 5e-4;
  const wBend = 0.8;
  const wEmptySlope = 4.0;

  for (let i = 0; i < n; i++) A[i * n + i] += wRidge;

  // Second-difference penalty Σ (u_{k+2} − 2·u_{k+1} + u_k)² inside measured range
  const d2 = [1, -2, 1];
  for (let k = 0; k <= n - 3; k++) {
    const knotXiMid = (k + 1) / (n - 1);
    const scale = knotXiMid <= maxXi + 1 / (n - 1) ? 1.0 : 0.1;
    const wb = wBend * scale;
    for (let a = 0; a < 3; a++) {
      for (let b = 0; b < 3; b++) {
        A[(k + a) * n + (k + b)] += wb * d2[a] * d2[b];
      }
    }
  }

  // Hold magnification flat across knot segments that lie strictly beyond measured blocks
  for (let k = 0; k < n - 1; k++) {
    const segStartXi = k / (n - 1);
    if (segStartXi >= maxXi) {
      A[k * n + k] += wEmptySlope;
      A[k * n + (k + 1)] -= wEmptySlope;
      A[(k + 1) * n + k] -= wEmptySlope;
      A[(k + 1) * n + (k + 1)] += wEmptySlope;
    }
  }
}

/** Evaluate predicted pixel shift ρ · lerp_ξ(u, ρ²) for knot vector u. */
function evalSplineShiftPx(u: Float64Array, rho: number): number {
  const r = Math.max(rho, 0);
  const rc = Math.min(r, 1);
  const s = rc * rc * (KNOT_COUNT - 1);
  const i = Math.min(Math.floor(s), KNOT_COUNT - 2);
  const t = s - i;
  return r * (u[i] * (1 - t) + u[i + 1] * t);
}

/**
 * Robust Tukey-biweight IRLS fit of a 7-knot radial smoothing spline in ξ = ρ²:
 *   d(ρ) = ρ · lerp_ξ(u, ρ²)   (where knot_k = u_k / halfDiagPx).
 * Local knot support avoids Runge corner whip on piecewise splines while shrinking smoothly
 * to flat constant magnification where outer radial bins lack sharp edges.
 */
function fitChannelPoly(
  pts: readonly BlockMeasurement[],
  halfDiagPx: number,
): { poly: AutoCaPoly; inliers: number } | null {
  if (pts.length < MIN_INLIER_BLOCKS) return null;

  const n = KNOT_COUNT;
  const sortedW = pts.map((p) => p.weight).sort((a, b) => a - b);
  const medianW = sortedW[Math.floor(sortedW.length / 2)] || 1;
  const normPts = pts.map((p) => ({
    rho: p.rho,
    shiftPx: p.shiftPx,
    w: Math.min(p.weight / medianW, 8.0),
  }));

  const tukeyC = 0.75;
  const irlsWeights = new Float64Array(normPts.length).fill(1);
  let u: Float64Array = new Float64Array(n);
  let activeMaxXi = Math.min(1, Math.max(...normPts.map((p) => p.rho * p.rho)));

  for (let iter = 0; iter < 7; iter++) {
    const A = new Float64Array(n * n);
    const b = new Float64Array(n);
    addSplinePrior(A, activeMaxXi);

    let iterMaxRho = 0;
    for (let p = 0; p < normPts.length; p++) {
      const w = normPts[p].w * irlsWeights[p];
      if (w <= 0) continue;
      const r = Math.max(normPts[p].rho, 0);
      if (irlsWeights[p] > 0.1 && r > iterMaxRho) iterMaxRho = r;
      const rc = Math.min(r, 1);
      const s = rc * rc * (n - 1);
      const idx = Math.min(Math.floor(s), n - 2);
      const t = s - idx;
      const phi0 = r * (1 - t);
      const phi1 = r * t;
      const y = normPts[p].shiftPx;

      A[idx * n + idx] += w * phi0 * phi0;
      A[idx * n + idx + 1] += w * phi0 * phi1;
      A[(idx + 1) * n + idx] += w * phi1 * phi0;
      A[(idx + 1) * n + idx + 1] += w * phi1 * phi1;

      b[idx] += w * phi0 * y;
      b[idx + 1] += w * phi1 * y;
    }
    if (iterMaxRho > 0) activeMaxXi = Math.min(1, iterMaxRho * iterMaxRho);

    const solved = solveNxN(n, A, b);
    if (!solved) return null;
    u = solved;

    for (let p = 0; p < normPts.length; p++) {
      const pred = evalSplineShiftPx(u, normPts[p].rho);
      const res = Math.abs(normPts[p].shiftPx - pred);
      if (res >= tukeyC) {
        irlsWeights[p] = 0;
      } else {
        const q = res / tukeyC;
        const oneMinus = 1 - q * q;
        irlsWeights[p] = oneMinus * oneMinus;
      }
    }
  }

  let inliers = 0;
  let maxRho = 0;
  for (let p = 0; p < normPts.length; p++) {
    if (irlsWeights[p] > 0.1 && normPts[p].rho > maxRho) maxRho = normPts[p].rho;
  }
  const finalMaxXi = Math.min(1, maxRho * maxRho);
  let weightedSqErr = 0;
  let sumW = 0;
  const AFinal = new Float64Array(n * n);
  addSplinePrior(AFinal, finalMaxXi);

  for (let p = 0; p < normPts.length; p++) {
    const iw = irlsWeights[p];
    if (iw <= 0.1) continue;
    inliers++;
    const r = Math.max(normPts[p].rho, 0);
    const rc = Math.min(r, 1);
    const s = rc * rc * (n - 1);
    const idx = Math.min(Math.floor(s), n - 2);
    const t = s - idx;
    const phi0 = r * (1 - t);
    const phi1 = r * t;
    const pred = r * (u[idx] * (1 - t) + u[idx + 1] * t);
    const err = normPts[p].shiftPx - pred;
    const w = normPts[p].w * iw;
    weightedSqErr += w * err * err;
    sumW += w;

    AFinal[idx * n + idx] += w * phi0 * phi0;
    AFinal[idx * n + idx + 1] += w * phi0 * phi1;
    AFinal[(idx + 1) * n + idx] += w * phi1 * phi0;
    AFinal[(idx + 1) * n + idx + 1] += w * phi1 * phi1;
  }

  if (inliers < MIN_INLIER_BLOCKS || maxRho < MIN_MAX_RHO || sumW <= 0) return null;

  // Predictive standard error at the outermost measured knot (floor(finalMaxXi * (n − 1)))
  const dof = Math.max(1, inliers - 3);
  const sigma2 = Math.max(weightedSqErr / (sumW * (dof / inliers)), 0.04 * 0.04);
  const outerKnot = Math.min(n - 1, Math.max(1, Math.round(finalMaxXi * (n - 1))));
  const eOuter = new Float64Array(n);
  eOuter[outerKnot] = Math.min(maxRho, 1);
  const colOuter = solveNxN(n, AFinal, eOuter);
  if (!colOuter) return null;
  const outerSePx = Math.sqrt(Math.max(0, sigma2 * colOuter[outerKnot] * Math.min(maxRho, 1)));
  if (outerSePx > MAX_CORNER_SE_PX) return null;

  return {
    poly: [
      u[0] / halfDiagPx,
      u[1] / halfDiagPx,
      u[2] / halfDiagPx,
      u[3] / halfDiagPx,
      u[4] / halfDiagPx,
      u[5] / halfDiagPx,
      u[6] / halfDiagPx,
    ],
    inliers,
  };
}

/**
 * Estimate global radial lateral chromatic aberration directly from a raw CFA mosaic.
 * Works identically on Bayer (2×2) and X-Trans (6×6) without white balance or demosaicing.
 * Returns `null` when the image lacks enough sharp, unclipped outer-frame edges for a confident fit.
 */
export function estimateRawCa(input: RawCaInput): AutoCaFit | null {
  const {
    data,
    lut,
    width,
    height,
    padTop = 0,
    padLeft = 0,
    pattern,
    period,
  } = input;
  const visW = input.visibleWidth ?? width - padLeft;
  const visH = input.visibleHeight ?? height - padTop;
  if (visW < BLOCK * 2 || visH < BLOCK * 2) return null;

  const isU16 = data instanceof Uint16Array;
  if (isU16 && !lut) throw new Error('estimateRawCa requires `lut` when `data` is Uint16Array');

  const cx = input.centre ? input.centre[0] : visW / 2;
  const cy = input.centre ? input.centre[1] : visH / 2;
  const halfDiagPx = input.halfDiagPx && input.halfDiagPx > 0
    ? input.halfDiagPx
    : Math.hypot(visW, visH) / 2;

  // Flatten period × period pattern for fast color lookup
  const patFlat = new Uint8Array(period * period);
  for (let y = 0; y < period; y++) {
    for (let x = 0; x < period; x++) patFlat[y * period + x] = pattern[y][x];
  }

  // 1. Screen candidate 72×72 blocks spanning right up to all four edges & corners
  const nx = Math.min(22, Math.max(2, Math.floor(visW / BLOCK)));
  const ny = Math.min(16, Math.max(2, Math.floor(visH / BLOCK)));
  const candidates: CandidateBlock[] = [];

  for (let iy = 0; iy < ny; iy++) {
    const vy = Math.round((iy * (visH - BLOCK)) / (ny - 1));
    for (let ix = 0; ix < nx; ix++) {
      const vx = Math.round((ix * (visW - BLOCK)) / (nx - 1));
      const bcx = vx + BLOCK * 0.5 - cx;
      const bcy = vy + BLOCK * 0.5 - cy;
      const dist = Math.hypot(bcx, bcy);
      const rho = dist / halfDiagPx;
      if (rho < MIN_RHO || rho > MAX_RHO || dist < 1) continue;

      const rx = bcx / dist;
      const ry = bcy / dist;

      // Fast coarse directional Green gradient scan along (rx, ry), exposure-invariant
      let gradEnergy = 0;
      let sumG = 0;
      let gCount = 0;
      let clippedCount = 0;
      let sampleCount = 0;

      for (let by = MARGIN; by < BLOCK - MARGIN - 3; by += 2) {
        const py = vy + by + padTop;
        const patRow = (py % period) * period;
        const rowBase = py * width;
        const jitter = (by >> 1) & 1;
        for (let bx = MARGIN + jitter; bx < BLOCK - MARGIN - 3; bx += 2) {
          const px = vx + bx + padLeft;
          const col = patFlat[patRow + (px % period)];
          const idx = rowBase + px;
          const val = isU16 ? lut![col * NORM_LUT_SIZE + data[idx]] : data[idx];
          sampleCount++;
          if (val >= CLIP_REJECT) {
            clippedCount++;
            continue;
          }
          if (col !== 1) continue;
          sumG += val;
          gCount++;

          // Next Green to the right and below is always within 1..3 px in both Bayer and X-Trans
          let dxG = 1;
          while (dxG <= 3 && patFlat[patRow + ((px + dxG) % period)] !== 1) dxG++;
          let dyG = 1;
          while (dyG <= 3 && patFlat[((py + dyG) % period) * period + (px % period)] !== 1) dyG++;
          if (dxG > 3 || dyG > 3) continue;

          const idxX = rowBase + px + dxG;
          const idxY = (py + dyG) * width + px;
          const valX = isU16 ? lut![NORM_LUT_SIZE + data[idxX]] : data[idxX];
          const valY = isU16 ? lut![NORM_LUT_SIZE + data[idxY]] : data[idxY];
          if (valX >= CLIP_REJECT || valY >= CLIP_REJECT) continue;

          const gx = (valX - val) / dxG;
          const gy = (valY - val) / dyG;
          const dr = gx * rx + gy * ry;
          gradEnergy += dr * dr;
        }
      }
      const meanG = gCount > 0 ? sumG / gCount : 0;
      const relEnergy = meanG >= 1.5e-3 ? gradEnergy / (meanG * meanG + 1e-6) : 0;
      if (clippedCount * 10 > sampleCount || relEnergy < 0.02) continue;

      const ring = Math.min(RINGS - 1, Math.floor(((Math.min(rho, 1) - MIN_RHO) / (1 - MIN_RHO)) * RINGS));
      const quad = (bcx >= 0 ? 1 : 0) + (bcy >= 0 ? 2 : 0);
      candidates.push({ vx, vy, dist, rho, bin: ring * QUADRANTS + quad, energy: relEnergy });
    }
  }

  if (candidates.length < MIN_INLIER_BLOCKS) return null;

  // Stratified selection across (ring × quadrant) bins, then top remaining by energy
  candidates.sort((a, b) => b.energy - a.energy);
  const selected: CandidateBlock[] = [];
  const overflow: CandidateBlock[] = [];
  const binCounts = new Uint16Array(RINGS * QUADRANTS);
  for (const c of candidates) {
    if (binCounts[c.bin] < PER_BIN_QUOTA && selected.length < MAX_BLOCKS) {
      binCounts[c.bin]++;
      selected.push(c);
    } else {
      overflow.push(c);
    }
  }
  for (let i = 0; i < overflow.length && selected.length < MAX_BLOCKS; i++) {
    selected.push(overflow[i]);
  }

  // 2. Reconstruct Green & measure sub-pixel radial shifts in each selected block
  const blockRaw = new Float32Array(BLOCK * BLOCK);
  const blockTmp = new Float32Array(BLOCK * BLOCK);
  const blockScratch = new Float32Array(BLOCK * BLOCK);
  const blockColor = new Uint8Array(BLOCK * BLOCK);
  const blockGreen = new Float32Array(BLOCK * BLOCK);
  const redPts: BlockMeasurement[] = [];
  const bluePts: BlockMeasurement[] = [];

  for (const blk of selected) {
    for (let by = 0; by < BLOCK; by++) {
      const py = blk.vy + by + padTop;
      const patRow = (py % period) * period;
      const srcRow = py * width + blk.vx + padLeft;
      const dstRow = by * BLOCK;
      for (let bx = 0; bx < BLOCK; bx++) {
        const col = patFlat[patRow + ((blk.vx + bx + padLeft) % period)];
        blockColor[dstRow + bx] = col;
        const v = isU16 ? lut![col * NORM_LUT_SIZE + data[srcRow + bx]] : data[srcRow + bx];
        blockRaw[dstRow + bx] = v;
      }
    }

    blockScratch.set(blockRaw);
    interpolateGreen(blockScratch, blockColor, blockGreen, blockTmp);

    const mR = measureBlockChannel(blockRaw, blockColor, blockGreen, 0, blk.vx, blk.vy, cx, cy, halfDiagPx);
    if (mR) redPts.push(mR);
    const mB = measureBlockChannel(blockRaw, blockColor, blockGreen, 2, blk.vx, blk.vy, cx, cy, halfDiagPx);
    if (mB) bluePts.push(mB);
  }

  // 3. Global IRLS curve fit per channel
  const fitR = fitChannelPoly(redPts, halfDiagPx);
  const fitB = fitChannelPoly(bluePts, halfDiagPx);
  if (!fitR || !fitB) return null;

  return {
    red: fitR.poly,
    blue: fitB.poly,
    inliersRed: fitR.inliers,
    inliersBlue: fitB.inliers,
  };
}
