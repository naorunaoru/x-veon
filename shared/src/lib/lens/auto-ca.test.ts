import { describe, expect, it } from 'vitest';
import { BAYER_PATTERN, XTRANS_PATTERN } from '@/pipeline/constants';
import { normalizationLut } from '@/pipeline/preprocess/preprocessor';
import { fujiCurves, parseFujiTables } from './fuji-tables';
import { XE1, XT3 } from './fuji-fixtures';
import { autoCaCurves, estimateRawCa, evalAutoCaPoly } from './auto-ca';

/** Deterministic PRNG (Mulberry32) for reproducible noise and shapes. */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Box-Muller standard normal sample. */
function randn(rng: () => number): number {
  const u1 = Math.max(rng(), 1e-12);
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

/**
 * Invert r_sensor = r_scene · m(r_scene / halfDiagPx) by fixed-point iteration,
 * returning the true scene coordinates (sx, sy) that land on sensor pixel (px, py).
 */
function sensorToScene(
  px: number,
  py: number,
  cx: number,
  cy: number,
  halfDiagPx: number,
  mCurve: ((rho: number) => number) | null,
): [number, number] {
  if (!mCurve) return [px, py];
  const dx = px - cx;
  const dy = py - cy;
  const rSensor = Math.hypot(dx, dy);
  if (rSensor < 1e-9) return [px, py];
  let rScene = rSensor;
  for (let i = 0; i < 10; i++) {
    const m = mCurve(rScene / halfDiagPx);
    rScene = rSensor / m;
  }
  const scale = rScene / rSensor;
  return [cx + dx * scale, cy + dy * scale];
}

interface Disc {
  x: number;
  y: number;
  r: number;
  rgbIn: [number, number, number];
  rgbOut: [number, number, number];
}

/**
 * Band-limited analytical scene made of sharp anti-aliased discs/rings at all angles and radii,
 * multiplied by raw un-white-balanced sensor gains [0.54, 1.0, 0.67].
 */
function makeDiscScene(
  width: number,
  height: number,
  opts: {
    seed?: number;
    count?: number;
    oppositePolarity?: boolean;
    maxRadiusNorm?: number;
    blurPx?: number;
    addSunClip?: boolean;
  } = {},
): (x: number, y: number, c: number) => number {
  const rng = mulberry32(opts.seed ?? 42);
  const count = opts.count ?? 140;
  const blur = opts.blurPx ?? 0.85;
  const cx = width / 2;
  const cy = height / 2;
  const halfDiag = Math.hypot(width, height) / 2;
  const wbRaw: [number, number, number] = [0.54, 1.0, 0.67];

  const discs: Disc[] = [];
  for (let i = 0; i < count; i++) {
    let x = rng() * width;
    let y = rng() * height;
    if (opts.maxRadiusNorm !== undefined) {
      const a = rng() * 2 * Math.PI;
      const rho = rng() * opts.maxRadiusNorm * halfDiag;
      x = cx + Math.cos(a) * rho;
      y = cy + Math.sin(a) * rho;
    }
    const r = 14 + rng() * 26;
    if (opts.oppositePolarity) {
      // Red/blue go UP inside the disc while Green goes DOWN!
      discs.push({
        x,
        y,
        r,
        rgbIn: [0.65, 0.12, 0.60],
        rgbOut: [0.18, 0.52, 0.20],
      });
    } else {
      const dark = 0.06 + rng() * 0.12;
      const bright = 0.42 + rng() * 0.30;
      const tintR = 0.85 + rng() * 0.3;
      const tintB = 0.85 + rng() * 0.3;
      discs.push({
        x,
        y,
        r,
        rgbIn: [bright * tintR, bright, bright * tintB],
        rgbOut: [dark, dark, dark],
      });
    }
  }

  // Spatial grid acceleration so rendering a 1600×1080 mosaic takes ~15 ms
  const cell = 64;
  const gw = Math.ceil(width / cell);
  const gh = Math.ceil(height / cell);
  const buckets: Disc[][] = Array.from({ length: gw * gh }, () => []);
  for (const d of discs) {
    const reach = d.r + blur * 4;
    const x0 = Math.max(0, Math.floor((d.x - reach) / cell));
    const x1 = Math.min(gw - 1, Math.floor((d.x + reach) / cell));
    const y0 = Math.max(0, Math.floor((d.y - reach) / cell));
    const y1 = Math.min(gh - 1, Math.floor((d.y + reach) / cell));
    for (let gy = y0; gy <= y1; gy++) {
      for (let gx = x0; gx <= x1; gx++) buckets[gy * gw + gx].push(d);
    }
  }

  const baseBg: [number, number, number] = opts.oppositePolarity ? [0.18, 0.52, 0.20] : [0.22, 0.22, 0.22];

  return (x: number, y: number, c: number): number => {
    if (opts.addSunClip && Math.hypot(x - width * 0.82, y - height * 0.18) < 45) {
      return 1.0; // Blown clipped highlight
    }
    const gx = Math.min(gw - 1, Math.max(0, Math.floor(x / cell)));
    const gy = Math.min(gh - 1, Math.max(0, Math.floor(y / cell)));
    const list = buckets[gy * gw + gx];
    let val = baseBg[c];
    for (let i = 0; i < list.length; i++) {
      const d = list[i];
      const dist = Math.hypot(x - d.x, y - d.y);
      const edge = (d.r - dist) / blur;
      if (edge <= -4) continue;
      const alpha = edge >= 4 ? 1 : 0.5 * (1 + Math.tanh(edge));
      val = (1 - alpha) * val + alpha * d.rgbIn[c];
    }
    return Math.min(1, Math.max(0, val * wbRaw[c]));
  };
}

function renderSyntheticMosaic(opts: {
  width: number;
  height: number;
  pattern: readonly (readonly number[])[];
  period: number;
  caRed: ((rho: number) => number) | null;
  caBlue: ((rho: number) => number) | null;
  scene: (x: number, y: number, c: number) => number;
  centre?: [number, number];
  halfDiagPx?: number;
  noiseStd?: number;
  seed?: number;
}): Float32Array {
  const { width, height, pattern, period, caRed, caBlue, scene } = opts;
  const cx = opts.centre ? opts.centre[0] : width / 2;
  const cy = opts.centre ? opts.centre[1] : height / 2;
  const halfDiagPx = opts.halfDiagPx ?? Math.hypot(width, height) / 2;
  const noiseStd = opts.noiseStd ?? 0;
  const rng = mulberry32(opts.seed ?? 99);
  const curves = [caRed, null, caBlue];

  const out = new Float32Array(width * height);
  for (let y = 0; y < height; y++) {
    const patY = y % period;
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const c = pattern[patY][x % period];
      const [sx, sy] = sensorToScene(x + 0.5, y + 0.5, cx, cy, halfDiagPx, curves[c]);
      let v = scene(sx, sy, c);
      if (noiseStd > 0) v += randn(rng) * noiseStd;
      out[row + x] = Math.min(1, Math.max(0, v));
    }
  }
  return out;
}

function maxCurveErrorPx(
  est: ((rho: number) => number) | null,
  truth: ((rho: number) => number) | null,
  halfDiagPx: number,
): number {
  expect(est).not.toBeNull();
  let worst = 0;
  for (let i = 0; i <= 20; i++) {
    const rho = i / 20;
    const mEst = est!(rho);
    const mTrue = truth ? truth(rho) : 1;
    const errPx = Math.abs((mEst - mTrue) * rho * halfDiagPx);
    if (errPx > worst) worst = errPx;
  }
  return worst;
}

describe('estimateRawCa — synthetic ground-truth recovery', () => {
  const W = 1536;
  const H = 1024;
  const halfDiag = Math.hypot(W, H) / 2; // ~923 px

  // Lensfun poly3 TCA curve with large corner shifts (-3.6 px R, +4.6 px B)
  const caRedPoly3 = (rho: number) => 1 + (-2.8 - 1.2 * rho + 0.4 * rho * rho) / halfDiag;
  const caBluePoly3 = (rho: number) => 1 + (3.2 + 1.9 * rho - 0.5 * rho * rho) / halfDiag;

  for (const [name, pattern, period] of [
    ['Bayer 2×2', BAYER_PATTERN, 2],
    ['X-Trans 6×6', XTRANS_PATTERN, 6],
  ] as const) {
    it(`recovers large poly3 corner CA to < 0.12 px on ${name} without white balance`, () => {
      const scene = makeDiscScene(W, H, { seed: 7 });
      const data = renderSyntheticMosaic({
        width: W, height: H, pattern, period,
        caRed: caRedPoly3, caBlue: caBluePoly3, scene,
      });

      const fit = estimateRawCa({ data, width: W, height: H, pattern, period });
      expect(fit).not.toBeNull();
      const est = autoCaCurves(fit);
      expect(maxCurveErrorPx(est.caRed, caRedPoly3, halfDiag)).toBeLessThan(0.12);
      expect(maxCurveErrorPx(est.caBlue, caBluePoly3, halfDiag)).toBeLessThan(0.12);
    });

    it(`approximates Fuji piecewise-linear knot tables (XT3) within spline floor on ${name}`, () => {
      // Fuji's K9 spline has a piecewise-linear kink at ρ=0.3535 (3-term polynomial floor ≈ 0.18 px)
      const xt3Curves = fujiCurves(parseFujiTables(XT3)!);
      const scaleFactor = 3749 / halfDiag;
      const caRedXt3 = (rho: number) => 1 + (xt3Curves.caRed!(rho) - 1) * scaleFactor * 0.8;
      const caBlueXt3 = (rho: number) => 1 + (xt3Curves.caBlue!(rho) - 1) * scaleFactor * 0.8;
      const scene = makeDiscScene(W, H, { seed: 11 });
      const data = renderSyntheticMosaic({
        width: W, height: H, pattern, period,
        caRed: caRedXt3, caBlue: caBlueXt3, scene,
      });

      const fit = estimateRawCa({ data, width: W, height: H, pattern, period });
      expect(fit).not.toBeNull();
      const est = autoCaCurves(fit);
      expect(maxCurveErrorPx(est.caRed, caRedXt3, halfDiag)).toBeLessThan(0.28);
      expect(maxCurveErrorPx(est.caBlue, caBlueXt3, halfDiag)).toBeLessThan(0.32);
    });

    it(`recovers non-monotonic zonal CA (zero-crossing mid-to-corner) on ${name}`, () => {
      // Like XF16-80mm / X100VI: Red peaks mid-frame (+2.2 px) then bends down (+0.4 px);
      // Blue goes negative (-0.9 px at ρ=0.5) then crosses zero to +2.4 px at ρ=1.0!
      const caRedZonal = (rho: number) => 1 + (6.5 - 6.1 * rho * rho) / halfDiag;
      const caBlueZonal = (rho: number) => 1 + (-3.4 + 5.8 * rho * rho) / halfDiag;
      const scene = makeDiscScene(W, H, { seed: 19, count: 160 });
      const data = renderSyntheticMosaic({
        width: W, height: H, pattern, period,
        caRed: caRedZonal, caBlue: caBlueZonal, scene,
      });

      const fit = estimateRawCa({ data, width: W, height: H, pattern, period });
      expect(fit).not.toBeNull();
      const est = autoCaCurves(fit);
      expect(maxCurveErrorPx(est.caRed, caRedZonal, halfDiag)).toBeLessThan(0.15);
      expect(maxCurveErrorPx(est.caBlue, caBlueZonal, halfDiag)).toBeLessThan(0.15);
    });
  }

  it('works identically via u16 + normalizationLut with padTop/padLeft and shifted optical centre', () => {
    const padTop = 3;
    const padLeft = 5;
    const centre: [number, number] = [W / 2 + 42, H / 2 - 31];
    const xe1Curves = fujiCurves(parseFujiTables(XE1)!);
    const caRed = (rho: number) => 1 + (xe1Curves.caRed!(rho) - 1) * (2942 / halfDiag);
    const caBlue = (rho: number) => 1 + (xe1Curves.caBlue!(rho) - 1) * (2942 / halfDiag);

    const scene = makeDiscScene(W, H, { seed: 31, count: 150 });
    const visFloat = renderSyntheticMosaic({
      width: W, height: H, pattern: XTRANS_PATTERN, period: 6,
      caRed, caBlue, scene, centre, halfDiagPx: halfDiag,
    });

    // Pack into padded u16 with per-channel black & white levels
    const black = new Uint16Array([1024, 1024, 1024]);
    const white = new Uint16Array([15800, 16200, 16000]);
    const lut = normalizationLut(black, white);
    const stride = W + padLeft;
    const totalH = H + padTop;
    const u16 = new Uint16Array(stride * totalH);

    for (let vy = 0; vy < H; vy++) {
      const py = vy + padTop;
      for (let vx = 0; vx < W; vx++) {
        const px = vx + padLeft;
        const c = XTRANS_PATTERN[py % 6][px % 6];
        // Note: renderSyntheticMosaic used pattern[vy%6][vx%6]; re-sample scene at padded CFA phase!
        const [sx, sy] = sensorToScene(vx + 0.5, vy + 0.5, centre[0], centre[1], halfDiag, [caRed, null, caBlue][c]);
        const normVal = scene(sx, sy, c);
        u16[py * stride + px] = Math.round(black[c] + normVal * (white[c] - black[c]));
      }
    }
    void visFloat;

    const fit = estimateRawCa({
      data: u16,
      lut,
      width: stride,
      height: totalH,
      padTop,
      padLeft,
      visibleWidth: W,
      visibleHeight: H,
      pattern: XTRANS_PATTERN,
      period: 6,
      centre,
      halfDiagPx: halfDiag,
    });
    expect(fit).not.toBeNull();
    const est = autoCaCurves(fit);
    expect(maxCurveErrorPx(est.caRed, caRed, halfDiag)).toBeLessThan(0.18);
    expect(maxCurveErrorPx(est.caBlue, caBlue, halfDiag)).toBeLessThan(0.18);
  });
});

describe('estimateRawCa — adversarial & abstention stress cases', () => {
  const W = 1440;
  const H = 960;
  const halfDiag = Math.hypot(W, H) / 2;

  it('locks onto true optical shift even when R/B and G step in opposite directions across chromatic edges', () => {
    const caRed = () => 1 + 2.6 / halfDiag;
    const caBlue = () => 1 - 3.1 / halfDiag;
    const scene = makeDiscScene(W, H, { seed: 55, oppositePolarity: true, count: 150 });
    const data = renderSyntheticMosaic({
      width: W, height: H, pattern: XTRANS_PATTERN, period: 6,
      caRed, caBlue, scene,
    });

    const fit = estimateRawCa({ data, width: W, height: H, pattern: XTRANS_PATTERN, period: 6 });
    expect(fit).not.toBeNull();
    const est = autoCaCurves(fit);
    expect(maxCurveErrorPx(est.caRed, caRed, halfDiag)).toBeLessThan(0.18);
    expect(maxCurveErrorPx(est.caBlue, caBlue, halfDiag)).toBeLessThan(0.18);
  });

  it('tolerates sensor noise and blown clipped highlights without bias', () => {
    const caRed = () => 1 - 2.2 / halfDiag;
    const caBlue = () => 1 + 2.8 / halfDiag;
    const scene = makeDiscScene(W, H, { seed: 88, addSunClip: true, count: 150 });
    const data = renderSyntheticMosaic({
      width: W, height: H, pattern: BAYER_PATTERN, period: 2,
      caRed, caBlue, scene, noiseStd: 0.008,
    });

    const fit = estimateRawCa({ data, width: W, height: H, pattern: BAYER_PATTERN, period: 2 });
    expect(fit).not.toBeNull();
    const est = autoCaCurves(fit);
    expect(maxCurveErrorPx(est.caRed, caRed, halfDiag)).toBeLessThan(0.22);
    expect(maxCurveErrorPx(est.caBlue, caBlue, halfDiag)).toBeLessThan(0.22);
  });

  it('abstains (returns null) on flat / noisy / featureless frames', () => {
    const rng = mulberry32(123);
    const flat = new Float32Array(W * H);
    for (let i = 0; i < flat.length; i++) flat[i] = 0.2 + randn(rng) * 0.01;

    expect(estimateRawCa({ data: flat, width: W, height: H, pattern: XTRANS_PATTERN, period: 6 })).toBeNull();
    expect(estimateRawCa({ data: flat, width: W, height: H, pattern: BAYER_PATTERN, period: 2 })).toBeNull();
  });

  it('abstains when sharp detail exists only in the dead centre (portrait bokeh outer frame)', () => {
    const caRed = () => 1 + 3.0 / halfDiag;
    const caBlue = () => 1 - 3.0 / halfDiag;
    const scene = makeDiscScene(W, H, { seed: 77, maxRadiusNorm: 0.25, count: 60 });
    const data = renderSyntheticMosaic({
      width: W, height: H, pattern: XTRANS_PATTERN, period: 6,
      caRed, caBlue, scene,
    });

    expect(estimateRawCa({ data, width: W, height: H, pattern: XTRANS_PATTERN, period: 6 })).toBeNull();
  });

  it('remains accurate on dark-exposed (-4 EV) RAWs and holds flat across empty outer sky', () => {
    const caRed = () => 1 - 2.5 / halfDiag;
    const caBlue = () => 1 + 3.2 / halfDiag;
    // Scene with sharp detail up to ρ = 0.68 (empty sky in outer corners) and 1/16 (-4 EV) exposure!
    const brightScene = makeDiscScene(W, H, { seed: 64, maxRadiusNorm: 0.68, count: 140 });
    const darkScene = (x: number, y: number, c: number) => brightScene(x, y, c) * (1 / 16);
    const data = renderSyntheticMosaic({
      width: W, height: H, pattern: XTRANS_PATTERN, period: 6,
      caRed, caBlue, scene: darkScene,
    });

    const fit = estimateRawCa({ data, width: W, height: H, pattern: XTRANS_PATTERN, period: 6 });
    expect(fit).not.toBeNull();
    const est = autoCaCurves(fit);
    expect(maxCurveErrorPx(est.caRed, caRed, halfDiag)).toBeLessThan(0.22);
    expect(maxCurveErrorPx(est.caBlue, caBlue, halfDiag)).toBeLessThan(0.22);
  });

  it('clamps curve evaluation beyond ρ = 1 so lens_table domain [0, 1.25] stays bounded', () => {
    const poly = [0.0005, 0.0008, 0.001, -0.0002, -0.0005, -0.001, 0.0015] as const;
    expect(evalAutoCaPoly(poly, 1.25)).toBeCloseTo(evalAutoCaPoly(poly, 1.0), 12);
    expect(evalAutoCaPoly(poly, -0.1)).toBeCloseTo(evalAutoCaPoly(poly, 0.0), 12);
  });
});
