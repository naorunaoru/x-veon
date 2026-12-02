import { describe, expect, it } from 'vitest';
import { BAYER_PATTERN, XTRANS_PATTERN } from '@/pipeline/constants';
import { buildCaRemapTable, correctRawCfaCpu, samePhaseCoord, splatRawCfaCpu } from './raw-ca-correct';

function flatten(pattern: readonly (readonly number[])[], period: number): Uint32Array {
  const out = new Uint32Array(period * period);
  for (let y = 0; y < period; y++) {
    for (let x = 0; x < period; x++) out[y * period + x] = pattern[y][x];
  }
  return out;
}

describe('buildCaRemapTable', () => {
  it('returns null when both curves are absent or everywhere 1', () => {
    expect(buildCaRemapTable({ caRed: null, caBlue: null }, [100, 100], 141)).toBeNull();
    expect(buildCaRemapTable({ caRed: () => 1, caBlue: () => 1 }, [100, 100], 141)).toBeNull();
  });

  it('builds a finite 2048-float table for non-trivial CA', () => {
    const remap = buildCaRemapTable({ caRed: () => 1.002, caBlue: () => 0.998 }, [200, 150], 250, [2, 1, 1.5])!;
    expect(remap).not.toBeNull();
    expect(remap.table).toHaveLength(2048);
    expect(remap.table[0]).toBeCloseTo(1.002, 6);
    expect(remap.table[1]).toBeCloseTo(0.998, 6);
    expect(remap.rawScale).toEqual([0.5, expect.closeTo(1 / 1.5, 6)]);
  });
});

describe('correctRawCfaCpu', () => {
  for (const [name, pattern2d, period] of [
    ['Bayer 2×2', BAYER_PATTERN, 2],
    ['X-Trans 6×6', XTRANS_PATTERN, 6],
  ] as const) {
    const pattern = flatten(pattern2d, period);

    it(`preserves Green photosites bit-for-bit and produces 0.000% ripple on uniform coloured patches (${name})`, () => {
      const W = 192;
      const H = 144;
      const levels = [0.41, 0.27, 0.63]; // saturated non-neutral colour
      const raw = new Float32Array(W * H);
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          const c = pattern2d[y % period][x % period];
          raw[y * W + x] = levels[c];
        }
      }

      // Continuous radial CA sweeping 0 → 4.5 px across the patch (fractional shifts everywhere)
      const halfDiag = Math.hypot(W, H) / 2;
      const remap = buildCaRemapTable(
        { caRed: (r) => 1 + (3.7 * r * 0 + 3.7) / halfDiag, caBlue: () => 1 - 4.4 / halfDiag },
        [W / 2, H / 2],
        halfDiag,
        [2.0, 1.0, 1.5],
      )!;

      const out = correctRawCfaCpu({
        raw, width: W, height: H, pattern, period, padTop: 0, padLeft: 0, remap,
      });

      for (let y = 8; y < H - 8; y++) {
        for (let x = 8; x < W - 8; x++) {
          const idx = y * W + x;
          const c = pattern2d[y % period][x % period];
          if (c === 1) {
            expect(out[idx]).toBe(raw[idx]); // exact bit-identity on Green
          } else {
            expect(Math.abs(out[idx] - levels[c])).toBeLessThan(1e-6);
          }
        }
      }
    });

    it(`aligns shifted high-contrast R & B edges onto Green to crisp 1-px accuracy (${name})`, () => {
      const W = 240;
      const H = 180;
      const cx = W / 2;
      const cy = H / 2;
      const halfDiag = Math.hypot(W, H) / 2;
      // Put a sharp vertical step edge at x = 200 (80 px right of centre), shifted by +3.4 px in R and -4.1 px in B
      const shiftAtEdgeR = 3.4;
      const shiftAtEdgeB = -4.1;
      const mR = 1 + shiftAtEdgeR / 80;
      const mB = 1 + shiftAtEdgeB / 80;

      const wbRaw = [0.52, 1.0, 0.66];
      const sceneAt = (sx: number, c: number) => {
        const alpha = 0.5 * (1 + Math.tanh((sx - 200) / 0.8));
        return (0.06 + 0.58 * alpha) * wbRaw[c];
      };

      const rawAberrated = new Float32Array(W * H);
      const rawIdeal = new Float32Array(W * H);
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          const c = pattern2d[y % period][x % period];
          const vx = x + 0.5 - cx;
          const m = c === 0 ? mR : c === 2 ? mB : 1;
          // Sensor pixel at vx receives scene ray vx / m
          const sx = cx + vx / m;
          rawAberrated[y * W + x] = sceneAt(sx, c);
          rawIdeal[y * W + x] = sceneAt(x + 0.5, c);
        }
      }

      const remap = buildCaRemapTable(
        { caRed: () => mR, caBlue: () => mB },
        [cx, cy],
        halfDiag,
        [1 / wbRaw[0], 1.0, 1 / wbRaw[2]],
      )!;
      const corrected = correctRawCfaCpu({
        raw: rawAberrated, width: W, height: H, pattern, period, padTop: 0, padLeft: 0, remap,
      });

      // Measure R/B RMSE across the edge zone x ∈ [192, 208], y ∈ [60, 120] before vs after
      let seBefore = 0;
      let seAfter = 0;
      let n = 0;
      for (let y = 60; y < 120; y++) {
        for (let x = 192; x <= 208; x++) {
          const c = pattern2d[y % period][x % period];
          if (c === 1) continue;
          const idx = y * W + x;
          const ideal = rawIdeal[idx];
          seBefore += (rawAberrated[idx] - ideal) ** 2;
          seAfter += (corrected[idx] - ideal) ** 2;
          n++;
        }
      }
      const rmseBefore = Math.sqrt(seBefore / n);
      const rmseAfter = Math.sqrt(seAfter / n);
      expect(rmseBefore).toBeGreaterThan(0.10);
      expect(rmseAfter).toBeLessThan(rmseBefore * 0.08); // >12× RMSE reduction right on the raw CFA!
    });
  }

  it('produces zero black-level bias on zero-mean dark read noise and never invents false clipping', () => {
    const W = 144;
    const H = 144;
    const pattern = flatten(XTRANS_PATTERN, 6);
    const halfDiag = Math.hypot(W, H) / 2;
    const remap = buildCaRemapTable({ caRed: () => 1.02, caBlue: () => 0.98 }, [72, 72], halfDiag)!;

    // Zero-mean signed read noise on a black frame
    const blackRaw = new Float32Array(W * H);
    let seed = 12345;
    for (let i = 0; i < blackRaw.length; i++) {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      blackRaw[i] = ((seed / 4294967296) - 0.5) * 0.004;
    }
    const blackOut = correctRawCfaCpu({
      raw: blackRaw, width: W, height: H, pattern, period: 6, padTop: 0, padLeft: 0, remap,
    });
    let mean = 0;
    for (let i = 0; i < blackOut.length; i++) mean += blackOut[i];
    expect(Math.abs(mean / blackOut.length)).toBeLessThan(1e-4);

    // Unclipped bright edge (max = 0.88 < 0.96 clip) must never exceed 0.94
    const brightRaw = new Float32Array(W * H);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        brightRaw[y * W + x] = x > 72 ? 0.88 : 0.05;
      }
    }
    const brightOut = correctRawCfaCpu({
      raw: brightRaw, width: W, height: H, pattern, period: 6, padTop: 0, padLeft: 0, remap,
    });
    for (let i = 0; i < brightOut.length; i++) {
      expect(brightOut[i]).toBeLessThanOrEqual(0.94 + 1e-6);
    }
  });

  it('matches full-frame output bit-for-bit when run on a horizontal strip with margin', () => {
    const W = 144;
    const H = 144;
    const pattern = flatten(XTRANS_PATTERN, 6);
    const halfDiag = Math.hypot(W, H) / 2;
    const remap = buildCaRemapTable({ caRed: () => 1.03, caBlue: () => 0.97 }, [72, 72], halfDiag)!;
    const fullRaw = new Float32Array(W * H);
    for (let i = 0; i < fullRaw.length; i++) fullRaw[i] = 0.1 + 0.6 * Math.sin(i * 0.17) ** 2;

    const fullOut = correctRawCfaCpu({
      raw: fullRaw, width: W, height: H, pattern, period: 6, padTop: 2, padLeft: 4, remap,
    });

    // Cut rows [36..108) with 12-row context [24..120)
    const stripStart = 24;
    const stripH = 96;
    const stripRaw = fullRaw.subarray(stripStart * W, (stripStart + stripH) * W);
    const stripOut = correctRawCfaCpu({
      raw: stripRaw, width: W, height: stripH, pattern, period: 6, padTop: 2, padLeft: 4, remap,
      stripStartRow: stripStart, outRowStart: 12, outRowEnd: 84,
    });

    for (let r = 12; r < 84; r++) {
      for (let x = 0; x < W; x++) {
        expect(stripOut[r * W + x]).toBeCloseTo(fullOut[(stripStart + r) * W + x], 6);
      }
    }
  });
});

describe('splatRawCfaCpu (v8 7-channel forward CA splatting)', () => {
  it('preserves exact CFA phase on negative and overhang coordinates via samePhaseCoord', () => {
    for (const period of [2, 6]) {
      for (const size of [12, 15, 29]) {
        for (let k = -18; k < size + 18; k++) {
          const mapped = samePhaseCoord(k, size, period);
          expect(mapped).toBeGreaterThanOrEqual(0);
          expect(mapped).toBeLessThan(size);
          expect(mapped % period).toBe(((k % period) + period) % period);
        }
      }
    }
  });

  for (const [name, pattern2d, period] of [
    ['Bayer 2×2', BAYER_PATTERN, 2],
    ['X-Trans 6×6', XTRANS_PATTERN, 6],
  ] as const) {
    const pattern = flatten(pattern2d, period);

    it(`maintains exact comb-free S_c / W_c = level_c across every pixel including corners (${name})`, () => {
      const W = 72;
      const H = 60;
      const levels = [0.38, 0.54, 0.29];
      const raw = new Float32Array(W * H);
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          raw[y * W + x] = levels[pattern2d[y % period][x % period]];
        }
      }

      const halfDiag = Math.hypot(W, H) / 2;
      const remap = buildCaRemapTable(
        { caRed: (r) => 1 + (3.6 * r) / halfDiag, caBlue: (r) => 1 - (4.1 * r) / halfDiag },
        [W / 2, H / 2],
        halfDiag,
      )!;

      // Include right/bottom overhang (tile 80×68 > 72×60) to verify overhang border safety
      const PS = 80;
      const out = splatRawCfaCpu({
        raw, width: W, height: H, pattern, period, padTop: 0, padLeft: 0,
        clips: [0.96, 0.96, 0.96], remap, tileX: 0, tileY: 0, patchSize: PS,
      });
      expect(out).toHaveLength(7 * PS * PS);

      const pp = PS * PS;
      for (let c = 0; c < 3; c++) {
        let activeCount = 0;
        for (let i = 0; i < pp; i++) {
          const w = out[(3 + c) * pp + i];
          const s = out[c * pp + i];
          if (w > 1e-5) {
            activeCount++;
            expect(Math.abs(s / w - levels[c])).toBeLessThan(1e-6);
          } else if (w === 0) {
            expect(s).toBe(0);
          } else {
            expect(Math.abs(s - w * levels[c])).toBeLessThan(1e-7);
          }
        }
        expect(activeCount).toBeGreaterThan(0);
      }
    });
  }
});
