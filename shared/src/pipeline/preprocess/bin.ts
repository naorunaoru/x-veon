import type { PreparedCfa } from '../types';
import { NORM_LUT_SIZE } from './preprocessor';

/** Raw photosites per thumbnail pixel along each axis. */
export const THUMBNAIL_BIN = 6;

/** A binned thumbnail source: HWC RGB floats, normalised like the demosaic input. */
export interface BinnedRgb {
  rgb: Float32Array;
  width: number;
  height: number;
  factor: number;
  /** First bin's top-left, in visible-image pixels. */
  originX: number;
  originY: number;
}

/**
 * First padded (row, col) inside the visible image at the centred phase: for X-Trans every
 * 3×3 cell is a green 5-cross (row ≡ 2, col ≡ 1 mod 3); for Bayer a whole 2×2 quad (even, even).
 */
export function binOrigin(
  prepared: Pick<PreparedCfa, 'padTop' | 'padLeft' | 'cfa'>,
): { row: number; col: number } {
  const { padTop, padLeft, cfa } = prepared;
  const [rowPhase, colPhase, mod] = cfa.period === 6 ? [2, 1, 3] : [0, 0, cfa.period];
  const first = (from: number, phase: number) => from + ((phase - (from % mod) + mod) % mod);
  return { row: first(padTop, rowPhase), col: first(padLeft, colPhase) };
}

/**
 * Bin the prepared CFA `factor`×`factor`: each output channel is the mean of that colour's
 * normalised photosites in the block, or their max when any reaches `clipNorm` (so clipped
 * highlights stay recoverable downstream). Only the visible image is read.
 */
export function binCfa(
  prepared: PreparedCfa,
  clipNorm: readonly [number, number, number],
  factor = THUMBNAIL_BIN,
): BinnedRgb {
  const { data, width: stride, padTop, padLeft, visibleWidth, visibleHeight, cfa, lut } = prepared;
  const { row: row0, col: col0 } = binOrigin(prepared);
  const width = Math.max(0, Math.floor((padLeft + visibleWidth - col0) / factor));
  const height = Math.max(0, Math.floor((padTop + visibleHeight - row0) / factor));
  const rgb = new Float32Array(width * height * 3);

  // Per pattern row, each block column's colour; identical for every block row.
  const { pattern, period } = cfa;
  const span = width * factor;
  const colours: Uint8Array[] = [];
  for (let py = 0; py < period; py++) {
    const row = new Uint8Array(span);
    for (let i = 0; i < span; i++) row[i] = pattern[py][(col0 + i) % period];
    colours.push(row);
  }

  const clip0 = clipNorm[0], clip1 = clipNorm[1], clip2 = clipNorm[2];
  const lut1 = NORM_LUT_SIZE, lut2 = 2 * NORM_LUT_SIZE;
  let o = 0;
  for (let by = 0; by < height; by++) {
    const y0 = row0 + by * factor;
    for (let bx = 0; bx < width; bx++) {
      const i0 = bx * factor;
      let s0 = 0, s1 = 0, s2 = 0, n0 = 0, n1 = 0, n2 = 0;
      let m0 = -Infinity, m1 = -Infinity, m2 = -Infinity;
      for (let y = y0; y < y0 + factor; y++) {
        const cols = colours[y % period];
        const rowOff = y * stride + col0;
        for (let i = i0; i < i0 + factor; i++) {
          const c = cols[i];
          if (c === 1) {
            const v = lut[lut1 + data[rowOff + i]];
            s1 += v; n1++;
            if (v > m1) m1 = v;
          } else if (c === 0) {
            const v = lut[data[rowOff + i]];
            s0 += v; n0++;
            if (v > m0) m0 = v;
          } else {
            const v = lut[lut2 + data[rowOff + i]];
            s2 += v; n2++;
            if (v > m2) m2 = v;
          }
        }
      }
      rgb[o++] = n0 === 0 ? 0 : m0 >= clip0 ? m0 : s0 / n0;
      rgb[o++] = n1 === 0 ? 0 : m1 >= clip1 ? m1 : s1 / n1;
      rgb[o++] = n2 === 0 ? 0 : m2 >= clip2 ? m2 : s2 / n2;
    }
  }
  return { rgb, width, height, factor, originX: col0 - padLeft, originY: row0 - padTop };
}
