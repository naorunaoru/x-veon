import { describe, it, expect } from 'vitest';
import { binCfa, binOrigin, THUMBNAIL_BIN } from './bin';
import { NORM_LUT_SIZE } from './preprocessor';
import { XTRANS_PATTERN, BAYER_PATTERN } from '../constants';
import type { CfaInfo, PreparedCfa } from '../types';

const xtransInfo = { cfaType: 'xtrans', pattern: XTRANS_PATTERN, period: 6, dy: 0, dx: 0 } as CfaInfo;
const bayerInfo = { cfaType: 'bayer', pattern: BAYER_PATTERN, period: 2, dy: 0, dx: 0 } as CfaInfo;

interface Opts {
  r: number; g: number; b: number;
  visible: [number, number];
  padTop?: number; padLeft?: number;
  padValue?: number;
  bayer?: boolean;
}

/** Visible photosites hold their colour's value; padding holds `padValue`. lut maps v → v / 1000. */
function uniformPrepared(o: Opts): PreparedCfa {
  const cfa = o.bayer ? bayerInfo : xtransInfo;
  const padTop = o.padTop ?? 0, padLeft = o.padLeft ?? 0;
  const [vw, vh] = o.visible;
  const width = padLeft + vw + 5, height = padTop + vh + 5;
  const data = new Uint16Array(width * height).fill(o.padValue ?? 65535);
  const values = [o.r, o.g, o.b];
  for (let y = padTop; y < padTop + vh; y++) {
    for (let x = padLeft; x < padLeft + vw; x++) {
      data[y * width + x] = values[cfa.pattern[y % cfa.period][x % cfa.period]];
    }
  }
  const lut = new Float32Array(3 * NORM_LUT_SIZE);
  for (let c = 0; c < 3; c++) for (let v = 0; v < NORM_LUT_SIZE; v++) lut[c * NORM_LUT_SIZE + v] = v / 1000;
  return {
    data, width, height, padTop, padLeft, visibleWidth: vw, visibleHeight: vh, cfa,
    whiteLevels: new Uint16Array(4), lut,
  };
}

const CLIP: [number, number, number] = [0.96, 0.96, 0.96];

describe('binOrigin', () => {
  it('puts a green 5-cross in every 3×3 X-Trans cell from the origin', () => {
    const { row, col } = binOrigin({ padTop: 0, padLeft: 0, cfa: xtransInfo });
    expect([row % 3, col % 3]).toEqual([2, 1]);
    for (const [dy, dx] of [[0, 0], [0, 3], [3, 0], [3, 3]]) {
      const at = (y: number, x: number) => XTRANS_PATTERN[(row + dy + y) % 6][(col + dx + x) % 6];
      expect([at(0, 0), at(0, 2), at(1, 1), at(2, 0), at(2, 2)]).toEqual([1, 1, 1, 1, 1]);
    }
  });
  it('is the first phase-matching row and column inside the visible image', () => {
    expect(binOrigin({ padTop: 3, padLeft: 4, cfa: xtransInfo })).toEqual({ row: 5, col: 4 });
  });
  it('is even-aligned for Bayer', () => {
    expect(binOrigin({ padTop: 3, padLeft: 5, cfa: bayerInfo })).toEqual({ row: 4, col: 6 });
    expect(binOrigin({ padTop: 0, padLeft: 0, cfa: bayerInfo })).toEqual({ row: 0, col: 0 });
  });
});

describe('binCfa', () => {
  it('has factor 6', () => expect(THUMBNAIL_BIN).toBe(6));

  it('averages each colour over the block', () => {
    const out = binCfa(uniformPrepared({ r: 100, g: 200, b: 300, visible: [60, 36] }), CLIP);
    expect(out.factor).toBe(6);
    [0.1, 0.2, 0.3].forEach((v, i) => expect(out.rgb[i]).toBeCloseTo(v, 6));
  });

  it('sizes the output from the origin and visible area', () => {
    const p = uniformPrepared({ r: 1, g: 1, b: 1, visible: [62, 40], padTop: 3, padLeft: 4 });
    const out = binCfa(p, CLIP);
    const { row, col } = binOrigin(p);
    expect([out.originX, out.originY]).toEqual([col - 4, row - 3]);
    expect([out.width, out.height]).toEqual([Math.floor((4 + 62 - col) / 6), Math.floor((3 + 40 - row) / 6)]);
    expect(out.rgb.length).toBe(out.width * out.height * 3);
  });

  it('takes the max of a colour with a clipped photosite', () => {
    const p = uniformPrepared({ r: 100, g: 200, b: 300, visible: [36, 36] });
    const { row, col } = binOrigin(p);
    let done = false;
    for (let y = row; y < row + 6 && !done; y++) {
      for (let x = col; x < col + 6 && !done; x++) {
        if (p.cfa.pattern[y % 6][x % 6] === 0) { p.data[y * p.width + x] = 990; done = true; }
      }
    }
    const out = binCfa(p, CLIP);
    expect(out.rgb[0]).toBeCloseTo(0.99, 6);
    expect(out.rgb[1]).toBeCloseTo(0.2, 6);
    expect(out.rgb[2]).toBeCloseTo(0.3, 6);
    // the neighbouring bin is untouched
    expect(out.rgb[3]).toBeCloseTo(0.1, 6);
  });

  it('never reads padding', () => {
    const a = uniformPrepared({ r: 100, g: 200, b: 300, visible: [50, 41], padTop: 3, padLeft: 4 });
    const b = uniformPrepared({ r: 100, g: 200, b: 300, visible: [50, 41], padTop: 3, padLeft: 4, padValue: 0 });
    const outA = binCfa(a, CLIP), outB = binCfa(b, CLIP);
    expect(outA.rgb).toEqual(outB.rgb);
    for (let i = 0; i < outA.rgb.length; i += 3) {
      [0.1, 0.2, 0.3].forEach((v, k) => expect(outA.rgb[i + k]).toBeCloseTo(v, 6));
    }
  });

  it('uses even-aligned 2×2 quads for Bayer', () => {
    const p = uniformPrepared({ r: 100, g: 200, b: 300, visible: [30, 20], padTop: 1, padLeft: 1, bayer: true });
    const out = binCfa(p, CLIP);
    const { row, col } = binOrigin(p);
    expect([row % 2, col % 2]).toEqual([0, 0]);
    expect([out.width, out.height]).toEqual([Math.floor((1 + 30 - col) / 6), Math.floor((1 + 20 - row) / 6)]);
    for (let i = 0; i < out.rgb.length; i += 3) {
      [0.1, 0.2, 0.3].forEach((v, k) => expect(out.rgb[i + k]).toBeCloseTo(v, 6));
    }
  });
});

describe.skipIf(!process.env.BENCH)('binCfa timing', () => {
  it('bins a 6032×4032 CFA', () => {
    const p = uniformPrepared({ r: 100, g: 200, b: 300, visible: [6032, 4032] });
    binCfa(p, CLIP);
    const t0 = performance.now();
    binCfa(p, CLIP);
    console.log(`binCfa 6032x4032: ${(performance.now() - t0).toFixed(1)} ms`);
  });
});
