import { afterEach, describe, expect, it, vi } from 'vitest';
import { encodeThumbnailJpeg, orientedSize, srgbBytes } from './jpeg';

describe('srgbBytes', () => {
  it('applies the sRGB OETF and clamps', () => {
    const px = srgbBytes(new Float32Array([0, 1, 0.0031308, 0.5, -1, 2]), 2, 1);
    expect(Array.from(px)).toEqual([0, 255, 10, 255, 188, 0, 255, 255]);
  });
  it('stays within one level of the exact curve across the range', () => {
    const n = 4001;
    const values = Float32Array.from({ length: n * 3 }, (_, i) => Math.floor(i / 3) / (n - 1));
    const px = srgbBytes(values, n, 1);
    let worst = 0;
    for (let i = 0; i < n; i++) {
      const c = values[i * 3];
      const exact = Math.round((c <= 0.0031308 ? 12.92 * c : 1.055 * Math.pow(c, 1 / 2.4) - 0.055) * 255);
      worst = Math.max(worst, Math.abs(px[i * 4] - exact), Math.abs(px[i * 4 + 2] - exact));
    }
    expect(worst).toBeLessThanOrEqual(1);
  });
});

describe('orientedSize', () => {
  it.each([['Normal', 300, 200], ['Rotate90', 200, 300], ['Rotate180', 300, 200], ['Rotate270', 200, 300], ['Unknown', 300, 200]])(
    'orients %s', (o, w, h) => expect(orientedSize(300, 200, o)).toEqual({ width: w, height: h }));
});

describe('encodeThumbnailJpeg', () => {
  afterEach(() => vi.unstubAllGlobals());

  function stubCanvas() {
    const calls: { sizes: Array<[number, number]>; transform: number[] | null; blob: unknown } = {
      sizes: [], transform: null, blob: null,
    };
    const blob = new Blob(['x'], { type: 'image/jpeg' });
    class FakeCanvas {
      constructor(w: number, h: number) { calls.sizes.push([w, h]); }
      getContext() {
        return {
          setTransform: (...m: number[]) => { calls.transform = m; },
          drawImage: vi.fn(),
          putImageData: vi.fn(),
        };
      }
      convertToBlob(opts: unknown) { calls.blob = opts; return Promise.resolve(blob); }
    }
    vi.stubGlobal('OffscreenCanvas', FakeCanvas);
    vi.stubGlobal('ImageData', class { constructor(public data: Uint8ClampedArray, public width: number, public height: number) {} });
    return { calls, blob };
  }

  it('encodes portrait photos upright', async () => {
    const { calls, blob } = stubCanvas();
    const out = await encodeThumbnailJpeg(new Float32Array(3 * 6 * 4), 6, 4, 'Rotate90');
    expect(out).toBe(blob);
    // The first canvas is the output: height x width.
    expect(calls.sizes[0]).toEqual([4, 6]);
  });

  it.each([
    ['Normal', [1, 0, 0, 1, 0, 0]],
    ['Rotate90', [0, 1, -1, 0, 4, 0]],
    ['Rotate180', [-1, 0, 0, -1, 6, 4]],
    ['Rotate270', [0, -1, 1, 0, 0, 6]],
  ])('maps %s like the export rotation', async (o, m) => {
    const { calls } = stubCanvas();
    await encodeThumbnailJpeg(new Float32Array(3 * 6 * 4), 6, 4, o);
    expect(calls.transform).toEqual(m);
  });

  it('asks for a JPEG at the given quality', async () => {
    const { calls } = stubCanvas();
    await encodeThumbnailJpeg(new Float32Array(3), 1, 1, 'Normal');
    expect(calls.blob).toEqual({ type: 'image/jpeg', quality: 0.85 });
  });
});
