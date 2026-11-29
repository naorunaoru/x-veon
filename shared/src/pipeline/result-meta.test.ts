import { describe, expect, it, vi } from 'vitest';
vi.mock('./color-temperature', () => ({ estimateColorTemperature: () => ({ temp: 6500, tint: 3 }) }));
import { buildResultMeta, postprocessInputs } from './result-meta';
import type { RawMeta } from './types';

function rawMeta(extra: Partial<RawMeta> = {}): RawMeta {
  return {
    width: 6, height: 4, crops: new Uint16Array(4),
    whiteLevels: new Uint16Array([1000]), calibratedWhiteLevels: new Uint16Array([1000]), blackLevels: new Uint16Array(4),
    wbCoeffs: new Float32Array([2, 1, 1.5]), cfaStr: 'RGGB', cfaWidth: 2,
    xyzToCam: new Float32Array(9), camToXyz: new Float32Array(9),
    orientation: 'Rotate90', drGain: 1, make: 'Test', model: 'Camera',
    exposureBias: 0.3, lensModel: 'L', focalLength: 35, fNumber: 2, fujiLens: null,
    ...extra,
  };
}
const demosaic = { method: 'bilinear' as const, tileCount: 2, inferenceTime: 1.5, backend: 'thumbnail', cfaType: 'bayer' as const };

describe('postprocessInputs', () => {
  it('normalises white balance to green and scales the clips by it', () => {
    const { wb, clipsWb } = postprocessInputs(rawMeta({ xyzToCam: null as unknown as Float32Array }));
    expect(Array.from(wb)).toEqual([2, 1, 1.5]);
    expect(clipsWb[0]).toBeCloseTo(0.96 * 2);
    expect(clipsWb[1]).toBeCloseTo(0.96);
    expect(clipsWb[2]).toBeCloseTo(0.96 * 1.5);
  });
  it('has no colour matrix without xyzToCam, and builds one with it', () => {
    expect(postprocessInputs(rawMeta({ xyzToCam: null as unknown as Float32Array })).ccMatrix).toBeNull();
    expect(postprocessInputs(rawMeta({ xyzToCam: new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1]) })).ccMatrix).toBeInstanceOf(Float32Array);
  });
});

describe('buildResultMeta', () => {
  const wb = new Float32Array([2, 1, 1.5]);
  it('swaps the final dimensions for a quarter-turn orientation', () => {
    const { exportData, metadata } = buildResultMeta(rawMeta(), { width: 6, height: 4 }, wb, demosaic);
    expect([exportData.width, exportData.height]).toEqual([6, 4]);
    expect([metadata.width, metadata.height]).toEqual([4, 6]);
    expect(exportData.xyzToCam).toBeNull();
    expect(metadata).toMatchObject({ colorTemp: 6500, tint: 3, tileCount: 2, inferenceTime: 1.5, backend: 'thumbnail', cfaType: 'bayer', make: 'Test', lensModel: 'L' });
  });
  it('carries the camera lens tables, frame centre included', () => {
    const raw = rawMeta({ fujiLens: { distortion: [1, 2], ca: [3], vignetting: [4], frame: [4, 6, 1, 1, 2, 4] } });
    expect(buildResultMeta(raw, { width: 6, height: 4 }, wb, demosaic).metadata.fujiCorrection)
      .toEqual({ distortion: [1, 2], ca: [3], vignetting: [4], centre: [3, 2] });
  });
  it('omits fujiCorrection for a raw without tables', () => {
    expect(buildResultMeta(rawMeta(), { width: 6, height: 4 }, wb, demosaic).metadata.fujiCorrection).toBeUndefined();
  });
});
