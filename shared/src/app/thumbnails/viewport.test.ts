import { describe, expect, it } from 'vitest';
import { coverViewport } from './viewport';

describe('coverViewport', () => {
  it('covers a square box with a landscape image, centred', () => {
    expect(coverViewport({ width: 100, height: 100 }, { width: 600, height: 400 }, 'Normal', 1)).toEqual({
      width: 100, height: 100, dpr: 1, scale: 0.25, offsetX: -25, offsetY: 0, orientation: 'Normal',
    });
  });

  it('covers a 3:2 box with a Rotate90 image by its upright size', () => {
    // Upright, the 600×400 image is 400×600: filling 300 wide makes it 450 tall.
    expect(coverViewport({ width: 300, height: 200 }, { width: 600, height: 400 }, 'Rotate90', 1)).toEqual({
      width: 300, height: 200, dpr: 1, scale: 0.75, offsetX: 0, offsetY: -125, orientation: 'Rotate90',
    });
  });

  it('passes the device pixel ratio through', () => {
    expect(coverViewport({ width: 90, height: 60 }, { width: 600, height: 400 }, 'Normal', 2.5)).toMatchObject({
      dpr: 2.5, scale: 0.15, offsetX: 0, offsetY: 0,
    });
  });
});
