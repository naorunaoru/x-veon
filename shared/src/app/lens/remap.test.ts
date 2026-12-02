import { describe, expect, it } from 'vitest';
import { fromLibraryPhoto } from '@/app/store/photo';
import { lensPickKey } from '@/app/store/lens';
import { DEFAULT_LENS_EDIT } from '@/lib/lens/edit';
import { XT3 } from '@/lib/lens/fuji-fixtures';
import type { ProcessingMetadata, ProcessingResultMeta } from '@/lib/types';
import type { LensProfile } from '@/lib/lensfun-types';
import { fakePhoto } from '@/test/fake-host';
import { lensFrameFor, lensRemapForFile, resolvedLensFor, scaleLensFrame } from './remap';

const profile: LensProfile = {
  lensModel: 'XF35mmF2 R WR', mount: 'Fujifilm X', cropfactor: 1.5, calibCropfactor: 1.5, calibAspectRatio: 1.5,
  distortion: [{ model: 'poly3', focal: 35, k1: -0.01 }], tca: [],
  vignetting: [{ model: 'pa', focal: 35, aperture: 2, distance: 1000, k1: -0.3, k2: 0, k3: 0 }],
};

function resultOf(metadata: Partial<ProcessingMetadata>): ProcessingResultMeta {
  return {
    exportData: { width: 6384, height: 4182, xyzToCam: null, wbCoeffs: new Float32Array(3), camToXyz: new Float32Array(12), orientation: 'Normal' },
    metadata: { focalLength: 35, fNumber: 3.6, ...metadata } as ProcessingMetadata,
  };
}
const withResult = (metadata: Partial<ProcessingMetadata>) => ({ ...fromLibraryPhoto(fakePhoto()), result: resultOf(metadata) });
const file = withResult({ fujiCorrection: { ...XT3, centre: [3126, 2093] } });
const handPicked = { ...file.edit, lens: { ...DEFAULT_LENS_EDIT, source: { lensfun: { file: 'f', model: 'm' } } } };

describe('lensRemapForFile', () => {
  it('builds a remap for a photo with camera tables, centred on the camera frame', () => {
    const remap = lensRemapForFile(file, {})!;
    expect(remap.centre).toEqual([3126, 2093]); expect(remap.halfDiagPx).toBeCloseTo(3749, 0);
    expect(remap.scale).toBeLessThan(1);           // barrel
    expect([remap.width, remap.height]).toEqual([6384, 4182]);
  });
  it('is null before a result exists, and when every toggle is off', () => {
    expect(lensRemapForFile({ ...file, result: null }, {})).toBeNull();
    expect(lensRemapForFile({ ...file, edit: { ...file.edit, lens: { ...DEFAULT_LENS_EDIT, distortion: false, ca: false, vignetting: false } } }, {})).toBeNull();
  });
  it('reads a hand-picked profile from the picks map', () => {
    expect(lensRemapForFile({ ...file, edit: handPicked }, {})).toBeNull();
    expect(lensRemapForFile({ ...file, edit: handPicked }, { [lensPickKey('f', 'm')]: profile })).not.toBeNull();
  });
  it('is null when the automatic profile is the only source and it predates the calibration fields', () => {
    const { calibCropfactor: _, ...stale } = profile;
    const plain = withResult({});
    expect(lensRemapForFile({ ...plain, lensProfile: profile }, {})).not.toBeNull();
    expect(lensRemapForFile({ ...plain, lensProfile: stale as LensProfile }, {})).toBeNull();
  });
  it('centres on the texture when the photo carries no camera tables', () => {
    const remap = lensRemapForFile({ ...withResult({}), lensProfile: profile }, {})!;
    expect(remap.centre).toEqual([3192, 2091]); expect(remap.halfDiagPx).toBeCloseTo(Math.hypot(6384, 4182) / 2, 6);
  });
  it('collapses post-demosaic CA to null when bakedCa matches the resolved Auto CA source', () => {
    const autoCa = {
      red: [0, 0.0002, 0.0004, 0.0006, 0.0008, 0.001, 0.0012] as const,
      blue: [0, -0.0001, -0.0003, -0.0005, -0.0007, -0.0009, -0.0011] as const,
      inliersRed: 30,
      inliersBlue: 32,
    };
    // Bayer / non-Fuji file with only measured CA: zero post-demosaic remap needed in Auto + CA on
    const measuredOnly = withResult({ autoCa, bakedCa: 'measured' });
    expect(lensRemapForFile(measuredOnly, {})).toBeNull();

    // With Fuji distortion + baked measured CA: distortion stays active, but mR === mG === mB everywhere
    const fujiBaked = withResult({ fujiCorrection: { ...XT3, centre: [3126, 2093] }, autoCa, bakedCa: 'measured' });
    const remap = lensRemapForFile(fujiBaked, {})!;
    expect(remap).not.toBeNull();
    for (let i = 0; i < remap.table.length; i += 4) {
      expect(remap.table[i]).toBe(remap.table[i + 1]);
      expect(remap.table[i + 2]).toBe(remap.table[i + 1]);
    }
  });
  it('applies inverse or residual CA ratio live when toggling CA off or switching to Manual', () => {
    const autoCa = {
      red: [0, 0, 0, 0, 0, 0, 0.002] as const,
      blue: [0, 0, 0, 0, 0, 0, -0.002] as const,
      inliersRed: 25,
      inliersBlue: 25,
    };
    const baked = withResult({ autoCa, bakedCa: 'measured' });

    // Toggling CA off inverts the baked raw-CFA shift (1 / m_baked)
    const caOff = lensRemapForFile({
      ...baked,
      edit: { ...baked.edit, lens: { ...DEFAULT_LENS_EDIT, ca: false } },
    }, {})!;
    expect(caOff).not.toBeNull();
    const idxAt1 = Math.round((1.0 / 1.25) * 1023) * 4;
    expect(caOff.table[idxAt1]).toBeCloseTo(1 / 1.002, 4);
    expect(caOff.table[idxAt1 + 2]).toBeCloseTo(1 / 0.998, 4);

    // Switching to Manual applies m_manual / m_baked
    const halfDiag = Math.hypot(6384, 4182) / 2;
    const manualFile = {
      ...baked,
      edit: {
        ...baked.edit,
        lens: {
          ...DEFAULT_LENS_EDIT,
          source: 'manual' as const,
          manual: { ...DEFAULT_LENS_EDIT.manual, caRed: 3, caBlue: -3 },
        },
      },
    };
    const manualRemap = lensRemapForFile(manualFile, {})!;
    expect(manualRemap.table[idxAt1]).toBeCloseTo((1 + 3 / halfDiag) / 1.002, 4);
    expect(manualRemap.table[idxAt1 + 2]).toBeCloseTo((1 - 3 / halfDiag) / 0.998, 4);
  });
});

describe('resolvedLensFor', () => {
  it('is null before a result exists', () => {
    expect(resolvedLensFor({ ...file, result: null }, {})).toBeNull();
  });
  it('resolves per correction from the camera tables and the automatic profile', () => {
    expect(resolvedLensFor({ ...file, lensProfile: profile }, {})!.sources).toEqual({ distortion: 'camera', ca: 'camera', vignetting: 'lensfun' });
  });
  it('is manual-live when nothing matches', () => {
    expect(resolvedLensFor(withResult({}), {})).toMatchObject({ manualLive: true });
  });
  it('takes the focal length and f-number from the quick metadata when the result has none', () => {
    const two: LensProfile = { ...profile, distortion: [{ model: 'poly3', focal: 18, k1: -0.01 }, { model: 'poly3', focal: 55, k1: -0.02 }] };
    const bare = { ...withResult({ focalLength: 0, fNumber: 0 }), lensProfile: two };
    expect(resolvedLensFor(bare, {})!.sources.distortion).toBe('none');
    const quick = { ...bare, metadata: { camera: 'X-T3', lensModel: 'XF35mmF2 R WR', focalLength: 35, fNumber: 2 } };
    expect(resolvedLensFor(quick, {})!.sources).toMatchObject({ distortion: 'lensfun', vignetting: 'lensfun' });
  });
});

describe('lensFrameFor', () => {
  it('uses the texture size, the camera centre and the camera half-diagonal', () => {
    expect(lensFrameFor(file)).toEqual({ width: 6384, height: 4182, centre: [3126, 2093], halfDiagPx: expect.closeTo(3749, 0) });
  });
  it('leaves out what the photo does not carry', () => {
    expect(lensFrameFor(withResult({}))).toEqual({ width: 6384, height: 4182 });
    const noCentre = withResult({ fujiCorrection: { ...XT3, centre: null } });
    expect(lensFrameFor(noCentre)).toEqual({ width: 6384, height: 4182, halfDiagPx: expect.closeTo(3749, 0) });
    const unknownDiagonal = withResult({ fujiCorrection: { ...XT3, distortion: [0, ...XT3.distortion.slice(1)], centre: [1, 2] } });
    expect(lensFrameFor(unknownDiagonal)).toEqual({ width: 6384, height: 4182, centre: [1, 2] });
  });
  it('is null before a result exists', () => {
    expect(lensFrameFor({ ...file, result: null })).toBeNull();
  });
});

describe('scaleLensFrame', () => {
  it('scales a frame to a binned image', () => {
    const f = scaleLensFrame({ width: 6000, height: 4000, centre: [3010, 1995], halfDiagPx: 3600 },
      { factor: 6, originX: 2, originY: 1, width: 999, height: 666 });
    expect(f).toEqual({ width: 999, height: 666, centre: [3008 / 6, 1994 / 6], halfDiagPx: 600 });
  });
  it('derives centre and half-diagonal when the frame has none', () => {
    const f = scaleLensFrame({ width: 6000, height: 4000 }, { factor: 6, originX: 2, originY: 1, width: 999, height: 666 });
    expect(f.centre).toEqual([2998 / 6, 1999 / 6]);
    expect(f.halfDiagPx).toBeCloseTo(Math.hypot(6000, 4000) / 12, 9);
  });
});

describe('lensRemapForFile at reduced size', () => {
  it('builds the same correction for a binned image as for the full one', () => {
    const { width, height } = file.result!.exportData;
    const full = lensRemapForFile(file, {})!;
    const small = lensRemapForFile(file, {}, { factor: 6, originX: 0, originY: 0, width: Math.floor(width / 6), height: Math.floor(height / 6) })!;
    expect(small.halfDiagPx).toBeCloseTo(full.halfDiagPx / 6, 6);
    expect(small.scale).toBeCloseTo(full.scale, 3);
    for (let i = 0; i < full.table.length; i++) expect(small.table[i]).toBeCloseTo(full.table[i], 4);
  });
});
