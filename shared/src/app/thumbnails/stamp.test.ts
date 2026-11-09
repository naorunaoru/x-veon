import { describe, expect, it } from 'vitest';
import { effectiveLensEdit } from '@/lib/lens/edit';
import type { PhotoEdit } from '@/host/library';
import type { LensProfile } from '@/lib/lensfun-types';
import { THUMBNAIL_RENDER_VERSION, thumbnailStamp, type StampInput } from './stamp';

const profile: LensProfile = {
  lensModel: 'XF35mmF1.4 R', mount: 'Fujifilm X', cropfactor: 1.5, calibCropfactor: 1.5, calibAspectRatio: 1.5,
  distortion: [{ model: 'ptlens', focal: 35, a: 0, b: -0.01, c: 0 }],
  tca: [], vignetting: [],
};
const otherProfile: LensProfile = { ...profile, cropfactor: 1.6 };

const defaultEdit: PhotoEdit = {
  version: 1, lookPreset: 'default', openDrtOverrides: {}, preProcessOverrides: {}, demosaicMethod: null, model: null,
};

const base: StampInput = {
  edit: defaultEdit,
  lensProfile: profile,
  lensMatched: true,
  metadata: { camera: 'X-T2', lensModel: 'XF35mmF1.4 R', focalLength: 35, fNumber: 1.4 },
};
const withEdit = (patch: Partial<PhotoEdit>): StampInput => ({ ...base, edit: { ...base.edit, ...patch } });

describe('thumbnailStamp', () => {
  it('is 16 lowercase hex characters and stable', () => {
    expect(thumbnailStamp(base)).toMatch(/^[0-9a-f]{16}$/);
    expect(thumbnailStamp(base)).toBe(thumbnailStamp(structuredClone(base)));
  });
  it('ignores override key order', () => {
    const a = withEdit({ openDrtOverrides: { tn_con: 1.2, tn_sh: 0.3 } });
    const b = withEdit({ openDrtOverrides: { tn_sh: 0.3, tn_con: 1.2 } });
    expect(thumbnailStamp(a)).toBe(thumbnailStamp(b));
  });
  it.each([
    ['look', withEdit({ lookPreset: 'flat' })],
    ['an OpenDRT override', withEdit({ openDrtOverrides: { tn_con: 1.3 } })],
    ['exposure', withEdit({ preProcessOverrides: { exposure: 0.5 } })],
    ['a lens toggle', withEdit({ lens: { ...effectiveLensEdit(base.edit), distortion: false } })],
    ['the matched profile', { ...base, lensProfile: otherProfile }],
  ])('changes with %s', (_, changed) => expect(thumbnailStamp(changed)).not.toBe(thumbnailStamp(base)));
  it('does not change with the demosaic method or model', () => {
    expect(thumbnailStamp(withEdit({ demosaicMethod: 'dht', model: null }))).toBe(thumbnailStamp(base));
  });
  it('is null while a lens match is pending', () => {
    expect(thumbnailStamp({ ...base, lensMatched: false })).toBeNull();
  });
  it('exists without a lens model even when unmatched', () => {
    expect(thumbnailStamp({ ...base, lensMatched: false, metadata: { ...base.metadata!, lensModel: '' } })).not.toBeNull();
  });
  it('changes with the render version', () => {
    expect(thumbnailStamp(base, THUMBNAIL_RENDER_VERSION + 1)).not.toBe(thumbnailStamp(base, THUMBNAIL_RENDER_VERSION));
  });
});
