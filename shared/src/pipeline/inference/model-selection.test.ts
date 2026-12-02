import { describe, expect, it } from 'vitest';
import { resolveModel } from './model-selection';

const unifiedManifest = {
  unified_w18_base: { source_sha256: 'us', base_width: 18 },
  unified_w32_base: { source_sha256: 'um', base_width: 32 },
};

describe('per-photo model selection', () => {
  it('resolves unified S/M models for both X-Trans and Bayer sensors', () => {
    expect(resolveModel(unifiedManifest, 'xtrans', null, 'S')).toEqual({
      key: 'unified_w18_base',
      model: { size: 'S', sha256: 'us' },
      note: null,
    });
    expect(resolveModel(unifiedManifest, 'bayer', null, 'S')).toEqual({
      key: 'unified_w18_base',
      model: { size: 'S', sha256: 'us' },
      note: null,
    });
    expect(resolveModel(unifiedManifest, 'bayer', { size: 'S', sha256: 'us' }, 'M')).toEqual({
      key: 'unified_w18_base',
      model: { size: 'S', sha256: 'us' },
      note: null,
    });
  });

  it('falls back to the recorded size, then default size, and explains a legacy v7 hash mismatch', () => {
    expect(resolveModel(unifiedManifest, 'xtrans', { size: 'S', sha256: 'legacy-v7' }, 'M')).toMatchObject({
      key: 'unified_w18_base',
      model: { size: 'S', sha256: 'us' },
      note: expect.stringContaining('different model'),
    });
    expect(resolveModel(unifiedManifest, 'xtrans', { size: 'L', sha256: 'legacy-v7' }, 'M')).toMatchObject({
      key: 'unified_w32_base',
      note: expect.stringContaining('different model'),
    });
  });

  it('supports sensor-specific overrides without cross-matching the wrong sensor', () => {
    const mixed = {
      unified_w18_base: { source_sha256: 'us', base_width: 18 },
      bayer_w18_base: { source_sha256: 'bs', base_width: 18 },
    };
    expect(resolveModel(mixed, 'bayer', null, 'S').key).toBe('bayer_w18_base');
    expect(resolveModel(mixed, 'xtrans', { size: 'S', sha256: 'bs' }, 'S')).toMatchObject({
      key: 'unified_w18_base',
      note: expect.stringContaining('different model'),
    });
  });

  it('considers only base entries and fails clearly on missing models or missing hashes', () => {
    const withOther = { ...unifiedManifest, unified_w18_hl: { source_sha256: 'uh', base_width: 18 } };
    expect(resolveModel(withOther, 'xtrans', null, 'S').key).toBe('unified_w18_base');
    expect(resolveModel(withOther, 'xtrans', { size: 'S', sha256: 'uh' }, 'S')).toMatchObject({
      key: 'unified_w18_base',
      note: expect.stringContaining('different model'),
    });
    expect(() => resolveModel({ unified_w18_hl: { source_sha256: 'uh', base_width: 18 } }, 'xtrans', null, 'S')).toThrow(
      'No S model',
    );
    expect(() => resolveModel(unifiedManifest, 'bayer', null, 'L')).toThrow('No L model');
    expect(() => resolveModel({ unified_w18_base: { base_width: 18 } }, 'xtrans', null, 'S')).toThrow(
      'checkpoint hash',
    );
  });
});
