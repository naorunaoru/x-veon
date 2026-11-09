import { beforeEach, describe, expect, it, vi } from 'vitest';
import { configFromPreset } from '@/renderer/grading/opendrt-params';
import type { GpuImage } from '@/lib/types';
import { defaultEdit } from '@/test/fake-host';

const renderer = vi.hoisted(() => ({
  setImage: vi.fn(), setLens: vi.fn(), readback: vi.fn(), dispose: vi.fn(),
}));
const createRenderer = vi.hoisted(() => vi.fn());
vi.mock('@/renderer', () => ({ createRenderer }));
const encode = vi.hoisted(() => vi.fn());
vi.mock('./jpeg', () => ({ encodeThumbnailJpeg: encode }));

import { renderThumbnailJpeg, thumbnailGrade } from './render';

const image = { texture: {}, width: 2, height: 1 } as unknown as GpuImage;

describe('thumbnailGrade', () => {
  it('drops sharpening but keeps the other overrides', () => {
    const { cfg } = thumbnailGrade({ lookPreset: 'default', openDrtOverrides: {}, preProcessOverrides: { sharpen_amount: 0.8, exposure: 0.5 } });
    expect(cfg.sharpen_amount).toBe(0);
    expect(cfg.exposure).toBe(0.5);
  });
  it('grades for standard range', () => {
    expect(thumbnailGrade(defaultEdit()).cfg.peak_luminance).toBe(configFromPreset('default').peak_luminance);
  });
});

describe('renderThumbnailJpeg', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    createRenderer.mockResolvedValue(renderer);
    encode.mockResolvedValue(new Blob(['j']));
  });

  it('renders through rec709 readback, then encodes', async () => {
    const hwc = new Float32Array(6);
    renderer.readback.mockResolvedValue(hwc);
    await renderThumbnailJpeg(image, 'Rotate90', defaultEdit(), null);
    expect(renderer.setImage).toHaveBeenCalledWith(image);
    expect(renderer.setLens).toHaveBeenCalledWith(null);
    expect(renderer.readback.mock.calls[0][2]).toBe('rec709');
    expect(createRenderer.mock.calls[0][1]).toBeUndefined();
    expect(renderer.dispose).toHaveBeenCalledOnce();
    expect(encode).toHaveBeenCalledWith(hwc, 2, 1, 'Rotate90');
  });

  it('disposes the renderer even when readback fails', async () => {
    renderer.readback.mockRejectedValue(new Error('lost'));
    await expect(renderThumbnailJpeg(image, 'Normal', defaultEdit(), null)).rejects.toThrow('lost');
    expect(renderer.dispose).toHaveBeenCalledOnce();
    expect(encode).not.toHaveBeenCalled();
  });
});
