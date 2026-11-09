import { beforeEach, describe, expect, it, vi } from 'vitest';
import { fromLibraryPhoto } from '@/app/store/photo';
import { fakePhoto } from '@/test/fake-host';
import type { RawDecoder } from '@/pipeline/decode/raf-decoder';

const m = vi.hoisted(() => ({ gpuPostprocess: vi.fn(), renderThumbnailJpeg: vi.fn(), lensRemapForFile: vi.fn() }));
vi.mock('@/pipeline/postprocess/postprocess-gpu', () => ({ gpuPostprocess: m.gpuPostprocess }));
vi.mock('./render', () => ({ renderThumbnailJpeg: m.renderThumbnailJpeg }));
vi.mock('@/app/lens/remap', () => ({ lensRemapForFile: m.lensRemapForFile }));
vi.mock('@/pipeline/result-meta', () => ({
  postprocessInputs: () => ({ wb: new Float32Array([2, 1, 1.5]), clipsWb: [1, 1, 1], ccMatrix: null }),
  buildResultMeta: () => ({ metadata: { tag: 'meta' } }),
}));
import { renderBackgroundThumbnail } from './background';

const binned = { rgb: new Float32Array(12), width: 2, height: 2, factor: 6, originX: 3, originY: 9 };
const raw = { orientation: 'Rotate90', drGain: 1.25, cfaWidth: 6 };
const file = fromLibraryPhoto(fakePhoto());
const device = {} as GPUDevice;
let texture: { destroy: ReturnType<typeof vi.fn> };
const decoderOf = (reply: object) => ({ decodeBinned: vi.fn().mockResolvedValue(reply) }) as unknown as RawDecoder;
const ok = { raw, binned, visibleWidth: 100, visibleHeight: 60, prepareError: null };

beforeEach(() => {
  vi.resetAllMocks();
  texture = { destroy: vi.fn() };
  m.gpuPostprocess.mockResolvedValue({ texture });
  m.lensRemapForFile.mockReturnValue('lens');
  m.renderThumbnailJpeg.mockResolvedValue(new Blob(['j']));
});

describe('renderBackgroundThumbnail', () => {
  it('renders the binned image and destroys the texture', async () => {
    const blob = await renderBackgroundThumbnail(file, {}, new ArrayBuffer(0), decoderOf(ok), device);
    expect(blob).toBeInstanceOf(Blob);
    expect(m.gpuPostprocess.mock.calls[0][1]).toBe(binned.rgb);
    expect(m.gpuPostprocess.mock.calls[0].slice(2, 4)).toEqual([2, 2]);
    expect(m.gpuPostprocess.mock.calls[0][7]).toBe(1.25);
    expect(m.renderThumbnailJpeg).toHaveBeenCalledWith({ texture, width: 2, height: 2 }, 'Rotate90', file.edit, 'lens');
    expect(texture.destroy).toHaveBeenCalledOnce();
  });
  it('hands the binned origin and size to the lens remap', async () => {
    await renderBackgroundThumbnail(file, {}, new ArrayBuffer(0), decoderOf(ok), device);
    expect(m.lensRemapForFile.mock.calls[0][2]).toEqual({ factor: 6, originX: 3, originY: 9, width: 2, height: 2 });
    expect(m.lensRemapForFile.mock.calls[0][0].result).toEqual({ metadata: { tag: 'meta' } });
  });
  it('destroys the texture when the render throws', async () => {
    m.renderThumbnailJpeg.mockRejectedValue(new Error('lost'));
    await expect(renderBackgroundThumbnail(file, {}, new ArrayBuffer(0), decoderOf(ok), device)).rejects.toThrow('lost');
    expect(texture.destroy).toHaveBeenCalledOnce();
  });
  it('rejects with the prepare error when there is no binned image', async () => {
    const decoder = decoderOf({ ...ok, binned: null, prepareError: 'Unsupported CFA' });
    await expect(renderBackgroundThumbnail(file, {}, new ArrayBuffer(0), decoder, device)).rejects.toThrow('Unsupported CFA');
    expect(m.gpuPostprocess).not.toHaveBeenCalled();
  });
});
