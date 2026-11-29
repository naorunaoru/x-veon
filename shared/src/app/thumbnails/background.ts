import type { QueuedFile } from '@/app/store';
import { lensRemapForFile } from '@/app/lens/remap';
import type { RawDecoder } from '@/pipeline/decode/raf-decoder';
import { gpuPostprocess } from '@/pipeline/postprocess/postprocess-gpu';
import { buildResultMeta, postprocessInputs } from '@/pipeline/result-meta';
import type { LensProfile } from '@/lib/lensfun-types';
import { renderThumbnailJpeg } from './render';

/**
 * Renders one photo's thumbnail from its raw bytes: decode binned, colour it, apply the photo's
 * edits and lens correction, encode a JPEG. Never touches the photo's processing state.
 * Transfers (detaches) `bytes`.
 */
export async function renderBackgroundThumbnail(
  file: QueuedFile, picks: Record<string, LensProfile>, bytes: ArrayBuffer, decoder: RawDecoder, device: GPUDevice,
): Promise<Blob> {
  const { raw, binned, visibleWidth, visibleHeight, prepareError } = await decoder.decodeBinned(bytes);
  if (!binned) throw new Error(prepareError ?? 'The CFA of this file could not be prepared.');

  const { wb, clipsWb, ccMatrix } = postprocessInputs(raw);
  const { texture } = await gpuPostprocess(device, binned.rgb, binned.width, binned.height, wb, clipsWb, ccMatrix, raw.drGain);
  try {
    // Only the lens fields of this meta are used.
    const meta = buildResultMeta(raw, { width: visibleWidth, height: visibleHeight }, wb, {
      method: 'bilinear', tileCount: 0, inferenceTime: 0, backend: 'thumbnail',
      cfaType: raw.cfaWidth === 6 ? 'xtrans' : 'bayer',
    });
    const { factor, originX, originY, width, height } = binned;
    const lens = lensRemapForFile({ ...file, result: meta }, picks, { factor, originX, originY, width, height });
    return await renderThumbnailJpeg({ texture, width, height }, raw.orientation, file.edit, lens);
  } finally {
    texture.destroy();
  }
}
