import type { PhotoEdit } from '@/host/library';
import type { GpuImage } from '@/lib/types';
import { createRenderer, type GradingConfig, type LensRemap, type TonescaleParams } from '@/renderer';
import { computeTonescaleParams, configFromPreset, configWithOverrides } from '@/renderer/grading/opendrt-params';
import { encodeThumbnailJpeg } from './jpeg';

/** The standard-range grade of a thumbnail: the photo's edits without sharpening. */
export function thumbnailGrade(
  edit: Pick<PhotoEdit, 'lookPreset' | 'openDrtOverrides' | 'preProcessOverrides'>,
): { cfg: GradingConfig; ts: TonescaleParams } {
  const cfg = configWithOverrides(
    configFromPreset(edit.lookPreset), edit.openDrtOverrides, { ...edit.preProcessOverrides, sharpen_amount: 0 },
  );
  return { cfg, ts: computeTonescaleParams(cfg) };
}

/** Grades an image with the photo's edits through a throwaway SDR renderer and encodes the result as an upright JPEG. */
export async function renderThumbnailJpeg(
  image: GpuImage, orientation: string, edit: PhotoEdit, lens: LensRemap | null,
): Promise<Blob> {
  const { cfg, ts } = thumbnailGrade(edit);
  const renderer = await createRenderer(document.createElement('canvas'));
  let hwc: Float32Array;
  try {
    renderer.setImage(image);
    renderer.setLens(lens);
    hwc = await renderer.readback(cfg, ts, 'rec709');
  } finally {
    renderer.dispose();
  }
  return encodeThumbnailJpeg(hwc, image.width, image.height, orientation);
}
