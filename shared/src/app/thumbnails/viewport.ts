import type { DisplayViewport } from '@/renderer';
import { orientedSize } from './jpeg';

/**
 * The viewport that fills `box` (CSS pixels) with the upright image, centred and cropped
 * on the long side, like CSS `object-fit: cover`.
 */
export function coverViewport(
  box: { width: number; height: number },
  image: { width: number; height: number },
  orientation: string,
  dpr: number,
): DisplayViewport {
  const upright = orientedSize(image.width, image.height, orientation);
  const scale = Math.max(box.width / upright.width, box.height / upright.height);
  return {
    width: box.width,
    height: box.height,
    dpr,
    scale,
    offsetX: (box.width - upright.width * scale) / 2,
    offsetY: (box.height - upright.height * scale) / 2,
    orientation,
  };
}
