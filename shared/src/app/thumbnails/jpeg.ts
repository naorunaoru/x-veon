export const THUMBNAIL_JPEG_QUALITY = 0.85;

function oetf(v: number): number {
  const c = v < 0 ? 0 : v > 1 ? 1 : v;
  return c <= 0.0031308 ? 12.92 * c : 1.055 * Math.pow(c, 1 / 2.4) - 0.055;
}

/** Display-linear HWC RGB to 8-bit sRGB RGBA: OETF, clamp, round. */
export function srgbBytes(hwc: Float32Array, width: number, height: number): Uint8ClampedArray<ArrayBuffer> {
  const out = new Uint8ClampedArray(new ArrayBuffer(width * height * 4));
  for (let i = 0, n = width * height; i < n; i++) {
    out[i * 4] = Math.round(oetf(hwc[i * 3]) * 255);
    out[i * 4 + 1] = Math.round(oetf(hwc[i * 3 + 1]) * 255);
    out[i * 4 + 2] = Math.round(oetf(hwc[i * 3 + 2]) * 255);
    out[i * 4 + 3] = 255;
  }
  return out;
}

const QUARTER_TURN = new Set(['Rotate90', 'Rotate270']);

/** Size after the EXIF rotation; the same three rotations the export applies. */
export function orientedSize(width: number, height: number, orientation: string): { width: number; height: number } {
  return QUARTER_TURN.has(orientation) ? { width: height, height: width } : { width, height };
}

/** Canvas matrix [a, b, c, d, e, f] taking source pixels to the oriented image (crates/encode rotation.rs; Rotate90 is clockwise). */
function orientationMatrix(width: number, height: number, orientation: string): [number, number, number, number, number, number] {
  switch (orientation) {
    case 'Rotate90': return [0, 1, -1, 0, height, 0];
    case 'Rotate180': return [-1, 0, 0, -1, width, height];
    case 'Rotate270': return [0, -1, 1, 0, 0, width];
    default: return [1, 0, 0, 1, 0, 0];
  }
}

export async function encodeThumbnailJpeg(
  hwc: Float32Array, width: number, height: number, orientation: string, quality = THUMBNAIL_JPEG_QUALITY,
): Promise<Blob> {
  const size = orientedSize(width, height, orientation);
  const out = new OffscreenCanvas(size.width, size.height);
  const source = new OffscreenCanvas(width, height);
  source.getContext('2d')!.putImageData(new ImageData(srgbBytes(hwc, width, height), width, height), 0, 0);
  const ctx = out.getContext('2d')!;
  ctx.setTransform(...orientationMatrix(width, height, orientation));
  ctx.drawImage(source, 0, 0);
  return out.convertToBlob({ type: 'image/jpeg', quality });
}
