export const THUMBNAIL_JPEG_QUALITY = 0.85;

function oetf(v: number): number {
  const c = v < 0 ? 0 : v > 1 ? 1 : v;
  return c <= 0.0031308 ? 12.92 * c : 1.055 * Math.pow(c, 1 / 2.4) - 0.055;
}

/**
 * The 8-bit sRGB level of each 16-bit linear level. A thumbnail's channels go through this table
 * on the main thread in under 2 ms, at most one level off; Math.pow for each takes about 100 ms.
 */
let levels: Uint8Array | null = null;

function srgbLevels(): Uint8Array {
  if (!levels) {
    levels = new Uint8Array(65536);
    for (let i = 0; i < 65536; i++) levels[i] = Math.round(oetf(i / 65535) * 255);
  }
  return levels;
}

/** Display-linear HWC RGB to 8-bit sRGB RGBA: clamp, OETF, round (to within one level). */
export function srgbBytes(hwc: Float32Array, width: number, height: number): Uint8ClampedArray<ArrayBuffer> {
  const out = new Uint8ClampedArray(new ArrayBuffer(width * height * 4));
  const table = srgbLevels();
  // NaN compares false both ways, and `NaN | 0` is 0: black, as before.
  const level = (v: number) => table[((v < 0 ? 0 : v > 1 ? 1 : v) * 65535 + 0.5) | 0];
  for (let i = 0, j = 0, n = width * height * 3; i < n; i += 3, j += 4) {
    out[j] = level(hwc[i]);
    out[j + 1] = level(hwc[i + 1]);
    out[j + 2] = level(hwc[i + 2]);
    out[j + 3] = 255;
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
