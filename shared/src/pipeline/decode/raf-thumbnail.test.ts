import { describe, expect, it } from 'vitest';
import { extractRafQuickMetadata, extractRafThumbnail } from './raf-thumbnail';

const ascii = (text: string) => Array.from(text, (c) => c.charCodeAt(0));

/** A little-endian TIFF block holding IFD0 → Exif IFD with LensModel, FocalLength and FNumber. */
function exifTiff(lens: string, focal: [number, number], fNumber: [number, number]): Uint8Array {
  const lensBytes = [...ascii(lens), 0];
  const out = new Uint8Array(84 + lensBytes.length);
  const view = new DataView(out.buffer);
  out.set(ascii('II'), 0);
  view.setUint16(2, 42, true);
  view.setUint32(4, 8, true);
  // IFD0 at 8: one entry pointing at the Exif IFD (26).
  view.setUint16(8, 1, true);
  view.setUint16(10, 0x8769, true); view.setUint16(12, 4, true); view.setUint32(14, 1, true); view.setUint32(18, 26, true);
  view.setUint32(22, 0, true);
  // Exif IFD at 26: three entries, values from 68.
  view.setUint16(26, 3, true);
  view.setUint16(28, 0xA434, true); view.setUint16(30, 2, true); view.setUint32(32, lensBytes.length, true); view.setUint32(36, 84, true);
  view.setUint16(40, 0x920A, true); view.setUint16(42, 5, true); view.setUint32(44, 1, true); view.setUint32(48, 68, true);
  view.setUint16(52, 0x829D, true); view.setUint16(54, 5, true); view.setUint32(56, 1, true); view.setUint32(60, 76, true);
  view.setUint32(64, 0, true);
  view.setUint32(68, focal[0], true); view.setUint32(72, focal[1], true);
  view.setUint32(76, fNumber[0], true); view.setUint32(80, fNumber[1], true);
  out.set(lensBytes, 84);
  return out;
}

/** A JPEG made of SOI, the given marker segments (marker, payload) and EOI. */
function jpeg(segments: Array<[number, Uint8Array]>): Uint8Array {
  const parts: number[] = [0xFF, 0xD8];
  for (const [marker, payload] of segments) {
    const size = payload.length + 2;
    parts.push(0xFF, marker, size >> 8, size & 0xFF, ...payload);
  }
  parts.push(0xFF, 0xD9);
  return new Uint8Array(parts);
}

const exifSegment = (tiff: Uint8Array): [number, Uint8Array] => [0xE1, new Uint8Array([...ascii('Exif'), 0, 0, ...tiff])];

/** A RAF: magic, camera model at 0x1C, the embedded JPEG at 0x100 named by 0x54/0x58. */
function raf(model: string, embedded: Uint8Array): ArrayBuffer {
  const out = new Uint8Array(0x100 + embedded.length);
  const view = new DataView(out.buffer);
  out.set(ascii('FUJIFILMCCD-RAW 0201FF383501'), 0);
  out.set(ascii(model), 0x1C);
  view.setUint32(0x54, 0x100, false);
  view.setUint32(0x58, embedded.length, false);
  out.set(embedded, 0x100);
  return out.buffer;
}

describe('extractRafQuickMetadata (RAF)', () => {
  it('reads the lens model, focal length and f-number from the embedded JPEG Exif', () => {
    const buffer = raf('X-T2', jpeg([exifSegment(exifTiff('XF35mmF1.4 R', [350, 10], [28, 10]))]));
    expect(extractRafQuickMetadata(buffer)).toEqual({
      camera: 'Fujifilm X-T2', lensModel: 'XF35mmF1.4 R', focalLength: 35, fNumber: 2.8,
    });
  });

  it('finds the Exif segment after other marker segments', () => {
    const jfif = new Uint8Array([...ascii('JFIF'), 0, 1, 1, 0, 0, 1, 0, 1, 0, 0]);
    const buffer = raf('X-E3', jpeg([[0xE0, jfif], exifSegment(exifTiff('XF23mmF2 R WR', [23, 1], [4, 1]))]));
    expect(extractRafQuickMetadata(buffer)).toMatchObject({ lensModel: 'XF23mmF2 R WR', focalLength: 23, fNumber: 4 });
  });

  it('leaves the lens empty when the embedded JPEG has no Exif', () => {
    const buffer = raf('X100V', jpeg([]));
    expect(extractRafQuickMetadata(buffer)).toEqual({ camera: 'Fujifilm X100V', lensModel: '', focalLength: 0, fNumber: 0 });
  });

  it('leaves the lens empty when the Exif segment runs past the JPEG', () => {
    const embedded = jpeg([exifSegment(exifTiff('XF35mmF1.4 R', [350, 10], [28, 10]))]);
    new DataView(embedded.buffer).setUint16(4, embedded.length, false);
    expect(extractRafQuickMetadata(raf('X-T2', embedded))).toMatchObject({ lensModel: '', focalLength: 0, fNumber: 0 });
  });

  it('still returns the embedded JPEG as the thumbnail', () => {
    const embedded = jpeg([exifSegment(exifTiff('XF35mmF1.4 R', [350, 10], [28, 10]))]);
    expect(extractRafThumbnail(raf('X-T2', embedded))?.size).toBe(embedded.length);
  });
});
