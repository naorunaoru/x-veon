import { afterEach, expect, it } from 'vitest';
import { preloadThumbnail } from './preload';

const original = Object.getOwnPropertyDescriptor(HTMLImageElement.prototype, 'decode');
function stubDecode(decode: (this: HTMLImageElement) => Promise<void>) {
  Object.defineProperty(HTMLImageElement.prototype, 'decode', { configurable: true, writable: true, value: decode });
}
afterEach(() => {
  if (original) Object.defineProperty(HTMLImageElement.prototype, 'decode', original);
  else delete (HTMLImageElement.prototype as { decode?: unknown }).decode;
});

it('resolves once the URL is loaded and decoded', async () => {
  const images: HTMLImageElement[] = [];
  let decoded!: () => void;
  stubDecode(function () {
    images.push(this);
    return new Promise<void>((resolve) => { decoded = resolve; });
  });
  let done = false;
  const preload = preloadThumbnail('blob:new').then(() => { done = true; });
  await Promise.resolve();
  expect(images.map((image) => image.src)).toEqual(['blob:new']);
  expect(done).toBe(false);
  decoded();
  await preload;
  expect(done).toBe(true);
});

it('resolves when decoding fails', async () => {
  stubDecode(() => Promise.reject(new Error('EncodingError')));
  await expect(preloadThumbnail('blob:broken')).resolves.toBeUndefined();
});
