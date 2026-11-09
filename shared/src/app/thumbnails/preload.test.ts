import { afterEach, expect, it, vi } from 'vitest';
import { PRELOAD_WAIT_MS, preloadThumbnail } from './preload';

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

// A page that isn't painting (a hidden tab or window) never settles decode().
it('stops waiting for a decode that has not settled after PRELOAD_WAIT_MS', async () => {
  vi.useFakeTimers();
  try {
    stubDecode(() => new Promise<void>(() => {}));
    let done = false;
    const preload = preloadThumbnail('blob:stalled').then(() => { done = true; });
    await vi.advanceTimersByTimeAsync(PRELOAD_WAIT_MS - 1);
    expect(done).toBe(false);
    await vi.advanceTimersByTimeAsync(1);
    await preload;
    expect(done).toBe(true);
  } finally {
    vi.useRealTimers();
  }
});

it('waits 500 ms at most', () => {
  expect(PRELOAD_WAIT_MS).toBe(500);
});
