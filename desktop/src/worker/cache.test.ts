import fs from 'node:fs/promises';
import path from 'node:path';
import os from 'node:os';
import { beforeEach, afterEach, it, expect, vi } from 'vitest';
import type { PhotoFacts } from '@/host';
import { createCache } from './cache';
import { listFolder } from './folder';
let dir: string;
const facts: PhotoFacts = { cfaType: null, metadata: null, resultMeta: null, resultMethod: null, lensProfile: null, status: 'queued', error: null };
beforeEach(async () => { dir = await fs.mkdtemp(path.join(os.tmpdir(), 'xveon-cache-')); });
afterEach(async () => { vi.restoreAllMocks(); await fs.rm(dir, { recursive: true, force: true }); });
it('invalidates facts when a RAW modification time changes', async () => { const raw = path.join(dir, 'a.RAF'); await fs.writeFile(raw, 'raw'); const cache = createCache({ dir: path.join(dir, 'cache') }); const key = cache.key((await listFolder(dir))[0]); await cache.putFacts(key, facts); expect(await cache.getFacts(key)).toEqual(facts); await fs.utimes(raw, new Date(0), new Date(1000)); expect(await cache.getFacts(cache.key((await listFolder(dir))[0]))).toBeNull(); });
it('evicts the least recently used whole entry below a 1 KB limit', async () => { const cache = createCache({ dir, limitBytes: 1024 }); const a = 'a'.repeat(64), b = 'b'.repeat(64); await cache.putThumb(a, new Uint8Array(600)); await new Promise(r => setTimeout(r, 10)); await cache.putThumb(b, new Uint8Array(600)); await new Promise(r => setTimeout(r, 10)); await cache.hasThumb(a); await cache.evict(); expect(await cache.hasThumb(a)).toBe(true); expect(await cache.hasThumb(b)).toBe(false); });
it('treats a deleted or corrupt cache as a miss and recreates it', async () => { const cache = createCache({ dir }); const key = 'a'.repeat(64); await cache.putFacts(key, facts); await fs.rm(dir, { recursive: true }); expect(await cache.getFacts(key)).toBeNull(); expect(await cache.hasThumb(key)).toBe(false); await cache.evict(); await cache.putFacts(key, facts); expect(await cache.getFacts(key)).toEqual(facts); await fs.writeFile(path.join(dir, key + '.json'), '{broken'); expect(await cache.getFacts(key)).toBeNull(); });
it('persists head completion separately from facts and forgets it when the cache disappears', async () => {
 const key = 'c'.repeat(64); const cache = createCache({ dir });
 expect(await cache.hasHead(key)).toBe(false); await cache.markHead(key);
 expect(await createCache({ dir }).hasHead(key)).toBe(true); expect(await cache.getFacts(key)).toBeNull();
 await fs.rm(dir, { recursive: true }); expect(await cache.hasHead(key)).toBe(false);
});

it.each(['head-first', 'facts-first'] as const)('preserves both owners during concurrent updates: %s', async (order) => {
  const key = 'd'.repeat(64);
  const cache = createCache({ dir });
  const other = createCache({ dir });
  const metadata = { camera: 'Fujifilm X-T5', lensModel: '', focalLength: 0, fNumber: 0 };
  const completed: PhotoFacts = { ...facts, status: 'done', cfaType: 'xtrans' };
  // Hold the first JSON rename so both requests are outstanding together.
  const rename = fs.rename.bind(fs);
  let entered!: () => void;
  const firstRename = new Promise<void>(resolve => { entered = resolve; });
  let release!: () => void;
  const gate = new Promise<void>(resolve => { release = resolve; });
  vi.spyOn(fs, 'rename').mockImplementationOnce(async (...args) => {
    entered(); await gate; await rename(...args);
  });
  const first = order === 'head-first' ? cache.putHeadMetadata(key, metadata) : cache.putFacts(key, completed);
  await firstRename;
  const second = order === 'head-first' ? other.putFacts(key, completed) : other.putHeadMetadata(key, metadata);
  release();
  await Promise.all([first, second]);
  expect(await createCache({ dir }).getFacts(key)).toEqual({ ...completed, metadata });
});

it('coalesces eviction after writes and never schedules scans for cache hits', async () => {
 vi.useFakeTimers(); const cache = createCache({ dir }); const evict = vi.spyOn(cache, 'evict').mockResolvedValue(); const key = 'e'.repeat(64);
 try { await Promise.all([cache.putFacts(key, facts), cache.putThumb(key, new Uint8Array(3)), cache.markHead(key)]);
 expect(evict).not.toHaveBeenCalled(); await vi.advanceTimersByTimeAsync(1000); expect(evict).toHaveBeenCalledOnce();
 await Promise.all(Array.from({ length: 150 }, () => cache.hasHead(key))); await vi.advanceTimersByTimeAsync(60_000); expect(evict).toHaveBeenCalledOnce(); }
 finally { vi.useRealTimers(); }
});

it('round trips a rendered thumbnail and touches nothing it cannot read', async () => {
  const cache = createCache({ dir }); const key = 'f'.repeat(64);
  expect(await cache.getRendered(key)).toBeNull();
  await cache.putRendered(key, new Uint8Array([1, 2, 3]), '0123456789abcdef');
  const rendered = await cache.getRendered(key);
  expect(rendered).toEqual({ path: path.join(dir, `${key}.rendered.jpg`), stamp: '0123456789abcdef' });
  expect(await fs.readFile(rendered!.path)).toEqual(Buffer.from([1, 2, 3]));
});
it('reads a rendered thumbnail without rewriting its file times', async () => {
  const cache = createCache({ dir }); const key = 'f'.repeat(64);
  await cache.putRendered(key, new Uint8Array(3), '0123456789abcdef');
  const files = ['rendered.jpg', 'rendered.stamp'].map(ext => path.join(dir, `${key}.${ext}`));
  for (const file of files) await fs.utimes(file, new Date(1000), new Date(1000));
  expect(await cache.getRendered(key)).not.toBeNull();
  for (const file of files) expect((await fs.stat(file)).mtimeMs).toBe(1000);
});
it('treats a missing or malformed rendered stamp as no rendered thumbnail', async () => {
  const cache = createCache({ dir }); const key = 'f'.repeat(64);
  await cache.putRendered(key, new Uint8Array(3), '0123456789abcdef');
  await fs.rm(path.join(dir, `${key}.rendered.stamp`)); expect(await cache.getRendered(key)).toBeNull();
  for (const bad of ['0123456789ABCDEF', '0123', '0123456789abcdef\n']) { await fs.writeFile(path.join(dir, `${key}.rendered.stamp`), bad); expect(await cache.getRendered(key)).toBeNull(); }
  await fs.writeFile(path.join(dir, `${key}.rendered.stamp`), '0123456789abcdef'); await fs.rm(path.join(dir, `${key}.rendered.jpg`)); expect(await cache.getRendered(key)).toBeNull();
});
it('treats an unreadable rendered stamp as no rendered thumbnail instead of failing', async () => {
  const cache = createCache({ dir }); const key = 'f'.repeat(64);
  await cache.putRendered(key, new Uint8Array(3), '0123456789abcdef');
  const stamp = path.join(dir, `${key}.rendered.stamp`);
  await fs.rm(stamp); await fs.mkdir(stamp); expect(await cache.getRendered(key)).toBeNull();
  await fs.rmdir(stamp); await fs.writeFile(stamp, '0123456789abcdef');
  vi.spyOn(fs, 'readFile').mockRejectedValueOnce(Object.assign(new Error('EIO: i/o error'), { code: 'EIO' }));
  expect(await cache.getRendered(key)).toBeNull();
  expect(await cache.getRendered(key)).not.toBeNull();
});
it('counts rendered files toward the limit and evicts them with their key', async () => {
  const cache = createCache({ dir, limitBytes: 1024 }); const a = 'a'.repeat(64), b = 'b'.repeat(64);
  await cache.putRendered(a, new Uint8Array(600), '0123456789abcdef'); await new Promise(r => setTimeout(r, 10));
  await cache.putRendered(b, new Uint8Array(600), 'fedcba9876543210'); await cache.evict();
  expect(await cache.getRendered(a)).toBeNull(); expect(await cache.getRendered(b)).not.toBeNull();
  expect((await fs.readdir(dir)).filter(n => n.startsWith(a))).toEqual([]);
});
