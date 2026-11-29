import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { useAppStore, type QueuedFile } from '@/app/store';
import { lensPickKey } from '@/app/store/lens';
import { fromLibraryPhoto } from '@/app/store/photo';
import { thumbnailGrade } from '@/app/thumbnails/render';
import { thumbnailStamp } from '@/app/thumbnails/stamp';
import { coverViewport } from '@/app/thumbnails/viewport';
import { DEFAULT_LENS_EDIT } from '@/lib/lens/edit';
import type { LensProfile } from '@/lib/lensfun-types';
import type { GpuImage, ProcessingResultMeta } from '@/lib/types';
import { fakeHost, fakePhoto } from '@/test/fake-host';
import { setHost } from './host';
import { attachLiveCanvas, LIVE_SAVE_DELAY_MS, startLiveThumbnail, useLiveThumbnail } from './live-thumbnail';

const m = vi.hoisted(() => ({
  acquireResult: vi.fn(),
  getPipeline: vi.fn(),
  downsampleImage: vi.fn(),
  createRenderer: vi.fn(),
  encodeThumbnailJpeg: vi.fn(),
  lensRemapForFile: vi.fn(),
  holdThumbnail: vi.fn(),
  ensureLensPick: vi.fn(),
  preloadThumbnail: vi.fn(),
}));
vi.mock('./processing', () => ({ acquireResult: m.acquireResult, getPipeline: m.getPipeline }));
vi.mock('./thumbnails', () => ({ holdThumbnail: m.holdThumbnail }));
vi.mock('@/app/thumbnails/preload', () => ({ preloadThumbnail: m.preloadThumbnail }));
vi.mock('./lens-picks', () => ({ ensureLensPick: m.ensureLensPick }));
vi.mock('@/pipeline/postprocess/downsample-gpu', () => ({ downsampleImage: m.downsampleImage }));
vi.mock('@/renderer', () => ({ createRenderer: m.createRenderer, isWebGpuSupported: () => true }));
vi.mock('@/app/thumbnails/jpeg', async (original) => ({
  ...(await original<typeof import('@/app/thumbnails/jpeg')>()), encodeThumbnailJpeg: m.encodeThumbnailJpeg,
}));
vi.mock('@/app/lens/remap', () => ({ lensRemapForFile: m.lensRemapForFile }));
vi.mock('@/app/thumbnails/render', async (original) => {
  const actual = await original<typeof import('@/app/thumbnails/render')>();
  return { ...actual, thumbnailGrade: vi.fn(actual.thumbnailGrade) };
});

type Mock = ReturnType<typeof vi.fn>;
interface FakeRenderer {
  canvas: HTMLCanvasElement;
  setImage: Mock; setGrade: Mock; setLens: Mock; setViewport: Mock; requestRender: Mock; readback: Mock; dispose: Mock;
}
interface Lease { id: string; release: Mock }
interface Small extends GpuImage { texture: GPUTexture & { destroy: Mock } }

const device = { label: 'device' } as unknown as GPUDevice;
const hwc = new Float32Array(3);
const jpeg = new Blob(['jpeg']);
let renderers: FakeRenderer[] = [];
let leases: Lease[] = [];
let releases: Mock[] = [];
let observers: { callback: ResizeObserverCallback; disconnect: Mock }[] = [];
/** The processed images processing.ts would hold, by photo id. */
let results: Map<string, { gpu: GpuImage; meta: ProcessingResultMeta }>;
let host: ReturnType<typeof fakeHost>;
let stops: (() => void)[] = [];

const settle = () => vi.advanceTimersByTimeAsync(0);
const file = (id: string) => useAppStore.getState().files.find((f) => f.id === id)!;
const patchFile = (id: string, patch: (f: QueuedFile) => Partial<QueuedFile>) =>
  useAppStore.setState((s) => ({ files: s.files.map((f) => (f.id === id ? { ...f, ...patch(f) } : f)) }));
const edit = (id: string, contrast: number) =>
  patchFile(id, (f) => ({ edit: { ...f.edit, openDrtOverrides: { ...f.edit.openDrtOverrides, tn_con: contrast } } }));
const smalls = () => m.downsampleImage.mock.results.map((r) => r.value as Small);
const lensFor = (f: QueuedFile, picks: Record<string, LensProfile>, reduced: { width: number }) =>
  ({ lens: `${f.id}:${f.lensProfile?.lensModel ?? '-'}:${Object.keys(picks).length}:${reduced.width}` });

/** A processed result for the photo: published in the fake processing service and set on the store. */
function processed(id: string, orientation = 'Normal', width = 6000, height = 4000): ProcessingResultMeta {
  const meta = { exportData: { width, height, orientation }, metadata: {} } as unknown as ProcessingResultMeta;
  results.set(id, { gpu: { texture: { label: `full-${id}` }, width, height } as unknown as GpuImage, meta });
  patchFile(id, () => ({ result: meta, status: 'done' }));
  return meta;
}

function canvas(width: number, height: number): HTMLCanvasElement {
  const c = document.createElement('canvas');
  Object.defineProperty(c, 'clientWidth', { configurable: true, value: width });
  Object.defineProperty(c, 'clientHeight', { configurable: true, value: height });
  return c;
}

function attach(c: HTMLCanvasElement, fileId = 'a'): () => void {
  const detach = attachLiveCanvas(c, fileId);
  stops.push(detach);
  return detach;
}

const rendererOf = (c: HTMLCanvasElement) => renderers.find((r) => r.canvas === c)!;
/** Makes the next putThumbnail calls wait; resolve each with its URL. */
function heldPuts(): ((url: string) => void)[] {
  const puts: ((url: string) => void)[] = [];
  (host.library.putThumbnail as Mock).mockImplementation(() => new Promise<string>((resolve) => puts.push(resolve)));
  return puts;
}

function start(): () => void {
  const stop = startLiveThumbnail({ now: () => Date.now() });
  stops.push(stop);
  return stop;
}

beforeEach(() => {
  vi.useFakeTimers();
  vi.clearAllMocks();
  renderers = []; leases = []; releases = []; observers = []; stops = [];
  results = new Map();
  vi.stubGlobal('ResizeObserver', class {
    disconnect = vi.fn();
    constructor(readonly callback: ResizeObserverCallback) { observers.push(this); }
    observe() {}
    unobserve() {}
  });
  vi.stubGlobal('devicePixelRatio', 2);
  m.getPipeline.mockReturnValue({ device });
  m.acquireResult.mockImplementation((id: string) => {
    const result = results.get(id);
    if (!result) return null;
    const lease = { id, release: vi.fn() };
    leases.push(lease);
    return { image: { gpu: result.gpu, meta: result.meta, method: 'neural-net', dispose: vi.fn() }, release: lease.release };
  });
  m.downsampleImage.mockImplementation((_device: GPUDevice, src: GpuImage, factor: number) => ({
    texture: { destroy: vi.fn() }, width: Math.floor(src.width / factor), height: Math.floor(src.height / factor),
  }));
  m.createRenderer.mockImplementation(async (c: HTMLCanvasElement) => {
    const r: FakeRenderer = {
      canvas: c,
      setImage: vi.fn(), setGrade: vi.fn(), setLens: vi.fn(), setViewport: vi.fn(), requestRender: vi.fn(),
      readback: vi.fn(async () => hwc), dispose: vi.fn(),
    };
    renderers.push(r);
    return r;
  });
  m.encodeThumbnailJpeg.mockResolvedValue(jpeg);
  m.preloadThumbnail.mockResolvedValue(undefined);
  m.lensRemapForFile.mockImplementation(lensFor);
  m.holdThumbnail.mockImplementation(() => {
    const release = vi.fn();
    releases.push(release);
    return release;
  });
  host = fakeHost({ putThumbnail: vi.fn(async (id: string, _jpeg: Blob, stamp: string) => `thumb://${id}?${stamp}`) });
  setHost(host);
  const photos = ['a', 'b'].map((id) => ({ ...fromLibraryPhoto(fakePhoto(id)), sourceVersion: `v-${id}` }));
  useAppStore.setState({ files: photos, currentId: 'a', lensPicks: {}, displayHdr: false, displayHdrHeadroom: 1 });
});

afterEach(() => {
  for (const stop of stops.reverse()) stop();
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

const REDUCED = { factor: 6, originX: 0, originY: 0, width: 1000, height: 666 };

it('starting: downsamples the open photo ×6, releases the result, publishes the photo and draws every attached canvas', async () => {
  const boxes = [{ width: 120, height: 80 }, { width: 50, height: 50 }];
  for (const box of boxes) attach(canvas(box.width, box.height));
  await settle();
  processed('a');
  start();

  expect(m.acquireResult).toHaveBeenCalledWith('a');
  expect(m.downsampleImage).toHaveBeenCalledExactlyOnceWith(device, results.get('a')!.gpu, 6);
  expect(leases).toHaveLength(1);
  expect(leases[0].release).toHaveBeenCalledOnce();
  expect(leases[0].release.mock.invocationCallOrder[0]).toBeGreaterThan(m.downsampleImage.mock.invocationCallOrder[0]);
  expect(useLiveThumbnail.getState().fileId).toBe('a');

  const [small] = smalls();
  expect(small).toMatchObject({ width: 1000, height: 666 });
  const { cfg, ts } = thumbnailGrade(file('a').edit);
  expect(m.lensRemapForFile).toHaveBeenCalledWith(file('a'), {}, REDUCED);
  expect(renderers).toHaveLength(2);
  renderers.forEach((r, i) => {
    expect(r.setImage).toHaveBeenCalledWith(small);
    expect(r.setGrade).toHaveBeenCalledWith(cfg, ts);
    expect(r.setLens).toHaveBeenCalledWith(lensFor(file('a'), {}, REDUCED));
    expect(r.setViewport).toHaveBeenLastCalledWith(coverViewport(boxes[i], small, 'Normal', 2));
    expect(r.requestRender).toHaveBeenCalled();
  });

  // A canvas attached later is drawn as soon as its renderer exists.
  attach(canvas(30, 20));
  await settle();
  expect(renderers[2].setImage).toHaveBeenCalledWith(small);
  expect(renderers[2].setViewport).toHaveBeenLastCalledWith(coverViewport({ width: 30, height: 20 }, small, 'Normal', 2));
});

it('a photo without a result has no live render until its result arrives', async () => {
  attach(canvas(100, 100));
  await settle();
  start();
  expect(m.downsampleImage).not.toHaveBeenCalled();
  expect(useLiveThumbnail.getState().fileId).toBeNull();
  processed('a', 'Rotate90');
  expect(useLiveThumbnail.getState().fileId).toBe('a');
  expect(renderers[0].setViewport).toHaveBeenLastCalledWith(coverViewport({ width: 100, height: 100 }, smalls()[0], 'Rotate90', 2));
});

it('following changes: edits, the lens profile and lens picks re-grade or re-lens every attached renderer', async () => {
  attach(canvas(100, 100));
  attach(canvas(60, 40));
  await settle();
  processed('a');
  start();
  for (const r of renderers) { r.setGrade.mockClear(); r.setLens.mockClear(); r.requestRender.mockClear(); }

  edit('a', 1.4);
  const { cfg, ts } = thumbnailGrade(file('a').edit);
  for (const r of renderers) {
    expect(r.setGrade).toHaveBeenCalledExactlyOnceWith(cfg, ts);
    expect(r.requestRender).toHaveBeenCalledOnce();
  }

  patchFile('a', (f) => ({ edit: { ...f.edit, lens: { ...DEFAULT_LENS_EDIT, vignetting: false } } }));
  for (const r of renderers) expect(r.setLens).toHaveBeenLastCalledWith(lensFor(file('a'), {}, REDUCED));

  const profile = { lensModel: 'XF35mmF2 R WR' } as LensProfile;
  patchFile('a', () => ({ lensProfile: profile }));
  for (const r of renderers) expect(r.setLens).toHaveBeenLastCalledWith({ lens: 'a:XF35mmF2 R WR:0:1000' });

  useAppStore.getState().setLensPick(lensPickKey('mil-fujifilm.json', 'XF23'), profile);
  for (const r of renderers) {
    expect(r.setLens).toHaveBeenLastCalledWith({ lens: 'a:XF35mmF2 R WR:1:1000' });
    expect(r.requestRender).toHaveBeenCalledTimes(4);
  }

  // The other photo's edits and unrelated changes draw nothing.
  edit('b', 0.8);
  patchFile('a', () => ({ rating: 3 }));
  for (const r of renderers) expect(r.requestRender).toHaveBeenCalledTimes(4);
});

it('following changes: a new result for the open photo rebuilds the small image', async () => {
  attach(canvas(100, 100));
  await settle();
  processed('a');
  start();
  const [first] = smalls();

  processed('a', 'Rotate180', 3000, 2000);
  expect(m.downsampleImage).toHaveBeenCalledTimes(2);
  expect(m.downsampleImage).toHaveBeenLastCalledWith(device, results.get('a')!.gpu, 6);
  expect(leases.map((l) => l.release.mock.calls.length)).toEqual([1, 1]);
  const second = smalls()[1];
  expect(renderers[0].setImage).toHaveBeenLastCalledWith(second);
  expect(renderers[0].setViewport).toHaveBeenLastCalledWith(coverViewport({ width: 100, height: 100 }, second, 'Rotate180', 2));
  expect(m.lensRemapForFile).toHaveBeenLastCalledWith(file('a'), {}, { factor: 6, originX: 0, originY: 0, width: 500, height: 333 });
  expect(first.texture.destroy).toHaveBeenCalledOnce();
  expect(second.texture.destroy).not.toHaveBeenCalled();
  expect(useLiveThumbnail.getState().fileId).toBe('a');
});

it('saving: LIVE_SAVE_DELAY_MS after the render is ready when nothing is edited', async () => {
  processed('a');
  start();
  await vi.advanceTimersByTimeAsync(LIVE_SAVE_DELAY_MS - 1);
  expect(host.library.putThumbnail).not.toHaveBeenCalled();
  await vi.advanceTimersByTimeAsync(1);
  expect(host.library.putThumbnail).toHaveBeenCalledOnce();
});

it('saving: LIVE_SAVE_DELAY_MS after the last edit, through a throwaway SDR renderer, then stored', async () => {
  processed('a');
  start();
  await vi.advanceTimersByTimeAsync(2000);
  edit('a', 1.2);
  await vi.advanceTimersByTimeAsync(1000);
  edit('a', 1.3);
  await vi.advanceTimersByTimeAsync(LIVE_SAVE_DELAY_MS - 1);
  expect(host.library.putThumbnail).not.toHaveBeenCalled();
  expect(m.holdThumbnail).not.toHaveBeenCalled();
  await vi.advanceTimersByTimeAsync(1);

  const [small] = smalls();
  const stamp = thumbnailStamp(file('a'))!;
  const { cfg, ts } = thumbnailGrade(file('a').edit);
  expect(renderers).toHaveLength(1);
  const [throwaway] = renderers;
  expect(throwaway.setImage).toHaveBeenCalledWith(small);
  expect(throwaway.setLens).toHaveBeenCalledWith(lensFor(file('a'), {}, REDUCED));
  expect(throwaway.readback).toHaveBeenCalledWith(cfg, ts, 'rec709');
  expect(throwaway.dispose).toHaveBeenCalledOnce();
  expect(m.encodeThumbnailJpeg).toHaveBeenCalledWith(hwc, 1000, 666, 'Normal');
  expect(host.library.putThumbnail).toHaveBeenCalledExactlyOnceWith('a', jpeg, stamp, 'v-a');
  expect(file('a')).toMatchObject({ thumbnailUrl: `thumb://a?${stamp}`, thumbnailStamp: stamp });
  expect(m.holdThumbnail).toHaveBeenCalledExactlyOnceWith('a');
  expect(releases[0]).toHaveBeenCalledOnce();
  expect(releases[0].mock.invocationCallOrder[0])
    .toBeGreaterThan((host.library.putThumbnail as Mock).mock.invocationCallOrder[0]);
  expect(small.texture.destroy).not.toHaveBeenCalled();

  // Saved: nothing more until the next edit.
  await vi.advanceTimersByTimeAsync(LIVE_SAVE_DELAY_MS * 2);
  expect(host.library.putThumbnail).toHaveBeenCalledOnce();
  edit('a', 1.5);
  await vi.advanceTimersByTimeAsync(LIVE_SAVE_DELAY_MS);
  expect(host.library.putThumbnail).toHaveBeenCalledTimes(2);
});

it('saving: only when the stamp is known and differs from the stored one', async () => {
  // A pending lens match leaves the stamp unknown.
  patchFile('a', () => ({ metadata: { camera: 'X-T3', lensModel: 'XF35mmF2 R WR', focalLength: 35, fNumber: 2 }, lensMatched: false }));
  processed('a');
  start();
  await vi.advanceTimersByTimeAsync(LIVE_SAVE_DELAY_MS);
  expect(thumbnailStamp(file('a'))).toBeNull();
  expect(host.library.putThumbnail).not.toHaveBeenCalled();

  // Already stored.
  useAppStore.getState().markLensMatched('a');
  patchFile('a', (f) => ({ thumbnailStamp: thumbnailStamp(f)! }));
  edit('a', 1.1);
  patchFile('a', (f) => ({ thumbnailStamp: thumbnailStamp(f)! }));
  await vi.advanceTimersByTimeAsync(LIVE_SAVE_DELAY_MS);
  expect(host.library.putThumbnail).not.toHaveBeenCalled();
  expect(m.holdThumbnail).not.toHaveBeenCalled();
  expect(renderers).toHaveLength(0);
});

it('saving: not while a hand-picked lens is still loading, since the render would lack its correction', async () => {
  const choice = { file: 'mil-fujifilm.json', model: 'XF35mmF2 R WR' };
  patchFile('a', (f) => ({ edit: { ...f.edit, lens: { ...DEFAULT_LENS_EDIT, source: { lensfun: choice } } } }));
  processed('a');
  start();
  expect(m.ensureLensPick).toHaveBeenCalledWith('a', choice);
  await vi.advanceTimersByTimeAsync(LIVE_SAVE_DELAY_MS);
  expect(host.library.putThumbnail).not.toHaveBeenCalled();
  useAppStore.getState().setLensPick(lensPickKey(choice.file, choice.model), { lensModel: choice.model } as LensProfile);
  await vi.advanceTimersByTimeAsync(LIVE_SAVE_DELAY_MS);
  expect(host.library.putThumbnail).toHaveBeenCalledOnce();
});

it('switching photos: saves the live photo at once while holding it, then frees its small image and clears fileId', async () => {
  processed('a');
  start();
  await vi.advanceTimersByTimeAsync(1000);
  edit('a', 1.2);
  const [small] = smalls();

  useAppStore.setState({ currentId: 'b' });
  // Held before the scheduler could see the switch.
  expect(m.holdThumbnail).toHaveBeenCalledExactlyOnceWith('a');
  await settle();
  const stamp = thumbnailStamp(file('a'))!;
  expect(host.library.putThumbnail).toHaveBeenCalledExactlyOnceWith('a', jpeg, stamp, 'v-a');
  expect(file('a').thumbnailStamp).toBe(stamp);
  expect(releases[0]).toHaveBeenCalledOnce();
  expect(small.texture.destroy).toHaveBeenCalledOnce();
  expect(useLiveThumbnail.getState().fileId).toBeNull();

  // The timer went with it.
  await vi.advanceTimersByTimeAsync(LIVE_SAVE_DELAY_MS * 2);
  expect(host.library.putThumbnail).toHaveBeenCalledOnce();
});

it('switching photos: switching to a photo with a result makes it live at once, in the canvases bound to it only', async () => {
  const tileA = canvas(100, 100), tileB = canvas(100, 100);
  const detachA = attach(tileA, 'a');
  attach(tileB, 'b');
  await settle();
  processed('a');
  processed('b', 'Rotate270');
  start();
  const [smallA] = smalls();
  useAppStore.setState({ currentId: 'b' });
  const smallB = smalls()[1];
  expect(useLiveThumbnail.getState().fileId).toBe('b');
  const r = rendererOf(tileB);
  expect(r.setImage).toHaveBeenLastCalledWith(smallB);
  expect(r.setViewport).toHaveBeenLastCalledWith(coverViewport({ width: 100, height: 100 }, smallB, 'Rotate270', 2));
  expect(rendererOf(tileA).setImage.mock.calls).toEqual([[smallA]]);
  await settle();
  expect(host.library.putThumbnail).toHaveBeenCalledExactlyOnceWith('a', jpeg, expect.any(String), 'v-a');
  // a's tile still shows it until the tile goes.
  expect(smallA.texture.destroy).not.toHaveBeenCalled();
  detachA();
  expect(smallA.texture.destroy).toHaveBeenCalledOnce();
  expect(smallB.texture.destroy).not.toHaveBeenCalled();
});

it('switching photos: a left photo keeps its canvases, drawn with its last frame, until its save settles', async () => {
  const puts = heldPuts();
  const tileA = canvas(100, 100), tileB = canvas(100, 100);
  const detachA = attach(tileA, 'a');
  attach(tileB, 'b');
  await settle();
  processed('a');
  processed('b');
  start();
  const [smallA] = smalls();
  useAppStore.setState({ currentId: 'b' });
  expect(useLiveThumbnail.getState()).toEqual({ fileId: 'b', saving: new Set(['a']) });
  await settle();
  expect(host.library.putThumbnail).toHaveBeenCalledOnce();

  // A canvas attached to the left photo meanwhile shows its last frame; edits to the open one don't reach it.
  const late = canvas(50, 50);
  const detachLate = attach(late, 'a');
  await settle();
  expect(rendererOf(late).setImage).toHaveBeenCalledExactlyOnceWith(smallA);
  edit('b', 1.3);
  for (const c of [tileA, late]) expect(rendererOf(c).setGrade).toHaveBeenCalledOnce();
  observers[0].callback([{ contentRect: { width: 240, height: 90 } } as ResizeObserverEntry], {} as ResizeObserver);
  expect(rendererOf(tileA).setViewport).toHaveBeenLastCalledWith(coverViewport({ width: 240, height: 90 }, smallA, 'Normal', 2));
  expect(rendererOf(tileA).setImage.mock.calls).toEqual([[smallA]]);

  puts[0]('thumb://a');
  await settle();
  expect(file('a').thumbnailUrl).toBe('thumb://a');
  expect(useLiveThumbnail.getState()).toEqual({ fileId: 'b', saving: new Set() });
  expect(releases[0]).toHaveBeenCalledOnce();
  // Its canvases still hold the image until they go.
  expect(smallA.texture.destroy).not.toHaveBeenCalled();
  detachA();
  detachLate();
  expect(smallA.texture.destroy).toHaveBeenCalledOnce();
});

it('switching photos: a left photo that needs no save leaves at once', async () => {
  attach(canvas(100, 100), 'a');
  await settle();
  processed('a');
  start();
  patchFile('a', (f) => ({ thumbnailStamp: thumbnailStamp(f)! }));
  useAppStore.setState({ currentId: 'b' });
  expect(useLiveThumbnail.getState()).toEqual({ fileId: null, saving: new Set() });
  expect(m.holdThumbnail).not.toHaveBeenCalled();
});

it('switching photos: leaving a photo again while its first save runs keeps it until the last save settles', async () => {
  const puts = heldPuts();
  const tileA = canvas(100, 100);
  attach(tileA, 'a');
  await settle();
  processed('a');
  processed('b');
  patchFile('b', (f) => ({ thumbnailStamp: thumbnailStamp(f)! }));
  start();
  useAppStore.setState({ currentId: 'b' });
  await settle();
  // Back to a, edit it, and leave it again before its first save is stored.
  useAppStore.setState({ currentId: 'a' });
  const second = smalls()[2];
  expect(rendererOf(tileA).setImage).toHaveBeenLastCalledWith(second);
  edit('a', 1.2);
  useAppStore.setState({ currentId: 'b' });
  expect(useLiveThumbnail.getState().saving).toEqual(new Set(['a']));
  puts[0]('thumb://a1');
  await settle();
  expect(file('a').thumbnailUrl).toBe('thumb://a1');
  expect(useLiveThumbnail.getState().saving).toEqual(new Set(['a']));
  expect(host.library.putThumbnail).toHaveBeenCalledTimes(2);
  puts[1]('thumb://a2');
  await settle();
  expect(file('a')).toMatchObject({ thumbnailUrl: 'thumb://a2', thumbnailStamp: thumbnailStamp(file('a')) });
  expect(useLiveThumbnail.getState().saving).toEqual(new Set());
  expect(rendererOf(tileA).setImage).toHaveBeenLastCalledWith(second);
});

it('saving: the stored URL reaches the tile only once it is decoded', async () => {
  let decoded!: () => void;
  m.preloadThumbnail.mockReturnValueOnce(new Promise<void>((resolve) => { decoded = resolve; }));
  processed('a');
  start();
  useAppStore.setState({ currentId: 'b' });
  await settle();
  const stamp = thumbnailStamp(file('a'))!;
  expect(m.preloadThumbnail).toHaveBeenCalledExactlyOnceWith(`thumb://a?${stamp}`);
  expect(file('a').thumbnailStamp).toBeUndefined();
  expect(useLiveThumbnail.getState().saving).toEqual(new Set(['a']));
  decoded();
  await settle();
  expect(file('a')).toMatchObject({ thumbnailUrl: `thumb://a?${stamp}`, thumbnailStamp: stamp });
  expect(useLiveThumbnail.getState().saving).toEqual(new Set());
});

it('switching photos: a left photo removed before its save runs is let go of, image and all', async () => {
  processed('a');
  start();
  const [small] = smalls();
  useAppStore.setState({ currentId: 'b' });
  useAppStore.getState().removeFile('a');
  await settle();
  expect(host.library.putThumbnail).not.toHaveBeenCalled();
  expect(useLiveThumbnail.getState().saving).toEqual(new Set());
  expect(releases[0]).toHaveBeenCalledOnce();
  expect(small.texture.destroy).toHaveBeenCalledOnce();
});

it('stopping mid-save: the save still settles and lets go of the left photo and its image', async () => {
  const puts = heldPuts();
  const detach = attach(canvas(100, 100), 'a');
  await settle();
  processed('a');
  const stop = start();
  const [small] = smalls();
  useAppStore.setState({ currentId: 'b' });
  await settle();
  stop();
  puts[0]('thumb://a');
  await settle();
  expect(file('a').thumbnailUrl).toBe('thumb://a');
  expect(useLiveThumbnail.getState()).toEqual({ fileId: null, saving: new Set() });
  expect(releases[0]).toHaveBeenCalledOnce();
  detach();
  expect(small.texture.destroy).toHaveBeenCalledOnce();
});

it('switching photos: a photo that never got a live render is not saved', async () => {
  start();
  edit('a', 1.2);
  useAppStore.setState({ currentId: 'b' });
  await vi.advanceTimersByTimeAsync(LIVE_SAVE_DELAY_MS * 2);
  expect(m.holdThumbnail).not.toHaveBeenCalled();
  expect(host.library.putThumbnail).not.toHaveBeenCalled();
});

it('switching photos: a small image still shown in a canvas is freed when the canvas detaches', async () => {
  const detach = attach(canvas(100, 100));
  await settle();
  processed('a');
  start();
  const [small] = smalls();
  useAppStore.setState({ currentId: 'b' });
  await settle();
  expect(useLiveThumbnail.getState().fileId).toBeNull();
  expect(small.texture.destroy).not.toHaveBeenCalled();
  detach();
  expect(renderers[0].dispose).toHaveBeenCalledOnce();
  expect(small.texture.destroy).toHaveBeenCalledOnce();
});

it('SDR always: renderers are created without the hdr option on an HDR display', async () => {
  useAppStore.setState({ displayHdr: true, displayHdrHeadroom: 4 });
  attach(canvas(100, 100));
  await settle();
  processed('a');
  start();
  useAppStore.setState({ currentId: 'b' });
  await settle();
  expect(host.library.putThumbnail).toHaveBeenCalledOnce();
  expect(m.createRenderer).toHaveBeenCalledTimes(2);
  for (const call of m.createRenderer.mock.calls) expect(call).toHaveLength(1);
});

it('failures: a failed save warns, does not throw, and lets go of the photo and the image', async () => {
  const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
  (host.library.putThumbnail as Mock).mockRejectedValue(new Error('disk full'));
  processed('a');
  start();
  const [small] = smalls();
  useAppStore.setState({ currentId: 'b' });
  await settle();
  expect(warn).toHaveBeenCalledOnce();
  expect(file('a').thumbnailStamp).toBeUndefined();
  expect(useLiveThumbnail.getState().saving).toEqual(new Set());
  expect(releases[0]).toHaveBeenCalledOnce();
  expect(small.texture.destroy).toHaveBeenCalledOnce();
});

it('failures: a grade that throws while the live render is made still releases the processed result', () => {
  const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
  vi.mocked(thumbnailGrade).mockImplementationOnce(() => { throw new Error('bad look'); });
  processed('a');
  start();
  expect(warn).toHaveBeenCalledOnce();
  expect(leases).toHaveLength(1);
  expect(leases[0].release).toHaveBeenCalledOnce();
  expect(useLiveThumbnail.getState().fileId).toBeNull();
});

it('failures: without putThumbnail the live render is drawn but never saved', async () => {
  setHost(fakeHost());
  attach(canvas(100, 100));
  await settle();
  processed('a');
  start();
  expect(renderers[0].requestRender).toHaveBeenCalled();
  await vi.advanceTimersByTimeAsync(LIVE_SAVE_DELAY_MS);
  useAppStore.setState({ currentId: 'b' });
  await settle();
  expect(m.holdThumbnail).not.toHaveBeenCalled();
  expect(renderers).toHaveLength(1);
});

it('attachLiveCanvas: redraws on resize, and detaching disposes the renderer', async () => {
  const c = canvas(100, 100);
  const detach = attach(c);
  await settle();
  processed('a');
  start();
  const [small] = smalls();
  const [r] = renderers;
  observers[0].callback([{ contentRect: { width: 240, height: 90 } } as ResizeObserverEntry], {} as ResizeObserver);
  expect(r.setViewport).toHaveBeenLastCalledWith(coverViewport({ width: 240, height: 90 }, small, 'Normal', 2));
  detach();
  expect(r.dispose).toHaveBeenCalledOnce();
  expect(observers[0].disconnect).toHaveBeenCalledOnce();
  edit('a', 1.2);
  expect(r.setGrade).toHaveBeenCalledOnce();
});

it('attachLiveCanvas: a canvas detached before its renderer exists disposes it on arrival', async () => {
  processed('a');
  start();
  attach(canvas(100, 100))();
  await settle();
  expect(renderers[0].dispose).toHaveBeenCalledOnce();
  expect(renderers[0].setImage).not.toHaveBeenCalled();
});

it('stopping frees the small image and clears fileId', () => {
  processed('a');
  const stop = start();
  const [small] = smalls();
  stop();
  expect(small.texture.destroy).toHaveBeenCalledOnce();
  expect(useLiveThumbnail.getState().fileId).toBeNull();
  edit('a', 1.2);
  processed('a');
  expect(m.downsampleImage).toHaveBeenCalledOnce();
});
