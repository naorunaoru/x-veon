import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { useAppStore, type QueuedFile } from '@/app/store';
import { lensPickKey } from '@/app/store/lens';
import { fromLibraryPhoto, processingKey } from '@/app/store/photo';
import { thumbnailStamp } from '@/app/thumbnails/stamp';
import { DEFAULT_LENS_EDIT } from '@/lib/lens/edit';
import type { LensProfile } from '@/lib/lensfun-types';
import { fakeHost, fakePhoto } from '@/test/fake-host';
import { setHost } from './host';
import { EDIT_QUIET_MS, holdThumbnail, setVisibleThumbnails, startThumbnails } from './thumbnails';

const m = vi.hoisted(() => ({
  isProcessing: vi.fn(() => false),
  getPipeline: vi.fn(),
  ensureLensPick: vi.fn(),
  renderBackgroundThumbnail: vi.fn(),
  thumbnailDecoder: vi.fn(),
  preloadThumbnail: vi.fn(),
}));
vi.mock('./processing', () => ({ isProcessing: m.isProcessing, getPipeline: m.getPipeline }));
vi.mock('@/app/thumbnails/preload', () => ({ preloadThumbnail: m.preloadThumbnail }));
vi.mock('./lens-picks', () => ({ ensureLensPick: m.ensureLensPick }));
vi.mock('@/app/thumbnails/background', () => ({ renderBackgroundThumbnail: m.renderBackgroundThumbnail }));
vi.mock('@/pipeline/decode/raf-decoder', () => ({ thumbnailDecoder: m.thumbnailDecoder }));

interface PendingRender {
  file: QueuedFile;
  picks: Record<string, LensProfile>;
  resolve: (jpeg: Blob) => void;
  reject: (error: Error) => void;
}
let renders: PendingRender[] = [];
const render = vi.fn(
  (file: QueuedFile, picks: Record<string, LensProfile>) =>
    new Promise<Blob>((resolve, reject) => renders.push({ file, picks, resolve, reject })),
);
const rendered = () => renders.map((r) => r.file.id);
const jpeg = new Blob(['jpeg']);
let host: ReturnType<typeof fakeHost>;
let stop: (() => void) | undefined;
const start = () => { stop = startThumbnails({ render, now: () => Date.now() }); };
const file = (id: string) => useAppStore.getState().files.find((f) => f.id === id)!;
const patchFile = (id: string, patch: (f: QueuedFile) => Partial<QueuedFile>) =>
  useAppStore.setState((s) => ({ files: s.files.map((f) => (f.id === id ? { ...f, ...patch(f) } : f)) }));
/** The open photo's current result is in place: nothing left for processing to do. */
const processed = (f: QueuedFile): Partial<QueuedFile> => ({ status: 'done', processedKey: processingKey(f, useAppStore.getState()) });
/** Lets the scheduler's promise chains settle. */
const settle = () => vi.advanceTimersByTimeAsync(0);

beforeEach(() => {
  vi.useFakeTimers();
  vi.clearAllMocks();
  m.isProcessing.mockReturnValue(false);
  m.preloadThumbnail.mockResolvedValue(undefined);
  renders = [];
  host = fakeHost({ putThumbnail: vi.fn(async (id: string, _jpeg: Blob, stamp: string) => `thumb://${id}?${stamp}`) });
  setHost(host);
  const photos = ['a', 'b', 'c', 'd'].map((id) => ({ ...fromLibraryPhoto(fakePhoto(id)), sourceVersion: `v-${id}` }));
  useAppStore.setState({ files: photos, currentId: 'a', processingFileId: null, lensPicks: {}, initialized: true });
  patchFile('a', processed);
});
afterEach(() => {
  stop?.();
  stop = undefined;
  setVisibleThumbnails([]);
  vi.restoreAllMocks();
  vi.useRealTimers();
});

it('renders visible stale photos only: never the open one, an up-to-date one, or one whose lens match is pending', async () => {
  patchFile('b', (f) => ({ thumbnailStamp: thumbnailStamp(f)! }));
  patchFile('c', () => ({ metadata: { camera: 'X-T3', lensModel: 'XF35mmF2 R WR', focalLength: 35, fNumber: 2 }, lensMatched: false }));
  start();
  setVisibleThumbnails(['a', 'b', 'c']);
  await settle();
  expect(render).not.toHaveBeenCalled();
  setVisibleThumbnails(['a', 'b', 'c', 'd']);
  expect(rendered()).toEqual(['d']);
  renders[0].resolve(jpeg);
  await settle();
  useAppStore.getState().markLensMatched('c');
  expect(rendered()).toEqual(['d', 'c']);
});

it('requests a hand-picked lens and skips the photo until the pick arrives', async () => {
  const choice = { file: 'mil-fujifilm.json', model: 'XF35mmF2 R WR' };
  patchFile('b', (f) => ({ edit: { ...f.edit, lens: { ...DEFAULT_LENS_EDIT, source: { lensfun: choice } } } }));
  start();
  setVisibleThumbnails(['b', 'c']);
  expect(m.ensureLensPick).toHaveBeenCalledWith('b', choice);
  expect(rendered()).toEqual(['c']);
  renders[0].resolve(jpeg);
  await settle();
  expect(rendered()).toEqual(['c']);
  const profile = { lensModel: choice.model } as LensProfile;
  useAppStore.getState().setLensPick(lensPickKey(choice.file, choice.model), profile);
  expect(rendered()).toEqual(['c', 'b']);
  expect(renders[1].picks).toEqual({ [lensPickKey(choice.file, choice.model)]: profile });
});

it('renders top to bottom, one at a time', async () => {
  start();
  setVisibleThumbnails(['d', 'b', 'c']);
  expect(rendered()).toEqual(['d']);
  setVisibleThumbnails(['d', 'b', 'c']);
  expect(rendered()).toEqual(['d']);
  renders[0].resolve(jpeg);
  await settle();
  expect(rendered()).toEqual(['d', 'b']);
  renders[1].resolve(jpeg);
  await settle();
  expect(rendered()).toEqual(['d', 'b', 'c']);
});

it('drops a queued photo that leaves view and finishes the one already started', async () => {
  start();
  setVisibleThumbnails(['b', 'c', 'd']);
  setVisibleThumbnails(['d']);
  renders[0].resolve(jpeg);
  await settle();
  expect(host.library.putThumbnail).toHaveBeenCalledWith('b', jpeg, expect.any(String), 'v-b');
  expect(rendered()).toEqual(['b', 'd']);
  renders[1].resolve(jpeg);
  await settle();
  expect(rendered()).toEqual(['b', 'd']);
});

it('waits while a photo processes and for a quiet period after an edit of the open photo', async () => {
  start();
  useAppStore.getState().setProcessingFileId('a');
  setVisibleThumbnails(['b']);
  expect(render).not.toHaveBeenCalled();
  m.isProcessing.mockReturnValue(true);
  useAppStore.getState().setProcessingFileId(null);
  expect(render).not.toHaveBeenCalled();
  m.isProcessing.mockReturnValue(false);
  useAppStore.getState().setFileRating('a', 3);
  expect(render).not.toHaveBeenCalled();
  await vi.advanceTimersByTimeAsync(EDIT_QUIET_MS - 1);
  expect(render).not.toHaveBeenCalled();
  await vi.advanceTimersByTimeAsync(1);
  expect(rendered()).toEqual(['b']);
});

it('waits while the open photo still needs processing', () => {
  patchFile('a', () => ({ status: 'queued' }));
  start();
  setVisibleThumbnails(['b']);
  expect(render).not.toHaveBeenCalled();
  patchFile('a', processed);
  expect(rendered()).toEqual(['b']);
});

it('stores nothing for a photo removed or changed mid-render, and renders a changed one again', async () => {
  const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
  start();
  setVisibleThumbnails(['b', 'c']);
  useAppStore.getState().removeFile('b');
  renders[0].resolve(jpeg);
  await settle();
  expect(rendered()).toEqual(['b', 'c']);
  patchFile('c', (f) => ({ edit: { ...f.edit, lookPreset: 'colorful' } }));
  renders[1].resolve(jpeg);
  await settle();
  expect(host.library.putThumbnail).not.toHaveBeenCalled();
  expect(rendered()).toEqual(['b', 'c', 'c']);
  expect(renders[2].file.edit.lookPreset).toBe('colorful');
  renders[2].resolve(jpeg);
  await settle();
  expect(host.library.putThumbnail).toHaveBeenCalledOnce();
  expect(host.library.putThumbnail).toHaveBeenCalledWith('c', jpeg, thumbnailStamp(file('c')), 'v-c');
  expect(warn).not.toHaveBeenCalled();
});

it('stores the thumbnail through the host, then shows it on the tile', async () => {
  start();
  setVisibleThumbnails(['b']);
  const stamp = thumbnailStamp(file('b'))!;
  renders[0].resolve(jpeg);
  await settle();
  expect(host.library.putThumbnail).toHaveBeenCalledWith('b', jpeg, stamp, 'v-b');
  expect(file('b')).toMatchObject({ thumbnailUrl: `thumb://b?${stamp}`, thumbnailStamp: stamp });
  expect(rendered()).toEqual(['b']);
});

it('shows a stored thumbnail on the tile only once it is decoded', async () => {
  let decoded!: () => void;
  m.preloadThumbnail.mockReturnValueOnce(new Promise<void>((resolve) => { decoded = resolve; }));
  start();
  setVisibleThumbnails(['b']);
  const stamp = thumbnailStamp(file('b'))!;
  renders[0].resolve(jpeg);
  await settle();
  expect(m.preloadThumbnail).toHaveBeenCalledExactlyOnceWith(`thumb://b?${stamp}`);
  expect(file('b').thumbnailStamp).toBeUndefined();
  decoded();
  await settle();
  expect(file('b')).toMatchObject({ thumbnailUrl: `thumb://b?${stamp}`, thumbnailStamp: stamp });
});

it('warns on a failed render or store, skips that photo while its source is unchanged, and moves on', async () => {
  const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
  vi.mocked(host.library.putThumbnail!).mockRejectedValueOnce(new Error('disk full'));
  start();
  setVisibleThumbnails(['b', 'c', 'd']);
  renders[0].reject(new Error('unsupported raw'));
  await settle();
  expect(rendered()).toEqual(['b', 'c']);
  renders[1].resolve(jpeg);
  await settle();
  expect(warn).toHaveBeenCalledTimes(2);
  expect(rendered()).toEqual(['b', 'c', 'd']);
  renders[2].resolve(jpeg);
  await settle();
  setVisibleThumbnails(['b', 'c', 'd']);
  expect(rendered()).toEqual(['b', 'c', 'd']);
  patchFile('b', () => ({ sourceVersion: 'v-b2' }));
  expect(rendered()).toEqual(['b', 'c', 'd', 'b']);
});

it('tries a failed photo again once its edit changes', async () => {
  vi.spyOn(console, 'warn').mockImplementation(() => {});
  start();
  setVisibleThumbnails(['b']);
  renders[0].reject(new Error('read failed'));
  await settle();
  setVisibleThumbnails(['b']);
  expect(rendered()).toEqual(['b']);
  patchFile('b', (f) => ({ edit: { ...f.edit, lookPreset: 'colorful' } }));
  expect(rendered()).toEqual(['b', 'b']);
  expect(renders[1].file.edit.lookPreset).toBe('colorful');
});

it('does nothing without host thumbnail storage, or before the pipeline is ready', async () => {
  setHost(fakeHost());
  start();
  setVisibleThumbnails(['b']);
  await settle();
  expect(render).not.toHaveBeenCalled();
  stop!();

  setHost(host);
  useAppStore.setState({ initialized: false });
  start();
  setVisibleThumbnails(['b']);
  await settle();
  expect(render).not.toHaveBeenCalled();
  useAppStore.getState().setInitialized('webgpu');
  expect(rendered()).toEqual(['b']);
});

it('renders from the raw with the thumbnail decoder on the pipeline device by default', async () => {
  const bytes = new ArrayBuffer(8);
  const decoder = { name: 'thumbnail decoder' };
  const device = { name: 'device' };
  vi.mocked(host.library.readRaw).mockResolvedValue(bytes);
  m.thumbnailDecoder.mockReturnValue(decoder);
  m.getPipeline.mockReturnValue({ device });
  m.renderBackgroundThumbnail.mockResolvedValue(jpeg);
  stop = startThumbnails();
  setVisibleThumbnails(['b']);
  await settle();
  expect(host.library.readRaw).toHaveBeenCalledWith('b');
  expect(m.renderBackgroundThumbnail).toHaveBeenCalledWith(expect.objectContaining({ id: 'b' }), {}, bytes, decoder, device);
  expect(host.library.putThumbnail).toHaveBeenCalledWith('b', jpeg, expect.any(String), 'v-b');
});

it('skips a held photo, even one already queued, until its hold is released', async () => {
  start();
  setVisibleThumbnails(['c', 'b', 'd']);
  const release = holdThumbnail('b');
  renders[0].resolve(jpeg);
  await settle();
  expect(rendered()).toEqual(['c', 'd']);
  renders[1].resolve(jpeg);
  await settle();
  expect(rendered()).toEqual(['c', 'd']);
  release();
  expect(rendered()).toEqual(['c', 'd', 'b']);
});

it('needs every hold released; releasing one twice is harmless', () => {
  start();
  const first = holdThumbnail('b');
  const second = holdThumbnail('b');
  setVisibleThumbnails(['b']);
  first();
  first();
  expect(render).not.toHaveBeenCalled();
  second();
  expect(rendered()).toEqual(['b']);
});
