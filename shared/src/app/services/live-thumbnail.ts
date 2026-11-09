/**
 * The open photo's live render: a 1/6 copy of its processed image, drawn standard range into the
 * canvases attached for that photo (its library tile and the minimap) with every grade and lens change.
 * It is saved as the photo's thumbnail LIVE_SAVE_DELAY_MS after it became ready or was last edited,
 * whichever is later, and when the user leaves the photo, if the stored thumbnail is missing or stale.
 * A left photo's canvases keep showing its last frame until that save settles.
 */
import { create } from 'zustand';
import { useAppStore, type AppState, type QueuedFile } from '@/app/store';
import { lensPickKey } from '@/app/store/lens';
import { lensRemapForFile, type ReducedFrame } from '@/app/lens/remap';
import { preloadThumbnail } from '@/app/thumbnails/preload';
import { renderThumbnailJpeg, thumbnailGrade } from '@/app/thumbnails/render';
import { thumbnailStamp } from '@/app/thumbnails/stamp';
import { coverViewport } from '@/app/thumbnails/viewport';
import type { LibraryHost } from '@/host';
import { effectiveLensEdit } from '@/lib/lens/edit';
import type { LensProfile } from '@/lib/lensfun-types';
import type { GpuImage, ProcessingResultMeta } from '@/lib/types';
import { downsampleImage } from '@/pipeline/postprocess/downsample-gpu';
import { createRenderer, isWebGpuSupported, type LensRemap, type Renderer } from '@/renderer';
import { getHost } from './host';
import { ensureLensPick } from './lens-picks';
import { acquireResult, getPipeline } from './processing';
import { holdThumbnail } from './thumbnails';

/** The live render is saved this long after it became ready or the photo was last edited. */
export const LIVE_SAVE_DELAY_MS = 3000;
/** The live render is 1/6 of the processed image, the size of a background thumbnail. */
const LIVE_FACTOR = 6;

/**
 * Which photo has a live render now, and the photos left while their live render is being saved.
 * A canvas attached for any of them has an image to show.
 */
export const useLiveThumbnail = create<{ fileId: string | null; saving: ReadonlySet<string> }>()(() => ({
  fileId: null,
  saving: new Set(),
}));

/** A small image; destroyed once it is dropped and no canvas or save uses it any more. */
interface Small {
  image: GpuImage;
  users: number;
  dropped: boolean;
}

interface Live {
  fileId: string;
  /** The result the small image was made from. */
  result: ProcessingResultMeta;
  small: Small;
  grade: ReturnType<typeof thumbnailGrade>;
  lens: LensRemap | null;
}

/** An attached canvas whose renderer exists. */
interface View {
  /** The photo whose live render it shows. */
  fileId: string;
  renderer: Renderer;
  /** The canvas's CSS size. */
  box: { width: number; height: number };
  /** The small image its renderer samples. */
  shown: Small | null;
}

interface Service {
  now: () => number;
  /** When the save is due. */
  due: number;
  timer: ReturnType<typeof setTimeout> | undefined;
}

let service: Service | null = null;
let live: Live | null = null;
/** Left photos whose live render is being saved, by id: their canvases show it until the save settles. */
const leaving = new Map<string, Live>();
const views = new Set<View>();
/** Live saves run one after another, so two never store the same photo at once. */
let saves: Promise<void> = Promise.resolve();

function retain(small: Small): void {
  small.users++;
}

function unretain(small: Small): void {
  small.users--;
  if (small.dropped && small.users === 0) small.image.texture.destroy();
}

function drop(small: Small): void {
  if (small.dropped) return;
  small.dropped = true;
  if (small.users === 0) small.image.texture.destroy();
}

function reducedFrame(image: GpuImage): ReducedFrame {
  return { factor: LIVE_FACTOR, originX: 0, originY: 0, width: image.width, height: image.height };
}

/** The live render's lens remap; a hand-picked lens that isn't loaded is requested, and arrives with the picks. */
function liveLens(file: QueuedFile, entry: Live, picks: Record<string, LensProfile>): LensRemap | null {
  const { source } = effectiveLensEdit(file.edit);
  if (typeof source === 'object') ensureLensPick(file.id, source.lensfun);
  return lensRemapForFile({ ...file, result: entry.result }, picks, reducedFrame(entry.small.image));
}

/** What a canvas attached for the photo shows: its live render, or the one being saved after it was left. */
function shownFor(fileId: string): Live | undefined {
  return live?.fileId === fileId ? live : leaving.get(fileId);
}

function viewportOf(view: View, entry: Live) {
  return coverViewport(view.box, entry.small.image, entry.result.exportData.orientation, window.devicePixelRatio || 1);
}

/** Shows the live render in one canvas. */
function draw(view: View, entry: Live): void {
  const { renderer } = view;
  if (view.shown !== entry.small) {
    renderer.setImage(entry.small.image);
    retain(entry.small);
    if (view.shown) unretain(view.shown);
    view.shown = entry.small;
  }
  renderer.setGrade(entry.grade.cfg, entry.grade.ts);
  renderer.setLens(entry.lens);
  renderer.setViewport(viewportOf(view, entry));
  renderer.requestRender();
}

/** Moves the save to LIVE_SAVE_DELAY_MS from now. */
function touch(self: Service): void {
  self.due = self.now() + LIVE_SAVE_DELAY_MS;
  self.timer ??= setTimeout(() => fire(self), LIVE_SAVE_DELAY_MS);
}

function fire(self: Service): void {
  self.timer = undefined;
  if (service !== self || !live) return;
  const wait = self.due - self.now();
  if (wait > 0) {
    self.timer = setTimeout(() => fire(self), wait);
    return;
  }
  requestSave(live);
}

/**
 * Makes the photo's live render from its processed result and shows it in the canvases attached for the photo.
 * False when no result matching the store's is published (between a run's publish and the store's update, or after eviction).
 */
function build(self: Service, file: QueuedFile, picks: Record<string, LensProfile>): boolean {
  const lease = acquireResult(file.id);
  if (!lease) return false;
  const { meta: result, gpu } = lease.image;
  let grade: ReturnType<typeof thumbnailGrade>;
  let image: GpuImage;
  try {
    if (result !== file.result) return false;
    grade = thumbnailGrade(file.edit);
    image = downsampleImage(getPipeline().device, gpu, LIVE_FACTOR);
  } finally {
    lease.release();
  }
  // A rebuild for a new result: the old image goes once the canvases have the new one.
  const previous = live;
  const entry: Live = { fileId: file.id, result, small: { image, users: 0, dropped: false }, grade, lens: null };
  live = entry;
  if (previous) drop(previous.small);
  entry.lens = liveLens(file, entry, picks);
  if (useLiveThumbnail.getState().fileId !== file.id) useLiveThumbnail.setState({ fileId: file.id });
  for (const view of views) if (view.fileId === file.id) draw(view, entry);
  touch(self);
  return true;
}

/** The live photo is no longer open: save it if needed, then free its image. Until the save settles, its canvases keep it. */
function leave(self: Service, entry: Live): void {
  clearTimeout(self.timer);
  self.timer = undefined;
  live = null;
  const { fileId } = entry;
  const saved = requestSave(entry, () => {
    // Left again meanwhile: the later save keeps it.
    if (leaving.get(fileId) !== entry) return;
    leaving.delete(fileId);
    useLiveThumbnail.setState({ saving: new Set(leaving.keys()) });
  });
  if (saved) leaving.set(fileId, entry);
  useLiveThumbnail.setState({ fileId: null, saving: new Set(leaving.keys()) });
  drop(entry.small);
}

/** The photo, if its stored thumbnail is missing or stale and the live render would show it complete. */
function saveTarget(fileId: string): { file: QueuedFile; stamp: string; picks: Record<string, LensProfile> } | null {
  const { files, lensPicks } = useAppStore.getState();
  const file = files.find((f) => f.id === fileId);
  if (!file) return null;
  const stamp = thumbnailStamp(file);
  if (stamp === null || stamp === file.thumbnailStamp) return null;
  // A hand-picked lens that isn't loaded yet would be missing from the render.
  const { source } = effectiveLensEdit(file.edit);
  if (typeof source === 'object' && !(lensPickKey(source.lensfun.file, source.lensfun.model) in lensPicks)) return null;
  return { file, stamp, picks: lensPicks };
}

/**
 * Queues a save of the live render if it is needed, and says whether it did. Until the save settles
 * (stored, failed or found unneeded), the photo is held from the background scheduler (so it can't
 * overwrite this render with a binned one) and the image is kept; then `settled` runs.
 */
function requestSave(entry: Live, settled?: () => void): boolean {
  const library = getHost().library;
  if (!library.putThumbnail || !saveTarget(entry.fileId)) return false;
  const release = holdThumbnail(entry.fileId);
  retain(entry.small);
  saves = saves
    .then(() => save(entry, library))
    .finally(() => {
      settled?.();
      unretain(entry.small);
      release();
    })
    .catch((error: unknown) => console.warn(`Saving the live thumbnail of ${entry.fileId} failed:`, error));
  return true;
}

async function save(entry: Live, library: LibraryHost): Promise<void> {
  // Checked again: an earlier save may have stored it meanwhile.
  const target = saveTarget(entry.fileId);
  if (!target) return;
  const { file, stamp, picks } = target;
  const { image } = entry.small;
  const lens = lensRemapForFile({ ...file, result: entry.result }, picks, reducedFrame(image));
  const jpeg = await renderThumbnailJpeg(image, entry.result.exportData.orientation, file.edit, lens);
  const url = await library.putThumbnail!(file.id, jpeg, stamp, file.sourceVersion);
  await preloadThumbnail(url);
  useAppStore.getState().setRenderedThumbnail(file.id, url, stamp);
}

/** Follows the open photo: its result, edits and lens; and leaves it when another opens. */
function update(self: Service, state: AppState, before: AppState | null): void {
  const file = state.files.find((f) => f.id === state.currentId);
  if (live && live.fileId !== file?.id) leave(self, live);
  if (!file) return;
  if (file.result && file.result !== live?.result && build(self, file, state.lensPicks)) return;
  const was = before?.files.find((f) => f.id === file.id);
  if (!live || !before || !was) return;
  const graded = file.edit.lookPreset !== was.edit.lookPreset || file.edit.openDrtOverrides !== was.edit.openDrtOverrides
    || file.edit.preProcessOverrides !== was.edit.preProcessOverrides;
  const lensed = file.edit.lens !== was.edit.lens || file.lensProfile !== was.lensProfile || state.lensPicks !== before.lensPicks;
  if (!graded && !lensed) return;
  const entry = live;
  if (graded) entry.grade = thumbnailGrade(file.edit);
  if (lensed) entry.lens = liveLens(file, entry, state.lensPicks);
  for (const { fileId, renderer } of views) {
    if (fileId !== entry.fileId) continue;
    if (graded) renderer.setGrade(entry.grade.cfg, entry.grade.ts);
    if (lensed) renderer.setLens(entry.lens);
    renderer.requestRender();
  }
  touch(self);
}

/**
 * Draws the photo's live render into a canvas, covering its CSS size, until the returned function is
 * called; after the photo is left, the render being saved. Renders standard range whatever the display.
 */
export function attachLiveCanvas(canvas: HTMLCanvasElement, fileId: string): () => void {
  let box = { width: canvas.clientWidth, height: canvas.clientHeight };
  let view: View | null = null;
  let detached = false;
  const observer = new ResizeObserver((entries) => {
    const rect = entries[entries.length - 1]?.contentRect;
    if (!rect) return;
    box = { width: rect.width, height: rect.height };
    if (!view) return;
    view.box = box;
    const entry = shownFor(fileId);
    if (entry && view.shown === entry.small) {
      view.renderer.setViewport(viewportOf(view, entry));
      view.renderer.requestRender();
    }
  });
  observer.observe(canvas);
  if (isWebGpuSupported()) {
    createRenderer(canvas)
      .then((renderer) => {
        if (detached) {
          renderer.dispose();
          return;
        }
        view = { fileId, renderer, box, shown: null };
        views.add(view);
        const entry = shownFor(fileId);
        if (entry) draw(view, entry);
      })
      .catch((error: unknown) => console.warn('The live thumbnail canvas failed:', error));
  }
  return () => {
    if (detached) return;
    detached = true;
    observer.disconnect();
    if (!view) return;
    views.delete(view);
    view.renderer.dispose();
    if (view.shown) unretain(view.shown);
  };
}

/** Starts following the open photo. The returned function stops it and frees the live render, unsaved. */
export function startLiveThumbnail(deps: { now?: () => number } = {}): () => void {
  const self: Service = { now: deps.now ?? (() => performance.now()), due: 0, timer: undefined };
  service = self;
  const guarded = (state: AppState, before: AppState | null) => {
    try {
      update(self, state, before);
    } catch (error) {
      console.warn('The live thumbnail failed:', error);
    }
  };
  const unsubscribe = useAppStore.subscribe((state, before) => {
    if (service !== self) return;
    if (state.files === before.files && state.currentId === before.currentId && state.lensPicks === before.lensPicks) return;
    guarded(state, before);
  });
  guarded(useAppStore.getState(), null);
  return () => {
    unsubscribe();
    clearTimeout(self.timer);
    self.timer = undefined;
    if (service !== self) return;
    service = null;
    if (live) {
      drop(live.small);
      live = null;
    }
    useLiveThumbnail.setState({ fileId: null });
  };
}
