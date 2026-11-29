/**
 * Renders app thumbnails for the visible library tiles in the background: one photo at a time,
 * top to bottom, for photos whose stored thumbnail is missing or stale. The open photo is left to
 * its live render. Renders wait while a photo processes, while the open photo still needs
 * processing, and while the open photo is being edited.
 */
import { useAppStore, type AppState, type QueuedFile } from '@/app/store';
import { lensPickKey } from '@/app/store/lens';
import { needsProcessing } from '@/app/store/photo';
import { renderBackgroundThumbnail } from '@/app/thumbnails/background';
import { preloadThumbnail } from '@/app/thumbnails/preload';
import { thumbnailStamp } from '@/app/thumbnails/stamp';
import { effectiveLensEdit } from '@/lib/lens/edit';
import type { LensProfile } from '@/lib/lensfun-types';
import { thumbnailDecoder } from '@/pipeline/decode/raf-decoder';
import { getHost } from './host';
import { ensureLensPick } from './lens-picks';
import { getPipeline, isProcessing } from './processing';

/** No background render starts this soon after the open photo's last edit. */
export const EDIT_QUIET_MS = 500;

type Render = (file: QueuedFile, picks: Record<string, LensProfile>) => Promise<Blob>;

interface Scheduler {
  render: Render;
  now: () => number;
  /** The photo being rendered. */
  running: string | null;
  /** When the open photo's editRevision last changed. */
  lastEdit: number;
  timer: ReturnType<typeof setTimeout> | undefined;
  /** Photos whose render or store failed, by id, with the source version and stamp that failed. */
  failed: Map<string, { sourceVersion: string | undefined; stamp: string }>;
}

let scheduler: Scheduler | null = null;
/** Ids of the visible tiles, top to bottom. */
let visible: readonly string[] = [];
/** Photos another path is saving a thumbnail for, with how many holds each has. */
const holds = new Map<string, number>();

/** Reports the visible tiles' photo ids, top to bottom. Queued photos that left view are dropped. */
export function setVisibleThumbnails(ids: readonly string[]): void {
  visible = [...ids];
  pump();
}

/**
 * Keeps the scheduler off a photo, queued or not, until the returned release is called; holds nest.
 * A render already started finishes.
 */
export function holdThumbnail(id: string): () => void {
  holds.set(id, (holds.get(id) ?? 0) + 1);
  let released = false;
  return () => {
    if (released) return;
    released = true;
    const count = (holds.get(id) ?? 1) - 1;
    if (count > 0) holds.set(id, count);
    else holds.delete(id);
    pump();
  };
}

async function renderFromRaw(file: QueuedFile, picks: Record<string, LensProfile>): Promise<Blob> {
  const bytes = await getHost().library.readRaw(file.id);
  return renderBackgroundThumbnail(file, picks, bytes, thumbnailDecoder(), getPipeline().device);
}

/** Starts the scheduler; it renders once the app is initialised. Without host thumbnail storage it does nothing. */
export function startThumbnails(deps: { render?: Render; now?: () => number } = {}): () => void {
  if (!getHost().library.putThumbnail) return () => {};
  const self: Scheduler = {
    render: deps.render ?? renderFromRaw,
    now: deps.now ?? (() => performance.now()),
    running: null,
    lastEdit: -Infinity,
    timer: undefined,
    failed: new Map(),
  };
  scheduler = self;
  const unsubscribe = useAppStore.subscribe((state, before) => {
    if (state.currentId !== null && state.currentId === before.currentId && state.files !== before.files) {
      const revision = (files: QueuedFile[]) => files.find((f) => f.id === state.currentId)?.editRevision;
      if (revision(state.files) !== revision(before.files)) self.lastEdit = self.now();
    }
    if (
      state.files !== before.files || state.currentId !== before.currentId || state.lensPicks !== before.lensPicks
      || state.processingFileId !== before.processingFileId || state.initialized !== before.initialized
      || state.demosaicMethod !== before.demosaicMethod || state.modelSize !== before.modelSize
    ) pump();
  });
  pump();
  return () => {
    unsubscribe();
    clearTimeout(self.timer);
    if (scheduler === self) scheduler = null;
  };
}

/** The topmost visible photo to render now. A hand-picked lens that isn't loaded is requested, and its photo skipped. */
function nextCandidate(state: AppState, failed: Scheduler['failed']): { file: QueuedFile; stamp: string } | null {
  const byId = new Map(state.files.map((f) => [f.id, f]));
  for (const id of visible) {
    const file = byId.get(id);
    if (!file || id === state.currentId || holds.has(id)) continue;
    const stamp = thumbnailStamp(file);
    if (stamp === null || stamp === file.thumbnailStamp) continue;
    // A failure is final for that source and edit; a changed raw or a new edit gets another try.
    const failure = failed.get(id);
    if (failure && failure.sourceVersion === file.sourceVersion && failure.stamp === stamp) continue;
    const { source } = effectiveLensEdit(file.edit);
    if (typeof source === 'object' && !(lensPickKey(source.lensfun.file, source.lensfun.model) in state.lensPicks)) {
      ensureLensPick(id, source.lensfun);
      continue;
    }
    return { file, stamp };
  }
  return null;
}

/** Starts the next render unless one runs, a photo processes or the open photo is about to, or the open photo was just edited. */
function pump(): void {
  const self = scheduler;
  if (!self || self.running !== null) return;
  const state = useAppStore.getState();
  if (!state.initialized || state.processingFileId !== null || isProcessing()) return;
  // Opening a photo comes before its processing starts: don't take the gap.
  const current = state.files.find((f) => f.id === state.currentId);
  if (current && needsProcessing(current, state)) return;
  const wait = self.lastEdit + EDIT_QUIET_MS - self.now();
  if (wait > 0) {
    self.timer ??= setTimeout(() => {
      self.timer = undefined;
      pump();
    }, wait);
    return;
  }
  const next = nextCandidate(state, self.failed);
  if (!next) return;
  self.running = next.file.id;
  void run(self, next.file, next.stamp, state.lensPicks);
}

async function run(self: Scheduler, file: QueuedFile, stamp: string, picks: Record<string, LensProfile>): Promise<void> {
  const { id, sourceVersion } = file;
  try {
    const jpeg = await self.render(file, picks);
    if (scheduler !== self) return;
    // Removed, or its folder switched, or edited meanwhile: store nothing. An edited photo is still stale, so it comes round again.
    const latest = useAppStore.getState().files.find((f) => f.id === id);
    if (!latest || thumbnailStamp(latest) !== stamp) return;
    const url = await getHost().library.putThumbnail!(id, jpeg, stamp, sourceVersion);
    await preloadThumbnail(url);
    useAppStore.getState().setRenderedThumbnail(id, url, stamp);
  } catch (error) {
    if (scheduler !== self) return;
    console.warn(`Thumbnail of ${file.name} failed:`, error);
    self.failed.set(id, { sourceVersion, stamp });
  } finally {
    self.running = null;
    pump();
  }
}
