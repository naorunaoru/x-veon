import type { FolderRef, LibrarySnapshot } from '@/host';
import { useAppStore } from '@/app/store';
import { fromLibraryPhoto, mergeLibraryPhoto } from '@/app/store/photo';
import { prune } from '@/app/selection';
import { matchLens } from '@/app/lens/lensfun';
import { discardResult } from './processing';
import { cancelQueuedExports } from './export-batch';
import { getHost } from './host';
import {
  cancelPhotoSave, pausePersistence, resumePersistence, flushPersistence, restoreFromLedger, retryUnsaved,
} from './persistence';
let clearing = false;
let suspended = false;
let folderGeneration = 0, issued = 0, accepted = 0;
let dispatch = Promise.resolve();
/** Lets startup reject a restore overtaken by an accepted folder choice. */
export function folderSwitchVersion(): number { return folderGeneration; }
/** Every folder entry point shares this ordering and stale-result guard. */
export async function switchFolder(load: () => Promise<LibrarySnapshot | null>): Promise<void> {
  if (clearing || suspended) return;
  const order = ++issued;
  // Only order flush → host invocation. Picker/list completion stays concurrent,
  // so a later valid choice can supersede an earlier unresolved picker.
  const prepared = dispatch.then(async () => {
    await flushPersistence();
    if (order < accepted || clearing || suspended) return null;
    return { loading: load() };
  });
  dispatch = prepared.then(() => {}, () => {});
  const pending = await prepared;
  if (!pending) return;
  const snapshot = await pending.loading;
  if (!snapshot) return;
  if (order < accepted || clearing || suspended) {
    getHost().library.release?.(snapshot.photos);
    return;
  }
  accepted = order; ++folderGeneration;
  cancelQueuedExports();
  const state = useAppStore.getState();
  const files = snapshot.photos.map(photo => restoreFromLedger(fromLibraryPhoto(photo)));
  for (const file of state.files) discardResult(file.id);
  useAppStore.setState({
    files, folder: snapshot.folder ?? null,
    currentId: snapshot.selectedIds?.[0] ?? files[0]?.id ?? null,
    selectedIds: [], selectionAnchor: null,
    // The processing service clears its busy gate when the discarded run settles.
    hydrationVersion: state.hydrationVersion + 1,
  });
  for (const photo of snapshot.photos) matchLensFor(photo.id);
}
export async function openFolder(folder?: FolderRef): Promise<void> {
  const library = getHost().library;
  if (library.openFolder) await switchFolder(() => library.openFolder!(folder));
}
export async function importFiles(files: File[]): Promise<void> {
  if (clearing || suspended) return;
  try {
    if (getHost().library.openFolder) {
      await switchFolder(() => getHost().library.addFiles(files));
      return;
    }
    const snapshot = await getHost().library.addFiles(files);
    if (!snapshot || clearing || suspended) return;
    const state = useAppStore.getState();
    state.addFiles(
      snapshot.photos.filter((p) => !state.files.some((f) => f.id === p.id)).map(fromLibraryPhoto),
    );
    if (snapshot.selectedIds?.[0]) useAppStore.getState().setCurrent(snapshot.selectedIds[0]);
    for (const photo of snapshot.photos) matchLensFor(photo.id);
  } catch (error) {
    console.warn('RAW import failed:', error);
  }
}
export function startLibraryWatching(): () => void {
  return (
    getHost().library.onChange?.(({ snapshot, kind }) => {
      if (clearing || suspended) return;
      if (snapshot.folder?.id !== useAppStore.getState().folder?.id) return;
      if (kind === 'facts') {
        useAppStore.setState((state) => ({
          files: state.files.map((file) => {
            const photo = snapshot.photos.find((p) => p.id === file.id);
            if (!photo) return file;
            return {
              ...file,
              thumbnailUrl: photo.thumbnailUrl,
              thumbnailStamp: photo.thumbnailStamp,
              metadata: photo.facts.metadata,
              ...(photo.editing === 'session'
                ? { editing: photo.editing, editingNote: photo.editingNote }
                : {}),
            };
          }),
        }));
      } else {
        const state = useAppStore.getState();
        const live = new Map(state.files.map(file => [file.id, file]));
        const files = snapshot.photos.map(photo => {
          const incoming = restoreFromLedger(fromLibraryPhoto(photo));
          const previous = live.get(photo.id); live.delete(photo.id);
          if (!previous) return incoming;
          const merged = mergeLibraryPhoto(previous, incoming, state);
          if (merged.invalidate) discardResult(photo.id);
          return merged.file;
        });
        for (const id of live.keys()) discardResult(id);
        const selection = snapshot.selectedIds?.[0] ?? state.currentId;
        // A rescan of the same folder keeps the selection, minus photos that left it.
        const before = { currentId: state.currentId, selectedIds: state.selectedIds, anchorId: state.selectionAnchor };
        const kept = prune(before, new Set(files.map(f => f.id)));
        useAppStore.setState({ files, hydrationVersion: state.hydrationVersion + 1,
          currentId: files.some(f => f.id === selection) ? selection : files[0]?.id ?? null,
          ...(kept === before ? {} : { selectedIds: kept.selectedIds, selectionAnchor: kept.anchorId }) });
        retryUnsaved();
      }
      for (const photo of snapshot.photos) matchLensFor(photo.id);
    }) ?? (() => {})
  );
}
export function matchLensFor(fileId: string): void {
  const state = useAppStore.getState();
  const file = state.files.find((f) => f.id === fileId);
  if (!file) return;
  const { metadata } = file;
  if (!metadata?.lensModel) {
    // A new import has no lens model until the decode result arrives: only a decoded photo is known to have none.
    if (file.result) state.markLensMatched(fileId);
    return;
  }
  // A stored profile without the calibration crop factor predates the calibration fields: it is matched again.
  if (typeof file.lensProfile?.calibCropfactor === 'number') {
    state.markLensMatched(fileId);
    return;
  }
  void matchLens(metadata.camera, metadata.lensModel)
    .then((profile) => {
      if (profile && !clearing) useAppStore.getState().setFileLensProfile(fileId, profile);
    })
    .catch((error) => console.warn('Lens match failed:', error))
    .finally(() => useAppStore.getState().markLensMatched(fileId));
}
export async function removeFile(id: string): Promise<void> {
  const remove = getHost().library.remove;
  if (!remove || clearing || suspended) return;
  discardResult(id);
  useAppStore.getState().removeFile(id);
  await cancelPhotoSave(id);
  await remove(id).catch((error) => console.warn('Library removal failed:', error));
}
export async function clearLibrary(): Promise<void> {
  const clear = getHost().library.clear;
  if (!clear || clearing) return;
  clearing = true;
  ++folderGeneration; accepted = ++issued;
  try {
    cancelQueuedExports();
    await pausePersistence();
    for (const file of useAppStore.getState().files) discardResult(file.id);
    await clear();
    useAppStore.setState({ files: [], currentId: null, selectedIds: [], selectionAnchor: null });
    suspended = false;
    resumePersistence();
  } catch (error) {
    // A blocked IDB delete cannot be cancelled. Reopening here would stall behind it.
    // Keep writers/imports suspended until Clear is retried or the app is reloaded.
    suspended = true;
    useAppStore.setState({ files: [], currentId: null, selectedIds: [], selectionAnchor: null });
    throw error;
  } finally {
    clearing = false;
  }
}
