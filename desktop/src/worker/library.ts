import fs from 'node:fs/promises';
import { constants } from 'node:fs';
import path from 'node:path';
import type { LibraryPhoto, PhotoEdit, PhotoFacts, PhotoId, Rating } from '@/host';
import { defaultPhotoEdit } from '@/app/photo-edit';
import { photoId } from './ids';
import { photoUrl } from '../protocol/photo-url';
import { listFolder } from './folder';
import type { FolderEntry } from './folder';
import { createRoots } from './roots';
import { writeFileAtomic, removeIfExists } from './atomic-write';
import { createCache, queuedFacts } from './cache';
import { ensureHead } from './thumbnails';
import { readSidecar, mergeSidecar } from './xmp';

export interface WorkerLibrary {
 list(folderPath: string, folderId: string): AsyncIterable<{ photos: LibraryPhoto[]; registry: [PhotoId, string][] }>;
 register(entries: [PhotoId, string][]): void;
 setRoots(realRoots: string[]): void;
 saveEdit(id: PhotoId, edit: PhotoEdit, rating: Rating): Promise<void>;
 saveFacts(id: PhotoId, facts: PhotoFacts): Promise<void>;
 thumbnail(id: PhotoId): Promise<{ path: string | null; facts: PhotoFacts | null; sourceVersion?: string }>;
 putRenderedThumbnail(id: PhotoId, jpeg: Uint8Array, stamp: string, sourceVersion?: string): Promise<void>;
}

function message(error: unknown): string { return error instanceof Error ? error.message : String(error); }

async function sidecarText(target: string): Promise<string | null> {
  try {
    const stat = await fs.lstat(target);
    if (stat.isSymbolicLink()) throw new Error('The sidecar is a symlink');
    if (!stat.isFile()) throw new Error('The sidecar is not a regular file');
    return await fs.readFile(target, 'utf8');
  } catch (error) { if ((error as NodeJS.ErrnoException).code === 'ENOENT') return null; throw error; }
}

export function createWorkerLibrary(opts: { sessionKey: Buffer; cacheDir: string }): WorkerLibrary {
  const sessionKey = Buffer.from(opts.sessionKey);
  const registry = new Map<PhotoId, string>();
  const roots = createRoots();
  const cache = createCache({ dir: opts.cacheDir });
  function registered(id: PhotoId): string {
    const file = registry.get(id);
    if (!file) throw new Error('The photo is not registered');
    return file;
  }
  async function currentEntry(id: PhotoId): Promise<FolderEntry> {
    const file = registered(id);
    const stat = await fs.stat(file);
    return { path: file, name: path.basename(file), size: stat.size, mtimeMs: stat.mtimeMs };
  }
  return {
    async *list(folderPath, _folderId) {
      const entries = await listFolder(folderPath);
      let folderNote: string | null = null;
      try { if (process.platform !== 'win32') await fs.access(folderPath, constants.W_OK); }
      catch (error) { folderNote = `This folder can't be written: ${message(error)}`; }
      for (let offset = 0; offset < entries.length; offset += 250) {
        const photos: LibraryPhoto[] = [];
        const batchRegistry: [PhotoId, string][] = [];
        for (const entry of entries.slice(offset, offset + 250)) {
          const id = photoId(sessionKey, entry.path);
          let edit = defaultPhotoEdit();
          let rating: Rating = 0;
          let editing: LibraryPhoto['editing'] = folderNote ? 'session' : 'saved';
          let editingNote = folderNote;
          try {
            const state = readSidecar(await sidecarText(entry.path + '.xmp'));
            if (state.kind === 'ok' || state.kind === 'newer') { edit = state.edit; rating = state.rating; }
            if (state.kind === 'unreadable' || state.kind === 'newer') {
              editing = 'view-only';
              editingNote = state.kind === 'unreadable' ? `Sidecar is unreadable: ${state.reason}` : `Sidecar uses newer schema ${state.schemaVersion}`;
            }
          } catch (error) { editing = 'view-only'; editingNote = `Sidecar is unreadable: ${message(error)}`; }
          const key = cache.key(entry);
          const facts = await cache.getFacts(key) ?? queuedFacts();
          const rendered = await cache.getRendered(key);
          photos.push({ id, name: entry.name.replace(/\.[^.]+$/, ''), originalName: entry.name, fileSize: entry.size, sourceVersion: key, thumbnailUrl: rendered ? photoUrl('thumb', id, rendered.stamp) : `xveon-photo://thumb/${id}`, ...(rendered ? { thumbnailStamp: rendered.stamp } : {}), edit, facts, rating, editing, editingNote });
          registry.set(id, entry.path);
          batchRegistry.push([id, entry.path]);
        }
        yield { photos, registry: batchRegistry };
      }
    },
    register(entries) {
      for (const [id, file] of entries) {
        if (photoId(sessionKey, file) !== id) throw new Error('Photo ID does not match its registered path');
      }
      for (const [id, file] of entries) registry.set(id, path.resolve(file));
    },
    setRoots: roots.set,
    async saveEdit(id, edit, rating) {
      const raw = registered(id);
      try {
        const checked = await roots.checkWrite(raw);
        const existing = await sidecarText(checked.sidecarPath);
        const merged = mergeSidecar(existing, edit, rating);
        if (merged === existing) return;
        const current = await roots.checkWrite(raw);
        if (current.sidecarPath !== checked.sidecarPath || current.dev !== checked.dev || current.ino !== checked.ino) throw new Error('The photo is no longer in its folder');
        if (merged === null) await removeIfExists(current.sidecarPath, checked);
        else await writeFileAtomic(current.sidecarPath, merged, { directory: checked });
      } catch (error) {
        const failedPath = (error as NodeJS.ErrnoException)?.path;
        const temporary = typeof failedPath === 'string' && path.dirname(failedPath) === path.dirname(raw)
          && /^\.xveon\.[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}\.tmp$/.test(path.basename(failedPath));
        const detail = temporary ? message(error).replaceAll(failedPath, raw + '.xmp') : message(error);
        throw new Error(`Could not save edits for ${path.basename(raw)} in ${path.dirname(raw)}: ${detail}`, { cause: error });
      }
    },
    async saveFacts(id, facts) {
      await cache.putFacts(cache.key(await currentEntry(id)), facts);
    },
    async thumbnail(id) {
      const entry = await currentEntry(id);
      const head = await ensureHead(entry, cache);
      const key = cache.key(entry);
      const facts = await cache.getFacts(key);
      const rendered = await cache.getRendered(key);
      return { path: rendered?.path ?? head.thumbnail, facts, sourceVersion: key };
    },
    async putRenderedThumbnail(id, jpeg, stamp, sourceVersion) {
      const key = cache.key(await currentEntry(id));
      if (sourceVersion !== undefined && sourceVersion !== key) throw new Error('The RAW changed while its thumbnail was rendered');
      await cache.putRendered(key, jpeg, stamp);
    },
  };
}
