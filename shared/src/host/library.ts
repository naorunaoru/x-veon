import type { CfaType, DemosaicMethod, LookPreset, ModelIdentity, SerializableResultMeta } from '@/lib/types';
import type { OpenDrtConfig, PreProcessConfig } from '@/renderer/grading/opendrt-params';
import type { QuickMetadata } from '@/pipeline/decode/raf-thumbnail';
import type { LensProfile } from '@/app/lens/lensfun';
import type { LensEdit } from '@/lib/lens/edit';
export type PhotoId = string;
export type Rating = -1 | 0 | 1 | 2 | 3 | 4 | 5;
export interface PhotoEdit {
  version: 1;
  lookPreset: LookPreset;
  openDrtOverrides: Partial<OpenDrtConfig>;
  preProcessOverrides: Partial<PreProcessConfig>;
  demosaicMethod: DemosaicMethod | null;
  model: ModelIdentity | null;
  /** Absent means the lens defaults; see effectiveLensEdit. */
  lens?: LensEdit;
}
export interface PhotoFacts {
  cfaType: CfaType | null;
  metadata: QuickMetadata | null;
  resultMeta: SerializableResultMeta | null;
  resultMethod: DemosaicMethod | null;
  lensProfile: LensProfile | null;
  status: 'queued' | 'done' | 'error';
  error: string | null;
}
export interface LibraryPhoto {
  id: PhotoId;
  name: string;
  originalName: string;
  fileSize: number;
  /** Opaque host revision of the RAW bytes; absent for immutable imported files. */
  sourceVersion?: string;
  thumbnailUrl: string | null;
  /** The stamp of the app-rendered thumbnail `thumbnailUrl` shows; absent while it shows the camera's. */
  thumbnailStamp?: string;
  edit: PhotoEdit;
  facts: PhotoFacts;
  rating: Rating;
  editing: 'saved' | 'session' | 'view-only';
  editingNote: string | null;
}
export interface LibrarySnapshot {
  photos: LibraryPhoto[];
  complete: boolean;
  selectedIds?: PhotoId[];
  /** Present in every folder-host snapshot; absent on the web. */
  folder?: FolderRef | null;
}
export interface FolderRef {
  id: string;
  name: string;
}
export interface LibraryChange {
  snapshot: LibrarySnapshot;
  kind?: 'facts' | 'replace';
}
export interface UnsavedSummary {
  id: PhotoId; name: string; folder: FolderRef | null; error: string | null;
}
export interface LibraryHost {
  load(): Promise<LibrarySnapshot>;
  readRaw(id: PhotoId): Promise<ArrayBuffer>;
  save(id: PhotoId, edit: PhotoEdit, rating: Rating, facts: PhotoFacts): Promise<void>;
  /** Facts only; never changes the persisted edit. */
  saveFacts(id: PhotoId, facts: PhotoFacts): Promise<void>;
  addFiles(files: File[]): Promise<LibrarySnapshot | null>;
  onChange?(listener: (change: LibraryChange) => void): () => void;
  openFolder?(folder?: FolderRef): Promise<LibrarySnapshot | null>;
  onFolderRequest?(listener: (folder?: FolderRef) => void): () => void;
  onFlushRequest?(flush: () => Promise<void>): () => void;
  reportUnsaved?(edits: UnsavedSummary[]): void;
  recentFolders?(): Promise<FolderRef[]>;
  remove?(id: PhotoId): Promise<void>;
  clear?(): Promise<void>;
  /** Stores an app-rendered thumbnail and resolves to the URL that now shows it. Rejects if the photo is gone or its raw changed. */
  putThumbnail?(id: PhotoId, jpeg: Blob, stamp: string, sourceVersion?: string): Promise<string>;
  /** Release host-owned thumbnail URLs when a snapshot cannot be consumed. */
  release?(photos: { thumbnailUrl: string | null }[]): void;
}
