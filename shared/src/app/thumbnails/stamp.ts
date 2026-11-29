import type { QueuedFile } from '@/app/store/types';
import { effectiveLensEdit } from '@/lib/lens/edit';

/** Bump whenever binning, postprocess or tone mapping changes how a thumbnail looks. */
export const THUMBNAIL_RENDER_VERSION = 1;

export type StampInput = Pick<QueuedFile, 'edit' | 'lensProfile' | 'lensMatched' | 'metadata'>;

/** JSON with object keys sorted recursively, so equal values stringify equally. */
function stableStringify(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(stableStringify).join(',')}]`;
  if (value && typeof value === 'object') {
    const entries = Object.entries(value as Record<string, unknown>)
      .filter(([, v]) => v !== undefined)
      .sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0));
    return `{${entries.map(([k, v]) => `${JSON.stringify(k)}:${stableStringify(v)}`).join(',')}}`;
  }
  return JSON.stringify(value) ?? 'null';
}

function fnv1a(text: string, offsetBasis: number): number {
  let h = offsetBasis;
  for (let i = 0; i < text.length; i++) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return h >>> 0;
}

/**
 * A fingerprint of everything that changes how the photo's thumbnail looks, or null while a
 * lens match is still pending (the thumbnail would be rendered without its correction).
 * Demosaic method and model are left out: they don't change a binned thumbnail.
 */
export function thumbnailStamp(file: StampInput, version = THUMBNAIL_RENDER_VERSION): string | null {
  if (!file.lensMatched && !!file.metadata?.lensModel) return null;
  const { lookPreset, openDrtOverrides, preProcessOverrides } = file.edit;
  const text = stableStringify({
    version,
    lookPreset,
    openDrtOverrides,
    preProcessOverrides,
    lens: effectiveLensEdit(file.edit),
    lensProfile: file.lensProfile ?? null,
  });
  const hex = (n: number) => n.toString(16).padStart(8, '0');
  return hex(fnv1a(text, 0x811c9dc5)) + hex(fnv1a(text, 0x9e3779b9));
}
