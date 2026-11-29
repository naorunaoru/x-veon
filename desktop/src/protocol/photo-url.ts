import type { PhotoId } from '@/host';
// The stamp segment only busts Chromium's cache; the worker serves whatever rendered file is current.
export function parsePhotoUrl(raw: string): { kind: 'raw' | 'thumb'; id: PhotoId; stamp?: string } | null {
  const match = /^xveon-photo:\/\/(?:(raw)\/([A-Za-z0-9_-]{22})|(thumb)\/([A-Za-z0-9_-]{22})(?:\/([0-9a-f]{16}))?)$/.exec(raw);
  if (!match) return null;
  if (match[1]) return { kind: 'raw', id: match[2] };
  return match[5] ? { kind: 'thumb', id: match[4], stamp: match[5] } : { kind: 'thumb', id: match[4] };
}
export function photoUrl(kind: 'raw' | 'thumb', id: PhotoId, stamp?: string): string {
  const url = `xveon-photo://${kind}/${id}${stamp === undefined ? '' : `/${stamp}`}`;
  if (!parsePhotoUrl(url)) throw new Error('Invalid photo URL');
  return url;
}
