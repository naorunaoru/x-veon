import { describe, expect, it } from 'vitest';
import { parsePhotoUrl, photoUrl } from './photo-url';
const id = 'abcdefghijklmnopqrstuv';
it('round trips RAW and thumbnail URLs', () => {
  for (const kind of ['raw', 'thumb'] as const) expect(parsePhotoUrl(photoUrl(kind, id))).toEqual({ kind, id });
});
describe('rejects unsafe or ambiguous URLs', () => {
  it.each([`xveon-photo://other/${id}`, `https://raw/${id}`, `xveon-photo://raw/../${id}`, `xveon-photo://raw/%2e%2e/${id}`, `xveon-photo://raw/${id}%2f`, `xveon-photo://raw/${id}%5c`, `xveon-photo://raw/${id}?a`, `xveon-photo://raw/${id}#a`, `xveon-photo://user@raw/${id}`, `xveon-photo://raw:80/${id}`, 'xveon-photo://raw/short', `xveon-photo://raw/${id}a`])('%s', raw => expect(parsePhotoUrl(raw)).toBeNull());
});
it('rejects trailing line breaks without normalizing the input', () => {
  expect(parsePhotoUrl(`xveon-photo://raw/${id}\n`)).toBeNull();
  expect(() => photoUrl('raw', id + '\n')).toThrow('Invalid photo URL');
});
const stamp = '0123456789abcdef';
it('round trips a stamped thumbnail URL and builds it without a stamp by default', () => {
  expect(parsePhotoUrl(photoUrl('thumb', id, stamp))).toEqual({ kind: 'thumb', id, stamp });
  expect(photoUrl('thumb', id, stamp)).toBe(`xveon-photo://thumb/${id}/${stamp}`);
  expect(photoUrl('thumb', id)).toBe(`xveon-photo://thumb/${id}`);
});
it.each([`xveon-photo://thumb/${id}?q=1`, `xveon-photo://thumb/${id}/x/y`, `xveon-photo://thumb/${id}/${stamp.toUpperCase()}`, `xveon-photo://thumb/${id}/${stamp}/`, `xveon-photo://thumb/${id}/abc`, `xveon-photo://raw/${id}/${stamp}`])('rejects %s', raw => expect(parsePhotoUrl(raw)).toBeNull());
