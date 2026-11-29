import { beforeEach, describe, expect, it } from 'vitest';
import { decodeRaw, initWasm, setDecodeWorkerFactory, thumbnailDecoder } from './raf-decoder';

/** A fake decode worker: answers each request with the next scripted reply, asynchronously. */
class FakeWorker {
  static created: FakeWorker[] = [];
  onmessage: ((e: MessageEvent) => void) | null = null;
  onerror: ((e: ErrorEvent) => void) | null = null;
  terminated = false;
  constructor(private replies: Array<object | 'crash'>) { FakeWorker.created.push(this); }
  postMessage(message: { type: string }) {
    const reply = this.replies.shift() ?? { type: { ping: 'pong', 'decode-binned': 'binned' }[message.type] ?? 'done', raw: { width: 1 } };
    queueMicrotask(() => {
      if (reply === 'crash') this.onerror?.({ message: 'unreachable', preventDefault() {} } as ErrorEvent);
      else this.onmessage?.({ data: reply } as MessageEvent);
    });
  }
  terminate() { this.terminated = true; }
}

describe('RAW decoder worker', () => {
  let script: Array<Array<object | 'crash'>>;
  beforeEach(() => {
    FakeWorker.created = [];
    script = [];
    setDecodeWorkerFactory(() => new FakeWorker(script.shift() ?? []) as unknown as Worker);
  });

  it('decodes in one worker while files succeed', async () => {
    await initWasm();
    await decodeRaw(new ArrayBuffer(8));
    await decodeRaw(new ArrayBuffer(8));
    expect(FakeWorker.created).toHaveLength(1);
  });

  it('replaces the worker after a crash or a decode error, so later files still decode', async () => {
    script = [['crash'], [{ type: 'error', message: 'RawLoaderError: truncated' }], []];
    await expect(decodeRaw(new ArrayBuffer(8))).rejects.toThrow('unreachable');
    await expect(decodeRaw(new ArrayBuffer(8))).rejects.toThrow('truncated');
    await expect(decodeRaw(new ArrayBuffer(8))).resolves.toMatchObject({ raw: { width: 1 } });
    expect(FakeWorker.created.map((w) => w.terminated)).toEqual([true, true, false]);
  });

  it('runs decodes one at a time', async () => {
    const results = await Promise.all([decodeRaw(new ArrayBuffer(1)), decodeRaw(new ArrayBuffer(1))]);
    expect(results).toHaveLength(2);
    expect(FakeWorker.created).toHaveLength(1);
  });

  it('decodeBinned posts a decode-binned request and resolves with the binned reply', async () => {
    const binned = { rgb: new Float32Array(3), width: 1, height: 1, factor: 6, originX: 0, originY: 0 };
    script = [[{ type: 'binned', raw: { width: 1 }, binned, visibleWidth: 6, visibleHeight: 6, prepareError: null }]];
    const posted: Array<{ type: string }> = [];
    setDecodeWorkerFactory(() => {
      const w = new FakeWorker(script.shift() ?? []);
      const post = w.postMessage.bind(w);
      w.postMessage = (m: { type: string }) => { posted.push(m); post(m); };
      return w as unknown as Worker;
    });
    const bytes = new ArrayBuffer(8);
    const out = await thumbnailDecoder().decodeBinned(bytes);
    expect(posted).toEqual([{ type: 'decode-binned', bytes }]);
    expect(out).toEqual({ raw: { width: 1 }, binned, visibleWidth: 6, visibleHeight: 6, prepareError: null });
  });

  it('keeps the thumbnail decoder on its own worker, running concurrently with the default', async () => {
    script = [[], []];
    const a = decodeRaw(new ArrayBuffer(1));
    const b = thumbnailDecoder().decodeBinned(new ArrayBuffer(1));
    await Promise.resolve();
    // Both requests have reached their own worker before either has replied.
    expect(FakeWorker.created).toHaveLength(2);
    await Promise.all([a, b]);
  });

  it('replaces only the thumbnail worker after its error', async () => {
    script = [[], [{ type: 'error', message: 'panic' }], []];
    await decodeRaw(new ArrayBuffer(1));
    await expect(thumbnailDecoder().decodeBinned(new ArrayBuffer(1))).rejects.toThrow('panic');
    await thumbnailDecoder().decodeBinned(new ArrayBuffer(1));
    await decodeRaw(new ArrayBuffer(1));
    expect(FakeWorker.created.map((w) => w.terminated)).toEqual([false, true, false]);
  });
});
