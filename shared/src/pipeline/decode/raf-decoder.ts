import type { PreparedCfa, RawMeta } from '../types';
import type { BinnedRgb } from '../preprocess/bin';

type Reply =
  | { type: 'done'; raw: RawMeta; prepared: PreparedCfa | null; prepareError: string | null }
  | {
      type: 'binned'; raw: RawMeta; binned: BinnedRgb | null;
      visibleWidth: number; visibleHeight: number; prepareError: string | null;
    }
  | { type: 'pong' } | { type: 'error'; message: string };

export interface BinnedDecode {
  raw: RawMeta;
  binned: BinnedRgb | null;
  visibleWidth: number;
  visibleHeight: number;
  prepareError: string | null;
}

export interface RawDecoder {
  /** Start the decoder and wait until its wasm module has loaded. */
  init(): Promise<void>;
  /**
   * Decode a RAW file and prepare its CFA in the decoder worker. `bytes` is transferred
   * (detached) to the worker. A file that crashes the decoder only fails its own decode; the
   * next one gets a fresh instance. `prepareError` is set, and `prepared` null, when the file
   * decoded but its CFA can't be laid out.
   */
  decode(bytes: ArrayBuffer): Promise<{
    raw: RawMeta; prepared: PreparedCfa | null; prepareError: string | null;
  }>;
  /** Like `decode`, but returns the CFA binned to a small RGB image instead of the full CFA. */
  decodeBinned(bytes: ArrayBuffer): Promise<BinnedDecode>;
}

/** Factory for the decode worker; replaceable in tests. */
export let createDecodeWorker = (): Worker =>
  new Worker(new URL('./decode-worker.ts', import.meta.url), { type: 'module' });

interface DecoderInstance extends RawDecoder {
  discard(): void;
}

/**
 * A decoder with its own worker and request queue. After any failure its worker is discarded,
 * never reused (rawloader panics corrupt the wasm instance); the next request gets a fresh one.
 */
function makeDecoder(): DecoderInstance {
  let worker: Worker | null = null;
  let queue: Promise<unknown> = Promise.resolve();

  function request(message: object, transfer: Transferable[] = []): Promise<Reply> {
    const run = () => new Promise<Reply>((resolve, reject) => {
      const w = worker ??= createDecodeWorker();
      const discard = () => {
        w.terminate();
        if (worker === w) worker = null;
      };
      w.onmessage = (e: MessageEvent<Reply>) => {
        if (e.data.type === 'error') {
          discard();
          reject(new Error(e.data.message));
        } else {
          resolve(e.data);
        }
      };
      w.onerror = (e: ErrorEvent) => {
        e.preventDefault();
        discard();
        reject(new Error(e.message || 'RAW decoder crashed'));
      };
      w.postMessage(message, transfer);
    });
    // One decode at a time: each request owns the worker's handlers until it settles.
    const result = queue.then(run, run);
    queue = result.catch(() => {});
    return result;
  }

  return {
    async init() {
      await request({ type: 'ping' });
    },
    async decode(bytes) {
      const reply = await request({ type: 'decode', bytes }, [bytes]);
      if (reply.type !== 'done') throw new Error('Unexpected reply from the RAW decoder');
      return { raw: reply.raw, prepared: reply.prepared, prepareError: reply.prepareError };
    },
    async decodeBinned(bytes) {
      const reply = await request({ type: 'decode-binned', bytes }, [bytes]);
      if (reply.type !== 'binned') throw new Error('Unexpected reply from the RAW decoder');
      const { raw, binned, visibleWidth, visibleHeight, prepareError } = reply;
      return { raw, binned, visibleWidth, visibleHeight, prepareError };
    },
    discard() {
      worker?.terminate();
      worker = null;
    },
  };
}

/** A separate decoder, with its own worker and queue. */
export function createRawDecoder(): RawDecoder {
  return makeDecoder();
}

const defaultDecoder = makeDecoder();
let thumbnails: DecoderInstance | null = null;

/** The decoder for background thumbnails: its own worker, so opening a photo never queues behind it. */
export function thumbnailDecoder(): RawDecoder {
  return thumbnails ??= makeDecoder();
}

export function setDecodeWorkerFactory(factory: () => Worker): void {
  createDecodeWorker = factory;
  defaultDecoder.discard();
  thumbnails?.discard();
}

export function initWasm(): Promise<void> {
  return defaultDecoder.init();
}

export function decodeRaw(bytes: ArrayBuffer): ReturnType<RawDecoder['decode']> {
  return defaultDecoder.decode(bytes);
}
