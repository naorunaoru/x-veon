import { resolveModel } from './model-selection';
import { parseProgram, type Precision } from './program';
import { ProgramRunner } from './program-runner';
import type { CfaType, ModelSize, ModelIdentity } from '@/lib/types';

export type { Precision } from './program';

/** A generated WGSL program and its weights, as models.json names them (nn_wgsl). */
interface ProgramRef {
  file: string;
  sha256: string;
  weights: { file: string; bytes: number; sha256: string };
}

export interface ModelMeta {
  source_sha256?: string;
  epoch?: number;
  base_width?: number;
  param_count?: number;
  size_mb?: number;
  dtype?: string;
  file?: string;
  train_psnr?: number;
  val_psnr?: number;
  train_loss?: number;
  val_loss?: number;
  wgsl?: { generator_version: string; programs: Partial<Record<Precision, ProgramRef>> };
}

type Manifest = Record<string, ModelMeta>;

// Runners keyed by manifest key (e.g. "xtrans_w16_base"), at the precision given to init
const runners = new Map<string, Promise<ProgramRunner>>();
// Currently active model per CFA type
const active = new Map<CfaType, string>();

let manifest: Manifest = {};
let backend: string | null = null;
let initPromise: Promise<void> | null = null;
let currentSize: ModelSize = 'S';
let device: GPUDevice | null = null;
let precision: Precision = 'fp32';

const CHECKPOINTS_DIR = './checkpoints';

const SIZE_TO_WIDTH: Record<ModelSize, number> = { S: 16, M: 32, L: 64 };

/**
 * Always revalidated: a stale manifest has no wgsl field, and the program and weights files keep
 * their names across exports, so a cached one could pair with the other's new version.
 */
async function download(url: string, what: string): Promise<Response> {
  let res: Response;
  try {
    res = await fetch(url, { cache: 'no-cache' });
  } catch (e) {
    throw new Error(`Couldn't download ${what} (${(e as Error).message}).`);
  }
  if (!res.ok) throw new Error(`Couldn't download ${what} (HTTP ${res.status}).`);
  return res;
}

async function fetchManifest(manifestUrl: string): Promise<Manifest> {
  const res = await download(manifestUrl, 'the model list');
  const manifest = await res.json() as Manifest;
  if (!manifest || Object.keys(manifest).length === 0) throw new Error('The model list is empty.');
  return manifest;
}

/** The manifest key for a given CFA type and base width, if that model exists. */
function resolveModelKey(cfaType: CfaType, width: number): string | null {
  const key = `${cfaType === 'xtrans' ? 'xtrans' : 'bayer'}_w${width}_base`;
  return manifest[key] ? key : null;
}

async function loadRunner(key: string): Promise<ProgramRunner> {
  if (!device) throw new Error('The models are not initialised.');
  const meta = manifest[key] ?? {};
  const ref = meta.wgsl?.programs?.[precision];
  if (!ref) throw new Error(`Model ${key} has no ${precision} program.`);
  const [json, weights] = await Promise.all([
    download(`${CHECKPOINTS_DIR}/${ref.file}`, `the model ${key}`).then((res) => res.json()),
    download(`${CHECKPOINTS_DIR}/${ref.weights.file}`, `the weights of ${key}`).then((res) => res.arrayBuffer()),
  ]);
  const runner = await ProgramRunner.create(device, parseProgram(json), weights);
  console.log(`Loaded model ${key} (${precision}): epoch ${meta.epoch ?? '?'}, PSNR ${meta.val_psnr ?? '?'} dB`);
  return runner;
}

/** Get or load the runner for a manifest key; a failed load is retried on the next call. */
function getOrLoadRunner(key: string): Promise<ProgramRunner> {
  let runner = runners.get(key);
  if (!runner) {
    runner = loadRunner(key);
    runners.set(key, runner);
    runner.catch(() => runners.delete(key));
  }
  return runner;
}

/** Check which model sizes are available in the manifest for a CFA type. */
function getAvailableSizes(cfaType: CfaType): Set<ModelSize> {
  const sizes = new Set<ModelSize>();
  for (const [size, width] of Object.entries(SIZE_TO_WIDTH) as [ModelSize, number][]) {
    if (resolveModelKey(cfaType, width)) sizes.add(size);
  }
  return sizes;
}

async function initModels(
  size: ModelSize, gpu: GPUDevice, opts: { precision?: Precision } = {},
): Promise<void> {
  if (initPromise) return initPromise;

  // Chosen before any download, so a device without shader-f16 never fetches fp16 programs.
  const f16 = gpu.features.has('shader-f16');
  const chosen = opts.precision ?? (f16 ? 'fp16' : 'fp32');
  if (chosen === 'fp16' && !f16) throw new Error('fp16 program needs the shader-f16 feature');

  currentSize = size;
  device = gpu;
  precision = chosen;
  initPromise = (async () => {
    manifest = await fetchManifest(`${CHECKPOINTS_DIR}/models.json`);

    const width = SIZE_TO_WIDTH[size];
    for (const cfaType of ['xtrans', 'bayer'] as CfaType[]) {
      const key = resolveModelKey(cfaType, width);
      if (!key) {
        console.warn(`No ${size} model for ${cfaType}`);
        continue;
      }
      await getOrLoadRunner(key);
      active.set(cfaType, key);
    }
    backend = `wgsl-${precision}`;
  })();

  return initPromise;
}

/**
 * Switch to a different model size. Returns once the new models are loaded; on failure the
 * previous models stay active and the size is unchanged.
 */
async function switchModelSize(size: ModelSize): Promise<void> {
  if (size === currentSize) return;
  const width = SIZE_TO_WIDTH[size];
  const keys = (['xtrans', 'bayer'] as CfaType[])
    .map((cfaType) => [cfaType, resolveModelKey(cfaType, width)] as const)
    .filter((entry): entry is readonly [CfaType, string] => entry[1] !== null);
  if (keys.length === 0) throw new Error(`No ${size} model is available`);
  for (const [, key] of keys) await getOrLoadRunner(key);
  for (const [cfaType, key] of keys) active.set(cfaType, key);
  currentSize = size;
}

/**
 * GPU-resident batch inference: f32 [batchSize, 5, ps, ps] in, f32 [batchSize, 3, ps, ps] out.
 * The input buffer must be on the device given to init, with STORAGE usage. The output buffer
 * stays the runner's: it is valid until the next batch, and dispose does nothing.
 */
async function runBatchGpu(
  cfaType: CfaType, inputBuffer: GPUBuffer, batchSize: number, patchSize: number,
): Promise<{ buffer: GPUBuffer; dispose: () => void }> {
  const key = active.get(cfaType);
  if (!key) throw new Error(`No active model for ${cfaType}`);
  const runner = await getOrLoadRunner(key);
  if (patchSize !== runner.tile) throw new Error(`Model ${key} runs ${runner.tile}-pixel tiles, not ${patchSize}`);
  return { buffer: runner.run(inputBuffer, batchSize), dispose: () => {} };
}

export interface ModelRegistry {
  resolve(cfa: CfaType, model: ModelIdentity | null, defaultSize: ModelSize): ReturnType<typeof resolveModel>;
  activate(cfa: CfaType, model: ModelIdentity | null, defaultSize: ModelSize): Promise<ReturnType<typeof resolveModel>>;
  /**
   * Loads the models on `device`; switchSize and activate load later ones on it, at the same
   * precision. The precision defaults to fp16 on a device with shader-f16 and fp32 otherwise;
   * an explicit fp16 on a device without it is refused.
   */
  init(size: ModelSize, device: GPUDevice, opts?: { precision?: Precision }): Promise<void>;
  switchSize(size: ModelSize): Promise<void>;
  availableSizes(cfaType: CfaType): Set<ModelSize>;
  /** The size of the models that are loaded and active. */
  readonly size: ModelSize;
  runBatchGpu(
    cfaType: CfaType, inputBuffer: GPUBuffer, batchSize: number, patchSize: number,
  ): Promise<{ buffer: GPUBuffer; dispose: () => void }>;
  /** 'wgsl-fp32' or 'wgsl-fp16'; null before init. */
  readonly backend: string | null;
}

/** The loaded models. One registry per page. */
export const models: ModelRegistry = {
  resolve: (cfa, model, defaultSize) => resolveModel(manifest, cfa, model, defaultSize),
  activate: async (cfa, model, defaultSize) => {
    const resolved = resolveModel(manifest, cfa, model, defaultSize);
    await getOrLoadRunner(resolved.key);
    active.set(cfa, resolved.key); currentSize = resolved.model.size;
    return resolved;
  },
  init: initModels,
  switchSize: switchModelSize,
  availableSizes: getAvailableSizes,
  runBatchGpu,
  get size() { return currentSize; },
  get backend() { return backend; },
};
