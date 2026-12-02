import { decodeRaw, initWasm } from './decode/raf-decoder';
import type { PreparedCfa, RawMeta } from './types';
import { channelClips, visibleRect } from './preprocess/preprocessor';
import { models, type Precision } from './inference';
import { strategyFor, destroyDemosaicPool, type DemosaicInput } from './demosaic';
import { gpuPostprocess } from './postprocess/postprocess-gpu';
import { buildResultMeta, postprocessInputs } from './result-meta';
import { getDevice } from '@/gpu/device';
import type { BakedCaKind, DemosaicMethod, GpuImage, ModelSize, ProcessingResultMeta } from '@/lib/types';
import { isMethodValidForCfa } from '@/lib/catalog';
import { autoCaCurves } from '@/lib/lens/auto-ca';
import { fujiCurves, fujiFrameCentre, parseFujiTables } from '@/lib/lens/fuji-tables';
import { buildCaRemapTable, type CaRemapTable } from '@/lib/lens/raw-ca-correct';
import type { PipelineContext, ProcessOptions } from './context';

export type { PipelineContext, ProcessOptions } from './context';

/** A processed RAW: the RGBA32F texture on the GPU plus its metadata. The owner must dispose it. */
export interface ProcessedImage {
  method: DemosaicMethod;
  gpu: GpuImage;
  meta: ProcessingResultMeta;
  dispose(): void;
}

/**
 * Take the shared WebGPU device (gpu/device.ts), then initialise the wasm decoder and the models
 * on it in parallel. The models, post-process, GPU demosaic and renderer all use that device.
 */
export async function initPipeline(opts: { modelSize: ModelSize; precision?: Precision }): Promise<PipelineContext> {
  const device = await getDevice();
  await Promise.all([initWasm(), models.init(opts.modelSize, device, { precision: opts.precision })]);
  return { device, models };
}

/** Flatten a 2D pattern array into a Uint32Array for GPU/demosaic use */
function flattenPattern(pattern: readonly (readonly number[])[], period: number): Uint32Array {
  const flat = new Uint32Array(period * period);
  for (let y = 0; y < period; y++) {
    for (let x = 0; x < period; x++) {
      flat[y * period + x] = pattern[y][x];
    }
  }
  return flat;
}

export async function processRaw(
  bytes: ArrayBuffer, options: ProcessOptions, ctx: PipelineContext,
): Promise<ProcessedImage> {
  let ownedOutput: GpuImage | null = null;
  try {
    // 1. Decode RAW (the decoder also calibrates white levels per colour to the actual sensor
    //    saturation), and prepare the CFA in the decoder worker: crop to the visible area, find
    //    the CFA pattern shift, pad for phase alignment, and build the normalisation table (no
    //    WB — the model is trained on raw CFA data). The CFA stays u16 until a demosaic consumes it.
    let raw: RawMeta;
    let prepared: PreparedCfa | null;
    let prepareError: string | null;
    try {
      ({ raw, prepared, prepareError } = await decodeRaw(bytes));
    } catch (e) {
      const detail = (e instanceof Error ? e.message : String(e)).trim();
      throw new Error(
        `Couldn't decode this RAW file. The camera or format may not be supported by this build of the decoder${detail ? ` — ${detail}` : ''}.`,
      );
    }
    console.log(`RAW: ${raw.make} ${raw.model} (${raw.width}x${raw.height}, cfa=${raw.cfaWidth}x${raw.cfaStr.length / raw.cfaWidth})`);
    if (!prepared) throw new Error(prepareError ?? 'The CFA of this file could not be prepared.');

    const { pattern, period, dy, dx, cfaType } = prepared.cfa;
    const method = options.resolveDefault && !isMethodValidForCfa(options.method, cfaType) ? 'neural-net' : options.method;
    const resolvedOptions = { ...options, method };
    const visWidth = prepared.visibleWidth;
    const visHeight = prepared.visibleHeight;
    console.log(`CFA: ${cfaType} (period=${period}, shift=dy${dy} dx${dx})`);
    console.log(`WP calibration: metadata=[${Array.from(raw.whiteLevels)}] calibrated=[${Array.from(prepared.whiteLevels)}] black=[${Array.from(raw.blackLevels)}]`);

    // 8. Pre-demosaic lateral-CA alignment (Measured → Camera), leaving residual deltas for opendrt.wgsl
    const wbRaw: readonly [number, number, number] = [
      raw.wbCoeffs[0] / raw.wbCoeffs[1],
      1.0,
      raw.wbCoeffs[2] / raw.wbCoeffs[1],
    ];
    const autoCa = prepared.autoCa ?? null;
    const fujiCentre = raw.fujiLens
      ? fujiFrameCentre(raw.fujiLens.frame, raw.width, raw.height, visibleRect(raw.width, raw.height, raw.crops))
      : null;
    const fujiKnots = raw.fujiLens ? parseFujiTables(raw.fujiLens) : null;
    const caCentre: [number, number] = fujiCentre ?? [visWidth / 2, visHeight / 2];
    const caHalfDiag = fujiKnots && fujiKnots.halfDiagPx > 0
      ? fujiKnots.halfDiagPx
      : Math.hypot(visWidth, visHeight) / 2;

    let bakedCa: BakedCaKind | undefined;
    let caRemap: CaRemapTable | null = null;
    if (options.bakeCa !== false) {
      if (autoCa) {
        caRemap = buildCaRemapTable(autoCaCurves(autoCa), caCentre, caHalfDiag, wbRaw);
        if (caRemap) bakedCa = 'measured';
      }
      if (!caRemap && fujiKnots) {
        caRemap = buildCaRemapTable(fujiCurves(fujiKnots), caCentre, caHalfDiag, wbRaw);
        if (caRemap) bakedCa = 'camera';
      }
    }

    // 9. Demosaic through the strategy for the requested method
    const clipNorm = channelClips();
    const startTime = Date.now();
    // Label the result with the models actually loaded, not with the requested size.
    const resolved = method === 'neural-net' ? await ctx.models.activate(cfaType, options.model ?? null, options.modelSize) : null;
    const modelSize = resolved?.model.size ?? ctx.models.size;
    const input: DemosaicInput = {
      cfa: prepared.data,
      lut: prepared.lut,
      width: prepared.width,
      height: prepared.height,
      padTop: prepared.padTop,
      padLeft: prepared.padLeft,
      visibleWidth: visWidth,
      visibleHeight: visHeight,
      pattern: flattenPattern(pattern, period),
      period,
      cfaType,
      clipNorm,
      caRemap,
    };
    prepared = null;
    const demosaicStart = options.timings ? performance.now() : 0;
    const demosaiced = await strategyFor(method).run(input, ctx, resolvedOptions);
    // The GPU methods only submit work. Wait for it (the neural net's finalize and the GPU
    // methods' readback used to), so the reported time covers the demosaic, as before.
    if (!(demosaiced.rgb instanceof Float32Array)) {
      try {
        await ctx.device.queue.onSubmittedWorkDone();
      } catch (error) {
        demosaiced.rgb.buffer.destroy();
        throw error;
      }
    }

    if (options.timings) options.timings.demosaicMs = performance.now() - demosaicStart;

    // 10. GPU postprocess: WB → highlight recovery → CC → DR → RGBA (+ clip ratio in alpha)
    // If the inputs fail to build before transfer, release the strategy output.
    let inputs: ReturnType<typeof postprocessInputs>;
    try {
      inputs = postprocessInputs(raw);
    } catch (error) {
      if (!(demosaiced.rgb instanceof Float32Array)) demosaiced.rgb.buffer.destroy();
      throw error;
    }
    const { wb, clipsWb, ccMatrix } = inputs;
    // gpuPostprocess consumes a GPU input on both success and failure.
    const gpuResult = await gpuPostprocess(
      ctx.device, demosaiced.rgb, visWidth, visHeight,
      wb, clipsWb, ccMatrix, raw.drGain,
    );
    ownedOutput = { texture: gpuResult.texture, width: visWidth, height: visHeight };
    const inferenceTime = (Date.now() - startTime) / 1000;

    // 11-12. Result metadata: final dimensions, colour temperature, lens fields
    const meta = buildResultMeta(raw, { width: visWidth, height: visHeight }, wb, {
      method,
      tileCount: demosaiced.tileCount,
      inferenceTime,
      backend: method === 'neural-net' ? (ctx.models.backend ?? 'unknown') : method,
      cfaType,
      modelSize: method === 'neural-net' ? modelSize : undefined,
      modelIdentity: resolved?.model,
      modelNote: resolved?.note,
      autoCa,
      bakedCa,
    });

    const gpu: GpuImage = { texture: gpuResult.texture, width: visWidth, height: visHeight };
    const image = { gpu, meta, method, dispose: () => gpu.texture.destroy() };
    ownedOutput = null; // transfer to the caller only after metadata construction succeeds
    return image;
  } finally {
    ownedOutput?.texture.destroy();
    destroyDemosaicPool();
  }
}
