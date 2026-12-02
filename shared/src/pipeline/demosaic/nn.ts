import { generateTiles } from '../preprocess/preprocessor';
import { createGpuNNPipeline } from './tile-blend-gpu';
import { uploadNormalizedCfa } from './cfa-gpu';
import { PATCH_SIZE, OVERLAP, TILE_BATCH } from '../constants';
import type { DemosaicStrategy } from './strategy';

/** Fully GPU-resident v8 path: normalise → splat & extract 7ch tiles → infer → blend → finalize. */
export const neuralNetStrategy: DemosaicStrategy = {
  id: 'neural-net',
  async run(input, ctx, opts) {
    const tileGrid = generateTiles(input.width, input.height, PATCH_SIZE, OVERLAP);
    const { tiles, hPad, wPad } = tileGrid;

    // Upload unshifted normalised sensor mosaic; lateral CA is forward-splatted directly into
    // v8's 7-channel `[S_R, S_G, S_B, W_R, W_G, W_B, clip]` input inside `SHADER_EXTRACT`.
    const gpu = createGpuNNPipeline(
      ctx.device,
      uploadNormalizedCfa(ctx.device, input, 0, { applyCa: false }),
      input.width, input.height,
      input.pattern, input.period, input.clipNorm, tiles,
      hPad, wPad, PATCH_SIZE, OVERLAP,
      input.padTop, input.padLeft, TILE_BATCH,
      input.caRemap ?? null,
    );

    try {
      // Process batches — everything stays on GPU
      for (let b = 0; b < tiles.length; ) {
        const end = Math.min(b + TILE_BATCH, tiles.length);
        const count = end - b;

        // GPU: extract tiles from CFA → 7ch sub-pixel splatted NCHW buffer
        const inputBuf = gpu.extractBatch(b, count);

        // GPU: inference (GPU buffer in → GPU buffer out)
        const { buffer: inferBuf, dispose } = await ctx.models.runBatchGpu(
          input.cfaType, inputBuf, count, PATCH_SIZE,
        );

        // GPU: accumulate inference output into blend buffer
        try {
          gpu.accumulateBatch(inferBuf, b, count);
        } finally {
          dispose();
        }

        b = end;
        opts.onProgress?.(end, tiles.length);
      }

      // Finalize on GPU → padded blend buffer passed directly to postprocess
      return { rgb: await gpu.finalize(), tileCount: tiles.length };
    } catch (error) {
      gpu.destroy();
      throw error;
    }
  },
};
