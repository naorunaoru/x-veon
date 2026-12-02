import type { RawMeta } from './types';
import { channelClips, visibleRect } from './preprocess/preprocessor';
import { buildColorMatrix } from './postprocess/postprocessor';
import { estimateColorTemperature } from './color-temperature';
import type { AutoCaFit } from '@/lib/lens/auto-ca';
import { fujiFrameCentre } from '@/lib/lens/fuji-tables';
import type { BakedCaKind, CfaType, DemosaicMethod, ModelIdentity, ModelSize, ProcessingResultMeta } from '@/lib/types';

/** White balance (normalised to G = 1), WB-scaled clip thresholds and colour matrix for the GPU postprocess. */
export function postprocessInputs(raw: RawMeta): {
  wb: Float32Array; clipsWb: [number, number, number]; ccMatrix: Float32Array | null;
} {
  const wb = new Float32Array([
    raw.wbCoeffs[0] / raw.wbCoeffs[1],
    1.0,
    raw.wbCoeffs[2] / raw.wbCoeffs[1],
  ]);
  const clipNorm = channelClips();
  // WB-scaled clips for GPU postprocessor (HL recovery operates on WB'd data)
  const clipsWb: [number, number, number] = [
    clipNorm[0] * wb[0], clipNorm[1] * wb[1], clipNorm[2] * wb[2],
  ];
  const ccMatrix = raw.xyzToCam ? buildColorMatrix(raw.xyzToCam) : null;
  return { wb, clipsWb, ccMatrix };
}

/** The result metadata of a processed photo: dimensions after orientation, colour temperature, camera and lens fields. */
export function buildResultMeta(
  raw: RawMeta,
  visible: { width: number; height: number },
  wb: Float32Array,
  demosaic: {
    method: DemosaicMethod; tileCount: number; inferenceTime: number; backend: string; cfaType: CfaType;
    modelSize?: ModelSize; modelIdentity?: ModelIdentity; modelNote?: string | null;
    autoCa?: AutoCaFit | null; bakedCa?: BakedCaKind;
  },
): ProcessingResultMeta {
  const orientation = raw.orientation;
  const swap = orientation === 'Rotate90' || orientation === 'Rotate270';
  const { temp: colorTemp, tint } = estimateColorTemperature(wb, raw.camToXyz);
  return {
    exportData: {
      width: visible.width,
      height: visible.height,
      xyzToCam: null,  // CC already applied on GPU
      wbCoeffs: wb,
      camToXyz: raw.camToXyz,
      orientation,
    },
    metadata: {
      make: raw.make,
      model: raw.model,
      width: swap ? visible.height : visible.width,
      height: swap ? visible.width : visible.height,
      tileCount: demosaic.tileCount,
      inferenceTime: demosaic.inferenceTime,
      backend: demosaic.backend,
      exposureBias: raw.exposureBias,
      lensModel: raw.lensModel,
      focalLength: raw.focalLength,
      fNumber: raw.fNumber,
      colorTemp,
      tint,
      modelSize: demosaic.modelSize,
      modelIdentity: demosaic.modelIdentity,
      cfaType: demosaic.cfaType,
      modelNote: demosaic.modelNote,
      fujiCorrection: raw.fujiLens
        ? {
            distortion: raw.fujiLens.distortion,
            ca: raw.fujiLens.ca,
            vignetting: raw.fujiLens.vignetting,
            centre: fujiFrameCentre(raw.fujiLens.frame, raw.width, raw.height, visibleRect(raw.width, raw.height, raw.crops)),
          }
        : undefined,
      ...(demosaic.autoCa ? { autoCa: demosaic.autoCa } : {}),
      ...(demosaic.bakedCa ? { bakedCa: demosaic.bakedCa } : {}),
    },
  };
}
