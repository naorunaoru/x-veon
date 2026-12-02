import type { QueuedFile } from '@/app/store';
import { lensPickKey } from '@/app/store/lens';
import { autoCaCurves } from '@/lib/lens/auto-ca';
import type { LensCurves } from '@/lib/lens/curves';
import { effectiveLensEdit } from '@/lib/lens/edit';
import { fujiCurves, parseFujiTables, type FujiKnots } from '@/lib/lens/fuji-tables';
import type { LensProfile } from '@/lib/lensfun-types';
import type { ProcessingResultMeta } from '@/lib/types';
import { buildLensTable, type LensFrame, type LensRemap } from '@/renderer/lens-table';
import { resolveLens, type ResolvedLens } from './resolve';

/** What a photo's decode tells the lens correction: the camera's tables, measured CA, and the texture they apply to. */
interface Decoded {
  result: ProcessingResultMeta;
  measured: Pick<LensCurves, 'caRed' | 'caBlue'> | null;
  camera: FujiKnots | null;
  frame: LensFrame;
}

/** An image made by averaging factor×factor blocks from (originX, originY) of the decoded one. */
export interface ReducedFrame { factor: number; originX: number; originY: number; width: number; height: number }

/** The frame in the pixels of the reduced image. */
export function scaleLensFrame(frame: LensFrame, r: ReducedFrame): LensFrame {
  const [cx, cy] = frame.centre ?? [frame.width / 2, frame.height / 2];
  return {
    width: r.width,
    height: r.height,
    centre: [(cx - r.originX) / r.factor, (cy - r.originY) / r.factor],
    halfDiagPx: (frame.halfDiagPx ?? Math.hypot(frame.width, frame.height) / 2) / r.factor,
  };
}

function decodedOf(file: QueuedFile, reduced?: ReducedFrame): Decoded | null {
  const { result } = file;
  if (!result) return null;
  const fuji = result.metadata.fujiCorrection;
  const camera = fuji ? parseFujiTables(fuji) : null;
  const measured = result.metadata.autoCa ? autoCaCurves(result.metadata.autoCa) : null;
  const frame: LensFrame = { width: result.exportData.width, height: result.exportData.height };
  if (fuji?.centre) frame.centre = fuji.centre;
  if (camera && camera.halfDiagPx > 0) frame.halfDiagPx = camera.halfDiagPx;
  return { result, measured, camera, frame: reduced ? scaleLensFrame(frame, reduced) : frame };
}

function bakedCaOf({ result, measured, camera }: Decoded): Pick<LensCurves, 'caRed' | 'caBlue'> | null {
  const kind = result.metadata.bakedCa;
  if (kind === 'measured') return measured;
  if (kind === 'camera' && camera) {
    const c = fujiCurves(camera);
    return { caRed: c.caRed, caBlue: c.caBlue };
  }
  return null;
}

function resolveDecoded(file: QueuedFile, picks: Record<string, LensProfile>, { result, measured, camera, frame }: Decoded): ResolvedLens {
  const edit = effectiveLensEdit(file.edit);
  // The result's focal length and f-number, else the quick metadata's; 0 means unknown.
  const known = (x: number, quick: number | undefined) => (x > 0 ? x : quick ?? 0);
  // undefined while a hand-picked profile is not loaded
  const picked = typeof edit.source === 'object'
    ? (picks[lensPickKey(edit.source.lensfun.file, edit.source.lensfun.model)] as LensProfile | undefined)
    : null;
  return resolveLens({
    edit,
    measured,
    camera,
    lensfun: file.lensProfile,
    picked,
    focal: known(result.metadata.focalLength, file.metadata?.focalLength),
    fNumber: known(result.metadata.fNumber, file.metadata?.fNumber),
    halfDiagPx: frame.halfDiagPx ?? Math.hypot(frame.width, frame.height) / 2,
  });
}

/** The decoded texture, with the camera's optical centre and half-diagonal where the photo carries them. Null before a result exists. */
export function lensFrameFor(file: QueuedFile): LensFrame | null {
  return decodedOf(file)?.frame ?? null;
}

/** Which source provides each correction for this photo, and the curves. Null before a result exists. */
export function resolvedLensFor(file: QueuedFile, picks: Record<string, LensProfile>): ResolvedLens | null {
  const decoded = decodedOf(file);
  return decoded && resolveDecoded(file, picks, decoded);
}

/**
 * The remap the renderer applies to this photo; null when nothing remains to be corrected on GPU.
 * When `processRaw` already aligned CA on the raw CFA (`metadata.bakedCa`), only the residual ratio
 * `m_wanted / m_baked` goes to `opendrt.wgsl` (which collapses to null in Auto with CA on, avoiding
 * double resampling while keeping UI toggles and manual sliders live at 60 fps).
 */
export function lensRemapForFile(file: QueuedFile, picks: Record<string, LensProfile>, reduced?: ReducedFrame): LensRemap | null {
  const decoded = decodedOf(file, reduced);
  if (!decoded) return null;
  const { distortion, ca, vignetting } = effectiveLensEdit(file.edit);
  const resolved = resolveDecoded(file, picks, decoded);
  const baked = bakedCaOf(decoded);
  if (!baked) {
    return buildLensTable(resolved.curves, { distortion, ca, vignetting }, decoded.frame);
  }

  const sameSource = ca && resolved.sources.ca === decoded.result.metadata.bakedCa;
  const residualChannel = (
    wanted: ((r: number) => number) | null,
    bakedFn: ((r: number) => number) | null,
  ): ((r: number) => number) | null => {
    if (sameSource) return null;
    const wFn = ca ? wanted : null;
    if (!wFn && !bakedFn) return null;
    return (rho) => (wFn ? wFn(rho) : 1) / (bakedFn ? bakedFn(rho) : 1);
  };

  const residualCurves: LensCurves = {
    ...resolved.curves,
    caRed: residualChannel(resolved.curves.caRed, baked.caRed),
    caBlue: residualChannel(resolved.curves.caBlue, baked.caBlue),
  };
  const residualCaActive = Boolean(residualCurves.caRed || residualCurves.caBlue);
  return buildLensTable(
    residualCurves,
    { distortion, ca: residualCaActive, vignetting },
    decoded.frame,
  );
}
