import type { CfaType, ModelIdentity, ModelSize } from '@/lib/types';

export interface Meta {
  source_sha256?: string;
  base_width?: number;
}

export const MODEL_WIDTHS: Record<ModelSize, number> = { S: 18, M: 32, L: 64 };

/** Resolve the manifest key for `(cfa, size)`, preferring a CFA-specific override before `unified`. */
export function resolveManifestKey(
  manifest: Record<string, Meta>,
  cfa: CfaType,
  size: ModelSize,
): string | undefined {
  const w = MODEL_WIDTHS[size];
  const specific = `${cfa}_w${w}_base`;
  if (manifest[specific]) return specific;
  const unified = `unified_w${w}_base`;
  if (manifest[unified]) return unified;
  return undefined;
}

export function resolveModel(
  manifest: Record<string, Meta>,
  cfa: CfaType,
  recorded: ModelIdentity | null,
  defaultSize: ModelSize,
): { key: string; model: ModelIdentity; note: string | null } {
  const sizeOf = (key: string): ModelSize | undefined =>
    (Object.keys(MODEL_WIDTHS) as ModelSize[]).find(
      (size) => key === `${cfa}_w${MODEL_WIDTHS[size]}_base` || key === `unified_w${MODEL_WIDTHS[size]}_base`,
    );
  const exact =
    recorded &&
    Object.keys(manifest).find((key) => sizeOf(key) && manifest[key].source_sha256 === recorded.sha256);
  const bySize = (size: ModelSize) => resolveManifestKey(manifest, cfa, size);
  const key = exact || (recorded && bySize(recorded.size)) || bySize(defaultSize);
  if (!key) throw new Error(`No ${recorded?.size ?? defaultSize} model is available for ${cfa}`);
  const sha256 = manifest[key].source_sha256;
  if (!sha256) throw new Error(`Model ${key} has no checkpoint hash.`);
  return {
    key,
    model: { size: sizeOf(key)!, sha256 },
    note:
      recorded && !exact
        ? 'This edit was made with a different model. This build’s available model is shown.'
        : null,
  };
}
