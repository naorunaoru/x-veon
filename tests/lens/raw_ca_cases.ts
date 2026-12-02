// Inputs and CPU reference outputs for check_raw_ca.py (both Option B SHADER_CA_CORRECT and v8 SHADER_EXTRACT).
import { BAYER_PATTERN, XTRANS_PATTERN } from '../../shared/src/pipeline/constants';
import { channelClips, normalizationLut, normalizeRows } from '../../shared/src/pipeline/preprocess/preprocessor';
import { SHADER_CA_CORRECT, SHADER_NORMALIZE } from '../../shared/src/pipeline/demosaic/cfa-gpu';
import { SHADER_EXTRACT } from '../../shared/src/pipeline/demosaic/tile-blend-gpu';
import {
  buildCaRemapTable,
  CA_TABLE_DOMAIN,
  CA_TABLE_SIZE,
  correctRawCfaCpu,
  splatRawCfaCpu,
} from '../../shared/src/lib/lens/raw-ca-correct';
import { XT3 } from '../../shared/src/lib/lens/fuji-fixtures';
import { fujiCurves, parseFujiTables } from '../../shared/src/lib/lens/fuji-tables';

function flatten(pattern: readonly (readonly number[])[], period: number): Uint32Array {
  const out = new Uint32Array(period * period);
  for (let y = 0; y < period; y++) {
    for (let x = 0; x < period; x++) out[y * period + x] = pattern[y][x];
  }
  return out;
}

interface CaseSpec {
  name: string;
  width: number;
  height: number;
  padLeft: number;
  padTop: number;
  period: number;
  pattern2d: readonly (readonly number[])[];
  centre: [number, number];
  halfDiagPx: number;
  wb: [number, number, number];
  curves: { caRed: ((r: number) => number) | null; caBlue: ((r: number) => number) | null };
  patchSize: number;
  tiles: Array<[number, number]>;
}

function buildCase(spec: CaseSpec) {
  const { name, width, height, padLeft, padTop, period, pattern2d, centre, halfDiagPx, wb, curves, patchSize, tiles } = spec;
  const pattern = flatten(pattern2d, period);
  const blackLevels = new Uint16Array([512, 512, 512, 512]);
  const whiteLevels = new Uint16Array([15800, 16000, 15600]);
  const lut = normalizationLut(blackLevels, whiteLevels);
  const clips = channelClips();

  const remap = buildCaRemapTable(curves, centre, halfDiagPx, wb);
  if (!remap) throw new Error(`${name}: trivial remap`);

  const cfa = new Uint16Array(width * height);
  const scaleRaw = [1 / wb[0], 1, 1 / wb[2]];
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const col = pattern[(y % period) * period + (x % period)];
      const vx = x - padLeft + 0.5 - centre[0];
      const vy = y - padTop + 0.5 - centre[1];
      const rho = Math.hypot(vx, vy) / halfDiagPx;
      const m = col === 0 ? (curves.caRed?.(rho) ?? 1) : col === 2 ? (curves.caBlue?.(rho) ?? 1) : 1;
      const sx = x - (m - 1) * vx;
      const sy = y - (m - 1) * vy;

      const edge = 0.5 + 0.45 * Math.tanh((sx * 0.72 - sy * 0.69 - 8.0) * 1.4);
      const spot = Math.exp(-((sx - width * 0.75) ** 2 + (sy - height * 0.25) ** 2) / 50);
      const luma = Math.min(1.02, 0.008 + 0.72 * edge + 0.35 * spot);
      const chromaBoost = col === 0 ? 1.15 : col === 2 ? 0.9 : 1.0;
      const normVal = luma * scaleRaw[col] * chromaBoost;
      const blk = blackLevels[col];
      const wht = whiteLevels[col];
      const noise = ((x * 73 + y * 137 + col * 29) % 9) - 4;
      const u16 = Math.max(0, Math.min(65535, Math.round(blk + normVal * (wht - blk) + noise)));
      cfa[y * width + x] = u16;
    }
  }

  const normalized = normalizeRows(cfa, width, 0, height, pattern, period, lut);
  const expected = correctRawCfaCpu({
    raw: normalized,
    width,
    height,
    pattern,
    period,
    padTop,
    padLeft,
    remap,
  });

  const caParamBuf = new ArrayBuffer(48);
  new Uint32Array(caParamBuf, 0, 6).set([width, height, period, padLeft, padTop, CA_TABLE_SIZE]);
  new Float32Array(caParamBuf, 24, 6).set([
    remap.centre[0],
    remap.centre[1],
    1 / remap.halfDiagPx,
    CA_TABLE_DOMAIN,
    remap.rawScale[0],
    remap.rawScale[1],
  ]);

  // Expected 7-channel v8 extract batches (both with CA and zero-CA)
  const pp = patchSize * patchSize;
  const tileStrideFloats = 7 * pp;
  const expectedExtractCa = new Float32Array(tiles.length * tileStrideFloats);
  const expectedExtractNoCa = new Float32Array(tiles.length * tileStrideFloats);
  for (let t = 0; t < tiles.length; t++) {
    const [tx, ty] = tiles[t];
    expectedExtractCa.set(
      splatRawCfaCpu({
        raw: normalized, width, height, pattern, period, padTop, padLeft,
        clips, remap, tileX: tx, tileY: ty, patchSize,
      }),
      t * tileStrideFloats,
    );
    expectedExtractNoCa.set(
      splatRawCfaCpu({
        raw: normalized, width, height, pattern, period, padTop, padLeft,
        clips, remap: null, tileX: tx, tileY: ty, patchSize,
      }),
      t * tileStrideFloats,
    );
  }

  const makeExtractParamsU32 = (withCa: boolean): number[] => {
    const buf = new ArrayBuffer(80);
    new Uint32Array(buf, 0, 12).set([
      patchSize,
      width,
      height,
      tiles.length,
      tileStrideFloats,
      0,
      period,
      withCa ? 1 : 0,
      padLeft,
      padTop,
      withCa ? CA_TABLE_SIZE : 2,
      0,
    ]);
    new Float32Array(buf, 48, 8).set([
      withCa ? remap.centre[0] : 0,
      withCa ? remap.centre[1] : 0,
      withCa ? 1 / remap.halfDiagPx : 0,
      CA_TABLE_DOMAIN,
      clips[0],
      clips[1],
      clips[2],
      0,
    ]);
    return Array.from(new Uint32Array(buf));
  };

  return {
    name,
    width,
    height,
    padLeft,
    padTop,
    period,
    centre,
    halfDiagPx,
    clips,
    patchSize,
    tiles,
    pattern: Array.from(pattern),
    cfa: Array.from(cfa),
    lut: Array.from(lut),
    caTable: Array.from(remap.table),
    caParamsU32: Array.from(new Uint32Array(caParamBuf)),
    extractParamsCaU32: makeExtractParamsU32(true),
    extractParamsNoCaU32: makeExtractParamsU32(false),
    normalized: Array.from(normalized),
    expected: Array.from(expected),
    expectedExtractCa: Array.from(expectedExtractCa),
    expectedExtractNoCa: Array.from(expectedExtractNoCa),
  };
}

const xt3Curves = fujiCurves(parseFujiTables(XT3)!);

const payload = {
  shaderNormalize: SHADER_NORMALIZE,
  shaderCaCorrect: SHADER_CA_CORRECT,
  shaderExtract: SHADER_EXTRACT,
  cases: [
    buildCase({
      name: 'Bayer 2×2 odd size (99×75) with padding & off-centre CA',
      width: 99,
      height: 75,
      padLeft: 1,
      padTop: 1,
      period: 2,
      pattern2d: BAYER_PATTERN,
      centre: [52.5, 34.0],
      halfDiagPx: 62.0,
      wb: [2.1, 1.0, 1.65],
      curves: {
        caRed: (r) => 1 + 0.035 * r * r,
        caBlue: (r) => 1 - 0.028 * r * r,
      },
      patchSize: 64,
      tiles: [[0, 0], [48, 24]], // second tile overhangs 99×75 -> tests same_phase_coord overhang
    }),
    buildCase({
      name: 'X-Trans 6×6 (102×78) with XT3 camera CA spline & phase padding',
      width: 102,
      height: 78,
      padLeft: 4,
      padTop: 2,
      period: 6,
      pattern2d: XTRANS_PATTERN,
      centre: [47.0, 38.5],
      halfDiagPx: 60.0,
      wb: [2.25, 1.0, 1.55],
      curves: {
        caRed: (r) => 1 + ((xt3Curves.caRed?.(r) ?? 1) - 1) * 28,
        caBlue: (r) => 1 + ((xt3Curves.caBlue?.(r) ?? 1) - 1) * 28,
      },
      patchSize: 72,
      tiles: [[0, 0], [48, 24]],
    }),
  ],
};

console.log(JSON.stringify(payload));
