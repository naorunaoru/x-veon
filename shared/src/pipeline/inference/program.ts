/**
 * The WGSL program format written by nn_wgsl (see nn_wgsl/program.py for the contract): the
 * neural demosaic as a list of compute steps over named buffers, plus one weights file.
 */

export type Precision = 'fp32' | 'fp16';

export interface ProgramBinding {
  binding: number;
  /** "input", "output", "weights" or an activation buffer's name. */
  buffer: string;
  /** Byte range in the weights file; only weights bindings carry them. */
  offset?: number;
  size?: number;
}

export interface ProgramStep {
  kernel: string;
  bindings: ProgramBinding[];
  /** Dispatched as [x, y, z_per_tile × tiles]. */
  workgroups: [number, number, number];
}

export interface WgslProgram {
  format: 'x-veon-wgsl-program';
  format_version: 1;
  generator_version: string;
  model_key: string;
  precision: Precision;
  /** Device features the kernels need, e.g. "shader-f16". */
  requires: string[];
  /** Device limits the kernels need, keyed by their GPUSupportedLimits names. */
  limits: Record<string, number>;
  /** Tiles are f32 NCHW: in_channels × tile² floats in, out_channels × tile² out. */
  io: { tile: number; in_channels: number; out_channels: number };
  weights: { file: string; bytes: number; sha256: string };
  buffers: { name: string; bytes_per_tile: number }[];
  /** Each kernel's entry point is `main`; every kernel reads `run.count` at binding 15. */
  kernels: { name: string; code: string }[];
  steps: ProgramStep[];
}

export const PROGRAM_FORMAT = 'x-veon-wgsl-program';

export function parseProgram(json: unknown): WgslProgram {
  const program = json as Partial<WgslProgram> | null;
  if (program?.format !== PROGRAM_FORMAT) throw new Error('not an x-veon-wgsl-program');
  if (program.format_version !== 1) {
    throw new Error(`unsupported program format_version ${String(program.format_version)}; this build reads 1`);
  }
  return program as WgslProgram;
}
