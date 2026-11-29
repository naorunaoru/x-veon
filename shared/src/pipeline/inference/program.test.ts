import { describe, expect, it } from 'vitest';
import { parseProgram } from './program';

const program = {
  format: 'x-veon-wgsl-program',
  format_version: 1,
  generator_version: '1.0.0',
  model_key: 'xtrans_w16_base',
  precision: 'fp32',
  requires: [],
  limits: {},
  io: { tile: 8, in_channels: 5, out_channels: 3 },
  weights: { file: 'w.bin', bytes: 4, sha256: '' },
  buffers: [],
  kernels: [],
  steps: [],
};

describe('parseProgram', () => {
  it('accepts a format_version 1 program', () => {
    expect(parseProgram(program)).toEqual(program);
  });

  it('rejects another format', () => {
    expect(() => parseProgram({ ...program, format: 'onnx' })).toThrow(/not an x-veon-wgsl-program/);
  });

  it('rejects format_version 2', () => {
    expect(() => parseProgram({ ...program, format_version: 2 })).toThrow(/format_version 2/);
  });
});
