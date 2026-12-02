import { afterEach, describe, expect, it, vi } from 'vitest';
import { buildCaRemapTable } from '@/lib/lens/raw-ca-correct';
import { uploadNormalizedCfa } from './cfa-gpu';
import type { DemosaicInput } from './strategy';

function makeDevice(fail?: 'allocation' | 'submit', failAt = 0) {
  const buffers: { destroy: ReturnType<typeof vi.fn> }[] = [];
  const dispatches: number[] = [];
  const pass = {
    setPipeline() {},
    setBindGroup() {},
    dispatchWorkgroups(x: number) { dispatches.push(x); },
    end() {},
  };
  const device = {
    createShaderModule: vi.fn(() => ({})),
    createComputePipeline: vi.fn(() => ({ getBindGroupLayout: () => ({}) })),
    createBindGroup: vi.fn(() => ({})),
    createBuffer: vi.fn(() => {
      if (fail === 'allocation' && buffers.length === failAt) throw new Error('allocation');
      const b = { destroy: vi.fn() };
      buffers.push(b);
      return b;
    }),
    createCommandEncoder: vi.fn(() => ({
      beginComputePass: () => pass,
      finish: () => ({}),
    })),
    queue: {
      writeBuffer: vi.fn(),
      submit: vi.fn(() => { if (fail === 'submit') throw new Error('submit'); }),
    },
  } as unknown as GPUDevice;
  vi.stubGlobal('GPUBufferUsage', { STORAGE: 1, COPY_SRC: 2, COPY_DST: 4, UNIFORM: 8, MAP_READ: 16 });
  return { device, buffers, dispatches };
}

function makeInput(withCa: boolean): DemosaicInput {
  const caRemap = withCa
    ? buildCaRemapTable({ caRed: () => 1.002, caBlue: () => 0.998 }, [16, 16], 22, [2, 1, 1.5])
    : null;
  return {
    cfa: new Uint16Array(32 * 32),
    lut: new Float32Array(3 * 65536),
    width: 32,
    height: 32,
    padTop: 0,
    padLeft: 0,
    visibleWidth: 32,
    visibleHeight: 32,
    pattern: new Uint32Array([0, 1, 1, 2]),
    period: 2,
    cfaType: 'bayer',
    clipNorm: [0.96, 0.96, 0.96],
    caRemap,
  };
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe('uploadNormalizedCfa', () => {
  it('dispatches only SHADER_NORMALIZE when caRemap is absent and releases temporaries', () => {
    const { device, buffers, dispatches } = makeDevice();
    const out = uploadNormalizedCfa(device, makeInput(false));
    expect(dispatches).toHaveLength(1);
    expect(out).toBe(buffers[0]);
    expect(buffers[0].destroy).not.toHaveBeenCalled();
    for (const b of buffers.slice(1)) expect(b.destroy).toHaveBeenCalledTimes(1);
  });

  it('skips SHADER_CA_CORRECT when applyCa is false so v8 splat receives unshifted photosites', () => {
    const { device, buffers, dispatches } = makeDevice();
    const out = uploadNormalizedCfa(device, makeInput(true), 0, { applyCa: false });
    expect(dispatches).toHaveLength(1);
    expect(out).toBe(buffers[0]);
    expect(buffers[0].destroy).not.toHaveBeenCalled();
    for (const b of buffers.slice(1)) expect(b.destroy).toHaveBeenCalledTimes(1);
  });

  it('chains SHADER_NORMALIZE + SHADER_CA_CORRECT in one submit when caRemap is present', () => {
    const { device, buffers, dispatches } = makeDevice();
    const out = uploadNormalizedCfa(device, makeInput(true));
    expect(dispatches).toHaveLength(2);
    expect(device.queue.submit).toHaveBeenCalledTimes(1);
    expect(out).toBe(buffers[0]);
    expect(buffers[0].destroy).not.toHaveBeenCalled();
    for (const b of buffers.slice(1)) expect(b.destroy).toHaveBeenCalledTimes(1);
  });

  it('releases output and all temporaries when CA buffer allocation or submit fails', () => {
    for (const at of [0, 3, 5, 6]) {
      const { device, buffers } = makeDevice('allocation', at);
      expect(() => uploadNormalizedCfa(device, makeInput(true))).toThrow('allocation');
      for (const b of buffers) expect(b.destroy).toHaveBeenCalledTimes(1);
    }
    const { device, buffers } = makeDevice('submit');
    expect(() => uploadNormalizedCfa(device, makeInput(true))).toThrow('submit');
    for (const b of buffers) expect(b.destroy).toHaveBeenCalledTimes(1);
  });
});
