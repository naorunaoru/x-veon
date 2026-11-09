import { afterEach, describe, expect, it, vi } from 'vitest';
import type { GpuImage } from '@/lib/types';
import { downsampleImage } from './downsample-gpu';

function fixture(fail?: string) {
  vi.stubGlobal('GPUBufferUsage', { STORAGE: 1, COPY_DST: 2, COPY_SRC: 4, UNIFORM: 8 });
  vi.stubGlobal('GPUTextureUsage', { STORAGE_BINDING: 1, TEXTURE_BINDING: 2, COPY_SRC: 4 });
  vi.stubGlobal('GPUShaderStage', { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 });
  const buffers: { destroy: ReturnType<typeof vi.fn> }[] = [];
  const textures: { descriptor: GPUTextureDescriptor; destroy: ReturnType<typeof vi.fn> }[] = [];
  const writes: Uint32Array[] = [];
  const dispatches: number[][] = [];
  const check = (stage: string) => { if (fail === stage) throw new Error(stage); };
  const pass = { setPipeline() {}, setBindGroup() {}, dispatchWorkgroups: (...xy: number[]) => dispatches.push(xy), end() {} };
  const device = {
    createShaderModule: () => { check('setup'); return {}; },
    createBindGroupLayout: () => ({}),
    createPipelineLayout: () => ({}),
    createComputePipeline: () => ({}),
    createBuffer: () => {
      check('buffer');
      const buffer = { destroy: vi.fn() }; buffers.push(buffer); return buffer;
    },
    createTexture: (descriptor: GPUTextureDescriptor) => {
      check('texture');
      const texture = { descriptor, destroy: vi.fn(), createView: () => ({}) }; textures.push(texture); return texture;
    },
    createBindGroup: () => { check('binding'); return {}; },
    createCommandEncoder: () => { check('encoding'); return { beginComputePass: () => pass, finish: () => ({}) }; },
    queue: {
      writeBuffer: (_buffer: unknown, _offset: number, data: Uint32Array) => { check('upload'); writes.push(new Uint32Array(data)); },
      submit: () => check('submit'),
    },
  } as unknown as GPUDevice;
  const source = { texture: { destroy: vi.fn(), createView: () => ({}) }, width: 6011, height: 4005 } as unknown as GpuImage;
  return { device, source, buffers, textures, writes, dispatches };
}

afterEach(() => vi.unstubAllGlobals());

describe('downsampleImage', () => {
  it('box-averages to floor(W/f) × floor(H/f) rgba32float and hands over only the output', () => {
    const f = fixture();
    const small = downsampleImage(f.device, f.source, 6);
    expect(small).toEqual({ texture: f.textures[0], width: 1001, height: 667 });
    expect(f.textures).toHaveLength(1);
    expect(f.textures[0].descriptor).toMatchObject({ size: [1001, 667], format: 'rgba32float' });
    // TEXTURE_BINDING | STORAGE_BINDING | COPY_SRC
    expect(f.textures[0].descriptor.usage).toBe(2 | 1 | 4);
    expect(f.writes).toEqual([new Uint32Array([6, 1001, 667, 0])]);
    expect(f.dispatches).toEqual([[Math.ceil(1001 / 16), Math.ceil(667 / 16)]]);
    expect(f.textures[0].destroy).not.toHaveBeenCalled();
    for (const b of f.buffers) expect(b.destroy).toHaveBeenCalledTimes(1);
    expect((f.source.texture as unknown as { destroy: ReturnType<typeof vi.fn> }).destroy).not.toHaveBeenCalled();
  });

  it.each(['setup', 'texture', 'buffer', 'upload', 'binding', 'encoding', 'submit'])('frees its temporaries after a %s failure', stage => {
    const f = fixture(stage);
    expect(() => downsampleImage(f.device, f.source, 6)).toThrow(stage);
    for (const r of [...f.buffers, ...f.textures]) expect(r.destroy).toHaveBeenCalledTimes(1);
    expect((f.source.texture as unknown as { destroy: ReturnType<typeof vi.fn> }).destroy).not.toHaveBeenCalled();
  });
});
