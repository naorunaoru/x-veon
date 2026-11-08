import { beforeEach, describe, expect, it, vi } from 'vitest';
import { ProgramRunner } from './program-runner';
import { parseProgram } from './program';

// jsdom has no WebGPU: a fake device records pipelines, buffers, bind groups and dispatches.
// A dispatch reads `run.count` from its uniform as it stands when its command buffer is
// submitted, as queue.writeBuffer calls made before a submit all land before its commands.

const USAGE = { STORAGE: 0x0080, COPY_DST: 0x0008, COPY_SRC: 0x0004, UNIFORM: 0x0040 };

class FakeBuffer {
  destroy = vi.fn();
  constructor(public size: number, public usage: number) {}
}

interface Dispatch {
  kernel: string;
  workgroups: [number, number, number];
  entries: { binding: number; resource: { buffer: FakeBuffer; offset?: number; size?: number } }[];
  runCount?: number;
}

function makeDevice(limits: Record<string, number> = {}) {
  const buffers: FakeBuffer[] = [];
  const kernels: string[] = [];
  const dispatches: Dispatch[] = [];
  const uniformValues = new Map<FakeBuffer, number>();
  let pending: Dispatch[] = [];
  const device = {
    features: new Set<string>(),
    limits: {
      maxStorageBufferBindingSize: 1 << 30,
      minStorageBufferOffsetAlignment: 256,
      maxComputeWorkgroupStorageSize: 16384,
      maxComputeInvocationsPerWorkgroup: 256,
      ...limits,
    },
    createBuffer: ({ size, usage }: { size: number; usage: number }) => {
      const b = new FakeBuffer(size, usage);
      buffers.push(b);
      return b;
    },
    createShaderModule: ({ code }: { code: string }) => ({ code }),
    createComputePipelineAsync: async ({ compute }: { compute: { module: { code: string } } }) => {
      kernels.push(compute.module.code);
      return { kernel: compute.module.code, getBindGroupLayout: () => ({}) };
    },
    createBindGroup: ({ entries }: { entries: Dispatch['entries'] }) => ({ entries }),
    createCommandEncoder: () => ({
      beginComputePass: () => {
        let kernel = '';
        let entries: Dispatch['entries'] = [];
        return {
          setPipeline: (p: { kernel: string }) => { kernel = p.kernel; },
          setBindGroup: (_: number, g: { entries: Dispatch['entries'] }) => { entries = g.entries; },
          dispatchWorkgroups: (x: number, y = 1, z = 1) => {
            const d: Dispatch = { kernel, workgroups: [x, y, z], entries };
            dispatches.push(d);
            pending.push(d);
          },
          end() {},
        };
      },
      finish: () => ({}),
    }),
    queue: {
      writeBuffer: (buffer: FakeBuffer, _offset: number, data: ArrayBufferView | ArrayBuffer) => {
        if (!(buffer.usage & USAGE.UNIFORM)) return;
        const view = ArrayBuffer.isView(data) ? data : new Uint8Array(data);
        uniformValues.set(buffer, new Uint32Array(view.buffer, view.byteOffset, 1)[0]);
      },
      submit: () => {
        for (const d of pending) {
          const run = d.entries.find((e) => e.binding === 15)!;
          d.runCount = uniformValues.get(run.resource.buffer);
        }
        pending = [];
      },
    },
  };
  return { device: device as unknown as GPUDevice, buffers, kernels, dispatches };
}

// tile 8: an input tile is 5·64·4 = 1280 bytes, an output tile 3·64·4 = 768, both 256-aligned.
const IN_TILE = 1280;
const OUT_TILE = 768;
const program = parseProgram({
  format: 'x-veon-wgsl-program',
  format_version: 1,
  generator_version: '1.0.0',
  model_key: 'test',
  precision: 'fp32',
  requires: [],
  limits: { maxComputeWorkgroupStorageSize: 1024, maxComputeInvocationsPerWorkgroup: 256 },
  io: { tile: 8, in_channels: 5, out_channels: 3 },
  weights: { file: 'test.bin', bytes: 512, sha256: '' },
  buffers: [{ name: 'a0', bytes_per_tile: 16 }, { name: 'a1', bytes_per_tile: 2048 }],
  kernels: [{ name: 'k0', code: 'k0' }, { name: 'k1', code: 'k1' }, { name: 'k2', code: 'k2' }],
  steps: [
    { kernel: 'k0', bindings: [{ binding: 0, buffer: 'a0' }, { binding: 1, buffer: 'input' }], workgroups: [1, 1, 1] },
    {
      kernel: 'k1',
      bindings: [{ binding: 0, buffer: 'a1' }, { binding: 1, buffer: 'input' }, { binding: 2, buffer: 'weights', offset: 0, size: 256 }],
      workgroups: [4, 1, 2],
    },
    {
      kernel: 'k1',
      bindings: [{ binding: 0, buffer: 'a1' }, { binding: 1, buffer: 'a0' }, { binding: 2, buffer: 'weights', offset: 256, size: 256 }],
      workgroups: [4, 1, 2],
    },
    {
      kernel: 'k2',
      bindings: [{ binding: 0, buffer: 'output' }, { binding: 1, buffer: 'a1' }, { binding: 2, buffer: 'input' }],
      workgroups: [3, 1, 1],
    },
  ],
});
const weights = new ArrayBuffer(512);

function input(count: number): GPUBuffer {
  return new FakeBuffer(count * IN_TILE, USAGE.STORAGE | USAGE.COPY_SRC) as unknown as GPUBuffer;
}

describe('ProgramRunner', () => {
  beforeEach(() => {
    vi.stubGlobal('GPUBufferUsage', USAGE);
  });

  it('compiles each kernel once across runs', async () => {
    const { device, kernels } = makeDevice();
    const runner = await ProgramRunner.create(device, program, weights);
    runner.run(input(4), 4);
    runner.run(input(4), 4);
    expect(kernels).toEqual(['k0', 'k1', 'k2']);
  });

  it('dispatches every step in order for the whole batch', async () => {
    const { device, dispatches } = makeDevice();
    const runner = await ProgramRunner.create(device, program, weights);
    const out = runner.run(input(4), 4) as unknown as FakeBuffer;
    expect(dispatches.map((d) => [d.kernel, ...d.workgroups, d.runCount])).toEqual([
      ['k0', 1, 1, 4, 4], ['k1', 4, 1, 8, 4], ['k1', 4, 1, 8, 4], ['k2', 3, 1, 4, 4],
    ]);
    expect(out.size).toBeGreaterThanOrEqual(4 * OUT_TILE);
    expect(out.usage & USAGE.STORAGE).toBeTruthy();
  });

  it('reuses its buffers for a smaller batch', async () => {
    const { device, buffers } = makeDevice();
    const runner = await ProgramRunner.create(device, program, weights);
    const first = runner.run(input(32), 32);
    const created = buffers.length;
    expect(runner.run(input(24), 24)).toBe(first);
    expect(buffers.length).toBe(created);
    for (const b of buffers) expect(b.destroy).not.toHaveBeenCalled();
  });

  it('splits a batch whose tiles overflow maxStorageBufferBindingSize into sub-batches', async () => {
    const limit = 10 * 2048 + 100; // the largest per-tile size is a1's 2048 bytes: 10 tiles fit
    const { device, dispatches } = makeDevice({ maxStorageBufferBindingSize: limit });
    const runner = await ProgramRunner.create(device, program, weights);
    const inBuf = input(32);
    const out = runner.run(inBuf, 32);

    for (const kernel of ['k0', 'k2']) {
      expect(dispatches.filter((d) => d.kernel === kernel).map((d) => d.runCount)).toEqual([10, 10, 10, 2]);
    }
    expect(dispatches.filter((d) => d.kernel === 'k1').map((d) => d.runCount)).toEqual([10, 10, 10, 10, 10, 10, 2, 2]);
    expect(dispatches.filter((d) => d.kernel === 'k1').map((d) => d.workgroups[2])).toEqual([20, 20, 20, 20, 20, 20, 4, 4]);

    const starts = [0, 10, 20, 30];
    const sizes = [10, 10, 10, 2];
    const slices = (buffer: unknown) => dispatches
      .filter((d) => d.kernel === 'k2')
      .map((d) => d.entries.find((e) => e.resource.buffer === buffer)!.resource)
      .map((r) => [r.offset, r.size]);
    expect(slices(inBuf)).toEqual(starts.map((s, i) => [s * IN_TILE, sizes[i] * IN_TILE]));
    expect(slices(out)).toEqual(starts.map((s, i) => [s * OUT_TILE, sizes[i] * OUT_TILE]));

    for (const d of dispatches) {
      for (const { binding, resource } of d.entries) {
        if (binding === 15) continue;
        const bound = resource.size ?? resource.buffer.size - (resource.offset ?? 0);
        expect(bound).toBeLessThanOrEqual(limit);
      }
    }
  });

  it('refuses a device whose limits are below the program requirements', async () => {
    const { device } = makeDevice({ maxComputeWorkgroupStorageSize: 512 });
    await expect(ProgramRunner.create(device, program, weights)).rejects.toThrow(
      'device limits below program requirements: maxComputeWorkgroupStorageSize',
    );
  });

  it('refuses weights of the wrong size', async () => {
    const { device } = makeDevice();
    await expect(ProgramRunner.create(device, program, new ArrayBuffer(256))).rejects.toThrow(/weights/);
  });

  it('rejects with the kernel name when a kernel fails to compile', async () => {
    const { device } = makeDevice();
    (device as unknown as Record<string, unknown>).createComputePipelineAsync = async ({ label }: { label: string }) => {
      if (label === 'k1') throw new Error('expected ; at line 3');
      return { getBindGroupLayout: () => ({}) };
    };
    await expect(ProgramRunner.create(device, program, weights)).rejects.toThrow(
      'kernel k1 failed to compile: expected ; at line 3',
    );
  });

  it('releases every buffer it created on destroy', async () => {
    const { device, buffers } = makeDevice();
    const runner = await ProgramRunner.create(device, program, weights);
    runner.run(input(4), 4);
    runner.destroy();
    for (const b of buffers) expect(b.destroy).toHaveBeenCalledTimes(1);
  });
});
