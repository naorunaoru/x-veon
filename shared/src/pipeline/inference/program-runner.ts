import type { ProgramBinding, WgslProgram } from './program';

/** Every kernel reads `run.count`, the number of tiles in its dispatch, from this binding. */
const RUN_BINDING = 15;

interface Kernel {
  pipeline: GPUComputePipeline;
  layout: GPUBindGroupLayout;
}

/**
 * Runs a generated WGSL program (program.ts) on a device, as nn_wgsl/run_wgpu.py does in Python:
 * f32 [count, in_channels, tile, tile] in, f32 [count, out_channels, tile, tile] out.
 *
 * A batch whose tiles would make a binding larger than maxStorageBufferBindingSize runs as
 * sub-batches: `input` and `output` are bound as slices of the sub-batch's tiles (kernels index
 * from the first tile of their binding), activations as whole buffers sized for one sub-batch.
 */
export class ProgramRunner {
  /** Tile size in pixels. */
  readonly tile: number;
  private readonly inTileBytes: number;
  private readonly outTileBytes: number;
  /** The most tiles one dispatch may cover. */
  private readonly maxSub: number;
  private capacity = 0;
  private activations = new Map<string, GPUBuffer>();
  private output: GPUBuffer | null = null;
  /** One `run` uniform per sub-batch, so that all of them can go in one submit. */
  private uniforms: GPUBuffer[] = [];

  private constructor(
    private readonly device: GPUDevice,
    private readonly program: WgslProgram,
    private readonly kernels: Map<string, Kernel>,
    private readonly weights: GPUBuffer,
  ) {
    const { tile, in_channels, out_channels } = program.io;
    this.tile = tile;
    this.inTileBytes = in_channels * tile * tile * 4;
    this.outTileBytes = out_channels * tile * tile * 4;
    const largest = Math.max(this.inTileBytes, this.outTileBytes, ...program.buffers.map((b) => b.bytes_per_tile));
    this.maxSub = Math.floor(device.limits.maxStorageBufferBindingSize / largest);
  }

  /** Checks the device against the program, uploads the weights and compiles every kernel once. */
  static async create(device: GPUDevice, program: WgslProgram, weights: ArrayBuffer): Promise<ProgramRunner> {
    for (const feature of program.requires) {
      if (!device.features.has(feature)) throw new Error(`${program.precision} program needs the ${feature} feature`);
    }
    const limits = device.limits as unknown as Record<string, number | undefined>;
    const low = Object.entries(program.limits).filter(([name, need]) => !((limits[name] ?? 0) >= need));
    if (low.length > 0) {
      throw new Error(`device limits below program requirements: ${low.map(([name]) => name).join(', ')}`);
    }
    if (weights.byteLength !== program.weights.bytes) {
      throw new Error(`the weights are ${weights.byteLength} bytes; ${program.model_key} expects ${program.weights.bytes}`);
    }
    // Async, so that a kernel the backend can't compile rejects here with the compiler's message
    // instead of every later submit failing silently into a black image.
    const compiled = await Promise.all(program.kernels.map(async ({ name, code }) => {
      try {
        return await device.createComputePipelineAsync({
          label: name,
          layout: 'auto',
          compute: { module: device.createShaderModule({ label: name, code }), entryPoint: 'main' },
        });
      } catch (e) {
        throw new Error(`kernel ${name} failed to compile: ${(e as Error).message}`);
      }
    }));
    const kernels = new Map<string, Kernel>();
    program.kernels.forEach(({ name }, i) => {
      kernels.set(name, { pipeline: compiled[i], layout: compiled[i].getBindGroupLayout(0) });
    });
    // Buffers need a size > 0 and writeBuffer a multiple of 4 bytes.
    const data = new Uint8Array(Math.max(4, Math.ceil(weights.byteLength / 4) * 4));
    data.set(new Uint8Array(weights));
    const buffer = device.createBuffer({
      label: `${program.model_key} weights`,
      size: data.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(buffer, 0, data);
    return new ProgramRunner(device, program, kernels, buffer);
  }

  /**
   * Enqueues the program over `count` tiles of `input` and returns the runner's output buffer,
   * which the next call reuses (or, for a larger batch, replaces).
   */
  run(input: GPUBuffer, count: number): GPUBuffer {
    if (!Number.isInteger(count) || count < 1) throw new Error(`count must be a positive integer, got ${count}`);
    if (this.maxSub < 1) throw new Error(`${this.program.model_key}: one tile exceeds maxStorageBufferBindingSize`);
    const { device, program } = this;
    const sub = Math.min(count, this.maxSub);
    const align = device.limits.minStorageBufferOffsetAlignment;
    if (sub < count && (this.inTileBytes % align || this.outTileBytes % align)) {
      throw new Error(`${program.model_key}: its tiles are not ${align}-byte aligned, so a batch can't be split`);
    }
    const output = this.reserve(count);

    const encoder = device.createCommandEncoder({ label: program.model_key });
    const pass = encoder.beginComputePass();
    for (let start = 0, i = 0; start < count; start += sub, i++) {
      const n = Math.min(sub, count - start);
      device.queue.writeBuffer(this.uniforms[i], 0, new Uint32Array([n, 0, 0, 0]));
      for (const step of program.steps) {
        const { pipeline, layout } = this.kernels.get(step.kernel)!;
        const entries: GPUBindGroupEntry[] = step.bindings.map((b) => ({
          binding: b.binding, resource: this.resource(b, input, output, start, n),
        }));
        entries.push({ binding: RUN_BINDING, resource: { buffer: this.uniforms[i] } });
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, device.createBindGroup({ layout, entries }));
        const [x, y, z] = step.workgroups;
        pass.dispatchWorkgroups(x, y, z * n);
      }
    }
    pass.end();
    device.queue.submit([encoder.finish()]);
    return output;
  }

  destroy(): void {
    this.releaseBatchBuffers();
    this.weights.destroy();
  }

  private resource(b: ProgramBinding, input: GPUBuffer, output: GPUBuffer, start: number, n: number): GPUBufferBinding {
    switch (b.buffer) {
      case 'weights': return { buffer: this.weights, offset: b.offset, size: b.size };
      case 'input': return { buffer: input, offset: start * this.inTileBytes, size: n * this.inTileBytes };
      case 'output': return { buffer: output, offset: start * this.outTileBytes, size: n * this.outTileBytes };
      default: return { buffer: this.activations.get(b.buffer)! };
    }
  }

  /** Sizes the batch buffers for `count` tiles; a smaller batch reuses the ones it has. */
  private reserve(count: number): GPUBuffer {
    if (this.output && count <= this.capacity) return this.output;
    this.releaseBatchBuffers();
    const { device, program } = this;
    const sub = Math.min(count, this.maxSub);
    for (const { name, bytes_per_tile } of program.buffers) {
      this.activations.set(name, device.createBuffer({
        label: name, size: Math.max(4, bytes_per_tile * sub), usage: GPUBufferUsage.STORAGE,
      }));
    }
    this.output = device.createBuffer({
      label: `${program.model_key} output`,
      size: count * this.outTileBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    this.uniforms = Array.from({ length: Math.ceil(count / sub) }, () => device.createBuffer({
      label: 'run', size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    }));
    this.capacity = count;
    return this.output;
  }

  private releaseBatchBuffers(): void {
    for (const b of [...this.activations.values(), ...this.uniforms]) b.destroy();
    this.output?.destroy();
    this.activations.clear();
    this.uniforms = [];
    this.output = null;
    this.capacity = 0;
  }
}
