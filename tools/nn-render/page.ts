// Runs in headless Chrome: decodes a RAW with the app's own decoder, runs the app's neural
// demosaic strategy over the whole frame and, on run 1, posts the visible linear RGB to the server.
import { decodeRaw, initWasm, setDecodeWorkerFactory } from '@/pipeline/decode/raf-decoder';
import { channelClips, makeChannelMasks } from '@/pipeline/preprocess/preprocessor';
import { models, type Precision } from '@/pipeline/inference';
import { neuralNetStrategy } from '@/pipeline/demosaic/nn';
import type { DemosaicInput } from '@/pipeline/demosaic';
import { PATCH_SIZE } from '@/pipeline/constants';
import { getDevice } from '@/gpu/device';

setDecodeWorkerFactory(() => new Worker('./decode-worker.js', { type: 'module' }));

let device: GPUDevice | null = null;

/** The app's initPipeline order: the shared device first, then the decoder and the models on it. */
async function init(precision?: Precision): Promise<GPUDevice> {
  if (device) return device;
  const dev = await getDevice();
  // Listen before the models compile their kernels, so a shader error shows too.
  dev.addEventListener('uncapturederror', (e) => console.error('WebGPU error:', (e as GPUUncapturedErrorEvent).error.message));
  await Promise.all([initWasm(), models.init('S', dev, { precision })]);
  device = dev;
  return device;
}

/** The blend buffer is STORAGE only: copy it through a shader into a COPY_SRC buffer, then map it. */
async function readBuffer(dev: GPUDevice, src: GPUBuffer): Promise<{ data: Float32Array; unmap(): void }> {
  const mid = dev.createBuffer({ size: src.size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const read = dev.createBuffer({ size: src.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const mod = dev.createShaderModule({ code: `
    @group(0) @binding(0) var<storage, read> a: array<f32>;
    @group(0) @binding(1) var<storage, read_write> b: array<f32>;
    @compute @workgroup_size(256) fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
      let i = g.x + g.y * nw.x * 256u;
      if (i < arrayLength(&a)) { b[i] = a[i]; }
    }` });
  const pipe = dev.createComputePipeline({ layout: 'auto', compute: { module: mod, entryPoint: 'main' } });
  const bg = dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [
    { binding: 0, resource: { buffer: src } }, { binding: 1, resource: { buffer: mid } }] });
  const groups = Math.ceil(src.size / 4 / 256);
  const gx = Math.min(groups, 65535), gy = Math.ceil(groups / gx);
  const enc = dev.createCommandEncoder();
  const pass = enc.beginComputePass();
  pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(gx, gy); pass.end();
  enc.copyBufferToBuffer(mid, 0, read, 0, src.size);
  dev.queue.submit([enc.finish()]);
  await read.mapAsync(GPUMapMode.READ);
  return { data: new Float32Array(read.getMappedRange()), unmap: () => { read.unmap(); read.destroy(); mid.destroy(); } };
}

function flattenPattern(pattern: readonly (readonly number[])[], period: number): Uint32Array {
  const flat = new Uint32Array(period * period);
  for (let y = 0; y < period; y++) for (let x = 0; x < period; x++) flat[y * period + x] = pattern[y][x];
  return flat;
}

async function render(index: number, runs: number, precision?: Precision) {
  const dev = await init(precision);
  const bytes = await (await fetch(`/raw/${index}`)).arrayBuffer();
  const { prepared, prepareError } = await decodeRaw(bytes);
  if (!prepared) throw new Error(prepareError ?? 'The CFA of this file could not be prepared.');
  const { pattern, period, cfaType } = prepared.cfa;
  await models.activate(cfaType, null, 'S');
  const width = prepared.visibleWidth, height = prepared.visibleHeight;
  const input: DemosaicInput = {
    cfa: prepared.data, lut: prepared.lut, width: prepared.width, height: prepared.height,
    padTop: prepared.padTop, padLeft: prepared.padLeft, visibleWidth: width, visibleHeight: height,
    pattern: flattenPattern(pattern, period), period, cfaType,
    masks: makeChannelMasks(PATCH_SIZE, pattern, period), clipNorm: channelClips(),
  };
  const ms: number[] = [];
  for (let run = 0; run < runs; run++) {
    const t0 = performance.now();
    const out = await neuralNetStrategy.run(input, { device: dev, models }, { method: 'neural-net', modelSize: 'S' });
    await dev.queue.onSubmittedWorkDone();
    ms.push(performance.now() - t0);
    if (out.rgb instanceof Float32Array) throw new Error('Expected a GPU result from the neural strategy');
    const { buffer, stride, offsetX, offsetY } = out.rgb;
    if (run === 0) {
      const { data, unmap } = await readBuffer(dev, buffer);
      const visible = new Float32Array(width * height * 3);
      for (let y = 0; y < height; y++) {
        const from = ((y + offsetY) * stride + offsetX) * 3;
        visible.set(data.subarray(from, from + width * 3), y * width * 3);
      }
      unmap();
      const res = await fetch(`/out/${index}`, { method: 'POST', body: visible });
      if (!res.ok) throw new Error(`posting the result failed: HTTP ${res.status}`);
    }
    buffer.destroy();
  }
  return { width, height, ms, backend: models.backend };
}

(window as unknown as { nnRender: unknown }).nnRender = { render };
