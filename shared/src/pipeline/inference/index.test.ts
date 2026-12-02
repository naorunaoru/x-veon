import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

/** A device that can compile and allocate; enough for the registry to build its runners. */
function fakeDevice(features: string[] = []): GPUDevice {
  return {
    features: new Set(features),
    limits: { maxStorageBufferBindingSize: 1 << 30, minStorageBufferOffsetAlignment: 256 },
    createShaderModule: () => ({}),
    createComputePipelineAsync: async () => ({ getBindGroupLayout: () => ({}) }),
    createBuffer: ({ size }: { size: number }) => ({ size, destroy() {} }),
    createCommandEncoder: () => ({
      beginComputePass: () => ({ setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }),
      finish: () => ({}),
    }),
    createBindGroup: () => ({}),
    queue: { writeBuffer() {}, submit() {} },
  } as unknown as GPUDevice;
}

function program(key: string, precision: 'fp32' | 'fp16') {
  return {
    format: 'x-veon-wgsl-program',
    format_version: 1,
    generator_version: '1.0.0',
    model_key: key,
    precision,
    requires: precision === 'fp16' ? ['shader-f16'] : [],
    limits: {},
    io: { tile: 288, in_channels: 7, out_channels: 3 },
    weights: { file: `${key}.${precision}.weights.bin`, bytes: 8, sha256: '' },
    buffers: [],
    kernels: [{ name: 'k', code: '' }],
    steps: [],
  };
}

function entry(key: string, cfa_type: string, base_width = 18) {
  const ref = (precision: string) => ({
    file: `${key}.${precision}.program.json`,
    sha256: '',
    weights: { file: `${key}.${precision}.weights.bin`, bytes: 8, sha256: '' },
  });
  return {
    cfa_type, base_width, in_channels: 7, source_sha256: key, file: `${key}.onnx`,
    wgsl: { generator_version: '1.0.0', programs: { fp32: ref('fp32'), fp16: ref('fp16') } },
  };
}

const manifest = { unified_w18_base: entry('unified_w18_base', 'unified', 18) };

/** Serves models.json, each program file and each weights file under ./checkpoints. */
function serve(customManifest: Record<string, unknown> = manifest) {
  const fetch = vi.fn(async (url: string, _init?: RequestInit) => {
    const name = url.replace('./checkpoints/', '');
    if (name === 'models.json') return { ok: true, json: async () => customManifest };
    const match = /^(.+)\.(fp32|fp16)\.(program\.json|weights\.bin)$/.exec(name);
    if (!match) return { ok: false, status: 404 };
    const [, key, precision, kind] = match;
    return kind === 'program.json'
      ? { ok: true, json: async () => program(key, precision as 'fp32' | 'fp16') }
      : { ok: true, arrayBuffer: async () => new ArrayBuffer(8) };
  });
  vi.stubGlobal('fetch', fetch);
  return fetch;
}

describe('model registry init and unified v8 runner sharing', () => {
  beforeEach(() => {
    vi.stubGlobal('GPUBufferUsage', { STORAGE: 0x0080, COPY_DST: 0x0008, COPY_SRC: 0x0004, UNIFORM: 0x0040 });
    vi.spyOn(console, 'log').mockImplementation(() => {});
  });
  afterEach(() => { vi.unstubAllGlobals(); vi.resetModules(); vi.restoreAllMocks(); });

  it('fails initialisation when the model list cannot be downloaded', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: false, status: 404 }));
    const { models } = await import('./index');
    await expect(models.init('S', fakeDevice())).rejects.toThrow("Couldn't download the model list (HTTP 404).");
  });

  it('fails initialisation when the model list is empty', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: true, json: async () => ({}) }));
    const { models } = await import('./index');
    await expect(models.init('S', fakeDevice())).rejects.toThrow('The model list is empty.');
  });

  it('loads unified_w18_base fp32 once for both xtrans and bayer on a device without shader-f16', async () => {
    const fetch = serve();
    const { models } = await import('./index');
    expect(models.backend).toBeNull();
    await models.init('S', fakeDevice());
    const urls = fetch.mock.calls.map(([url]) => url);
    expect(urls[0]).toBe('./checkpoints/models.json');
    for (const [, init] of fetch.mock.calls) expect(init).toEqual({ cache: 'no-cache' });
    // Unified checkpoint is downloaded once and shared across both sensor families
    expect(urls.slice(1).sort()).toEqual([
      './checkpoints/unified_w18_base.fp32.program.json',
      './checkpoints/unified_w18_base.fp32.weights.bin',
    ]);
    expect(models.backend).toBe('wgsl-fp32');
    expect([...models.availableSizes('xtrans')]).toEqual(['S']);
    expect([...models.availableSizes('bayer')]).toEqual(['S']);

    const inBuf = {} as GPUBuffer;
    const resX = await models.runBatchGpu('xtrans', inBuf, 4, 288);
    const resB = await models.runBatchGpu('bayer', inBuf, 2, 288);
    expect(resX.buffer).toBe(resB.buffer);
  });

  it('defaults to the fp16 program on a device with shader-f16', async () => {
    const fetch = serve();
    const { models } = await import('./index');
    await models.init('S', fakeDevice(['shader-f16']));
    expect(fetch.mock.calls.map(([url]) => url).slice(1).sort()).toEqual([
      './checkpoints/unified_w18_base.fp16.program.json',
      './checkpoints/unified_w18_base.fp16.weights.bin',
    ]);
    expect(models.backend).toBe('wgsl-fp16');
  });

  it('loads the fp16 program when asked, on a device with shader-f16', async () => {
    const fetch = serve();
    const { models } = await import('./index');
    await models.init('S', fakeDevice(['shader-f16']), { precision: 'fp16' });
    expect(fetch.mock.calls.map(([url]) => url)).toContain('./checkpoints/unified_w18_base.fp16.program.json');
    expect(models.backend).toBe('wgsl-fp16');
  });

  it('loads the fp32 program when asked, on a device with shader-f16', async () => {
    const fetch = serve();
    const { models } = await import('./index');
    await models.init('S', fakeDevice(['shader-f16']), { precision: 'fp32' });
    const urls = fetch.mock.calls.map(([url]) => url).slice(1);
    expect(urls).toContain('./checkpoints/unified_w18_base.fp32.program.json');
    expect(urls.some((url) => url.includes('.fp16.'))).toBe(false);
    expect(models.backend).toBe('wgsl-fp32');
  });

  it('refuses fp16 on a device without shader-f16 before downloading anything', async () => {
    const fetch = serve();
    const { models } = await import('./index');
    await expect(models.init('S', fakeDevice(), { precision: 'fp16' })).rejects.toThrow(
      'fp16 program needs the shader-f16 feature',
    );
    expect(fetch).not.toHaveBeenCalled();
    expect(models.backend).toBeNull();
  });

  it('refuses a batch whose tile size differs from the program', async () => {
    serve();
    const { models } = await import('./index');
    await models.init('S', fakeDevice());
    await expect(models.runBatchGpu('xtrans', {} as GPUBuffer, 1, 48)).rejects.toThrow(/288/);
  });
});
