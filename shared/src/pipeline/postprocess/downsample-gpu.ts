/**
 * Area downsampling of a processed image on the GPU: each output texel is the mean of a
 * factor×factor block of the source, blocks laid from the top-left corner; a right or bottom
 * remainder narrower than a block is dropped. rgba32float can't be filtered, so the shader
 * reads texels with textureLoad and writes a storage texture.
 */
import type { GpuImage } from '@/lib/types';

const WG = 16;

const SHADER = /* wgsl */ `
struct Params {
  factor: u32,
  width: u32,
  height: u32,
  _pad: u32,
}

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var output: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(${WG}, ${WG})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.width || gid.y >= params.height) { return; }
  let origin = gid.xy * params.factor;
  var sum = vec4f(0.0);
  for (var dy = 0u; dy < params.factor; dy++) {
    for (var dx = 0u; dx < params.factor; dx++) {
      sum += textureLoad(source, origin + vec2<u32>(dx, dy), 0);
    }
  }
  textureStore(output, gid.xy, sum / f32(params.factor * params.factor));
}
`;

interface Pipeline {
  pipeline: GPUComputePipeline;
  layout: GPUBindGroupLayout;
}

const pipelineCache = new WeakMap<GPUDevice, Pipeline>();

function getPipeline(device: GPUDevice): Pipeline {
  let p = pipelineCache.get(device);
  if (p) return p;
  // An explicit layout: the source is an unfilterable float texture.
  const layout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba32float' } },
      { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
    ],
  });
  const pipeline = device.createComputePipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
    compute: { module: device.createShaderModule({ code: SHADER }), entryPoint: 'main' },
  });
  p = { pipeline, layout };
  pipelineCache.set(device, p);
  return p;
}

/**
 * Box-averages `src` by `factor` into a new floor(W/factor) × floor(H/factor) rgba32float image
 * that the renderer can sample and a later pass can read back. The caller owns the result and
 * destroys its texture; `src` is only read.
 */
export function downsampleImage(device: GPUDevice, src: GpuImage, factor: number): GpuImage {
  const width = Math.floor(src.width / factor);
  const height = Math.floor(src.height / factor);
  const owned = new Set<GPUBuffer | GPUTexture>();
  try {
    const { pipeline, layout } = getPipeline(device);
    const output = device.createTexture({
      size: [width, height],
      format: 'rgba32float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC,
    });
    owned.add(output);
    const params = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    owned.add(params);
    device.queue.writeBuffer(params, 0, new Uint32Array([factor, width, height, 0]));

    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, device.createBindGroup({
      layout,
      entries: [
        { binding: 0, resource: src.texture.createView() },
        { binding: 1, resource: output.createView() },
        { binding: 2, resource: { buffer: params } },
      ],
    }));
    pass.dispatchWorkgroups(Math.ceil(width / WG), Math.ceil(height / WG));
    pass.end();
    device.queue.submit([encoder.finish()]);

    // Hand over only the output; the uniform buffer goes once the submitted pass is done with it.
    owned.delete(output);
    return { texture: output, width, height };
  } finally {
    for (const resource of owned) resource.destroy();
  }
}
