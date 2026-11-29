/**
 * Shared WebGPU device provider: the models, GPU demosaic, post-process and renderer all take
 * the one device from getDevice(), so their buffers and textures pass between them directly.
 */
let devicePromise: Promise<GPUDevice> | null = null;

/** Raised to the adapter's maxima: the neural demosaic's programs bind large buffers and may need more. */
const RAISED_LIMITS = [
  'maxBufferSize',
  'maxStorageBufferBindingSize',
  'maxStorageBuffersPerShaderStage',
  'maxComputeWorkgroupStorageSize',
  'maxComputeInvocationsPerWorkgroup',
  'maxComputeWorkgroupSizeX',
  'maxComputeWorkgroupSizeY',
  'maxComputeWorkgroupSizeZ',
] as const;

export function getDevice(): Promise<GPUDevice> {
  if (!devicePromise) {
    devicePromise = (async () => {
      const adapter = await navigator.gpu.requestAdapter({
        powerPreference: 'high-performance',
      });
      if (!adapter) throw new Error('WebGPU adapter not available');

      const features: GPUFeatureName[] = [];
      if (adapter.features.has('float32-blendable')) features.push('float32-blendable');
      // The fp16 neural demosaic programs need it.
      if (adapter.features.has('shader-f16')) features.push('shader-f16');

      const device = await adapter.requestDevice({
        requiredFeatures: features.length > 0 ? features : undefined,
        requiredLimits: Object.fromEntries(RAISED_LIMITS.map((name) => [name, adapter.limits[name]])),
      });

      device.lost.then((info) => {
        console.warn('WebGPU device lost:', info.message);
        devicePromise = null;
      });

      return device;
    })();
  }
  return devicePromise;
}
