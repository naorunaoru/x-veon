import { afterEach, describe, expect, it, vi } from 'vitest';

const LIMITS = [
  'maxBufferSize',
  'maxStorageBufferBindingSize',
  'maxStorageBuffersPerShaderStage',
  'maxComputeWorkgroupStorageSize',
  'maxComputeInvocationsPerWorkgroup',
  'maxComputeWorkgroupSizeX',
  'maxComputeWorkgroupSizeY',
  'maxComputeWorkgroupSizeZ',
] as const;

describe('gpu/device', () => {
  afterEach(() => { vi.unstubAllGlobals(); vi.resetModules(); });

  it('rejects when WebGPU is unavailable', async () => {
    const { getDevice } = await import('./device');
    await expect(getDevice()).rejects.toBeTruthy();
  });

  it('asks a high-performance adapter for shader-f16 and its compute and storage maxima', async () => {
    const limits = Object.fromEntries(LIMITS.map((name, i) => [name, 1000 + i]));
    const device = { lost: new Promise(() => {}) };
    const requestDevice = vi.fn().mockResolvedValue(device);
    const requestAdapter = vi.fn().mockResolvedValue({
      features: new Set(['shader-f16', 'float32-blendable', 'timestamp-query']),
      limits,
      requestDevice,
    });
    vi.stubGlobal('navigator', { gpu: { requestAdapter } });
    const { getDevice } = await import('./device');

    expect(await getDevice()).toBe(device);
    expect(requestAdapter).toHaveBeenCalledWith({ powerPreference: 'high-performance' });
    const descriptor = requestDevice.mock.calls[0][0];
    expect([...descriptor.requiredFeatures].sort()).toEqual(['float32-blendable', 'shader-f16']);
    expect(descriptor.requiredLimits).toEqual(limits);
  });

  it('asks for no optional feature the adapter lacks', async () => {
    const requestDevice = vi.fn().mockResolvedValue({ lost: new Promise(() => {}) });
    vi.stubGlobal('navigator', {
      gpu: { requestAdapter: vi.fn().mockResolvedValue({ features: new Set(), limits: {}, requestDevice }) },
    });
    const { getDevice } = await import('./device');
    await getDevice();
    expect(requestDevice.mock.calls[0][0].requiredFeatures ?? []).toEqual([]);
  });
});
