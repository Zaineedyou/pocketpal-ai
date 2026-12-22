import {Platform} from 'react-native';
import NativeHardwareInfo, {VulkanInfo} from '../../specs/NativeHardwareInfo';
import {getAvailableDevices} from '../deviceSelection';
import {getVulkanRuntimeSupport} from '../deviceCapabilities';

jest.mock('../deviceSelection', () => ({getAvailableDevices: jest.fn()}));
jest.mock('../../specs/NativeHardwareInfo', () => ({
  __esModule: true,
  default: {getGPUInfo: jest.fn()},
}));

const discover = getAvailableDevices as jest.Mock;
const gpuInfo = NativeHardwareInfo.getGPUInfo as jest.Mock;
const profile: VulkanInfo = {
  loaderAvailable: true,
  available: true,
  reason: '',
  devices: [
    {
      name: 'Mali-G925-Immortalis MC11',
      apiVersion: '1.3.278',
      vendorId: 5045,
      deviceId: 3627024400,
      driverVersion: 205524992,
      driverName: 'Mali',
      driverInfo: 'test-driver',
      computeQueue: true,
      computeQueueFamily: 0,
      fp16: true,
      int8: true,
      integerDotProduct: true,
      integerDotProductQueried: true,
      subgroupSize: 16,
      bufferDeviceAddress: true,
      scalarBlockLayout: true,
      storageBuffer16BitAccess: true,
    },
  ],
};

describe('experimental Vulkan runtime support', () => {
  const originalOS = Platform.OS;
  beforeEach(() => {
    Platform.OS = 'android';
    discover.mockReset().mockResolvedValue([]);
    gpuInfo.mockReset().mockResolvedValue({vulkan: profile});
  });
  afterEach(() => {
    Platform.OS = originalOS;
  });

  it.each(['gpu', 'igpu'])('accepts an enumerated Vulkan %s', async type => {
    const device = {
      backend: 'Vulkan',
      type,
      deviceName: 'Vulkan0',
      maxMemorySize: 11864199168,
    };
    discover.mockResolvedValue([device]);
    await expect(getVulkanRuntimeSupport()).resolves.toMatchObject({
      available: true,
      device,
    });
  });

  it('requires an actual Vulkan device, even if hardware capabilities pass', async () => {
    discover.mockResolvedValue([
      {backend: 'CPU', type: 'cpu', deviceName: 'CPU', maxMemorySize: 0},
      {backend: 'OpenCL', type: 'gpu', deviceName: 'GPU0', maxMemorySize: 0},
    ]);
    await expect(getVulkanRuntimeSupport()).resolves.toMatchObject({
      available: false,
      reason: 'no_ggml_vulkan_device',
    });
  });

  it('does not query ggml when the optional loader is unavailable', async () => {
    gpuInfo.mockResolvedValue({
      vulkan: {
        ...profile,
        loaderAvailable: false,
        available: false,
        reason: 'loader_unavailable',
      },
    });
    await expect(getVulkanRuntimeSupport()).resolves.toMatchObject({
      available: false,
      reason: 'loader_unavailable',
    });
    expect(discover).not.toHaveBeenCalled();
  });

  it('requires a compute queue and 16-bit storage', async () => {
    await expect(
      getVulkanRuntimeSupport({
        ...profile,
        devices: [{...profile.devices[0], computeQueue: false}],
      }),
    ).resolves.toMatchObject({available: false, reason: 'no_compute_device'});
    expect(discover).not.toHaveBeenCalled();
  });

  it('reports a failed query without throwing into initialization', async () => {
    gpuInfo.mockRejectedValue(new Error('native unavailable'));
    await expect(getVulkanRuntimeSupport()).resolves.toEqual({
      available: false,
      reason: 'query_failed',
    });
  });

  it('does not invoke the Android query on iOS', async () => {
    Platform.OS = 'ios';
    await expect(getVulkanRuntimeSupport()).resolves.toEqual({
      available: false,
      reason: 'not_android',
    });
    expect(gpuInfo).not.toHaveBeenCalled();
  });
});
