import {Platform} from 'react-native';
import {addNativeLogListener, initLlama, toggleNativeLog} from 'llama.rn';
import type {ContextParams, LlamaContext} from 'llama.rn';
import {getVulkanRuntimeSupport} from '../deviceCapabilities';
import {
  initExperimentalVulkanModel,
  validateExperimentalVulkanSelection,
} from '../vulkanModelInit';
import type {ExperimentalGpuLayers} from '../vulkanModelInit';

jest.mock('../deviceCapabilities', () => ({
  getVulkanRuntimeSupport: jest.fn(),
}));

const nativeInit = initLlama as jest.Mock;
const support = getVulkanRuntimeSupport as jest.Mock;
const params: ContextParams = {model: '/models/test.gguf', n_ctx: 4096};
const gpuContext = () =>
  ({
    gpu: true,
    devices: ['Vulkan0'],
    reasonNoGPU: '',
    release: jest.fn().mockResolvedValue(undefined),
  }) as unknown as LlamaContext;
const cpuContext = () =>
  ({gpu: false, devices: [], release: jest.fn()}) as unknown as LlamaContext;

describe('experimental Vulkan model initialization', () => {
  const originalOS = Platform.OS;
  let reportFallback: jest.Mock;

  beforeEach(() => {
    Platform.OS = 'android';
    nativeInit.mockReset();
    support.mockReset().mockResolvedValue({
      available: true,
      device: {deviceName: 'Vulkan0', backend: 'Vulkan', type: 'igpu'},
    });
    reportFallback = jest.fn();
  });
  afterEach(() => {
    Platform.OS = originalOS;
  });

  it('captures native offload counts and releases the log listener', async () => {
    const remove = jest.fn();
    let listener: (level: string, text: string) => void = () => {};
    (addNativeLogListener as jest.Mock).mockImplementationOnce(callback => {
      listener = callback;
      return {remove};
    });
    nativeInit.mockImplementationOnce(async () => {
      listener('info', 'load_tensors: offloaded 8/35 layers to GPU\n');
      return gpuContext();
    });
    const log = jest.spyOn(console, 'info').mockImplementation(() => {});
    try {
      await initExperimentalVulkanModel(
        {backend: 'vulkan', layers: 8},
        params,
        reportFallback,
      );
      expect(log).toHaveBeenCalledWith(
        '[PocketPalVulkan] native_offload_attempt',
        JSON.stringify({layers: 8, totalLayers: 35}),
      );
      expect(toggleNativeLog).toHaveBeenCalledWith(true);
      expect(toggleNativeLog).toHaveBeenCalledWith(false);
      expect(remove).toHaveBeenCalledTimes(1);
    } finally {
      log.mockRestore();
    }
  });

  it.each<ExperimentalGpuLayers>([8, 16, 24, 32, 'all'])(
    'passes GPU layers %s to the actual Vulkan initialization',
    async layers => {
      nativeInit.mockResolvedValue(gpuContext());
      const result = await initExperimentalVulkanModel(
        {backend: 'vulkan', layers},
        params,
        reportFallback,
      );
      expect(nativeInit).toHaveBeenCalledTimes(1);
      expect(nativeInit.mock.calls[0][0]).toMatchObject({
        devices: ['Vulkan0'],
        no_gpu_devices: false,
        n_gpu_layers: layers === 'all' ? -2 : layers,
      });
      expect(result.backend).toBe('vulkan');
      expect(reportFallback).not.toHaveBeenCalled();
    },
  );

  it('caps spec_draft_n_gpu_layers to partial Vulkan layers while keeping all offload intact', async () => {
    nativeInit.mockResolvedValue(gpuContext());
    await initExperimentalVulkanModel(
      {backend: 'vulkan', layers: 8},
      {...params, spec_draft_n_gpu_layers: 99},
      reportFallback,
    );
    expect(nativeInit.mock.calls[0][0]).toMatchObject({
      n_gpu_layers: 8,
      spec_draft_n_gpu_layers: 8,
    });

    await initExperimentalVulkanModel(
      {backend: 'vulkan', layers: 'all'},
      {...params, spec_draft_n_gpu_layers: 99},
      reportFallback,
    );
    expect(nativeInit.mock.calls[1][0]).toMatchObject({
      n_gpu_layers: -2,
      spec_draft_n_gpu_layers: 99,
    });
  });

  it.each([
    {backend: 'cpu' as const, layers: 'all' as const},
    {backend: 'vulkan' as const, layers: 0 as const},
  ])('uses CPU for $backend and $layers layers', async selection => {
    nativeInit.mockResolvedValue(cpuContext());
    const result = await initExperimentalVulkanModel(
      selection,
      {...params, spec_draft_n_gpu_layers: 32},
      reportFallback,
    );
    expect(nativeInit.mock.calls[0][0]).toMatchObject({
      devices: ['CPU'],
      no_gpu_devices: true,
      n_gpu_layers: 0,
      spec_draft_n_gpu_layers: 0,
    });
    expect(support).not.toHaveBeenCalled();
    expect(result.backend).toBe('cpu');
  });

  it('only chooses Vulkan for auto after the runtime check succeeds', async () => {
    support.mockResolvedValue({available: false, reason: 'loader_unavailable'});
    nativeInit.mockResolvedValue(cpuContext());
    const result = await initExperimentalVulkanModel(
      {backend: 'auto', layers: 16},
      params,
      reportFallback,
    );
    expect(result.backend).toBe('cpu');
    expect(result.fallbackReason).toContain('loader_unavailable');
    expect(reportFallback).toHaveBeenCalledWith(result.fallbackReason);
    expect(nativeInit).toHaveBeenCalledTimes(1);
    expect(nativeInit.mock.calls[0][0].n_gpu_layers).toBe(0);
  });

  it('chooses Vulkan for auto when the runtime and registry checks pass', async () => {
    nativeInit.mockResolvedValue(gpuContext());
    const result = await initExperimentalVulkanModel(
      {backend: 'auto', layers: 32},
      params,
      reportFallback,
    );
    expect(support).toHaveBeenCalledTimes(1);
    expect(result.backend).toBe('vulkan');
    expect(nativeInit.mock.calls[0][0]).toMatchObject({
      devices: ['Vulkan0'],
      n_gpu_layers: 32,
    });
  });

  it('does not retry an explicit CPU failure', async () => {
    nativeInit.mockRejectedValue(new Error('CPU unavailable'));
    await expect(
      initExperimentalVulkanModel(
        {backend: 'cpu', layers: 16},
        params,
        reportFallback,
      ),
    ).rejects.toThrow('CPU unavailable');
    expect(nativeInit).toHaveBeenCalledTimes(1);
    expect(support).not.toHaveBeenCalled();
  });

  it('retries a failed Vulkan initialization once on CPU and retains its reason', async () => {
    nativeInit
      .mockRejectedValueOnce(new Error('Vulkan allocation failed'))
      .mockResolvedValueOnce(cpuContext());
    const result = await initExperimentalVulkanModel(
      {backend: 'auto', layers: 24},
      params,
      reportFallback,
    );
    expect(nativeInit).toHaveBeenCalledTimes(2);
    expect(nativeInit.mock.calls[1][0]).toMatchObject({
      devices: ['CPU'],
      n_gpu_layers: 0,
      no_gpu_devices: true,
    });
    expect(result.fallbackReason).toContain('Vulkan allocation failed');
    expect(reportFallback).toHaveBeenCalledWith(result.fallbackReason);
  });

  it('releases an inactive GPU context before retrying on CPU', async () => {
    const context = cpuContext();
    const order: string[] = [];
    (context.release as jest.Mock).mockImplementation(async () => {
      order.push('release');
    });
    nativeInit
      .mockResolvedValueOnce(context)
      .mockImplementationOnce(async () => {
        order.push('cpu');
        return cpuContext();
      });
    await initExperimentalVulkanModel(
      {backend: 'vulkan', layers: 8},
      params,
      reportFallback,
    );
    expect(order).toEqual(['release', 'cpu']);
  });

  it('does not retry if releasing the first context fails', async () => {
    const context = cpuContext();
    (context.release as jest.Mock).mockRejectedValue(
      new Error('release failed'),
    );
    nativeInit.mockResolvedValue(context);
    await expect(
      initExperimentalVulkanModel(
        {backend: 'vulkan', layers: 8},
        params,
        reportFallback,
      ),
    ).rejects.toThrow('release failed');
    expect(nativeInit).toHaveBeenCalledTimes(1);
    expect(reportFallback).toHaveBeenCalledTimes(1);
  });

  it('does not retry CPU indefinitely when both loads fail', async () => {
    nativeInit
      .mockRejectedValueOnce(new Error('GPU failed'))
      .mockRejectedValueOnce(new Error('CPU failed'));
    await expect(
      initExperimentalVulkanModel(
        {backend: 'auto', layers: 'all'},
        params,
        reportFallback,
      ),
    ).rejects.toThrow('GPU failed; cpu_retry_failed: CPU failed');
    expect(nativeInit).toHaveBeenCalledTimes(2);
  });

  it('rejects invalid settings and non-Android execution', async () => {
    expect(() =>
      validateExperimentalVulkanSelection({backend: 'auto', layers: 7 as 8}),
    ).toThrow('Invalid experimental');
    Platform.OS = 'ios';
    await expect(
      initExperimentalVulkanModel(
        {backend: 'auto', layers: 8},
        params,
        reportFallback,
      ),
    ).rejects.toThrow('Android only');
    expect(nativeInit).not.toHaveBeenCalled();
  });
});
