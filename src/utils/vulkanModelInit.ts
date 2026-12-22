import {Platform} from 'react-native';
import {addNativeLogListener, initLlama, toggleNativeLog} from 'llama.rn';
import type {ContextParams, LlamaContext} from 'llama.rn';
import {getVulkanRuntimeSupport} from './deviceCapabilities';

export type ExperimentalVulkanBackend = 'auto' | 'cpu' | 'vulkan';
export type ExperimentalGpuLayers = 0 | 8 | 16 | 24 | 32 | 'all';

export interface ExperimentalVulkanSelection {
  backend: ExperimentalVulkanBackend;
  layers: ExperimentalGpuLayers;
}

export interface ExperimentalVulkanInitResult {
  context: LlamaContext;
  params: ContextParams;
  backend: 'cpu' | 'vulkan';
  fallbackReason?: string;
  loadTimeMs: number;
}

export function validateExperimentalVulkanSelection(
  selection: ExperimentalVulkanSelection,
): void {
  if (
    !['auto', 'cpu', 'vulkan'].includes(selection.backend) ||
    ![0, 8, 16, 24, 32, 'all'].includes(selection.layers)
  ) {
    throw new Error('Invalid experimental Vulkan backend or GPU layer count');
  }
}

function cpuParams(params: ContextParams): ContextParams {
  return {
    ...params,
    devices: ['CPU'],
    no_gpu_devices: true,
    n_gpu_layers: 0,
    ...(params.spec_draft_n_gpu_layers !== undefined
      ? {spec_draft_n_gpu_layers: 0}
      : {}),
  };
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

async function initWithOffloadDiagnostics(
  params: ContextParams,
  onProgress?: (progress: number) => void,
): Promise<LlamaContext> {
  let listener: {remove: () => void} | undefined;
  let enabled = false;
  try {
    listener = addNativeLogListener((_level, text) => {
      const match = text.match(/offloaded\s+(\d+)\/(\d+)\s+layers to GPU/i);
      if (match) {
        console.info(
          '[PocketPalVulkan] native_offload_attempt',
          JSON.stringify({
            layers: Number(match[1]),
            totalLayers: Number(match[2]),
          }),
        );
      }
    });
    await toggleNativeLog(true);
    enabled = true;
  } catch (error) {
    console.warn(
      '[PocketPalVulkan] native_log_unavailable',
      errorMessage(error),
    );
  }
  try {
    return await initLlama(params, onProgress);
  } finally {
    if (enabled) {
      try {
        await toggleNativeLog(false);
      } catch (error) {
        console.warn(
          '[PocketPalVulkan] native_log_cleanup_failed',
          errorMessage(error),
        );
      }
    }
    listener?.remove();
  }
}

/** Initialize one opt-in Android context, with at most one CPU retry. */
export async function initExperimentalVulkanModel(
  selection: ExperimentalVulkanSelection,
  params: ContextParams,
  onFallback: (reason: string) => void,
  onProgress?: (progress: number) => void,
): Promise<ExperimentalVulkanInitResult> {
  validateExperimentalVulkanSelection(selection);
  if (Platform.OS !== 'android') {
    throw new Error('Experimental Vulkan selection is Android only');
  }

  const started = Date.now();
  let fallbackReason: string | undefined;
  let selectedDevice: string | undefined;
  const layers = selection.layers === 'all' ? -2 : selection.layers;

  if (selection.backend !== 'cpu' && layers !== 0) {
    const support = await getVulkanRuntimeSupport();
    if (support.available && support.device?.deviceName) {
      selectedDevice = support.device.deviceName;
    } else {
      fallbackReason = `vulkan_unavailable: ${support.reason || 'no_device'}`;
      onFallback(fallbackReason);
    }
  }

  const cpu = cpuParams(params);
  if (!selectedDevice) {
    const context = await initLlama(cpu, onProgress);
    return {
      context,
      params: cpu,
      backend: 'cpu',
      fallbackReason,
      loadTimeMs: Date.now() - started,
    };
  }

  const vulkan: ContextParams = {
    ...params,
    devices: [selectedDevice],
    no_gpu_devices: false,
    n_gpu_layers: layers,
    ...(params.spec_draft_n_gpu_layers !== undefined
      ? {
          spec_draft_n_gpu_layers:
            layers === -2
              ? params.spec_draft_n_gpu_layers
              : Math.min(params.spec_draft_n_gpu_layers, layers),
        }
      : {}),
  };
  let context: LlamaContext | undefined;
  try {
    context = await initWithOffloadDiagnostics(vulkan, onProgress);
  } catch (error) {
    // The patched native bridge owns and destroys a failed context on throws.
    fallbackReason = `vulkan_load_failed: ${errorMessage(error)}`;
  }

  if (context && context.gpu && context.devices?.includes(selectedDevice)) {
    return {
      context,
      params: vulkan,
      backend: 'vulkan',
      loadTimeMs: Date.now() - started,
    };
  }

  if (context) {
    fallbackReason = `vulkan_not_active: ${context.reasonNoGPU || 'device_not_used'}`;
    // Never create a second context if releasing the first one fails.
    onFallback(fallbackReason);
    await context.release();
  } else {
    onFallback(fallbackReason || 'vulkan_load_failed');
  }
  try {
    const cpuContext = await initLlama(cpu, onProgress);
    return {
      context: cpuContext,
      params: cpu,
      backend: 'cpu',
      fallbackReason,
      loadTimeMs: Date.now() - started,
    };
  } catch (error) {
    throw new Error(
      `${fallbackReason}; cpu_retry_failed: ${errorMessage(error)}`,
    );
  }
}
