jest.unmock('../../store');

import {runInAction} from 'mobx';
import {LlamaContext} from 'llama.rn';

import {modelStore} from '..';
import {chatSessionRepository} from '../../repositories/ChatSessionRepository';
import {basicModel} from '../../../jest/fixtures/models';
import {initExperimentalVulkanModel} from '../../utils/vulkanModelInit';

jest.mock('../../utils/vulkanModelInit', () => ({
  ...jest.requireActual('../../utils/vulkanModelInit'),
  initExperimentalVulkanModel: jest.fn(),
}));

jest.mock('../../utils/deviceCapabilities', () => ({
  ...jest.requireActual('../../utils/deviceCapabilities'),
  checkGpuSupport: jest.fn().mockResolvedValue({isSupported: false}),
  isHighEndDevice: jest.fn().mockResolvedValue(false),
}));

jest.mock('../../services/downloads', () => ({
  DownloadCancelledError: class extends Error {},
  downloadManager: {
    isDownloading: jest.fn().mockReturnValue(false),
    startDownload: jest.fn(),
    cancelDownload: jest.fn(),
    setCallbacks: jest.fn(),
    syncWithActiveDownloads: jest.fn().mockResolvedValue(undefined),
  },
}));

jest.mock('../../services/deviceRules/rules', () => ({
  fetchRules: jest.fn().mockResolvedValue(null),
}));

const flush = async () => {
  for (let i = 0; i < 20; i += 1) {
    await new Promise(resolve => setImmediate(resolve));
  }
};

const waitUntil = async (condition: () => boolean) => {
  for (let i = 0; i < 200 && !condition(); i += 1) {
    await new Promise(resolve => setImmediate(resolve));
  }
  expect(condition()).toBe(true);
};

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>(res => {
    resolve = res;
  });
  return {promise, resolve};
}

function loadFakeModel({multimodal = false} = {}) {
  const context = {
    id: 1,
    release: jest.fn().mockResolvedValue(undefined),
    releaseMultimodal: jest.fn().mockResolvedValue(undefined),
    stopCompletion: jest.fn().mockResolvedValue(undefined),
    completion: jest.fn(),
    isMultimodalEnabled: jest.fn().mockResolvedValue(multimodal),
  };
  const engine = {
    completion: jest.fn((...args: unknown[]) => context.completion(...args)),
    stopCompletion: jest.fn().mockResolvedValue(undefined),
  };
  runInAction(() => {
    modelStore.context = context as unknown as LlamaContext;
    modelStore.engine = engine;
    modelStore.isMultimodalActive = multimodal;
  });
  return {context, engine};
}

describe('ModelStore generation lease', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    runInAction(() => {
      modelStore.models = [];
      modelStore.activeModelId = undefined;
      modelStore.context = undefined;
      modelStore.engine = undefined;
      modelStore.isMultimodalActive = false;
      modelStore.inferencing = false;
      modelStore.isStreaming = false;
    });
  });

  afterEach(async () => {
    modelStore.abortActiveGeneration();
    await modelStore.releaseContext(true);
  });

  it('grants nothing without a loaded model', async () => {
    expect(await modelStore.acquireGeneration()).toBeNull();
    expect(modelStore.tryAcquireGeneration()).toBeNull();
  });

  describe('Vulkan runtime recovery', () => {
    const fatal = () => new Error('RNLLAMA_FATAL_DECODE status=-3');
    const prepare = async () => {
      const {context} = loadFakeModel();
      const model = {...basicModel, id: 'vulkan-recovery-model'};
      runInAction(() => {
        modelStore.models = [model];
        modelStore.activeModelId = model.id;
      });
      runInAction(() => {
        modelStore.experimentalVulkanSelection = {
          backend: 'vulkan',
          layers: 'all',
        };
        modelStore.lastVulkanFallbackReason = null;
        modelStore.contextInitParams.speculativeEnabled = false;
      });
      const initialize = initExperimentalVulkanModel as jest.Mock;
      initialize.mockImplementation(async (_selection, params) => ({
        context: {
          gpu: false,
          devices: [],
          release: jest.fn().mockResolvedValue(undefined),
        },
        params: {
          ...params,
          devices: ['CPU'],
          no_gpu_devices: true,
          n_gpu_layers: 0,
        },
        backend: 'cpu',
        loadTimeMs: 1,
      }));
      const lease = (await modelStore.acquireGeneration())!;
      return {
        context,
        activeContext: modelStore.context!,
        model,
        lease,
        initialize,
        restore: () => {
          modelStore.experimentalVulkanSelection = undefined;
        },
      };
    };

    it('waits for the failed lease, prevents new grants, then recovers once', async () => {
      const p = await prepare();
      try {
        (modelStore as any).scheduleVulkanRecovery(
          p.activeContext,
          p.model,
          fatal(),
          {isMultimodalInit: false},
        );
        (modelStore as any).scheduleVulkanRecovery(
          p.activeContext,
          p.model,
          fatal(),
          {isMultimodalInit: false},
        );
        await flush();
        expect(p.context.release).not.toHaveBeenCalled();
        expect(p.lease.signal.aborted).toBe(false);
        expect(modelStore.tryAcquireGeneration()).toBeNull();
        const nextGeneration = modelStore.acquireGeneration();
        p.lease.end();
        await (modelStore as any).contextOperationMutex;
        expect(p.context.release).toHaveBeenCalledTimes(1);
        expect(p.initialize).toHaveBeenCalledTimes(1);
        expect(p.initialize.mock.calls[0][0]).toEqual({
          backend: 'cpu',
          layers: 'all',
        });
        expect(modelStore.activeContextSettings?.n_gpu_layers).toBe(0);
        expect(modelStore.lastVulkanFallbackReason).toContain('status=-3');
        const nextLease = await nextGeneration;
        expect(nextLease).not.toBeNull();
        nextLease?.end();
      } finally {
        p.lease.end();
        p.restore();
      }
    });

    it('does not recover after cancellation or unrelated errors', async () => {
      const p = await prepare();
      try {
        (modelStore as any).scheduleVulkanRecovery(
          p.activeContext,
          p.model,
          new Error('Context is full'),
          {isMultimodalInit: false},
        );
        p.lease.abort();
        (modelStore as any).scheduleVulkanRecovery(
          p.activeContext,
          p.model,
          fatal(),
          {isMultimodalInit: false},
        );
        p.lease.end();
        await flush();
        expect(p.context.release).not.toHaveBeenCalled();
        expect(p.initialize).not.toHaveBeenCalled();
      } finally {
        p.lease.end();
        p.restore();
      }
    });

    it('honours an unload requested while the failing lease is active', async () => {
      const p = await prepare();
      try {
        (modelStore as any).scheduleVulkanRecovery(
          p.activeContext,
          p.model,
          fatal(),
          {isMultimodalInit: false},
        );
        const unload = modelStore.manualReleaseContext();
        p.lease.end();
        await unload;
        expect(p.context.release).toHaveBeenCalledTimes(1);
        expect(p.initialize).not.toHaveBeenCalled();
      } finally {
        p.lease.end();
        p.restore();
      }
    });

    it('does not initialize CPU if native release fails', async () => {
      const p = await prepare();
      const error = jest.spyOn(console, 'error').mockImplementation(() => {});
      try {
        p.context.release.mockRejectedValueOnce(new Error('release failed'));
        (modelStore as any).scheduleVulkanRecovery(
          p.activeContext,
          p.model,
          fatal(),
          {isMultimodalInit: false},
        );
        p.lease.end();
        await (modelStore as any).contextOperationMutex;
        expect(p.initialize).not.toHaveBeenCalled();
        expect(modelStore.context).toBe(p.activeContext);
        expect(modelStore.engine).toBeUndefined();
        expect(modelStore.lastVulkanFallbackReason).toContain('status=-3');
      } finally {
        error.mockRestore();
        p.lease.end();
        p.restore();
      }
    });

    it('discards a CPU context if the backend choice changes during reload', async () => {
      const p = await prepare();
      const init = deferred<any>();
      const cpuContext = {
        gpu: false,
        devices: [],
        release: jest.fn().mockResolvedValue(undefined),
      };
      p.initialize.mockReturnValueOnce(init.promise);
      try {
        (modelStore as any).scheduleVulkanRecovery(
          p.activeContext,
          p.model,
          fatal(),
          {isMultimodalInit: false},
        );
        p.lease.end();
        await waitUntil(() => p.initialize.mock.calls.length === 1);
        modelStore.setExperimentalVulkanSelection(undefined);
        init.resolve({
          context: cpuContext,
          params: {n_gpu_layers: 0},
          backend: 'cpu',
          loadTimeMs: 1,
        });
        await (modelStore as any).contextOperationMutex;
        expect(cpuContext.release).toHaveBeenCalledTimes(1);
        expect(modelStore.context).toBeUndefined();
        expect(modelStore.lastVulkanFallbackReason).toBeNull();
      } finally {
        p.lease.end();
        p.restore();
      }
    });
  });

  it('release aborts the held lease and frees the context only after it ends', async () => {
    const {context} = loadFakeModel();
    const lease = await modelStore.acquireGeneration();
    expect(lease).not.toBeNull();

    const releasing = modelStore.releaseContext();
    await flush();

    expect(lease!.signal.aborted).toBe(true);
    expect(context.release).not.toHaveBeenCalled();
    expect(context.stopCompletion).not.toHaveBeenCalled();

    lease!.end();
    await releasing;
    expect(context.release).toHaveBeenCalledTimes(1);
    expect(modelStore.engine).toBeUndefined();
  });

  it('grants no lease while a release is between abort and free', async () => {
    loadFakeModel();
    const lease = await modelStore.acquireGeneration();
    const releasing = modelStore.releaseContext();
    await flush();

    lease!.end();
    expect(modelStore.tryAcquireGeneration()).toBeNull();
    await releasing;
  });

  it('a send waiting during an unload resolves null once the release is done', async () => {
    const {context} = loadFakeModel();
    const lease1 = await modelStore.acquireGeneration();
    const order: string[] = [];
    context.release.mockImplementation(async () => {
      order.push('release');
    });

    const send2 = modelStore.acquireGeneration().then(lease => {
      order.push('send2');
      return lease;
    });
    const unloading = modelStore.manualReleaseContext();
    await waitUntil(() => lease1!.signal.aborted);
    lease1!.end();

    expect(await send2).toBeNull();
    await unloading;
    expect(order).toEqual(['release', 'send2']);
  });

  it('a send waiting during a model switch gets a lease on the new model', async () => {
    const {context: oldContext, engine: oldEngine} = loadFakeModel();
    const lease1 = await modelStore.acquireGeneration();
    const {initLlama} = require('llama.rn');
    (initLlama as jest.Mock).mockReset();
    (initLlama as jest.Mock).mockResolvedValue({
      id: 2,
      release: jest.fn().mockResolvedValue(undefined),
      isMultimodalEnabled: jest.fn().mockResolvedValue(false),
    });

    const send2 = modelStore.acquireGeneration();
    const switching = modelStore.initContext(basicModel);
    await waitUntil(() => lease1!.signal.aborted);
    expect(oldContext.release).not.toHaveBeenCalled();
    lease1!.end();

    const lease2 = await send2;
    await switching;
    expect(oldContext.release).toHaveBeenCalledTimes(1);
    expect(lease2).not.toBeNull();
    expect(lease2!.engine).not.toBe(oldEngine);
    expect(lease2!.engine).toBe(modelStore.engine);
    lease2!.end();
  });

  it('a lease holder never waits on the context mutex, so a queued release completes', async () => {
    const {context} = loadFakeModel();
    const lease = await modelStore.acquireGeneration();
    const releasing = modelStore.releaseContext();
    await waitUntil(() => lease!.signal.aborted);

    modelStore.reprobeRemoteCapsAfterCompletion();
    lease!.end();

    await releasing;
    expect(context.release).toHaveBeenCalledTimes(1);
  });

  describe('VideoPal image completion', () => {
    it('skips frames while a completion holds the lease, stops it on abort, and release waits only for it', async () => {
      const {context, engine} = loadFakeModel({multimodal: true});
      const firstFrame = deferred<{text: string}>();
      context.completion.mockReturnValueOnce(firstFrame.promise);
      const onComplete = jest.fn();

      const running = modelStore.startImageCompletion({
        prompt: 'what is this?',
        image_path: '/frame1.jpg',
        onComplete,
      });
      await waitUntil(() => context.completion.mock.calls.length === 1);
      expect(engine.completion).toHaveBeenCalledTimes(1);
      expect(modelStore.inferencing).toBe(true);

      await modelStore.startImageCompletion({
        prompt: 'what is this?',
        image_path: '/frame2.jpg',
      });
      expect(context.completion).toHaveBeenCalledTimes(1);
      expect(engine.completion).toHaveBeenCalledTimes(1);

      modelStore.abortActiveGeneration();
      await new Promise(resolve => setTimeout(resolve, 1000));
      expect(context.stopCompletion).toHaveBeenCalledTimes(1);

      const releasing = modelStore.releaseContext();
      await flush();
      expect(context.release).not.toHaveBeenCalled();

      firstFrame.resolve({text: 'a cat'});
      await running;
      await releasing;
      expect(onComplete).toHaveBeenCalledWith('a cat');
      expect(modelStore.inferencing).toBe(false);
      expect(context.releaseMultimodal).toHaveBeenCalledTimes(1);
      expect(context.release).toHaveBeenCalledTimes(1);
    });

    it('skips the completion when the lease is aborted while settings load', async () => {
      const {context} = loadFakeModel({multimodal: true});
      const settings = deferred<any>();
      jest
        .spyOn(chatSessionRepository, 'getGlobalCompletionSettings')
        .mockReturnValueOnce(settings.promise);

      const running = modelStore.startImageCompletion({
        prompt: 'what is this?',
        image_path: '/frame1.jpg',
      });
      await flush();
      modelStore.abortActiveGeneration();
      settings.resolve({});
      await running;

      expect(context.completion).not.toHaveBeenCalled();
      expect(context.stopCompletion).not.toHaveBeenCalled();
      expect(modelStore.inferencing).toBe(false);
      const next = modelStore.tryAcquireGeneration();
      expect(next).not.toBeNull();
      next?.end();
    });

    it.each([
      [
        'throws synchronously',
        () => {
          throw new Error('Context not found');
        },
      ],
      ['returns undefined', () => undefined],
    ])(
      'an abort whose stopCompletion %s does not throw, and the completion still settles',
      async (_label, stop) => {
        const warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
        const {context} = loadFakeModel({multimodal: true});
        context.stopCompletion.mockImplementation(stop);
        const frame = deferred<{text: string}>();
        context.completion.mockReturnValueOnce(frame.promise);
        const onComplete = jest.fn();

        const running = modelStore.startImageCompletion({
          prompt: 'what is this?',
          image_path: '/frame1.jpg',
          onComplete,
        });
        await waitUntil(() => context.completion.mock.calls.length === 1);

        expect(() => modelStore.abortActiveGeneration()).not.toThrow();
        frame.resolve({text: 'a cat'});
        await running;

        expect(context.stopCompletion).toHaveBeenCalledTimes(1);
        expect(onComplete).toHaveBeenCalledWith('a cat');
        expect(modelStore.inferencing).toBe(false);
        warn.mockRestore();
      },
    );
  });
});
