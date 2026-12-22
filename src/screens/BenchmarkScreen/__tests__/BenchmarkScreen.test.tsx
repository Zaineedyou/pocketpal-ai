import React from 'react';

import {cloneDeep} from 'lodash';
import {LlamaContext} from 'llama.rn';

import {submitBenchmark} from '../../../api/benchmark';
import {LocalCompletionEngine} from '../../../api/completionEngines';

import {
  act,
  fireEvent,
  render,
  waitFor,
  waitForElementToBeRemoved,
} from '../../../../jest/test-utils';
import {
  mockResult,
  mockSubmittedResult,
} from '../../../../jest/fixtures/benchmark';

import {BenchmarkScreen} from '../BenchmarkScreen';

import {benchmarkStore, modelStore, uiStore} from '../../../store';
import {l10n} from '../../../locales';
import {mockLlamaContextParams} from '../../../../jest/fixtures/models';

jest.mock('../../../api/benchmark', () => ({
  submitBenchmark: jest.fn().mockResolvedValue(undefined),
}));

describe('BenchmarkScreen', () => {
  beforeEach(() => {
    benchmarkStore.results = [
      cloneDeep(mockResult),
      cloneDeep(mockSubmittedResult),
    ];
    jest.clearAllMocks();

    // Reset modelStore state to avoid cross-test leakage
    modelStore.isContextLoading = false;
    modelStore.loadingModel = undefined;
    modelStore.activeModelId = undefined;
    modelStore.context = undefined;
    modelStore.engine = new LocalCompletionEngine(
      new LlamaContext(mockLlamaContextParams),
    );

    // Ensure initContext has a resolved default implementation
    (modelStore.initContext as jest.Mock).mockReset?.();
    (modelStore.initContext as jest.Mock).mockResolvedValue(Promise.resolve());
  });

  describe('Model Initialization', () => {
    it('should show loading indicator during model initialization', async () => {
      const initPromise = new Promise(resolve => setTimeout(resolve, 100));
      (modelStore.initContext as jest.Mock).mockReturnValue(initPromise);
      modelStore.isContextLoading = true;
      modelStore.loadingModel = modelStore.models[0];

      const {getByTestId} = render(<BenchmarkScreen />);

      // Verify loading indicator is shown
      expect(getByTestId('loading-indicator-model-init')).toBeDefined();

      // Wait for initialization to complete
      await initPromise;
    });

    it('should hide loading indicator after model initialization completes', async () => {
      // Loading context
      modelStore.isContextLoading = true;
      modelStore.loadingModel = modelStore.models[0];

      const {getByTestId, queryByTestId} = render(<BenchmarkScreen />);
      expect(getByTestId('loading-indicator-model-init')).toBeDefined();

      // Complete loading
      await act(async () => {
        modelStore.isContextLoading = false;
        modelStore.loadingModel = undefined;
      });

      // Verify loading indicator is removed
      await waitFor(
        () => {
          expect(queryByTestId('loading-indicator-model-init')).toBeNull();
        },
        {timeout: 5000},
      );
    });

    it('should show model selector with available models', () => {
      const {getByText} = render(<BenchmarkScreen />);

      // Open model selector
      fireEvent.press(getByText('Select Model'));

      // Verify available models are shown
      modelStore.availableModels.forEach(model => {
        expect(getByText(model.name)).toBeDefined();
      });
    });

    it('should show placeholder when no models are available', () => {
      const originalModels = modelStore.models;
      modelStore.models = [];

      const {getByText} = render(<BenchmarkScreen />);

      // Open model selector
      fireEvent.press(getByText('Select Model'));

      // Verify placeholder is shown
      expect(getByText('No models downloaded')).toBeDefined();

      // Restore
      modelStore.models = originalModels;
    });

    it('should initialize model when selected', async () => {
      const {getByText} = render(<BenchmarkScreen />);
      const modelToSelect = modelStore.availableModels[0];

      // Open model selector and select a model
      fireEvent.press(getByText('Select Model'));
      fireEvent.press(getByText(modelToSelect.name));

      // Verify selectModel was called
      expect(modelStore.selectModel).toHaveBeenCalledWith(modelToSelect);
    });

    it.each([false, true])(
      'reselecting the active model checks backend freshness (stale=%s)',
      async needsReload => {
        const model = modelStore.availableModels[0];
        modelStore.activeModelId = model.id;
        modelStore.context = new LlamaContext(mockLlamaContextParams);
        const stale = jest
          .spyOn(modelStore, 'isExperimentalVulkanContextStale', 'get')
          .mockReturnValue(needsReload);
        try {
          const {getByText, getAllByText} = render(<BenchmarkScreen />);
          await act(async () => {
            fireEvent.press(getByText(model.name));
          });
          await act(async () =>
            fireEvent.press(getAllByText(model.name).pop()!),
          );
          expect(modelStore.selectModel).toHaveBeenCalledTimes(
            needsReload ? 1 : 0,
          );
        } finally {
          stale.mockRestore();
        }
      },
    );
  });

  describe('Benchmark Execution', () => {
    it('keeps the current context when backend settings are current', async () => {
      modelStore.activeModelId = modelStore.models[0].id;
      const context = new LlamaContext(mockLlamaContextParams);
      (context.bench as jest.Mock).mockResolvedValue({
        speedPp: 100,
        speedTg: 10,
      });
      modelStore.context = context;
      const {getByTestId} = render(<BenchmarkScreen />);
      fireEvent.press(getByTestId('start-test-button'));
      await waitFor(() => expect(benchmarkStore.addResult).toHaveBeenCalled());
      expect(modelStore.selectModel).not.toHaveBeenCalled();
      expect(context.bench).toHaveBeenCalledTimes(1);
    });

    it.each(['ready', 'superseded', 'model-changed', 'no-context', 'failed'])(
      'refreshes stale backend settings before starting (%s)',
      async outcome => {
        const model = modelStore.models[0];
        modelStore.activeModelId = model.id;
        const oldContext = new LlamaContext(mockLlamaContextParams);
        const newContext = new LlamaContext(mockLlamaContextParams);
        (newContext.bench as jest.Mock).mockResolvedValue({
          speedPp: 100,
          speedTg: 10,
        });
        modelStore.context = oldContext;
        const stale = jest
          .spyOn(modelStore, 'isExperimentalVulkanContextStale', 'get')
          .mockReturnValue(true);
        let finish!: () => void;
        (modelStore.selectModel as jest.Mock).mockImplementationOnce(
          () =>
            new Promise<void>((resolve, reject) => {
              finish = () => {
                if (outcome === 'failed') {
                  modelStore.context = undefined;
                  reject(new Error('Model initialization failed'));
                  return;
                }
                modelStore.context =
                  outcome === 'no-context' ? undefined : newContext;
                if (outcome === 'model-changed') {
                  modelStore.activeModelId = undefined;
                }
                stale.mockReturnValue(outcome === 'superseded');
                resolve();
              };
            }),
        );
        const settings = modelStore.activeContextSettings;
        try {
          const {getByTestId} = render(<BenchmarkScreen />);
          fireEvent.press(getByTestId('start-test-button'));
          fireEvent.press(getByTestId('start-test-button'));
          expect(modelStore.selectModel).toHaveBeenCalledTimes(1);
          expect(modelStore.isGenerationBusy).toBe(false);
          expect(oldContext.bench).not.toHaveBeenCalled();
          await act(async () => finish());
          expect(oldContext.bench).not.toHaveBeenCalled();
          if (outcome === 'ready') {
            await waitFor(() =>
              expect(newContext.bench).toHaveBeenCalledTimes(1),
            );
            expect(benchmarkStore.addResult).toHaveBeenCalledTimes(1);
          } else {
            expect(newContext.bench).not.toHaveBeenCalled();
            expect(benchmarkStore.addResult).not.toHaveBeenCalled();
            if (outcome !== 'no-context' && outcome !== 'model-changed') {
              expect(getByTestId('benchmark-run-error')).toBeTruthy();
            }
          }
          expect(modelStore.isGenerationBusy).toBe(false);
          if (
            outcome !== 'no-context' &&
            outcome !== 'model-changed' &&
            outcome !== 'failed'
          ) {
            expect(
              getByTestId('start-test-button').props.accessibilityState
                .disabled,
            ).toBe(false);
          }
          if (outcome !== 'ready') {
            await act(async () => {
              modelStore.activeModelId = model.id;
              modelStore.context = newContext;
              stale.mockReturnValue(false);
            });
            fireEvent.press(getByTestId('start-test-button'));
            await waitFor(() =>
              expect(newContext.bench).toHaveBeenCalledTimes(1),
            );
            expect(benchmarkStore.addResult).toHaveBeenCalledTimes(1);
          }
        } finally {
          stale.mockRestore();
          modelStore.activeContextSettings = settings;
        }
      },
    );

    it('handles submission of benchmark results', async () => {
      const {getByTestId} = render(<BenchmarkScreen />);

      const submitButton = getByTestId('submit-benchmark-button');
      fireEvent.press(submitButton);

      await waitFor(() => {
        expect(getByTestId('share-benchmark-dialog')).toBeDefined();
      });

      const confirmButton = getByTestId(
        'share-benchmark-dialog-confirm-button',
      );
      fireEvent.press(confirmButton);

      await waitFor(() => {
        expect(submitBenchmark).toHaveBeenCalled();
      });
    });

    it('should show benchmark loading indicator during execution', async () => {
      modelStore.activeModelId = modelStore.models[0].id;
      const context = new LlamaContext(mockLlamaContextParams);
      let finish!: () => void;
      (context.bench as jest.Mock).mockReturnValue(
        new Promise(resolve => {
          finish = () => resolve({speedPp: 100, speedTg: 10});
        }),
      );
      modelStore.context = context;

      const {getByText, getByTestId, queryByTestId} = render(
        <BenchmarkScreen />,
      );

      // Start benchmark
      fireEvent.press(getByTestId('start-test-button'));

      expect(getByTestId('loading-indicator-benchmark')).toBeDefined();
      expect(getByText('Please keep this screen open.')).toBeDefined();
      await act(async () => finish());
      expect(queryByTestId('loading-indicator-benchmark')).toBeNull();
    });

    it('should disable start button during benchmark execution', async () => {
      modelStore.activeModelId = modelStore.models[0].id;
      const context = new LlamaContext(mockLlamaContextParams);
      let finish!: () => void;
      (context.bench as jest.Mock).mockReturnValue(
        new Promise(resolve => {
          finish = () => resolve({speedPp: 100, speedTg: 10});
        }),
      );
      modelStore.context = context;
      const {getByTestId} = render(<BenchmarkScreen />);
      const startButton = getByTestId('start-test-button');

      // Start benchmark
      fireEvent.press(startButton);

      expect(startButton.props.accessibilityState.disabled).toBe(true);
      await act(async () => finish());
      expect(startButton.props.accessibilityState.disabled).toBe(false);
    });

    it('records the result when bench resolves', async () => {
      modelStore.activeModelId = modelStore.models[0].id;
      const context = new LlamaContext(mockLlamaContextParams);
      (context.bench as jest.Mock).mockResolvedValue({
        speedPp: 100,
        speedTg: 10,
      });
      modelStore.context = context;
      const {getByTestId} = render(<BenchmarkScreen />);

      fireEvent.press(getByTestId('start-test-button'));

      await waitFor(() => {
        expect(benchmarkStore.addResult).toHaveBeenCalledWith(
          expect.objectContaining({ppAvg: 100, tgAvg: 10}),
        );
      });
    });

    it('saves the model and settings from the start of the run', async () => {
      const model = modelStore.models[0];
      modelStore.activeModelId = model.id;
      const context = new LlamaContext(mockLlamaContextParams);
      const originalSettings = modelStore.activeContextSettings;
      const settings = {...modelStore.contextInitParams, n_ctx: 4096};
      modelStore.activeContextSettings = settings;
      let finish!: (value: {speedPp: number; speedTg: number}) => void;
      (context.bench as jest.Mock).mockReturnValue(
        new Promise(resolve => {
          finish = resolve;
        }),
      );
      modelStore.context = context;
      const {getByTestId} = render(<BenchmarkScreen />);

      try {
        fireEvent.press(getByTestId('start-test-button'));
        expect(modelStore.tryAcquireGeneration()).toBeNull();

        await act(async () => {
          modelStore.activeContextSettings!.n_ctx = 8192;
          modelStore.activeModelId = undefined;
          modelStore.context = undefined;
          finish({speedPp: 100, speedTg: 10});
        });

        expect(benchmarkStore.addResult).toHaveBeenCalledWith(
          expect.objectContaining({
            modelId: model.id,
            modelName: model.name,
            initSettings: expect.objectContaining({n_ctx: 4096}),
          }),
        );
        expect(modelStore.isGenerationBusy).toBe(false);
      } finally {
        modelStore.activeContextSettings = originalSettings;
      }
    });

    it('rejects a start while chat holds the generation lease', () => {
      modelStore.activeModelId = modelStore.models[0].id;
      const context = new LlamaContext(mockLlamaContextParams);
      modelStore.context = context;
      const chat = modelStore.tryAcquireGeneration()!;
      try {
        const {getByTestId} = render(<BenchmarkScreen />);
        fireEvent.press(getByTestId('start-test-button'));
        expect(getByTestId('benchmark-run-error')).toBeTruthy();
        expect(context.bench).not.toHaveBeenCalled();
      } finally {
        chat.end();
      }
    });

    it.each([false, true])(
      'retains the aborted lease until native bench settles (rejects=%s)',
      async rejects => {
        modelStore.activeModelId = modelStore.models[0].id;
        const context = new LlamaContext(mockLlamaContextParams);
        let settle!: () => void;
        (context.bench as jest.Mock).mockReturnValue(
          new Promise((resolve, reject) => {
            settle = () => {
              if (rejects) {
                reject(new Error('benchmark interrupted'));
              } else {
                resolve({speedPp: 100, speedTg: 10});
              }
            };
          }),
        );
        modelStore.context = context;
        const {getByTestId, queryByTestId} = render(<BenchmarkScreen />);
        fireEvent.press(getByTestId('start-test-button'));

        modelStore.abortActiveGeneration();
        expect(context.stopCompletion).toHaveBeenCalledTimes(1);
        expect(modelStore.tryAcquireGeneration()).toBeNull();
        await act(async () => settle());

        expect(modelStore.isGenerationBusy).toBe(false);
        expect(modelStore.reportExternalDecodeError).not.toHaveBeenCalled();
        expect(benchmarkStore.addResult).not.toHaveBeenCalled();
        expect(queryByTestId('benchmark-run-error')).toBeNull();
      },
    );

    it('logs [PocketPalVulkan] benchmark only when context.gpu is active', async () => {
      const infoSpy = jest.spyOn(console, 'info').mockImplementation(() => {});
      const prevSelection = modelStore.experimentalVulkanSelection;
      modelStore.activeModelId = modelStore.models[0].id;
      modelStore.experimentalVulkanSelection = {
        backend: 'vulkan',
        layers: 'all',
      };
      try {
        const cpuCtx = Object.assign(new LlamaContext(mockLlamaContextParams), {
          gpu: false,
        });
        (cpuCtx.bench as jest.Mock).mockResolvedValue({
          speedPp: 50,
          speedTg: 8,
        });
        modelStore.context = cpuCtx;
        const {getByTestId} = render(<BenchmarkScreen />);
        fireEvent.press(getByTestId('start-test-button'));
        await waitFor(() =>
          expect(benchmarkStore.addResult).toHaveBeenCalledTimes(1),
        );
        expect(infoSpy).not.toHaveBeenCalledWith(
          '[PocketPalVulkan] benchmark',
          expect.any(String),
        );

        const gpuCtx = Object.assign(new LlamaContext(mockLlamaContextParams), {
          gpu: true,
        });
        (gpuCtx.bench as jest.Mock).mockResolvedValue({
          speedPp: 120,
          speedTg: 15,
        });
        await act(async () => {
          modelStore.context = gpuCtx;
        });
        fireEvent.press(getByTestId('start-test-button'));
        await waitFor(() =>
          expect(benchmarkStore.addResult).toHaveBeenCalledTimes(2),
        );
        expect(infoSpy).toHaveBeenCalledWith(
          '[PocketPalVulkan] benchmark',
          expect.any(String),
        );
      } finally {
        modelStore.experimentalVulkanSelection = prevSelection;
        infoSpy.mockRestore();
      }
    });

    describe('when bench rejects', () => {
      let consoleError: jest.SpyInstance;

      beforeEach(() => {
        consoleError = jest
          .spyOn(console, 'error')
          .mockImplementation(() => {});
        modelStore.activeModelId = modelStore.models[0].id;
      });

      afterEach(() => {
        consoleError.mockRestore();
      });

      it('shows an error, records nothing and re-enables start when bench rejects', async () => {
        const context = new LlamaContext(mockLlamaContextParams);
        const busy = new Error('Context is busy');
        (context.bench as jest.Mock).mockRejectedValue(busy);
        modelStore.context = context;
        const {getByTestId} = render(<BenchmarkScreen />);
        const startButton = getByTestId('start-test-button');

        fireEvent.press(startButton);

        await waitFor(() => {
          expect(getByTestId('benchmark-run-error')).toHaveTextContent(
            l10n.en.benchmark.messages.testFailed,
          );
        });
        expect(startButton.props.accessibilityState.disabled).toBe(false);
        expect(modelStore.reportExternalDecodeError).toHaveBeenCalledWith(
          context,
          busy,
        );
        expect(consoleError).toHaveBeenCalledWith('Benchmark error:', busy);
        expect(benchmarkStore.addResult).not.toHaveBeenCalled();
      });

      it.each([
        {},
        {speedPp: 0, speedTg: 10},
        {speedPp: 100, speedTg: 0},
        {speedPp: Number.NaN, speedTg: 10},
        {speedPp: 100, speedTg: Number.POSITIVE_INFINITY},
      ])('rejects invalid benchmark rates without saving: %p', async result => {
        const context = new LlamaContext(mockLlamaContextParams);
        (context.bench as jest.Mock).mockResolvedValue(result);
        modelStore.context = context;
        const {getByTestId} = render(<BenchmarkScreen />);
        fireEvent.press(getByTestId('start-test-button'));
        await waitFor(() =>
          expect(getByTestId('benchmark-run-error')).toBeTruthy(),
        );
        expect(benchmarkStore.addResult).not.toHaveBeenCalled();
        expect(
          getByTestId('start-test-button').props.accessibilityState.disabled,
        ).toBe(false);
      });

      it('clears the error when the next run succeeds', async () => {
        const context = new LlamaContext(mockLlamaContextParams);
        (context.bench as jest.Mock).mockRejectedValue(
          new Error('Context is busy'),
        );
        modelStore.context = context;
        const {getByTestId, queryByTestId} = render(<BenchmarkScreen />);

        fireEvent.press(getByTestId('start-test-button'));
        await waitFor(() => {
          expect(getByTestId('benchmark-run-error')).toBeTruthy();
        });

        (context.bench as jest.Mock).mockResolvedValue({
          speedPp: 100,
          speedTg: 10,
        });
        fireEvent.press(getByTestId('start-test-button'));

        await waitFor(() => {
          expect(benchmarkStore.addResult).toHaveBeenCalled();
        });
        expect(queryByTestId('benchmark-run-error')).toBeNull();
      });

      it('hides the error as soon as the next run starts', async () => {
        const context = new LlamaContext(mockLlamaContextParams);
        (context.bench as jest.Mock).mockRejectedValue(
          new Error('Context is busy'),
        );
        modelStore.context = context;
        const {getByTestId, queryByTestId} = render(<BenchmarkScreen />);

        fireEvent.press(getByTestId('start-test-button'));
        await waitFor(() => {
          expect(getByTestId('benchmark-run-error')).toBeTruthy();
        });

        let rejectNext: (reason: unknown) => void = () => {};
        (context.bench as jest.Mock).mockReturnValue(
          new Promise((_resolve, reject) => {
            rejectNext = reject;
          }),
        );
        fireEvent.press(getByTestId('start-test-button'));

        await waitFor(() => {
          expect(
            getByTestId('start-test-button').props.accessibilityState.disabled,
          ).toBe(true);
        });
        expect(queryByTestId('benchmark-run-error')).toBeNull();

        await act(async () => {
          rejectNext(new Error('Context is busy'));
        });
        await waitFor(() => {
          expect(getByTestId('benchmark-run-error')).toBeTruthy();
        });
      });

      it('shows the error when bench rejects with a non-Error value', async () => {
        const context = new LlamaContext(mockLlamaContextParams);
        (context.bench as jest.Mock).mockRejectedValue('busy');
        modelStore.context = context;
        const {getByTestId} = render(<BenchmarkScreen />);

        fireEvent.press(getByTestId('start-test-button'));

        await waitFor(() => {
          expect(getByTestId('benchmark-run-error')).toHaveTextContent(
            l10n.en.benchmark.messages.testFailed,
          );
        });
        expect(benchmarkStore.addResult).not.toHaveBeenCalled();
        expect(consoleError).not.toHaveBeenCalled();
      });
    });
  });

  describe('Memory Usage Tracking', () => {
    beforeAll(() => {});

    it('should display memory usage in results', async () => {
      const result = {
        ...mockResult,
        peakMemoryUsage: {
          total: 8 * 1000 * 1000 * 1000,
          used: 4 * 1000 * 1000 * 1000,
          percentage: 50,
        },
      };
      benchmarkStore.results = [result];

      const {getByText} = render(<BenchmarkScreen />);

      // Verify memory usage display
      expect(getByText('Peak Memory')).toBeDefined();
      expect(getByText('50.0%')).toBeDefined();
      expect(getByText('4 GB / 8 GB')).toBeDefined();
    });
  });

  describe('Advanced Settings', () => {
    it('allows a long prompt above ubatch when it fits the context', async () => {
      const previous = modelStore.activeContextSettings;
      modelStore.activeModelId = modelStore.models[0].id;
      modelStore.context = new LlamaContext(mockLlamaContextParams);
      modelStore.activeContextSettings = {
        ...modelStore.contextInitParams,
        n_ctx: 4096,
        n_ubatch: 128,
      };
      try {
        const {getByTestId, getByText} = render(<BenchmarkScreen />);
        fireEvent.press(getByTestId('advanced-settings-button'));
        await waitFor(() => expect(getByTestId('pp-slider')).toBeTruthy());
        expect(getByTestId('pp-slider').props.value).toBe(3); // 512
        fireEvent(getByTestId('pp-slider'), 'valueChange', 4); // 1024
        expect(getByText('1024')).toBeTruthy();
      } finally {
        modelStore.activeContextSettings = previous;
      }
    });

    it('clamps an oversized preset to fit a small context', async () => {
      const previous = modelStore.activeContextSettings;
      modelStore.activeModelId = modelStore.models[0].id;
      modelStore.context = new LlamaContext(mockLlamaContextParams);
      modelStore.activeContextSettings = {
        ...modelStore.contextInitParams,
        n_ctx: 256,
        n_ubatch: 128,
      };
      try {
        const {getByTestId, getByText} = render(<BenchmarkScreen />);
        fireEvent.press(getByTestId('advanced-settings-button'));
        fireEvent.press(getByText('Default'));
        await waitFor(() =>
          expect(getByTestId('pp-slider').props.value).toBe(1),
        );
        expect(getByTestId('pp-slider').props.maximumValue).toBe(1);
      } finally {
        modelStore.activeContextSettings = previous;
      }
    });

    it('should apply preset configurations correctly', async () => {
      modelStore.activeModelId = modelStore.models[0].id;
      modelStore.context = new LlamaContext(mockLlamaContextParams);

      const {getByText, getByTestId} = render(<BenchmarkScreen />);

      // Open advanced settings
      fireEvent.press(getByTestId('advanced-settings-button'));
      await waitFor(() =>
        expect(getByTestId('advanced-settings-dialog')).toBeDefined(),
      );

      // Select Fast preset
      fireEvent.press(getByText('Fast'));

      // Verify preset values
      await waitFor(() => {
        const ppSlider = getByTestId('pp-slider');
        const tgSlider = getByTestId('tg-slider');
        expect(ppSlider.props.value).toBe(1);
        expect([0, undefined]).toContain(tgSlider.props.value); // slider could be undefined if it is zero or minimum value?
      });
    });
  });

  describe('Device Info Integration', () => {
    it('renders device info card', () => {
      const {getByText} = render(<BenchmarkScreen />);
      expect(getByText('Device Information')).toBeDefined();
    });

    it('should include device info in benchmark submission', async () => {
      const {getByTestId} = render(<BenchmarkScreen />);

      // Wait for device info to be collected
      await waitFor(() => {
        expect(getByTestId('device-info-card')).toBeDefined();
      });

      // Trigger benchmark submission
      const submitButton = getByTestId('submit-benchmark-button');
      fireEvent.press(submitButton);

      const confirmButton = getByTestId(
        'share-benchmark-dialog-confirm-button',
      );
      fireEvent.press(confirmButton);

      // Verify device info is included in submission
      await waitFor(() => {
        expect(submitBenchmark).toHaveBeenCalledWith(
          expect.objectContaining({
            model: expect.any(String),
            systemName: expect.any(String),
            systemVersion: expect.any(String),
          }),
          expect.any(Object),
        );
      });
    });
  });

  describe('Share Dialog Preferences', () => {
    it('should respect "dont show again" preference when is false', async () => {
      benchmarkStore.results = [
        cloneDeep(mockResult),
        cloneDeep(mockSubmittedResult),
        cloneDeep(mockResult),
      ];
      // Force to show confirm dialog
      uiStore.benchmarkShareDialog.shouldShow = true;

      const {getByTestId, queryByTestId, getAllByTestId} = render(
        <BenchmarkScreen />,
      );

      // Trigger share
      const submitButton = getAllByTestId('submit-benchmark-button')[0];
      fireEvent.press(submitButton);

      // Wait for the dialog to appear
      await waitFor(() => {
        expect(getByTestId('share-benchmark-dialog')).toBeDefined();
      });

      // Set "don't show again"
      const checkbox = getByTestId('dont-show-again-checkbox');
      fireEvent.press(checkbox);

      // Confirm share
      const confirmButton = getByTestId(
        'share-benchmark-dialog-confirm-button',
      );
      fireEvent.press(confirmButton);

      // wait for the submission to be called
      await waitFor(() => {
        expect(submitBenchmark).toHaveBeenCalled();
      });

      await waitForElementToBeRemoved(
        () => getByTestId('share-benchmark-dialog'),
        {
          timeout: 5000,
        },
      );

      // wait for the dialog to be closed
      await waitFor(
        () => {
          expect(queryByTestId('share-benchmark-dialog')).toBeNull();
        },
        {timeout: 5000},
      );

      // Verify preference was saved
      expect(uiStore.setBenchmarkShareDialogPreference).toHaveBeenCalledWith(
        false,
      );

      // Since the store is mock we need to manually set the state
      uiStore.benchmarkShareDialog.shouldShow = false;

      // Share another result
      const submitButton2 = getByTestId('submit-benchmark-button');
      fireEvent.press(submitButton2);

      expect(queryByTestId('share-benchmark-dialog')).toBeNull();
    });

    it('should respect "dont show again" preference when is true', async () => {
      benchmarkStore.results = [
        cloneDeep(mockResult),
        cloneDeep(mockSubmittedResult),
        cloneDeep(mockResult),
      ];
      uiStore.benchmarkShareDialog.shouldShow = true;
      const {getByTestId, queryByTestId, getAllByTestId} = render(
        <BenchmarkScreen />,
      );

      // Trigger share
      const submitButton = getAllByTestId('submit-benchmark-button')[0];
      fireEvent.press(submitButton);

      // Wait for the dialog to appear
      await waitFor(() => {
        expect(getByTestId('share-benchmark-dialog')).toBeDefined();
      });

      // Confirm share
      const confirmButton = getByTestId(
        'share-benchmark-dialog-confirm-button',
      );
      fireEvent.press(confirmButton);

      // wait for the submission to be called
      await waitFor(() => {
        expect(submitBenchmark).toHaveBeenCalled();
      });

      await act(async () => {
        benchmarkStore.results = [mockResult, mockSubmittedResult];
      });

      // wait for the dialog to be closed
      await waitForElementToBeRemoved(
        () => queryByTestId('share-benchmark-dialog'),
        {timeout: 4000},
      );

      // Since the store is mock we need to manually set the state
      uiStore.benchmarkShareDialog.shouldShow = true;

      // Share another result
      const submitButton2 = getByTestId('submit-benchmark-button');
      fireEvent.press(submitButton2);

      await waitFor(() => {
        expect(getByTestId('share-benchmark-dialog')).toBeDefined();
      });
    });

    it('should show raw data in share dialog', async () => {
      const {getByTestId, getByText} = render(<BenchmarkScreen />);

      // Trigger share
      const submitButton = getByTestId('submit-benchmark-button');
      fireEvent.press(submitButton);

      // Show raw data
      const viewRawDataButton = getByTestId(
        'share-benchmark-dialog-view-raw-data-button',
      );
      fireEvent.press(viewRawDataButton);

      // Verify raw data is shown
      await waitFor(() => {
        expect(
          getByTestId('share-benchmark-dialog-raw-data-container'),
        ).toBeDefined();
      });
      expect(getByText(/"deviceInfo":/)).toBeDefined();
      expect(getByText(/"benchmark":/)).toBeDefined();
    });
  });

  describe('Result Management', () => {
    it('renders benchmark results when available', async () => {
      benchmarkStore.results = [mockResult];
      const {getByText} = render(<BenchmarkScreen />);

      await waitFor(() => {
        expect(getByText('Test Results')).toBeDefined();
        expect(getByText(mockResult.modelName)).toBeDefined();
      });
    });

    it('should delete individual result', async () => {
      // Add results to store
      benchmarkStore.results = [mockResult, mockSubmittedResult];

      const {getAllByTestId, getAllByText} = render(<BenchmarkScreen />);

      // Delete first result
      const deleteButtons = getAllByTestId('delete-result-button');
      fireEvent.press(deleteButtons[0]);

      // Confirm deletion (dialog button is the last "Delete" text on screen)
      const allDeleteTexts = getAllByText('Delete');
      fireEvent.press(allDeleteTexts[allDeleteTexts.length - 1]);

      // Verify deletion
      expect(benchmarkStore.removeResult).toHaveBeenCalledWith(
        mockResult.timestamp,
      );
    });

    it('should cancel result deletion', async () => {
      // Add results to store
      benchmarkStore.results = [mockResult];

      const {getAllByTestId, getByText} = render(<BenchmarkScreen />);

      // Attempt to delete result
      const deleteButtons = getAllByTestId('delete-result-button');
      fireEvent.press(deleteButtons[0]);

      // Cancel deletion
      fireEvent.press(getByText('Cancel'));

      // Verify result was not deleted
      expect(benchmarkStore.removeResult).not.toHaveBeenCalled();
    });

    it('allows clearing all results after confirmation', async () => {
      benchmarkStore.results = [mockResult];
      const {getByTestId} = render(<BenchmarkScreen />);

      // Click clear all button
      const clearButton = getByTestId('clear-all-button');
      fireEvent.press(clearButton);

      // Confirm in the dialog
      const confirmButton = getByTestId('clear-all-dialog-confirm-button');
      fireEvent.press(confirmButton);

      expect(benchmarkStore.results.length).toBe(0);
    });

    it('should clear all results', async () => {
      // Add results to store
      benchmarkStore.results = [mockResult, mockSubmittedResult];

      const {getByTestId} = render(<BenchmarkScreen />);

      // Clear all results
      const clearAllButton = getByTestId('clear-all-button');
      fireEvent.press(clearAllButton);

      // Confirm clear all
      const confirmButton = getByTestId('clear-all-dialog-confirm-button');
      fireEvent.press(confirmButton);

      // Verify all results were cleared
      expect(benchmarkStore.clearResults).toHaveBeenCalled();
    });

    it('keeps results if clear all is cancelled', async () => {
      benchmarkStore.results = [mockResult];
      const {getByTestId} = render(<BenchmarkScreen />);

      // Click clear all button
      const clearButton = getByTestId('clear-all-button');
      fireEvent.press(clearButton);

      // Cancel in the dialog
      const cancelButton = getByTestId('clear-all-dialog-cancel-button');
      fireEvent.press(cancelButton);

      expect(benchmarkStore.results.length).toBe(1);
    });
  });
});
