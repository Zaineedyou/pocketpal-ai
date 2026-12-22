import React from 'react';
import {fireEvent, render, waitFor, act} from '../../../../../jest/test-utils';
import {modelStore} from '../../../../store';
import {TestCompletionScreen} from './TestCompletionScreen';

describe('DevTools completion ownership', () => {
  it.each(['success', 'fatal', 'abort', 'abort-completion'])(
    'owns formatting and completion until %s settles',
    async outcome => {
      let finishFormat!: (value: string) => void;
      const formatting = new Promise<string>(resolve => {
        finishFormat = resolve;
      });
      let finishCompletion!: (value: {text: string}) => void;
      const completing = new Promise<{text: string}>(resolve => {
        finishCompletion = resolve;
      });
      const controller = new AbortController();
      const engine = {
        completion: jest.fn().mockImplementation(async () => {
          if (outcome === 'fatal')
            throw new Error('RNLLAMA_FATAL_DECODE status=-3');
          if (outcome === 'abort-completion') return completing;
          return {text: 'Synthetic answer'};
        }),
        stopCompletion: jest.fn().mockResolvedValue(undefined),
      };
      const lease = {
        engine,
        signal: controller.signal,
        end: jest.fn(),
        abort: jest.fn(),
      };
      const context = {
        getFormattedChat: jest.fn().mockReturnValue(formatting),
        completion: jest.fn(),
      };
      const original = {
        engine: modelStore.engine,
        context: modelStore.context,
        acquire: modelStore.acquireGeneration,
      };
      const acquire = jest.fn().mockResolvedValue(lease);
      Object.assign(modelStore, {engine, context, acquireGeneration: acquire});
      try {
        const {getByText} = render(<TestCompletionScreen />, {
          withSafeArea: true,
        });
        fireEvent.press(getByText('Text completion'));
        fireEvent.press(getByText('Formatted'));
        fireEvent.press(getByText('Run: Text completion'));
        await waitFor(() =>
          expect(context.getFormattedChat).toHaveBeenCalledTimes(1),
        );
        expect(acquire).toHaveBeenCalledTimes(1);
        expect(acquire.mock.invocationCallOrder[0]).toBeLessThan(
          context.getFormattedChat.mock.invocationCallOrder[0],
        );
        expect(lease.end).not.toHaveBeenCalled();
        if (outcome === 'abort') {
          act(() => controller.abort());
          expect(engine.stopCompletion).toHaveBeenCalledTimes(1);
        }
        await act(async () => {
          finishFormat('Synthetic formatted prompt');
          await formatting;
        });
        if (outcome === 'abort-completion') {
          await waitFor(() =>
            expect(engine.completion).toHaveBeenCalledTimes(1),
          );
          expect(lease.end).not.toHaveBeenCalled();
          act(() => controller.abort());
          expect(engine.stopCompletion).toHaveBeenCalledTimes(1);
          expect(lease.end).not.toHaveBeenCalled();
          await act(async () => {
            finishCompletion({text: 'Partial synthetic answer'});
            await completing;
          });
        }
        await waitFor(() => expect(lease.end).toHaveBeenCalledTimes(1));
        expect(context.completion).not.toHaveBeenCalled();
        if (outcome === 'abort') {
          expect(engine.completion).not.toHaveBeenCalled();
        } else {
          expect(engine.completion).toHaveBeenCalledWith(
            expect.objectContaining({prompt: 'Synthetic formatted prompt'}),
            expect.any(Function),
          );
        }
      } finally {
        await act(async () => {
          finishFormat('Synthetic formatted prompt');
          finishCompletion({text: 'Synthetic cleanup'});
          await formatting;
        });
        Object.assign(modelStore, {
          engine: original.engine,
          context: original.context,
          acquireGeneration: original.acquire,
        });
      }
    },
  );

  it('holds a generation lease until completion and stops on abort', async () => {
    let finish!: (value: {text: string}) => void;
    const pending = new Promise<{text: string}>(resolve => {
      finish = resolve;
    });
    const controller = new AbortController();
    const engine = {
      completion: jest.fn().mockReturnValue(pending),
      stopCompletion: jest.fn().mockResolvedValue(undefined),
    };
    const lease = {
      engine,
      signal: controller.signal,
      end: jest.fn(),
      abort: jest.fn(),
    };
    const previousEngine = modelStore.engine;
    const previousAcquire = modelStore.acquireGeneration;
    (modelStore as any).engine = engine;
    (modelStore as any).acquireGeneration = jest.fn().mockResolvedValue(lease);
    try {
      const {getByText} = render(<TestCompletionScreen />, {
        withSafeArea: true,
      });
      fireEvent.press(getByText('Run: Chat completion'));
      await waitFor(() => expect(engine.completion).toHaveBeenCalledTimes(1));
      expect(lease.end).not.toHaveBeenCalled();
      act(() => controller.abort());
      expect(engine.stopCompletion).toHaveBeenCalledTimes(1);
      await act(async () => {
        finish({text: 'done'});
        await pending;
      });
      await waitFor(() => expect(lease.end).toHaveBeenCalledTimes(1));
    } finally {
      (modelStore as any).engine = previousEngine;
      (modelStore as any).acquireGeneration = previousAcquire;
    }
  });
});
