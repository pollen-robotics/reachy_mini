import { afterEach, expect, it, vi } from 'vitest';
import { ReachyMini } from './reachy-mini.js';

afterEach(() => vi.useRealTimers());

it.each([true, false])('retries URL auto-start after disconnect (old timer flushed: %s)', async (flushOldTimer) => {
    vi.useFakeTimers();
    const sdk = new ReachyMini({ autoStartFromUrl: true });
    const internal = sdk as unknown as {
        _preselectedRobotId: string;
        _state: string;
        _handleSignalingMessage: (message: unknown) => Promise<void>;
    };
    internal._preselectedRobotId = 'robot';
    internal._state = 'connected';
    const start = vi.spyOn(sdk, 'startSession').mockResolvedValue();
    sdk.addEventListener('robotsChanged', () => queueMicrotask(() => sdk.disconnect()), { once: true });
    await internal._handleSignalingMessage({ type: 'list', producers: [{ id: 'robot' }] });
    vi.runAllTicks();
    if (flushOldTimer) await vi.runAllTimersAsync();
    expect(start).not.toHaveBeenCalled();
    internal._state = 'connected';
    await internal._handleSignalingMessage({ type: 'list', producers: [{ id: 'robot' }] });
    await vi.runAllTimersAsync();
    expect(start).toHaveBeenCalledOnce();
    expect(start).toHaveBeenCalledWith('robot');
});
