import { act, cleanup, renderHook } from '@testing-library/react';
import { openCentralListener } from '@pollen-robotics/reachy-mini-sdk';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { fetchRobotsFromCentral, type FetchRobotsResult } from '../lib/centralRest';
import { useRobots } from './useRobots';

vi.mock('@pollen-robotics/reachy-mini-sdk', async (importOriginal) => ({
  ...await importOriginal<typeof import('@pollen-robotics/reachy-mini-sdk')>(),
  openCentralListener: vi.fn(),
}));
vi.mock('../lib/centralRest', () => ({ fetchRobotsFromCentral: vi.fn() }));

const fetchRobots = vi.mocked(fetchRobotsFromCentral);
const openListener = vi.mocked(openCentralListener);
const robot = { id: 'robot', busy: false };

function deferSnapshot() {
  let resolveSnapshot!: (result: FetchRobotsResult) => void;
  fetchRobots.mockReturnValueOnce(new Promise((resolve) => { resolveSnapshot = resolve; }));
  return async (robots: FetchRobotsResult['robots']) => {
    await act(async () => resolveSnapshot({ ok: true, robots }));
  };
}

function mountPicker() {
  const { result } = renderHook(() => useRobots({ hfToken: 'token', enabled: true }));
  const stream = openListener.mock.calls[0]![0];
  return { result, stream };
}

beforeEach(() => {
  vi.useFakeTimers();
  openListener.mockReturnValue({ close: vi.fn() });
});

afterEach(() => {
  cleanup();
  vi.resetAllMocks();
  vi.useRealTimers();
});

describe('useRobots snapshots and realtime updates', () => {
  it('keeps the realtime list when an earlier REST snapshot arrives empty', async () => {
    const finishSnapshot = deferSnapshot();
    const { result, stream } = mountPicker();

    act(() => stream.onList?.([robot]));
    expect(result.current.robots.map(({ id }) => id)).toEqual([robot.id]);
    expect(result.current.isLoading).toBe(false);
    await finishSnapshot([]);

    expect(result.current.robots.map(({ id }) => id)).toEqual([robot.id]);
    expect(result.current.isLoading).toBe(false);
  });

  it('preserves newer busy and offline changes across a delayed poll', async () => {
    const otherRobot = { id: 'other', busy: false };
    const finishInitial = deferSnapshot();
    const { result, stream } = mountPicker();
    await finishInitial([robot, otherRobot]);

    const finishPoll = deferSnapshot();
    act(() => vi.advanceTimersByTime(60_000));
    act(() => {
      stream.onSessionStateChanged?.({ peerId: robot.id, busy: true, activeApp: 'Emotions' });
      stream.onPeerStatusChanged?.({ peerId: otherRobot.id, roles: [] });
    });
    expect(result.current.robots).toEqual([{ ...robot, busy: true, activeApp: 'Emotions' }]);

    await finishPoll([robot, otherRobot]);

    expect(result.current.robots).toEqual([{ ...robot, busy: true, activeApp: 'Emotions' }]);

    const finishNextPoll = deferSnapshot();
    act(() => vi.advanceTimersByTime(60_000));
    await finishNextPoll([robot]);
    expect(result.current.robots).toEqual([robot]);
  });

  it('keeps loading until the replacement fetch settles', async () => {
    const finishInitial = deferSnapshot();
    const { result, stream } = mountPicker();
    const finishReplacement = deferSnapshot();

    act(() => stream.onPeerStatusChanged?.({ peerId: robot.id, roles: ['producer'] }));
    await finishInitial([]);

    expect(result.current.isLoading).toBe(true);
    expect(result.current.isRefreshing).toBe(true);
    await finishReplacement([robot]);
    expect(result.current.isLoading).toBe(false);
    expect(result.current.robots).toEqual([robot]);
  });
});
