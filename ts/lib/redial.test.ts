/**
 * Auto-reconnect (session re-dial) tests.
 *
 * The properties that must hold:
 *   - a dead transport on an ESTABLISHED session triggers a re-dial,
 *     never during the initial startSession handshake;
 *   - a successful attempt emits `sessionReconnecting` then
 *     `sessionReconnected` and clears the redial state;
 *   - exhausted attempts emit a terminal `sessionStopped` with reason
 *     `reconnect_failed` (plus an `error`);
 *   - stopSession()/disconnect()/an external startSession() cancel a
 *     pending re-dial silently;
 *   - `autoReconnect: false` restores the legacy fatal-`error` path.
 *
 * The loop is exercised through the supervisor's surface
 * (`maybeBeginRedial`) with the public `startSession`/`connect` stubbed
 * out on the instance (the supervisor's deps are closures over the
 * instance, so stubs are picked up transparently): the dial itself
 * (real WebRTC/central handshake) is only exercised manually on
 * hardware - what matters here is the state machine around it.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { ReachyMini } from './reachy-mini.js';
import type { SessionSupervisor } from './session-supervisor.js';

/** Private surface the tests poke at, spelled out for the casts. */
interface RedialInternals {
    _state: 'disconnected' | 'connected' | 'streaming';
    _selectedRobotId: string | null;
    _robots: Array<{ id: string; meta?: Record<string, string> }>;
    _sessionId: string | null;
    _sessionResolve: (() => void) | null;
    _sessionReject: ((err: Error) => void) | null;
    _pc: { close: () => void } | null;
    _dc: { readyState: string; send: (msg: string) => void; close: () => void } | null;
    _dcOpen: boolean;
    _iceConnected: boolean;
    _checkSessionReady(): void;
    _handleRobotMessage(msg: Record<string, unknown>): void;
    _token: string | null;
    _supervisor: SessionSupervisor;
    _teardownForRedial(): void;
    _sendToServer(msg: Record<string, unknown>): Promise<unknown>;
    _startSessionInternal(robotId: string): Promise<void>;
    connect(token?: string): Promise<void>;
}

function makeStreamingInstance(
    options: { autoReconnect?: boolean } = {},
): { r: ReachyMini; internals: RedialInternals; dials: ReturnType<typeof vi.fn> } {
    const r = new ReachyMini(options);
    const internals = r as unknown as RedialInternals;
    // Established-session fixture: startSession promise settled, pc live.
    internals._state = 'streaming';
    internals._selectedRobotId = 'robot-1';
    internals._sessionId = 'session-1';
    internals._sessionResolve = null;
    internals._sessionReject = null;
    internals._pc = { close: vi.fn() };
    internals._token = 'hf_test';
    // No network in tests: endSession and friends resolve null.
    internals._sendToServer = vi.fn().mockResolvedValue(null);
    // The redial loop dials through the private path (the public
    // startSession cancels a pending redial, see below).
    const dials = vi.fn().mockResolvedValue(undefined);
    internals._startSessionInternal =
        dials as unknown as RedialInternals['_startSessionInternal'];
    return { r, internals, dials };
}

function events(r: ReachyMini, name: string): Array<Record<string, unknown>> {
    const seen: Array<Record<string, unknown>> = [];
    r.addEventListener(name, (e) => {
        seen.push((e as CustomEvent<Record<string, unknown>>).detail ?? {});
    });
    return seen;
}

beforeEach(() => {
    vi.useFakeTimers();
});

afterEach(() => {
    vi.useRealTimers();
});

describe('log subscriptions across peers', () => {
    it('subscribes once when the channel opens before the initial handshake completes', () => {
        const { r, internals } = makeStreamingInstance();
        const send = vi.fn();
        internals._state = 'connected';
        internals._dc = { readyState: 'open', send, close: vi.fn() };
        internals._dcOpen = true;
        internals._sessionResolve = vi.fn();
        r.subscribeLogs({ onLine: vi.fn() });
        expect(send).not.toHaveBeenCalled();
        internals._iceConnected = true;
        internals._checkSessionReady();
        expect(send.mock.calls.filter(([msg]) => JSON.parse(msg).type === 'subscribe_logs')).toHaveLength(1);
        internals._teardownForRedial();
    });

    it('restores one wire subscription for the surviving listeners and none after detach', () => {
        const { r, internals } = makeStreamingInstance();
        internals._dc = { readyState: 'open', send: vi.fn(), close: vi.fn() };
        const line = vi.fn();
        const detach = r.subscribeLogs({ onLine: line });
        const other = r.subscribeLogs({ onLine: vi.fn() });
        internals._teardownForRedial();

        function readyPeer() {
            const sent: string[] = [];
            internals._dc = { readyState: 'open', send: msg => sent.push(JSON.parse(msg).type), close: vi.fn() };
            internals._iceConnected = internals._dcOpen = true;
            internals._sessionResolve = vi.fn();
            internals._checkSessionReady();
            return sent;
        }

        const sent = readyPeer();
        expect(sent.filter(type => type === 'subscribe_logs')).toEqual(['subscribe_logs']);
        internals._handleRobotMessage({ type: 'log_line', timestamp: 'now', line: 'after redial' });
        expect(line).toHaveBeenCalledExactlyOnceWith({ timestamp: 'now', line: 'after redial' });
        other();
        expect(sent).not.toContain('unsubscribe_logs');
        detach();
        expect(sent).toContain('unsubscribe_logs');
        internals._teardownForRedial();
        expect(readyPeer()).not.toContain('subscribe_logs');
        internals._teardownForRedial();
    });
});

describe('auto-reconnect trigger gating', () => {
    it('does not trigger when autoReconnect is disabled', () => {
        const { internals } = makeStreamingInstance({ autoReconnect: false });
        expect(internals._supervisor.maybeBeginRedial('test')).toBe(false);
        expect(internals._supervisor.redialing).toBe(false);
    });

    it('does not trigger mid-setup (startSession promise still pending)', () => {
        const { internals } = makeStreamingInstance();
        internals._sessionReject = () => { /* pending dial */ };
        expect(internals._supervisor.maybeBeginRedial('test')).toBe(false);
    });

    it('does not trigger without a selected robot or pc', () => {
        const { internals } = makeStreamingInstance();
        internals._selectedRobotId = null;
        expect(internals._supervisor.maybeBeginRedial('test')).toBe(false);
        internals._selectedRobotId = 'robot-1';
        internals._pc = null;
        expect(internals._supervisor.maybeBeginRedial('test')).toBe(false);
    });

    it('reports already-in-progress as handled', () => {
        const { internals } = makeStreamingInstance();
        expect(internals._supervisor.maybeBeginRedial('first')).toBe(true);
        expect(internals._supervisor.maybeBeginRedial('second')).toBe(true);
        internals._supervisor.cancelRedial();
    });
});

describe('auto-reconnect success path', () => {
    it('re-dials the same robot and emits reconnecting → reconnected', async () => {
        const { r, internals, dials } = makeStreamingInstance();
        const reconnecting = events(r, 'sessionReconnecting');
        const reconnected = events(r, 'sessionReconnected');
        const stopped = events(r, 'sessionStopped');

        expect(internals._supervisor.maybeBeginRedial('ICE connection failed')).toBe(true);
        await vi.runAllTimersAsync();

        expect(dials).toHaveBeenCalledTimes(1);
        expect(dials).toHaveBeenCalledWith('robot-1');
        expect(reconnecting).toEqual([
            { attempt: 1, maxAttempts: 5, cause: 'ICE connection failed' },
        ]);
        expect(reconnected).toEqual([{ attempt: 1 }]);
        expect(stopped).toEqual([]);
        expect(internals._supervisor.redialing).toBe(false);
    });

    it('tears the dead transport down before dialing (pc closed, endSession sent)', async () => {
        const { internals } = makeStreamingInstance();
        const pc = internals._pc!;
        internals._supervisor.maybeBeginRedial('test');
        await vi.runAllTimersAsync();

        expect(pc.close).toHaveBeenCalled();
        // Tagged as a deliberate end, so the robot frees the old session
        // (a reason-less endSession is advisory while its link is live).
        expect(internals._sendToServer).toHaveBeenCalledWith({
            type: 'endSession',
            sessionId: 'session-1',
            reason: 'client_redial',
        });
    });

    it('recovers on a later attempt after transient failures', async () => {
        const { r, internals, dials } = makeStreamingInstance();
        dials
            .mockRejectedValueOnce(new Error('robot_busy_local'))
            .mockRejectedValueOnce(new Error('robot_busy_local'))
            .mockResolvedValueOnce(undefined);
        const reconnecting = events(r, 'sessionReconnecting');
        const reconnected = events(r, 'sessionReconnected');

        internals._supervisor.maybeBeginRedial('test');
        await vi.runAllTimersAsync();

        expect(dials).toHaveBeenCalledTimes(3);
        expect(reconnecting.map((d) => d.attempt)).toEqual([1, 2, 3]);
        expect(reconnected).toEqual([{ attempt: 3 }]);
    });
});

describe('auto-reconnect target re-resolution', () => {
    it('dials the robot under its new peer id once it re-registered', async () => {
        const { internals, dials } = makeStreamingInstance();
        internals._robots = [{ id: 'robot-1', meta: { hardware_id: 'hw-A' } }];
        dials.mockImplementationOnce(async () => {
            // The relay dropped and came back: central lists the same
            // robot under a fresh peer id.
            internals._robots = [{ id: 'robot-2', meta: { hardware_id: 'hw-A' } }];
            throw new Error('dial timed out');
        });

        internals._supervisor.maybeBeginRedial('ICE connection failed');
        await vi.runAllTimersAsync();

        expect(dials.mock.calls.map((c) => c[0])).toEqual(['robot-1', 'robot-2']);
    });

    it('still follows the robot when central dropped its old entry first', async () => {
        const { internals, dials } = makeStreamingInstance();
        // Identity recorded at dial time, as _startSessionInternal does.
        const rec = internals as unknown as {
            _dialedRobotId: string | null;
            _dialedRobotIdentity: string | null;
        };
        rec._dialedRobotId = 'robot-1';
        rec._dialedRobotIdentity = 'hw-A';
        // Central evicted the robot (its signaling went silent): gone from the list.
        internals._robots = [];
        dials.mockImplementationOnce(async () => {
            internals._robots = [{ id: 'robot-2', meta: { hardware_id: 'hw-A' } }];
            throw new Error('dial timed out');
        });

        internals._supervisor.maybeBeginRedial('ICE connection failed');
        await vi.runAllTimersAsync();

        expect(dials.mock.calls.map((c) => c[0])).toEqual(['robot-1', 'robot-2']);
    });

    it('never jumps to another robot that only shares the name', async () => {
        const { internals, dials } = makeStreamingInstance();
        internals._robots = [
            { id: 'robot-1', meta: { name: 'reachy_mini', hardware_id: 'hw-A' } },
            { id: 'robot-9', meta: { name: 'reachy_mini', hardware_id: 'hw-B' } },
        ];
        dials.mockRejectedValueOnce(new Error('dial timed out'));

        internals._supervisor.maybeBeginRedial('ICE connection failed');
        await vi.runAllTimersAsync();

        expect(dials.mock.calls.map((c) => c[0])).toEqual(['robot-1', 'robot-1']);
    });
});

describe('placeholder audio release', () => {
    it('closes the placeholder AudioContext when the transport is torn down', () => {
        const { internals } = makeStreamingInstance();
        const ctx = { state: 'running', close: vi.fn().mockResolvedValue(undefined) };
        const track = { stop: vi.fn() };
        const holder = internals as unknown as {
            _micCtx: typeof ctx | null;
            _micStream: { getTracks: () => Array<typeof track> } | null;
        };
        holder._micCtx = ctx;
        holder._micStream = { getTracks: () => [track] };

        internals._teardownForRedial();

        expect(track.stop).toHaveBeenCalledOnce();
        expect(ctx.close).toHaveBeenCalledOnce();
        expect(holder._micCtx).toBeNull();
    });
});

describe('auto-reconnect give-up path', () => {
    it('emits a terminal sessionStopped(reconnect_failed) after 5 failed attempts', async () => {
        const { r, internals, dials } = makeStreamingInstance();
        dials.mockRejectedValue(new Error('still dead'));
        const stopped = events(r, 'sessionStopped');
        const errors = events(r, 'error');

        internals._supervisor.maybeBeginRedial('ICE connection failed');
        await vi.runAllTimersAsync();

        expect(dials).toHaveBeenCalledTimes(5);
        expect(stopped).toHaveLength(1);
        expect(stopped[0]!.reason).toBe('reconnect_failed');
        expect(errors).toHaveLength(1);
        expect(internals._supervisor.redialing).toBe(false);
    });
});

describe('auto-reconnect cancellation', () => {
    it('stopSession() aborts the loop with no further events', async () => {
        const { r, internals, dials } = makeStreamingInstance();
        dials.mockRejectedValue(new Error('still dead'));
        const stopped = events(r, 'sessionStopped');

        internals._supervisor.maybeBeginRedial('test');
        // Let attempt 1 fail, then cancel during the 2 s backoff.
        await vi.advanceTimersByTimeAsync(100);
        await r.stopSession();
        await vi.runAllTimersAsync();

        expect(dials).toHaveBeenCalledTimes(1);
        // No reconnect_failed: the stop was deliberate.
        expect(stopped.filter((d) => d.reason === 'reconnect_failed')).toEqual([]);
        expect(internals._supervisor.redialing).toBe(false);
    });

    it('setAutoReconnect(false) aborts an in-flight re-dial and blocks new ones', async () => {
        const { r, internals, dials } = makeStreamingInstance();
        dials.mockRejectedValue(new Error('still dead'));
        const stopped = events(r, 'sessionStopped');

        internals._supervisor.maybeBeginRedial('test');
        await vi.advanceTimersByTimeAsync(100);
        r.setAutoReconnect(false);
        await vi.runAllTimersAsync();

        expect(dials).toHaveBeenCalledTimes(1);
        expect(stopped).toEqual([]);
        expect(internals._supervisor.redialing).toBe(false);
        // And no new redial can start while disabled.
        internals._pc = { close: vi.fn() };
        expect(internals._supervisor.maybeBeginRedial('again')).toBe(false);
    });

    it('teardown settles a pending dial promise instead of orphaning it', () => {
        const { internals } = makeStreamingInstance();
        // Simulate a timed-out attempt: startSession left its resolvers armed.
        const reject = vi.fn();
        internals._sessionResolve = vi.fn();
        internals._sessionReject = reject;

        internals._teardownForRedial();

        expect(reject).toHaveBeenCalledTimes(1);
        expect(internals._sessionResolve).toBeNull();
        expect(internals._sessionReject).toBeNull();
    });

    it('teardown without a token skips the fire-and-forget endSession', () => {
        const { internals } = makeStreamingInstance();
        internals._token = null;

        internals._teardownForRedial();

        expect(internals._sendToServer).not.toHaveBeenCalled();
        expect(internals._sessionId).toBeNull();
    });

    it('an external startSession() supersedes a pending re-dial', async () => {
        const { r, internals, dials } = makeStreamingInstance();
        dials.mockRejectedValue(new Error('still dead'));

        internals._supervisor.maybeBeginRedial('test');
        await vi.advanceTimersByTimeAsync(100);
        // The app dials another robot mid-backoff: the public
        // startSession cancels the pending re-dial, then dials through
        // the internal path itself.
        dials.mockResolvedValueOnce(undefined);
        await r.startSession('robot-2');
        await vi.runAllTimersAsync();

        // Attempt 1 of the loop, then the external dial — nothing after.
        expect(dials).toHaveBeenCalledTimes(2);
        expect(dials).toHaveBeenLastCalledWith('robot-2');
        expect(internals._supervisor.redialing).toBe(false);
    });
});
