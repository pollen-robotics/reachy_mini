/**
 * connectLocal() - the SDK running ON the robot (a JS app's robot module),
 * over the daemon's loopback app link instead of a WebRTC DataChannel.
 *
 * The properties that must hold:
 *   - commands go out on the link exactly as on the DataChannel, and the
 *     pose stream is subscribed right away;
 *   - replies settle the usual waiters, pose frames feed `robotState` and
 *     stale frames (lower `seq`) are dropped;
 *   - the link closing settles pending waiters and ends the session.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { LAN_CONFIG_PATH, readLanConfig } from './local-link.js';
import { ReachyMini } from './reachy-mini.js';

class FakeWebSocket {
    static OPEN = 1;
    static last: FakeWebSocket | null = null;
    readyState = 0;
    bufferedAmount = 0;
    sent: Array<Record<string, unknown>> = [];
    onopen: (() => void) | null = null;
    onmessage: ((ev: { data: string }) => void) | null = null;
    onerror: (() => void) | null = null;
    onclose: ((ev: { code: number; reason: string }) => void) | null = null;

    constructor(public url: string) {
        FakeWebSocket.last = this;
        queueMicrotask(() => {
            this.readyState = FakeWebSocket.OPEN;
            this.onopen?.();
        });
    }
    send(data: string) {
        this.sent.push(JSON.parse(data) as Record<string, unknown>);
    }
    close() {
        this.readyState = 3;
        this.onclose?.({ code: 1000, reason: 'closed by test' });
    }
    deliver(msg: Record<string, unknown>) {
        this.onmessage?.({ data: JSON.stringify(msg) });
    }
}

beforeEach(() => {
    vi.stubGlobal('WebSocket', FakeWebSocket);
});

afterEach(() => {
    vi.unstubAllGlobals();
});

async function linked(): Promise<{ r: ReachyMini; ws: FakeWebSocket }> {
    const r = new ReachyMini();
    await r.connectLocal('ws://127.0.0.1:1234/?token=t');
    return { r, ws: FakeWebSocket.last! };
}

describe('connectLocal', () => {
    it('streams from the start and sends commands on the link', async () => {
        const { r, ws } = await linked();
        expect(ws.url).toBe('ws://127.0.0.1:1234/?token=t');
        expect(r.state).toBe('streaming');
        expect(ws.sent[0]).toEqual({ type: 'subscribe_pose' });

        expect(r.setAntennasDeg(10, -10)).toBe(true);
        expect(ws.sent[1]?.type).toBe('set_full_target');
    });

    it('settles replies and applies pose frames, dropping stale ones', async () => {
        const { r, ws } = await linked();
        const version = r.getVersion();
        ws.deliver({ version: '9.9.9' });
        await expect(version).resolves.toBe('9.9.9');

        const state = (antennas: number[], seq: number) => ({
            seq,
            state: {
                antennas,
                body_yaw: 0,
                motor_mode: 'enabled',
                is_recording: false,
                is_move_running: false,
                face_target: {},
            },
        });
        ws.deliver(state([0.1, 0.2], 5));
        expect(r.robotState.antennas).toEqual([0.1, 0.2]);
        ws.deliver(state([0.9, 0.9], 4));
        expect(r.robotState.antennas).toEqual([0.1, 0.2]);
    });

    it('ends the session and fails waiters when the link closes', async () => {
        const { r, ws } = await linked();
        const stopped = vi.fn();
        r.addEventListener('sessionStopped', stopped);
        const pending = r.rpcCall('app.$snapshot');
        ws.close();
        await expect(pending).rejects.toThrow(/link closed/);
        expect(stopped).toHaveBeenCalledOnce();
        expect(r.state).toBe('disconnected');
        expect(r.setAntennasDeg(0, 0)).toBe(false);
    });
});

describe('connectLan', () => {
    const URL = 'ws://192.168.1.95:8000/ws/client';

    it('says hello like a data channel client', async () => {
        const r = new ReachyMini({ client: 'test-page' } as never);
        await r.connectLan(URL);
        const ws = FakeWebSocket.last!;
        expect(ws.url).toBe(URL);
        expect(ws.sent.map((m) => m.type)).toEqual(['subscribe_pose', 'get_version']);
        ws.deliver({ version: '1.16.0', client_hello: true });
        await vi.waitFor(() => expect(ws.sent.at(-1)).toMatchObject({ type: 'client_hello', client: 'test-page' }));
    });

    it('stops without a central session to end', async () => {
        const r = new ReachyMini();
        await r.connectLan(URL);
        const ws = FakeWebSocket.last!;
        await expect(r.stopSession()).resolves.toBeUndefined();
        expect(ws.readyState).toBe(3);
        expect(r.setAntennasDeg(0, 0)).toBe(false);
    });

    it('re-dials a dropped link until it comes back, unless stopped', async () => {
        vi.useFakeTimers();
        try {
            const r = new ReachyMini();
            const streaming = vi.fn();
            r.addEventListener('streaming', streaming);
            await r.connectLan(URL);
            const first = FakeWebSocket.last!;
            first.close(); // the daemon restarted
            expect(r.state).toBe('disconnected');

            await vi.advanceTimersByTimeAsync(1000);
            const second = FakeWebSocket.last!;
            expect(second).not.toBe(first);
            await vi.advanceTimersByTimeAsync(0);
            expect(r.state).toBe('streaming');
            expect(streaming).toHaveBeenCalledTimes(2);
            expect(r.setAntennasDeg(5, 5)).toBe(true);

            // Dropped again, then stopped before the redial: nothing re-dials.
            second.close();
            await r.stopSession();
            await vi.advanceTimersByTimeAsync(20_000);
            expect(FakeWebSocket.last).toBe(second);
        } finally {
            vi.useRealTimers();
        }
    });
});

describe('a page the robot served', () => {
    const LAN = { app: 'demo', client: 'ws://192.168.1.95:8000/ws/client' };

    function serve(body: string, type = 'application/json') {
        const fetch = vi.fn(async (_url: string) => new Response(body, { headers: { 'content-type': type } }));
        vi.stubGlobal('fetch', fetch);
        return fetch;
    }

    it('learns where its daemon is', async () => {
        const fetch = serve(JSON.stringify(LAN));
        expect(await readLanConfig()).toEqual(LAN);
        expect(fetch.mock.calls[0]![0]).toBe(LAN_CONFIG_PATH);
    });

    it('is not a robot page anywhere else', async () => {
        // A dev server or a Space's single-page fallback: the page itself.
        serve('<!doctype html>', 'text/html');
        expect(await readLanConfig()).toBeNull();
        serve(JSON.stringify({ ...LAN, client: 'javascript:alert(1)' }));
        expect(await readLanConfig()).toBeNull();
        vi.stubGlobal('fetch', vi.fn(async () => { throw new TypeError('offline'); }));
        expect(await readLanConfig()).toBeNull();
        // Over https (a Space), not even a request.
        const fetch = serve(JSON.stringify(LAN));
        vi.stubGlobal('location', { protocol: 'https:' });
        expect(await readLanConfig()).toBeNull();
        expect(fetch).not.toHaveBeenCalled();
    });

    it('autoConnect goes straight to the daemon, with no account or robot to pick', async () => {
        serve(JSON.stringify(LAN));
        const r = new ReachyMini();
        const authenticate = vi.spyOn(r, 'authenticate');

        const result = await r.autoConnect({ wakeOnConnect: false });

        expect(result).toEqual({ robotId: 'local', robotName: null, isEmbedded: false, lan: true });
        expect(FakeWebSocket.last!.url).toBe(LAN.client);
        expect(r.state).toBe('streaming');
        expect(authenticate).not.toHaveBeenCalled();
    });
});
