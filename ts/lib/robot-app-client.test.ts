/**
 * startRobotApp() / attachRobotApp() - the client half of a robot module.
 *
 * The properties that must hold:
 *   - an app installed on the robot starts by name: the installed version
 *     runs, nothing is fetched or uploaded; an app that isn't installed fails;
 *   - a module already running the installed version is reused unless the
 *     caller asks for a restart; anything else running is stopped first;
 *   - calls map to `app.<method>`, events/logs/state to the module's
 *     notifications, and state never goes back in time (`rev`).
 */
import { describe, expect, it, vi } from 'vitest';

import { defineRobotApp } from '../robot/index.js';
import { attachRobotApp, startRobotApp } from './robot-app-client.js';
import type { ReachyMiniInstance } from './types.js';

type Params = Record<string, unknown>;

function fakeRobot(
    opts: {
        running?: string | null;
        runningSha?: string;
        status?: string;
        installed?: Array<{ name: string; kind: 'js' | 'python'; sha256: string | null }>;
    } = {},
) {
    const calls: Array<[string, Params]> = [];
    const listeners = new Map<string, Set<(p: Params) => void>>();
    const reachy = {
        rpcCall: async (method: string, params: Params = {}) => {
            calls.push([method, params]);
            switch (method) {
                case 'apps.status':
                    return opts.running
                        ? {
                              state: opts.status ?? 'running',
                              info: { name: opts.running, sha256: opts.runningSha },
                          }
                        : { state: 'idle', info: null };
                case 'apps.list_installed':
                    return { apps: opts.installed ?? [] };
                case 'app.$snapshot':
                    return { app: 'demo', protocol: 1, methods: ['wave'], state: { n: 1 }, rev: 3 };
                case 'app.wave':
                    return { waved: params.times };
                default:
                    return {};
            }
        },
        onNotification: (method: string, cb: (p: Params) => void) => {
            const set = listeners.get(method) ?? new Set();
            set.add(cb);
            listeners.set(method, set);
            return () => set.delete(cb);
        },
    } as unknown as ReachyMiniInstance;
    const notify = (method: string, params: Params) => {
        for (const cb of listeners.get(method) ?? []) cb(params);
    };
    return { reachy, calls, notify };
}

const methods = (calls: Array<[string, Params]>) => calls.map(([m]) => m);

const INSTALLED_SHA = 'a'.repeat(64);

const INSTALLED = [{ name: 'demo', kind: 'js' as const, sha256: INSTALLED_SHA }];

describe('startRobotApp', () => {
    it('starts the installed version by name, then reads the state', async () => {
        const { reachy, calls } = fakeRobot({ installed: INSTALLED });
        const app = await startRobotApp(reachy, { name: 'demo' });
        expect(methods(calls)).toEqual(['apps.status', 'apps.list_installed', 'apps.start', 'app.$snapshot']);
        expect(calls.find(([m]) => m === 'apps.start')![1]).toEqual({ name: 'demo' });
        expect(app.sha256).toBe(INSTALLED_SHA);
        expect(app.state).toEqual({ n: 1 });
    });

    it('on a page the robot served, starts the app it was installed as', async () => {
        // The Space `someone/alive-demo` installs as `alive-demo`; its page says `alive`.
        const { reachy, calls } = fakeRobot({
            installed: [{ name: 'alive-demo', kind: 'js', sha256: INSTALLED_SHA }],
        });
        vi.stubGlobal('fetch', async (url: URL | string) =>
            String(url) === '/__reachy_mini__/lan.json'
                ? new Response(JSON.stringify({ app: 'alive-demo', client: 'ws://10.0.0.2:8000/ws/client' }), {
                      headers: { 'content-type': 'application/json' },
                  })
                : new Response('not on the robot', { status: 404 }),
        );
        let app;
        try {
            app = await startRobotApp(reachy, { name: 'alive' });
        } finally {
            vi.unstubAllGlobals();
        }
        expect(calls.find(([m]) => m === 'apps.start')![1]).toEqual({ name: 'alive-demo' });
        expect(app.sha256).toBe(INSTALLED_SHA);
    });

    it('reattaches to the installed module when it already runs', async () => {
        const { reachy, calls } = fakeRobot({ running: 'demo', runningSha: INSTALLED_SHA, installed: INSTALLED });
        await startRobotApp(reachy, { name: 'demo' });
        expect(methods(calls)).toEqual(['apps.status', 'apps.list_installed', 'app.$snapshot']);
    });

    it('restarts it when asked to', async () => {
        const { reachy, calls } = fakeRobot({ running: 'demo', runningSha: INSTALLED_SHA, installed: INSTALLED });
        await startRobotApp(reachy, { name: 'demo', reuseRunning: false });
        const m = methods(calls);
        expect(m.indexOf('apps.stop')).toBeLessThan(m.indexOf('apps.start'));
    });

    it('restarts a module older than the installed version', async () => {
        const { reachy, calls } = fakeRobot({ running: 'demo', runningSha: 'b'.repeat(64), installed: INSTALLED });
        await startRobotApp(reachy, { name: 'demo' });
        const m = methods(calls);
        expect(m.indexOf('apps.stop')).toBeLessThan(m.indexOf('apps.start'));
    });

    it('fails for an app that is not installed as a JS app', async () => {
        const { reachy, calls } = fakeRobot({ installed: [{ name: 'demo', kind: 'python', sha256: null }] });
        await expect(startRobotApp(reachy, { name: 'demo' })).rejects.toThrow('not installed');
        expect(methods(calls)).not.toContain('apps.start');
    });

    it('clears a crashed app before starting', async () => {
        const { reachy, calls } = fakeRobot({ status: 'error', running: 'x', installed: INSTALLED });
        await startRobotApp(reachy, { name: 'demo' });
        const m = methods(calls);
        expect(m.indexOf('apps.stop')).toBeLessThan(m.indexOf('apps.start'));
    });

    it('stops another running app before starting', async () => {
        const { reachy, calls } = fakeRobot({ running: 'other', installed: INSTALLED });
        await startRobotApp(reachy, { name: 'demo' });
        const m = methods(calls);
        expect(m.indexOf('apps.stop')).toBeLessThan(m.indexOf('apps.start'));
    });
});

describe('attachRobotApp', () => {
    it('maps calls, events, logs and ordered state', async () => {
        const { reachy, calls, notify } = fakeRobot();
        const app = await attachRobotApp(reachy, 'demo');

        await expect(app.call('wave', { times: 2 })).resolves.toEqual({ waved: 2 });
        expect(calls.at(-1)).toEqual(['app.wave', { times: 2 }]);

        const events: unknown[] = [];
        const off = app.on('pressed', (d) => events.push(d));
        notify('app.$event', { name: 'pressed', data: { side: 'left' } });
        notify('app.$event', { name: 'other', data: 1 });
        off();
        notify('app.$event', { name: 'pressed', data: { side: 'right' } });
        expect(events).toEqual([{ side: 'left' }]);

        const logs: string[] = [];
        app.onLog((l) => logs.push(l));
        notify('app.$log', { line: 'hello', t: 0 });
        expect(logs).toEqual(['hello']);

        const states: unknown[] = [];
        app.onState((s) => states.push(s));
        notify('app.$state', { state: { n: 5 }, rev: 5 });
        notify('app.$state', { state: { n: 4 }, rev: 4 });
        expect(states).toEqual([{ n: 5 }]);
        expect(app.state).toEqual({ n: 5 });
    });
});

describe('types', () => {
    it('flow from the robot module definition to the client calls', async () => {
        const robotModule = defineRobotApp({
            state: { n: 0 },
            methods: {
                wave: ({ times }: { times: number }) => ({ waved: times }),
            },
        });
        const { reachy } = fakeRobot();
        const app = await attachRobotApp<typeof robotModule>(reachy, 'demo');
        const result: { waved: number } = await app.call('wave', { times: 2 });
        expect(result).toEqual({ waved: 2 });
        const n: number = app.state.n;
        expect(n).toBe(1);
        // @ts-expect-error - unknown method
        void app.call('nope', {});
        // @ts-expect-error - wrong params
        void app.call('wave', { times: 'two' });
    });
});
