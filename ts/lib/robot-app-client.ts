/**
 * Client side of a JS app's robot module.
 *
 * `startRobotApp()` starts the robot module of an app installed on the robot
 * and returns a handle to call its methods, read its state and listen to its
 * events. The installed version runs, with the access the user installed it
 * with. All of it rides the session's DataChannel as JSON-RPC (`apps.*` to
 * the daemon, `app.*` relayed to the module).
 */

import { readLanConfig } from './local-link.js';
import type { ReachyMiniInstance } from './types.js';

export interface StartRobotAppOptions {
    /** The app's name on the robot (`apps.list_installed`). */
    name: string;
    /**
     * Attach to the module if it already runs (default), so every client of
     * the app shares one module; false restarts it.
     */
    reuseRunning?: boolean;
}

export interface RobotAppSnapshot<S> {
    app: string;
    protocol: number;
    methods: string[];
    state: S;
    rev: number;
}

// `any` so an untyped handle accepts any params; a module's own types (via
// `typeof` its default export) narrow them.
// eslint-disable-next-line @typescript-eslint/no-explicit-any
type MethodMap = Record<string, (params: any, ctx: any) => unknown>;
// eslint-disable-next-line @typescript-eslint/no-explicit-any
type ParamsOf<F> = F extends (params: infer P, ctx: any) => unknown ? P : Record<string, unknown>;
// eslint-disable-next-line @typescript-eslint/no-explicit-any
type ResultOf<F> = F extends (...args: any[]) => infer R ? Awaited<R> : unknown;

/** Handle on a running robot module. `D` is `typeof` its default export. */
export interface RobotAppHandle<
    D extends { state?: object; methods?: MethodMap } = { state?: Record<string, unknown>; methods?: MethodMap },
> {
    readonly name: string;
    readonly sha256: string;
    /** Last state received from the robot. */
    readonly state: NonNullable<D['state']>;
    /** Call a robot method; resolves with what it returned. */
    call<K extends keyof NonNullable<D['methods']> & string>(
        method: K,
        params?: ParamsOf<NonNullable<D['methods']>[K]>,
        opts?: { timeoutMs?: number },
    ): Promise<ResultOf<NonNullable<D['methods']>[K]>>;
    /** Listen to `ctx.emit(event, data)`. Returns an unsubscribe function. */
    on(event: string, cb: (data: unknown) => void): () => void;
    /** Listen to state changes. Returns an unsubscribe function. */
    onState(cb: (state: NonNullable<D['state']>) => void): () => void;
    /** Listen to `ctx.log(...)` lines. Returns an unsubscribe function. */
    onLog(cb: (line: string) => void): () => void;
    /** Re-read the state (after a reconnect, say). */
    refresh(): Promise<RobotAppSnapshot<NonNullable<D['state']>>>;
    /** Stop the module on the robot. */
    stop(): Promise<void>;
    /** Drop listeners without stopping the module. */
    detach(): void;
}

interface AppsStatus {
    state: string;
    info: { name: string; sha256?: string } | null;
}

interface InstalledApp {
    name: string;
    kind: 'js' | 'python';
    sha256: string | null;
}

/** Start an installed app's robot module (or reuse it if it runs), then attach to it. */
export async function startRobotApp<
    D extends { state?: object; methods?: MethodMap } = { state?: Record<string, unknown>; methods?: MethodMap },
>(reachy: ReachyMiniInstance, opts: StartRobotAppOptions): Promise<RobotAppHandle<D>> {
    const status = await reachy.rpcCall<AppsStatus>('apps.status');
    const { apps } = await reachy.rpcCall<{ apps: InstalledApp[] }>('apps.list_installed');
    const findJs = (name: string) => apps.find((a) => a.name === name && a.kind === 'js');
    // A page the robot served belongs to the app installed under the robot's
    // name for it (the Space's), whatever name the page passes.
    const installed = findJs(opts.name) ?? (await installedLanApp(findJs));
    if (!installed?.sha256) {
        throw new Error(`${opts.name} is not installed on the robot: install its Space first`);
    }
    // The robot runs what was installed (an update changes it).
    const running = status.state === 'running' && status.info?.sha256 === installed.sha256;
    if (!(running && (opts.reuseRunning ?? true))) {
        // Any app holding the slot, including one that crashed ('error'),
        // must be cleared first.
        if (status.state !== 'idle') await reachy.rpcCall('apps.stop', {}, { timeoutMs: 30000 });
        await reachy.rpcCall('apps.start', { name: installed.name }, { timeoutMs: 30000 });
    }
    return attachRobotApp<D>(reachy, installed.name, installed.sha256);
}

async function installedLanApp(
    findJs: (name: string) => InstalledApp | undefined,
): Promise<InstalledApp | undefined> {
    const lan = await readLanConfig();
    return lan ? findJs(lan.app) : undefined;
}

/** Attach to the running robot module. */
export async function attachRobotApp<
    D extends { state?: object; methods?: MethodMap } = { state?: Record<string, unknown>; methods?: MethodMap },
>(reachy: ReachyMiniInstance, name: string, sha256 = ''): Promise<RobotAppHandle<D>> {
    type S = NonNullable<D['state']>;
    let state = {} as S;
    let rev = -1;
    const stateCbs = new Set<(s: S) => void>();
    const offs: Array<() => void> = [];

    const applyState = (next: S, nextRev: number) => {
        if (nextRev <= rev) return;
        rev = nextRev;
        state = next;
        for (const cb of stateCbs) cb(state);
    };
    offs.push(
        reachy.onNotification('app.$state', (p) => applyState(p.state as S, p.rev as number)),
    );

    const refresh = async () => {
        const snap = await reachy.rpcCall<RobotAppSnapshot<S>>('app.$snapshot');
        applyState(snap.state, snap.rev);
        return snap;
    };
    await refresh();

    return {
        name,
        sha256,
        get state() {
            return state;
        },
        call: (method, params, callOpts) =>
            reachy.rpcCall(`app.${method}`, (params ?? {}) as Record<string, unknown>, callOpts ?? {}),
        on: (event, cb) =>
            reachy.onNotification('app.$event', (p) => {
                if (p.name === event) cb(p.data);
            }),
        onState: (cb) => {
            stateCbs.add(cb);
            return () => stateCbs.delete(cb);
        },
        onLog: (cb) => reachy.onNotification('app.$log', (p) => cb(String(p.line))),
        refresh,
        stop: async () => {
            await reachy.rpcCall('apps.stop', {}, { timeoutMs: 30000 });
        },
        detach: () => {
            for (const off of offs) off();
            stateCbs.clear();
        },
    } as RobotAppHandle<D>;
}
