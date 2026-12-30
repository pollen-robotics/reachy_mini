/**
 * The robot runtime: runs one app's robot module on the robot, under Deno.
 *
 * Shipped with the daemon (bundled into `reachy_mini/apps/js/runtime.js` by
 * `scripts/build-robot-runtime.mjs`), so the SDK robot code uses always
 * matches the daemon it talks to. The daemon starts it per app with the app
 * bundle and `{appName, linkUrl, rpcPort}`; see `reachy_mini/apps/js_runtime.py`.
 *
 * It wires three things together:
 * - a `ReachyMini` driven over the daemon's loopback app link;
 * - a JSON-RPC endpoint on `127.0.0.1:<rpcPort>/rpc` that the daemon relay
 *   forwards client calls to (`app.<method>`), and that carries the app's
 *   notifications back to every client (`app.$state`, `app.$event`, `app.$log`);
 * - the app's lifecycle (`start`, `stop`) and its timers.
 */

import { ReachyMini } from '../lib/reachy-mini.js';
import type { ReachyMiniInstance } from '../lib/types.js';
import type { RobotAppDefinition, RobotContext, RobotMethod, TickInfo } from './index.js';
import { RobotMediaLink } from './media.js';

/** Bumped when the runtime ↔ client contract changes. */
export const ROBOT_RUNTIME_PROTOCOL = 1;

// Minimal typing of the Deno APIs used here (the SDK compiles against DOM).
interface DenoServer { shutdown(): Promise<void>; }
interface DenoApi {
    serve(
        opts: { hostname: string; port: number; onListen?: () => void },
        handler: (req: Request) => Response,
    ): DenoServer;
    upgradeWebSocket(req: Request): { socket: WebSocket; response: Response };
}
declare const Deno: DenoApi;

export interface RuntimeConfig {
    appName: string;
    linkUrl: string;
    rpcPort: number;
}

interface RpcFrame {
    jsonrpc?: string;
    id?: string | number;
    method?: string;
    params?: Record<string, unknown>;
}

const LOG_NOTIFY_PER_S = 20;

/** What `ctx.sleep` (and anything else cut short by the app stopping) rejects with. */
export class AppStopped extends Error {
    constructor() {
        super('app stopped');
        this.name = 'AppStopped';
    }
}

export class RobotRuntime<S extends object> {
    private readonly abort = new AbortController();
    private readonly sockets = new Set<WebSocket>();
    private readonly loops = new Set<() => void>();
    private server: DenoServer | null = null;
    private state: S;
    private stateRev = 0;
    private statePushQueued = false;
    private logBudget = LOG_NOTIFY_PER_S;
    private logBudgetAt = Date.now();
    readonly reachy: ReachyMiniInstance;
    readonly media: RobotMediaLink;
    readonly ctx: RobotContext<S>;

    constructor(
        private readonly def: RobotAppDefinition<S, Record<string, RobotMethod<S>>>,
        private readonly config: RuntimeConfig,
    ) {
        this.state = { ...(def.state ?? ({} as S)) };
        this.reachy = new ReachyMini({ appName: config.appName }) as unknown as ReachyMiniInstance;
        this.media = new RobotMediaLink(config.linkUrl);
        const self = this;
        this.ctx = {
            reachy: this.reachy,
            media: this.media,
            appName: config.appName,
            signal: this.abort.signal,
            get state() {
                return self.state;
            },
            setState: (patch) => this.setState(patch),
            emit: (event, data) => this.notify('app.$event', { name: event, data: data ?? null }),
            log: (...args) => this.log(args),
            every: (periodMs, fn) => this.every(periodMs, fn),
            sleep: (ms) => this.sleep(ms),
        };
    }

    async start(): Promise<void> {
        await this.reachy.connectLocal(this.config.linkUrl);
        this.reachy.addEventListener('sessionStopped', () => {
            // The daemon closed the link (app stopped, daemon restarting): end.
            if (!this.abort.signal.aborted) void this.stop();
        });
        // RPC first, so a client can call in while `start` is still running.
        await new Promise<void>((resolve) => {
            this.server = Deno.serve(
                { hostname: '127.0.0.1', port: this.config.rpcPort, onListen: () => resolve() },
                (req) => this.handleHttp(req),
            );
        });
        await this.def.start?.(this.ctx);
    }

    async stop(): Promise<void> {
        if (this.abort.signal.aborted) return;
        this.abort.abort(new AppStopped());
        for (const stopLoop of [...this.loops]) stopLoop();
        try {
            await this.def.stop?.(this.ctx);
        } catch (e) {
            console.error('Error: stop() threw:', e);
        }
        for (const ws of this.sockets) ws.close();
        await this.server?.shutdown();
        this.media.close();
        this.reachy.disconnect();
    }

    // ── RPC ────────────────────────────────────────────────────────────

    private handleHttp(req: Request): Response {
        const url = new URL(req.url);
        if (url.pathname !== '/rpc' || req.headers.get('upgrade') !== 'websocket') {
            return new Response('not found', { status: 404 });
        }
        // Only the daemon calls in, and it sends no Origin: a browser does,
        // and any page on this machine could otherwise find the port.
        if (req.headers.has('origin')) return new Response('forbidden', { status: 403 });
        const { socket, response } = Deno.upgradeWebSocket(req);
        socket.onopen = () => this.sockets.add(socket);
        socket.onclose = () => this.sockets.delete(socket);
        socket.onmessage = (ev) => {
            if (typeof ev.data === 'string') void this.handleRpc(socket, ev.data);
        };
        return response;
    }

    private async handleRpc(socket: WebSocket, raw: string): Promise<void> {
        let frame: RpcFrame;
        try {
            frame = JSON.parse(raw) as RpcFrame;
        } catch {
            return;
        }
        const { id, method } = frame;
        const reply = (body: Record<string, unknown>) => {
            if (id !== undefined && socket.readyState === WebSocket.OPEN) {
                socket.send(JSON.stringify({ jsonrpc: '2.0', id, ...body }));
            }
        };
        const fail = (message: string, reason: string, code = -32000) =>
            reply({ error: { code, message, data: { reason } } });

        if (typeof method !== 'string' || !method.startsWith('app.')) {
            fail(`unknown method: ${method}`, 'method_not_found', -32601);
            return;
        }
        const name = method.slice('app.'.length);
        if (name === '$snapshot') {
            reply({ result: this.snapshot() });
            return;
        }
        const fn = this.def.methods?.[name];
        if (typeof fn !== 'function' || name.startsWith('$')) {
            fail(`unknown method: ${method}`, 'method_not_found', -32601);
            return;
        }
        try {
            const result = await fn(frame.params ?? {}, this.ctx);
            reply({ result: result === undefined ? null : result });
        } catch (e) {
            const message = e instanceof Error ? e.message : String(e);
            fail(message, e instanceof AppStopped ? 'app_stopped' : 'app_error');
        }
    }

    private snapshot() {
        return {
            app: this.config.appName,
            protocol: ROBOT_RUNTIME_PROTOCOL,
            methods: Object.keys(this.def.methods ?? {}),
            state: this.state,
            rev: this.stateRev,
        };
    }

    private notify(method: string, params: Record<string, unknown>): void {
        const text = JSON.stringify({ jsonrpc: '2.0', method, params });
        for (const ws of this.sockets) {
            if (ws.readyState === WebSocket.OPEN) ws.send(text);
        }
    }

    // ── State, logs, timers ────────────────────────────────────────────

    private setState(patch: Partial<S>): void {
        this.state = { ...this.state, ...patch };
        this.stateRev++;
        // Coalesce the bursts of a single tick into one push.
        if (this.statePushQueued) return;
        this.statePushQueued = true;
        queueMicrotask(() => {
            this.statePushQueued = false;
            this.notify('app.$state', { state: this.state, rev: this.stateRev });
        });
    }

    private log(args: unknown[]): void {
        console.log(...args);
        const now = Date.now();
        if (now - this.logBudgetAt >= 1000) {
            this.logBudget = LOG_NOTIFY_PER_S;
            this.logBudgetAt = now;
        }
        if (this.logBudget-- <= 0) return;
        const line = args
            .map((a) => (typeof a === 'string' ? a : safeStringify(a)))
            .join(' ');
        this.notify('app.$log', { line, t: now });
    }

    private every(periodMs: number, fn: (tick: TickInfo) => void | Promise<void>): () => void {
        if (!(periodMs > 0)) throw new Error('every(): periodMs must be > 0');
        let timer: ReturnType<typeof setTimeout> | null = null;
        let stopped = false;
        const t0 = performance.now();
        let deadline = t0;
        let prev = t0;
        let n = 0;
        let errors = 0;
        const stop = () => {
            stopped = true;
            if (timer !== null) clearTimeout(timer);
            this.loops.delete(stop);
        };
        const run = async () => {
            if (stopped) return;
            const now = performance.now();
            const tick: TickInfo = {
                t: (now - t0) / 1000,
                dt: (now - prev) / 1000,
                lateMs: now - deadline,
                n: n++,
            };
            prev = now;
            try {
                await fn(tick);
            } catch (e) {
                if (!(e instanceof AppStopped) && errors++ < 5) {
                    console.error('Error: every() callback threw:', e);
                }
            }
            if (stopped) return;
            deadline += periodMs;
            const wait = deadline - performance.now();
            if (wait < -periodMs) {
                // Fell more than a period behind: skip ticks, don't burst.
                deadline = performance.now();
            }
            timer = setTimeout(run, Math.max(0, deadline - performance.now()));
        };
        this.loops.add(stop);
        timer = setTimeout(run, 0);
        return stop;
    }

    private sleep(ms: number): Promise<void> {
        const signal = this.abort.signal;
        return new Promise((resolve, reject) => {
            if (signal.aborted) {
                reject(new AppStopped());
                return;
            }
            const timer = setTimeout(() => {
                signal.removeEventListener('abort', onAbort);
                resolve();
            }, ms);
            const onAbort = () => {
                clearTimeout(timer);
                reject(new AppStopped());
            };
            signal.addEventListener('abort', onAbort, { once: true });
        });
    }
}

function safeStringify(v: unknown): string {
    try {
        return JSON.stringify(v);
    } catch {
        return String(v);
    }
}
