/**
 * Loopback transport for code that runs ON the robot.
 *
 * In a browser the SDK talks to the daemon over a WebRTC DataChannel. A JS
 * app's robot module runs on the robot itself (under Deno, started by the
 * daemon) and reaches the same command surface over a loopback WebSocket, the
 * daemon's "app link" (see `reachy_mini/daemon/app_link.py`). Same JSON
 * messages both ways, so every SDK method behaves identically on either side.
 */

/**
 * Where a page served by a robot (an installed JS app's page) learns so, and
 * how to reach that robot's daemon. See `reachy_mini/apps/js_sites.py`.
 */
export const LAN_CONFIG_PATH = '/__reachy_mini__/lan.json';

/** What a robot tells the page it serves. */
export interface LanConfig {
    /** The installed app's name. */
    app: string;
    /** The daemon's `/ws/client`, for {@link ReachyMiniInstance.connectLan}. */
    client: string;
}

/**
 * Whether this page was served by a robot, and how to reach its daemon.
 *
 * Robot pages are plain `http:` on the robot's network: anywhere else (a
 * Space, a dev server, whose single-page fallback answers with HTML) this
 * resolves to null, with no request at all over `https:`.
 */
export async function readLanConfig(timeoutMs = 2000): Promise<LanConfig | null> {
    if (typeof location === 'undefined' || location.protocol !== 'http:') return null;
    // Not AbortSignal.timeout(): older WebViews (iOS < 16) lack it.
    const abort = new AbortController();
    const timer = setTimeout(() => abort.abort(), timeoutMs);
    try {
        const res = await fetch(LAN_CONFIG_PATH, { cache: 'no-store', signal: abort.signal });
        if (!res.ok || !(res.headers.get('content-type') ?? '').includes('application/json')) {
            return null;
        }
        const doc = (await res.json()) as Partial<LanConfig> | null;
        if (typeof doc?.app === 'string' && typeof doc.client === 'string' && /^wss?:\/\//.test(doc.client)) {
            return { app: doc.app, client: doc.client };
        }
    } catch {
        /* not served by a robot */
    } finally {
        clearTimeout(timer);
    }
    return null;
}

/** The slice of `RTCDataChannel` the SDK sends commands through. */
export interface CommandChannel {
    readonly readyState: string;
    readonly bufferedAmount: number;
    send(data: string): void;
    close(): void;
}

export interface LocalLinkHandlers {
    onMessage(text: string): void;
    onClose(reason: string): void;
}

/** Open the daemon's app link and adapt it to a {@link CommandChannel}. */
export function openLocalLink(url: string, handlers: LocalLinkHandlers): Promise<CommandChannel> {
    return new Promise((resolve, reject) => {
        const ws = new WebSocket(url);
        let opened = false;
        const channel: CommandChannel = {
            get readyState() {
                return ws.readyState === WebSocket.OPEN ? 'open' : 'closed';
            },
            get bufferedAmount() {
                return ws.bufferedAmount;
            },
            send: (data) => ws.send(data),
            close: () => ws.close(),
        };
        ws.onopen = () => {
            opened = true;
            resolve(channel);
        };
        ws.onmessage = (ev) => {
            if (typeof ev.data === 'string') handlers.onMessage(ev.data);
        };
        ws.onerror = () => {
            if (!opened) reject(new Error(`cannot open robot link ${url.split('?')[0]}`));
        };
        ws.onclose = (ev) => {
            if (opened) handlers.onClose(ev.reason || `code ${ev.code}`);
        };
    });
}
