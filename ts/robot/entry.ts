/**
 * Entry point of the robot runtime bundle the daemon runs under Deno:
 *
 *     deno run <sandbox flags> runtime.js <app bundle path> <config JSON>
 *
 * Imports the app's robot module, runs it, and turns SIGINT/SIGTERM (how the
 * daemon stops apps) into a clean `stop()`.
 */

import { AppStopped, RobotRuntime } from './runtime.js';
import type { RuntimeConfig } from './runtime.js';
import type { RobotAppDefinition, RobotMethod } from './index.js';

interface DenoEntryApi {
    args: string[];
    exit(code: number): never;
    addSignalListener(signal: 'SIGINT' | 'SIGTERM', handler: () => void): void;
}
declare const Deno: DenoEntryApi;

const STOP_TIMEOUT_MS = 5000;

async function main(): Promise<void> {
    const [bundlePath, configJson] = Deno.args;
    if (!bundlePath || !configJson) {
        console.error('Error: usage: runtime.js <bundle> <config>');
        Deno.exit(2);
    }
    const config = JSON.parse(configJson) as RuntimeConfig;
    const mod = (await import(new URL(`file://${bundlePath}`).href)) as {
        default?: RobotAppDefinition<Record<string, unknown>, Record<string, RobotMethod<Record<string, unknown>>>>;
    };
    const def = mod.default;
    if (!def || typeof def !== 'object') {
        console.error('Error: the robot module must default-export its definition (defineRobotApp)');
        Deno.exit(2);
    }

    const runtime = new RobotRuntime(def, config);
    let stopping = false;
    const shutdown = async () => {
        if (stopping) return;
        stopping = true;
        const timeout = new Promise((resolve) => setTimeout(resolve, STOP_TIMEOUT_MS));
        await Promise.race([runtime.stop(), timeout]);
        Deno.exit(0);
    };
    Deno.addSignalListener('SIGINT', shutdown);
    Deno.addSignalListener('SIGTERM', shutdown);
    globalThis.addEventListener('unhandledrejection', (e: PromiseRejectionEvent) => {
        e.preventDefault();
        // A coroutine the app didn't await, cut short by the stop: not an error.
        if (e.reason instanceof AppStopped) return;
        console.error('Error: unhandled rejection in app code:', e.reason);
    });

    try {
        await runtime.start();
    } catch (e) {
        // Stopped while `start` was still running (in a `ctx.sleep`, say).
        if (e instanceof AppStopped) return;
        throw e;
    }
    console.log(`robot module ${config.appName} started`);
}

await main();
