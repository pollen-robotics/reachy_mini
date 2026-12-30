/**
 * Robot-side half of a Reachy Mini JS app.
 *
 * An app may ship a *robot module*: one ES module, bundled into a single file
 * (say `public/robot.js`), whose default export is a {@link RobotAppDefinition}.
 * Installing the app's Space keeps it on the robot, and `startRobotApp()` starts
 * it: the daemon runs it in a sandboxed Deno process, next to the motors. There
 * it has the same `reachy` API the browser has (provided by the robot runtime,
 * so it always matches the daemon), with none of the network in between:
 *
 * - **methods** are what the client calls (`app.call('wave', {times: 2})`);
 *   long-running ones are fine, the call resolves when they return;
 * - **state** is robot-owned and mirrored to every client (sent in full on
 *   every change and on demand, so a reconnecting client just reads it);
 * - **events** are one-off notifications (`ctx.emit('pressed', {side})`).
 *
 * This module only holds types and an identity helper: importing it adds
 * nothing to a bundle.
 */

import type { ReachyMiniInstance } from '../lib/types.js';
import type { RobotMedia } from './media.js';

export type { AudioFormat, CameraFrame, FrameOptions, RobotMedia } from './media.js';

/** One iteration of a {@link RobotContext.every} loop. */
export interface TickInfo {
    /** Seconds since the loop started. */
    t: number;
    /** Seconds since the previous tick. */
    dt: number;
    /** How late this tick fired, in ms (scheduler jitter). */
    lateMs: number;
    /** Tick counter, from 0. */
    n: number;
}

/** What robot-side code gets: the robot, its state, and a way to talk back. */
export interface RobotContext<S extends object = Record<string, unknown>> {
    /** The robot, through the same SDK a browser uses. */
    readonly reachy: ReachyMiniInstance;
    /**
     * The robot's camera, microphone and speaker, as a Python app on the
     * robot has them. Camera and microphone need the manifest to declare them.
     */
    readonly media: RobotMedia;
    readonly appName: string;
    /** Aborted when the app stops: pass it to anything long-running. */
    readonly signal: AbortSignal;
    /** Robot-owned state, mirrored to clients. Change it with `setState`. */
    readonly state: Readonly<S>;
    /** Merge `patch` into the state and push the new state to clients. */
    setState(patch: Partial<S>): void;
    /** Send a one-off event to every connected client. */
    emit(event: string, data?: unknown): void;
    /** Log to the daemon journal and to clients listening with `onLog`. */
    log(...args: unknown[]): void;
    /**
     * Run `fn` every `periodMs` on a deadline schedule (no drift, no
     * overlap: an async `fn` is awaited before the next tick). Returns a
     * stop function; every loop also stops with the app.
     */
    every(periodMs: number, fn: (tick: TickInfo) => void | Promise<void>): () => void;
    /** Resolve after `ms`, or reject when the app stops. */
    sleep(ms: number): Promise<void>;
}

/** A method clients can call. Receives the call's params object. */
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export type RobotMethod<S extends object> = (params: any, ctx: RobotContext<S>) => unknown;

export interface RobotAppDefinition<
    S extends object = Record<string, unknown>,
    M extends Record<string, RobotMethod<S>> = Record<string, RobotMethod<S>>,
> {
    /** Initial state. */
    state?: S;
    /** Methods clients can call through `call(name, params)`. */
    methods?: M;
    /** Runs once the robot link is up. Start loops here. */
    start?(ctx: RobotContext<S>): void | Promise<void>;
    /** Runs when the app is stopped, before the robot link closes. */
    stop?(ctx: RobotContext<S>): void | Promise<void>;
}

/** Identity helper that types a robot module's default export. */
export function defineRobotApp<
    S extends object,
    M extends Record<string, RobotMethod<S>>,
>(def: RobotAppDefinition<S, M>): RobotAppDefinition<S, M> {
    return def;
}
