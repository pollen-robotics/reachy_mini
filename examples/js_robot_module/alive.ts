/**
 * "Alive" robot module: the half of a JS app that runs on the robot.
 *
 * - Idle: breathes (head bob) and sways its antennas, on the robot's own
 *   clock, so it stays smooth when the phone locks or Wi-Fi hiccups.
 * - Follow: the client sends sparse look targets (say 10 Hz, from face
 *   detection running on the phone); the robot eases toward them at 50 Hz
 *   with a slew limit, and drifts back to idle when targets stop coming.
 * - Pressing an antenna emits an `antennaPressed` event to the client.
 * - `wiggle` is a coroutine: the client awaits it until the robot is done.
 *
 * Bundle:  npx esbuild alive.ts --bundle --format=esm --outfile=alive.js
 */
import { defineRobotApp } from '@pollen-robotics/reachy-mini-sdk/robot';
import type { RobotContext } from '@pollen-robotics/reachy-mini-sdk/robot';

const DEG = Math.PI / 180;
const FOLLOW_TIMEOUT_S = 1.0;
const MAX_SPEED_DEG_S = 120;
const PRESS_THRESHOLD_RAD = 0.35;
// A hand deflects an antenna a few tens of degrees; more means a fault.
const PRESS_MAX_RAD = 1.2;
const PRESS_HOLD_S = 0.12;
const PRESS_COOLDOWN_S = 1.5;

type State = {
    mode: 'idle' | 'follow' | 'wiggle';
    presses: number;
    yawDeg: number;
    pitchDeg: number;
};

/** Row-major 4x4 pose from yaw/pitch (rad) and a z offset (m). */
function pose(yaw: number, pitch: number, z = 0): number[] {
    const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
    return [cy * cp, -sy, cy * sp, 0, sy * cp, cy, sy * sp, 0, -sp, 0, cp, z, 0, 0, 0, 1];
}

/** Seconds, monotonic. */
const clock = () => performance.now() / 1000;

function approach(current: number, target: number, maxStep: number): number {
    const d = target - current;
    return Math.abs(d) <= maxStep ? target : current + Math.sign(d) * maxStep;
}

// Robot-side state that never leaves the robot.
let target = { yaw: 0, pitch: 0, at: -Infinity };
let head = { yaw: 0, pitch: 0 };
let wiggling = false;
const press = { left: 0, right: 0, last: -Infinity };
let antennaCmd: [number, number] = [0, 0];

function loop(ctx: RobotContext<State>) {
    return ctx.every(20, ({ t, dt }) => {
        const now = clock();
        const following = now - target.at < FOLLOW_TIMEOUT_S;
        const mode: State['mode'] = wiggling ? 'wiggle' : following ? 'follow' : 'idle';
        if (mode !== ctx.state.mode) ctx.setState({ mode });

        const goal = following ? target : { yaw: 0, pitch: 0 };
        const step = MAX_SPEED_DEG_S * DEG * dt;
        head = { yaw: approach(head.yaw, goal.yaw, step), pitch: approach(head.pitch, goal.pitch, step) };
        const breathe = 0.004 * Math.sin(2 * Math.PI * 0.12 * t);

        if (!wiggling) {
            const sway = (following ? 5 : 15) * DEG * Math.sin(2 * Math.PI * 0.4 * t);
            antennaCmd = [sway, -sway];
        }
        ctx.reachy.setTarget({ head: pose(head.yaw, head.pitch, breathe), antennas: antennaCmd });

        // Antenna press: measured far from commanded for a little while.
        const measured = ctx.reachy.robotState.antennas;
        if (measured && measured.length === 2) {
            for (const [i, side] of [[0, 'right'], [1, 'left']] as const) {
                const dev = Math.abs(measured[i]! - antennaCmd[i]);
                const off = dev > PRESS_THRESHOLD_RAD && dev < PRESS_MAX_RAD;
                press[side] = off ? press[side] + dt : 0;
                if (press[side] > PRESS_HOLD_S && now - press.last > PRESS_COOLDOWN_S) {
                    press.last = now;
                    ctx.setState({ presses: ctx.state.presses + 1 });
                    ctx.emit('antennaPressed', { side });
                }
            }
        }
        if (Math.round(t * 50) % 10 === 0) {
            ctx.setState({ yawDeg: +(head.yaw / DEG).toFixed(1), pitchDeg: +(head.pitch / DEG).toFixed(1) });
        }
    });
}

export default defineRobotApp({
    state: { mode: 'idle', presses: 0, yawDeg: 0, pitchDeg: 0 } as State,
    methods: {
        /** Sparse look target from the client, in degrees. */
        look({ yaw = 0, pitch = 0 }: { yaw?: number; pitch?: number }) {
            target = {
                yaw: Math.max(-40, Math.min(40, yaw)) * DEG,
                pitch: Math.max(-20, Math.min(20, pitch)) * DEG,
                at: clock(),
            };
        },

        /** Coroutine: wiggles `times` times, resolves when done. */
        async wiggle({ times = 3 }: { times?: number }, ctx) {
            wiggling = true;
            try {
                for (let i = 0; i < times; i++) {
                    antennaCmd = [30 * DEG, 30 * DEG];
                    await ctx.sleep(180);
                    antennaCmd = [-30 * DEG, -30 * DEG];
                    await ctx.sleep(180);
                }
            } finally {
                antennaCmd = [0, 0];
                wiggling = false;
            }
            return { wiggled: times };
        },
    },
    async start(ctx) {
        ctx.reachy.setMotorMode('enabled');
        ctx.reachy.gotoTarget({ head: pose(0, 0), antennas: [0, 0], body_yaw: 0, duration: 1.5 });
        await ctx.sleep(1600);
        loop(ctx);
        ctx.log('alive: breathing');
    },
});
