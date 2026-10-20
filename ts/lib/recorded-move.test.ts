/**
 * playRecordedMove / playRecordedMoveAndWait - daemon-side named-move playback.
 * The contract is documented on `playRecordedMoveAndWait()`.
 *
 * Same approach as the other SDK suites: private surface + a fake data
 * channel, fake timers for the fail-open path.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { ReachyMini } from './reachy-mini.js';

/** Private surface the tests poke at, spelled out for the casts. */
interface RecordedMoveInternals {
    _dc: { readyState: string; send: (msg: string) => void } | null;
    _handleRobotMessage(data: Record<string, unknown>): void;
}

function makeInstance(): {
    r: ReachyMini;
    internals: RecordedMoveInternals;
    sent: Array<Record<string, unknown>>;
} {
    const r = new ReachyMini();
    const internals = r as unknown as RecordedMoveInternals;
    const sent: Array<Record<string, unknown>> = [];
    internals._dc = {
        readyState: 'open',
        send: (msg: string) => { sent.push(JSON.parse(msg) as Record<string, unknown>); },
    };
    return { r, internals, sent };
}

beforeEach(() => {
    vi.useFakeTimers();
});

afterEach(() => {
    vi.useRealTimers();
});

describe('playRecordedMove - wire contract', () => {
    it('sends the move name alone by default', () => {
        const { r, sent } = makeInstance();

        expect(r.playRecordedMove('cheerful1')).toBe(true);
        expect(sent).toEqual([{ type: 'play_recorded_move', move_name: 'cheerful1' }]);
    });

    it('forwards dataset and lead-in goto when given', () => {
        const { r, sent } = makeInstance();

        r.playRecordedMove('wave', { dataset: 'someone/moves', initialGotoDuration: 0.4 });

        expect(sent).toEqual([{
            type: 'play_recorded_move',
            move_name: 'wave',
            dataset_name: 'someone/moves',
            initial_goto_duration: 0.4,
        }]);
    });
});

describe('playRecordedMoveAndWait - dispatch ack', () => {
    it('resolves true once the daemon acks the dispatch', async () => {
        const { r, internals } = makeInstance();

        const promise = r.playRecordedMoveAndWait('cheerful1');
        internals._handleRobotMessage({
            command: 'play_recorded_move',
            status: 'ok',
            move_name: 'cheerful1',
        });

        await expect(promise).resolves.toBe(true);
    });

    it('resolves false on a load failure ack without move_name (older daemons)', async () => {
        const { r, internals } = makeInstance();

        const promise = r.playRecordedMoveAndWait('nope', { dataset: 'someone/moves' });
        internals._handleRobotMessage({
            command: 'play_recorded_move',
            status: 'error',
            error: 'Move nope not found in recorded moves library someone/moves',
        });

        await expect(promise).resolves.toBe(false);
    });

    it('waits well past a data-channel round trip, for a cold dataset download', async () => {
        const { r, internals } = makeInstance();
        const settled = vi.fn();

        void r.playRecordedMoveAndWait('cheerful1').then(settled);

        // A download can easily outlast the SDK's 4 s command round-trip
        // budget; the ack that lands afterwards must still be honoured.
        await vi.advanceTimersByTimeAsync(30000);
        expect(settled).not.toHaveBeenCalled();

        internals._handleRobotMessage({
            command: 'play_recorded_move',
            status: 'ok',
            move_name: 'cheerful1',
        });
        await vi.advanceTimersByTimeAsync(0);

        expect(settled).toHaveBeenCalledWith(true);
    });

    it('fail-opens to null when the daemon never answers', async () => {
        const { r } = makeInstance();

        const promise = r.playRecordedMoveAndWait('cheerful1');
        await vi.advanceTimersByTimeAsync(120000);

        await expect(promise).resolves.toBeNull();
    });

    it('respects a caller-provided timeout', async () => {
        const { r } = makeInstance();

        const promise = r.playRecordedMoveAndWait('cheerful1', { timeoutMs: 500 });
        await vi.advanceTimersByTimeAsync(500);

        await expect(promise).resolves.toBeNull();
    });

    it('rejects when the data channel is not open', async () => {
        const { r, internals } = makeInstance();
        internals._dc = null;

        await expect(r.playRecordedMoveAndWait('cheerful1')).rejects.toThrow(
            /Data channel not open/,
        );
    });
});

describe('playRecordedMoveAndWait - concurrent calls', () => {
    // Regression: the newest waiter takes the first matching ack, so a loose
    // matcher let in-flight calls swap results. Seen on a robot.
    for (const calls of ['good call first', 'bad call first'] as const)
    for (const order of ['error ack first', 'ok ack first'] as const) {
        it(`resolves each call from its own ack (${calls}, ${order})`, async () => {
            const { r, internals } = makeInstance();

            let good: Promise<boolean | null>;
            let bad: Promise<boolean | null>;
            if (calls === 'good call first') {
                good = r.playRecordedMoveAndWait('no1');
                bad = r.playRecordedMoveAndWait('unknown_move');
            } else {
                bad = r.playRecordedMoveAndWait('unknown_move');
                good = r.playRecordedMoveAndWait('no1');
            }

            const okAck = {
                command: 'play_recorded_move',
                status: 'ok',
                move_name: 'no1',
            };
            const errorAck = {
                command: 'play_recorded_move',
                status: 'error',
                move_name: 'unknown_move',
                error: 'Move unknown_move not found in recorded moves library',
            };
            const acks = order === 'error ack first' ? [errorAck, okAck] : [okAck, errorAck];
            for (const ack of acks) internals._handleRobotMessage(ack);

            await expect(good).resolves.toBe(true);
            await expect(bad).resolves.toBe(false);
        });
    }

    it('tells the same move name from two datasets apart', async () => {
        const { r, internals } = makeInstance();

        const fromDefault = r.playRecordedMoveAndWait('dance1');
        const fromOther = r.playRecordedMoveAndWait('dance1', { dataset: 'someone/moves' });

        internals._handleRobotMessage({
            command: 'play_recorded_move',
            status: 'ok',
            move_name: 'dance1',
            dataset_name: null,
        });
        internals._handleRobotMessage({
            command: 'play_recorded_move',
            status: 'error',
            move_name: 'dance1',
            dataset_name: 'someone/moves',
            error: 'Move dance1 not found in recorded moves library someone/moves',
        });

        await expect(fromDefault).resolves.toBe(true);
        await expect(fromOther).resolves.toBe(false);
    });
});
