import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { ReachyMini } from './reachy-mini.js';
import { UPLOAD_BUFFERED_HIGH_WATER } from './upload-helpers.js';

class FakeDataChannel {
    readyState: RTCDataChannelState = 'open';
    bufferedAmount = 0;
    sent: Record<string, unknown>[] = [];

    send(message: string): void {
        this.sent.push(JSON.parse(message) as Record<string, unknown>);
    }

    close(): void {
        this.readyState = 'closed';
    }
}

interface MoveInternals {
    _dc: FakeDataChannel | null;
    _handleRobotMessage(data: Record<string, unknown>): void;
}

const motion = { time: [0], set_target_data: [{}] };
const channelError = new Error('data channel closed mid-upload');

function makeInstance() {
    const sdk = new ReachyMini();
    const internals = sdk as unknown as MoveInternals;
    const channel = new FakeDataChannel();
    internals._dc = channel;
    return { sdk, internals, channel };
}

describe('playMove upload connection', () => {
    beforeEach(() => vi.useFakeTimers());
    afterEach(() => vi.useRealTimers());

    it('rejects if a progress callback disconnects before the first send', async () => {
        const { sdk, channel } = makeInstance();
        const reportError = vi.fn();
        void sdk.playMove(motion, {
            encoding: 'json',
            onProgress: ({ phase }) => { if (phase === 'starting') sdk.disconnect(); },
        }).catch(reportError);

        await vi.advanceTimersByTimeAsync(0);

        expect(reportError).toHaveBeenCalledWith(channelError);
        expect(channel.sent).toEqual([]);
    });

    it.each([
        { closeOn: 'starting', sentTypes: [] },
        { closeOn: 'uploaded', sentTypes: ['upload_move_start', 'upload_move_chunk', 'upload_move_finish'] },
        { closeOn: 'audio-starting', sentTypes: ['upload_move_start', 'upload_move_chunk', 'upload_move_finish'] },
    ])('rejects promptly if the channel closes at $closeOn', async ({ closeOn, sentTypes }) => {
        const { sdk, channel } = makeInstance();
        const reportError = vi.fn();
        const audioBlob = new Blob([], { type: 'audio/wav' });
        audioBlob.arrayBuffer = async () => new ArrayBuffer(1);
        void sdk.playMove(motion, {
            encoding: 'json',
            audioBlob: closeOn === 'audio-starting' ? audioBlob : null,
            onProgress: ({ phase }) => { if (phase === closeOn) channel.close(); },
        }).catch(reportError);

        await vi.advanceTimersByTimeAsync(0);

        expect(reportError).toHaveBeenCalledWith(channelError);
        expect(channel.sent.map(({ type }) => type)).toEqual(sentTypes);
        expect(vi.getTimerCount()).toBe(0);
    });

    it('does not resume an upload on a replacement channel after backpressure', async () => {
        const { sdk, internals, channel } = makeInstance();
        channel.bufferedAmount = UPLOAD_BUFFERED_HIGH_WATER + 1;
        const reportError = vi.fn();
        void sdk.playMove(motion, { encoding: 'json' }).catch(reportError);
        expect(channel.sent.map(({ type }) => type)).toEqual(['upload_move_start']);

        channel.close();
        const replacement = new FakeDataChannel();
        internals._dc = replacement;
        await vi.advanceTimersByTimeAsync(30);

        expect(reportError).toHaveBeenCalledWith(channelError);
        expect(replacement.sent).toEqual([]);
        expect(sdk.cancelMove()).toBe(false);
    });

    it('completes playback when the original channel stays open', async () => {
        const { sdk, internals, channel } = makeInstance();
        const playback = sdk.playMove(motion, { encoding: 'json' });
        expect(channel.sent.map(({ type }) => type)).toEqual([
            'upload_move_start', 'upload_move_chunk', 'upload_move_finish', 'play_uploaded_move',
        ]);
        const uploadId = channel.sent[0]?.upload_id;
        const reply = { type: 'play_uploaded_move', upload_id: uploadId };
        internals._handleRobotMessage({ ...reply, started: true, duration_s: 1 });
        await vi.advanceTimersByTimeAsync(0);
        internals._handleRobotMessage({ ...reply, finished: true });

        await expect(playback).resolves.toMatchObject({ finished: true });
        expect(sdk.cancelMove()).toBe(false);
    });
});
