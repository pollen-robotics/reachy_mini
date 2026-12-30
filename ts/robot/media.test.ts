/**
 * ctx.media helpers: binary framing shared with the daemon, and the audio
 * conversion between what a module has and what the robot plays/records.
 *
 * The properties that must hold:
 *   - a framed message decodes to the same header and payload;
 *   - converting audio chunk by chunk gives the same samples as converting
 *     it at once (no clicks or drift at chunk boundaries);
 *   - channel mixing keeps a mono signal intact both ways.
 */
import { afterEach, describe, expect, it, vi } from 'vitest';

import { AudioConverter, RobotMediaLink, packMedia, unpackMedia } from './media.js';

describe('media framing', () => {
    it('round-trips a header and a payload', () => {
        const payload = new Uint8Array([1, 2, 3, 250]);
        const packed = packMedia({ type: 'speaker', n: 4 }, payload);
        const { header, payload: out } = unpackMedia(packed.buffer as ArrayBuffer);
        expect(header).toEqual({ type: 'speaker', n: 4 });
        expect(Array.from(out)).toEqual([1, 2, 3, 250]);
    });
});

const ramp = (n: number, channels = 1) =>
    Float32Array.from({ length: n * channels }, (_, i) => Math.floor(i / channels) / n);

describe('AudioConverter', () => {
    it('passes audio through when the formats match', () => {
        const input = ramp(10);
        const out = new AudioConverter({ rate: 16000, channels: 1 }, { rate: 16000, channels: 1 }).push(input);
        expect(out).toBe(input);
    });

    it('mixes stereo to mono and back without changing a mono signal', () => {
        const mono = ramp(8);
        const stereo = new AudioConverter({ rate: 16000, channels: 1 }, { rate: 16000, channels: 2 }).push(mono);
        expect(stereo).toHaveLength(16);
        expect(stereo[2]).toBe(mono[1]);
        expect(stereo[3]).toBe(mono[1]);
        const back = new AudioConverter({ rate: 16000, channels: 2 }, { rate: 16000, channels: 1 }).push(stereo);
        expect(Array.from(back)).toEqual(Array.from(mono));
    });

    it.each([
        [24000, 16000],
        [16000, 24000],
        [44100, 16000],
    ])('resamples %i -> %i the same in chunks as at once', (from, to) => {
        const input = Float32Array.from({ length: 4800 }, (_, i) => Math.sin(i / 7));
        const whole = new AudioConverter({ rate: from, channels: 1 }, { rate: to, channels: 1 }).push(input);
        const chunked = new AudioConverter({ rate: from, channels: 1 }, { rate: to, channels: 1 });
        const parts: number[] = [];
        for (let i = 0; i < input.length; i += 333) parts.push(...chunked.push(input.subarray(i, i + 333)));
        expect(parts.length).toBe(whole.length);
        for (let i = 0; i < whole.length; i++) expect(parts[i]).toBeCloseTo(whole[i]!, 6);
        // About as many samples as the rate change says.
        expect(Math.abs(whole.length - (input.length * to) / from)).toBeLessThanOrEqual(2);
    });
});

/** The daemon's /media end: says hello, answers every request with ok. */
class FakeSocket {
    static opened: FakeSocket[] = [];
    readonly sent: (string | Uint8Array)[] = [];
    binaryType = '';
    onmessage: ((ev: { data: unknown }) => void) | null = null;
    onclose: (() => void) | null = null;

    constructor(readonly url: string) {
        FakeSocket.opened.push(this);
        const format = { rate: 16000, channels: 2 };
        setTimeout(() =>
            this.onmessage?.({ data: JSON.stringify({ type: 'hello', grants: ['microphone'], mic: format, speaker: format }) }),
        );
    }

    send(data: string | Uint8Array): void {
        this.sent.push(data);
        if (typeof data === 'string') {
            const { id } = JSON.parse(data) as { id: number };
            setTimeout(() => this.onmessage?.({ data: JSON.stringify({ id, ok: true }) }));
        }
    }

    close(): void {
        this.onclose?.();
    }

    /** What was sent, as `speaker:<samples>` or the request's type. */
    get log(): string[] {
        return this.sent.map((m) => {
            if (typeof m === 'string') return (JSON.parse(m) as { type: string }).type;
            return `speaker:${unpackMedia(m.slice().buffer as ArrayBuffer).payload.length / 4}`;
        });
    }
}

describe('RobotMediaLink', () => {
    const link = () => {
        FakeSocket.opened = [];
        vi.stubGlobal('WebSocket', FakeSocket);
        return new RobotMediaLink('ws://127.0.0.1:1/?token=t');
    };
    afterEach(() => vi.unstubAllGlobals());

    it('sends in call order: a clear() never overtakes the play() before it', async () => {
        const media = link();
        const played = media.speaker.play(new Float32Array(32));
        const cleared = media.speaker.clear();
        await Promise.all([played, cleared]);
        expect(FakeSocket.opened[0]!.log).toEqual(['speaker:32', 'speaker_clear']);
    });

    it('sends long audio in messages of at most a second', async () => {
        const media = link();
        await media.speaker.play(new Float32Array(2.5 * 16000 * 2));
        expect(FakeSocket.opened[0]!.log).toEqual(['speaker:32000', 'speaker:32000', 'speaker:16000']);
    });

    it('drops the mic listeners when the link closes; a new listen() turns the mic on again', async () => {
        const media = link();
        const error = vi.spyOn(console, 'error').mockImplementation(() => {});
        await media.mic.listen(() => {});
        FakeSocket.opened[0]!.close();
        expect(error).toHaveBeenCalledWith(expect.stringContaining('microphone stopped'));
        await media.mic.listen(() => {});
        expect(FakeSocket.opened).toHaveLength(2);
        expect(FakeSocket.opened[1]!.log).toEqual(['mic']);
    });
});
