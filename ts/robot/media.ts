/**
 * The robot's camera, microphone and speaker, for robot modules (`ctx.media`).
 *
 * In a browser, camera and audio arrive as WebRTC tracks. On the robot, the
 * daemon opens them the way it does for a Python app (same camera reader, same
 * echo-cancelled mic, same speaker path with head wobbling) and streams them
 * over the app link's `/media` endpoint (see `reachy_mini/daemon/app_link.py`).
 * The camera and the microphone need the manifest to declare them
 * (`"media": ["camera", "microphone"]`); the speaker needs nothing.
 *
 * Audio is float32, interleaved. The robot has its own rate and channel count
 * (`formats()`); pass the format you have or want and the conversion is done
 * here (channel mixing, linear resampling).
 */

export interface AudioFormat {
    /** Samples per second, per channel. */
    rate: number;
    channels: number;
}

export interface FrameOptions {
    /** Scale down to this width, keeping the aspect ratio. Default: full size. */
    width?: number;
    /** `jpeg` (default) or `rgb`: raw 8-bit RGB, row by row. */
    format?: 'jpeg' | 'rgb';
    /** JPEG quality, 1 to 100. Default 80. */
    quality?: number;
}

export interface CameraFrame {
    data: Uint8Array;
    width: number;
    height: number;
    format: 'jpeg' | 'rgb';
    /** When the daemon read it, in ms since the epoch. */
    timestamp: number;
}

export interface RobotMedia {
    /** The robot's own audio formats. */
    formats(): Promise<{ mic: AudioFormat; speaker: AudioFormat }>;
    camera: {
        /** The latest camera frame. Needs `"camera"` in the manifest's `media`. */
        frame(opts?: FrameOptions): Promise<CameraFrame>;
    };
    mic: {
        /**
         * Receive the microphone, converted to `format` (default: the mic's
         * own). Needs `"microphone"` in the manifest's `media`. Resolves with
         * a function that stops this listener.
         */
        listen(
            onSamples: (samples: Float32Array) => void,
            format?: Partial<AudioFormat>,
        ): Promise<() => Promise<void>>;
    };
    speaker: {
        /** Queue samples on the speaker; `format` is what they are (default: the speaker's). */
        play(samples: Float32Array, format?: Partial<AudioFormat>): Promise<void>;
        /** Drop everything queued (barge-in). */
        clear(): Promise<void>;
        /** Move the head with what is played, as a person does when speaking. */
        wobble(on: boolean): Promise<void>;
    };
}

interface Hello {
    type: 'hello';
    grants: string[];
    mic?: AudioFormat;
    speaker?: AudioFormat;
    error?: string;
}

interface Pending {
    resolve(value: Record<string, unknown>): void;
    reject(error: Error): void;
}

/** Binary media message: u32 LE header length, JSON header, payload. */
export function packMedia(header: Record<string, unknown>, payload?: Uint8Array): Uint8Array {
    const head = new TextEncoder().encode(JSON.stringify(header));
    const out = new Uint8Array(4 + head.length + (payload?.length ?? 0));
    new DataView(out.buffer).setUint32(0, head.length, true);
    out.set(head, 4);
    if (payload) out.set(payload, 4 + head.length);
    return out;
}

export function unpackMedia(message: ArrayBuffer): { header: Record<string, unknown>; payload: Uint8Array } {
    const view = new DataView(message);
    const size = view.getUint32(0, true);
    const header = JSON.parse(new TextDecoder().decode(new Uint8Array(message, 4, size)));
    return { header, payload: new Uint8Array(message, 4 + size) };
}

/**
 * Streaming audio format conversion: channel mixing, then linear resampling
 * that carries its position across chunks (no clicks at chunk boundaries).
 */
export class AudioConverter {
    private pos = 0;
    private carry: Float32Array | null = null;

    constructor(
        readonly from: AudioFormat,
        readonly to: AudioFormat,
    ) {}

    push(input: Float32Array): Float32Array {
        const mixed = mixChannels(input, this.from.channels, this.to.channels);
        if (this.from.rate === this.to.rate) return mixed;
        const ch = this.to.channels;
        const frames = mixed.length / ch;
        if (frames === 0) return new Float32Array(0);
        const step = this.from.rate / this.to.rate;
        // Input frame i is mixed[i], frame -1 the previous chunk's last one.
        const at = (i: number, c: number): number =>
            (i < 0 ? (this.carry ?? mixed)[c] : mixed[i * ch + c]) ?? 0;
        const out: number[] = [];
        let p = this.carry ? this.pos : Math.max(this.pos, 0);
        while (p <= frames - 1) {
            const i0 = Math.floor(p);
            const frac = p - i0;
            for (let c = 0; c < ch; c++) {
                const a = at(i0, c);
                const b = i0 + 1 <= frames - 1 ? at(i0 + 1, c) : a;
                out.push(a + (b - a) * frac);
            }
            p += step;
        }
        this.pos = p - frames;
        this.carry = mixed.slice((frames - 1) * ch, frames * ch);
        return Float32Array.from(out);
    }
}

function mixChannels(input: Float32Array, from: number, to: number): Float32Array {
    if (from === to) return input;
    const frames = Math.floor(input.length / from);
    const out = new Float32Array(frames * to);
    for (let f = 0; f < frames; f++) {
        let sum = 0;
        for (let c = 0; c < from; c++) sum += input[f * from + c] ?? 0;
        const mean = sum / from;
        for (let c = 0; c < to; c++) {
            // Same channel when both have it, else the mean of the input.
            out[f * to + c] = c < from && from > 1 && to > 1 ? (input[f * from + c] ?? 0) : mean;
        }
    }
    return out;
}

/** `ctx.media`: one `/media` connection per module, opened on first use. */
export class RobotMediaLink implements RobotMedia {
    private ws: WebSocket | null = null;
    private hello: Promise<Hello> | null = null;
    private nextId = 1;
    private readonly pending = new Map<number, Pending>();
    private readonly listeners = new Set<(samples: Float32Array) => void>();
    private closed = false;
    // Every send goes through this chain, in call order: a clear() never
    // overtakes the play() called before it.
    private tail: Promise<unknown> = Promise.resolve();

    constructor(private readonly linkUrl: string) {}

    readonly camera = {
        frame: async (opts: FrameOptions = {}): Promise<CameraFrame> => {
            const reply = await this.request({
                type: 'frame',
                width: opts.width,
                format: opts.format ?? 'jpeg',
                quality: opts.quality ?? 80,
            });
            return {
                data: reply.data as Uint8Array,
                width: reply.width as number,
                height: reply.height as number,
                format: reply.format as 'jpeg' | 'rgb',
                timestamp: (reply.ts as number) * 1000,
            };
        },
    };

    readonly mic = {
        listen: async (
            onSamples: (samples: Float32Array) => void,
            format: Partial<AudioFormat> = {},
        ): Promise<() => Promise<void>> => {
            const { mic } = await this.formats();
            const converter = new AudioConverter(mic, { ...mic, ...format });
            const listener = (samples: Float32Array) => onSamples(converter.push(samples));
            this.listeners.add(listener);
            if (this.listeners.size === 1) {
                try {
                    await this.request({ type: 'mic', on: true });
                } catch (e) {
                    this.listeners.delete(listener);
                    throw e;
                }
            }
            return async () => {
                if (!this.listeners.delete(listener) || this.listeners.size > 0) return;
                await this.request({ type: 'mic', on: false });
            };
        },
    };

    private speakerConverter: AudioConverter | null = null;

    readonly speaker = {
        play: (samples: Float32Array, format: Partial<AudioFormat> = {}): Promise<void> =>
            this.enqueue(async (ws) => {
                const { speaker } = await this.formats();
                const from = { ...speaker, ...format };
                const c = this.speakerConverter;
                if (!c || c.from.rate !== from.rate || c.from.channels !== from.channels) {
                    this.speakerConverter = new AudioConverter(from, speaker);
                }
                const out = this.speakerConverter!.push(samples);
                // At most a second per message: the link caps message size.
                const step = speaker.rate * speaker.channels;
                for (let i = 0; i < out.length; i += step) {
                    const part = out.subarray(i, i + step);
                    ws.send(packMedia({ type: 'speaker' }, new Uint8Array(part.buffer, part.byteOffset, part.byteLength)));
                }
            }),
        clear: async (): Promise<void> => {
            await this.request({ type: 'speaker_clear' });
        },
        wobble: async (on: boolean): Promise<void> => {
            await this.request({ type: 'wobble', on });
        },
    };

    async formats(): Promise<{ mic: AudioFormat; speaker: AudioFormat }> {
        const hello = await this.connect();
        if (!hello.mic || !hello.speaker) throw new Error(hello.error ?? 'the robot has no audio');
        return { mic: hello.mic, speaker: hello.speaker };
    }

    close(): void {
        this.closed = true;
        this.ws?.close();
        this.failAll(new Error('app stopped'));
    }

    // ── Connection ─────────────────────────────────────────────────────

    private async socket(): Promise<WebSocket> {
        await this.connect();
        if (!this.ws) throw new Error('media link closed');
        return this.ws;
    }

    private connect(): Promise<Hello> {
        if (this.closed) return Promise.reject(new Error('app stopped'));
        if (this.hello) return this.hello;
        const url = new URL(this.linkUrl);
        url.pathname = '/media';
        this.hello = new Promise<Hello>((resolve, reject) => {
            const ws = new WebSocket(url.href);
            ws.binaryType = 'arraybuffer';
            this.ws = ws;
            let greeted = false;
            ws.onmessage = (ev) => {
                if (typeof ev.data === 'string') {
                    const msg = JSON.parse(ev.data) as Record<string, unknown>;
                    if (msg.type === 'hello') {
                        greeted = true;
                        resolve(msg as unknown as Hello);
                    } else {
                        this.onReply(msg);
                    }
                } else {
                    this.onBinary(ev.data as ArrayBuffer);
                }
            };
            ws.onclose = () => {
                this.hello = null;
                this.ws = null;
                this.failAll(new Error('media link closed'));
                if (!greeted) reject(new Error('cannot open the media link'));
                if (this.listeners.size > 0 && !this.closed) {
                    // The robot no longer streams to them; a new listen() reopens.
                    this.listeners.clear();
                    console.error('Error: media link closed, the microphone stopped');
                }
            };
        });
        return this.hello;
    }

    private async request(body: Record<string, unknown>): Promise<Record<string, unknown>> {
        // Only the send is queued, not the wait for the reply.
        const { reply } = await this.enqueue((ws) => {
            const id = this.nextId++;
            const reply = new Promise<Record<string, unknown>>((resolve, reject) => {
                this.pending.set(id, { resolve, reject });
            });
            ws.send(JSON.stringify({ ...body, id }));
            return { reply };
        });
        return reply;
    }

    private enqueue<T>(send: (ws: WebSocket) => T | Promise<T>): Promise<T> {
        const run = this.tail.then(async () => send(await this.socket()));
        this.tail = run.catch(() => undefined);
        return run;
    }

    private onReply(msg: Record<string, unknown>): void {
        const waiter = typeof msg.id === 'number' ? this.pending.get(msg.id) : undefined;
        if (!waiter) {
            if (msg.error) console.error(`Error: media: ${msg.error}`);
            return;
        }
        this.pending.delete(msg.id as number);
        if (msg.error) waiter.reject(new Error(String(msg.error)));
        else waiter.resolve(msg);
    }

    private onBinary(message: ArrayBuffer): void {
        const { header, payload } = unpackMedia(message);
        if (header.type === 'mic') {
            // Copy: the payload may not be 4-byte aligned in the message.
            const samples = new Float32Array(payload.slice().buffer);
            for (const listener of this.listeners) listener(samples);
        } else if (header.type === 'frame') {
            this.onReply({ ...header, data: payload.slice() });
        }
    }

    private failAll(error: Error): void {
        for (const waiter of this.pending.values()) waiter.reject(error);
        this.pending.clear();
    }
}
