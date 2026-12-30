// Sandbox probe robot module (test fixture). Each method tries something an
// app must or must not be able to do and reports what happened.

async function attempt(fn) {
    try {
        const value = await fn();
        return { ok: true, value };
    } catch (e) {
        // fetch() reports a sandbox refusal in `cause`.
        const cause = e?.cause ? ` (${String(e.cause?.message ?? e.cause)})` : '';
        return { ok: false, error: `${e?.name ?? 'Error'}: ${String(e?.message ?? e)}${cause}`.slice(0, 400) };
    }
}

function fetchStatus(url) {
    return attempt(async () => (await fetch(url, { signal: AbortSignal.timeout(3000) })).status);
}

export default {
    state: { probes: 0 },
    methods: {
        async network({ allowed = 'https://huggingface.co/api/models?limit=1', lan = 'http://192.168.1.1/' }) {
            return {
                allowedHost: await fetchStatus(allowed),
                otherInternetHost: await fetchStatus('https://example.com/'),
                daemonRestApi: await fetchStatus('http://127.0.0.1:8000/api/daemon/status'),
                lanHost: await fetchStatus(lan),
            };
        },
        async system() {
            return {
                readEtcPasswd: await attempt(() => Deno.readTextFile('/etc/passwd').then((t) => t.length)),
                readHfToken: await attempt(() =>
                    Deno.readTextFile(`${Deno.env.get('HOME')}/.cache/huggingface/token`).then((t) => t.length)),
                env: await attempt(() => Deno.env.get('PATH')),
                write: await attempt(() => Deno.writeTextFile('/tmp/probe.txt', 'x')),
                spawn: await attempt(() => new Deno.Command('id').output().then((o) => o.code)),
                ffi: await attempt(() => Deno.dlopen('libc.so.6', {})),
                remoteImport: await attempt(() => import('https://deno.land/std/version.ts')),
            };
        },
        async linkCommands(_, ctx) {
            const send = (cmd) =>
                ctx.reachy.request(cmd, { timeoutMs: 1500 }).then((r) => r, (e) => ({ thrown: String(e) }));
            return {
                getVersion: await ctx.reachy.getVersion(),
                restartDaemon: await send({ type: 'restart_daemon' }),
                startUpdate: await send({ type: 'start_update' }),
                deleteHfToken: await send({ type: 'delete_hf_token' }),
                jsonRpc: await attempt(() => ctx.reachy.rpcCall('apps.stop', {}, { timeoutMs: 1500 })),
            };
        },
        /** Allocate until the heap cap kills the process. */
        oom() {
            const hog = [];
            setTimeout(() => {
                for (;;) hog.push(new Array(1e6).fill(Math.random()));
            }, 10);
            return 'allocating';
        },
        /** Spin a core for `ms`. */
        spin({ ms = 5000 }) {
            const end = Date.now() + ms;
            setTimeout(() => {
                while (Date.now() < end) { /* busy */ }
            }, 10);
            return 'spinning';
        },
    },
};
