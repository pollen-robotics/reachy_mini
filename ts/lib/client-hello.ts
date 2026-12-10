/**
 * Which JS app this page is, for the robot's anonymous telemetry.
 *
 * Docker Spaces can expose `window.huggingface.variables.SPACE_ID`; static
 * Spaces get no such variable, so their id is looked up from the page's
 * `<subdomain>.static.hf.space` host. The id is only sent when the Hub
 * confirms the Space is public; anything else (private, missing, offline)
 * is sent as `private`, so a private Space's name never leaves the page.
 */

const PUBLIC_CHECK_TIMEOUT_MS = 5000;
const HUB_API = 'https://huggingface.co/api/spaces';

let cached: Promise<string | undefined> | null = null;

function spaceIdFromPage(): string | undefined {
    const id = (globalThis as { huggingface?: { variables?: { SPACE_ID?: unknown } } })
        .huggingface?.variables?.SPACE_ID;
    return typeof id === 'string' && id.includes('/') ? id : undefined;
}

/** `owner-name` from `owner-name.hf.space` / `owner-name.static.hf.space`. */
function spaceSubdomain(): string | undefined {
    const host = (globalThis as { location?: { hostname?: unknown } }).location?.hostname;
    if (typeof host !== 'string') return undefined;
    return /^([a-z0-9-]+)\.(?:static\.)?hf\.space$/.exec(host)?.[1];
}

/** `id` (or the id the Hub returns) if the Space at `url` is public, else `private`. */
async function check(url: string, id?: string): Promise<string> {
    try {
        const res = await fetch(url, {
            credentials: 'omit',
            signal: AbortSignal.timeout(PUBLIC_CHECK_TIMEOUT_MS),
        });
        if (!res.ok) return 'private';
        const info = (await res.json()) as { id?: unknown; private?: unknown };
        const found = id ?? info.id;
        return info.private === false && typeof found === 'string' && found.includes('/')
            ? found
            : 'private';
    } catch {
        return 'private';
    }
}

/**
 * The page's public Space id, `private`, or `undefined` when the page isn't
 * a Space (local dev, self-hosted). Checked once per page.
 */
export function resolvePublicSpaceId(): Promise<string | undefined> {
    if (!cached) {
        const id = spaceIdFromPage();
        const sub = id ? undefined : spaceSubdomain();
        if (id) {
            cached = check(`${HUB_API}/${id.split('/').map(encodeURIComponent).join('/')}`, id);
        } else if (sub) {
            cached = check(`${HUB_API}/by-subdomain/${sub}`);
        } else {
            cached = Promise.resolve(undefined);
        }
    }
    return cached;
}

/** Test hook: forget the cached answer. */
export function resetPublicSpaceIdCache(): void {
    cached = null;
}
