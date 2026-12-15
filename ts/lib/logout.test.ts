/**
 * `logout()` must forget the in-memory token, not only the stored one:
 * otherwise `isAuthenticated` stays true and the next `autoConnect()` runs
 * as the user who just signed out. `disconnect()` keeps the user signed in.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { ReachyMini } from './reachy-mini.js';
import { writeStoredToken } from './token-store.js';

const fetchMock = vi.fn(async (_url: string, _init?: RequestInit) => new Response('{}'));

async function signedIn(): Promise<ReachyMini> {
    writeStoredToken({
        token: 'alice-token',
        username: 'alice',
        expires: new Date(Date.now() + 3_600_000).toISOString(),
    });
    const r = new ReachyMini();
    await r.authenticate();
    expect(r.isAuthenticated).toBe(true);
    return r;
}

beforeEach(() => {
    vi.stubGlobal('fetch', fetchMock);
});

afterEach(() => {
    vi.unstubAllGlobals();
    fetchMock.mockClear();
    sessionStorage.clear();
});

describe('logout', () => {
    it('signs out before listeners hear about the disconnect', async () => {
        const r = await signedIn();
        const seen: boolean[] = [];
        r.addEventListener('disconnected', () => seen.push(r.isAuthenticated));

        r.logout();

        expect(seen).toEqual([false]);
        expect(r.isAuthenticated).toBe(false);
    });

    it('does not let autoConnect() reuse the old token', async () => {
        const r = await signedIn();
        r.logout();

        await expect(r.autoConnect()).rejects.toThrow('Not authenticated');
        expect(fetchMock).not.toHaveBeenCalled();
    });

    it('still ends a live session with the token', async () => {
        const r = await signedIn();
        (r as unknown as { _sessionId: string })._sessionId = 's1';

        r.logout();

        expect(fetchMock).toHaveBeenCalledOnce();
        const init = fetchMock.mock.calls[0]![1]!;
        expect(init.headers).toMatchObject({ Authorization: 'Bearer alice-token' });
        expect(JSON.parse(init.body as string)).toMatchObject({ type: 'endSession', sessionId: 's1' });
    });
});

describe('disconnect', () => {
    it('keeps the user signed in', async () => {
        const r = await signedIn();
        r.disconnect();
        expect(r.isAuthenticated).toBe(true);
    });
});
