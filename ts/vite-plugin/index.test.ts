// @vitest-environment node
import { createHash } from 'node:crypto';
import { mkdir, mkdtemp, readFile, realpath, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { build } from 'vite';
import { afterEach, describe, expect, it } from 'vitest';

import { listSite, reachyMiniSite, writeSiteManifest, type SiteFile } from './index.js';

const dirs: string[] = [];

async function tempDir(): Promise<string> {
    // Real path: vite refuses a root reached through a symlink (macOS /var).
    const dir = await realpath(await mkdtemp(join(tmpdir(), 'reachy-site-')));
    dirs.push(dir);
    return dir;
}

async function put(root: string, path: string, body: string): Promise<void> {
    const full = join(root, path);
    await mkdir(join(full, '..'), { recursive: true });
    await writeFile(full, body);
}

const sha = (body: string | Buffer) => createHash('sha256').update(body).digest('hex');

afterEach(async () => {
    await Promise.all(dirs.splice(0).map((d) => rm(d, { recursive: true, force: true })));
});

describe('the page a robot installs', () => {
    it('lists every file by path, with its size and hash', async () => {
        const dir = await tempDir();
        await put(dir, 'index.html', '<!doctype html>');
        await put(dir, 'assets/app-1.js', 'let a');
        await put(dir, '.vite/manifest.json', '{}');

        expect(await listSite(dir)).toEqual([
            { path: 'assets/app-1.js', sha256: sha('let a'), size: 5 },
            { path: 'index.html', sha256: sha('<!doctype html>'), size: 15 },
        ]);
    });

    it('fails the build for a page the robot would refuse', async () => {
        const dir = await tempDir();
        await put(dir, 'assets/app.js', '');
        await expect(listSite(dir)).rejects.toThrow('no index.html');
        await put(dir, 'index.html', '');
        await put(dir, 'my file.png', '');
        await expect(listSite(dir)).rejects.toThrow('my file.png');
    });

    it('keeps the robot section and leaves the robot module out', async () => {
        const dir = await tempDir();
        await put(dir, 'index.html', 'i');
        await put(dir, 'bot/robot.js', 'export default {}');
        const robot = { entry: './bot/robot.js', lifetime: 'resident' };
        await put(dir, 'reachy_mini.json', JSON.stringify({ manifest_version: 1, robot }));

        const manifest = await writeSiteManifest(dir);

        expect(manifest).toEqual({
            manifest_version: 1,
            robot,
            site: {
                files: [{ path: 'index.html', sha256: sha('i'), size: 1, source: 'index.html.raw' }],
            },
        });
        // What HF serves of index.html is altered: the robot fetches this copy.
        expect(await readFile(join(dir, 'index.html.raw'), 'utf8')).toBe('i');
        expect(JSON.parse(await readFile(join(dir, 'reachy_mini.json'), 'utf8'))).toEqual(
            manifest,
        );
    });

    it('creates the manifest of a page-only app', async () => {
        const dir = await tempDir();
        await put(dir, 'index.html', 'i');
        expect(await writeSiteManifest(dir)).toEqual({
            manifest_version: 1,
            site: {
                files: [{ path: 'index.html', sha256: sha('i'), size: 1, source: 'index.html.raw' }],
            },
        });
        // A second run (vite build --watch, no emptyOutDir) lists the same page.
        expect((await writeSiteManifest(dir)).site).toEqual({
            files: [{ path: 'index.html', sha256: sha('i'), size: 1, source: 'index.html.raw' }],
        });
    });

    it('runs after a real vite build', async () => {
        const root = await tempDir();
        await put(root, 'index.html', '<!doctype html><script type="module" src="/main.js"></script>');
        await put(root, 'main.js', 'document.title = "hi";');
        await put(root, 'public/robot.js', 'export default {}');
        await put(root, 'public/reachy_mini.json', '{"manifest_version": 1, "robot": {}}');

        await build({ root, logLevel: 'error', configFile: false, plugins: [reachyMiniSite()] });

        const out = join(root, 'dist');
        const manifest = JSON.parse(await readFile(join(out, 'reachy_mini.json'), 'utf8'));
        const files = manifest.site.files as SiteFile[];
        expect(files.map((f) => f.path)).toEqual([
            expect.stringMatching(/^assets\/index-[\w-]+\.js$/),
            'index.html',
        ]);
        for (const f of files) {
            const data = await readFile(join(out, f.source ?? f.path));
            expect([f.size, f.sha256]).toEqual([data.length, sha(data)]);
        }
        expect(manifest.robot).toEqual({});
    });

    it("leaves a failed build's own error alone", async () => {
        const root = await tempDir();
        await put(root, 'index.html', '<!doctype html><script type="module" src="/main.js"></script>');
        await put(root, 'main.js', 'import "./missing.js";');

        const error = await build({
            root,
            logLevel: 'silent',
            configFile: false,
            plugins: [reachyMiniSite()],
        }).catch((e: Error) => e);

        expect(String(error)).toContain('missing.js');
    });
});
