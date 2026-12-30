/**
 * Vite plugin for Reachy Mini JS apps: makes the built app installable on a robot.
 *
 * After `vite build`, it lists every file of the built page (path, size,
 * SHA-256) in `dist/reachy_mini.json`, under `site`. Installing the app on a
 * robot downloads exactly these files, checks each one against its hash, and
 * serves them from the robot itself: the page then opens from any browser on
 * the robot's network, with no internet, no Hugging Face account and no
 * mobile app.
 *
 * ```ts
 * // vite.config.ts
 * import { reachyMiniSite } from '@pollen-robotics/reachy-mini-sdk/vite';
 * export default defineConfig({ plugins: [reachyMiniSite()] });
 * ```
 *
 * The rest of `reachy_mini.json` (the `robot` section, from
 * `public/reachy_mini.json`) is kept as is; the robot module it names is not
 * part of the page. Without one, the manifest is created.
 */

import { createHash } from 'node:crypto';
import { copyFile, readFile, readdir, writeFile } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import type { Plugin } from 'vite';

export const MANIFEST_FILE = 'reachy_mini.json';
export const SITE_INDEX = 'index.html';

// The robot's own rules (reachy_mini/apps/js_manifest.py): a page it would
// refuse fails the build, not the install.
const SITE_PATH_RE =
    /^(?!\/)(?!.*(?:^|\/)\.)(?!.*\/\/)(?!.*\/$)[A-Za-z0-9._~@+-][A-Za-z0-9._~@+/-]{0,299}$/;
const MAX_SITE_FILES = 2000;
const MAX_SITE_BYTES = 64 * 1024 * 1024;
const DEFAULT_ROBOT_ENTRY = 'robot.js';
// Hugging Face injects a script and meta tags into every HTML file a Space
// serves, so the robot could never check it: each one gets an untouched copy
// under this suffix, which the manifest names as its `source`.
const RAW_SUFFIX = '.raw';

/** One file of the built page, as the manifest lists it. */
export interface SiteFile {
    path: string;
    sha256: string;
    size: number;
    /** Where the install downloads it from, when not `path` (HTML). */
    source?: string;
}

/**
 * List the files of the page built in `outDir`, by path, leaving out
 * `exclude` and hidden files (`.vite/manifest.json` and the like).
 */
export async function listSite(
    outDir: string,
    exclude: Iterable<string> = [],
): Promise<SiteFile[]> {
    const skip = new Set(exclude);
    const files: SiteFile[] = [];
    let total = 0;

    async function walk(dir: string, prefix: string): Promise<void> {
        for (const entry of await readdir(dir, { withFileTypes: true })) {
            if (entry.name.startsWith('.')) continue;
            const path = prefix + entry.name;
            if (entry.isDirectory()) {
                await walk(join(dir, entry.name), `${path}/`);
                continue;
            }
            if (!entry.isFile() || skip.has(path) || path.endsWith(`.html${RAW_SUFFIX}`)) continue;
            if (!SITE_PATH_RE.test(path)) {
                throw new Error(
                    `reachy-mini-site: the robot can't serve ${JSON.stringify(path)}: ` +
                        'use letters, digits and ._~@+- in file names',
                );
            }
            const data = await readFile(join(dir, entry.name));
            total += data.length;
            files.push({
                path,
                sha256: createHash('sha256').update(data).digest('hex'),
                size: data.length,
            });
        }
    }

    await walk(outDir, '');
    files.sort((a, b) => (a.path < b.path ? -1 : a.path > b.path ? 1 : 0));
    if (!files.some((f) => f.path === SITE_INDEX)) {
        throw new Error(`reachy-mini-site: no ${SITE_INDEX} in ${outDir}`);
    }
    if (files.length > MAX_SITE_FILES) {
        throw new Error(`reachy-mini-site: more than ${MAX_SITE_FILES} files in ${outDir}`);
    }
    if (total > MAX_SITE_BYTES) {
        throw new Error(
            `reachy-mini-site: the page is larger than ${MAX_SITE_BYTES / 2 ** 20} MB`,
        );
    }
    return files;
}

/**
 * Write the `site` section of `outDir/reachy_mini.json` (creating the file if
 * the app has none) and return the whole manifest.
 */
export async function writeSiteManifest(outDir: string): Promise<Record<string, unknown>> {
    const manifestPath = join(outDir, MANIFEST_FILE);
    let doc: Record<string, unknown> = { manifest_version: 1 };
    try {
        const parsed: unknown = JSON.parse(await readFile(manifestPath, 'utf8'));
        if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) {
            throw new Error(`reachy-mini-site: ${MANIFEST_FILE} must be a JSON object`);
        }
        doc = parsed as Record<string, unknown>;
    } catch (e) {
        if ((e as NodeJS.ErrnoException).code !== 'ENOENT') throw e;
    }
    const exclude = [MANIFEST_FILE];
    const robot = doc.robot;
    if (typeof robot === 'object' && robot !== null) {
        const entry = (robot as { entry?: unknown }).entry;
        // The robot module runs on the robot, it is not part of the page.
        exclude.push((typeof entry === 'string' ? entry : DEFAULT_ROBOT_ENTRY).replace(/^\.\//, ''));
    }
    const files = await listSite(outDir, exclude);
    for (const file of files) {
        if (!file.path.endsWith('.html')) continue;
        file.source = file.path + RAW_SUFFIX;
        await copyFile(join(outDir, file.path), join(outDir, file.source));
    }
    const manifest = { ...doc, site: { files } };
    await writeFile(manifestPath, `${JSON.stringify(manifest, null, 2)}\n`);
    return manifest;
}

/** The Vite plugin: lists the built page in `reachy_mini.json` after each build. */
export function reachyMiniSite(): Plugin {
    let outDir = '';
    let info: (msg: string) => void = () => {};
    let skip = false;
    let written = false;
    return {
        name: 'reachy-mini-site',
        apply: 'build',
        configResolved(config) {
            outDir = resolve(config.root, config.build.outDir);
            info = (msg) => config.logger.info(msg);
            // A server-side build is not the page.
            skip = Boolean(config.build.ssr);
        },
        writeBundle() {
            written = true;
        },
        // Last, and alone: other plugins (a service worker, say) write files
        // in their own closeBundle.
        closeBundle: {
            order: 'post',
            sequential: true,
            async handler() {
                // Also called when the build failed: leave that error alone.
                if (skip || !written) return;
                written = false;
                const manifest = await writeSiteManifest(outDir);
                const files = (manifest.site as { files: SiteFile[] }).files;
                const bytes = files.reduce((n, f) => n + f.size, 0);
                info(
                    `reachy-mini-site: ${MANIFEST_FILE} lists ${files.length} files ` +
                        `(${(bytes / 1024).toFixed(0)} kB) to install on the robot`,
                );
            },
        },
    };
}
