import { describe, expect, it } from 'vitest';

import { lanAppUrl } from './lanApp';

describe('a page the robot served skips the shell', () => {
  it("goes to the app's own page, keeping this page's parameters", () => {
    const here = 'http://192.168.1.95:8100/?config=e30&theme=dark';
    expect(lanAppUrl('/?embedded=1', here)).toBe(
      'http://192.168.1.95:8100/?embedded=1&config=e30&theme=dark',
    );
    // The embed path's own parameters win.
    expect(lanAppUrl('/app.html?embedded=1&theme=light', here)).toBe(
      'http://192.168.1.95:8100/app.html?embedded=1&theme=light&config=e30',
    );
  });
});
