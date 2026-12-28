/**
 * npm entry point for the `./host` subpath.
 *
 *   import { mountHost, connectToHost } from '@pollen-robotics/reachy-mini-sdk/host';
 *
 * works for IDE autocomplete and for app authors who prefer the
 * package directly over the CDN `host/auto` bundle.
 *
 * Importing this module also auto-installs the SDK constructor on
 * `window.ReachyMini` (when unset) and dispatches the
 * `reachymini:ready` event the host's wait loops listen for.
 * Apps consuming the host via npm therefore no longer need a
 * separate jsdelivr `<script type="module">` to expose the SDK
 * on the global — installing this package is enough.
 */

import { ReachyMini } from '@pollen-robotics/reachy-mini-sdk';

if (typeof window !== 'undefined' && !window.ReachyMini) {
  window.ReachyMini = ReachyMini;
  window.dispatchEvent(new Event('reachymini:ready'));
}

export { ReachyHost } from './ReachyHost.js';
export type { ReachyHostProps } from './ReachyHost.js';

export { mountHost } from './mountHost.js';
export type { MountHostOptions, MountedHost } from './mountHost.js';

export { connectToHost, connectToHostCredsOnly } from './embed/index.js';
export type {
  ConnectedHandle,
  ConnectToHostOptions,
  CredsOnlyHandle,
} from './embed/index.js';

// Protocol types (useful for app authors implementing custom
// flows or unit-testing their dispatcher).
export type {
  AppConnectingStep,
  AppPhase,
  ConfigPayload,
  CredsBundle,
  EmbedToHostMsg,
  HostToEmbedMsg,
  LeavingReason,
  ThemeMode,
} from './lib/protocol.js';
export {
  PROTOCOL_VERSION,
  decodeCredsFromHash,
  encodeCredsToHash,
  isProtocolMessage,
} from './lib/protocol.js';

// SDK types (re-export so app authors can write
// `import type { ReachyMiniInstance } from '@pollen-robotics/reachy-mini-sdk/host'`.
export type {
  ReachyMiniInstance,
  ReachyMiniOptions,
  ReachyMiniConstructor,
  RobotInfo,
} from './lib/sdk-types.js';
