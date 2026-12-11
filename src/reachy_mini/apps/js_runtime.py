"""Run the robot-side part of JS apps in a sandboxed Deno process.

A JS app may ship a *robot module*: one pre-bundled ES module whose default
export comes from ``defineRobotApp()`` in the JS SDK. The daemon runs it with
Deno, which ships as a Python wheel (the ``deno`` package), so its version is
pinned with the daemon and no JS toolchain lives on the robot.

The robot never resolves dependencies: the bundle is self-contained, stored by
content hash, and run with ``--no-remote --no-npm``. Sandbox:

* network: the loopback app link (robot control) and the module's own RPC port,
  plus the internet hosts its manifest lists, on port 443 only; private address
  ranges are denied, so app code cannot reach the owner's LAN, even through a
  public name that resolves to a private address;
* filesystem: read access to the bundle only, no write;
* storage: ``localStorage`` (Deno caps it at 10 MB) in a directory of the
  app's own (``DENO_DIR``), under an origin of its own (``--location``), so
  apps never see each other's data;
* no subprocess, FFI, environment or system-info access;
* memory: a V8 heap cap and, on Linux, a data size limit (``RLIMIT_DATA``)
  that also counts what the heap cap leaves out (ArrayBuffers, wasm memory,
  workers): past it, allocations fail in the module, not on the robot. The
  kernel's OOM killer still picks the module before the daemon;
* CPU: on Linux the module runs at a lower priority (nice), so the daemon's
  control loop keeps the CPU it needs.
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import socket
import sys
import time
from pathlib import Path
from typing import Callable, Iterable, Optional

# The robot runtime (SDK + app host) the daemon hands to Deno, bundled from
# ts/robot/ by ts/scripts/build-robot-runtime.mjs.
RUNTIME_SCRIPT = Path(__file__).parent / "js" / "runtime.js"

# Largest bundle the robot accepts.
MAX_BUNDLE_BYTES = 8 * 1024 * 1024
# V8 old-space cap for app code, in MB.
DEFAULT_HEAP_MB = 192
# The data size a module may use beyond twice its heap cap, in MB. Deno itself
# takes part of it at start (reserved, not resident): about 300 MB on arm64
# (the robot) and 560 MB on x86-64, where V8 reserves a larger code range. A
# worker takes about as much again. Both leave about 200 MB beyond the start.
DATA_LIMIT_BASE_MB = 768 if platform.machine() == "x86_64" else 512
# Below the daemon's priority (0).
MODULE_NICE = 10

# Always denied: app code must not reach the owner's local network. Deno
# checks the resolved address too, so a public name pointing at a private
# address is refused as well. Deno 2.9 takes IPv4 ranges only; IPv6 ULA and
# link-local need an OS-level filter (systemd IPAddressDeny) on top.
PRIVATE_NETWORKS: tuple[str, ...] = (
    "10.0.0.0/8",
    "172.16.0.0/12",
    "192.168.0.0/16",
    "169.254.0.0/16",
    "100.64.0.0/10",
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
# A host label of the storage origin (InstalledJsApp.storage_key).
_STORAGE_KEY_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,200}$")
# host or host:port, no scheme, no path, no wildcard.
_HOST_RE = re.compile(r"^[A-Za-z0-9.-]+(:[0-9]{1,5})?$")


class JsRuntimeUnavailable(RuntimeError):
    """Raised when no Deno binary is available to run robot-side app code."""


def find_deno() -> str:
    """Return the Deno executable: the ``deno`` wheel first, then ``PATH``."""
    try:
        import deno

        path = deno.find_deno_bin()
        if path and os.path.exists(path):
            return str(path)
    except ImportError:
        pass
    path = shutil.which("deno")
    if path is None:
        raise JsRuntimeUnavailable(
            "Robot-side JS apps need Deno: install reachy_mini[js-apps]"
        )
    return path


def validate_sha256(sha256: str) -> str:
    """Return ``sha256`` lower-cased, or raise ``ValueError``."""
    value = sha256.lower()
    if not _SHA256_RE.match(value):
        raise ValueError("sha256 must be 64 hex characters")
    return value


def validate_hosts(hosts: Iterable[str]) -> list[str]:
    """Check the hosts an app asks to reach (``name`` or ``name:443``).

    The sandbox grants them on port 443 only. Loopback can't be denied by
    address (the app link is on it), so a public name that resolves to
    127.0.0.1 reaches the robot itself: on 443, where it serves nothing,
    rather than on the daemon's REST API or another app's port.
    """
    out = []
    for host in hosts:
        if not isinstance(host, str) or not _HOST_RE.match(host):
            raise ValueError(f"invalid host {host!r}")
        name, _, port = host.lower().partition(":")
        if name in ("localhost",) or name.endswith(".local") or _is_ip(name):
            raise ValueError(f"host {host!r} is not allowed (local or IP literal)")
        if port not in ("", "443"):
            raise ValueError(f"host {host!r} is not allowed (port 443 only)")
        out.append(host)
    return out


def _is_ip(name: str) -> bool:
    for family in (socket.AF_INET, socket.AF_INET6):
        try:
            socket.inet_pton(family, name)
            return True
        except OSError:
            continue
    return False


def free_loopback_port() -> int:
    """Return a currently free TCP port on 127.0.0.1."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def build_command(
    deno: str,
    bundle: Path,
    *,
    app_name: str,
    link_url: str,
    link_port: int,
    rpc_port: int,
    allow_hosts: Iterable[str] = (),
    heap_mb: Optional[int] = None,
    location: Optional[str] = None,
) -> list[str]:
    """Return the argv that runs ``bundle`` under the app sandbox.

    ``location`` is the origin the app's ``localStorage`` belongs to (see
    :func:`storage_origin`).
    """
    heap_mb = heap_mb or DEFAULT_HEAP_MB
    hosts = [f"{h.partition(':')[0]}:443" for h in allow_hosts]
    net = [f"127.0.0.1:{link_port}", f"127.0.0.1:{rpc_port}", *hosts]
    config = {"appName": app_name, "linkUrl": link_url, "rpcPort": rpc_port}
    return [
        *limits_prefix(heap_mb),
        deno,
        "run",
        "--no-prompt",
        "--no-config",
        "--no-lock",
        "--no-remote",
        "--no-npm",
        f"--allow-net={','.join(net)}",
        f"--deny-net={','.join(PRIVATE_NETWORKS)}",
        f"--allow-read={bundle}",
        f"--v8-flags=--max-old-space-size={heap_mb}",
        *([f"--location={location}"] if location else []),
        str(RUNTIME_SCRIPT),
        str(bundle),
        json.dumps(config),
    ]


def limits_prefix(heap_mb: int) -> list[str]:
    """Return the command that runs a module under the robot's limits.

    Set before Deno starts, so every thread of the module has them (Linux
    sets the priority per thread). Linux only: macOS does not enforce a data
    size limit.
    """
    prlimit, nice = shutil.which("prlimit"), shutil.which("nice")
    if sys.platform != "linux" or prlimit is None or nice is None:
        return []
    data = (2 * heap_mb + DATA_LIMIT_BASE_MB) * 2**20
    return [prlimit, f"--data={data}", "--core=0", "--", nice, "-n", str(MODULE_NICE)]


def storage_origin(storage_key: str) -> str:
    """Return the origin an app's ``localStorage`` is keyed by.

    Without one, Deno keys it by the main module, which is the shared runtime
    for every app (and moves when the daemon's venv does).
    """
    if not _STORAGE_KEY_RE.match(storage_key):
        raise ValueError(f"invalid storage key {storage_key!r}")
    return f"https://{storage_key}.apps.reachy-mini.invalid/"


def lower_oom_priority(pid: int) -> None:
    """Make the kernel kill process ``pid`` first when memory runs out.

    A module's ArrayBuffers live outside the V8 heap its manifest caps: without
    this, a module filling them gets the daemon OOM-killed instead.
    """
    if sys.platform != "linux":
        return
    with open(f"/proc/{pid}/oom_score_adj", "w") as f:
        f.write("1000")


def build_env(deno_dir: Path) -> dict[str, str]:
    """Return a minimal environment: app code inherits none of the daemon's."""
    env = {"NO_COLOR": "1", "DENO_DIR": str(deno_dir), "DENO_NO_UPDATE_CHECK": "1"}
    for key in ("PATH", "HOME", "LANG", "TZ"):
        if key in os.environ:
            env[key] = os.environ[key]
    return env


def wait_for_port(
    port: int, timeout: float, alive: Callable[[], bool] = lambda: True
) -> bool:
    """Block until ``127.0.0.1:port`` accepts connections.

    Gives up after ``timeout``, or as soon as ``alive()`` turns false (the
    process that should open the port has died).
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and alive():
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return True
        except OSError:
            time.sleep(0.05)
    return False
