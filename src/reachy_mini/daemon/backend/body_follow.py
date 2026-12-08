"""Let the body follow the head while face tracking runs.

The head follows a face; this module decides how the body turns under it so
that Reachy Mini ends up facing the person. It works like a neck:

* **Pain border.** As soon as the head is ``pain_deg`` away from the body, the
  body follows at once and keeps the head within ``pain_keep_deg`` of it: the
  shoulders follow the head. (The first action after a start or a resume is
  a calm turn instead, so nothing snaps.)
* **Discomfort zone.** When the head stays more than ``discomfort_deg`` to the
  same side for ``discomfort_delay_s``, the body turns calmly, in one smooth
  ``calm_turn_s`` movement, to face where the head is looking. It waits while
  the head is already coming back towards the body.

The result is a body offset, in radians, that the daemon adds to whatever
body yaw the client or a move asks for. When following stops, the offset
eases back to zero; with motors off it is zero at once.

All angles are radians in the world frame (0 = front, positive = to the
robot's left). Times are ``time.monotonic()`` seconds. Pure logic: no I/O.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class BodyFollowSettings:
    """How the body follows the head. Values chosen by testing on one robot."""

    discomfort_deg: float = 15.0
    discomfort_delay_s: float = 1.5
    calm_turn_s: float = 1.5
    pain_deg: float = 40.0
    pain_keep_deg: float = 38.0
    returning_margin_deg: float = 3.0
    """The discomfort turn waits while the head-to-body angle is this much
    smaller than over the last observation window (the head is coming back)."""
    loss_return_deg_s: float = 40.0
    """Speed limit of the head's return to the front after a face loss, while
    the body follows (the head can face much larger angles then)."""


def _min_jerk(tau: float) -> float:
    tau = min(max(tau, 0.0), 1.0)
    return tau**3 * (10.0 - 15.0 * tau + 6.0 * tau * tau)


@dataclass
class _Trajectory:
    start: float = 0.0
    end: float = 0.0
    t0: float = 0.0
    duration: float = 0.0

    def value(self, now: float) -> float:
        if self.duration <= 0.0:
            return self.end
        tau = (now - self.t0) / self.duration
        return self.start + (self.end - self.start) * _min_jerk(tau)

    def moving(self, now: float) -> bool:
        return self.duration > 0.0 and now < self.t0 + self.duration

    def go(self, now: float, end: float, duration: float) -> None:
        self.start, self.end, self.t0, self.duration = (
            self.value(now),
            end,
            now,
            duration,
        )

    def set(self, value: float) -> None:
        self.start = self.end = value
        self.duration = 0.0


@dataclass
class _Window:
    started_at: float
    sum_e: float = 0.0
    sum_head: float = 0.0
    n: int = 0

    @property
    def mean_e(self) -> float:
        return self.sum_e / self.n

    @property
    def mean_head(self) -> float:
        return self.sum_head / self.n


@dataclass
class BodyFollow:
    """Body offset that follows the head yaw. One ``step`` per control tick."""

    settings: BodyFollowSettings = field(default_factory=BodyFollowSettings)

    def __post_init__(self) -> None:
        """Start facing the front, not following."""
        self._offset = _Trajectory()
        self._windows: list[_Window] = []
        self._current: _Window | None = None
        self._head: float | None = None
        self._following = False
        self._last = 0.0
        self._calm_next = True  # the first action after a (re)start is calm

    @property
    def offset_rad(self) -> float:
        """The offset at the last step."""
        return self._last

    def reset(self) -> None:
        """Zero at once (motors off, or a body command takes over)."""
        self._offset.set(0.0)
        self._clear_windows()
        self._head = None
        self._following = False
        self._last = 0.0
        self._calm_next = True

    def hold(self, now: float) -> float:
        """Keep the body where it is: no new turn (a turn in progress ends)."""
        self._clear_windows()
        self._calm_next = True
        self._last = self._offset.value(now)
        return self._last

    def step(
        self, now: float, head_yaw: float | None, following: bool, motors_on: bool
    ) -> float:
        """Advance one tick and return the body offset to apply.

        ``head_yaw`` is where face tracking is turning the head (None: no aim
        yet, hold). ``following`` is false when tracking or the option is off.
        """
        if not motors_on:
            self.reset()
            return 0.0
        if not following:
            if self._following:
                self._following = False
                self._clear_windows()
                self._offset.go(now, 0.0, self.settings.calm_turn_s)
            self._last = self._offset.value(now)
            return self._last
        if not self._following:
            self._following = True
            self._offset.set(self._offset.value(now))  # a return in progress stops
        if head_yaw is not None:
            self._head = head_yaw
        if self._head is None:
            self._last = self._offset.value(now)
            return self._last

        cfg = self.settings
        body = self._offset.value(now)
        e = math.remainder(self._head - body, math.tau)

        if self._offset.moving(now):
            self._last = body
            return body  # a calm turn in progress finishes

        if abs(e) > math.radians(cfg.pain_deg):
            target = self._head - math.copysign(math.radians(cfg.pain_keep_deg), e)
            self._clear_windows()
            if self._calm_next:
                # Starting or resuming with the head far away: turn calmly.
                self._calm_next = False
                self._offset.go(now, target, cfg.calm_turn_s)
                self._last = self._offset.value(now)
                return self._last
            self._offset.set(target)
            self._last = target
            return target
        self._calm_next = False

        if self._offset.moving(now):
            self._last = body
            return body  # a calm turn in progress finishes

        ready = self._observe(now, e)
        if ready is not None and not (
            abs(e) < abs(ready.mean_e) - math.radians(cfg.returning_margin_deg)
        ):
            self._offset.go(now, ready.mean_head, cfg.calm_turn_s)
            self._clear_windows()
        self._last = self._offset.value(now)
        return self._last

    def _observe(self, now: float, e: float) -> _Window | None:
        """Two windows of half the delay each, both beyond the zone, same side."""
        half = self.settings.discomfort_delay_s / 2.0
        if self._current is None:
            self._current = _Window(now)
        self._current.sum_e += e
        self._current.sum_head += self._head if self._head is not None else 0.0
        self._current.n += 1
        if now - self._current.started_at >= half:
            self._windows = (self._windows + [self._current])[-2:]
            self._current = None
        if len(self._windows) < 2:
            return None
        zone = math.radians(self.settings.discomfort_deg)
        means = [w.mean_e for w in self._windows]
        if all(m > zone for m in means) or all(m < -zone for m in means):
            return self._windows[-1]
        return None

    def _clear_windows(self) -> None:
        self._windows = []
        self._current = None
