import time
from dataclasses import dataclass, field


@dataclass
class MachineTimeTracker:
    """Tracks active vs idle time for a single machine."""

    equipment_id: str
    _active_seconds: float = field(default=0.0, repr=False)
    _idle_seconds: float = field(default=0.0, repr=False)
    _last_tick: float = field(default_factory=time.time, repr=False)
    _last_state: str = field(default="INACTIVE", repr=False)

    def update(self, state: str) -> None:
        now = time.time()
        elapsed = now - self._last_tick
        if self._last_state == "ACTIVE":
            self._active_seconds += elapsed
        else:
            self._idle_seconds += elapsed
        self._last_state = state
        self._last_tick = now

    @property
    def active_seconds(self) -> float:
        return round(self._active_seconds, 2)

    @property
    def idle_seconds(self) -> float:
        return round(self._idle_seconds, 2)

    @property
    def total_seconds(self) -> float:
        return round(self._active_seconds + self._idle_seconds, 2)

    @property
    def utilization_percent(self) -> float:
        if self.total_seconds == 0:
            return 0.0
        return round(self._active_seconds / (self._active_seconds + self._idle_seconds) * 100, 1)
