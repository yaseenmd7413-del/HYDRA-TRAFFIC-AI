"""Cross-worker resource coordination for CPU-friendly execution in HYDRA."""

from __future__ import annotations

import threading
from typing import Literal

JobOwner = Literal["sumo_simulation", "recorded_video"]


class HeavyJobCoordinator:
    """Ensures at most one CPU-heavy SUMO simulation or video job runs at once."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active_owner: JobOwner | None = None

    def try_acquire(self, owner: JobOwner) -> JobOwner | None:
        """
        Attempt to acquire exclusive heavy-job ownership.

        Returns None when acquired, or the currently active JobOwner on conflict.
        """
        with self._lock:
            if self._active_owner is not None:
                return self._active_owner
            self._active_owner = owner
            return None

    def release(self, owner: JobOwner) -> None:
        """Release exclusive ownership if currently held by `owner`."""
        with self._lock:
            if self._active_owner == owner:
                self._active_owner = None

    def active_owner(self) -> JobOwner | None:
        """Return the currently active JobOwner, or None when idle."""
        with self._lock:
            return self._active_owner
