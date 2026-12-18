"""Bounded read-only mappings; file pages are shared by the OS across workers."""

from collections import OrderedDict
import os
from pathlib import Path
import time

import numpy as np


class ShardCache:
    def __init__(self, max_open=8192, max_bytes=56 * 1024**3, idle_seconds=600):
        if max_open < 1 or max_bytes < 1 or idle_seconds <= 0:
            raise ValueError("Shard cache limits must be positive")
        self.max_open = int(max_open)
        self.max_bytes = int(max_bytes)
        self.idle_seconds = float(idle_seconds)
        self.entries = OrderedDict()
        self.mapped_bytes = 0
        self.last_cleanup = time.monotonic()

        if os.name == "posix":
            import resource

            soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
            requested = 2 * self.max_open + 256
            target = requested if hard == resource.RLIM_INFINITY else min(requested, hard)
            if soft != resource.RLIM_INFINITY and soft < target:
                try:
                    resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
                    soft = target
                except (OSError, ValueError):
                    pass
            if soft != resource.RLIM_INFINITY:
                self.max_open = min(self.max_open, max(1, (soft - 256) // 2))

    def _evict(self):
        _, (array, _) = self.entries.popitem(last=False)
        self.mapped_bytes -= array.nbytes
        array._mmap.close()

    def cleanup(self, now=None):
        """Trim idle mappings on active reads, at most once each minute."""
        now = time.monotonic() if now is None else now
        while self.entries:
            _, touched = next(iter(self.entries.values()))
            if now - touched < self.idle_seconds:
                break
            self._evict()
        self.last_cleanup = now

    def read(self, path: Path, row: int, n_channels: int):
        now = time.monotonic()
        if now - self.last_cleanup >= 60:
            self.cleanup(now)
        key = str(path)
        if key in self.entries:
            array, _ = self.entries.pop(key)
            self.entries[key] = (array, now)
            return np.array(array[row, :n_channels], copy=True)
        array = np.load(path, mmap_mode="r", allow_pickle=False)

        if array.nbytes > self.max_bytes:
            try:
                return np.array(array[row, :n_channels], copy=True)
            finally:
                array._mmap.close()
        while self.entries and (
            len(self.entries) >= self.max_open or self.mapped_bytes + array.nbytes > self.max_bytes
        ):
            self._evict()
        self.entries[key] = (array, now)
        self.mapped_bytes += array.nbytes

        return np.array(array[row, :n_channels], copy=True)

    def close(self):
        while self.entries:
            self._evict()
