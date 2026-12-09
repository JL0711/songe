"""Measure host process trees and the selected device across whole phases."""

import os
import sys
import threading
import time
from contextlib import AbstractContextManager

from ..memory import TrainingPlatform, process_tree_bytes, snapshot


class DeviceShare:
    """What this process holds on a card itself, kept for sizing.learn_peak.

    A card's usage read from outside is the fall in its free memory, which
    counts other programs too, and what they gave back by the time the
    process is gone cannot be told apart. Torch's reserve is this process's
    alone. What it holds beside that (the driver's context, loaded kernels)
    is the smallest gap seen between the card's fall and the reserve: a
    program that starts later only widens the gap.

    Watches the card the guard watches, when torch sees that one card alone
    (with more, a card's fall and a reserve do not pair up, and nothing is
    claimed). Made before the first use of a card. Never fails the work it
    watches.
    """

    KEY = "slice_device_peak"

    def __init__(self, platform, config, store):
        self.store = store
        self.reserved, self.beside, self.saved = 0, None, None
        try:
            self.platform = TrainingPlatform(platform, config)
            self.free = [card.memory_free for card in snapshot(self.platform).vram]
        except Exception:  # noqa: BLE001 - no reading: nothing is claimed
            self.platform, self.free = None, []

    def sample(self, final=False):
        """Count now. final: the slice's last count, written even if it did
        not change. A slice killed in a long call never makes one, and its
        last count then lies below what it held when it was killed, so only
        a final count is used for sizing (schedule.Scheduler.finish)."""
        try:
            torch = sys.modules.get("torch")
            api = next(
                (a for a in (getattr(torch, k, None) for k in ("cuda", "xpu"))
                 if a is not None and a.is_available() and a.is_initialized()),
                None,
            )
            if api is None or len(self.free) != 1 or api.device_count() != 1:
                return
            devices = range(api.device_count())
            before = max(api.memory_reserved(d) for d in devices)
            cards = snapshot(self.platform).vram
            after = max(api.memory_reserved(d) for d in devices)
            self.reserved = max(self.reserved, *(api.max_memory_reserved(d) for d in devices))
            # An allocation between the two reads would skew the gap.
            if before and before == after:
                pairs = zip(self.free, cards, strict=True)
                fall = max(max(0, was - card.memory_free) for was, card in pairs)
                # A fall below the reserve means another program gave memory
                # back since the start: that says nothing of what is beside it.
                if fall >= before:
                    gap = fall - before
                    self.beside = gap if self.beside is None else min(self.beside, gap)
            peak = self.peak()
            if peak and (final or peak != self.saved):
                self.store.set(self.KEY, {"at": time.time(), "bytes": peak, "final": final})
                self.saved = peak
        except Exception:  # noqa: BLE001
            return

    def peak(self):
        return self.reserved + (self.beside or 0) if self.reserved else None


class Meter(AbstractContextManager):
    def __init__(self, platform, baseline, backend=None, interval=0.1):
        self.platform, self.baseline, self.backend = platform, baseline, backend
        self.interval = interval
        self.done = threading.Event()
        self.host = self.device = 0
        self.error = None
        # Calibration must measure the same tree as the outer guard, including
        # its Python group leader. Otherwise a precise peak always looks exceeded.
        leader = os.environ.get("SONGE_GUARD_PID", "")
        self.pid = (
            int(leader)
            if leader.isdigit() and int(leader) == os.getppid()
            else os.getpid()
        )

    def sample(self):
        sample = snapshot(self.platform)
        rss = process_tree_bytes(self.platform, self.pid)
        self.host = max(self.host, rss, self.baseline.available - sample.available)
        if self.backend and not sample.vram:
            self.host = max(self.host, self.backend.peak_memory())
        if sample.vram:
            self.device = max(
                self.device,
                *(
                    max(0, a.memory_free - b.memory_free)
                    for a, b in zip(self.baseline.vram, sample.vram, strict=True)
                ),
            )
            if self.backend:
                self.device = max(self.device, self.backend.peak_memory())

    def __enter__(self):
        self.sample()
        self.entry_host, self.entry_device = self.host, self.device

        def watch():
            while not self.done.wait(self.interval):
                try:
                    self.sample()
                except Exception as exc:
                    self.error = exc
                    return

        self.watcher = threading.Thread(target=watch, daemon=True)
        self.watcher.start()
        return self

    def __exit__(self, *exc):
        self.done.set()
        self.watcher.join()
        self.sample()
        if self.error and not exc[0]:
            raise self.error

    def result(self):
        return {
            "host_peak_bytes": self.host,
            "device_peak_bytes": self.device,
            "extra_host_bytes": max(0, self.host - self.entry_host),
            "extra_device_bytes": max(0, self.device - self.entry_device),
        }
