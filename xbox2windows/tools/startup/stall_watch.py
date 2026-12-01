"""When a run has stopped presenting: the decision behind X2W_DUMP_ON_STALL (tools/startup/debug_launch.py).

The stand-in writes "x2w-d3d12 heartbeat: <n> frames presented ..." to the run's log while frames are presented. A
run whose frame count has not changed for `after` seconds is stalled; the debugger then writes every thread's stack.
After a dump the next one needs a further stall of the same length, and at most `limit` dumps are written. Nothing is
reported before the first heartbeat (startup), and a new frame count starts the wait again.
"""
from __future__ import annotations

import re

HEARTBEAT = re.compile(rb"x2w-d3d12 heartbeat: (\d+) frames presented")


class StallWatch:
    def __init__(self, after: float, limit: int = 3):
        if not after > 0:
            raise ValueError("expected a positive number of seconds")
        self.after, self.limit = float(after), limit
        self.frames: int | None = None
        self.since = 0.0
        self.dumps = 0

    def feed(self, now: float, text: bytes) -> bool:
        """Takes the log text written since the last call; True when the threads should be dumped now."""
        found = HEARTBEAT.findall(text)
        if found and int(found[-1]) != self.frames:
            self.frames, self.since = int(found[-1]), now
            return False
        if self.frames is None or self.dumps >= self.limit or now - self.since < self.after:
            return False
        self.dumps += 1
        self.since = now
        return True
