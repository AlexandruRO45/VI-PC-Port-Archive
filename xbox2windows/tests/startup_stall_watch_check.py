"""tools/startup/stall_watch.py: when X2W_DUMP_ON_STALL dumps threads.

No dump before the first heartbeat; a dump once the frame count has not changed for the given time; the next dump
only after a further stall of that length; at most three; a new frame count starts the wait again. The --mutate
controls are wrong decisions this check must catch: 'no-reset' keeps counting from the first heartbeat after frames
move on, and 'early' dumps before the first heartbeat. Each must make the check fail.

usage: startup_stall_watch_check.py [--mutate no-reset|early]
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "startup"))
import stall_watch  # noqa: E402
from stall_watch import StallWatch  # noqa: E402


def beat(frames: int) -> bytes:
    return f"x2w-d3d12 heartbeat: {frames} frames presented in 1.0 s (60.0 fps overall)\n".encode()


def mutate(kind: str) -> None:
    original = StallWatch.feed

    def no_reset(self, now, text):
        found = stall_watch.HEARTBEAT.findall(text)
        if found and self.frames is None:
            self.frames, self.since = int(found[-1]), now
            return False
        if found:
            self.frames = int(found[-1])
        if self.frames is None or self.dumps >= self.limit or now - self.since < self.after:
            return False
        self.dumps += 1
        self.since = now
        return True

    def early(self, now, text):
        if self.frames is None and not stall_watch.HEARTBEAT.findall(text) and now >= self.after:
            return True
        return original(self, now, text)

    StallWatch.feed = {"no-reset": no_reset, "early": early}[kind]


def main() -> int:
    if len(sys.argv) == 3 and sys.argv[1] == "--mutate":
        mutate(sys.argv[2])
    elif len(sys.argv) != 1:
        print(__doc__)
        return 2
    failures = []

    def expect(ok: bool, what: str) -> None:
        if not ok:
            failures.append(what)

    w = StallWatch(15)
    expect(not any(w.feed(t, b"x2w-render startup\n") for t in range(0, 60)), "no dump before the first heartbeat")
    expect(not w.feed(60, beat(10)), "the first heartbeat starts the wait")
    expect(not w.feed(74, b""), "14 s without a new frame is not a stall")
    expect(w.feed(75, b""), "15 s without a new frame dumps")
    expect(not w.feed(80, beat(10)), "the same frame count is still a stall")
    expect(not w.feed(89, b""), "the next dump waits a further 15 s")
    expect(w.feed(90, b""), "second dump after a further 15 s")
    expect(not w.feed(91, beat(11) + b"other line\n"), "a new frame count starts the wait again")
    expect(not w.feed(105, b""), "frames moved 14 s ago")
    expect(w.feed(106, b""), "third dump")
    expect(not w.feed(200, b""), "at most three dumps")
    expect(w.dumps == 3 and w.frames == 11, "dump count and last frame count")

    m = StallWatch(5)
    m.feed(0, beat(1) + beat(2) + beat(3))
    expect(m.frames == 3, "the last heartbeat in the text counts")
    try:
        StallWatch(0)
        failures.append("a zero stall time is refused")
    except ValueError:
        pass

    for line in failures:
        print("FAIL", line)
    if failures:
        return 1
    print("stall watch: all cases passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
