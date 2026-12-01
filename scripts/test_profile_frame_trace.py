import runpy
import unittest
from pathlib import Path

trace = runpy.run_path(Path(__file__).with_name("profile-frame-trace.py"))


class FrameTraceTest(unittest.TestCase):
    def test_exact_ticks_right_boundary_status_and_cross_frame_samples(self):
        origin = 2**53 + 1
        events = [
            {"name": "a frame ends", "args": {"qpc": str(origin + 10 * frame),
                                             "frame": frame, "draw_delta": draws}}
            for frame, draws in enumerate((0, 100, 200, 99))
        ]
        events.extend({"name": "base present status", "args": {"a": shown, "b": frame}}
                      for frame, shown in ((1, 1), (2, 0), (3, 1)))
        windows = trace["frame_windows"]({"traceEvents": list(reversed(events))}, 100)
        self.assertEqual(windows, [
            (origin, origin + 10, True),
            (origin + 10, origin + 20, False),
            (origin + 20, origin + 30, False),
        ])
        rows = [
            {"qpc_start": str(origin + start), "qpc_end": str(origin + end),
             "category": "dispatch", "gpu_us": str(duration)}
            for start, end, duration in ((1, 10, 1), (9, 11, 99), (10, 11, 2), (25, 30, 3))
        ]
        groups, unmatched = trace["sample_groups"](rows, windows)
        self.assertEqual(groups, {(True, "dispatch"): [1.0], (False, "dispatch"): [2.0, 3.0]})
        self.assertEqual(unmatched, 1)


if __name__ == "__main__":
    unittest.main()
