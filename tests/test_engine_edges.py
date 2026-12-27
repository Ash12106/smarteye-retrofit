"""
Edge-case tests for the SmartEye event engine and evidence manifest.
Standard library only.
"""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import smarteye


def frame_with_block(x_start, width=320, height=240):
    """Return a flat frame with one bright block starting at x_start."""
    frame = [[60] * width for _ in range(height)]
    for y in range(90, 200):
        frame[y][x_start:x_start + 35] = [200] * 35
    return frame


class EngineEdgeTest(unittest.TestCase):
    """Events fire only inside the zone and only on a full crash pattern."""

    def test_motion_outside_zone_fires_nothing(self):
        eye = smarteye.SmartEye(smarteye.Zone("restricted", 0.55, 0.2, 0.95, 0.9))
        empty = [[60] * 320 for _ in range(240)]
        eye.process_frame(empty, 0.0)
        for step in range(1, 8):
            self.assertIsNone(eye.process_frame(frame_with_block(10), step / 2))
        self.assertEqual(eye.events, [])

    def test_impact_spike_without_stillness_fires_no_crash(self):
        dash = smarteye.SmartEye(smarteye.Zone("road ahead", 0, 0, 1, 1),
                                 mode="vehicle")
        road = [[90] * 320 for _ in range(240)]
        obstacle = [[90] * 320 for _ in range(240)]
        for y in range(40, 210):
            obstacle[y][60:260] = [215] * 200
        dash.process_frame(road, 0.0)
        self.assertIsNone(dash.process_frame(obstacle, 0.5))
        self.assertIsNone(dash.process_frame(obstacle, 1.0))
        self.assertEqual(dash.events, [])


class ManifestEdgeTest(unittest.TestCase):
    """Missing evidence fails verification instead of raising."""

    def test_missing_manifest_and_missing_file_return_false(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            self.assertFalse(smarteye.verify_manifest(str(out)))
            event = smarteye.Event("crash", 6.5, "road ahead", 34000,
                                   0.5, 0.5, 95, "Possible crash.")
            smarteye.write_event_log([event], out)
            smarteye.save_snapshot([[60] * 8 for _ in range(8)],
                                   out / "crash-snapshot.pgm")
            pack = smarteye.generate_insurance_report(event, out)
            self.assertTrue(smarteye.verify_manifest(str(out)))
            self.assertNotIn("Staged", pack["record"]["note"])
            (out / "events.csv").unlink()
            self.assertFalse(smarteye.verify_manifest(str(out)))


if __name__ == "__main__":
    unittest.main()
