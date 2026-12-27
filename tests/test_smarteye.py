"""
End to end tests for SmartEye Retrofit. Standard library only.
Run from the project root: python3 -m unittest discover -s tests -v
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import smarteye


class DemoPipelineTest(unittest.TestCase):
    """The staged demo must fire every event type and build the pack."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.out = Path(cls.tmp.name)
        cls.events = smarteye.run_demo(str(cls.out))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_event_kinds_and_times(self):
        kinds = [(e.kind, e.at_seconds) for e in self.events]
        self.assertEqual(kinds, [("intrusion", 7.5), ("intrusion", 10.5),
                                 ("loitering", 12.5), ("crowd", 15.0),
                                 ("crash", 6.5)])

    def test_every_event_has_report_and_risk(self):
        for e in self.events:
            self.assertTrue(e.explanation)
            self.assertGreater(e.risk_score, 0)

    def test_dashboard_and_logs_written(self):
        for name in ["dashboard.html", "events.csv", "events.json"]:
            self.assertTrue((self.out / name).exists(), name)
        logged = json.loads((self.out / "events.json").read_text())
        self.assertEqual(len(logged), 5)

    def test_insurance_report_generated(self):
        for name in ["insurance-report.html", "insurance-report.md",
                     "insurance-report.json", "evidence-manifest.json",
                     "crash-snapshot.pgm"]:
            self.assertTrue((self.out / name).exists(), name)
        record = json.loads((self.out / "insurance-report.json").read_text())
        self.assertEqual(record["event"]["kind"], "crash")
        self.assertIn("USER TO FILL", record["policy_number"])

    def test_evidence_hashes_verify_and_detect_tampering(self):
        self.assertTrue(smarteye.verify_manifest(str(self.out)))
        target = self.out / "insurance-report.md"
        original = target.read_bytes()
        target.write_bytes(original + b"edited")
        self.assertFalse(smarteye.verify_manifest(str(self.out)))
        target.write_bytes(original)
        self.assertTrue(smarteye.verify_manifest(str(self.out)))


class EngineTest(unittest.TestCase):
    """Quiet scenes stay quiet; the template fallback never breaks."""

    def test_quiet_scene_no_events(self):
        eye = smarteye.SmartEye(smarteye.Zone("restricted", 0.55, 0.2, 0.95, 0.9))
        frame = [[60] * 320 for _ in range(240)]
        for step in range(10):
            self.assertIsNone(eye.process_frame(frame, step / 2))
        self.assertEqual(eye.events, [])

    def test_ollama_absent_falls_back_to_template(self):
        event = smarteye.Event("intrusion", 8.0, "restricted", 1000, 0.7, 0.5, 60)
        text = smarteye.explain(event, ollama_model="no-such-model")
        self.assertIn("restricted", text)


if __name__ == "__main__":
    unittest.main()
