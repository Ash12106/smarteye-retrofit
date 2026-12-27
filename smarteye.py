"""
SmartEye Retrofit: an AI monitoring plugin for non-AI cameras.

The camera stays dumb. This program sits outside it on a local machine,
reads frames from an ordinary camera feed, learns what the empty scene
looks like, and raises an event when something enters a restricted zone,
stays there too long, gathers as a crowd, or, in vehicle mode, stops
abruptly after a sudden motion spike that looks like a crash.

An optional local LLM through Ollama turns each event into one plain
sentence. Without Ollama, a built-in template writes the sentence, so
the demo never depends on a model being installed. No frame leaves the
machine.

Demo, no camera and no installs needed, plain python3 only:
    python3 smarteye.py --demo

Live sources need OpenCV once:
    pip install opencv-python
    python3 smarteye.py --source 0
    python3 smarteye.py --source clip.mp4
    python3 smarteye.py --source rtsp://192.168.1.50:554/stream
    python3 smarteye.py --source 0 --mode vehicle
"""

import argparse
import csv
import hashlib
import html
import json
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path


@dataclass
class Event:
    """One detected event with its plain-language report."""

    kind: str
    at_seconds: float
    zone: str
    changed_pixels: int
    centroid_x: float
    centroid_y: float
    risk_score: int
    explanation: str = ""
    snapshot: str = ""


class Zone:
    """Restricted rectangle in normalised frame coordinates, 0 to 1."""

    def __init__(self, name, x1, y1, x2, y2):
        self.name, self.x1, self.y1, self.x2, self.y2 = name, x1, y1, x2, y2

    def contains(self, x, y):
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2


class MotionDetector:
    """
    Background model: a running average of the scene. A pixel counts as
    changed when it differs from the model by more than the threshold.
    The model adapts only where nothing changed, so a person who stops
    inside the zone is not absorbed into the background. That is what
    makes loitering detection work. Pure Python, so the demo runs on
    any machine with python3 and nothing installed.
    """

    def __init__(self, threshold=30, min_changed=400, learn_rate=0.05):
        self.threshold = threshold
        self.min_changed = min_changed
        self.learn_rate = learn_rate
        self.background = None

    def process(self, gray):
        """
        Feed one grayscale frame as rows of pixel values.
        Returns a dict with changed count, centroid and occupied column
        bands, or None when the scene is quiet.
        """
        if hasattr(gray, "tolist"):
            gray = gray.tolist()
        frame = [[float(v) for v in row] for row in gray]
        if self.background is None:
            self.background = [row[:] for row in frame]
            return None
        changed = 0
        sum_x = 0
        sum_y = 0
        bands = set()
        height, width = len(frame), len(frame[0])
        band_width = max(width // 16, 1)
        for y, (frow, brow) in enumerate(zip(frame, self.background)):
            for x, (value, bg) in enumerate(zip(frow, brow)):
                if abs(value - bg) > self.threshold:
                    changed += 1
                    sum_x += x
                    sum_y += y
                    bands.add(x // band_width)
                else:
                    brow[x] = bg + self.learn_rate * (value - bg)
        if changed < self.min_changed:
            return None
        return {
            "changed": changed,
            "cx": (sum_x / changed) / width,
            "cy": (sum_y / changed) / height,
            "bands": len(bands),
        }


TEMPLATES = {
    "intrusion": "Movement detected inside the {zone} zone at {t:.0f}s. Someone or something has entered the restricted area.",
    "loitering": "Movement has stayed inside the {zone} zone for over 5 seconds at {t:.0f}s. Check who is there.",
    "crowd": "Several figures are gathered inside the {zone} zone at {t:.0f}s. Crowd forming, check the area.",
    "crash": "Sudden impact pattern at {t:.0f}s followed by a complete stop. Possible crash. Incident report generated for review.",
    "motion": "Movement detected outside the restricted zone at {t:.0f}s.",
}

RISK = {"intrusion": 60, "loitering": 70, "crowd": 65, "crash": 95, "motion": 20}


def explain(event, ollama_model=None):
    """One plain sentence per event. Local LLM if asked, else template."""
    if ollama_model:
        try:
            import urllib.request

            prompt = (
                "You are a security monitor. In one short sentence, report "
                f"this event to the owner: {event.kind} in zone "
                f"{event.zone} at {event.at_seconds:.0f} seconds into "
                f"monitoring, movement covering {event.changed_pixels} "
                "pixels. No greeting, just the report."
            )
            body = json.dumps(
                {"model": ollama_model, "prompt": prompt, "stream": False}
            ).encode()
            req = urllib.request.Request(
                "http://localhost:11434/api/generate",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                text = json.loads(resp.read())["response"].strip()
                if text:
                    return text
        except Exception:
            pass
    return TEMPLATES[event.kind].format(zone=event.zone, t=event.at_seconds)


class SmartEye:
    """
    Event engine. Monitoring mode watches a restricted zone for
    intrusion, loitering and crowd gathering. Vehicle mode watches for
    a crash pattern: a sudden large motion spike, then stillness.
    """

    def __init__(self, zone, mode="monitor", loiter_seconds=5.0,
                 cooldown=3.0, crowd_bands=7, ollama_model=None):
        self.zone = zone
        self.mode = mode
        self.detector = MotionDetector()
        self.loiter_seconds = loiter_seconds
        self.cooldown = cooldown
        self.crowd_bands = crowd_bands
        self.ollama_model = ollama_model
        self.events = []
        self._zone_since = None
        self._last_event_at = -cooldown
        self._loiter_reported = False
        self._crowd_reported = False
        self._spike_at = None
        self._crash_reported = False

    def _emit(self, kind, at_seconds, result):
        event = Event(kind, round(at_seconds, 1), self.zone.name,
                      result["changed"], round(result["cx"], 3),
                      round(result["cy"], 3), RISK[kind])
        event.explanation = explain(event, self.ollama_model)
        self.events.append(event)
        self._last_event_at = at_seconds
        return event

    def process_frame(self, gray, at_seconds):
        """Feed one grayscale frame. Returns a new Event or None."""
        result = self.detector.process(gray)
        if self.mode == "vehicle":
            return self._vehicle_frame(result, at_seconds, gray)
        if result is None:
            self._zone_since = None
            self._loiter_reported = False
            self._crowd_reported = False
            return None
        if not self.zone.contains(result["cx"], result["cy"]):
            self._zone_since = None
            self._loiter_reported = False
            return None
        if self._zone_since is None:
            self._zone_since = at_seconds
        stayed = at_seconds - self._zone_since
        if result["bands"] >= self.crowd_bands and not self._crowd_reported:
            self._crowd_reported = True
            return self._emit("crowd", at_seconds, result)
        if stayed >= self.loiter_seconds and not self._loiter_reported:
            self._loiter_reported = True
            return self._emit("loitering", at_seconds, result)
        if at_seconds - self._last_event_at >= self.cooldown and stayed < self.loiter_seconds:
            return self._emit("intrusion", at_seconds, result)
        return None

    def _vehicle_frame(self, result, at_seconds, gray=None):
        """
        Crash pattern: one frame with a very large changed area, the
        impact, followed by quiet frames, the vehicle stopped. Both
        halves must appear before an event fires.
        """
        if self._crash_reported:
            return None
        if result is not None and result["changed"] >= 20000:
            self._spike_at = (at_seconds, result)
            self.spike_frame = gray
            return None
        if self._spike_at is not None and result is None:
            spike_time, spike = self._spike_at
            if at_seconds - spike_time >= 1.0:
                self._crash_reported = True
                return self._emit("crash", spike_time, spike)
        return None


def save_snapshot(frame, path):
    """Write a grayscale frame as a PGM image. No library needed."""
    height, width = len(frame), len(frame[0])
    header = f"P5\n{width} {height}\n255\n".encode()
    body = bytes(int(max(0, min(255, v))) for row in frame for v in row)
    Path(path).write_bytes(header + body)
    return path


def sha256_of(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_event_log(events, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fields = ["kind", "at_seconds", "zone", "changed_pixels", "centroid_x",
              "centroid_y", "risk_score", "explanation", "snapshot"]
    with open(out / "events.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for e in events:
            writer.writerow(asdict(e))
    (out / "events.json").write_text(
        json.dumps([asdict(e) for e in events], indent=2))
    rows = "\n".join(
        f"<tr><td>{e.at_seconds:.1f}s</td><td>{html.escape(e.kind)}</td>"
        f"<td>{html.escape(e.zone)}</td><td>{e.risk_score}</td>"
        f"<td>{html.escape(e.explanation)}</td></tr>"
        for e in events
    ) or '<tr><td colspan="5">No events. The scene stayed quiet.</td></tr>'
    page = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>SmartEye Retrofit</title>
<style>body{{font-family:system-ui;margin:2rem;background:#111;color:#eee}}
table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #444;padding:.5rem;text-align:left}}
h1{{font-size:1.4rem}}</style></head><body>
<h1>SmartEye Retrofit &mdash; event dashboard</h1>
<p>{len(events)} event(s). Processed locally, no frame left this machine.
A human verifies every alert before acting on it.</p>
<table><tr><th>Time</th><th>Event</th><th>Zone</th><th>Risk</th><th>Report</th></tr>
{rows}</table></body></html>"""
    (out / "dashboard.html").write_text(page)
    return out / "dashboard.html"


def generate_insurance_report(event, out_dir, snapshot_name="crash-snapshot.pgm",
                              staged_demo=False):
    """
    Build the insurance incident pack for a crash event: a readable
    HTML and Markdown report, a JSON record, and a SHA-256 manifest so
    any later edit to the evidence files is detectable. Fields the
    system cannot know are marked USER TO FILL, never invented.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).astimezone()
    record = {
        "report_type": "vehicle_incident",
        "generated_at": now.isoformat(timespec="seconds"),
        "event": asdict(event),
        "incident_time": "USER TO FILL: date and time of the accident",
        "location_gps": "USER TO FILL: GPS coordinates or place name",
        "vehicle_number": "USER TO FILL",
        "owner_name": "USER TO FILL",
        "policy_number": "USER TO FILL",
        "insurer": "USER TO FILL",
        "snapshot_file": snapshot_name,
        "clip_file": "USER TO ATTACH: before and after video clip from the dashcam",
        "documents_attached": [
            "USER TO ATTACH: driving licence",
            "USER TO ATTACH: RC book",
            "USER TO ATTACH: insurance policy copy",
            "USER TO ATTACH: photos of vehicle damage",
        ],
        "summary": event.explanation,
        "note": ("Staged synthetic demo event, not a real incident. "
                 "The fields above are filled by the owner before any "
                 "real report is sent." if staged_demo else
                 "Crash pattern detected from the supplied feed. "
                 "A human must verify the event and fill the fields "
                 "above before sending."),
    }
    json_path = out / "insurance-report.json"
    json_path.write_text(json.dumps(record, indent=2))
    md_lines = [
        "# Vehicle Incident Report",
        "",
        f"Generated: {record['generated_at']}",
        "",
        "## What the system detected",
        "",
        f"- Event: {event.kind} at {event.at_seconds:.1f}s into monitoring",
        f"- Risk score: {event.risk_score}/100",
        f"- Summary: {event.explanation}",
        f"- Snapshot: {snapshot_name}",
        "",
        "## Details to complete before sending",
        "",
        f"- Incident time: {record['incident_time']}",
        f"- Location: {record['location_gps']}",
        f"- Vehicle number: {record['vehicle_number']}",
        f"- Owner: {record['owner_name']}",
        f"- Policy number: {record['policy_number']}",
        f"- Insurer: {record['insurer']}",
        f"- Video clip: {record['clip_file']}",
        "",
        "## Documents",
        "",
    ] + [f"- {d}" for d in record["documents_attached"]] + [
        "",
        "## Tamper evidence",
        "",
        "SHA-256 hashes of every evidence file are in evidence-manifest.json.",
        "If a file changes after generation, its hash will not match.",
        "",
        record["note"],
        "",
    ]
    md_path = out / "insurance-report.md"
    md_path.write_text("\n".join(md_lines))
    body = "\n".join(f"<p>{html.escape(line)}</p>" if line and not line.startswith("#")
                     else (f"<h1>{html.escape(line[2:])}</h1>" if line.startswith("# ")
                           else f"<h2>{html.escape(line[3:])}</h2>" if line.startswith("## ")
                           else "")
                     for line in md_lines)
    html_path = out / "insurance-report.html"
    html_path.write_text(
        "<!doctype html>\n<html><head><meta charset=\"utf-8\">"
        "<title>Vehicle Incident Report</title>"
        "<style>body{font-family:system-ui;margin:2rem;max-width:46rem}"
        "h1{font-size:1.5rem}h2{font-size:1.1rem;margin-top:1.5rem}</style>"
        f"</head><body>{body}</body></html>")
    manifest = {}
    for name in ["insurance-report.json", "insurance-report.md",
                 "insurance-report.html", snapshot_name, "events.csv",
                 "events.json"]:
        p = out / name
        if p.exists():
            manifest[name] = sha256_of(p)
    manifest_path = out / "evidence-manifest.json"
    manifest_path.write_text(json.dumps(
        {"algorithm": "sha256", "files": manifest}, indent=2))
    return {"json": json_path, "markdown": md_path, "html": html_path,
            "manifest": manifest_path, "record": record}


def verify_manifest(out_dir):
    """Recompute every hash in the manifest. Returns True if all match."""
    out = Path(out_dir)
    manifest_path = out / "evidence-manifest.json"
    if not manifest_path.exists():
        return False
    manifest = json.loads(manifest_path.read_text())
    return all((out / name).exists() and sha256_of(out / name) == digest
               for name, digest in manifest["files"].items())


def demo_frames():
    """
    Synthetic scenes, staged on purpose so the demo cannot fail on a
    camera or network. Scene one: empty room, a figure enters the
    restricted zone and stays, then two more figures join as a crowd.
    Scene two: a dashcam view, an obstacle fills the frame on impact,
    then everything stops.
    """
    height, width = 240, 320
    fps = 2

    def room(figures):
        frame = [[60] * width for _ in range(height)]
        for y in range(200, height):
            frame[y] = [45] * width
        for x in figures:
            for y in range(90, 200):
                frame[y][x:x + 35] = [200] * 35
        return frame

    monitor = []
    for step in range(44):
        t = step / fps
        figures = []
        if t >= 4:
            figures.append(min(int(20 + (t - 4) * 45), 235))
        if t >= 15:
            figures.append(185)
            figures.append(275)
        monitor.append((t, room(figures)))

    def road(obstacle):
        frame = [[90] * width for _ in range(height)]
        for y in range(150, height):
            frame[y] = [55] * width
        if obstacle:
            for y in range(40, 210):
                frame[y][60:260] = [215] * 200
        return frame

    vehicle = []
    for step in range(20):
        t = step / fps
        vehicle.append((t, road(6 <= t < 7)))
    return monitor, vehicle


def run_demo(out_dir, ollama_model=None):
    """Full pipeline on the synthetic scenes. Returns all events."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    monitor_frames, vehicle_frames = demo_frames()

    zone = Zone("restricted", 0.55, 0.2, 0.95, 0.9)
    eye = SmartEye(zone, mode="monitor", ollama_model=ollama_model)
    print("Scene 1: hospital corridor / campus restricted zone")
    for t, frame in monitor_frames:
        event = eye.process_frame(frame, t)
        if event:
            name = f"snapshot-{event.kind}-{event.at_seconds:.0f}s.pgm"
            save_snapshot(frame, out / name)
            event.snapshot = name
            print(f"[{event.at_seconds:5.1f}s] {event.kind.upper():9s} "
                  f"risk {event.risk_score}: {event.explanation}")

    dash = SmartEye(Zone("road ahead", 0, 0, 1, 1), mode="vehicle",
                    ollama_model=ollama_model)
    print("\nScene 2: car dashcam, crash pattern")
    crash = None
    for t, frame in vehicle_frames:
        event = dash.process_frame(frame, t)
        if event:
            crash = event
            save_snapshot(getattr(dash, "spike_frame", frame),
                          out / "crash-snapshot.pgm")
            event.snapshot = "crash-snapshot.pgm"
            print(f"[{event.at_seconds:5.1f}s] {event.kind.upper():9s} "
                  f"risk {event.risk_score}: {event.explanation}")

    events = eye.events + dash.events
    dashboard = write_event_log(events, out)
    print(f"\n{len(events)} event(s). Dashboard: {dashboard}")
    if crash is not None:
        pack = generate_insurance_report(crash, out, staged_demo=True)
        ok = verify_manifest(out)
        print(f"Insurance report: {pack['html']}")
        print(f"Evidence hashes verify: {ok}")
    return events


def run_source(source, out_dir, mode="monitor", ollama_model=None):
    """Live feed through OpenCV. The only path that needs an install."""
    try:
        import cv2
    except ImportError:
        raise SystemExit("OpenCV is needed for a live feed: pip install opencv-python")
    cap = cv2.VideoCapture(int(source) if str(source).isdigit() else source)
    if not cap.isOpened():
        raise SystemExit(
            f"Could not open source {source!r}. For the Xiaomi camera, check "
            "whether your model exposes RTSP in its settings; many Mi Home "
            "models do not, in which case demo with the webcam or a clip."
        )
    zone = Zone("restricted", 0.55, 0.2, 0.95, 0.9)
    eye = SmartEye(zone, mode=mode, ollama_model=ollama_model)
    start = time.time()
    print("Monitoring. Press q in the window to stop.")
    last_frame = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        last_frame = frame
        gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (320, 240))
        event = eye.process_frame(gray, time.time() - start)
        if event:
            print(f"[{event.at_seconds:5.1f}s] {event.kind.upper()}: {event.explanation}")
            if event.kind == "crash":
                out = Path(out_dir)
                out.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(out / "crash-snapshot.jpg"), frame)
                write_event_log(eye.events, out)
                pack = generate_insurance_report(event, out, "crash-snapshot.jpg")
                print(f"Insurance report: {pack['html']}")
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (int(zone.x1 * w), int(zone.y1 * h)),
                      (int(zone.x2 * w), int(zone.y2 * h)), (0, 0, 255), 2)
        cv2.putText(frame, "restricted zone", (int(zone.x1 * w) + 6, int(zone.y1 * h) + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.imshow("SmartEye Retrofit", frame)
        if cv2.waitKey(500) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()
    dashboard = write_event_log(eye.events, out_dir)
    print(f"\n{len(eye.events)} event(s). Dashboard: {dashboard}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SmartEye Retrofit plugin for non-AI cameras")
    parser.add_argument("--demo", action="store_true", help="synthetic scenes, no camera")
    parser.add_argument("--source", help="webcam index, video file, or RTSP URL")
    parser.add_argument("--mode", choices=["monitor", "vehicle"], default="monitor")
    parser.add_argument("--ollama", metavar="MODEL",
                        help="local Ollama model for event sentences, e.g. llama3.2")
    parser.add_argument("--out", default="demo-output")
    args = parser.parse_args()
    if args.demo:
        run_demo(args.out, args.ollama)
    elif args.source is not None:
        run_source(args.source, args.out, args.mode, args.ollama)
    else:
        parser.error("give --demo or --source")
