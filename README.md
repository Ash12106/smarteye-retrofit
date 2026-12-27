# SmartEye Retrofit

Most installed cameras only record. SmartEye Retrofit is a prototype
that watches an ordinary camera feed from a separate local process,
learns what the empty scene looks like, and flags movement patterns
worth a human check: entry into a restricted zone, staying there too
long, several figures gathering, or, in vehicle mode, a sudden large
motion spike followed by stillness.

It does not replace the camera, modify its firmware, or send frames to
a cloud service. Detection is classical background modelling in plain
Python. There is no trained person detector in this version, and an
alert means "check this", never "a crime is proven".

Built by Aashish A. Shirahatti.

## What is built

- Background-model motion detection with no third-party packages. A
  running average represents the empty scene, and pixels that differ
  from it by more than a threshold count as changed. The model adapts
  only where nothing changed, so a figure that stops inside the zone
  is not absorbed into the background.
- Monitoring mode with three event types: intrusion into a configured
  rectangular zone, loitering after 5 seconds in the zone, and crowd
  when changed pixels spread across at least 7 of 16 column bands. A
  3-second cooldown limits repeat intrusion alerts.
- Vehicle mode with one event type: a crash pattern, defined as a
  frame with at least 20,000 changed pixels followed by quiet frames.
  Either half on its own fires nothing.
- A fixed risk score and one plain sentence per event. Sentences come
  from built-in templates by default. If a local Ollama model is
  requested and reachable, it writes the sentence instead, and any
  failure falls back to the template.
- Outputs per run: an HTML dashboard, CSV and JSON event logs, and a
  PGM snapshot for each demo event.
- An insurance incident pack after a crash event: HTML, Markdown and
  JSON reports plus a SHA-256 evidence manifest covering the report,
  snapshot and event log, so later edits to those files are
  detectable. Incident time, location, vehicle number, owner, policy
  number and insurer are marked `USER TO FILL`. The program never
  invents them, and documents such as licence, RC book and policy
  copy are marked `USER TO ATTACH`.
- A live-source path through OpenCV for a webcam, a video file, or an
  RTSP URL, sampled with a 500 ms wait between processed frames.

## Quick start

The demo needs only Python 3. No camera, no installs:

```bash
python3 smarteye.py --demo
```

It runs two staged synthetic scenes, drawn frame by frame in code, so
the result is the same on every machine. Scene one is a restricted
zone: intrusion at 7.5s, a second intrusion at 10.5s after the
cooldown while the figure is still moving in the zone, loitering at
12.5s, and crowd at 15.0s when two more figures appear. Scene two is
a dashcam view: an obstacle fills the frame, everything stops, and a
crash event fires at 6.5s with risk score 95.

Outputs land in `demo-output/`. Open `demo-output/dashboard.html` for
the event log and `demo-output/insurance-report.html` for the sample
incident pack. The demo report is labelled as a staged synthetic
event, not a real incident.

Optional local-LLM sentences, if Ollama is running locally:

```bash
python3 smarteye.py --demo --ollama llama3.2
```

Live sources need OpenCV:

```bash
pip install opencv-python
python3 smarteye.py --source 0
python3 smarteye.py --source clip.mp4
python3 smarteye.py --source rtsp://192.168.1.50:554/stream
python3 smarteye.py --source 0 --mode vehicle
```

Press `q` in the preview window to stop a live run. The restricted
zone is drawn on the preview.

## Tests

Standard library only:

```bash
python3 -m unittest discover -s tests -v
```

The suite runs the full demo pipeline, checks event kinds and times,
verifies the evidence hashes, confirms that editing a report breaks
verification, and covers quiet scenes, motion outside the zone, an
impact spike without stillness, and the template fallback when Ollama
is absent.

## Architecture

```text
webcam / video file / RTSP feed / synthetic demo frames
        |
        v
background model    running average of the scene; changed pixels
                    are those far from the model
        |
        v
event engine        zone entry = intrusion; 5 s in zone =
                    loitering; wide spread = crowd; impact spike
                    then stillness in vehicle mode = crash
        |
        v
explanation layer   template sentence, or one sentence from a
                    local Ollama model when requested
        |
        v
outputs             dashboard, CSV/JSON logs, snapshots, and on
                    crash an insurance pack with SHA-256 hashes
```

The vision code runs on every processed frame because it is cheap.
The optional LLM only sees detected events, never raw frames, which
keeps the whole pipeline usable on an ordinary laptop and offline.

Deployment design: the intended arrangement is a sidecar. The camera
vendor's own app keeps doing whatever it already does, and this
process monitors alongside it on a local machine, flagging events.
The code in this repository is that standalone monitoring process. It
reads a webcam, a file, or an RTSP stream directly. It does not
integrate with the Mi Home app or any other vendor app.

## Limitations

- This is motion detection, not person detection. Curtains, pets,
  shadows and light changes can trigger events. The pixel threshold,
  minimum changed-pixel count, zone restriction and cooldown reduce
  false positives, and a human still verifies every alert.
- The demo scenes are synthetic rectangles. They prove the pipeline
  end to end, not detection quality on real footage. No accuracy
  benchmark is claimed.
- Live use with a Xiaomi 360 camera depends on the model exposing an
  RTSP stream. Many Mi Home models keep the stream inside the app and
  expose no RTSP, in which case this code cannot read that feed and a
  webcam or recorded clip is the fallback.
- The zone, thresholds and timings are fixed defaults in code, not a
  configuration interface.
- The crash pattern is a visual heuristic. A covered lens or a sudden
  scene change followed by stillness can resemble it, and a real
  crash with continued movement after impact will not match it.
- Risk scores are fixed values per event type, not a calibrated
  probability.
- The insurance pack is a starting document for the owner to complete
  and send. Nothing is submitted to any insurer automatically.

## Roadmap

Future work, none of it built yet:

- A small person-detection model such as YOLO-nano will separate
  people from pets, curtains and light changes.
- Pose estimation will add fall detection for hospital wards.
- Phone notifications with snapshots will replace checking the
  dashboard after the fact.
- GPS and speed inputs will fill more of the insurance pack from the
  vehicle instead of by hand.
- Multi-camera monitoring will run several feeds from one dashboard.

## Licence

MIT. See [LICENSE](LICENSE).
