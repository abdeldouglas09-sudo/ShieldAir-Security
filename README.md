# ShieldAir Security

Autonomous drone security platform for on-site security teams at apartment complexes, fenced
warehouses / industrial yards and large events. Twin project of
[agrishield-core](https://github.com/abdeldouglas09-sudo/agrishield-core): it reuses the same flight
foundations (ArduPilot, pymavlink, Python ground station, ground-based YOLOv8 on RGB / thermal) and
adds security detection profiles, privacy controls and alerting. Nothing here imports AgriShield or
carries its agricultural / hog logic; the shared flight code was ported, not linked.

## Layout

```
shieldair/
  geo.py                 GPS <-> local metres, polygon helpers (shared)
  flight/                flight control
    vehicle.py           Vehicle interface + Telemetry (same contract as agrishield-core)
    mavlink.py           ArduPilot over pymavlink: GCS heartbeat, ACK/retry, signing, mission upload
    sim.py               deterministic stepped simulator (tests, demos)
    energy.py            battery planning: must-leave / call-relief thresholds, launch blockers
    guard.py             GuardedVehicle: airspace, altitude, speed and pilot-wins limits on every command
  privacy/
    airspace.py          geofence, no-fly, residential privacy standoffs, quiet hours, corridors, routing
    masking.py           windows / balconies projected into each frame and blacked out before inference
  vision/                ground-station AI
    detection.py         Detection, SecurityEvent, georeferencing
    profiles.py          perimeter intrusion, unauthorized vehicles, crowd density / surge, loitering,
                         optional fixed-camera weapon profile; multi-frame confirmation (TrackConfirmer)
    conditions.py        day / night IR / thermal detection and per-condition thresholds
    pipeline.py          frame -> condition -> privacy mask -> detector -> georeference -> profiles
    evidence.py          per-alert masked snapshot, short clip and metadata
    yolo.py              Ultralytics YOLOv8 + ByteTrack (optional dependency, lazy import)
    live.py              video file / RTSP / webcam input, live masking, annotated masked output
  fleet/                 N-drone orchestration
    coverage.py          how many continuous stations N drones can hold; station patrol loops
    rotation.py          shift timetable + relief choice (battery first, then least flown)
    orchestrator.py      live loop: launches, patrols, handovers, alert verification, takeover, link loss
  comms/                 HMAC webhook signing, short-lived scoped video-stream tokens
  notifications/         alert routing, dedup, escalation, signed HTTPS webhooks
  config.py              site YAML -> objects (secrets only from env vars)
  service.py             the one module that wires the packages together
config/site_profile.yaml documented template of every site field
config/examples/         complete apartment, warehouse and event sites
tests/                   pytest suite
```

Dependencies only point "down": `flight`, `privacy`, `vision` and `notifications` never import
`fleet` or `service`, and a test enforces it.

## Fleet size is N

Nothing assumes four drones. Holding one station continuously takes
`(airborne per sortie + charge) / (on-station time per sortie)` drones, so N drones (minus spares)
hold `floor((N - spares) / that)` stations. Charging decides most of it: with the 6S defaults one
station needs about 6 drones on 60-minute pad charging, or about 2 with 10-minute pack swaps.
`python -m shieldair plan <config>` prints the shift timetable and coverage.

## Battery (6S)

Defaults match the ShieldAir 6S platform (10 Ah LiPo, ~26 min to empty at patrol cruise; measure
yours and set `endurance_min`). The relief is launched at **32 %** (`handoff_pct`, 30-35) and a
drone heads home at **22 %** (`return_pct`, 20-25). Both are floors: a drone far from its pad,
in a headwind or on a hot pack calls its relief and turns home earlier. If the autopilot reports
no percentage, the pack voltage is used. `python -m shieldair check` prints matching ArduPilot
`BATT_*` failsafe values (BATT_LOW at 21.0 V / 18 %), set below ShieldAir's levels, so the ground
station always brings drones home along the corridors first.

## Privacy and safety for populated sites

* **Corridors.** Apartment and event sites fly only inside approved corridors; routes are planned
  through transit nodes and the guard refuses any command that leaves them.
* **Residential standoffs.** Buildings are `privacy` zones: no flight within `standoff_m` of the
  facades unless above `min_alt_m`.
* **Window / balcony masking.** Facades are projected into every frame from the drone pose and
  zeroed before the detector, the recorder or the stream see them. Detections mostly inside the
  mask are dropped. With masking on and no pose, the whole frame is blacked out.
* **Noise.** `quiet` zones raise the altitude floor during quiet hours and forbid hovering
  stations there; apartment and event sites default to 8 m/s.
* **Never over crowds.** At events every crowd zone automatically becomes a no-fly zone with a
  standoff.
* **Pilot wins.** An RC takeover is never overridden; RTL / LAND are always allowed.
* **Secure alerts and video.** Webhooks are HTTPS-only and HMAC-signed with replay protection;
  only privacy-masked imagery can be attached; live video uses short-lived tokens scoped to one
  stream and revocable.

ArduPilot's own failsafes (`FENCE_*`, `BATT_FS_*`, `FS_GCS_ENABLE`) and MAVLink 2 signing must still
be configured on every airframe. This software adds to them.

## Running

```bash
pip install -r requirements.txt pytest
python -m pytest                                     # full suite, no hardware or GPU needed
python -m shieldair check config/site_profile.yaml   # validate a site, coverage, ArduPilot BATT_* values
python -m shieldair plan  config/examples/apartment.yaml --hours 8
python -m shieldair sim   config/examples/event.yaml --minutes 120
```

New site: copy `config/site_profile.yaml` (every field is documented there), edit, run `check`.
Unknown keys are rejected, so typos fail loudly.

## Testing the detector on video or a Tapo camera

Step-by-step session with clips, a live Tapo, a local signed-webhook receiver and expected results:
[docs/MORNING_TEST_CHECKLIST.md](docs/MORNING_TEST_CHECKLIST.md).

```bash
pip install ultralytics lap opencv-python-headless
# recorded clip, no site: detections only, written to a masked/annotated video
python -m shieldair detect --source clip.mp4 --out checked.mp4
# a camera from the site profile, live preview (q to quit), events as JSON lines
export TAPO_USER=... TAPO_PASS=...      # Tapo app > Advanced Settings > Camera Account
python -m shieldair detect config/site_profile.yaml --camera garage-tapo --show --events events.jsonl
# thermal footage with its own weights, every 2nd frame, at a given local hour
python -m shieldair detect site.yaml --source night.mp4 --sensor thermal --thermal-model thermal.pt --every 2 --hour 23
# send real, HMAC-signed alerts to the site's channels and save evidence (default: print only)
python -m shieldair detect site.yaml --camera garage-tapo --alerts --evidence evidence/
# check night thresholds on a day clip, or a custom weapon model on a close camera
python -m shieldair detect site.yaml --camera garage-tapo --source day.mp4 --condition night
python -m shieldair detect site.yaml --camera entry-tapo --weapon-model weapons.pt --alerts
# operator review of possible-weapon alerts (signed requests to the running detect)
python -m shieldair review site.yaml --list
python -m shieldair review site.yaml <alert id> --confirm --by guard-7 --reason "handgun visible in clip"
```

False-alarm controls: intrusions need a track seen in `confirm_frames` frames over `confirm_s`
(3 frames / 1 s by default in site profiles) and repeat at most every `repeat_s`; the router
merges repeats of the same kind + zone within `cooldown_s`. Thresholds switch per frame between
`day`, `night` (IR night mode or dark video) and `thermal` (`vision:` section of the site profile).

Weapons: stock COCO YOLOv8 has no gun class. The `weapon` profile runs only on fixed cameras it
lists (never on drones or thermal cameras), needs a custom model (`--weapon-model`), and every
event is `possible_weapon`, CRITICAL, review `pending`: it reaches `notifications.dispatch_channels`
only after an operator confirms it with `shieldair review`. That command sends an HMAC-signed
request to the review endpoint (`notifications.review`) that `detect --alerts` runs. Each confirm,
reject and refused request is appended to `review_audit.jsonl` with the operator, UTC time and
reason. The config loader enforces this setup. A weapon profile needs non-empty
`dispatch_channels`, at least one routed channel that isn't a dispatch channel (where reviewers
see pending alerts) and `notifications.review.secret_env`. Every camera the profile lists must use
an RTSP main stream (Tapo `/stream1`), not a substream, file or webcam. To test with a recorded
clip, pass `detect --source clip.mp4 --allow-clip-replay`; replays can't be combined with
`--alerts`. `fleet.investigate_on_pending_review` (default true) decides whether a drone goes to
observe a pending alert from legal airspace before anyone confirms it. No accuracy is claimed for
any of this until it is measured on the site's own footage.

Privacy masks are applied to every frame before the model sees it: projected window / balcony
facades, the camera's fixed `image_masks`, and (with `mask_outside_site`) everything whose line
of sight leaves the property, sky included. The preview and the output video only ever show the
masked frame. Tapo RTSP paths are `/stream1` (main) and `/stream2` (sub stream, lighter on CPU).
Camera passwords come from `${ENV}` variables and are never printed.

Numbers marked GUESS in the code (endurance, charge time, crowd density levels, dwell times) need
tuning with logged flights and site footage before field use.
