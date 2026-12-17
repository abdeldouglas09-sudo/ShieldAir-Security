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
    profiles.py          perimeter intrusion, unauthorized vehicles, crowd density / surge, loitering
    pipeline.py          frame -> privacy mask -> detector -> georeference -> profiles
    yolo.py              Ultralytics YOLOv8 + ByteTrack (optional dependency, lazy import)
  fleet/                 N-drone orchestration
    coverage.py          how many continuous stations N drones can hold; station patrol loops
    rotation.py          shift timetable + relief choice (battery first, then least flown)
    orchestrator.py      live loop: launches, patrols, handovers, alert verification, takeover, link loss
  comms/                 HMAC webhook signing, short-lived scoped video-stream tokens
  notifications/         alert routing, dedup, escalation, signed HTTPS webhooks
  config.py              site YAML -> objects (secrets only from env vars)
  service.py             the one module that wires the packages together
configs/                 example sites: apartment, warehouse, event
tests/                   pytest suite
```

Dependencies only point "down": `flight`, `privacy`, `vision` and `notifications` never import
`fleet` or `service`, and a test enforces it.

## Fleet size is N

Nothing assumes four drones. Holding one station continuously takes
`(flight + charge) / (flight - 2 * transit)` drones, so N drones (minus spares) hold
`floor((N - spares) / that)` stations. With the example spec, 3 drones hold one station, 6 hold
two, 20 hold six. `python -m shieldair plan <config>` prints the shift timetable and coverage.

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
python -m shieldair check configs/warehouse.example.yaml
python -m shieldair plan  configs/apartment.example.yaml --hours 8
python -m shieldair sim   configs/event.example.yaml --minutes 120
pip install ultralytics lap opencv-python-headless  # ground-station inference
```

Numbers marked GUESS in the code (endurance, charge time, crowd density levels, dwell times) need
tuning with logged flights and site footage before field use.
