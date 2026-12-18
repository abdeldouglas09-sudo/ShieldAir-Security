# Morning Test Checklist: detection, alerts and evidence

These steps check, on your own clips and your Tapo, what the code does. They don't measure accuracy.
Write down what you see, because those notes are the first real evidence of how well detection works.
Only record and test on property you control, with the consent of anyone in the footage.

## Prepare first

**Environment variables** (set them in the shell, never in a file you commit):

| Variable | Needed for | Value |
|---|---|---|
| `TAPO_USER`, `TAPO_PASS` | any Tapo RTSP test | Tapo app > camera > Advanced Settings > Camera Account |
| `SHIELDAIR_DISPATCH_SECRET` | `--alerts` and the local receiver | 32+ characters: `python -c 'import secrets; print(secrets.token_hex(32))'` |

Use `read -rs TAPO_PASS; export TAPO_PASS` so the password stays out of your shell history.
`SHIELDAIR_SIGNING_SA2` is only for flying the MAVLink drone, not for these tests.

**Config file**: `cp config/site_profile.yaml config/sites/home.yaml`, then edit:

- `site.home`, `site.boundary`: your property.
- `cameras[garage-tapo]`: Tapo IP, `position`, `height_m`, `heading_deg`, `pitch_down_deg`. Without a pose the zone
  profiles stay quiet. Delete `entry-tapo`, and the `weapon` profile that uses it, unless you have weapon weights.
  Keep the weapon profile and the loader requires `notifications.dispatch_channels` and `notifications.review`.
- The `perimeter` profile `polygon`: an area of your yard the camera can see.
- `notifications.channels[dispatch].url`: `http://127.0.0.1:8765/alerts` for testing (plain HTTP works only for localhost).
- `evidence.dir`: e.g. `out/evidence`.

**Tapo settings**: give it a fixed IP (a DHCP reservation), turn patrol and auto-tracking OFF (a moving camera breaks
the pose and the privacy masks), and set night vision to auto so you can capture IR.

**Tools**: Python 3.11+, `ffmpeg`, `jq`. The first run downloads `yolov8n.pt`, so it needs internet. Thermal or
weapon tests need your own weights files.

**Clips to record** (in `clips/`, 1-3 min each, from the Tapo's main stream):

| Clip | What should happen |
|---|---|
| `day_walkin.mp4`: walk from outside into the perimeter polygon and stay 60 s | approach, then intrusion; at most 1 intrusion event per 30 s |
| `night_ir_walkin.mp4`: the same walk at night in IR mode | the same, with `conditions {'night': ...}` in the summary |
| `day_passby.mp4`: cross the polygon's corner in under 1 s | no intrusion event (it needs 3 frames over 1 s) |
| `night_empty_30min.mp4`: nobody in view (insects, rain, headlights welcome) | ideally 0 events; count what you get, since that is your false-alarm baseline |
| `day_loiter.mp4`: stand still in a loitering zone 6+ min (use `--hour 23`) | one loitering event |
| `privacy_check.mp4`: a frame that includes a neighbour window / street | those areas are black in every output |
| `thermal_walk.mp4` (only if you have a thermal camera) | `conditions {'thermal': ...}` |

```bash
ffmpeg -rtsp_transport tcp -i "rtsp://$TAPO_USER:$TAPO_PASS@<tapo-ip>:554/stream1" -t 120 -c copy clips/day_walkin.mp4
```

## 1. Install and run the test suite

```bash
git checkout main && git pull
python -m venv .venv && source .venv/bin/activate
pip install -e ".[vision,dev]"
python -m pytest -q            # expect: 132 passed
ruff check shieldair tests scripts
python -m shieldair check config/sites/home.yaml     # must show "garage-tapo: rgb, pose set, privacy masked"
```

## 2. Clip tests (day / IR / thermal, confirmation, privacy)

`--hour 23` forces armed hours, and `-v` logs what happens. Each run ends with a summary line on stderr:
frames, detections, events by kind, frames per condition, then the alerts list.

```bash
mkdir -p out
S=config/sites/home.yaml

# day
python -m shieldair detect $S --camera garage-tapo --source clips/day_walkin.mp4 --hour 23 \
  --out out/day.mp4 --events out/day.jsonl --no-evidence -v
# IR night: the summary should say conditions {'night': ...}
python -m shieldair detect $S --camera garage-tapo --source clips/night_ir_walkin.mp4 --hour 23 \
  --out out/night.mp4 --events out/night.jsonl --no-evidence
# night thresholds on a day clip (shows how much the stricter night floor removes)
python -m shieldair detect $S --camera garage-tapo --source clips/day_walkin.mp4 --hour 23 --condition night --no-evidence
# multi-frame confirmation: expect no perimeter_intrusion here
python -m shieldair detect $S --camera garage-tapo --source clips/day_passby.mp4 --hour 23 --events out/passby.jsonl --no-evidence
# false-alarm baseline
python -m shieldair detect $S --camera garage-tapo --source clips/night_empty_30min.mp4 --hour 23 --every 2 \
  --events out/empty.jsonl --no-evidence
# thermal (only with thermal footage + weights)
python -m shieldair detect $S --source clips/thermal_walk.mp4 --sensor thermal --thermal-model <thermal.pt> \
  --hour 23 --out out/thermal.mp4 --no-evidence

# count events per kind: one person staying 60 s should give about 2 intrusion events, not hundreds
for f in out/*.jsonl; do echo "$f"; jq -r .kind "$f" | sort | uniq -c; done
```

**Privacy**: open `out/day.mp4` and `out/night.mp4`, and run `privacy_check.mp4` the same way. Windows, balconies, the
street, neighbours and the sky must be black in every frame. The bottom-left corner shows the condition and the
mask percentage.

## 3. Alerts and evidence without flooding

Terminal A, the local receiver. It verifies each HMAC signature and prints one line per delivery:

```bash
export SHIELDAIR_DISPATCH_SECRET=...      # same value in both terminals
python scripts/webhook_receiver.py --port 8765 --log out/alerts_received.jsonl
```

Terminal B:

```bash
python -m shieldair detect $S --camera garage-tapo --source clips/day_walkin.mp4 --hour 23 --alerts --evidence out/evidence
jq -r '[.event, .alert.kind, .alert.zone] | @tsv' out/alerts_received.jsonl | sort | uniq -c
ls out/evidence/garage-tapo/*/            # snapshot.jpg  clip.mp4  meta.json
jq '{kind, condition, confidence, privacy_masked, recorded_at_utc}' out/evidence/garage-tapo/*/meta.json
```

What to expect:

- One `created` per kind + zone, followed by an `evidence` event that lists the three file paths.
- Repeats inside `notifications.cooldown_s` (120 s) show up as a higher `x<occurrences>` count, not as new alerts.
- HIGH alerts that nobody acknowledges get up to 3 `escalated` deliveries, `escalate_after_s` (90 s) apart. That is
  expected. Nothing in the CLI acknowledges alerts.
- No `REJECTED` lines in terminal A.
- `snapshot.jpg` and `clip.mp4` are masked like the output video, and `meta.json` says `"privacy_masked": true`.
- Without `--alerts`, the summary says `alerts: local only` and terminal A gets nothing.

## 4. Live Tapo stream

```bash
# preview on the sub stream (lighter on CPU): walk into the polygon, q to quit
python -m shieldair detect $S --camera garage-tapo --hour 23 --show
# 10 minutes live with alerts + evidence, main stream, every 2nd frame
python -m shieldair detect $S --camera garage-tapo --hour 23 --alerts --evidence out/evidence \
  --source 'rtsp://${TAPO_USER}:${TAPO_PASS}@<tapo-ip>:554/stream1' --every 2 --events out/live.jsonl
```

Keep the single quotes in the `--source` line. ShieldAir fills in `${...}` itself, so the password never reaches your
shell history, and logs show it as `***`. Repeat after dark to check that the condition switches to `night`.

## 5. Weapon profile (optional, custom weights only)

Stock YOLOv8 has no gun class. Without `--weapon-model`, the `entry-tapo` run only prints a warning. With your own
weights, run it on a close camera's main stream (`/stream1`; the loader refuses `stream2`):

```bash
export SHIELDAIR_REVIEW_SECRET="$(python -c 'import secrets; print(secrets.token_hex(32))')"
export SHIELDAIR_RESPONDER_SECRET=...      # the responders (dispatch) channel's webhook secret
python -m shieldair detect $S --camera entry-tapo --weapon-model <weapons.pt> --alerts --evidence out/evidence
# a recorded clip instead (local test only, never with --alerts):
python -m shieldair detect $S --camera entry-tapo --weapon-model <weapons.pt> --source clips/door.mp4 --allow-clip-replay --review
```

Any hit is `possible_weapon`, CRITICAL, `review=pending`. It never reaches `dispatch_channels` until a person confirms it.
In a second terminal (same `SHIELDAIR_REVIEW_SECRET`):

```bash
python -m shieldair review $S --list
python -m shieldair review $S <alert id> --confirm --by <your name> --reason "what you saw in the evidence"
python -m shieldair review $S <alert id> --reject  --by <your name> --reason "umbrella, not a gun"
tail -n 3 review_audit.jsonl
```

Check that only `--confirm` makes the responders channel receive a `confirmed` event.

## Write down for each run

Clip, lighting, distance, stream, real events caught, missed events, false events per hour, and the
`conditions {...}` line. Tune `vision.conditions`, `min_confidence`, `confirm_frames` / `confirm_s` and `repeat_s`
from those numbers, not from these defaults.
