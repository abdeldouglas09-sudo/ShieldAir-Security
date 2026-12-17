"""Real drone over MAVLink (ArduPilot / ArduCopter, also SITL). Ported from agrishield-core.

Works with any link pymavlink understands: a USB telemetry radio
("/dev/ttyUSB0", "COM5"), UDP ("udpin:0.0.0.0:14550" from MAVProxy / Mission
Planner / SITL, "udpout:192.168.4.1:14550" for WiFi bridges that wait for the
ground station to speak first) or TCP ("tcp:127.0.0.1:5760" for SITL).

pymavlink does the wire work: MAVLink 1 and 2, checksums (CRC_EXTRA),
truncated MAVLink 2 payloads and message signing. This module adds what an
unattended ground station needs on top:

* a 1 Hz GCS heartbeat, so ArduPilot's GCS failsafe (FS_GCS_ENABLE) can bring
  the drone home if this computer dies or the link drops;
* a lock on ONE vehicle (the first autopilot heard, or `target_sysid`), so two
  drones sharing a radio or a mavlink-router are never merged;
* link health: heartbeat age, packet loss, and a watchdog that reopens a
  serial / TCP link that went silent (unplugged radio, SITL restart);
* commands with COMMAND_ACK + retries, mode changes that are confirmed by the
  next heartbeat, and tracking of *who* changed the mode, so a pilot flipping
  the RC mode switch is seen as a takeover;
* RTL, LAND, BRAKE/hold, abort, disarm (with force), and mission upload
  (MISSION_COUNT / MISSION_REQUEST_INT / MISSION_ITEM_INT / MISSION_ACK).
"""

from __future__ import annotations

import hashlib
import logging
import os
import queue
import threading
import time

# Speak MAVLink 2 from the first byte: needed for signing and the norm on ArduPilot 4.x.
os.environ.setdefault("MAVLINK20", "1")

from pymavlink import mavutil  # noqa: E402

from .vehicle import OUR_SOURCE, PILOT_MODES, Telemetry, Vehicle  # noqa: E402

if mavutil.mavlink.WIRE_PROTOCOL_VERSION != "2.0":  # mavutil was imported earlier without MAVLINK20
    mavutil.set_dialect(mavutil.current_dialect)

log = logging.getLogger(__name__)

mavlink = mavutil.mavlink

# ArduCopter flight modes (ArduCopter/mode.h), used when pymavlink cannot work out the mapping.
COPTER_MODES = {
    "STABILIZE": 0, "ACRO": 1, "ALT_HOLD": 2, "AUTO": 3, "GUIDED": 4, "LOITER": 5,
    "RTL": 6, "CIRCLE": 7, "LAND": 9, "DRIFT": 11, "SPORT": 13, "POSHOLD": 16, "BRAKE": 17,
    "SMART_RTL": 21, "FLOWHOLD": 22, "AUTO_RTL": 27,
}

HEARTBEAT_TIMEOUT_S = 3.0
# How long after asking for a mode we still credit a matching heartbeat to ourselves.
MODE_CREDIT_S = 8.0
# Serial / TCP link with no bytes for this long is closed and reopened.
STALE_LINK_S = 10.0
ARM_FORCE_MAGIC = 21196
INT16_MAX = 32767


def signing_key(secret: str) -> bytes:
    """32-byte signing key from config: 64 hex characters, or a passphrase hashed
    with SHA-256 (the same as Mission Planner / MAVProxy `signing setup <passphrase>`)."""
    s = secret.strip()
    try:
        raw = bytes.fromhex(s)
        if len(raw) == 32:
            return raw
    except ValueError:
        pass
    return hashlib.sha256(s.encode("utf-8")).digest()


class MavlinkVehicle(Vehicle):
    kind = "mavlink"

    def __init__(
        self,
        connection: str,
        baud: int = 57600,
        *,
        target_sysid: int | None = None,
        source_system: int = 255,
        source_component: int = 190,
        signing_secret: str = "",
        require_signing: bool = False,
    ):
        self.connection = connection
        self.baud = baud
        self.source_system = source_system
        self.source_component = source_component
        self._signing_key = signing_key(signing_secret) if signing_secret else None
        self._require_signing = require_signing and self._signing_key is not None
        self.master: mavutil.mavfile | None = None
        self._send_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._ack_cond = threading.Condition()
        self._acks: dict[int, tuple[int, float]] = {}  # command -> (result, time)
        self._mission_q: queue.Queue = queue.Queue()
        self._mission_upload_active = False
        self._t = Telemetry()
        self._last_hb = 0.0
        self._last_rx = 0.0
        self._fixed_sysid = target_sysid
        self._target_system: int | None = target_sysid
        self._target_component = 1
        self._streams_requested = False
        self._home_requested_at = 0.0
        self._home_refresh_at: float | None = None   # re-read home after arming (ArduPilot resets it then)
        self._requested_mode: tuple[str, float] | None = None
        self._reconnects = 0
        self._other_systems: set[int] = set()
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def start(self) -> None:
        self._stop.clear()
        self._threads = [
            threading.Thread(target=self._reader, name="mav-reader", daemon=True),
            threading.Thread(target=self._gcs_heartbeat, name="mav-heartbeat", daemon=True),
        ]
        for t in self._threads:
            t.start()

    def stop(self) -> None:
        self._stop.set()
        for t in self._threads:
            t.join(timeout=3)
        self._close_master()

    # ── Telemetry ─────────────────────────────────────────────────────────────

    def telemetry(self) -> Telemetry:
        with self._state_lock:
            t = Telemetry(**self._t.to_dict())
        age = time.monotonic() - self._last_hb if self._last_hb else None
        t.connected = age is not None and age < HEARTBEAT_TIMEOUT_S
        t.link_ok = t.connected and self.master is not None
        t.heartbeat_age_s = round(age, 2) if age is not None else None
        return t

    def link_health(self) -> dict:
        t = self.telemetry()
        m = self.master
        received = getattr(m, "mav_count", 0) if m else 0
        lost = getattr(m, "mav_loss", 0) if m else 0
        total = received + lost
        return {
            "transport": self.connection,
            "open": m is not None,
            "link_ok": t.link_ok,
            "heartbeat_age_s": t.heartbeat_age_s,
            "target_sysid": self._target_system,
            "other_systems": sorted(self._other_systems),
            "packets_received": received,
            "packets_lost": lost,
            "loss_pct": round(100.0 * lost / total, 1) if total else 0.0,
            "reconnects": self._reconnects,
            "signing": "required" if self._require_signing else ("on" if self._signing_key else "off"),
        }

    # ── Commands ──────────────────────────────────────────────────────────────

    def set_mode(self, mode: str) -> bool:
        mode = mode.upper()
        if self.telemetry().mode == mode:
            with self._state_lock:
                self._t.mode_source = OUR_SOURCE
                self._t.rc_override = False
            return True
        number = self._mode_number(mode)
        if number is None:
            log.error("unknown flight mode %s", mode)
            return False
        self._requested_mode = (mode, time.monotonic())
        result = self._command(mavlink.MAV_CMD_DO_SET_MODE, mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, number)
        if result not in (None, mavlink.MAV_RESULT_ACCEPTED, mavlink.MAV_RESULT_IN_PROGRESS):
            log.warning("autopilot refused mode %s (result %s)", mode, result)
            self._requested_mode = None
            return False
        return self._wait(lambda t: t.mode == mode, 5.0)

    def arm(self) -> bool:
        if self.telemetry().armed:
            return True
        result = self._command(mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 1)
        if result not in (None, mavlink.MAV_RESULT_ACCEPTED, mavlink.MAV_RESULT_IN_PROGRESS):
            log.error("arming rejected by autopilot (result %s): check pre-arm messages", result)
            return False
        return self._wait(lambda t: t.armed, 10.0)

    def disarm(self, force: bool = False) -> bool:
        if not self.telemetry().armed:
            return True
        result = self._command(mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 0, ARM_FORCE_MAGIC if force else 0)
        if result not in (None, mavlink.MAV_RESULT_ACCEPTED, mavlink.MAV_RESULT_IN_PROGRESS):
            log.error("disarm rejected (result %s)%s", result, "" if force else ": in the air? use force")
            return False
        return self._wait(lambda t: not t.armed, 5.0)

    def takeoff(self, alt_m: float) -> bool:
        result = self._command(mavlink.MAV_CMD_NAV_TAKEOFF, 0, 0, 0, 0, 0, 0, alt_m)
        return result in (mavlink.MAV_RESULT_ACCEPTED, mavlink.MAV_RESULT_IN_PROGRESS)

    def goto(self, lat: float, lon: float, alt_m: float) -> bool:
        if self.master is None or self._target_system is None:
            return False
        type_mask = 0b0000_1111_1111_1000  # use position only
        try:
            with self._send_lock:
                self.master.mav.set_position_target_global_int_send(
                    0,
                    self._target_system,
                    self._target_component,
                    mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT,
                    type_mask,
                    int(lat * 1e7),
                    int(lon * 1e7),
                    float(alt_m),
                    0, 0, 0, 0, 0, 0, 0, 0,
                )
        except Exception as exc:
            log.warning("goto send failed: %s", exc)
            return False
        return True

    def set_speed(self, speed_ms: float) -> bool:
        result = self._command(mavlink.MAV_CMD_DO_CHANGE_SPEED, 1, speed_ms, -1, 0)
        return result == mavlink.MAV_RESULT_ACCEPTED

    def look_at(self, lat: float, lon: float) -> bool:
        result = self._command(mavlink.MAV_CMD_DO_SET_ROI_LOCATION, 0, 0, 0, 0, lat, lon, 0)
        if result != mavlink.MAV_RESULT_ACCEPTED:  # older firmware
            result = self._command(mavlink.MAV_CMD_DO_SET_ROI, 0, 0, 0, 0, lat, lon, 0)
        return result == mavlink.MAV_RESULT_ACCEPTED

    def set_relay(self, relay: int, on: bool) -> bool:
        return self._command(mavlink.MAV_CMD_DO_SET_RELAY, relay, 1 if on else 0, 0, 0, 0, 0, 0) \
            == mavlink.MAV_RESULT_ACCEPTED

    def set_servo(self, channel: int, pwm: int) -> bool:
        return self._command(mavlink.MAV_CMD_DO_SET_SERVO, channel, pwm, 0, 0, 0, 0, 0) \
            == mavlink.MAV_RESULT_ACCEPTED

    def rtl(self) -> bool:
        return self.set_mode("RTL")

    def land(self) -> bool:
        return self.set_mode("LAND")

    def hold(self) -> bool:
        # BRAKE stops dead and holds without GPS-drifting; LOITER is the fallback on frames without it.
        return self.set_mode("BRAKE") or self.set_mode("LOITER")

    def abort(self, reason: str = "") -> bool:
        log.warning("mission abort%s", f": {reason}" if reason else "")
        self.hold()
        if self.telemetry().landed is True or not self.telemetry().armed:
            return True
        return self.rtl()

    # ── Missions ──────────────────────────────────────────────────────────────

    def upload_mission(self, points: list[tuple[float, float, float]], *, takeoff_alt_m: float | None = None,
                       rtl_at_end: bool = True, timeout_s: float = 20.0) -> bool:
        """Upload takeoff + waypoints (+ RTL). Item 0 is ArduPilot's home slot."""
        if self.master is None or self._target_system is None:
            return False
        if not points:
            return False
        t = self.telemetry()
        home = (t.home_lat or t.lat or 0.0, t.home_lon or t.lon or 0.0)
        alt0 = takeoff_alt_m if takeoff_alt_m is not None else points[0][2]
        rel = mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT
        items: list[tuple[int, int, float, float, float]] = [
            # (frame, command, lat, lon, alt) ; params 1-4 are zero for all of these
            (mavlink.MAV_FRAME_GLOBAL_INT, mavlink.MAV_CMD_NAV_WAYPOINT, home[0], home[1], 0.0),
            (rel, mavlink.MAV_CMD_NAV_TAKEOFF, 0.0, 0.0, float(alt0)),
        ]
        items += [(rel, mavlink.MAV_CMD_NAV_WAYPOINT, lat, lon, float(alt)) for lat, lon, alt in points]
        if rtl_at_end:
            items.append((rel, mavlink.MAV_CMD_NAV_RETURN_TO_LAUNCH, 0.0, 0.0, 0.0))

        while not self._mission_q.empty():
            self._mission_q.get_nowait()
        self._mission_upload_active = True
        try:
            with self._send_lock:
                self.master.mav.mission_count_send(self._target_system, self._target_component, len(items),
                                                   mavlink.MAV_MISSION_TYPE_MISSION)
            deadline = time.monotonic() + timeout_s
            last_sent = time.monotonic()
            while time.monotonic() < deadline and not self._stop.is_set():
                try:
                    msg = self._mission_q.get(timeout=0.5)
                except queue.Empty:
                    if time.monotonic() - last_sent > 3.0:  # nothing asked for: resend the count
                        with self._send_lock:
                            self.master.mav.mission_count_send(self._target_system, self._target_component,
                                                               len(items), mavlink.MAV_MISSION_TYPE_MISSION)
                        last_sent = time.monotonic()
                    continue
                mtype = msg.get_type()
                if mtype in ("MISSION_REQUEST_INT", "MISSION_REQUEST"):
                    seq = int(msg.seq)
                    if seq >= len(items):
                        log.error("autopilot asked for mission item %d of %d", seq, len(items))
                        return False
                    frame, cmd, lat, lon, alt = items[seq]
                    with self._send_lock:
                        self.master.mav.mission_item_int_send(
                            self._target_system, self._target_component, seq, frame, cmd,
                            0, 1, 0, 0, 0, 0, int(lat * 1e7), int(lon * 1e7), alt,
                            mavlink.MAV_MISSION_TYPE_MISSION,
                        )
                    last_sent = time.monotonic()
                elif mtype == "MISSION_ACK":
                    if msg.type == mavlink.MAV_MISSION_ACCEPTED:
                        log.info("mission uploaded: %d items", len(items))
                        return True
                    log.error("mission rejected by autopilot (MAV_MISSION_RESULT %s)", msg.type)
                    return False
            log.error("mission upload timed out")
            return False
        except Exception as exc:
            log.error("mission upload failed: %s", exc)
            return False
        finally:
            self._mission_upload_active = False

    def start_mission(self) -> bool:
        if not self.set_mode("AUTO"):
            return False
        result = self._command(mavlink.MAV_CMD_MISSION_START, 0, 0)
        return result in (None, mavlink.MAV_RESULT_ACCEPTED, mavlink.MAV_RESULT_IN_PROGRESS)

    # ── Internals ─────────────────────────────────────────────────────────────

    def _mode_number(self, mode: str) -> int | None:
        mapping: dict = {}
        if self.master is not None:
            try:
                mapping = self.master.mode_mapping() or {}
            except Exception:
                mapping = {}
        return mapping.get(mode, COPTER_MODES.get(mode))

    def _wait(self, pred, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and not self._stop.is_set():
            if pred(self.telemetry()):
                return True
            time.sleep(0.05)
        return False

    def _command(self, command: int, *params: float, timeout: float = 3.0, retries: int = 2) -> int | None:
        """Send COMMAND_LONG and wait for its COMMAND_ACK. Returns the result or None."""
        if self.master is None or self._target_system is None:
            return None
        p = [float(x) for x in params] + [0.0] * (7 - len(params))
        for attempt in range(retries + 1):
            sent_at = time.monotonic()
            try:
                with self._send_lock:
                    self.master.mav.command_long_send(
                        self._target_system, self._target_component, command, attempt, *p[:7]
                    )
            except Exception as exc:
                log.warning("command %s send failed: %s", command, exc)
                return None
            with self._ack_cond:
                deadline = sent_at + timeout
                while True:
                    ack = self._acks.get(command)
                    if ack and ack[1] >= sent_at and ack[0] != mavlink.MAV_RESULT_IN_PROGRESS:
                        return ack[0]
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or self._stop.is_set():
                        break
                    self._ack_cond.wait(min(remaining, 0.5))
            ack = self._acks.get(command)
            if ack and ack[1] >= sent_at:  # only IN_PROGRESS seen
                return ack[0]
        log.warning("no COMMAND_ACK for command %s", command)
        return None

    def _connect(self) -> bool:
        try:
            log.info("connecting to drone: %s", self.connection)
            master = mavutil.mavlink_connection(
                self.connection, baud=self.baud, source_system=self.source_system,
                source_component=self.source_component, autoreconnect=True,
            )
            if self._signing_key is not None:
                allow = None if self._require_signing else (lambda _mav, _msgId: True)
                master.setup_signing(self._signing_key, sign_outgoing=True, allow_unsigned_callback=allow)
            self.master = master
            self._last_rx = time.monotonic()
            return True
        except Exception as exc:
            log.error("cannot open MAVLink connection %s: %s", self.connection, exc)
            self.master = None
            return False

    def _close_master(self) -> None:
        m, self.master = self.master, None
        if m is not None:
            try:
                m.close()
            except Exception:
                pass

    def _gcs_heartbeat(self) -> None:
        # ArduPilot's GCS failsafe expects a ground station heartbeat.
        while not self._stop.wait(1.0):
            if self.master is None:
                continue
            try:
                with self._send_lock:
                    self.master.mav.heartbeat_send(mavlink.MAV_TYPE_GCS, mavlink.MAV_AUTOPILOT_INVALID, 0, 0,
                                                   mavlink.MAV_STATE_ACTIVE)
            except Exception as exc:
                log.debug("heartbeat send failed: %s", exc)

    def _is_radio(self) -> bool:
        """A serial telemetry radio (e.g. LR900-F 915 MHz LoRa at 57600 baud): a few
        kB/s in both directions, so ask only for what we use."""
        c = self.connection.lower()
        return not any(c.startswith(p) for p in ("udp", "tcp"))

    def _request_streams(self) -> None:
        radio = self._is_radio()
        if radio:
            # Asking for MAV_DATA_STREAM_ALL would flood a LoRa link with IMU /
            # attitude messages and delay COMMAND_ACKs: only the groups we read.
            groups = ((mavlink.MAV_DATA_STREAM_POSITION, 2), (mavlink.MAV_DATA_STREAM_EXTENDED_STATUS, 1),
                      (mavlink.MAV_DATA_STREAM_EXTRA2, 1))
        else:
            groups = ((mavlink.MAV_DATA_STREAM_ALL, 4),)
        for stream, hz in groups:
            with self._send_lock:
                self.master.mav.request_data_stream_send(self._target_system, self._target_component, stream, hz, 1)
        # GLOBAL_POSITION_INT, SYS_STATUS, GPS_RAW_INT, VFR_HUD, BATTERY_STATUS, EXTENDED_SYS_STATE, WIND
        rates = ((33, 2), (1, 1), (24, 1), (74, 1), (147, 0.5), (245, 1), (168, 0.5)) if radio else \
            ((33, 4), (1, 1), (24, 1), (74, 4), (147, 1), (245, 1), (168, 1))
        for msg_id, hz in rates:
            with self._send_lock:
                self.master.mav.command_long_send(
                    self._target_system, self._target_component,
                    mavlink.MAV_CMD_SET_MESSAGE_INTERVAL, 0, msg_id, 1e6 / hz, 0, 0, 0, 0, 0,
                )

    def _request_home(self) -> None:
        with self._send_lock:
            self.master.mav.command_long_send(
                self._target_system, self._target_component,
                mavlink.MAV_CMD_REQUEST_MESSAGE, 0, 242, 0, 0, 0, 0, 0, 0,
            )

    def _is_udp_listener(self) -> bool:
        c = self.connection.lower()
        return c.startswith("udpin:") or c.startswith("udp:")

    def _reader(self) -> None:
        while not self._stop.is_set():
            if self.master is None and not self._connect():
                self._stop.wait(3.0)
                continue
            try:
                msg = self.master.recv_match(blocking=True, timeout=0.5)
            except Exception as exc:
                log.warning("MAVLink read error: %s", exc)
                self._stop.wait(1.0)
                continue
            now = time.monotonic()
            if msg is None:
                if self._streams_requested and now - self._last_hb > 10:
                    self._streams_requested = False  # ask again after the link comes back
                # A serial/TCP link that went quiet may be half-dead (radio unplugged and
                # replugged, SITL restarted): reopen it. A UDP listener just waits.
                if not self._is_udp_listener() and now - self._last_rx > STALE_LINK_S:
                    log.warning("no MAVLink data for %.0f s on %s, reopening", STALE_LINK_S, self.connection)
                    self._reconnects += 1
                    self._close_master()
                continue
            self._last_rx = now
            try:
                self._handle(msg, now)
            except Exception:
                log.exception("error handling %s", msg.get_type())

    def _handle(self, msg, now: float) -> None:
        mtype = msg.get_type()
        if mtype == "BAD_DATA":
            return
        src = msg.get_srcSystem()
        if mtype == "HEARTBEAT":
            if msg.type == mavlink.MAV_TYPE_GCS or msg.autopilot == mavlink.MAV_AUTOPILOT_INVALID:
                return  # another ground station, or a companion component
            if self._target_system is None:
                self._target_system = src
                log.info("locked onto drone system id %s", src)
            if src != self._target_system:
                if src not in self._other_systems:
                    self._other_systems.add(src)
                    log.info("ignoring heartbeats from another vehicle (system %s)", src)
                return
            self._target_component = msg.get_srcComponent()
            was_connected = (now - self._last_hb) < HEARTBEAT_TIMEOUT_S
            self._last_hb = now
            mode = mavutil.mode_string_v10(msg).upper()
            with self._state_lock:
                prev_mode = self._t.mode
                was_armed = self._t.armed
                self._t.sysid = src
                self._t.armed = bool(msg.base_mode & mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
                if self._t.armed and not was_armed:
                    self._home_refresh_at = now + 2.0
                self._t.mode = mode
                if mode != prev_mode:
                    req = self._requested_mode
                    ours = req is not None and req[0] == mode and now - req[1] < MODE_CREDIT_S
                    self._t.mode_source = OUR_SOURCE if ours else "external"
                    if ours:
                        self._requested_mode = None
                    elif prev_mode != "UNKNOWN":
                        log.warning("flight mode changed to %s by the pilot / autopilot (was %s)", mode, prev_mode)
                self._t.rc_override = self._t.mode_source == "external" and mode in PILOT_MODES
            if not was_connected:
                log.info("drone heartbeat received (system %s), mode %s", src, mode)
            if not self._streams_requested:
                self._streams_requested = True
                self._request_streams()
            refresh = self._home_refresh_at is not None and now >= self._home_refresh_at
            if (self._t.home_lat is None and now - self._home_requested_at > 5) or refresh:
                self._home_requested_at = now
                self._home_refresh_at = None
                self._request_home()
            return

        if self._target_system is None or src != self._target_system:
            return  # never mix in data from other vehicles on the same link

        if mtype in ("MISSION_REQUEST_INT", "MISSION_REQUEST", "MISSION_ACK"):
            if self._mission_upload_active:
                self._mission_q.put(msg)
            return
        if mtype == "COMMAND_ACK":
            with self._ack_cond:
                self._acks[msg.command] = (msg.result, time.monotonic())
                self._ack_cond.notify_all()
            return

        with self._state_lock:
            t = self._t
            if mtype == "GLOBAL_POSITION_INT":
                t.lat = msg.lat / 1e7
                t.lon = msg.lon / 1e7
                t.rel_alt_m = msg.relative_alt / 1000.0
                if msg.hdg != 65535:
                    t.heading_deg = msg.hdg / 100.0
            elif mtype == "VFR_HUD":
                t.groundspeed_ms = float(msg.groundspeed)
            elif mtype == "SYS_STATUS":
                if msg.battery_remaining >= 0:
                    t.battery_pct = float(msg.battery_remaining)
                if msg.voltage_battery not in (0, 65535):
                    t.voltage_v = msg.voltage_battery / 1000.0
            elif mtype == "BATTERY_STATUS":
                if getattr(msg, "id", 0) == 0 and msg.temperature != INT16_MAX:
                    t.battery_temp_c = msg.temperature / 100.0
            elif mtype == "WIND":
                t.wind_speed_ms = float(msg.speed)
                t.wind_dir_deg = float(msg.direction) % 360.0
            elif mtype == "EXTENDED_SYS_STATE":
                ls = int(msg.landed_state)
                t.landed = (None if ls == mavlink.MAV_LANDED_STATE_UNDEFINED
                            else ls == mavlink.MAV_LANDED_STATE_ON_GROUND)
            elif mtype == "GPS_RAW_INT":
                t.gps_fix = int(msg.fix_type)
                t.gps_sats = int(msg.satellites_visible) if msg.satellites_visible != 255 else 0
            elif mtype == "HOME_POSITION":
                t.home_lat = msg.latitude / 1e7
                t.home_lon = msg.longitude / 1e7
            elif mtype == "STATUSTEXT":
                text = msg.text if isinstance(msg.text, str) else msg.text.decode(errors="ignore")
                t.last_message = text.strip("\x00 ")
                log.info("autopilot: %s", t.last_message)
