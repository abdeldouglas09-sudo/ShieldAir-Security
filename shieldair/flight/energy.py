"""Battery planning for one airframe (ported from agrishield-core fleet/energy + handover).

Defaults are for the ShieldAir 6S platform: ~4.5 kg quad on a 6S 10 Ah LiPo.
Three battery levels drive a drone on station:

    handoff_pct   (30-35 %, default 32) call the relief drone no later than this
    return_pct    (20-25 %, default 22) start home no later than this
    land_reserve  (default 12 %)        charge that must still be in the pack on touchdown

The fixed levels are floors. Both are also computed from the drone's real
position every tick, so a drone far from its pad, in a headwind or on a hot
pack calls its relief and turns home earlier than the floors:

    must_leave  = max(return_pct,  land_reserve + cost of the flight home)
    call_relief = max(handoff_pct, must_leave + drain * (relief launch + climb + transit + overlap))

ShieldAir's return level sits above the autopilot's own battery failsafe
(BATT_LOW at 3.5 V/cell ~ 18-20 %), so the ground station brings drones home
along the approved corridors before ArduPilot's straight-line RTL ever fires.
See ardupilot_battery_params() for matching autopilot settings.

The drain model is linear in flight time; replace endurance_min with the
value logged on your airframe (time from a full pack to 0 % at patrol cruise).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..geo import XY, bearing, dist

LAUNCH_OVERHEAD_S = 20.0   # mode change + arm + spin-up

# Resting LiPo voltage per cell -> state of charge (%). Under load the pack sags
# 0.1-0.2 V/cell, so this is only a fallback when the autopilot reports no %.
LIPO_CURVE = ((4.20, 100), (4.15, 95), (4.11, 90), (4.08, 85), (4.02, 80), (3.98, 75), (3.95, 70),
              (3.91, 65), (3.87, 60), (3.85, 55), (3.84, 50), (3.82, 45), (3.80, 40), (3.79, 35),
              (3.77, 30), (3.75, 25), (3.73, 20), (3.71, 15), (3.69, 10), (3.61, 5), (3.27, 0))


@dataclass
class DroneSpec:
    """Performance of one airframe + battery (6S defaults; tune from flight logs)."""

    cells: int = 6                       # LiPo cells in series (6S = 22.2 V nominal, 25.2 V full)
    capacity_mah: float = 10000.0
    cruise_speed_ms: float = 10.0
    patrol_alt_m: float = 45.0
    endurance_min: float = 26.0          # full pack to 0 % at patrol cruise, no wind
    handoff_pct: float = 32.0            # call the relief at or before this
    return_pct: float = 22.0             # head home at or before this
    land_reserve_pct: float = 12.0       # minimum on touchdown, used for the distance-based return level
    launch_min_pct: float = 95.0         # ready for duty (a freshly charged 6S reports 95-100 %)
    charge_min: float = 60.0             # return level -> launch-ready on the pad (1C, 10 Ah); ~10 if packs are swapped
    climb_ms: float = 3.0
    descend_ms: float = 1.5
    wind_drain_per_ms: float = 0.03      # extra drain per m/s of headwind, as a fraction
    max_launch_temp_c: float = 50.0
    min_launch_temp_c: float = 5.0       # cold LiPo sags hard under load
    hot_derate_start_c: float = 40.0
    hot_derate_per_c: float = 0.01

    def __post_init__(self) -> None:
        if not 0 < self.land_reserve_pct < self.return_pct < self.handoff_pct < self.launch_min_pct <= 100:
            raise ValueError("battery levels must satisfy 0 < land_reserve_pct < return_pct < handoff_pct "
                             "< launch_min_pct <= 100")
        if self.cells < 1 or self.endurance_min <= 0 or self.cruise_speed_ms <= 0:
            raise ValueError("cells, endurance_min and cruise_speed_ms must be positive")

    @property
    def drain_pct_per_s(self) -> float:
        return 100.0 / (self.endurance_min * 60.0)

    @property
    def usable_flight_min(self) -> float:
        """Planned airborne minutes per sortie: launch-ready charge down to the
        handoff level. The band from handoff to return is contingency (a late
        relief, wind) and is deliberately not counted as coverage."""
        return self.endurance_min * (self.launch_min_pct - self.handoff_pct) / 100.0


def pct_from_voltage(voltage_v: float | None, cells: int = 6) -> float | None:
    """Approximate state of charge from pack voltage (resting LiPo curve)."""
    if voltage_v is None or voltage_v <= 0 or cells < 1:
        return None
    v = voltage_v / cells
    if v >= LIPO_CURVE[0][0]:
        return 100.0
    for (v_hi, p_hi), (v_lo, p_lo) in zip(LIPO_CURVE, LIPO_CURVE[1:], strict=False):
        if v >= v_lo:
            return p_lo + (p_hi - p_lo) * (v - v_lo) / (v_hi - v_lo)
    return 0.0


def battery_pct(battery_pct_reported: float | None, voltage_v: float | None, spec: DroneSpec) -> float | None:
    """The autopilot's % when it has one, else the voltage estimate."""
    if battery_pct_reported is not None:
        return battery_pct_reported
    return pct_from_voltage(voltage_v, spec.cells)


def ardupilot_battery_params(spec: DroneSpec) -> dict[str, float]:
    """ArduCopter battery failsafe settings that sit *below* ShieldAir's levels,
    so the autopilot only acts if the ground station could not."""
    return {
        "BATT_CAPACITY": spec.capacity_mah,
        "BATT_LOW_VOLT": round(3.5 * spec.cells, 1),       # 21.0 V on 6S
        "BATT_CRT_VOLT": round(3.3 * spec.cells, 1),       # 19.8 V on 6S
        "BATT_LOW_MAH": round(spec.capacity_mah * (spec.return_pct - 4) / 100),
        "BATT_CRT_MAH": round(spec.capacity_mah * spec.land_reserve_pct / 2 / 100),
        "BATT_FS_LOW_ACT": 2,                              # RTL
        "BATT_FS_CRT_ACT": 1,                              # LAND
        "BATT_LOW_TIMER": 10,
    }


def headwind_ms(track_deg: float, wind_speed_ms: float, wind_from_deg: float) -> float:
    return wind_speed_ms * math.cos(math.radians(track_deg - wind_from_deg))


def leg_time_s(distance_m: float, spec: DroneSpec, track_deg: float = 0.0,
               wind_speed_ms: float = 0.0, wind_from_deg: float = 0.0) -> float:
    gs = spec.cruise_speed_ms - headwind_ms(track_deg, wind_speed_ms, wind_from_deg)
    return distance_m / max(gs, 0.25 * spec.cruise_speed_ms)


def leg_cost_pct(distance_m: float, spec: DroneSpec, track_deg: float = 0.0, wind_speed_ms: float = 0.0,
                 wind_from_deg: float = 0.0, alt_m: float = 0.0) -> float:
    t = leg_time_s(distance_m, spec, track_deg, wind_speed_ms, wind_from_deg) + alt_m / max(spec.descend_ms, 0.1)
    hw = max(0.0, headwind_ms(track_deg, wind_speed_ms, wind_from_deg))
    return t * spec.drain_pct_per_s * (1.0 + spec.wind_drain_per_ms * hw)


def usable_fraction(spec: DroneSpec, battery_temp_c: float | None) -> float:
    if battery_temp_c is None or battery_temp_c <= spec.hot_derate_start_c:
        return 1.0
    return max(0.5, 1.0 - spec.hot_derate_per_c * (battery_temp_c - spec.hot_derate_start_c))


@dataclass
class Thresholds:
    must_leave_pct: float
    call_relief_pct: float
    relief_eta_s: float


def thresholds(pos: XY, station: XY, home: XY, spec: DroneSpec, *, overlap_s: float = 60.0,
               wind_speed_ms: float = 0.0, wind_from_deg: float = 0.0,
               battery_temp_c: float | None = None) -> Thresholds:
    frac = usable_fraction(spec, battery_temp_c)
    cost = leg_cost_pct(dist(pos, home), spec, bearing(pos, home), wind_speed_ms, wind_from_deg, spec.patrol_alt_m)
    leave = min(100.0, max(spec.return_pct, (spec.land_reserve_pct + cost) / frac))
    eta = (LAUNCH_OVERHEAD_S + spec.patrol_alt_m / max(spec.climb_ms, 0.1)
           + leg_time_s(dist(home, station), spec, bearing(home, station), wind_speed_ms, wind_from_deg))
    call = max(spec.handoff_pct, leave + spec.drain_pct_per_s * (eta + overlap_s) / frac)
    return Thresholds(leave, min(100.0, call), eta)


def launch_blockers(spec: DroneSpec, battery_pct: float | None, battery_temp_c: float | None) -> list[str]:
    reasons = []
    if battery_pct is None or battery_pct < spec.launch_min_pct:
        reasons.append(f"battery {battery_pct if battery_pct is not None else '?'}% < {spec.launch_min_pct:.0f}%")
    if battery_temp_c is not None and battery_temp_c > spec.max_launch_temp_c:
        reasons.append(f"battery {battery_temp_c:.0f}C too hot")
    if battery_temp_c is not None and battery_temp_c < spec.min_launch_temp_c:
        reasons.append(f"battery {battery_temp_c:.0f}C too cold")
    return reasons
