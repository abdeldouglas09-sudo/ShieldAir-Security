"""Battery planning for one airframe (ported from agrishield-core fleet/energy + handover).

Two battery levels matter for a drone on station:

    must_leave   start home now or the landing reserve is gone (return leg, wind, heat)
    call_relief  launch the relief now so it arrives `overlap_s` before must_leave:
                 call_relief = must_leave + drain * (launch + climb + transit + overlap)

Both are recomputed every tick from the drone's real position. The model is
linear in flight time; the reserve covers its error. Values marked GUESS must
be replaced by logged flight data.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..geo import XY, bearing, dist

LAUNCH_OVERHEAD_S = 20.0   # mode change + arm + spin-up; GUESS


@dataclass
class DroneSpec:
    """Performance of one airframe + battery (GUESS values for a ~4 kg quad, 6S)."""

    cruise_speed_ms: float = 10.0
    patrol_alt_m: float = 45.0
    endurance_min: float = 30.0          # full pack to 0 % at cruise, no wind
    reserve_pct: float = 20.0            # never land with less than this
    climb_ms: float = 3.0
    descend_ms: float = 1.5
    wind_drain_per_ms: float = 0.03      # extra drain per m/s headwind (fraction)
    charge_min: float = 45.0             # time from reserve to launch-ready on the pad / swap
    launch_min_pct: float = 90.0         # ready-for-duty threshold
    max_launch_temp_c: float = 50.0
    min_launch_temp_c: float = 0.0
    hot_derate_start_c: float = 40.0
    hot_derate_per_c: float = 0.01

    @property
    def drain_pct_per_s(self) -> float:
        return 100.0 / (self.endurance_min * 60.0)

    @property
    def usable_flight_min(self) -> float:
        """Minutes on a full pack before the reserve, ignoring transit."""
        return self.endurance_min * (self.launch_min_pct - self.reserve_pct) / 100.0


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
    leave = min(100.0, (spec.reserve_pct + cost) / frac)
    eta = (LAUNCH_OVERHEAD_S + spec.patrol_alt_m / max(spec.climb_ms, 0.1)
           + leg_time_s(dist(home, station), spec, bearing(home, station), wind_speed_ms, wind_from_deg))
    call = leave + spec.drain_pct_per_s * (eta + overlap_s) / frac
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
