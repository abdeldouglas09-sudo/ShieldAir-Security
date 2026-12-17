import pytest

from shieldair.flight import energy
from shieldair.flight.energy import DroneSpec
from shieldair.flight.guard import GuardedVehicle
from shieldair.flight.sim import SimVehicle
from shieldair.flight.vehicle import OUR_SOURCE
from shieldair.privacy.airspace import Airspace, Zone
from tests.conftest import ORIGIN, rect


def fly(v, seconds, dt=0.5):
    for _ in range(int(seconds / dt)):
        v.step(dt)


def test_sim_takeoff_goto_and_rtl(frame):
    v = SimVehicle(*ORIGIN)
    assert v.set_mode("GUIDED") and v.arm() and v.takeoff(30)
    fly(v, 15)
    assert v.telemetry().rel_alt_m == pytest.approx(30, abs=0.1)
    lat, lon = frame.to_latlon(100, 0)
    assert v.goto(lat, lon, 30)
    fly(v, 15)
    assert v.xy == pytest.approx((100, 0), abs=1.0)
    assert v.rtl()
    fly(v, 60)
    t = v.telemetry()
    assert not t.armed and t.landed and v.xy == pytest.approx((0, 0), abs=1.0)


def test_sim_battery_failsafe_is_external_rtl():
    v = SimVehicle(*ORIGIN)
    v.set_mode("GUIDED"), v.arm(), v.takeoff(30)
    fly(v, 12)
    v.set_battery(17.0)
    fly(v, 1)
    t = v.telemetry()
    assert t.mode == "RTL" and t.mode_source == "external"


def test_sim_pilot_override_and_link_loss():
    v = SimVehicle(*ORIGIN)
    v.set_mode("GUIDED"), v.arm()
    v.pilot_set_mode("LOITER")
    assert v.telemetry().rc_override
    v.set_link(False)
    assert not v.telemetry().connected and not v.set_mode("GUIDED")


def test_sim_recharges_on_ground():
    v = SimVehicle(*ORIGIN, battery_pct=50, charge_pct_per_min=6)
    fly(v, 60)
    assert v.telemetry().battery_pct == pytest.approx(56, abs=0.1)


def test_energy_thresholds_grow_with_distance_wind_and_heat():
    spec = DroneSpec()
    near = energy.thresholds((50, 0), (50, 0), (0, 0), spec)
    far = energy.thresholds((2000, 0), (2000, 0), (0, 0), spec)
    windy = energy.thresholds((2000, 0), (2000, 0), (0, 0), spec, wind_speed_ms=8, wind_from_deg=270)
    hot = energy.thresholds((2000, 0), (2000, 0), (0, 0), spec, battery_temp_c=55)
    assert far.must_leave_pct > near.must_leave_pct
    assert windy.must_leave_pct > far.must_leave_pct
    assert hot.must_leave_pct > far.must_leave_pct
    assert far.call_relief_pct > far.must_leave_pct


def test_6s_defaults_and_fixed_levels():
    spec = DroneSpec()
    assert spec.cells == 6 and 30 <= spec.handoff_pct <= 35 and 20 <= spec.return_pct <= 25
    near = energy.thresholds((20, 0), (20, 0), (0, 0), spec)
    assert near.must_leave_pct == spec.return_pct          # close to the pad: the fixed floors apply
    assert near.call_relief_pct == spec.handoff_pct
    far = energy.thresholds((4000, 0), (4000, 0), (0, 0), spec)
    assert far.must_leave_pct > spec.return_pct and far.call_relief_pct > spec.handoff_pct


@pytest.mark.parametrize("kw", [dict(return_pct=40), dict(handoff_pct=20), dict(land_reserve_pct=25),
                                dict(launch_min_pct=30), dict(cells=0)])
def test_spec_rejects_inconsistent_levels(kw):
    with pytest.raises(ValueError):
        DroneSpec(**kw)


def test_voltage_fallback_and_ardupilot_params():
    assert energy.pct_from_voltage(25.2, 6) == 100
    assert energy.pct_from_voltage(3.77 * 6, 6) == pytest.approx(30)
    assert energy.pct_from_voltage(3.0 * 6, 6) == 0
    assert energy.pct_from_voltage(None) is None
    assert energy.battery_pct(55.0, 19.0, DroneSpec()) == 55.0
    p = energy.ardupilot_battery_params(DroneSpec())
    assert p["BATT_LOW_VOLT"] == 21.0 and p["BATT_CRT_VOLT"] == 19.8
    assert p["BATT_LOW_MAH"] < DroneSpec().capacity_mah * DroneSpec().return_pct / 100


def test_launch_blockers():
    spec = DroneSpec()
    assert energy.launch_blockers(spec, 95, 25) == []
    assert energy.launch_blockers(spec, 50, 25)
    assert energy.launch_blockers(spec, 95, 60)


@pytest.fixture
def guarded(frame):
    air = Airspace(geofence=rect(-300, -300, 300, 300), min_alt_m=30, max_alt_m=100, zones=[
        Zone("pool", "no_fly", rect(90, -20, 130, 20)),
        Zone("tower", "privacy", rect(-130, -20, -90, 20), standoff_m=20),
        Zone("quiet", "quiet", rect(-50, 100, 50, 200), min_alt_m=70, quiet_hours=(22, 7)),
    ])
    sim = SimVehicle(*ORIGIN)
    g = GuardedVehicle(sim, air, frame, max_speed_ms=8, local_hour=lambda: 23.0)
    g.set_mode("GUIDED"), g.arm(), g.takeoff(40)
    fly(sim, 15)
    return g, sim


def test_guard_refuses_no_fly_privacy_and_geofence(guarded, frame):
    g, _ = guarded
    assert not g.goto(*frame.to_latlon(110, 0), 40)              # inside the pool zone
    assert not g.goto(*frame.to_latlon(200, 0), 40)              # leg crosses the pool zone
    assert not g.goto(*frame.to_latlon(-75, 0), 40)              # inside the privacy standoff
    assert not g.goto(*frame.to_latlon(400, 0), 40)              # outside the geofence
    assert g.goto(*frame.to_latlon(0, -150), 40)
    assert len(g.refusals) == 4


def test_guard_clamps_altitude_and_speed(guarded, frame):
    g, sim = guarded
    assert g.goto(*frame.to_latlon(0, 150), 40)                  # quiet zone at 23:00: floor 70 m
    fly(sim, 30)
    assert sim.telemetry().rel_alt_m == pytest.approx(70, abs=0.5)
    assert g.clamp_alt(0, -150, 500) == 100
    g.set_speed(20)
    assert sim._speed == 8


def test_guard_pilot_wins_but_rtl_allowed(guarded, frame):
    g, sim = guarded
    sim.pilot_set_mode("ALT_HOLD")
    assert not g.goto(*frame.to_latlon(0, -100), 40)
    assert not g.set_mode("GUIDED")
    assert g.rtl()
    assert sim.telemetry().mode_source == OUR_SOURCE
