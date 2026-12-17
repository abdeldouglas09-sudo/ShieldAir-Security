import pytest

from shieldair.fleet.coverage import Station, plan_coverage, plan_stations
from shieldair.fleet.orchestrator import FleetOrchestrator
from shieldair.fleet.rotation import DroneReadiness, build_shift_plan, pick_relief
from shieldair.flight.energy import DroneSpec
from shieldair.privacy.airspace import Airspace, Zone
from tests.conftest import make_fleet, rect, run

SPEC = DroneSpec(cruise_speed_ms=10, patrol_alt_m=40, endurance_min=26, charge_min=30)


# ── Coverage / rotation: scales with N, no fixed fleet size ───────────────────

@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 7, 12, 25, 60])
def test_coverage_scales_with_fleet_size(n):
    plan = plan_coverage(n, SPEC)
    assert plan.continuous_stations == int(n / plan.drones_per_station + 1e-9)
    assert plan.stations >= (1 if n else 0)


def test_coverage_monotonic_spares_and_cap():
    counts = [plan_coverage(n, SPEC).continuous_stations for n in range(0, 80)]
    assert counts == sorted(counts) and counts[-1] > 4
    assert plan_coverage(10, SPEC, spares=3).continuous_stations < plan_coverage(10, SPEC).continuous_stations
    assert plan_coverage(100, SPEC, max_stations=6).continuous_stations == 6
    assert plan_coverage(1, SPEC).intermittent


@pytest.mark.parametrize("n", [4, 7, 10, 20, 45])
def test_shift_plan_agrees_with_coverage_math(n):
    k = plan_coverage(n, SPEC).continuous_stations
    assert k >= 1
    ids = [f"d{i}" for i in range(n)]
    plan = build_shift_plan(ids, [f"s{j}" for j in range(k)], SPEC, start_s=0, end_s=8 * 3600)
    # Only the initial climb-out may be uncovered: no gaps once the rotation runs.
    assert all(a == 0 for _, a, _ in plan.gaps), plan.gaps[:3]
    for j in range(k):
        assert plan.coverage(f"s{j}") > 0.99
    flown = sorted(plan.flight_s.values())
    assert flown[-1] - flown[0] <= max(s.land_s - s.launch_s for s in plan.sorties) + 1   # wear spread evenly


def test_shift_plan_reports_gaps_when_short_of_drones():
    plan = build_shift_plan(["a", "b"], ["s1", "s2"], SPEC, start_s=0, end_s=4 * 3600)
    assert plan.gaps and plan.coverage("s1") < 1.0
    assert build_shift_plan([], ["s"], SPEC, start_s=0, end_s=100).coverage("s") == 0.0


def test_pick_relief_prefers_battery_then_least_flown():
    c = [DroneReadiness("a", 95, True, 500), DroneReadiness("b", 95, True, 100), DroneReadiness("c", 99, False)]
    assert pick_relief(c) == "b"
    assert pick_relief([DroneReadiness("x", 100, False)]) is None


def test_plan_stations_avoid_forbidden_airspace(open_airspace):
    air = Airspace(geofence=rect(-200, -200, 200, 200), zones=[Zone("nf", "no_fly", rect(100, -200, 200, 200))])
    stations = plan_stations(rect(-200, -200, 200, 200), 3, air, alt_m=40)
    assert stations and all(not air.check_point(p, 40) for st in stations for p in st.loop)
    for st in stations:
        assert all(not air.check_leg(a, b, 40) for a, b in zip(st.loop, st.loop[1:], strict=False))


# ── Live orchestration ────────────────────────────────────────────────────────

def stations_for(k):
    return [Station(f"s{j}", [(-150 + 100 * j, 150), (-150 + 100 * j, 250)], priority=j) for j in range(k)]


@pytest.mark.parametrize("n", [4, 7, 10])
def test_continuous_coverage_with_battery_handover(frame, open_airspace, n):
    k = plan_coverage(n, SPEC).continuous_stations
    assert k >= 1
    vehicles = make_fleet(frame, open_airspace, n, spec=SPEC)
    orch = FleetOrchestrator(vehicles, stations_for(k), open_airspace, frame, SPEC, overlap_s=60)
    uncovered = []
    run(orch, vehicles, 0, 300)                      # initial launch
    run(orch, vehicles, 300, 3 * 3600, each=lambda t: uncovered.extend(orch.uncovered()))
    assert uncovered == []
    handovers = [e for e in orch.events if e["kind"] == "handover"]
    assert len(handovers) >= k * 4
    assert not [e for e in orch.events if e["kind"] in ("station_uncovered", "autopilot_failsafe")]
    flown = [s.flight_s for s in orch.slots.values()]
    assert min(flown) > 0                            # every drone took a shift


def test_link_loss_triggers_replacement(frame, open_airspace):
    vehicles = make_fleet(frame, open_airspace, 4, spec=SPEC)
    orch = FleetOrchestrator(vehicles, stations_for(1), open_airspace, frame, SPEC)
    t = run(orch, vehicles, 0, 200)
    holder = orch.status()["stations"]["s0"]
    vehicles[holder].set_link(False)
    t = run(orch, vehicles, t, 5)
    assert orch.slots[holder].state == "lost"
    assert any(e["kind"] == "link_lost" for e in orch.events)
    replacement = orch.status()["stations"]["s0"]
    assert replacement not in (None, holder)


def test_pilot_takeover_is_respected(frame, open_airspace):
    vehicles = make_fleet(frame, open_airspace, 3, spec=SPEC)
    orch = FleetOrchestrator(vehicles, stations_for(1), open_airspace, frame, SPEC)
    t = run(orch, vehicles, 0, 200)
    holder = orch.status()["stations"]["s0"]
    vehicles[holder].pilot_set_mode("LOITER")
    t = run(orch, vehicles, t, 60)
    assert orch.slots[holder].state == "pilot"
    assert vehicles[holder].telemetry().mode == "LOITER"          # never commanded back
    assert orch.status()["stations"]["s0"] not in (None, holder)


def test_investigate_sends_an_airborne_drone_and_resumes(frame, open_airspace):
    vehicles = make_fleet(frame, open_airspace, 4, spec=SPEC)
    orch = FleetOrchestrator(vehicles, stations_for(1), open_airspace, frame, SPEC, investigate_hold_s=30)
    t = run(orch, vehicles, 0, 200)
    holder = orch.status()["stations"]["s0"]
    chosen = orch.investigate((-100, 50), t, 14.0, reason="fence alarm")
    assert chosen == holder
    t = run(orch, vehicles, t, 25)              # ~112 m at 10 m/s, then a 30 s hold
    assert orch.slots[chosen].state == "investigating"
    assert orch.status()["stations"]["s0"] not in (None, chosen)    # station re-covered meanwhile
    t = run(orch, vehicles, t, 300)
    assert orch.slots[chosen].state in ("returning", "ground")      # station taken, so it goes home


def test_launch_fault_and_clear(frame, open_airspace):
    vehicles = make_fleet(frame, open_airspace, 1, spec=SPEC)
    vehicles["d1"].set_battery(95)
    vehicles["d1"].inner.BATT_CRT_PCT = 99                          # autopilot refuses to arm
    orch = FleetOrchestrator(vehicles, stations_for(1), open_airspace, frame, SPEC)
    run(orch, vehicles, 0, 2)
    assert orch.slots["d1"].state == "fault"
    assert any(e["kind"] == "launch_failed" for e in orch.events)
    orch.clear_fault("d1")
    assert orch.slots["d1"].state == "ground"


def test_corridor_site_routes_and_never_breaks_airspace(frame):
    air = Airspace(geofence=rect(-200, -200, 200, 200), min_alt_m=30, corridor_required=True,
                   zones=[Zone("south", "corridor", rect(-200, -200, 200, -150)),
                          Zone("east", "corridor", rect(150, -200, 200, 200)),
                          Zone("homes", "privacy", rect(-100, -100, 100, 100), standoff_m=20)],
                   transit_nodes=[(175, -175)])
    stations = [Station("east", [(175, 0), (175, 150)])]
    vehicles = make_fleet(frame, air, 3, spec=SPEC)
    for v in vehicles.values():
        v.inner._pos = (0, -175)
    homes = {k: (0, -175) for k in vehicles}
    orch = FleetOrchestrator(vehicles, stations, air, frame, SPEC, homes=homes)
    bad = []

    def check(t):
        for v in vehicles.values():
            if v.telemetry().rel_alt_m > 5:
                bad.extend(r for r in air.check_point(v.inner.xy) if r.rule != "altitude")
    run(orch, vehicles, 0, 1800, each=check)
    assert bad == []
    assert not any(g.refusals for g in vehicles.values())
    assert any(s.state == "on_station" for s in orch.slots.values())
