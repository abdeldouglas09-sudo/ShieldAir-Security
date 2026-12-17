"""Fleet orchestration for any number of drones (nothing assumes a fleet of 4).

    coverage.py      how many patrol stations N drones can hold continuously, and
                     the patrol loops for those stations
    rotation.py      shift rotation timetable (who flies when) + relief selection
    orchestrator.py  live control loop: launches, patrols, battery handovers,
                     alert verification, pilot takeover, link loss
"""

from .coverage import CoveragePlan, Station, plan_coverage, plan_stations
from .orchestrator import FleetOrchestrator
from .rotation import ShiftPlan, Sortie, build_shift_plan, pick_relief

__all__ = ["CoveragePlan", "FleetOrchestrator", "ShiftPlan", "Sortie", "Station", "build_shift_plan",
           "pick_relief", "plan_coverage", "plan_stations"]
