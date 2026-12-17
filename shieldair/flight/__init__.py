"""Flight control: everything that talks to (or simulates) an ArduPilot drone.

    vehicle.py   Vehicle interface + Telemetry (same contract as agrishield-core)
    mavlink.py   ArduPilot over pymavlink (ported from agrishield-core)
    sim.py       deterministic stepped simulator implementing Vehicle
    energy.py    battery planning: must-leave and call-relief thresholds
    guard.py     GuardedVehicle: airspace / altitude / pilot-wins limits on every command

pymavlink is imported only by mavlink.py, so the rest runs without it.
"""

from .vehicle import PILOT_MODES, RECOVERY_MODES, Telemetry, Vehicle

__all__ = ["PILOT_MODES", "RECOVERY_MODES", "Telemetry", "Vehicle"]
