"""Privacy and community safety for populated sites (apartments, events).

    airspace.py  where drones may fly: geofence, no-fly zones, residential privacy
                 standoffs, quiet (noise) zones with hours, mandatory flight corridors,
                 and corridor-aware route planning
    masking.py   privacy-aware framing: windows / balconies projected into each
                 camera frame and blacked out before inference, recording or streaming
"""

from .airspace import Airspace, Violation, Zone, ZoneKind
from .masking import CameraPose, FacadeMask, PrivacyMasker

__all__ = ["Airspace", "CameraPose", "FacadeMask", "PrivacyMasker", "Violation", "Zone", "ZoneKind"]
