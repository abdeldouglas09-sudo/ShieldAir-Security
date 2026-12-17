"""Vision / AI inference on the ground station (YOLOv8, RGB + thermal).

    detection.py  Detection + georeferencing of image boxes onto the site frame
    profiles.py   security detection profiles: perimeter intrusion, unauthorized
                  vehicles, crowd density / surge, loitering
    pipeline.py   frame -> privacy mask -> detector -> georeference -> profiles
    yolo.py       Ultralytics YOLOv8 detector (imported lazily; optional dependency)

Only security classes are used here (people and vehicles). Agricultural /
animal classes from AgriShield are intentionally absent.
"""

from .detection import Detection, SecurityEvent, Severity
from .profiles import (
    CrowdMonitoringProfile,
    DetectionProfile,
    LoiteringProfile,
    PerimeterIntrusionProfile,
    UnauthorizedVehicleProfile,
    build_profiles,
)

__all__ = [
    "CrowdMonitoringProfile", "Detection", "DetectionProfile", "LoiteringProfile", "PerimeterIntrusionProfile",
    "SecurityEvent", "Severity", "UnauthorizedVehicleProfile", "build_profiles",
]
