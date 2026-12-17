"""ShieldAir Security: autonomous drone security platform (twin of agrishield-core).

Packages, each with one job and no imports "upwards":

    geo            shared geometry (GPS <-> local metres, polygons)
    flight         Vehicle interface, ArduPilot/MAVLink driver, simulator, battery model, guard
    privacy        airspace (no-fly, privacy, quiet zones, corridors) and frame masking
    vision         detections, georeferencing, security detection profiles, inference pipeline
    fleet          N-drone coverage planning, shift rotation, orchestration
    comms          message signing and short-lived stream tokens
    notifications  security alerts: routing, dedup, escalation, delivery channels

Security logic lives only here. Nothing in this package knows about AgriShield's
agricultural workflows.
"""

__version__ = "0.1.0"
