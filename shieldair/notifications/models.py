"""Alert record."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from ..vision.detection import Severity


class AlertStatus(str, Enum):
    OPEN = "open"
    ACKNOWLEDGED = "acknowledged"
    RESOLVED = "resolved"


@dataclass
class Alert:
    id: str
    site: str
    kind: str
    severity: Severity
    zone: str
    message: str
    created_at: float
    updated_at: float
    lat: float | None = None
    lon: float | None = None
    drone_id: str | None = None
    occurrences: int = 1
    status: AlertStatus = AlertStatus.OPEN
    acknowledged_by: str | None = None
    escalation_level: int = 0
    evidence: list[str] = field(default_factory=list)     # references to privacy-masked snapshots / clips
    source: str = "vision"                                # vision | fleet | operator
    confidence: float | None = None                       # highest detector confidence seen for this alert
    sensor: str | None = None                             # rgb | thermal
    condition: str | None = None                          # day | night | thermal
    review: str = "none"                                  # none | pending | confirmed | rejected
    reviewed_by: str | None = None
    reviewed_at: float | None = None                      # wall-clock UTC epoch seconds of the review
    review_reason: str | None = None

    def to_payload(self) -> dict:
        """What leaves the ground station: no imagery, no track internals."""
        return {
            "id": self.id, "site": self.site, "kind": self.kind, "severity": self.severity.name.lower(),
            "zone": self.zone, "message": self.message, "created_at": self.created_at,
            "updated_at": self.updated_at, "lat": self.lat, "lon": self.lon, "drone_id": self.drone_id,
            "occurrences": self.occurrences, "status": self.status.value, "acknowledged_by": self.acknowledged_by,
            "escalation_level": self.escalation_level, "evidence": list(self.evidence), "source": self.source,
            "confidence": None if self.confidence is None else round(self.confidence, 3), "sensor": self.sensor,
            "condition": self.condition, "review": self.review, "reviewed_by": self.reviewed_by,
            "reviewed_at": self.reviewed_at, "review_reason": self.review_reason,
        }
