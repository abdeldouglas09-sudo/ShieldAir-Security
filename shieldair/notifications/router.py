"""Alert router: dedup, routing by severity, escalation.

  * dedup      : an event with the same (kind, zone) as an open alert within
                 `cooldown_s` updates that alert (occurrences, severity raise)
                 instead of paging the team again
  * routing    : each Route sends alerts at or above its severity (optionally
                 only some kinds) to named channels
  * escalation : an open alert at or above `escalate_min` that nobody
                 acknowledged within `escalate_after_s` is re-sent to the
                 escalation channels, then again every `escalate_after_s`,
                 up to `max_escalations`
  * evidence   : only privacy-masked snapshots may be attached
"""

from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass
from typing import Callable

from ..geo import LocalFrame
from ..vision.detection import SecurityEvent, Severity
from .channels import Channel
from .models import Alert, AlertStatus

log = logging.getLogger(__name__)


@dataclass
class Route:
    channels: list[str]
    min_severity: Severity = Severity.LOW
    kinds: set[str] | None = None

    def matches(self, alert: Alert) -> bool:
        return alert.severity >= self.min_severity and (self.kinds is None or alert.kind in self.kinds)


class AlertRouter:
    def __init__(self, site: str, channels: list[Channel], routes: list[Route], *, frame: LocalFrame | None = None,
                 cooldown_s: float = 120.0, escalate_min: Severity = Severity.HIGH, escalate_after_s: float = 90.0,
                 escalation_channels: list[str] | None = None, max_escalations: int = 3,
                 on_alert: Callable[[Alert, str], None] | None = None):
        self.site = site
        self.channels = {c.name: c for c in channels}
        for r in routes:
            for n in r.channels:
                if n not in self.channels:
                    raise ValueError(f"route uses unknown channel {n!r}")
        for n in escalation_channels or []:
            if n not in self.channels:
                raise ValueError(f"escalation uses unknown channel {n!r}")
        self.routes = routes
        self.frame = frame
        self.cooldown_s = cooldown_s
        self.escalate_min = escalate_min
        self.escalate_after_s = escalate_after_s
        self.escalation_channels = escalation_channels or []
        self.max_escalations = max_escalations
        self.on_alert = on_alert
        self.alerts: dict[str, Alert] = {}
        self._seq = itertools.count(1)
        self._failed: list[tuple[str, str, str, int]] = []  # (alert id, channel, event, attempts) not delivered
        self.max_delivery_attempts = 10

    # ── Intake ────────────────────────────────────────────────────────────────

    def ingest(self, event: SecurityEvent, now: float) -> Alert:
        lat = lon = None
        if event.position is not None and self.frame is not None:
            lat, lon = self.frame.to_latlon(*event.position)
        return self.raise_alert(event.kind, event.severity, event.zone, event.message, now,
                                lat=lat, lon=lon, drone_id=event.drone_id, source="vision")

    def raise_alert(self, kind: str, severity: Severity, zone: str, message: str, now: float, *,
                    lat: float | None = None, lon: float | None = None, drone_id: str | None = None,
                    source: str = "fleet") -> Alert:
        existing = self._open_match(kind, zone, now)
        if existing is not None:
            existing.occurrences += 1
            existing.updated_at = now
            existing.message = message
            if lat is not None:
                existing.lat, existing.lon = lat, lon
            if severity > existing.severity:
                existing.severity = severity
                self._deliver(existing, "updated", self._route_channels(existing))
            return existing
        alert = Alert(id=f"{self.site}-{next(self._seq):06d}", site=self.site, kind=kind, severity=severity,
                      zone=zone, message=message, created_at=now, updated_at=now, lat=lat, lon=lon,
                      drone_id=drone_id, source=source)
        self.alerts[alert.id] = alert
        self._deliver(alert, "created", self._route_channels(alert))
        return alert

    def _open_match(self, kind: str, zone: str, now: float) -> Alert | None:
        for a in self.alerts.values():
            if a.kind == kind and a.zone == zone and a.status is not AlertStatus.RESOLVED \
                    and now - a.updated_at <= self.cooldown_s:
                return a
        return None

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def acknowledge(self, alert_id: str, by: str, now: float) -> Alert:
        a = self.alerts[alert_id]
        if a.status is AlertStatus.OPEN:
            a.status, a.acknowledged_by, a.updated_at = AlertStatus.ACKNOWLEDGED, by, now
            self._deliver(a, "acknowledged", self._route_channels(a))
        return a

    def resolve(self, alert_id: str, by: str, now: float) -> Alert:
        a = self.alerts[alert_id]
        if a.status is not AlertStatus.RESOLVED:
            a.status, a.updated_at = AlertStatus.RESOLVED, now
            a.acknowledged_by = a.acknowledged_by or by
            self._deliver(a, "resolved", self._route_channels(a))
        return a

    def attach_evidence(self, alert_id: str, ref: str, *, privacy_masked: bool) -> None:
        if not privacy_masked:
            raise ValueError("only privacy-masked imagery can be attached to an alert")
        self.alerts[alert_id].evidence.append(ref)

    def tick(self, now: float) -> list[Alert]:
        """Escalate unacknowledged alerts and retry failed deliveries. Call every few seconds."""
        escalated = []
        for a in self.alerts.values():
            if a.status is not AlertStatus.OPEN or a.severity < self.escalate_min:
                continue
            if a.escalation_level >= self.max_escalations:
                continue
            due = a.created_at + self.escalate_after_s * (a.escalation_level + 1)
            if now >= due:
                a.escalation_level += 1
                self._deliver(a, "escalated", self.escalation_channels or self._route_channels(a))
                escalated.append(a)
        self._retry_failed()
        return escalated

    def open_alerts(self) -> list[Alert]:
        return sorted((a for a in self.alerts.values() if a.status is not AlertStatus.RESOLVED),
                      key=lambda a: (-a.severity, a.created_at))

    # ── Delivery ──────────────────────────────────────────────────────────────

    def _route_channels(self, alert: Alert) -> list[str]:
        names: list[str] = []
        for r in self.routes:
            if r.matches(alert):
                names += [n for n in r.channels if n not in names]
        return names

    def _deliver(self, alert: Alert, event: str, names: list[str]) -> None:
        for n in names:
            if not self._send(n, alert, event):
                self._failed.append((alert.id, n, event, 1))
        if self.on_alert is not None:
            self.on_alert(alert, event)

    def _send(self, name: str, alert: Alert, event: str) -> bool:
        try:
            return self.channels[name].send(alert, event)
        except Exception:
            log.exception("channel %s raised", name)
            return False

    def _retry_failed(self) -> None:
        pending, self._failed = self._failed, []
        for alert_id, name, event, attempts in pending:
            a = self.alerts.get(alert_id)
            if a is None or self._send(name, a, event):
                continue
            if attempts + 1 < self.max_delivery_attempts:
                self._failed.append((alert_id, name, event, attempts + 1))
            else:
                log.error("giving up delivering %s %s to %s", event, alert_id, name)
