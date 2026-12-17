"""Security-team notifications: alerts, routing, escalation and delivery.

    models.py    Alert record and its lifecycle (open -> acknowledged -> resolved)
    router.py    turns SecurityEvents / fleet events into alerts: dedup + cooldown,
                 severity-based routing, escalation of unacknowledged alerts
    channels.py  delivery: signed HTTPS webhooks (dispatch / VMS / PSIM), log, memory

Alerts carry positions and references only. Imagery is attached by reference
and only if it was privacy-masked (vision.pipeline output).
"""

from .channels import Channel, LogChannel, MemoryChannel, WebhookChannel
from .models import Alert, AlertStatus
from .router import AlertRouter, Route

__all__ = ["Alert", "AlertRouter", "AlertStatus", "Channel", "LogChannel", "MemoryChannel", "Route",
           "WebhookChannel"]
