"""What CueHuman sends your application: webhook events and `callback_url` calls.

A webhook from a profile with signing on is checked with `verify_webhook`. A `callback_url`
call is not signed, so `read_callback` trusts nothing in it: the helpers that resume a run
read the request with your API key and act on what that read returns.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import time
from dataclasses import dataclass, field
from typing import Any

from ._generated import ENDING_EVENTS, NOBODY_REACHED_SUB_EVENTS


class InvalidSignature(Exception):
    """The webhook's `X-CueHuman-Signature` header is missing, old, or does not match the body."""


@dataclass(frozen=True)
class Event:
    """One event from CueHuman. It says what happened; the answer is on the request."""

    event: str
    request_id: str
    sub_event: str | None = None
    external_task_id: str | None = None
    event_id: str | None = None
    signed: bool = False
    """True when the event's signature was checked. A `callback_url` call is never signed."""
    data: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @property
    def unreachable(self) -> bool:
        """A delivery failure that is final: no address is left, so the human will not get the message."""
        return self.event == "request.notification_failed" and self.sub_event in NOBODY_REACHED_SUB_EVENTS

    @property
    def ends_wait(self) -> bool:
        """Whether a run waiting on this request should stop waiting: answered, expired, canceled, or unreachable."""
        return self.event in ENDING_EVENTS or self.unreachable


def _event(raw_body: bytes | str, *, signed: bool) -> Event:
    try:
        data = json.loads(raw_body)
        return Event(
            event=str(data["event"]),
            request_id=str(data["request_id"]),
            sub_event=data.get("sub_event"),
            external_task_id=data.get("external_task_id"),
            event_id=data.get("event_id"),
            signed=signed,
            data=data,
        )
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise ValueError("The body is not a CueHuman event.") from error


def verify_webhook(raw_body: bytes | str, signature_header: str | None, *, secret: str | None = None, tolerance_seconds: int = 300) -> Event:
    """Checks a webhook's signature and returns its event. Raises `InvalidSignature` when the check fails.

    `raw_body` is the request body exactly as it arrived, before any JSON parsing: the signature
    covers those bytes. `signature_header` is the `X-CueHuman-Signature` header,
    `t=<unix seconds>,v1=<signature>`. `secret` is the webhook profile's signing secret, read
    from `CUEHUMAN_WEBHOOK_SECRET` when not given.
    """
    secret = secret or os.environ.get("CUEHUMAN_WEBHOOK_SECRET")
    if not secret:
        raise ValueError("No signing secret. Pass `secret`, or set the CUEHUMAN_WEBHOOK_SECRET environment variable.")
    body = raw_body.encode() if isinstance(raw_body, str) else raw_body
    parts = dict(part.split("=", 1) for part in (signature_header or "").split(",") if "=" in part)
    timestamp, received = parts.get("t", ""), parts.get("v1", "")
    if not timestamp.isdigit() or not received:
        raise InvalidSignature("The signature header is missing or malformed.")
    if abs(time.time() - int(timestamp)) > tolerance_seconds:
        raise InvalidSignature("The signature is too old.")
    expected = hmac.new(secret.encode(), f"{timestamp}.".encode() + body, hashlib.sha256).hexdigest()
    # Compared as bytes: a header with characters outside ASCII is a wrong signature, not an error of another kind.
    if not hmac.compare_digest(expected.encode(), received.encode()):
        raise InvalidSignature("The signature does not match the body.")
    return _event(body, signed=True)


def read_callback(raw_body: bytes | str) -> Event:
    """Reads a `callback_url` call. It is not signed: pass the event to a resume helper, which reads the request."""
    return _event(raw_body, signed=False)
