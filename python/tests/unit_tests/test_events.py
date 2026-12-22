"""Events: a webhook is trusted only after its signature is checked, and only a final failure ends a wait."""

from __future__ import annotations

import hashlib
import hmac
import json
import time

import pytest

from langchain_cuehuman import InvalidSignature, read_callback, verify_webhook

SECRET = "whsec_unit_test_secret"
BODY = json.dumps({"event_id": "evt_1", "event": "request.human_submitted", "sub_event": None, "request_id": "req_1", "external_task_id": "run-1"}).encode()


def signature(body: bytes, secret: str = SECRET, at: int | None = None) -> str:
    timestamp = int(time.time()) if at is None else at
    return f"t={timestamp},v1={hmac.new(secret.encode(), f'{timestamp}.'.encode() + body, hashlib.sha256).hexdigest()}"


def test_a_correctly_signed_webhook_is_read() -> None:
    event = verify_webhook(BODY, signature(BODY), secret=SECRET)
    assert (event.event, event.request_id, event.external_task_id, event.signed) == ("request.human_submitted", "req_1", "run-1", True)


@pytest.mark.parametrize(
    "body, header",
    [
        (BODY.replace(b"human_submitted", b"canceled"), signature(BODY)),  # The body was changed after it was signed.
        (BODY, signature(BODY, secret="whsec_someone_else")),  # Signed with another secret.
        (BODY, signature(BODY, at=int(time.time()) - 301)),  # An old delivery, replayed.
        (BODY, None),  # No signature at all.
        (BODY, "v1=abc"),  # No timestamp.
        (BODY, f"t={int(time.time())},v1=ünsigned"),  # Junk outside ASCII: a wrong signature, not an error of another kind.
    ],
)
def test_a_webhook_that_fails_the_check_is_refused(body: bytes, header: str | None) -> None:
    with pytest.raises(InvalidSignature):
        verify_webhook(body, header, secret=SECRET)


@pytest.mark.parametrize(
    "event, sub_event, ends_wait",
    [
        ("request.human_submitted", None, True),
        ("request.expired", "ttl", True),
        ("request.canceled", "agent", True),
        ("request.notification_failed", "unreachable", True),  # Final: no address is left.
        ("request.notification_failed", "no_destination", True),
        ("request.notification_failed", "permanent_bounce", False),  # CueHuman tries the next address by itself.
        ("request.notification_failed", "transient_bounce", False),
        ("request.notification_delivered", "email", False),
        ("request.human_viewed", None, False),
    ],
)
def test_only_an_ending_event_or_a_final_delivery_failure_ends_the_wait(event: str, sub_event: str | None, ends_wait: bool) -> None:
    body = json.dumps({"event": event, "sub_event": sub_event, "request_id": "req_1"})
    assert read_callback(body).ends_wait is ends_wait


def test_a_callback_is_read_as_unsigned() -> None:
    assert read_callback(BODY).signed is False
