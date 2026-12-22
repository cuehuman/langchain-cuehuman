"""Values copied from the CueHuman API contract.

Written by `npm run generate:spec` in CueHuman's main codebase, from `contracts/openapi.yaml`
and the backend's receipt code. Do not edit by hand: a check fails when this file differs
from what the generator writes.
"""

# Every event a webhook profile can receive.
WEBHOOK_EVENTS = (
    "request.human_submitted",
    "request.human_viewed",
    "request.notification_dispatched",
    "request.notification_delivered",
    "request.notification_failed",
    "request.canceled",
    "request.expired",
)

# The events that end a request. A `callback_url` is called for these three only.
ENDING_EVENTS = (
    "request.human_submitted",
    "request.expired",
    "request.canceled",
)

# `sub_event` values of `request.notification_failed` that are final: no address is left to try.
NOBODY_REACHED_SUB_EVENTS = (
    "unreachable",
    "no_destination",
    "contact_conflict",
    "insufficient_time",
)

# A request still waiting for the human.
ACTIVE_STATUSES = (
    "pending",
    "notified",
    "human_viewed",
)

# The human answered. Reading an answered request moves it from the first to the second.
ANSWERED_STATUSES = (
    "human_submitted",
    "completed",
)

# A request that will not change again: answered, expired or canceled.
ENDED_STATUSES = (
    "human_submitted",
    "completed",
    "expired",
    "canceled",
)

# The longest one read can stay open for an answer (`wait`), in seconds.
LONG_POLL_MAX_SECONDS = 25

# The shortest life a request can have (`expires_in_seconds`), in seconds.
SHORTEST_EXPIRY_SECONDS = 60

# The longest `external_task_id` the create call accepts, in characters.
EXTERNAL_TASK_ID_MAX_LENGTH = 255

# The receipt version this package can check, and the values its hash covers.
RECEIPT_VERSION = 1
RECEIPT_V1_KEYS = (
    "receipt_version",
    "request_id",
    "organization_id",
    "agent_id",
    "external_task_id",
    "reissued_from",
    "is_test",
    "type",
    "prompt",
    "schema",
    "context",
    "config",
    "allow_comment",
    "webhook_name",
    "attachments",
    "human",
    "created_at",
    "expires_at",
    "verify_human",
    "verification_method",
    "verified_contact",
    "verified_at",
    "verified_ip",
    "verified_user_agent",
    "verification_facts",
    "result",
    "comment",
    "submitted_at",
    "submitted_ip",
    "submitted_user_agent",
)
