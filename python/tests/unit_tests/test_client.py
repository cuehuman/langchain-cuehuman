"""The client: a repeated step never asks twice, a wait survives "too many waiting", and the two clients agree."""

from __future__ import annotations

import httpx
import pytest

from langchain_cuehuman import AsyncCueHuman, CueHuman, CueHumanError

JANE = {"email": "jane.doe@example.com"}


def test_a_create_for_a_task_that_already_ended_returns_its_request_and_asks_nobody(api, client: CueHuman) -> None:
    first = client.create_request(external_task_id="run-1", prompt="Approve?", human=JANE, options=["Approve", "Reject"])
    api.answer(first["request_id"], "Approve")

    again = client.create_request(external_task_id="run-1", prompt="Approve?", human=JANE, options=["Approve", "Reject"])

    assert again["request_id"] == first["request_id"]
    assert again["result"] == {"choice": "Approve"}
    assert len(api.requests) == 1


def test_a_wait_that_meets_too_many_waiting_pauses_as_told_and_still_returns_the_answer(api, client: CueHuman, refuse, no_real_sleep) -> None:
    request = client.create_request(external_task_id="run-2", prompt="Approve?", human=JANE, options=["Approve", "Reject"])

    def too_many_waiting_then_answered(http: httpx.Request) -> httpx.Response:
        api.answer(request["request_id"], "Reject", "Not this week")
        return refuse(429, "max_concurrent_polls_exceeded", **{"Retry-After": "7"})

    api.before = [lambda http: None, too_many_waiting_then_answered]  # The first read, then the first long poll.

    answered = client.wait_for_answer(request["request_id"], max_wait_seconds=120)

    assert no_real_sleep == [7.0]
    assert (answered["result"], answered["comment"]) == ({"choice": "Reject"}, "Not this week")


def test_a_dropped_connection_is_tried_again_and_a_refusal_is_not(api, client: CueHuman, refuse) -> None:
    request = client.create_request(external_task_id="run-3", prompt="Approve?", human=JANE, options=["Approve", "Reject"])

    def dropped(http: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection dropped")

    api.before = [dropped]
    assert client.get_request(request["request_id"])["request_id"] == request["request_id"]

    api.calls.clear()
    api.before = [lambda http: refuse(403, "agent_access_denied")]
    with pytest.raises(CueHumanError) as refused:
        client.get_request(request["request_id"])
    assert (refused.value.status, refused.value.code, len(api.calls)) == (403, "agent_access_denied", 1)


def test_a_nudge_is_not_sent_twice_when_the_connection_drops(api, client: CueHuman) -> None:
    """A second nudge is a second message to the human, so a nudge whose answer was lost is not repeated."""
    request = client.create_request(external_task_id="run-4", prompt="Approve?", human=JANE, options=["Approve", "Reject"])
    api.calls.clear()

    def dropped(http: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("no answer")

    api.before = [dropped]
    with pytest.raises(httpx.ReadTimeout):
        client.nudge_request(request["request_id"])
    assert len(api.calls) == 1


async def test_the_async_client_sends_the_same_calls_as_the_sync_client(api, client: CueHuman, async_client: AsyncCueHuman) -> None:
    """One sequence through both clients: a text, a stored human, every optional field, then the follow-up calls."""

    def sequence(prefix: str) -> list[tuple[str, dict]]:
        return [
            ("create_request", dict(
                external_task_id=f"{prefix}-text", prompt="Approve?", human={"sms": "+15555550100", "display_name": "Jane Doe"}, options=["Yes", "No"],
            )),
            ("create_request", dict(
                external_task_id=f"{prefix}-stored", prompt="Send the form", organization_human_id="hum_VVVVVVVVVVVVVVVVVVVVV", type="form",
                schema={"fields": []}, expires_in_seconds=600, callback_url="https://workflows.example.com/resume/1", verify_human=True,
                verify_facts=[{"kind": "postal_code", "value": "94107"}], allow_comment=False, context={"order": 1042},
            )),
        ]  # fmt: skip

    for name, arguments in sequence("sync"):
        getattr(client, name)(**arguments)
    sync_request = api.by_task("sync-text")["request_id"]
    client.nudge_request(sync_request)
    client.cancel_request(sync_request, reason="No longer needed")
    client.reissue_request(sync_request, external_task_id="sync-again", expires_in_seconds=300)
    sync_calls = [(method, path.replace(sync_request, "<id>"), _without_prefix(body, "sync")) for method, path, body in api.calls]

    api.calls.clear()
    for name, arguments in sequence("async"):
        await getattr(async_client, name)(**arguments)
    async_request = api.by_task("async-text")["request_id"]
    await async_client.nudge_request(async_request)
    await async_client.cancel_request(async_request, reason="No longer needed")
    await async_client.reissue_request(async_request, external_task_id="async-again", expires_in_seconds=300)
    async_calls = [(method, path.replace(async_request, "<id>"), _without_prefix(body, "async")) for method, path, body in api.calls]

    assert async_calls == sync_calls
    text, stored = sync_calls[0][2], sync_calls[1][2]
    assert text["human"] == {"sms": "+15555550100", "display_name": "Jane Doe"}
    assert stored["organization_human_id"] == "hum_VVVVVVVVVVVVVVVVVVVVV" and "human" not in stored
    assert stored["verify_facts"] == [{"kind": "postal_code", "value": "94107"}]


def _without_prefix(body: dict | None, prefix: str) -> dict | None:
    if body and "external_task_id" in body:
        return {**body, "external_task_id": body["external_task_id"].replace(prefix, "<run>")}
    return body


def test_an_uploaded_file_can_be_attached_as_upload_file_returns_it(api, client: CueHuman, monkeypatch: pytest.MonkeyPatch) -> None:
    """The create call refuses an attachment field it does not know, so what `upload_file` returns must be exactly what it accepts."""
    stored: list[tuple[str, bytes, str]] = []

    def put(url: str, *, content: bytes, headers: dict[str, str], timeout: float) -> httpx.Response:
        stored.append((url, content, headers["Content-Type"]))
        return httpx.Response(200, request=httpx.Request("PUT", url))

    monkeypatch.setattr("langchain_cuehuman.client.httpx.put", put)

    attachment = client.upload_file(b"%PDF-1.4 quote", name="quote.pdf", content_type="application/pdf")
    link = {"url": "https://example.com/orders/1042", "name": "Order 1042"}
    request = client.create_request(
        external_task_id="run-5", prompt="Approve the quote?", human=JANE, options=["Approve", "Reject"], attachments=[attachment, link]
    )

    assert stored == [("https://storage.example.com/0", b"%PDF-1.4 quote", "application/pdf")]
    assert request["attachments"] == [attachment, link]
