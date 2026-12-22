"""The client: a repeated step never asks twice, a wait survives "too many waiting", and the two clients agree."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from langchain_cuehuman import AsyncCueHuman, CueHuman, CueHumanError

JANE = {"email": "jane.doe@example.com"}


def test_a_create_for_a_task_whose_request_has_ended_is_refused_with_the_fix_and_never_returns_the_old_answer(api, client: CueHuman, refuse) -> None:
    first = client.create_request(external_task_id="run-1", prompt="Refund order 1042?", human=JANE, options=["Approve", "Reject"])
    api.answer(first["request_id"], "Approve")

    # A second request on the same task ID, about something else. The first one's "Approve" must not come back for it.
    with pytest.raises(CueHumanError) as refused:
        client.create_request(external_task_id="run-1", prompt="Refund order 2000?", human=JANE, options=["Approve", "Reject"])

    assert refused.value.code == "external_task_id_conflict"
    assert "task_id(thread_id, label)" in str(refused.value)
    assert refused.value.details["request_id"] == first["request_id"]
    assert len(api.requests) == 1

    # The advice is for this refusal only.
    api.before = [lambda http: refuse(403, "callback_url_not_allowed")]
    with pytest.raises(CueHumanError) as other:
        client.create_request(external_task_id="run-1c", prompt="Approve?", human=JANE, options=["Approve", "Reject"])
    assert other.value.code == "callback_url_not_allowed" and "task_id(" not in str(other.value)


def test_a_create_repeated_while_the_request_is_active_returns_it_and_sends_nothing(api, client: CueHuman) -> None:
    first = client.create_request(external_task_id="run-1b", prompt="Approve?", human=JANE, options=["Approve", "Reject"])
    again = client.create_request(external_task_id="run-1b", prompt="Approve?", human=JANE, options=["Approve", "Reject"])
    assert again["request_id"] == first["request_id"] and len(api.requests) == 1


def test_an_id_whose_request_is_still_active_is_refused_for_a_different_prompt(api, client: CueHuman) -> None:
    # The API compares only the ID: it would answer the second create with the first request, and send nothing.
    first = client.create_request(external_task_id="chat-7", prompt="Refund $5 on order 1?", human=JANE, options=["Approve", "Reject"])

    with pytest.raises(CueHumanError) as refused:
        client.create_request(external_task_id="chat-7", prompt="Delete account 2?", human={"email": "john.roe@example.com"}, options=["Approve", "Reject"])

    assert refused.value.code == "external_task_id_conflict" and "still active" in str(refused.value)
    assert refused.value.details == {"request_id": first["request_id"], "status": "pending"}
    assert len(api.requests) == 1


def test_a_reissue_made_again_returns_the_reissue_and_never_an_unrelated_request(api, client: CueHuman) -> None:
    old = client.create_request(external_task_id="run-7:retry", prompt="Refund $25 on order 1001?", human=JANE, options=["Approve", "Reject"])
    api.answer(old["request_id"], "Approve")
    expired = client.create_request(external_task_id="run-7:refund-1002", prompt="Refund $900 on order 1002?", human=JANE, options=["Approve", "Reject"])
    api.end(expired["request_id"], "expired")

    # The new ID already belongs to the old, answered request. Its "Approve" is not an answer to order 1002.
    with pytest.raises(CueHumanError, match="external_task_id_conflict"):
        client.reissue_request(expired["request_id"], external_task_id="run-7:retry")

    sent = client.reissue_request(expired["request_id"], external_task_id="run-7:second-try")
    again = client.reissue_request(expired["request_id"], external_task_id="run-7:second-try")  # The first answer was lost.
    assert again["request_id"] == sent["request_id"] and sent["reissued_from"] == expired["request_id"]


def test_a_passing_failure_is_tried_again_on_a_read_and_a_create_is_not_sent_again_after_a_500(api, client: CueHuman, refuse, no_real_sleep) -> None:
    request = client.create_request(external_task_id="run-8", prompt="Approve?", human=JANE, options=["Approve", "Reject"])

    # A handler that reads the request during a deploy must not lose the event to one bad answer.
    api.before = [lambda http: httpx.Response(503, text="Service Unavailable"), lambda http: httpx.Response(500, json={"code": "internal_error"})]
    assert client.get_request(request["request_id"])["request_id"] == request["request_id"]

    api.calls.clear()
    api.before = [lambda http: httpx.Response(500, json={"code": "internal_error", "error": "internal_error"})]
    with pytest.raises(CueHumanError, match="internal_error"):
        client.create_request(external_task_id="run-9", prompt="Approve?", human=JANE, options=["Approve", "Reject"])
    assert len(api.calls) == 1  # Sent once: after a 500 the API can answer a repeated create with a request that was never sent.


def test_the_link_a_file_is_downloaded_from_is_not_written_to_the_log_with_its_secret(api, client: CueHuman, monkeypatch, caplog, tmp_path) -> None:
    request = client.create_request(external_task_id="run-10", prompt="Upload the receipt.", human=JANE, type="file")
    link = "https://files.example.com/fil_1?Expires=1756137600&Signature=SECRETSIG"
    api.answer(request["request_id"], files=[{"id": "fil_1", "name": "receipt.pdf", "download_url": link}])

    def get(url: str, timeout: float) -> httpx.Response:  # httpx itself, on a stand-in for storage, so its own log line is written.
        with httpx.Client(transport=httpx.MockTransport(lambda http: httpx.Response(200, content=b"%PDF"))) as storage:
            return storage.get(url)

    monkeypatch.setattr("langchain_cuehuman.client.httpx.get", get)
    with caplog.at_level("INFO", logger="httpx"):
        saved = client.download_files(request["request_id"], tmp_path)

    assert [path.read_bytes() for path in saved] == [b"%PDF"]
    assert "https://files.example.com/fil_1" in caplog.text and "SECRETSIG" not in caplog.text

    # And when storage refuses: the error an application logs names the file's address without the signature.
    def refused(url: str, timeout: float) -> httpx.Response:
        return httpx.Response(503, request=httpx.Request("GET", url))

    api.requests[request["request_id"]]["status"] = "completed"
    monkeypatch.setattr("langchain_cuehuman.client.httpx.get", refused)
    with pytest.raises(CueHumanError) as failed:
        client.download_files(request["request_id"], tmp_path)
    assert failed.value.code == "file_transfer_failed" and "https://files.example.com/fil_1" in str(failed.value) and "SECRETSIG" not in str(failed.value)


def test_a_client_made_for_an_async_run_belongs_to_the_event_loop_it_runs_on() -> None:
    """An application that calls `asyncio.run(...)` for each job has a new event loop each time; a kept client would fail on the second."""
    given = CueHuman("cue_test_given", api_url="https://dev.example.com")

    async def twins() -> tuple[AsyncCueHuman, AsyncCueHuman]:
        return given._async_twin(), given._async_twin()

    first, same = asyncio.run(twins())
    second, _ = asyncio.run(twins())

    assert first is same and second is not first
    assert (second.api_url, second._settings.api_key) == ("https://dev.example.com", "cue_test_given")
    assert len(given._twins) == 1  # The first loop's client was let go when its loop closed.


def test_a_task_id_with_a_slash_a_colon_or_a_space_is_read_by_its_encoded_path(api, client: CueHuman) -> None:
    paths: list[bytes] = []

    def record(http: httpx.Request) -> httpx.Response:
        paths.append(http.url.raw_path)
        return httpx.Response(200, json={"request_id": "req_000000000000000000001", "status": "pending"})

    api.before = [record]
    client.get_request("user:42/refund 1")  # The API routes a raw slash to nothing; the encoded path finds the request.

    assert paths == [b"/v1/requests/user%3A42%2Frefund%201"]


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
