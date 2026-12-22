"""A stand-in for the CueHuman API, so the unit tests call nothing outside this machine.

It keeps requests the way the API does where the package depends on it: a repeated create for
an active task returns the same request, a create for a task whose request has ended is a
`409 external_task_id_conflict` that names that request, and reading an answered request moves
it to `completed`.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from langchain_cuehuman import AsyncCueHuman, CueHuman

ENDED = ("human_submitted", "completed", "expired", "canceled")


class FakeApi:
    def __init__(self) -> None:
        self.requests: dict[str, dict[str, Any]] = {}
        self.calls: list[tuple[str, str, Any]] = []
        # Functions run on the next matching call, before it is handled: each may return a
        # response to send instead, or raise a transport error.
        self.before: list[Callable[[httpx.Request], httpx.Response | None]] = []

    # --- what a test does as "CueHuman" or "the human" ---

    def by_task(self, external_task_id: str) -> dict[str, Any] | None:
        matches = [r for r in self.requests.values() if r["external_task_id"] == external_task_id]
        return matches[-1] if matches else None

    def answer(self, request_id: str, choice: str | None = None, comment: str | None = None, **result: Any) -> None:
        request = self.requests[request_id]
        request.update(status="human_submitted", comment=comment, result={"choice": choice} if choice is not None else result)

    def end(self, request_id: str, status: str) -> None:
        self.requests[request_id]["status"] = status

    def event(self, request_id: str, name: str = "request.human_submitted", sub_event: str | None = None) -> bytes:
        request = self.requests[request_id]
        body = {
            "event_id": f"evt_{len(self.calls)}",
            "event": name,
            "sub_event": sub_event,
            "request_id": request_id,
            "external_task_id": request["external_task_id"],
        }
        return json.dumps(body, separators=(",", ":")).encode()

    # --- the API ---

    def handler(self, http: httpx.Request) -> httpx.Response:
        body = json.loads(http.content) if http.content else None
        self.calls.append((http.method, http.url.path + (f"?{http.url.query.decode()}" if http.url.query else ""), body))
        if self.before:
            early = self.before.pop(0)(http)
            if early is not None:
                return early
        parts = http.url.path.strip("/").split("/")
        if http.method == "POST" and parts == ["v1", "assets", "presign-upload"]:
            uploads = [
                {"id": f"att_{index:021d}", "name": file["name"], "upload_url": f"https://storage.example.com/{index}"}
                for index, file in enumerate(body["files"])
            ]
            return httpx.Response(200, json={"uploads": uploads})
        if http.method == "POST" and parts == ["v1", "requests"]:
            for attachment in body.get("attachments") or []:
                if set(attachment) - {"id", "url", "name", "description"}:
                    return _refuse(400, "unrecognized_attribute")
            return self._create(body)
        if parts[:2] == ["v1", "requests"] and len(parts) >= 3:
            request = self.requests.get(parts[2]) or self.by_task(parts[2])
            if request is None:
                return _refuse(404, "not_found")
            if http.method == "GET" and len(parts) == 3:
                if request["status"] == "human_submitted":
                    request["status"] = "completed"
                return httpx.Response(200, json=request)
            if http.method == "POST" and parts[3] == "cancel":
                request["status"] = "canceled"
                return httpx.Response(200, json={"request_id": request["request_id"], "status": "canceled"})
            if http.method == "POST" and parts[3] == "nudge":
                return httpx.Response(200, json=request)
            if http.method == "POST" and parts[3] == "reissue":
                made = [r for r in self.requests.values() if r["reissued_from"] == request["request_id"]]
                if made:  # A request can be reissued once.
                    return _refuse(409, "request_already_reissued", {"request_id": made[0]["request_id"]})
                return self._create({**{k: request[k] for k in ("prompt", "type", "schema", "human")}, **body}, reissued_from=request["request_id"])
        return _refuse(404, "not_found")

    def _create(self, body: dict[str, Any], reissued_from: str | None = None) -> httpx.Response:
        existing = self.by_task(body["external_task_id"])
        if existing is not None:
            if existing["status"] in ENDED:
                return _refuse(409, "external_task_id_conflict", {"request_id": existing["request_id"], "status": existing["status"]})
            return httpx.Response(200, json=existing, headers={"Idempotent-Replay": "true"})  # Only the ID is compared: the rest of the body is ignored.
        request_id = f"req_{len(self.requests) + 1:021d}"
        self.requests[request_id] = {
            "request_id": request_id, "status": "pending", "result": None, "comment": None, "deliveries": [],
            "reissued_from": reissued_from, "human": None, "organization_human_id": None, **body,
        }  # fmt: skip
        return httpx.Response(202, json=self.requests[request_id])


def _refuse(status: int, code: str, details: dict[str, Any] | None = None, **headers: str) -> httpx.Response:
    return httpx.Response(status, json={"error": code, "code": code, **({"details": details} if details else {})}, headers=headers)


@pytest.fixture
def refuse() -> Callable[..., httpx.Response]:
    return _refuse


@pytest.fixture
def api() -> FakeApi:
    return FakeApi()


@pytest.fixture
def client(api: FakeApi) -> CueHuman:
    return CueHuman("cue_test_unit", transport=httpx.MockTransport(api.handler))


@pytest.fixture
def async_client(api: FakeApi) -> AsyncCueHuman:
    return AsyncCueHuman("cue_test_unit", transport=httpx.MockTransport(api.handler))


@pytest.fixture(autouse=True)
def no_real_sleep(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Waits are recorded, not slept."""
    slept: list[float] = []

    async def fake_async_sleep(seconds: float) -> None:
        slept.append(seconds)

    monkeypatch.setattr("langchain_cuehuman.client.time.sleep", slept.append)
    monkeypatch.setattr("langchain_cuehuman.client.asyncio.sleep", fake_async_sleep)
    return slept
