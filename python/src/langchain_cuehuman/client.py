"""The CueHuman calls a LangChain or LangGraph application needs.

`CueHuman` is the synchronous client and `AsyncCueHuman` the asynchronous one. They take the
same arguments and send the same calls: both build each call with the helpers in this module.

Requests and receipts are returned as the API returns them, so the field names in the
CueHuman docs apply unchanged.
"""

from __future__ import annotations

import asyncio
import os
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx

from ._generated import ENDED_STATUSES, LONG_POLL_MAX_SECONDS

DEFAULT_API_URL = "https://api.cuehuman.ai"

# How many times a call is sent when the connection drops before an answer arrives.
_ATTEMPTS = 3
# The longest a wait pauses after "too many calls are waiting", whatever Retry-After says.
_MAX_RETRY_PAUSE_SECONDS = 30.0

Request = dict[str, Any]
"""A request, as `GET /v1/requests/{id}` returns it."""

Recipient = Mapping[str, Any]
"""Who is asked.

Either the API's `human` object, such as `{"email": "jane.doe@example.com"}` or
`{"sms": "+15555550100", "display_name": "Jane Doe"}`, or a stored human:
`{"organization_human_id": "hum_..."}` or `{"external_human_id": "..."}`.
"""


class CueHumanError(Exception):
    """A call CueHuman refused. `code` is the API's error code, such as `human_request_limit_exceeded`."""

    def __init__(self, status: int, code: str, message: str, retry_after: float | None = None):
        super().__init__(f"{status} {code}: {message}")
        self.status = status
        self.code = code
        self.message = message
        self.retry_after = retry_after
        """Seconds to wait before sending the call again, when the API gave a `Retry-After`."""


def recipient_fields(recipient: Recipient) -> dict[str, Any]:
    """Turns a `Recipient` into the create call's fields."""
    stored = {key: recipient[key] for key in ("organization_human_id", "external_human_id") if key in recipient}
    address = {key: value for key, value in recipient.items() if key not in stored}
    if not stored and not address:
        raise ValueError("The recipient is empty. Give an email address, a number for SMS, or a stored human's ID.")
    fields: dict[str, Any] = dict(stored)
    if address:
        fields["human"] = address
    return fields


def _create_body(
    *,
    external_task_id: str,
    prompt: str,
    human: Recipient | None,
    organization_human_id: str | None,
    external_human_id: str | None,
    type: str,
    options: Sequence[str] | None,
    schema: Mapping[str, Any] | None,
    optional: Mapping[str, Any],
) -> dict[str, Any]:
    if options is not None and schema is not None:
        raise ValueError("Give `options` or `schema`, not both: `options` is a decision request's schema.")
    body: dict[str, Any] = {"external_task_id": external_task_id, "prompt": prompt, "type": type}
    if human is not None:
        body.update(recipient_fields(human))
    if organization_human_id is not None:
        body["organization_human_id"] = organization_human_id
    if external_human_id is not None:
        body["external_human_id"] = external_human_id
    if options is not None:
        body["schema"] = {"options": list(options)}
    elif schema is not None:
        body["schema"] = dict(schema)
    body.update({key: value for key, value in optional.items() if value is not None})
    return body


def _error(response: httpx.Response) -> CueHumanError:
    try:
        payload = response.json()
    except ValueError:
        payload = {}
    if not isinstance(payload, dict):
        payload = {}
    header = response.headers.get("Retry-After", "")
    retry_after = float(header) if header.replace(".", "", 1).isdigit() else None
    return CueHumanError(response.status_code, str(payload.get("code", "unknown")), str(payload.get("error", response.text)), retry_after)


def _parse(response: httpx.Response) -> dict[str, Any]:
    if response.is_success:
        payload: dict[str, Any] = response.json()
        return payload
    raise _error(response)


def _attachment(upload: Mapping[str, Any], name: str) -> dict[str, Any]:
    # Only what the create call accepts for an uploaded file: its ID, and the name the human sees.
    # You may add a `description`.
    return {"id": upload["id"], "name": name}


def _presign_body(name: str, content_type: str, size: int) -> dict[str, Any]:
    return {"purpose": "request_attachment", "files": [{"name": name, "content_type": content_type, "size_bytes": size}]}


def _file_path(folder: str | os.PathLike[str], file: Mapping[str, Any]) -> Path:
    # The file ID keeps names apart, and the base name keeps the human's file name inside the folder.
    return Path(folder) / f"{file['id']}-{os.path.basename(str(file['name']))}"


def _pause_after(error: CueHumanError) -> float:
    return min(error.retry_after if error.retry_after is not None else 5.0, _MAX_RETRY_PAUSE_SECONDS)


def _wait_seconds(deadline: float) -> int:
    return max(1, min(LONG_POLL_MAX_SECONDS, int(deadline - time.monotonic())))


class _Settings:
    def __init__(self, api_key: str | None, api_url: str | None, webhook_secret: str | None, timeout: float):
        self.api_key = api_key or os.environ.get("CUEHUMAN_API_KEY")
        if not self.api_key:
            raise ValueError("No API key. Pass `api_key`, or set the CUEHUMAN_API_KEY environment variable.")
        self.api_url = (api_url or os.environ.get("CUEHUMAN_API_URL") or DEFAULT_API_URL).rstrip("/")
        self.webhook_secret = webhook_secret or os.environ.get("CUEHUMAN_WEBHOOK_SECRET")
        self.timeout = timeout

    @property
    def headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}", "User-Agent": "langchain-cuehuman"}


class CueHuman:
    """The synchronous client.

    Reads `CUEHUMAN_API_KEY`, `CUEHUMAN_API_URL` and `CUEHUMAN_WEBHOOK_SECRET` from the
    environment when the matching argument is not given.
    """

    def __init__(
        self,
        api_key: str | None = None,
        *,
        api_url: str | None = None,
        webhook_secret: str | None = None,
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ):
        self._settings = _Settings(api_key, api_url, webhook_secret, timeout)
        self._http = httpx.Client(base_url=self._settings.api_url, headers=self._settings.headers, timeout=timeout, transport=transport)

    @property
    def api_url(self) -> str:
        return self._settings.api_url

    @property
    def webhook_secret(self) -> str | None:
        return self._settings.webhook_secret

    def close(self) -> None:
        self._http.close()

    def _call(self, method: str, path: str, *, json: Any = None, params: Any = None, timeout: float | None = None, repeat: bool = True) -> dict[str, Any]:
        attempts = _ATTEMPTS if repeat else 1
        for attempt in range(attempts):
            try:
                response = self._http.request(method, path, json=json, params=params, timeout=timeout or self._settings.timeout)
            except httpx.TransportError:  # A dropped or timed-out connection.
                if attempt == attempts - 1:
                    raise
                time.sleep(2**attempt)
                continue
            return _parse(response)
        raise AssertionError("unreachable")

    def create_request(
        self,
        *,
        external_task_id: str,
        prompt: str,
        human: Recipient | None = None,
        organization_human_id: str | None = None,
        external_human_id: str | None = None,
        type: str = "decision",
        options: Sequence[str] | None = None,
        schema: Mapping[str, Any] | None = None,
        expires_in_seconds: int | None = None,
        webhook_name: str | None = None,
        callback_url: str | None = None,
        verify_human: bool | None = None,
        verify_facts: Sequence[Mapping[str, Any]] | None = None,
        attachments: Sequence[Mapping[str, Any]] | None = None,
        allow_comment: bool | None = None,
        context: Mapping[str, Any] | None = None,
        config: Mapping[str, Any] | None = None,
    ) -> Request:
        """Asks a human, by email or SMS. Safe to call again with the same `external_task_id`.

        A second call for a task whose request has ended returns that request and sends nothing.
        """
        body = _create_body(
            external_task_id=external_task_id, prompt=prompt, human=human, organization_human_id=organization_human_id,
            external_human_id=external_human_id, type=type, options=options, schema=schema,
            optional=dict(
                expires_in_seconds=expires_in_seconds, webhook_name=webhook_name, callback_url=callback_url, verify_human=verify_human,
                verify_facts=verify_facts, attachments=attachments, allow_comment=allow_comment, context=context, config=config,
            ),
        )  # fmt: skip
        try:
            return self._call("POST", "/v1/requests", json=body)
        except CueHumanError as error:
            if error.code != "external_task_id_conflict":
                raise
            return self.get_request(external_task_id)

    def get_request(self, request_id: str, *, wait: int | None = None) -> Request:
        """Reads a request by its request ID or by your `external_task_id`.

        `wait` holds the call open for an answer, for up to 25 seconds.
        """
        params = None if wait is None else {"wait": wait}
        timeout = None if wait is None else wait + 15.0
        return self._call("GET", f"/v1/requests/{request_id}", params=params, timeout=timeout)

    def wait_for_answer(self, request_id: str, *, max_wait_seconds: float) -> Request:
        """Waits until the human answers, the request ends, or the time runs out, and returns the request."""
        deadline = time.monotonic() + max_wait_seconds
        request = self.get_request(request_id)
        while request["status"] not in ENDED_STATUSES and time.monotonic() < deadline:
            try:
                request = self.get_request(request["request_id"], wait=_wait_seconds(deadline))
            except CueHumanError as error:
                if error.status != 429:
                    raise
                time.sleep(min(_pause_after(error), max(0.0, deadline - time.monotonic())))
        return request

    def cancel_request(self, request_id: str, *, reason: str | None = None) -> dict[str, Any]:
        """Withdraws a request that is still waiting. Its content is deleted."""
        return self._call("POST", f"/v1/requests/{request_id}/cancel", json={} if reason is None else {"reason": reason}, repeat=False)

    def reissue_request(self, request_id: str, *, external_task_id: str, **changes: Any) -> Request:
        """Sends an expired or canceled request again, as a new request. Safe to call again.

        `changes` are the reissue call's own fields, such as `expires_in_seconds` or `human`.
        """
        body = {"external_task_id": external_task_id, **{key: value for key, value in changes.items() if value is not None}}
        try:
            return self._call("POST", f"/v1/requests/{request_id}/reissue", json=body)
        except CueHumanError as error:
            if error.code not in ("request_already_reissued", "external_task_id_conflict"):
                raise
            return self.get_request(external_task_id)

    def nudge_request(self, request_id: str) -> Request:
        """Sends the human a reminder for a request that is still waiting."""
        return self._call("POST", f"/v1/requests/{request_id}/nudge", json={}, repeat=False)

    def upload_file(self, content: bytes, *, name: str, content_type: str) -> dict[str, Any]:
        """Uploads a file, and returns the attachment to pass in `create_request(attachments=[...])`."""
        presigned = self._call("POST", "/v1/assets/presign-upload", json=_presign_body(name, content_type, len(content)))
        upload = presigned["uploads"][0]
        # The file goes straight to storage: the same Content-Type, and no Authorization header.
        httpx.put(upload["upload_url"], content=content, headers={"Content-Type": content_type}, timeout=120.0).raise_for_status()
        return _attachment(upload, name)

    def download_files(self, request_id: str, folder: str | os.PathLike[str]) -> list[Path]:
        """Saves the files the human uploaded, and returns where each one was saved.

        A download link works for 15 minutes from the read that returned it, so the request
        is read here, just before the downloads.
        """
        request = self.get_request(request_id)
        Path(folder).mkdir(parents=True, exist_ok=True)
        saved = []
        for file in (request.get("result") or {}).get("files") or []:
            response = httpx.get(file["download_url"], timeout=120.0)
            response.raise_for_status()
            path = _file_path(folder, file)
            path.write_bytes(response.content)
            saved.append(path)
        return saved

    def get_receipt(self, request_id: str) -> dict[str, Any]:
        """Reads the signed receipt of an answered request."""
        return self._call("GET", f"/v1/requests/{request_id}/receipt")

    def get_jwks(self) -> dict[str, Any]:
        """Reads the public keys receipts are signed with."""
        return self._call("GET", "/.well-known/jwks.json")


class AsyncCueHuman:
    """The asynchronous client. The same calls as `CueHuman`, as coroutines."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        api_url: str | None = None,
        webhook_secret: str | None = None,
        timeout: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self._settings = _Settings(api_key, api_url, webhook_secret, timeout)
        self._http = httpx.AsyncClient(base_url=self._settings.api_url, headers=self._settings.headers, timeout=timeout, transport=transport)

    @property
    def api_url(self) -> str:
        return self._settings.api_url

    @property
    def webhook_secret(self) -> str | None:
        return self._settings.webhook_secret

    async def aclose(self) -> None:
        await self._http.aclose()

    async def _call(self, method: str, path: str, *, json: Any = None, params: Any = None, timeout: float | None = None, repeat: bool = True) -> dict[str, Any]:
        attempts = _ATTEMPTS if repeat else 1
        for attempt in range(attempts):
            try:
                response = await self._http.request(method, path, json=json, params=params, timeout=timeout or self._settings.timeout)
            except httpx.TransportError:  # A dropped or timed-out connection.
                if attempt == attempts - 1:
                    raise
                await asyncio.sleep(2**attempt)
                continue
            return _parse(response)
        raise AssertionError("unreachable")

    async def create_request(
        self,
        *,
        external_task_id: str,
        prompt: str,
        human: Recipient | None = None,
        organization_human_id: str | None = None,
        external_human_id: str | None = None,
        type: str = "decision",
        options: Sequence[str] | None = None,
        schema: Mapping[str, Any] | None = None,
        expires_in_seconds: int | None = None,
        webhook_name: str | None = None,
        callback_url: str | None = None,
        verify_human: bool | None = None,
        verify_facts: Sequence[Mapping[str, Any]] | None = None,
        attachments: Sequence[Mapping[str, Any]] | None = None,
        allow_comment: bool | None = None,
        context: Mapping[str, Any] | None = None,
        config: Mapping[str, Any] | None = None,
    ) -> Request:
        """Asks a human, by email or SMS. Safe to call again with the same `external_task_id`."""
        body = _create_body(
            external_task_id=external_task_id, prompt=prompt, human=human, organization_human_id=organization_human_id,
            external_human_id=external_human_id, type=type, options=options, schema=schema,
            optional=dict(
                expires_in_seconds=expires_in_seconds, webhook_name=webhook_name, callback_url=callback_url, verify_human=verify_human,
                verify_facts=verify_facts, attachments=attachments, allow_comment=allow_comment, context=context, config=config,
            ),
        )  # fmt: skip
        try:
            return await self._call("POST", "/v1/requests", json=body)
        except CueHumanError as error:
            if error.code != "external_task_id_conflict":
                raise
            return await self.get_request(external_task_id)

    async def get_request(self, request_id: str, *, wait: int | None = None) -> Request:
        """Reads a request by its request ID or by your `external_task_id`."""
        params = None if wait is None else {"wait": wait}
        timeout = None if wait is None else wait + 15.0
        return await self._call("GET", f"/v1/requests/{request_id}", params=params, timeout=timeout)

    async def wait_for_answer(self, request_id: str, *, max_wait_seconds: float) -> Request:
        """Waits until the human answers, the request ends, or the time runs out, and returns the request."""
        deadline = time.monotonic() + max_wait_seconds
        request = await self.get_request(request_id)
        while request["status"] not in ENDED_STATUSES and time.monotonic() < deadline:
            try:
                request = await self.get_request(request["request_id"], wait=_wait_seconds(deadline))
            except CueHumanError as error:
                if error.status != 429:
                    raise
                await asyncio.sleep(min(_pause_after(error), max(0.0, deadline - time.monotonic())))
        return request

    async def cancel_request(self, request_id: str, *, reason: str | None = None) -> dict[str, Any]:
        """Withdraws a request that is still waiting. Its content is deleted."""
        return await self._call("POST", f"/v1/requests/{request_id}/cancel", json={} if reason is None else {"reason": reason}, repeat=False)

    async def reissue_request(self, request_id: str, *, external_task_id: str, **changes: Any) -> Request:
        """Sends an expired or canceled request again, as a new request. Safe to call again."""
        body = {"external_task_id": external_task_id, **{key: value for key, value in changes.items() if value is not None}}
        try:
            return await self._call("POST", f"/v1/requests/{request_id}/reissue", json=body)
        except CueHumanError as error:
            if error.code not in ("request_already_reissued", "external_task_id_conflict"):
                raise
            return await self.get_request(external_task_id)

    async def nudge_request(self, request_id: str) -> Request:
        """Sends the human a reminder for a request that is still waiting."""
        return await self._call("POST", f"/v1/requests/{request_id}/nudge", json={}, repeat=False)

    async def upload_file(self, content: bytes, *, name: str, content_type: str) -> dict[str, Any]:
        """Uploads a file, and returns the attachment to pass in `create_request(attachments=[...])`."""
        presigned = await self._call("POST", "/v1/assets/presign-upload", json=_presign_body(name, content_type, len(content)))
        upload = presigned["uploads"][0]
        async with httpx.AsyncClient(timeout=120.0) as storage:
            (await storage.put(upload["upload_url"], content=content, headers={"Content-Type": content_type})).raise_for_status()
        return _attachment(upload, name)

    async def download_files(self, request_id: str, folder: str | os.PathLike[str]) -> list[Path]:
        """Saves the files the human uploaded, and returns where each one was saved."""
        request = await self.get_request(request_id)
        await asyncio.to_thread(Path(folder).mkdir, parents=True, exist_ok=True)
        saved = []
        async with httpx.AsyncClient(timeout=120.0) as storage:
            for file in (request.get("result") or {}).get("files") or []:
                response = await storage.get(file["download_url"])
                response.raise_for_status()
                path = _file_path(folder, file)
                await asyncio.to_thread(path.write_bytes, response.content)
                saved.append(path)
        return saved

    async def get_receipt(self, request_id: str) -> dict[str, Any]:
        """Reads the signed receipt of an answered request."""
        return await self._call("GET", f"/v1/requests/{request_id}/receipt")

    async def get_jwks(self) -> dict[str, Any]:
        """Reads the public keys receipts are signed with."""
        return await self._call("GET", "/.well-known/jwks.json")
