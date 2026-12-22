"""The CueHuman calls a LangChain or LangGraph application needs.

`CueHuman` is the synchronous client and `AsyncCueHuman` the asynchronous one. They take the
same arguments and send the same calls: both build each call with the helpers in this module.

Requests and receipts are returned as the API returns them, so the field names in the
CueHuman docs apply unchanged.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx

from ._generated import ENDED_STATUSES, LONG_POLL_MAX_SECONDS

DEFAULT_API_URL = "https://api.cuehuman.ai"

# How many times a call is sent when the connection drops, or the answer is a passing failure, before it is given up.
_ATTEMPTS = 3
# Answers that say "not now" rather than "no": a gateway or a deploy in the way.
_PASSING_FAILURES = (502, 503, 504)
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

    def __init__(self, status: int, code: str, message: str, retry_after: float | None = None, details: Mapping[str, Any] | None = None):
        super().__init__(f"{status} {code}: {message}")
        self.status = status
        self.code = code
        self.message = message
        self.retry_after = retry_after
        """Seconds to wait before sending the call again, when the API gave a `Retry-After`."""
        self.details: dict[str, Any] = dict(details or {})
        """The API's `details` for this error, when it gives any."""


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
    details = payload.get("details") if isinstance(payload.get("details"), dict) else None
    return CueHumanError(response.status_code, str(payload.get("code", "unknown")), str(payload.get("error", response.text)), retry_after, details)


_TASK_ID_ENDED = "external_task_id_conflict"


def _task_id_ended(error: CueHumanError) -> CueHumanError:
    """The API's refusal of a task ID whose request has ended, with what to do about it."""
    if not error.details.get("request_id"):  # Another agent's request holds the ID.
        advice = " Nothing was sent. Use an `external_task_id` of your own."
    else:
        advice = (
            " An `external_task_id` names one request, and this one's request has ended, so nothing was sent."
            " Give each request its own ID: `task_id(thread_id, label)` with a different label for each request in a thread."
        )
    return CueHumanError(error.status, error.code, error.message + advice, error.retry_after, error.details)


def _path(request_id: str, action: str = "") -> str:
    # A request ID, or your own `external_task_id`, which may hold characters a path cannot.
    return f"/v1/requests/{quote(str(request_id), safe='')}{action}"


def _worth_another_try(method: str, status: int) -> bool:
    # A read is also sent again after a 500. A create is not: the API can answer a create sent
    # again after a 500 with a request that was never sent to the human.
    return status in _PASSING_FAILURES or (status == 500 and method == "GET")


def _created(response: httpx.Response, sent: Mapping[str, Any]) -> Request:
    """The create call's answer, or the error it stands for."""
    if not response.is_success:
        error = _error(response)
        raise _task_id_ended(error) if error.code == _TASK_ID_ENDED else error
    request: Request = response.json()
    # The API compares only the ID. For an ID whose request is still active it sends nothing and
    # answers with that request, whatever this call asked. If that request asks something else,
    # handing it back would let its answer pass for an answer to this prompt.
    if response.headers.get("Idempotent-Replay", "").lower() == "true" and request.get("prompt") != sent["prompt"]:
        raise CueHumanError(
            409,
            _TASK_ID_ENDED,
            f"The external_task_id '{sent['external_task_id']}' already names a request that is still active and has a different prompt, "
            "so nothing was sent for this one. An `external_task_id` names one request. Give each request its own ID: "
            "`task_id(thread_id, label)` with a different label for each request in a thread.",
            details={"request_id": request.get("request_id"), "status": request.get("status")},
        )
    return request


def _is_reissue_of(found: Request, parent_request_id: str) -> bool:
    return bool(found.get("reissued_from")) and found.get("reissued_from") == parent_request_id


# True while this package calls a storage link. Such a link is a short-lived secret, and httpx
# writes every address it calls to the log at INFO, query string and all.
_CALLING_A_LINK: ContextVar[bool] = ContextVar("langchain_cuehuman_calling_a_link", default=False)


class _LinksWithoutTheirSecret(logging.Filter):
    """Cuts the query string from the address in httpx's log line for a storage link this package calls."""

    def filter(self, record: logging.LogRecord) -> bool:
        if _CALLING_A_LINK.get() and isinstance(record.args, tuple) and len(record.args) > 1:
            record.args = (record.args[0], str(record.args[1]).split("?", 1)[0], *record.args[2:])
        return True


logging.getLogger("httpx").addFilter(_LinksWithoutTheirSecret())


@contextmanager
def _link_kept_out_of_the_log(what: str, link: str) -> Iterator[None]:
    """Around one call to a storage link: neither httpx's log line nor an error's message carries the link's query string."""
    token = _CALLING_A_LINK.set(True)
    try:
        yield
    except httpx.HTTPError as error:
        # httpx names the whole address in its error, signature included, and applications log error messages.
        response = getattr(error, "response", None)
        status = response.status_code if response is not None else 0
        said = f"storage answered {status}" if response is not None else type(error).__name__
        raise CueHumanError(status, "file_transfer_failed", f"The file could not be {what} ({said}) at {str(link).split('?', 1)[0]}") from None
    finally:
        _CALLING_A_LINK.reset(token)


def _for_this_loop(made: dict[asyncio.AbstractEventLoop, Any], make: Callable[[], Any]) -> Any:
    """One async client for each event loop: an httpx connection belongs to the loop it was opened on.

    An application that calls `asyncio.run(...)` for each job or each webhook has a new loop every
    time, and a client kept from the last one would fail with "Event loop is closed".
    """
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return make()
    for other in [other for other in made if other.is_closed()]:
        del made[other]
    if loop not in made:
        made[loop] = make()
    return made[loop]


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
        self._own_transport = transport is not None
        self._twins: dict[asyncio.AbstractEventLoop, AsyncCueHuman] = {}

    def _async_twin(self) -> AsyncCueHuman:
        """An async client with this one's key, address and settings, for the event loop that is running.

        For a tool or a gate that was given only this client and is then run in an async
        application: it must not fall back to the environment's key and address.
        """
        if self._own_transport:
            raise ValueError("This client has a transport of its own, which an async client cannot share. Pass `async_client=` as well.")
        settings = self._settings
        twin: AsyncCueHuman = _for_this_loop(
            self._twins,
            lambda: AsyncCueHuman(settings.api_key, api_url=settings.api_url, webhook_secret=settings.webhook_secret, timeout=settings.timeout),
        )
        return twin

    @property
    def api_url(self) -> str:
        return self._settings.api_url

    @property
    def webhook_secret(self) -> str | None:
        return self._settings.webhook_secret

    def close(self) -> None:
        self._http.close()

    def _send(self, method: str, path: str, *, json: Any = None, params: Any = None, timeout: float | None = None, repeat: bool = True) -> httpx.Response:
        attempts = _ATTEMPTS if repeat else 1
        for attempt in range(attempts):
            last = attempt == attempts - 1
            try:
                response = self._http.request(method, path, json=json, params=params, timeout=timeout or self._settings.timeout)
            except httpx.TransportError:  # A dropped or timed-out connection.
                if last:
                    raise
            else:
                if last or not _worth_another_try(method, response.status_code):
                    return response
            time.sleep(2**attempt)
        raise AssertionError("unreachable")

    def _call(self, method: str, path: str, *, json: Any = None, params: Any = None, timeout: float | None = None, repeat: bool = True) -> dict[str, Any]:
        return _parse(self._send(method, path, json=json, params=params, timeout=timeout, repeat=repeat))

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
        """Asks a human, by email or SMS.

        Safe to call again while the request is active: the same request comes back and
        nothing is sent twice. An `external_task_id` names one request. Once that request has
        ended (answered, expired or canceled) the ID cannot be used again: the call raises
        `CueHumanError` with the code `external_task_id_conflict`. A thread that asks more
        than once gives each request its own ID with `task_id(thread_id, label)`.
        """
        body = _create_body(
            external_task_id=external_task_id, prompt=prompt, human=human, organization_human_id=organization_human_id,
            external_human_id=external_human_id, type=type, options=options, schema=schema,
            optional=dict(
                expires_in_seconds=expires_in_seconds, webhook_name=webhook_name, callback_url=callback_url, verify_human=verify_human,
                verify_facts=verify_facts, attachments=attachments, allow_comment=allow_comment, context=context, config=config,
            ),
        )  # fmt: skip
        return _created(self._send("POST", "/v1/requests", json=body), body)

    def _create_or_read(self, **fields: Any) -> Request:
        """`create_request` for a task ID that names one tool call or one paused call.

        Such a call can be run again after its request has ended, and must then get that
        request back. Your own code does not need this: see `create_request`.
        """
        try:
            return self.create_request(**fields)
        except CueHumanError as error:
            ended = error.details.get("request_id") if error.code == _TASK_ID_ENDED else None
            if not ended:
                raise
            return self.get_request(str(ended))

    def get_request(self, request_id: str, *, wait: int | None = None) -> Request:
        """Reads a request by its request ID or by your `external_task_id`.

        `wait` holds the call open for an answer, for up to 25 seconds.
        """
        params = None if wait is None else {"wait": wait}
        timeout = None if wait is None else wait + 15.0
        return self._call("GET", _path(request_id), params=params, timeout=timeout)

    def wait_for_answer(self, request_id: str, *, max_wait_seconds: float) -> Request:
        """Waits until the human answers, the request ends, or the time runs out, and returns the request."""
        return self._wait(request_id, max_wait_seconds, None)

    def _wait(self, request_id: str, max_wait_seconds: float, stop: Callable[[Request], bool] | None) -> Request:
        # `stop` is asked once for each read, and can end the wait early.
        deadline = time.monotonic() + max_wait_seconds
        request = self.get_request(request_id)
        while request["status"] not in ENDED_STATUSES and time.monotonic() < deadline:
            if stop is not None and stop(request):
                break
            while time.monotonic() < deadline:  # The next read, however often "too many calls are waiting" is the answer.
                try:
                    request = self.get_request(request["request_id"], wait=_wait_seconds(deadline))
                    break
                except CueHumanError as error:
                    if error.status != 429:
                        raise
                    time.sleep(min(_pause_after(error), max(0.0, deadline - time.monotonic())))
        return request

    def cancel_request(self, request_id: str, *, reason: str | None = None) -> dict[str, Any]:
        """Withdraws a request that is still waiting. Its content is deleted."""
        return self._call("POST", _path(request_id, "/cancel"), json={} if reason is None else {"reason": reason}, repeat=False)

    def reissue_request(self, request_id: str, *, external_task_id: str, **changes: Any) -> Request:
        """Sends an expired request again, as a new request. Safe to call again.

        `changes` are the reissue call's own fields, such as `expires_in_seconds` or `human`.
        """
        body = {"external_task_id": external_task_id, **{key: value for key, value in changes.items() if value is not None}}
        try:
            return self._call("POST", _path(request_id, "/reissue"), json=body)
        except CueHumanError as error:
            # A reissue that was already made, by a call whose answer was lost: the error names it.
            named = error.details.get("request_id") if error.code in ("request_already_reissued", _TASK_ID_ENDED) else None
            if not named:
                raise
            found = self.get_request(str(named))
            # The new ID can also belong to a request that has nothing to do with this one. That is the refusal it looks like.
            if error.code == _TASK_ID_ENDED and not _is_reissue_of(found, self.get_request(request_id)["request_id"]):
                raise
            return found

    def nudge_request(self, request_id: str) -> Request:
        """Sends the human a reminder for a request that is still waiting."""
        return self._call("POST", _path(request_id, "/nudge"), json={}, repeat=False)

    def upload_file(self, content: bytes, *, name: str, content_type: str) -> dict[str, Any]:
        """Uploads a file, and returns the attachment to pass in `create_request(attachments=[...])`."""
        presigned = self._call("POST", "/v1/assets/presign-upload", json=_presign_body(name, content_type, len(content)))
        upload = presigned["uploads"][0]
        # The file goes straight to storage: the same Content-Type, and no Authorization header.
        with _link_kept_out_of_the_log("uploaded", upload["upload_url"]):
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
            with _link_kept_out_of_the_log("downloaded", file["download_url"]):
                response = httpx.get(file["download_url"], timeout=120.0)
                response.raise_for_status()
            path = _file_path(folder, file)
            path.write_bytes(response.content)
            saved.append(path)
        return saved

    def get_receipt(self, request_id: str) -> dict[str, Any]:
        """Reads the signed receipt of an answered request."""
        return self._call("GET", _path(request_id, "/receipt"))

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
        self._own_transport = transport is not None
        self._twin: CueHuman | None = None

    def _sync_twin(self) -> CueHuman:
        """A sync client with this one's key, address and settings; see `CueHuman._async_twin`."""
        if self._own_transport:
            raise ValueError("This client has a transport of its own, which a sync client cannot share. Pass `client=` as well.")
        if self._twin is None:
            settings = self._settings
            self._twin = CueHuman(settings.api_key, api_url=settings.api_url, webhook_secret=settings.webhook_secret, timeout=settings.timeout)
        return self._twin

    @property
    def api_url(self) -> str:
        return self._settings.api_url

    @property
    def webhook_secret(self) -> str | None:
        return self._settings.webhook_secret

    async def aclose(self) -> None:
        await self._http.aclose()

    async def _send(self, method: str, path: str, *, json: Any = None, params: Any = None, timeout: float | None = None, repeat: bool = True) -> httpx.Response:
        attempts = _ATTEMPTS if repeat else 1
        for attempt in range(attempts):
            last = attempt == attempts - 1
            try:
                response = await self._http.request(method, path, json=json, params=params, timeout=timeout or self._settings.timeout)
            except httpx.TransportError:  # A dropped or timed-out connection.
                if last:
                    raise
            else:
                if last or not _worth_another_try(method, response.status_code):
                    return response
            await asyncio.sleep(2**attempt)
        raise AssertionError("unreachable")

    async def _call(self, method: str, path: str, *, json: Any = None, params: Any = None, timeout: float | None = None, repeat: bool = True) -> dict[str, Any]:
        return _parse(await self._send(method, path, json=json, params=params, timeout=timeout, repeat=repeat))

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
        """Asks a human, by email or SMS. Safe to call again while the request is active; see `CueHuman.create_request`."""
        body = _create_body(
            external_task_id=external_task_id, prompt=prompt, human=human, organization_human_id=organization_human_id,
            external_human_id=external_human_id, type=type, options=options, schema=schema,
            optional=dict(
                expires_in_seconds=expires_in_seconds, webhook_name=webhook_name, callback_url=callback_url, verify_human=verify_human,
                verify_facts=verify_facts, attachments=attachments, allow_comment=allow_comment, context=context, config=config,
            ),
        )  # fmt: skip
        return _created(await self._send("POST", "/v1/requests", json=body), body)

    async def _create_or_read(self, **fields: Any) -> Request:
        """`create_request` for a task ID that names one tool call or one paused call."""
        try:
            return await self.create_request(**fields)
        except CueHumanError as error:
            ended = error.details.get("request_id") if error.code == _TASK_ID_ENDED else None
            if not ended:
                raise
            return await self.get_request(str(ended))

    async def get_request(self, request_id: str, *, wait: int | None = None) -> Request:
        """Reads a request by its request ID or by your `external_task_id`."""
        params = None if wait is None else {"wait": wait}
        timeout = None if wait is None else wait + 15.0
        return await self._call("GET", _path(request_id), params=params, timeout=timeout)

    async def wait_for_answer(self, request_id: str, *, max_wait_seconds: float) -> Request:
        """Waits until the human answers, the request ends, or the time runs out, and returns the request."""
        return await self._wait(request_id, max_wait_seconds, None)

    async def _wait(self, request_id: str, max_wait_seconds: float, stop: Callable[[Request], bool] | None) -> Request:
        deadline = time.monotonic() + max_wait_seconds
        request = await self.get_request(request_id)
        while request["status"] not in ENDED_STATUSES and time.monotonic() < deadline:
            if stop is not None and stop(request):
                break
            while time.monotonic() < deadline:
                try:
                    request = await self.get_request(request["request_id"], wait=_wait_seconds(deadline))
                    break
                except CueHumanError as error:
                    if error.status != 429:
                        raise
                    await asyncio.sleep(min(_pause_after(error), max(0.0, deadline - time.monotonic())))
        return request

    async def cancel_request(self, request_id: str, *, reason: str | None = None) -> dict[str, Any]:
        """Withdraws a request that is still waiting. Its content is deleted."""
        return await self._call("POST", _path(request_id, "/cancel"), json={} if reason is None else {"reason": reason}, repeat=False)

    async def reissue_request(self, request_id: str, *, external_task_id: str, **changes: Any) -> Request:
        """Sends an expired request again, as a new request. Safe to call again."""
        body = {"external_task_id": external_task_id, **{key: value for key, value in changes.items() if value is not None}}
        try:
            return await self._call("POST", _path(request_id, "/reissue"), json=body)
        except CueHumanError as error:
            named = error.details.get("request_id") if error.code in ("request_already_reissued", _TASK_ID_ENDED) else None
            if not named:
                raise
            found = await self.get_request(str(named))
            if error.code == _TASK_ID_ENDED and not _is_reissue_of(found, (await self.get_request(request_id))["request_id"]):
                raise
            return found

    async def nudge_request(self, request_id: str) -> Request:
        """Sends the human a reminder for a request that is still waiting."""
        return await self._call("POST", _path(request_id, "/nudge"), json={}, repeat=False)

    async def upload_file(self, content: bytes, *, name: str, content_type: str) -> dict[str, Any]:
        """Uploads a file, and returns the attachment to pass in `create_request(attachments=[...])`."""
        presigned = await self._call("POST", "/v1/assets/presign-upload", json=_presign_body(name, content_type, len(content)))
        upload = presigned["uploads"][0]
        with _link_kept_out_of_the_log("uploaded", upload["upload_url"]):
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
                with _link_kept_out_of_the_log("downloaded", file["download_url"]):
                    response = await storage.get(file["download_url"])
                    response.raise_for_status()
                path = _file_path(folder, file)
                await asyncio.to_thread(path.write_bytes, response.content)
                saved.append(path)
        return saved

    async def get_receipt(self, request_id: str) -> dict[str, Any]:
        """Reads the signed receipt of an answered request."""
        return await self._call("GET", _path(request_id, "/receipt"))

    async def get_jwks(self) -> dict[str, Any]:
        """Reads the public keys receipts are signed with."""
        return await self._call("GET", "/.well-known/jwks.json")
