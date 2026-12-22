"""A human's approval for a tool call, by email or SMS.

LangChain's `HumanInTheLoopMiddleware` pauses an agent before a tool runs and applies a
decision when the run is resumed. It does not reach the human. `ApprovalGate` does that part:
it sends each paused call to a human as a CueHuman request and resumes the run with their answer.

The agent must be built with `interrupt_mode="per_call"`, so each tool call has its own pause
and its own request:

    HumanInTheLoopMiddleware(
        interrupt_on={"issue_refund": {"allowed_decisions": ["approve", "reject"]}},
        interrupt_mode="per_call",
    )
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

from langgraph.types import Command

from ._generated import ANSWERED_STATUSES, ENDED_STATUSES
from ._locks import request_lock, request_lock_async
from .client import AsyncCueHuman, CueHuman, Recipient, Request, _for_this_loop, recipient_fields
from .events import Event
from .resume import _stops_waiting, task_id

HumanFor = Recipient | Callable[[dict[str, Any]], Recipient]


class ApprovalGateError(Exception):
    """The agent is not set up the way the gate needs."""


def _approval_call(paused: Any) -> dict[str, Any] | None:
    """The tool call a pause is about, or None when the pause is not a tool approval."""
    value = getattr(paused, "value", None)
    if not isinstance(value, dict):
        return None
    if "action_requests" in value:
        raise ApprovalGateError(
            'The agent pauses once for several tool calls. Build it with HumanInTheLoopMiddleware(..., interrupt_mode="per_call") '
            "(langchain 1.4.6 or later), so each call gets its own request."
        )
    if value.get("type") != "tool_approval":
        return None
    # The gate answers a rejection, an expired or canceled request and an unreachable human with a
    # "reject" decision. Where the tool does not allow one, that answer could never be given, and
    # the run would stay paused. Better to say so before anyone is asked.
    if not _allows_reject(getattr(paused, "response_schema", None)):
        raise ApprovalGateError(
            f'The tool `{value.get("name")}` is gated without "reject" in its `allowed_decisions`. '
            "Add it: the gate answers everything but an approval with a rejection, so the tool does not run."
        )
    return value


def _allows_reject(allowed: Any) -> bool:
    """Whether a pause can be answered with a rejection, read from the decisions LangChain lists for it.

    Several decisions are listed by their `type`; one alone is a single schema whose `type` is
    fixed. Where LangChain lists nothing, nothing is refused. The tool's own arguments, which an
    "edit" decision carries, are not looked at: a tool may well have an argument named "reject".
    """
    if not isinstance(allowed, dict):
        return True
    decisions = (allowed.get("discriminator") or {}).get("mapping")
    if isinstance(decisions, dict):
        return "reject" in decisions
    only = ((allowed.get("properties") or {}).get("type") or {}).get("const")
    return True if only is None else only == "reject"


def _prompt(call: dict[str, Any]) -> str:
    return str(call.get("description") or f"An AI agent wants to run `{call.get('name')}` with {call.get('args')}. Do you approve?")


class ApprovalGate:
    """Sends each tool call the agent is paused on to a human as a request, and resumes the run with their answer.

    `human` is who each request is sent to: `{"email": ...}`, `{"sms": ...}`, or a stored human's
    `{"organization_human_id": ...}` or `{"external_human_id": ...}`. It can also be a function
    that returns one of those for a paused call (a dict with the tool's `name` and `args`), so
    different tools or amounts can go to different humans.

    Give `webhook_name` or `callback_url` so CueHuman tells your application when the human
    answers, and pass the event to `handle` (or `ahandle`).
    """

    def __init__(
        self,
        agent: Any,
        *,
        human: HumanFor,
        client: CueHuman | None = None,
        async_client: AsyncCueHuman | None = None,
        approve: str = "Approve",
        reject: str = "Reject",
        expires_in_seconds: int | None = None,
        webhook_name: str | None = None,
        callback_url: str | None = None,
        verify_human: bool | None = None,
    ):
        self.agent = agent
        self.human = human
        self.approve = approve
        self.reject = reject
        self._client = client
        self._async_client = async_client
        self._made_for_loops: dict[asyncio.AbstractEventLoop, AsyncCueHuman] = {}
        self._options = {
            "expires_in_seconds": expires_in_seconds,
            "webhook_name": webhook_name,
            "callback_url": callback_url,
            "verify_human": verify_human,
        }

    @property
    def client(self) -> CueHuman:
        if self._client is None:
            # Given only an async client, the sync calls use its key and address, not the environment's.
            self._client = self._async_client._sync_twin() if self._async_client is not None else CueHuman()
        return self._client

    @property
    def async_client(self) -> AsyncCueHuman:
        if self._async_client is not None:
            return self._async_client
        if self._client is not None:
            return self._client._async_twin()
        made: AsyncCueHuman = _for_this_loop(self._made_for_loops, AsyncCueHuman)
        return made

    def _ask_fields(self, thread_id: str, paused: Any, call: dict[str, Any]) -> dict[str, Any]:
        human = self.human(call) if callable(self.human) else self.human
        return {
            # How the answer finds the run and the call. Safe to send again: the same ID never creates a second request.
            "external_task_id": task_id(thread_id, paused.id),
            "prompt": _prompt(call),
            "options": [self.approve, self.reject],
            "allow_comment": True,
            **self._options,
            **recipient_fields(human),
        }

    def _decision(self, request: Request, unreachable: bool) -> dict[str, Any]:
        """Only an explicit approval lets the call run. Everything else is a rejection that says so."""
        answered = request["status"] in ANSWERED_STATUSES
        if answered and (request.get("result") or {}).get("choice") == self.approve:
            return {"type": "approve"}
        if answered:
            return {"type": "reject", "message": request.get("comment") or "The human rejected this call."}
        if unreachable:
            reason = "the human could not be reached"
        else:
            reason = "the request was canceled" if request["status"] == "canceled" else "the request expired"
        return {"type": "reject", "message": f"No human approved this call ({reason}), so it did not run. Do not try again."}

    @staticmethod
    def _config(thread_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": thread_id}}

    @staticmethod
    def _target(request: Request) -> tuple[str, str] | None:
        """The thread and the paused call a request was made for, read from the request itself."""
        external_task_id = str(request.get("external_task_id") or "")
        if ":" not in external_task_id:
            return None
        thread_id, paused_id = external_task_id.rsplit(":", 1)
        return thread_id, paused_id

    @staticmethod
    def _check(thread_id: str) -> None:
        """Refuses a thread ID too long to carry a paused call's ID, before the agent runs. The gate adds a colon and 32 characters."""
        task_id(thread_id, "0" * 32)

    # --- synchronous ---

    def ask(self, thread_id: str) -> list[Request]:
        """Creates one request for each tool call the run is paused on, and returns them. Safe to call again.

        Calling it again for a paused thread also catches the run up: a call that has no request
        yet gets one, and a call whose request has already ended, with an event that never
        reached `handle`, is resumed with its decision.
        """
        asked = self._ask(thread_id)
        for request in asked:
            if request["status"] in ENDED_STATUSES:
                self._resume(request, unreachable=False)
        return asked

    def _ask(self, thread_id: str) -> list[Request]:
        asked = []
        for paused in self.agent.get_state(self._config(thread_id)).interrupts:
            call = _approval_call(paused)
            if call is not None:
                asked.append(self.client._create_or_read(**self._ask_fields(thread_id, paused, call)))
        return asked

    def invoke(self, agent_input: Any, thread_id: str, **kwargs: Any) -> Any:
        """Runs the agent until it finishes or pauses, then sends each paused call to a human."""
        self._check(thread_id)
        result = self.agent.invoke(agent_input, self._config(thread_id), **kwargs)
        self._ask(thread_id)
        return result

    def handle(self, event: Event, **kwargs: Any) -> Any | None:
        """Resumes the run with the human's decision, then sends any call it pauses on next.

        Returns what the agent returned. Returns `None`, and resumes nothing, when the event
        does not end the wait, or when no run is paused on that call (a repeated or late event).
        """
        if not event.ends_wait:
            return None
        request = self.client.get_request(event.request_id)
        stops, unreachable = _stops_waiting(event, request)
        return self._resume(request, unreachable, **kwargs) if stops else None

    def _resume(self, request: Request, unreachable: bool, **kwargs: Any) -> Any | None:
        target = self._target(request)
        if target is None:
            return None
        thread_id, paused_id = target
        with request_lock(request["request_id"]):  # One resume at a time for a request: a second handler finds the run no longer paused.
            if paused_id not in [paused.id for paused in self.agent.get_state(self._config(thread_id)).interrupts]:
                return None
            resume: Command[Any] = Command(resume={paused_id: self._decision(request, unreachable)})
            return self.invoke(resume, thread_id, **kwargs)

    # --- asynchronous ---

    async def aask(self, thread_id: str) -> list[Request]:
        """`ask`, for an async application."""
        asked = await self._aask(thread_id)
        for request in asked:
            if request["status"] in ENDED_STATUSES:
                await self._aresume(request, unreachable=False)
        return asked

    async def _aask(self, thread_id: str) -> list[Request]:
        asked = []
        for paused in (await self.agent.aget_state(self._config(thread_id))).interrupts:
            call = _approval_call(paused)
            if call is not None:
                asked.append(await self.async_client._create_or_read(**self._ask_fields(thread_id, paused, call)))
        return asked

    async def ainvoke(self, agent_input: Any, thread_id: str, **kwargs: Any) -> Any:
        """`invoke`, for an async application."""
        self._check(thread_id)
        result = await self.agent.ainvoke(agent_input, self._config(thread_id), **kwargs)
        await self._aask(thread_id)
        return result

    async def ahandle(self, event: Event, **kwargs: Any) -> Any | None:
        """`handle`, for an async application."""
        if not event.ends_wait:
            return None
        request = await self.async_client.get_request(event.request_id)
        stops, unreachable = _stops_waiting(event, request)
        return await self._aresume(request, unreachable, **kwargs) if stops else None

    async def _aresume(self, request: Request, unreachable: bool, **kwargs: Any) -> Any | None:
        target = self._target(request)
        if target is None:
            return None
        thread_id, paused_id = target
        async with request_lock_async(request["request_id"]):
            if paused_id not in [paused.id for paused in (await self.agent.aget_state(self._config(thread_id))).interrupts]:
                return None
            resume: Command[Any] = Command(resume={paused_id: self._decision(request, unreachable)})
            return await self.ainvoke(resume, thread_id, **kwargs)
